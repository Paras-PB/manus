"""Shared page encoder. The model sees neither page order nor patch coordinates."""
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

cv2.setNumThreads(1)
torch.set_num_threads(max(1, int(os.getenv("MANUS_THREADS", min(6, os.cpu_count() or 1)))))
SIZE = 128
N = 24
VERSION = "ink1"


def patches(image):
    src = image
    if src.getexif().get(274,1) != 1:
        src = ImageOps.exif_transpose(src)
    if src.mode!="L":
        src = src.convert("L")
    if src.width>2400 or src.height>3000:
        if src is image:
            src = src.copy()
        src.thumbnail((2400, 3000))
    gray = np.asarray(src)
    h, w = gray.shape
    if min(h,w)<160:
        raise ValueError("Image is too small")
    gray = gray[h//20:-h//20, w//20:-w//20]
    # Estimate the paper envelope at reduced resolution, then divide out slow shading.
    small = cv2.resize(gray, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((13,13),np.uint8))
    paper = cv2.resize(cv2.GaussianBlur(paper,(7,7),2), gray.shape[::-1])
    ink = 255 - cv2.divide(gray, np.maximum(paper,1), scale=255)
    # Exact linear quantile from a 256-bin CDF. All counts fit exactly in
    # float32 at the maximum working resolution of 7.2 million pixels.
    cdf = cv2.calcHist([ink],[0],None,[256],[0,256]).cumsum()
    rank = .98*(ink.size-1)
    lo,hi = np.searchsorted(cdf,[int(rank),int(rank)+1],side="right")
    contrast = float(lo+(hi-lo)*(rank-int(rank)))
    if contrast<14:
        raise ValueError("Insufficient contrast or blank page")
    lut = np.clip((np.arange(256,dtype=np.float32)/contrast-.10)*300,0,255).astype(np.uint8)
    ink = cv2.LUT(ink,lut)
    # Estimate a working character scale from connected components.
    _,_,stats,_ = cv2.connectedComponentsWithStats((ink>110).astype(np.uint8))
    _,_,width,height,area = stats[1:].T
    ok = (height>=8)&(height<120)&(width>=3)&(width<height*5)&(area>=25)
    if ok.sum()<10:
        raise ValueError("Too few distinct marks")
    factor = np.clip(28/np.median(height[ok]), .55, 2.)
    factor = min(factor, 3400/max(ink.shape))
    ink = cv2.resize(ink, None, fx=factor, fy=factor,
                     interpolation=cv2.INTER_AREA if factor<1 else cv2.INTER_LINEAR)
    return select_tiles(ink)


def select_tiles(ink):
    # Summarize each 64x64 cell once. Each overlapping tile covers four cells.
    step = SIZE//2
    nr,nc = ink.shape[0]//step, ink.shape[1]//step
    if min(nr,nc)<2:
        raise ValueError("Too few text regions")
    region = ink[:nr*step,:nc*step]
    mask = cv2.threshold(region,110,1,cv2.THRESH_BINARY)[1]
    sums = cv2.integral(mask)[::step,::step]
    density = (sums[2:,2:]-sums[2:,:-2]-sums[:-2,2:]+sums[:-2,:-2])/(SIZE*SIZE)
    rows = mask.reshape(nr,step,-1).max(axis=1)
    widths = (rows[1:]|rows[:-1]).reshape(nr-1,nc,step).sum(axis=2)
    coverage = (widths[:,1:]+widths[:,:-1])/SIZE
    y,x = np.nonzero((density>.045)&(density<.43)&(coverage>.48))
    if len(y)<6:
        raise ValueError("Too few text regions")
    ids = np.linspace(0,len(y)-1,min(N,len(y))).round().astype(int)
    return np.stack([ink[i:i+SIZE,j:j+SIZE] for i,j in zip(y[ids]*step,x[ids]*step)])


def cache_page(row):
    path = Path("cache") / (VERSION+"-"+row["digest"]+".npy")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with Image.open(row["path"]) as im:
            tiles = patches(im)
        np.save(path,tiles)
    return path


def block(a,b,stride):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class Manus(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # A learned bank of overlapping 6-pixel filters keeps fine strokes
            # visible while reducing spatial cost early in the network.
            nn.Conv2d(1,32,6,4,1,bias=False), nn.BatchNorm2d(32), nn.SiLU(),
            block(32,48,2), block(48,80,2), block(80,128,2),
            block(128,160,1), block(160,160,1))
        self.projection = nn.Sequential(nn.LayerNorm(320), nn.Linear(320,128,bias=False))

    def forward(self, x):
        # x is B pages by K tiles. Pool local responses without preserving layout.
        b,k = x.shape[:2]
        t = x.reshape(-1,1,SIZE,SIZE).float().div(127.5).sub(1)
        f = self.features(t.contiguous(memory_format=torch.channels_last))
        std,mean = torch.std_mean(f, dim=(2,3),correction=0)
        z = self.projection(torch.cat((mean,std),1))
        return F.normalize(z.reshape(b,k,-1).mean(1),dim=1)


class GeM(nn.Module):
    """Generalized Mean pooling computed in float32 for fp16 and zero safety."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        p = self.p.float().clamp(min=1.0, max=6.0)
        xf = x.float().clamp(min=self.eps)
        pooled = F.avg_pool2d(xf.pow(p), (xf.shape[-2], xf.shape[-1])).pow(1.0 / p)
        return pooled.flatten(1).to(orig_dtype)


def _gn(channels: int, groups: int = 8) -> nn.GroupNorm:
    g = min(groups, channels)
    while g > 1 and channels % g != 0:
        g -= 1
    return nn.GroupNorm(g, channels)


class ResBlockGN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.gn1 = _gn(out_ch, groups)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.gn2 = _gn(out_ch, groups)
        self.act = nn.SiLU()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                _gn(out_ch, groups),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class ManusV2(nn.Module):
    """Residual GroupNorm encoder with multi-scale GeM + std pooling."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2, bias=False),
            _gn(32),
            nn.SiLU(),
        )
        self.stage1 = ResBlockGN(32, 48, stride=2)
        self.stage2 = ResBlockGN(48, 80, stride=2)
        self.stage3 = ResBlockGN(80, 128, stride=2)
        self.stage4 = ResBlockGN(128, 160, stride=1)
        self.stage5 = ResBlockGN(160, 160, stride=1)
        self.gem2 = GeM()
        self.gem3 = GeM()
        self.gem5 = GeM()
        self.projection = nn.Sequential(
            nn.LayerNorm((80 + 128 + 160) * 2),
            nn.Linear((80 + 128 + 160) * 2, 128, bias=False),
        )

    @staticmethod
    def _pool(f: torch.Tensor, gem: GeM) -> torch.Tensor:
        ff = f.float()
        std = ff.var(dim=(2, 3), correction=0).add(1e-6).sqrt()
        return torch.cat((gem(ff), std), dim=1)

    def forward_tiles(self, x: torch.Tensor) -> torch.Tensor:
        b, k = x.shape[:2]
        t = x.reshape(-1, 1, SIZE, SIZE).float().div(127.5).sub(1.0)
        if not torch.onnx.is_in_onnx_export():
            t = t.contiguous(memory_format=torch.channels_last)
        h = self.stage1(self.stem(t))
        s2 = self.stage2(h)
        s3 = self.stage3(s2)
        s5 = self.stage5(self.stage4(s3))
        feats = torch.cat(
            (
                self._pool(s2, self.gem2),
                self._pool(s3, self.gem3),
                self._pool(s5, self.gem5),
            ),
            dim=1,
        )
        z = self.projection(feats)
        return F.normalize(z.float(), dim=-1).reshape(b, k, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward_tiles(x).mean(dim=1), dim=-1)


def build_encoder(arch: str = "v1") -> nn.Module:
    if arch == "v1":
        return Manus()
    if arch == "v2":
        return ManusV2()
    raise ValueError(f"Unknown encoder architecture: {arch!r}")


@torch.inference_mode()
def encode(model, tiles):
    device = next(model.parameters()).device
    x = torch.from_numpy(tiles)[None].to(device, non_blocking=device.type == "cuda")
    return model(x)[0].detach().cpu().numpy()


def augment(tiles, rng):
    k = min(4, len(tiles))
    if k < 1:
        raise ValueError("Need at least one tile to augment")
    batch = []
    for t in tiles[rng.choice(len(tiles), k, replace=False)]:
        M = cv2.getRotationMatrix2D((64, 64), rng.uniform(-2.5, 2.5), rng.uniform(0.9, 1.1))
        u = cv2.warpAffine(t, M, (SIZE, SIZE), borderMode=cv2.BORDER_REFLECT_101)
        if rng.random() < 0.3:
            u = cv2.GaussianBlur(u, (3, 3), rng.uniform(0.4, 0.95))
        u = cv2.convertScaleAbs(
            u,
            alpha=rng.uniform(0.8, 1.18),
            beta=rng.uniform(-10.0, 10.0),
        )
        if rng.random() < 0.2:
            noise = rng.normal(0.0, rng.uniform(2.0, 6.0), size=u.shape)
            speckles = rng.random(u.shape) < rng.uniform(0.001, 0.004)
            out = u.astype(np.float32) + noise
            out[speckles] += rng.uniform(12.0, 35.0, size=int(speckles.sum()))
            u = np.clip(out, 0, 255).astype(np.uint8)
        batch.append(u)
    return np.stack(batch)
