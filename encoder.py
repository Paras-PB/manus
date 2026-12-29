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
    if image.getexif().get(274,1) != 1:
        image = ImageOps.exif_transpose(image)
    if image.mode!="L" or image.width>2400 or image.height>3000:
        image = image.convert("L")
    image.thumbnail((2400, 3000))
    gray = np.asarray(image)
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


@torch.inference_mode()
def encode(model, tiles):
    return model(torch.from_numpy(tiles)[None])[0].numpy()


def augment(tiles, rng):
    batch = []
    for t in tiles[rng.choice(len(tiles),4,replace=False)]:
        M = cv2.getRotationMatrix2D((64,64),rng.uniform(-2,2),rng.uniform(.9,1.1))
        u = cv2.warpAffine(t,M,(SIZE,SIZE),borderMode=cv2.BORDER_REFLECT_101)
        if rng.random()<.3:
            u = cv2.GaussianBlur(u,(3,3),rng.uniform(.4,.95))
        batch.append(cv2.convertScaleAbs(u,alpha=rng.uniform(.8,1.18)))
    return np.stack(batch)
