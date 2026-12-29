"""Read stroke shape and response statistics from a single encoder pass."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from encoder import SIZE, Manus
from fingerprint import contour


def load_encoder(path=Path("models/catmus.pt")):
    state = torch.load(path,map_location="cpu",weights_only=True)
    model = Manus()
    model.load_state_dict(state["model"])
    return model.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def describe(model, tiles):
    t = torch.from_numpy(tiles).reshape(-1,1,SIZE,SIZE).float().div(127.5).sub(1)
    x = t.contiguous(memory_format=torch.channels_last)
    moments = []
    for i,block in enumerate(model.features):
        x = block(x)
        if i in (3,4,5,6):
            # Energy and average response measure repeated shapes, irrespective of layout.
            moments += [x.mean((0,2,3)),x.square().mean((0,2,3)).sqrt()]
    std,mean = torch.std_mean(x,dim=(2,3),correction=0)
    p = model.projection(torch.cat((mean,std),1))
    z = F.normalize(p.mean(0),dim=0)
    return z.numpy(),contour(tiles).astype(np.float32),torch.cat(moments).numpy()


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


def metric(x, y, ridge):
    """Fit directions between books after discounting within-book variation.

    Solve the regularized within-class system in sample space, then rotate to
    orthogonal discriminant coordinates using a small class-by-class matrix.
    """
    x = x.astype(np.float64)
    classes,index = np.unique(y,return_inverse=True)
    centers = np.stack([x[index==j].mean(0) for j in range(len(classes))])
    residual = x-centers[index]
    center = centers.mean(0)
    b = centers-center
    # Woodbury identity avoids forming a feature-by-feature inverse.
    gram = residual@residual.T
    reg = ridge*np.trace(gram)/len(x)
    axes = b.T-residual.T@np.linalg.solve(gram+reg*np.eye(len(x)),residual@b.T)
    vals,rot = np.linalg.eigh(b@axes)
    keep = vals > vals.max()*1e-6
    projection = axes@rot[:,keep]/np.sqrt(vals[keep])
    return center.astype(np.float32),projection.astype(np.float32)


def fit(views,y,ridge=.1):
    """Balance three feature families and fold their scaling into a single matrix."""
    scales = np.concatenate([np.full(a.shape[1],np.linalg.norm(a.std(0))) for a in views])
    if np.any(scales<1e-8):
        raise ValueError("Insufficient variation in training features")
    center,w = metric(np.hstack(views)/scales,y,ridge)
    weight = w/scales[:,None]
    return dict(weight=weight.astype(np.float32),bias=(-center@w).astype(np.float32))


def project(views, state):
    return normalize(np.concatenate(views,axis=-1)@state["weight"]+state["bias"])
