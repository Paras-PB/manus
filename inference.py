"""Select a representation without repeating patch analysis or reference extraction."""
from pathlib import Path

import numpy as np

from encoder import encode
from fingerprint import contour
from texture import describe, project


def load_metric(path=Path("models/metric.npz")):
    with np.load(path) as data:
        return {k:data[k] for k in data.files}


def features(tiles,model,method,metric,need_reference=False):
    if method=="joint":
        cnn,shape,stats = describe(model,tiles)
        code = project((cnn,shape,stats),metric)
    elif method=="shape":
        code = shape = contour(tiles).astype(np.float32)
        if need_reference:
            cnn = encode(model,tiles)
    elif method=="cnn":
        code = cnn = encode(model,tiles)
        if need_reference:
            shape = contour(tiles)
    else:
        raise ValueError(f"Unknown method {method}")
    if np.linalg.norm(code)<1e-6:
        raise ValueError("Insufficient stroke evidence")
    return code, np.r_[cnn,shape] if need_reference else None
