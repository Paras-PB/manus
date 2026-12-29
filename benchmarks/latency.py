"""Benchmark preprocessing, complete feature extraction and isolated sequence memory.

To test a previous checkout, copy this file into its root and run it there.
"""
import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from decision import scan
from encoder import Manus, encode, patches
from fingerprint import contour


def benchmark(folder, rounds):
    model = Manus()
    state = torch.load("models/catmus.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    if Path("inference.py").is_file():
        from inference import features,load_metric
        model.to(memory_format=torch.channels_last)
        metric = load_metric()
        def descriptor(t,method):
            if method=="reference":
                return features(t,model,"shape",metric,True)
            return features(t,model,method,metric)
        methods = ["cnn","shape","joint","reference"]
    else:
        def descriptor(t,method):
            if method=="cnn":
                return encode(model,t)
            return encode(model,t),contour(t)
        methods = ["cnn","reference"]
    names = [f"{n}{side}.jpg" for n in (160,166,172,175,178,184) for side in "rv"]
    totals = {k:[] for k in methods+["prep"]}
    for name in names[:1]+names*rounds:
        a = time.perf_counter()
        with Image.open(folder/name) as im:
            tiles = patches(im)
        prep = time.perf_counter()-a
        totals["prep"].append(1000*prep)
        for mode in methods:
            a = time.perf_counter()
            descriptor(tiles,mode)
            totals[mode].append((time.perf_counter()-a+prep)*1000)
    result = {"median_ms":{k:round(float(np.median(t[1:])),2) for k,t in totals.items()}}
    # Allocate codes before tracing to measure only the segmentation call.
    rng = np.random.default_rng(17)
    z = rng.normal(size=(7,128)).astype(np.float32)
    x = np.repeat(z/np.linalg.norm(z,axis=1,keepdims=True),1000,axis=0)
    tracemalloc.start()
    start = time.perf_counter()
    groups,_ = scan(x,.4)
    result.update(scan_seconds=round(time.perf_counter()-start,3),
                  peak_mib=round(tracemalloc.get_traced_memory()[1]/2**20,2),
                  runs=len(set(groups)))
    tracemalloc.stop()
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--rounds",type=int,default=3)
    print(json.dumps(benchmark(**vars(parser.parse_args())),indent=2))
