"""Median wall time per page, warm CPU, including decode and region selection."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from PIL import Image
from encoder import Manus, encode, patches
from fingerprint import contour


def benchmark(folder, rounds):
    model = Manus()
    ck = torch.load("models/catmus.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(ck["model"])
    model.eval()
    stages = ["load_and_tile","cnn","contour","default_total","with_reference"]
    values = {name:[] for name in stages}
    names = [f"{n}{side}.jpg" for n in (160,166,172,175,178,184) for side in "rv"]
    for name in [names[0]] + names*rounds:
        a = time.perf_counter()
        with Image.open(folder/name) as im:
            tiles = patches(im)
        b = time.perf_counter()
        encode(model,tiles)
        c = time.perf_counter()
        contour(tiles)
        d = time.perf_counter()
        for k,v in zip(stages,[b-a,c-b,d-c,c-a,d-a]):
            values[k].append(v*1000)
    return dict(threads=torch.get_num_threads(),pages=len(names),rounds=rounds,
                median_ms={k:round(statistics.median(t[1:]),2) for k,t in values.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--rounds",type=int,default=3)
    print(json.dumps(benchmark(**vars(p.parse_args())),indent=2))
