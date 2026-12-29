"""Frozen, natural-order test of Beowulf 129r through 178v, no rearrangement."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from decision import report, scan
from encoder import patches
from fingerprint import strongest
from inference import load_metric
from texture import describe, load_encoder, project
from benchmarks.study import leaves


def run(folder):
    # Edition foliation jumps from 130v to 132r.
    names = leaves(129,130)+leaves(132,178)
    mixed = names.index("172v")
    net = load_encoder()
    metric = load_metric()
    baseline = torch.load("models/catmus.pt",map_location="cpu",weights_only=True)
    start = time.perf_counter()
    views = []
    for p in reversed(names):
        with Image.open(folder/(p+".jpg")) as image:
            views.append(describe(net,patches(image)))
    views = [np.stack(v) for v in zip(*reversed(views))]
    codes = {"cnn":views[0],"shape":views[1],"joint":project(views,metric)}
    out = dict(pages=len(names),seconds=time.perf_counter()-start,
               range=[names[0],names[-1]],documented="172v",fresh_control="129r-142v")
    for mode,z in codes.items():
        th = float(baseline["threshold"] if mode=="cnn" else metric[mode])
        def flags(x):
            labels,_ = scan(x,th)
            return [names[i+1] for i in np.flatnonzero(np.diff(labels))]
        ii,jj = np.triu_indices(len(z),1)
        keep = (ii!=mixed)&(jj!=mixed)
        same_test = report((1-z@z.T)[ii[keep],jj[keep]],
                           (ii[keep]<mixed)!=(jj[keep]<mixed),th)
        found = flags(z)
        out[mode] = dict(strongest=names[strongest(z,permutations=0)["index"]],
                         flagged=found,extra=len(set(found)-{"172v"}),
                         fresh_control_flags=flags(z[:26]),pairs=same_test)
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    result = run(parser.parse_args().folder)
    print(json.dumps(result,indent=2))
