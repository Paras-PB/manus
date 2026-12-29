"""Retrospective test on all 136 Beowulf sides in the edition's reading order."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from decision import report, scan, sustained
from encoder import patches
from benchmarks.evaluate_modes import switches
from fast_contour import prepare, fit_known
from fingerprint import strongest
from inference import features, load_metric
from benchmarks.study import leaves
from texture import load_encoder


def measure(paths):
    net = load_encoder()
    metric = load_metric()
    thresholds = {name:float(metric[name]) for name in ("shape","joint")}
    thresholds["cnn"] = float(torch.load("models/catmus.pt",map_location="cpu",
                                        weights_only=True)["threshold"])
    thresholds["fast"] = json.loads(Path("models/fast.json").read_text())["threshold"]
    modes = list(thresholds)
    codes,times = {m:[] for m in modes},{m:[] for m in modes}
    for index,path in enumerate(paths):
        # Rotate disk access order. Each method reopens and decodes each scan.
        pos = index%len(modes)
        for m in modes[pos:]+modes[:pos]:
            start = perf_counter()
            with Image.open(path) as image:
                tiles = prepare(image) if m=="fast" else patches(image)
                z,_ = features(tiles,net,m,metric)
            times[m].append((perf_counter()-start)*1000)
            codes[m].append(z)
        if index%25==0:
            print(index+1,path.name,flush=True)
    return thresholds,times,{m:np.stack(x) for m,x in codes.items()}


def summarize(names,z,threshold):
    mixed = names.index("172v")
    i,j = np.triu_indices(len(names),1)
    keep = (i!=mixed)&(j!=mixed)
    pairs = report((1-z@z.T)[i[keep],j[keep]],(i[keep]<mixed)!=(j[keep]<mixed),threshold)
    def flags(labels):
        return [names[k+1] for k in np.flatnonzero(np.diff(labels))]
    original = flags(scan(z,threshold)[0])
    return dict(threshold=threshold,pairs=pairs,local=original,
                extra=len(set(original)-{"172v"}),sustained=flags(sustained(z,threshold)),
                strongest=names[strongest(z,permutations=0)["index"]])


def run(folder):
    names = leaves(129,130)+leaves(132,196)+leaves(198,198)
    paths = [folder/(s+".jpg") for s in names]
    thresholds,times,codes = measure(paths)
    result = dict(pages=len(names),documented="172v",range=[names[0],names[-1]])
    # Same 28-side stress test as EVALUATION.md, 14 sides overlap development.
    panel = leaves(143,143)+leaves(150,155)+leaves(191,196)+leaves(198,198)
    y = np.repeat([0,1],14)
    i,j = np.triu_indices(len(panel),1)
    for mode,z in codes.items():
        cutoff = thresholds[mode]
        r = summarize(names,z,cutoff)
        r["median_ms"] = round(float(np.median(times[mode])),2)
        r["p90_ms"] = round(float(np.percentile(times[mode],90)),2)
        r["total_seconds"] = round(sum(times[mode])/1000,3)
        subset = z[[names.index(n) for n in panel]]
        r["earlier_28"] = dict(pairs=report((1-subset@subset.T)[i,j],y[i]!=y[j],cutoff),
                               planted=switches(subset,cutoff))
        result[mode] = r
    # Same labelled ranges used in study.py. Never score references as A/B targets.
    references = leaves(144,149)+leaves(185,190)
    mixed = names.index("172v")
    result["reference"] = {}
    for n in (4,12):
        known = references[:n]+references[12:12+n]
        z = codes["fast"]
        (w,b),limit = fit_known(z[[names.index(s) for s in known]],np.repeat([0,1],n))
        test = np.array([i for i,s in enumerate(names) if i!=mixed and s not in known])
        errors = test[(z[test]@w+b>0)!=(test>mixed)]
        result["reference"][str(n)] = dict(pages=len(test),wrong_pages=[names[i] for i in errors],
                                            correct=len(test)-len(errors),threshold=limit)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--out",type=Path,default=Path("runs/complete.json"))
    args = parser.parse_args()
    records = run(args.folder)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(records,indent=2)+"\n")
