"""Follow-up with separate target and calibration scans. See FIELD_TEST.md."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from decision import report, scan
from fast_contour import fit_known, prepare, signature
from benchmarks.field_test import load_scans
from benchmarks.study import leaves


def compare(refs,targets):
    paths = sum(refs+targets,[])
    if len({hashlib.sha256(p.read_bytes()).digest() for p in paths})!=len(paths):
        raise ValueError("Exact duplicate page in study")
    reference = []
    for group in refs:
        codes = []
        for path in group:
            with Image.open(path) as image:
                codes.append(signature(prepare(image)))
        reference.append(codes)
    trials = {}
    for n in (4,len(reference[0])):
        x = np.vstack([group[:n] for group in reference])
        trials[n] = fit_known(x,np.repeat([0,1],n))

    tests = sum(targets,[])
    codes,times,keep,excluded = load_scans(tests)
    if excluded:
        raise ValueError(f"Incomplete follow-up panel {excluded}")
    if len(np.unique(np.vstack(reference+[codes["fast"]]),axis=0))!=len(paths):
        raise ValueError("Repeated signature in study")
    y = np.repeat([0,1],list(map(len,targets)))
    names = np.array([p.stem for p in tests])
    i,j = np.triu_indices(len(y),1)
    def compare_pairs(z,cutoff):
        result = report((1-z@z.T)[i,j],y[i]!=y[j],cutoff)
        result["threshold"] = cutoff
        result["unchanged_runs"] = {}
        for hand in (0,1):
            labels,_ = scan(z[y==hand],cutoff)
            ids = names[y==hand]
            result["unchanged_runs"][ids[0]+"-"+ids[-1]] = ids[1:][np.diff(labels)!=0].tolist()
        return result

    default = json.loads(Path("models/fast.json").read_text())["threshold"]
    with np.load("models/metric.npz") as metric:
        baseline = float(metric["shape"])
    out = dict(pages=len(keep),original=compare_pairs(codes["original"],baseline),
               fast=compare_pairs(codes["fast"],default))
    for name in times:
        out[name]["median_ms"] = round(float(np.median(times[name])),2)
    for n,((w,b),cutoff) in trials.items():
        wrong = (codes["fast"]@w+b>0)!=y
        result = compare_pairs(codes["fast"],default if cutoff is None else cutoff)
        result.update(references_per_hand=n,used_fallback=cutoff is None,
                      correct_pages=int((~wrong).sum()),wrong_pages=names[wrong].tolist())
        out[f"adapted_{n}"] = result
    return out


def run(root,beowulf):
    panels = json.loads(Path("panels.json").read_text())
    def copies(suffix):
        return [[root/g/name for name in panels[g+suffix]] for g in "ab"]
    out = {"followup":compare(copies(""),copies("_next"))}
    if beowulf:
        refs = [[beowulf/(side+".jpg") for side in leaves(start,start+5)] for start in (144,185)]
        targets = [[root/"n"/name for name in panels[k]] for k in ("alexander","judith")]
        out["exploratory"] = compare(refs,targets)
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--beowulf",type=Path)
    parser.add_argument("--out",type=Path,default=Path("runs/references.json"))
    args = parser.parse_args()
    records = run(args.folder,args.beowulf)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(records,indent=2)+"\n")
    print(records)
