"""Compare frozen contour methods on natural scans. See FIELD_TEST.md for sources."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from decision import report, scan
from encoder import patches
from fast_contour import prepare, signature
from fingerprint import strongest
from benchmarks.study import leaves


def load_scans(paths):
    times = {"original": [], "fast": []}
    codes = {name:[] for name in times}
    excluded = {}
    keep = []
    methods = [("original",patches),("fast",prepare)]
    for i,path in enumerate(paths):
        # Alternate order to share the benefit of OS disk caching.
        page = {}
        for name,extract in methods[::1 if i%2 else -1]:
            start = perf_counter()
            try:
                with Image.open(path) as image:
                    code = signature(extract(image))
                page[name] = code,(perf_counter()-start)*1000
            except ValueError as error:
                excluded.setdefault(path.parent.name+"/"+path.name,{})[name] = str(error)
        if len(page)==2:
            keep.append(i)
            for name,(code,ms) in page.items():
                codes[name].append(code)
                times[name].append(ms)
    return {k:np.stack(v) for k,v in codes.items()},times,np.array(keep),excluded


def evaluate(paths,labels,thresholds,sequence=False):
    codes,times,keep,excluded = load_scans(paths)
    y = np.asarray(labels)[keep]
    names = np.array([p.stem for p in paths])[keep]
    # The mixed page is useful for localization but has no binary pair label.
    i,j = np.triu_indices(len(y),1)
    ok = (y[i]>=0)&(y[j]>=0)
    i,j = i[ok],j[ok]
    if not np.any(y[i]!=y[j]) or not np.any(y[i]==y[j]):
        raise ValueError("Need both classes of page pairs")
    out = dict(scored=len(y),total=len(paths),excluded=excluded)
    for method,z in codes.items():
        th = thresholds[method]
        result = report((1-z@z.T)[i,j],y[i]!=y[j],th)
        result.update(median_ms=round(float(np.median(times[method])),2),
                      p90_ms=round(float(np.percentile(times[method],90)),2))
        def flags(codes,names):
            groups,_ = scan(codes,th)
            return names[np.flatnonzero(np.diff(groups))+1].tolist()
        if sequence and not excluded:
            result["flags"] = flags(z,names)
            result["strongest"] = str(names[strongest(z,permutations=0)["index"]])
        elif not sequence:
            # Never bridge missing scans when checking for false handovers.
            controls = {}
            for label in np.unique(y):
                idx = np.flatnonzero(y==label)
                for part in np.split(idx,np.flatnonzero(np.diff(keep[idx])>1)+1):
                    if len(part)>=4:
                        controls[names[part[0]]+"-"+names[part[-1]]] = flags(z[part],names[part])
            result["unchanged_runs"] = controls
        out[method] = result
    return out


def run(root,beowulf):
    panels = json.loads(Path("panels.json").read_text())
    thresholds = dict(original=float(np.load("models/metric.npz")["shape"]),
                      fast=json.loads(Path("models/fast.json").read_text())["threshold"])
    result = {"thresholds":thresholds}
    for name,groups in [("nowell",[("n","alexander"),("n","judith")]),
                        ("copies",[("a","a"),("b","b")])]:
        paths = [root/folder/f for folder,key in groups for f in panels[key]]
        labels = [i for i,(_,key) in enumerate(groups) for _ in panels[key]]
        result[name] = evaluate(paths,labels,thresholds)
        print(name,result[name],flush=True)
    if beowulf:
        pages = leaves(129,130)+leaves(132,178)
        mixed = pages.index("172v")
        labels = [-1 if i==mixed else int(i>mixed) for i in range(len(pages))]
        result["development"] = evaluate([beowulf/(n+".jpg") for n in pages],
                                         labels,thresholds,sequence=True)
        print("development",result["development"])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--beowulf",type=Path)
    parser.add_argument("--out",type=Path,default=Path("runs/field.json"))
    args = parser.parse_args()
    records = run(args.folder,args.beowulf)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(records,indent=2)+"\n")
