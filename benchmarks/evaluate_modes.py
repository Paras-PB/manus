"""Reproduce the three-way comparison on the panels specified in EVALUATION.md."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from catmus import fetch, ThreadPoolExecutor
from decision import report, scan
from encoder import patches
from benchmarks.sequences import compare
from benchmarks.study import leaves
from texture import describe, load_encoder, project


def pair_metrics(z,labels,threshold,provider=None):
    i,j = np.triu_indices(len(z),1)
    if provider is not None:
        same = provider[i]==provider[j]
        i,j = i[same],j[same]
    return report(1-(z@z.T)[i,j],labels[i]!=labels[j],threshold)


def switches(z,threshold):
    rng = np.random.default_rng(32)
    tp = fp = quiet = exact = 0
    for i in range(200):
        a,b = (z[:14],z[14:]) if i%2 else (z[14:],z[:14])
        u,v = rng.permutation(a),rng.permutation(b)
        seq = np.vstack((u[:3],v[:3],u[3:6]))
        labels,_ = scan(seq,threshold)
        found = set(np.flatnonzero(np.diff(labels))+1)
        tp += len(found & {3,6})
        fp += len(found-{3,6})
        exact += int(found=={3,6} and labels[0]==labels[-1])
        quiet += int(not np.diff(scan(rng.permutation(a)[:9],threshold)[0]).any())
    return dict(exact_ABA=exact,trials=200,quiet_controls=quiet,true_flags=tp,
                false_flags=fp,missed=400-tp,f1=2*tp/(400+tp+fp))


def assess(names,views,panel):
    result = {}
    with np.load("models/metric.npz") as metric:
        joint = project(views,metric)
        thresholds = {s:float(metric[s]) for s in ("shape","joint")}
    thresholds["cnn"] = torch.load("models/catmus.pt",weights_only=True,map_location="cpu")["threshold"]
    for name,z in (("cnn",views[0]),("shape",views[1]),("joint",joint)):
        cutoff = thresholds[name]
        if panel=="folios":
            labels = np.repeat([0,1],14)
            data = dict(pairs=pair_metrics(z,labels,cutoff),planted=switches(z,cutoff))
            for a,b in [(2,14),(14,26)]:
                groups,_ = scan(z[a:b],cutoff)
                data[names[a].stem+"-"+names[b-1].stem] = [
                    names[a+i+1].stem for i in np.flatnonzero(np.diff(groups))]
        else:
            labels = np.array([p.parent.name for p in names])
            books = [z[labels==b] for b in np.unique(labels)]
            data = dict(pairs=pair_metrics(z,labels,cutoff),planted=compare(books,cutoff)["local"])
            if panel=="external":
                provider = np.array([b.split("-")[0] for b in labels])
                data["same_institution"] = pair_metrics(z,labels,cutoff,provider)
        result[name] = data
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folios",type=Path)
    parser.add_argument("--download",action="store_true",help="Download the 85 CATMuS scans")
    parser.add_argument("--out",type=Path,default=Path("runs/comparison.json"))
    args = parser.parse_args()
    files = json.loads(Path("external.json").read_text())
    if args.download:
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(fetch,files))
    paths = {"external":[Path("data/catmus")/f for f in files]}
    if args.folios:
        folios = leaves(143,143)+leaves(150,155)+leaves(191,196)+leaves(198,198)
        paths["folios"] = [args.folios/(f+".jpg") for f in folios]
    if Path("catmus.csv").exists():
        with open("catmus.csv",newline="") as f:
            paths["previous"] = [Path(r["path"]) for r in csv.DictReader(f) if r["split"]=="test"]
    net = load_encoder()
    summary = {}
    for panel,names in paths.items():
        samples = []
        for path in names:
            with Image.open(path) as im:
                samples.append(describe(net,patches(im)))
        summary[panel] = assess(names,[np.stack(v) for v in zip(*samples)],panel)
        print(panel,json.dumps(summary[panel]),flush=True)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
