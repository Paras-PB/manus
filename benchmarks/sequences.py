"""Compare both detectors on all ordered pairs of held-out CATMuS books."""
import csv
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from decision import scan, sustained
from encoder import Manus, patches, encode


def compare(pages, threshold):
    detectors = {"local":lambda z:scan(z,threshold)[0],
                 "sustained":lambda z:sustained(z,threshold)}
    summary = {}
    for name,detector in detectors.items():
        exact = tp = fp = misses = controls = 0
        for a,b in permutations(pages,2):
            z = np.vstack((a[:2],b[:4],a[2:4]))
            labels = detector(z)
            found = set(np.flatnonzero(np.diff(labels))+1)
            tp += len(found & {2,6})
            fp += len(found-{2,6})
            misses += len({2,6}-found)
            exact += int(found=={2,6} and labels[0]==labels[-1])
        for z in pages:
            controls += int(not np.diff(detector(z)).any())
        summary[name] = dict(exact_ABA=exact, sequences=len(pages)*(len(pages)-1),
                             true_boundaries=tp,false_flags=fp,misses=misses,
                             exact_f1=2*tp/(2*tp+fp+misses),quiet_controls=controls,
                             controls=len(pages))
    return summary


if __name__=="__main__":
    ck = torch.load("models/catmus.pt",map_location="cpu",weights_only=True)
    model = Manus()
    model.load_state_dict(ck["model"])
    model.eval()
    held = {}
    with open("catmus.csv",newline="") as f:
        for r in csv.DictReader(f):
            if r["split"]=="test":
                with Image.open(r["path"]) as im:
                    held.setdefault(r["book"],[]).append(encode(model,patches(im)))
    scores = compare([np.stack(v) for v in held.values()],ck["threshold"])
    Path("results/sequences.json").write_text(json.dumps(scores,indent=2)+"\n")
    print(scores)
