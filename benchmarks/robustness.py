"""Test an off-centre boundary and two single-hand controls with frozen weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from decision import scan, sustained
from encoder import Manus, encode, patches
from fingerprint import contour, strongest
from benchmarks.study import leaves


def evaluate(folder, out):
    state = torch.load("models/catmus.pt",map_location="cpu",weights_only=True)
    net = Manus()
    net.load_state_dict(state["model"])
    net.eval()
    with np.load("models/beowulf.npz") as params:
        w,b = params["weight"],params["bias"]
    pages = leaves(156,178)+leaves(180,184)
    # 179 is outside the edition's two labelled ranges.
    codes,margins = [],[]
    for page in pages:
        with Image.open(folder/(page+".jpg")) as image:
            tiles = patches(image)
        codes.append(encode(net,tiles))
        margins.append(float(np.r_[codes[-1],contour(tiles)]@w+b))
    z = np.stack(codes)
    old = set(leaves(166,178))
    new = [i for i,page in enumerate(pages) if page not in old]
    mixed = pages.index("172v")
    mistakes = [pages[i] for i in new if (margins[i]>0)!=(i>mixed)]
    results = dict(additional_pages=len(new),reference_mistakes=mistakes)
    for label,start,end in (("original",pages.index("166r"),pages.index("180r")),
                            ("extended",0,len(pages)),("first_only",0,mixed),
                            ("second_only",mixed+1,len(pages))):
        names = pages[start:end]
        x = z[start:end]
        pred,signal = scan(x,state["threshold"])
        smooth = sustained(x,state["threshold"])
        best = strongest(x)
        results[label] = dict(
            pages=len(names),
            default_flags=[names[i+1] for i in np.flatnonzero(np.diff(pred))],
            sustained_flags=[names[i+1] for i in np.flatnonzero(np.diff(smooth))],
            strongest=names[best["index"]],permutation_tail=best["permutation_tail"])
        if label=="original":
            results["trace"] = [dict(folio=p,signal=float(s),group=int(g),margin=m)
                                for p,s,g,m in zip(names,signal,pred,margins[start:end])]
    results["threshold"] = state["threshold"]
    out.write_text(json.dumps(results,indent=2)+"\n")
    del results["trace"]
    print(results)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/robustness.json"))
    evaluate(**vars(parser.parse_args()))
