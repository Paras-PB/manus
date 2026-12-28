"""Independent single-book evaluation. See README for attribution and foliation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from encoder import Manus, VERSION, patches, encode
from decision import pairs, report, scan
from fingerprint import contour, fit_reference, fuse, strongest


def leaves(a,b):
    return [str(i)+side for i in range(a,b+1) for side in "rv"]


def evaluate(folder,weights,out):
    seq = leaves(166,178)
    ref = leaves(144,149)+leaves(185,190)
    assert not set(ref)&set(seq)
    state = torch.load(weights,map_location="cpu",weights_only=True)
    if state["version"]!=VERSION or state["target"]!="book":
        raise ValueError("Use the frozen CATMuS book checkpoint")
    model = Manus()
    model.load_state_dict(state["model"])
    model.eval()
    cnn,shape = [],[]
    for page in seq+ref:
        with Image.open(folder/(page+".jpg")) as im:
            tiles = patches(im)
        cnn.append(encode(model,tiles))
        shape.append(contour(tiles))
    cnn,shape = np.stack(cnn),np.stack(shape)
    n = len(seq)
    y = np.repeat([0,1],12)
    # The mixed leaf stays in reading order for change detection. Pair and classifier
    # metrics use twelve single-hand sides each. Drop 166r to balance the classes.
    ids = np.r_[1:13,14:26]
    assert seq[13]=="172v" and seq[ids[12]]=="173r"
    labels = [dict(writer=int(t),book="Cotton Vitellius A xv") for t in y]
    d,t = pairs(labels,cnn[ids])
    groups,_ = scan(cnn[:n],state["threshold"])
    result = dict(edition="Electronic Beowulf 5",mixed="172v",step=state["step"],
                  frozen_cnn=report(d,t,state["threshold"]),
                  default_flags=[seq[i+1] for i in np.flatnonzero(np.diff(groups))],
                  single_change={},with_references={})
    for name,z in [("cnn",cnn[:n]),("contour",shape[:n]),("combined",fuse(cnn[:n],shape[:n]))]:
        best = strongest(z)
        best["incoming"] = seq[best["index"]]
        result["single_change"][name] = best
    out.mkdir(parents=True,exist_ok=True)
    for name,views in [("cnn",[cnn]),("contour",[shape]),("combined",[cnn,shape])]:
        # Scale each view using only the reference folios.
        x = np.hstack([a/max(np.linalg.norm(a[n:]-a[n:].mean(0)),1e-8) for a in views])
        w,b = fit_reference(x[n:],y)
        margins = x[:n]@w+b
        pred = (margins>0).astype(int)
        result["with_references"][name] = dict(
            correct=int((pred[ids]==y).sum()),total=len(ids),
            mistakes=[seq[i] for i in ids[pred[ids]!=y]],
            changes=[seq[i+1] for i in np.flatnonzero(np.diff(pred))])
        if name=="combined":
            # Export a linear readout for the raw concatenation of the two descriptors.
            scales = np.concatenate([np.full(a.shape[1],max(np.linalg.norm(a[n:]-a[n:].mean(0)),1e-8)) for a in views])
            np.savez(out/"beowulf.npz",weight=w/scales,bias=b)
    print(json.dumps(result,indent=2))
    (out/"beowulf.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--weights",type=Path,default=Path("models/catmus.pt"))
    p.add_argument("--out",type=Path,default=Path("runs/study"))
    evaluate(**vars(p.parse_args()))
