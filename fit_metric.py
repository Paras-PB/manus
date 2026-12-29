"""Fit two alternatives to the frozen CNN using CATMuS train + validation only."""
import json
from pathlib import Path

import numpy as np

from dataset import manifest
from decision import calibrate, pairs
from encoder import cache_page
from texture import describe, fit, load_encoder, project


def calibrate_views(train, valid, train_rows, valid_rows):
    params = fit(train,np.array([r["book"] for r in train_rows]))
    for key,values in (("joint",project(valid,params)), ("shape",valid[1])):
        threshold,acc = calibrate(*pairs(valid_rows,values))
        params[key] = threshold
        print(key,"validation balanced accuracy",acc,"threshold",threshold)
    return params


def main():
    rows = manifest("catmus.csv")
    known = json.loads(Path("catmus_subset.json").read_text())
    keys = {Path(r["path"]).relative_to("data/catmus").as_posix():r["split"] for r in rows}
    if keys != known or any(r.get("target")!="book" for r in rows):
        raise ValueError("Expected the pinned book split from catmus.py")
    net = load_encoder()
    train,valid = [[r for r in rows if r["split"]==s] for s in ("train","val")]
    def extract(part):
        samples = [describe(net,np.load(cache_page(r))) for r in part]
        return [np.stack(view) for view in zip(*samples)]
    params = calibrate_views(extract(train), extract(valid), train, valid)
    np.savez("models/metric.npz",**params)


if __name__=="__main__":
    main()
