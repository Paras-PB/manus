"""Check coverage on the 85 CATMuS scans. Report paired scores on common support."""
import json
from pathlib import Path

import numpy as np

from decision import report
from benchmarks.field_test import load_scans


def run():
    paths = [Path("data/catmus")/p for p in json.loads(Path("external.json").read_text())]
    thresholds = json.loads(Path("results/field.json").read_text())["thresholds"]
    z,_,keep,excluded = load_scans(paths)
    names = np.array([path.parent.name for path in paths])[keep]
    i,j = np.triu_indices(len(names),1)
    out = dict(total=len(paths),scored=len(keep),books=len(set(names)),excluded=excluded)
    for mode,x in z.items():
        out[mode] = report((1-x@x.T)[i,j],names[i]!=names[j],thresholds[mode])
    return out


if __name__=="__main__":
    Path("results/coverage.json").write_text(json.dumps(run(),indent=2)+"\n")
