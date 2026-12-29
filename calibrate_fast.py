"""Use the pinned seven CATMuS validation books to calibrate fast contours."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from decision import calibrate, pairs
from fast_contour import LONG_SIDE, prepare, signature


def fit_threshold():
    subset = json.loads(Path("catmus_subset.json").read_text())
    rows,codes = [],[]
    for filename,split in subset.items():
        if split!="val":
            continue
        path = Path("data/catmus")/filename
        with Image.open(path) as image:
            codes.append(signature(prepare(image)))
        rows.append(dict(writer=path.parent.name,book=path.parent.name))
    threshold,accuracy = calibrate(*pairs(rows,np.stack(codes)))
    return dict(long_side=LONG_SIDE,threshold=threshold,calibration_pages=len(rows),
                calibration_books=len({r["book"] for r in rows}),calibration_ba=accuracy)


if __name__=="__main__":
    result = fit_threshold()
    Path("models/fast.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
