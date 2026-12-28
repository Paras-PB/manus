"""Re-image the same held-out pages and count changes in verification decisions."""
import numpy as np
from PIL import Image, ImageOps
from encoder import encode, patches
from decision import report


def audit(model, rows, z, threshold):
    # Transform raw luminance BEFORE background estimation. No parameter fitting here.
    transformed, keep, rejected = [], [], []
    for i,row in enumerate(rows):
        with Image.open(row["path"]) as raw:
            im = ImageOps.exif_transpose(raw).convert("L")
            im.thumbnail((2400,3000))
            x = np.asarray(im,dtype=np.float32)/255
        shade = np.linspace(.70,1.,x.shape[1],dtype=np.float32)[None,:]
        altered = np.clip(255*(.12+.83*x**.76)*shade,0,255).astype(np.uint8)
        try:
            tile = patches(Image.fromarray(altered))
        except ValueError:
            rejected.append(i)
            continue
        transformed.append(encode(model,tile))
        keep.append(i)
    result = dict(total=len(rows),failed_preprocessing=len(rejected))
    if len(keep)<2:
        return result
    v = np.stack(transformed)
    q = z[keep]
    hands = np.array([rows[i]["writer"] for i in keep])
    a,b = np.triu_indices(len(q),1)
    old = 1-(q@q.T)[a,b]
    new = 1-(v@q.T)[a,b]
    alt = 1-(q@v.T)[a,b]
    result.update(
        original=report(old,hands[a]!=hands[b],threshold),
        one_page_altered=report(np.r_[new,alt],np.tile(hands[a]!=hands[b],2),threshold),
        decision_flip_rate=float(np.mean((np.r_[new,alt]>threshold)!=np.tile(old>threshold,2))),
        median_self_distance=float(np.median(1-(q*v).sum(1))))
    return result
