"""Compare ink contours independently of absolute page location or intensity."""
import cv2
import numpy as np


def contour(tiles):
    """Joint contour direction histograms at four arc distances, Hellinger mapped."""
    paths = []
    for tile in tiles:
        mask = cv2.GaussianBlur(tile,(3,3),.75)>110
        found,_ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_NONE)
        paths.extend(p for p in found if len(p)>=24)
    if not paths:
        return np.zeros(1024)
    # Pack individual closed paths into a single buffer. Wrap every offset
    # inside its own path so turns never cross letters or tiles.
    lengths = np.array([len(p) for p in paths],dtype=np.int32)
    size = np.repeat(lengths,lengths)
    end = np.repeat(lengths.cumsum(dtype=np.int32),lengths)
    i = np.arange(len(end),dtype=np.int32)
    def ahead(offset):
        return np.where(i+offset>=end, i+offset-size, i+offset)
    xy = np.concatenate(paths)[:,0].astype(np.float32)
    behind = np.where(i-2<end-size,i-2+size,i-2)
    dx,dy = (xy[ahead(2)]-xy[behind]).T
    keep = ((xy>2)&(xy<tiles.shape[-1]-3)).all(axis=1)
    angle = (np.arctan2(dy,dx)*(16/np.pi))%16
    a = np.rint(angle).astype(np.int32)%16
    hist = np.empty((4,256))
    for j,offset in enumerate((3,6,10,16)):
        k = ahead(offset)
        hist[j] = np.bincount((16*a+a[k])[keep & keep[k]],minlength=256)
    h = np.sqrt(hist.ravel())
    return h/max(np.linalg.norm(h),1e-9)


def fuse(*views):
    """Equalize typical within-volume distance before combining views."""
    centered = [x-x.mean(0) for x in views]
    return np.hstack([x/max(np.linalg.norm(x),1e-8) for x in centered])


def strongest(z, minimum=4, permutations=999, seed=42):
    """Best single split by reduction in squared error, calibrated against reordered leaves.

    Keep adjacent pairs together for the permutation reference distribution. The score
    uses every eligible split including odd boundaries. The null assumes exchangeable
    two-page blocks and cannot distinguish writing changes from other ordered drift.
    """
    n = len(z)
    if minimum<1 or n<2*minimum:
        raise ValueError("Need at least two full segments")
    z = z.astype(np.float64)
    z -= z.mean(axis=0)
    z /= max(np.linalg.norm(z),1e-12)
    cuts = np.arange(minimum,n-minimum+1)
    def scores(x):
        prefix = x.cumsum(0)[cuts-1]
        return np.einsum("ij,ij->i",prefix,prefix)*n/(cuts*(n-cuts))
    curve = scores(z)
    i = int(curve.argmax())
    rng = np.random.default_rng(seed)
    above = 0
    blocks = np.arange(n//2)*2
    for _ in range(permutations):
        first = rng.permutation(blocks)
        order = np.column_stack([first,first+1]).ravel()
        if n%2:
            order = np.append(order,n-1)
        above += int(scores(z[order]).max()>=curve[i]-1e-12)
    return dict(index=int(cuts[i]),variance_explained=float(curve[i]),
                permutation_tail=(1+above)/(1+permutations))


def fit_reference(x,y):
    """Fit a regularized two-hand linear readout on equal-size labelled sets."""
    if set(y)!={0,1} or sum(y)*2!=len(y):
        raise ValueError("Supply the same number of examples from each of two hands")
    center = x.mean(0)
    delta = x-center
    gram = delta@delta.T
    penalty = max(np.trace(gram)/len(y),1e-8)
    weights = delta.T@np.linalg.solve(gram+penalty*np.eye(len(y)),2*y-1)
    return weights, float(-center@weights)


def fit_combined(codes, contours, labels):
    """Train a linear readout in the original feature coordinates."""
    scales = []
    for view in (codes,contours):
        radius = max(np.linalg.norm(view-view.mean(0)),1e-8)
        scales.extend([radius]*view.shape[1])
    w,b = fit_reference(np.hstack([codes,contours])/scales,labels)
    return w/scales,b
