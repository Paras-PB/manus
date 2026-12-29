"""CPU page fingerprint for single-volume comparisons without a neural forward pass."""
import cv2
import numpy as np
from PIL import ImageOps

from fingerprint import contour

cv2.setNumThreads(1)

LONG_SIDE = 1024
TILE = 128


def luminance(image, target=LONG_SIDE):
    """Decode grayscale at the cheapest native JPEG scale covering the target.

    draft() configures the decoder, so callers must use a freshly opened image.
    """
    w,h = image.size
    if min(h,w)<160:
        raise ValueError("Image is too small")
    if image.format=="JPEG":
        factor = min(1.,target/max(w,h))
        image.draft("L",(max(1,round(w*factor)),max(1,round(h*factor))))
    if image.getexif().get(274,1)!=1:
        image = ImageOps.exif_transpose(image)
    if image.mode!="L":
        image = image.convert("L")
    gray = np.asarray(image)
    zoom = min(target/max(gray.shape),1.6)
    if zoom!=1:
        interpolation = cv2.INTER_AREA if zoom<1 else cv2.INTER_LINEAR
        gray = cv2.resize(gray,None,fx=zoom,fy=zoom,interpolation=interpolation)
    h,w = gray.shape
    return gray[h//12:-h//12,w//12:-w//12]


def prepare(image):
    gray = luminance(image)
    if min(gray.shape)<TILE:
        raise ValueError("Too little page area")
    small = cv2.resize(gray,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
    envelope = cv2.morphologyEx(small,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
    bg = cv2.resize(cv2.GaussianBlur(envelope,(5,5),1.3),gray.shape[::-1])
    ink = 255-cv2.divide(gray,np.maximum(bg,1),scale=255)
    cdf = cv2.calcHist([ink],[0],None,[256],[0,256]).cumsum()
    q = int(np.searchsorted(cdf,.98*ink.size))
    if q<14:
        raise ValueError("Insufficient contrast or blank page")
    lut = np.clip((np.arange(256,dtype=np.float32)/q-.1)*300,0,255).astype(np.uint8)
    ink = cv2.LUT(ink,lut)
    # A centered, non-overlapping grid avoids counting the same edges twice.
    h,w = ink.shape
    ny,nx = h//TILE,w//TILE
    y,x = (h-ny*TILE)//2,(w-nx*TILE)//2
    grid = ink[y:y+ny*TILE,x:x+nx*TILE].reshape(ny,TILE,nx,TILE)
    tiles = grid.transpose(0,2,1,3).reshape(-1,TILE,TILE)
    mask = tiles>110
    density = mask.mean((1,2))
    valid = (density>.045)&(density<.44)&(mask.any(1).mean(1)>.45)
    if valid.sum()<6:
        raise ValueError("Fewer than six writing regions. Try Stroke contours for small crops")
    return tiles[valid]


def signature(tiles):
    code = contour(tiles).astype(np.float32)
    if np.linalg.norm(code)<.99:
        raise ValueError("Insufficient stroke evidence")
    return code


def fit_known(x,y):
    """Fit a forced A/B readout and an optional cutoff on separate references."""
    from decision import calibrate
    from fingerprint import fit_reference

    x = np.asarray(x,dtype=np.float32)
    y = np.asarray(y)
    if x.ndim!=2 or len(x)!=len(y) or len(x)<4 or not np.isfinite(x).all():
        raise ValueError("Supply at least two usable pages per hand")
    if len(np.unique(x,axis=0))!=len(x):
        raise ValueError("Duplicate reference signatures. Use distinct pages for each hand")
    classifier = fit_reference(x,y)
    if len(y)<8:
        return classifier,None
    i,j = np.triu_indices(len(y),1)
    cutoff,accuracy = calibrate((1-x@x.T)[i,j],y[i]!=y[j])
    if accuracy<=.5 or not 0<cutoff<1:
        return classifier,None
    return classifier,cutoff
