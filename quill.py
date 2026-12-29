"""CPU palaeography descriptor, adaptive preprocessing, and line handover detector."""
import cv2
import numpy as np
from PIL import Image, ImageOps

from decision import mmd_scores, pelt
from fingerprint import contour

# Single-threaded OpenCV avoids severe thread-barrier overhead on 128x128 tiles
# and prevents oversubscription inside ThreadPoolExecutor batch extraction.
cv2.setNumThreads(1)

LONG_SIDE = 1024
TILE_SIZE = 128
MAX_STROKE_WIDTH = 28
DESCRIPTOR_DIM = 1024 + 128 + 64 + 64
# Weight soft orientation higher (1.5) because a dense 16-bin unsigned histogram
# has ~5-6x smaller angular variance than sparse 1024-D hinge or 128-D quill histograms.
VIEW_WEIGHTS = (1.0, 0.7, 1.5, 0.6)


def _percentile_cdf(img: np.ndarray, q: float) -> float:
    """Linearly interpolated quantile from a 256-bin uint8 histogram CDF."""
    cdf = cv2.calcHist([img], [0], None, [256], [0, 256]).cumsum()
    rank = float(q) * (img.size - 1)
    idx = int(rank)
    lo, hi = np.searchsorted(cdf, [idx, idx + 1], side="right")
    return float(lo + (hi - lo) * (rank - idx))


def _background_ink(gray: np.ndarray, close_size: int = 13, blur_size: int = 7, sigma: float = 2.0) -> np.ndarray:
    """Divide out slow paper shading estimated via coarse morphological closing."""
    h, w = gray.shape
    sh = max(16, h // 4)
    sw = max(16, w // 4)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    kernel = np.ones((close_size, close_size), np.uint8)
    envelope = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    envelope = cv2.GaussianBlur(envelope, (blur_size, blur_size), sigma)
    bg = cv2.resize(envelope, (w, h))
    return 255 - cv2.divide(gray, np.maximum(bg, 1), scale=255)


def _adaptive_crop(gray: np.ndarray) -> np.ndarray:
    """Crop tightly to the coarse text block, falling back gently to a 5% margin."""
    h, w = gray.shape
    fallback = gray[h // 20 : h - h // 20, w // 20 : w - w // 20]
    sh = max(16, h // 4)
    sw = max(16, w // 4)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    ink_s = _background_ink(small, close_size=11, blur_size=5, sigma=1.3)
    # Use the 99.5th percentile so sparse pages with huge margins still register ink.
    q_hi = _percentile_cdf(ink_s, 0.995)
    if q_hi < 14.0:
        return fallback

    thr = max(14.0, 0.28 * q_hi)
    active = (ink_s > thr).astype(np.float32)
    row_mean = active.mean(axis=1)
    col_mean = active.mean(axis=0)
    # Ignore solid dark scanner borders when computing text-body extent.
    clean_rows = row_mean <= 0.80
    clean_cols = col_mean <= 0.80
    if not clean_rows.any() or not clean_cols.any():
        return fallback
    row_profile = np.where(clean_rows, row_mean, 0.0)
    col_profile = np.where(clean_cols, col_mean, 0.0)
    smooth_k = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float32) / 9.0
    r_prof = np.convolve(row_profile, smooth_k, mode="same")
    c_prof = np.convolve(col_profile, smooth_k, mode="same")
    r_max = float(r_prof.max())
    c_max = float(c_prof.max())
    if r_max <= 0.0 or c_max <= 0.0:
        return fallback

    rs = np.flatnonzero(r_prof > max(0.015, 0.12 * r_max))
    cs = np.flatnonzero(c_prof > max(0.015, 0.12 * c_max))
    if rs.size == 0 or cs.size == 0:
        return fallback

    pad_r = max(2, int(round(0.03 * sh)))
    pad_c = max(2, int(round(0.03 * sw)))
    r0 = max(0, int(rs[0]) - pad_r)
    r1 = min(sh, int(rs[-1]) + 1 + pad_r)
    c0 = max(0, int(cs[0]) - pad_c)
    c1 = min(sw, int(cs[-1]) + 1 + pad_c)

    if (r1 - r0) < 0.40 * sh or (c1 - c0) < 0.40 * sw:
        return fallback
    if float(active[r0:r1, c0:c1].mean()) < 0.008:
        return fallback

    y0 = int(np.floor(r0 * h / sh))
    y1 = int(np.ceil(r1 * h / sh))
    x0 = int(np.floor(c0 * w / sw))
    x1 = int(np.ceil(c1 * w / sw))
    cropped = gray[y0:y1, x0:x1]
    if min(cropped.shape) < 64:
        return fallback
    return cropped


def normalize_ink(image: Image.Image, target: int = LONG_SIDE) -> np.ndarray:
    """Return contrast-normalized uint8 ink map without mutating caller's image."""
    w, h = image.size
    if min(h, w) < 120:
        raise ValueError("Image is too small")
    work = ImageOps.exif_transpose(image) if image.getexif().get(274, 1) != 1 else image
    if work.mode != "L":
        work = work.convert("L")
    gray = np.asarray(work, dtype=np.uint8)
    h, w = gray.shape
    if min(h, w) < 120:
        raise ValueError("Image is too small")
    zoom = min(float(target) / max(h, w), 1.6)
    if zoom != 1.0:
        interp = cv2.INTER_AREA if zoom < 1.0 else cv2.INTER_LINEAR
        gray = cv2.resize(gray, None, fx=zoom, fy=zoom, interpolation=interp)

    gray = _adaptive_crop(gray)
    ink = _background_ink(gray, close_size=13, blur_size=7, sigma=2.0)
    contrast = _percentile_cdf(ink, 0.98)
    if contrast < 14.0:
        raise ValueError("Insufficient contrast or blank page")
    lut = np.clip((np.arange(256, dtype=np.float32) / contrast - 0.10) * 300.0, 0, 255).astype(np.uint8)
    return cv2.LUT(ink, lut)


def _split_tall_band(
    smooth: np.ndarray,
    start: int,
    end: int,
    min_height: int,
    max_height: float,
) -> list[tuple[int, int]]:
    """Recursively split merged multi-line bands at deep horizontal valleys."""
    if (end - start) <= max_height or (end - start) < 2 * min_height:
        return [(start, end)]
    inner = smooth[start + min_height : end - min_height + 1]
    if inner.size == 0:
        return [(start, end)]
    band_peak = float(smooth[start:end].max())
    rel_min = int(np.argmin(inner))
    if float(inner[rel_min]) >= 0.55 * band_peak:
        return [(start, end)]
    split = start + min_height + rel_min
    return (
        _split_tall_band(smooth, start, split, min_height, max_height)
        + _split_tall_band(smooth, split, end, min_height, max_height)
    )


def extract_lines(
    ink: np.ndarray,
    min_height: int = 18,
    max_lines: int = 64,
) -> list[np.ndarray]:
    """Extract horizontal text-line strips in reading order from a normalized ink map."""
    if ink.ndim != 2 or ink.size == 0 or min_height < 1 or max_lines < 1:
        raise ValueError("Invalid ink map or line extraction parameters")
    mask = ink > 90
    proj = mask.mean(axis=1).astype(np.float32)
    if float(proj.max()) < 0.005:
        return []

    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float32) / 9.0
    smooth = np.convolve(proj, kernel, mode="same")
    pos = smooth[smooth > 0.0]
    peak = float(np.percentile(pos, 90)) if pos.size else float(smooth.max())
    thr = max(0.008, 0.12 * peak)

    active = smooth > thr
    padded = np.r_[False, active, False]
    edges = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)
    spans = [(int(s), int(e)) for s, e in edges]
    if not spans:
        return []

    # Merge tiny inter-dot/ascender gaps before dropping isolated specks.
    tiny_gap = max(2, int(0.08 * min_height))
    merged: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        ps, pe = merged[-1]
        if (s - pe) <= tiny_gap:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    # Fold small slivers into an adjacent substantial span when close.
    sliver_h = max(4, min_height // 3)
    near_gap = max(2, min_height // 2)
    cleaned: list[tuple[int, int]] = []
    for s, e in merged:
        if (e - s) < sliver_h and cleaned and (s - cleaned[-1][1]) < near_gap:
            cleaned[-1] = (cleaned[-1][0], e)
        else:
            cleaned.append((s, e))
    # Also attach a leading sliver if the next span is close.
    if len(cleaned) >= 2 and (cleaned[0][1] - cleaned[0][0]) < sliver_h:
        if (cleaned[1][0] - cleaned[0][1]) < near_gap:
            cleaned[1] = (cleaned[0][0], cleaned[1][1])
            cleaned.pop(0)

    tall = [e - s for s, e in cleaned if (e - s) >= min_height]
    if tall:
        med_h = float(np.median(tall))
        split_spans: list[tuple[int, int]] = []
        for s, e in cleaned:
            split_spans.extend(_split_tall_band(smooth, s, e, min_height, 2.5 * med_h))
    else:
        split_spans = cleaned

    h, w = ink.shape
    min_span_w = max(min_height, int(0.15 * w))
    lines: list[np.ndarray] = []
    for s, e in split_spans:
        if (e - s) < min_height:
            continue
        strip_mask = mask[s:e]
        if float(strip_mask.mean()) < 0.01:
            continue
        cols = np.flatnonzero(strip_mask.any(axis=0))
        if cols.size == 0 or (int(cols[-1]) - int(cols[0]) + 1) < min_span_w:
            continue
        pad_x = max(8, (e - s) // 4)
        pad_y = max(2, (e - s) // 12)
        y0 = max(0, s - pad_y)
        y1 = min(h, e + pad_y)
        x0 = max(0, int(cols[0]) - pad_x)
        x1 = min(w, int(cols[-1]) + 1 + pad_x)
        lines.append(ink[y0:y1, x0:x1].astype(np.uint8, copy=True))

    if len(lines) > max_lines:
        ids = np.linspace(0, len(lines) - 1, max_lines).round().astype(int)
        lines = [lines[int(i)] for i in ids]
    return lines


def prepare_adaptive(
    image: Image.Image,
    target: int = LONG_SIDE,
    max_tiles: int = 32,
    tile_size: int = TILE_SIZE,
) -> np.ndarray:
    """Normalize ink, estimate script scale gently, and select valid text tiles."""
    if tile_size < 32 or max_tiles < 1:
        raise ValueError("Invalid tile configuration")
    ink = normalize_ink(image, target=target)
    if min(ink.shape) < tile_size:
        raise ValueError("Too little page area")

    # Mildly normalize extreme character heights while filtering ruling lines and stains.
    mask_u8 = (ink > 110).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8)
    if stats.shape[0] > 1:
        _, _, widths, heights, areas = stats[1:].T
        ok = (heights >= 8) & (heights < 120) & (widths >= 3) & (widths < heights * 5) & (areas >= 25)
        if int(ok.sum()) >= 12:
            med_h = float(np.median(heights[ok]))
            factor = float(np.clip(28.0 / med_h, 0.7, 1.5))
            max_dim = int(round(target * 1.6))
            factor = min(factor, float(max_dim) / max(ink.shape))
            if factor * min(ink.shape) >= tile_size and abs(factor - 1.0) > 0.05:
                interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
                ink = cv2.resize(ink, None, fx=factor, fy=factor, interpolation=interp)

    step = tile_size // 2
    nr, nc = ink.shape[0] // step, ink.shape[1] // step
    if min(nr, nc) < 2:
        raise ValueError("Too few text regions")
    region = (ink[: nr * step, : nc * step] > 110).astype(np.uint8)
    sums = cv2.integral(region)[::step, ::step]
    density = (sums[2:, 2:] - sums[2:, :-2] - sums[:-2, 2:] + sums[:-2, :-2]) / float(tile_size * tile_size)
    rows = region.reshape(nr, step, -1).max(axis=1)
    widths_cov = (rows[1:] | rows[:-1]).reshape(nr - 1, nc, step).sum(axis=2)
    coverage = (widths_cov[:, 1:] + widths_cov[:, :-1]) / float(tile_size)

    y, x = np.nonzero((density > 0.045) & (density < 0.44) & (coverage > 0.45))
    if len(y) < 6:
        y_rel, x_rel = np.nonzero((density > 0.025) & (density < 0.55) & (coverage > 0.25))
        if len(y_rel) > len(y):
            y, x = y_rel, x_rel
    if len(y) < 6:
        y_loose, x_loose = np.nonzero((density > 0.012) & (density < 0.65))
        if len(y_loose) > len(y):
            y, x = y_loose, x_loose
    if len(y) < 3:
        raise ValueError("Too few text regions")

    ids = np.linspace(0, len(y) - 1, min(max_tiles, len(y))).round().astype(int)
    tiles = np.stack([ink[int(i) : int(i) + tile_size, int(j) : int(j) + tile_size] for i, j in zip(y[ids] * step, x[ids] * step)])
    return tiles.astype(np.uint8, copy=False)


def _norm_sqrt_l2(hist: np.ndarray) -> np.ndarray:
    """Apply signed-sqrt power normalization and L2-normalize."""
    h = np.asarray(hist, dtype=np.float64).ravel()
    s = np.sign(h) * np.sqrt(np.abs(h))
    n = float(np.linalg.norm(s))
    return s / n if n > 1e-12 else np.zeros_like(s)


def _runs_along_last_axis(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return lengths of complete interior True and False runs along the last axis."""
    b = bits.reshape(-1, bits.shape[-1])
    chg = b[:, 1:] != b[:, :-1]
    row_idx, pos = np.nonzero(chg)
    if row_idx.size < 2:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty
    same_row = row_idx[1:] == row_idx[:-1]
    if not same_row.any():
        empty = np.empty(0, dtype=np.int32)
        return empty, empty
    lengths = (pos[1:][same_row] - pos[:-1][same_row]).astype(np.float32)
    vals = b[row_idx[:-1][same_row], pos[:-1][same_row] + 1]
    return lengths[vals], lengths[~vals]


def _quill_and_scale(tiles: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute stroke-width x edge-tangent histogram and median stroke scale."""
    erode_k = np.ones((3, 3), np.uint8)
    # 1px steps through 8px, then <=1.25x steps up to 28px (finer than the 1.41x log2 bins).
    steps = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20, 24, MAX_STROKE_WIDTH], dtype=np.float32)
    step_widths = steps
    all_angles: list[np.ndarray] = []
    all_widths: list[np.ndarray] = []
    all_ridge_dt: list[np.ndarray] = []

    for tile in tiles:
        blur = cv2.GaussianBlur(tile, (3, 3), 0.75)
        mask = (blur > 100).astype(np.uint8)
        if int(mask.sum()) < 16:
            continue
        dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        ridge = (dt > 0.0) & (dt >= cv2.dilate(dt, erode_k))
        if ridge.any():
            all_ridge_dt.append(dt[ridge])

        eroded = cv2.erode(mask, erode_k)
        border = (mask > 0) & (eroded == 0)
        border[:2, :] = False
        border[-2:, :] = False
        border[:, :2] = False
        border[:, -2:] = False
        by, bx = np.nonzero(border)
        if by.size == 0:
            continue

        # Smooth mask in uint8 (0..255) so Scharr normals stay fast and geometric.
        mask_s = cv2.GaussianBlur(mask * 255, (3, 3), 0.75)
        gx = cv2.Scharr(mask_s, cv2.CV_32F, 1, 0)[by, bx]
        gy = cv2.Scharr(mask_s, cv2.CV_32F, 0, 1)[by, bx]
        mag = np.hypot(gx, gy)
        good = mag > 63.75
        if not good.any():
            continue
        by, bx, gx, gy, mag = by[good], bx[good], gx[good], gy[good], mag[good]
        nx, ny = gx / mag, gy / mag

        h, w = mask.shape
        py = np.clip(np.rint(by[:, None] + ny[:, None] * steps[None, :]).astype(np.int32), 0, h - 1)
        px = np.clip(np.rint(bx[:, None] + nx[:, None] * steps[None, :]).astype(np.int32), 0, w - 1)
        exited = mask[py, px] == 0
        has_exit = exited.any(axis=1)
        if not has_exit.any():
            continue
        widths = step_widths[np.argmax(exited[has_exit], axis=1)]
        theta = cv2.phase(gy[has_exit], -gx[has_exit], angleInDegrees=False).ravel() % np.pi
        all_angles.append(theta.astype(np.float32))
        all_widths.append(widths)

    if not all_widths:
        fallback = 2.0 * float(np.median(np.concatenate(all_ridge_dt))) if all_ridge_dt else 1.0
        return np.zeros(128, dtype=np.float64), max(fallback, 1.0)

    angles = np.concatenate(all_angles)
    widths = np.concatenate(all_widths)
    med_w = max(float(np.median(widths)), 1.0)
    rel_w = np.maximum(widths / med_w, 1e-4)
    a_bin = np.floor(angles * (16.0 / np.pi)).astype(np.int32) % 16
    w_bin = np.clip(np.floor((np.log2(rel_w) + 2.0) * 2.0).astype(np.int32), 0, 7)
    hist = np.bincount(a_bin * 8 + w_bin, minlength=128)
    med_stroke = 2.0 * float(np.median(np.concatenate(all_ridge_dt))) if all_ridge_dt else med_w
    return _norm_sqrt_l2(hist), max(med_stroke, 1.0)


def _soft_orientation(tiles: np.ndarray) -> np.ndarray:
    """Multi-scale unthresholded grayscale Scharr tangent histograms."""
    hists = np.zeros((2, 2, 16), dtype=np.float64)
    # 16 bins spanning [0, 180) degrees (unsigned tangent modulo 180 deg).
    inv_bin = 16.0 / 180.0
    for tile in tiles:
        if min(tile.shape) < 8:
            continue
        # Fine scale: explicit 3x3/5x5 kernels avoid OpenCV's slow auto-sized float blurs.
        fine = cv2.GaussianBlur(tile, (3, 3), 0.75)
        # Coarse scale: 2x area downsample matches sigma~2.0 at 1/4 the pixels.
        coarse_w = max(6, tile.shape[1] // 2)
        coarse_h = max(6, tile.shape[0] // 2)
        coarse = cv2.resize(tile, (coarse_w, coarse_h), interpolation=cv2.INTER_AREA)
        coarse = cv2.GaussianBlur(coarse, (3, 3), 0.8)

        for s_idx, img in enumerate((fine, coarse)):
            gx = cv2.Scharr(img, cv2.CV_32F, 1, 0)
            gy = cv2.Scharr(img, cv2.CV_32F, 0, 1)
            mag, deg = cv2.cartToPolar(gy, -gx, angleInDegrees=True)
            jxx = cv2.boxFilter(gx * gx, -1, (5, 5), borderType=cv2.BORDER_REFLECT_101)
            jyy = cv2.boxFilter(gy * gy, -1, (5, 5), borderType=cv2.BORDER_REFLECT_101)
            jxy = cv2.boxFilter(gx * gy, -1, (5, 5), borderType=cv2.BORDER_REFLECT_101)
            coh = cv2.magnitude(jxx - jyy, 2.0 * jxy) / np.maximum(jxx + jyy, 1e-6)

            d_in = deg[2:-2, 2:-2].ravel()
            m_in = mag[2:-2, 2:-2].ravel()
            c_in = coh[2:-2, 2:-2].ravel()
            bins = (d_in * inv_bin).astype(np.int32) & 15
            hists[s_idx, 0] += np.bincount(bins, weights=m_in, minlength=16)
            hists[s_idx, 1] += np.bincount(bins, weights=m_in * c_in, minlength=16)
    return _norm_sqrt_l2(hists)


def soft_orientation(tiles: np.ndarray) -> np.ndarray:
    """Compact 64-D unit-norm grayscale Scharr orientation descriptor (no binarization)."""
    arr = np.asarray(tiles, dtype=np.uint8)
    if arr.ndim != 3:
        raise ValueError("Expected 3D tile array of shape (K, H, W)")
    if arr.shape[0] == 0:
        return np.zeros(64, dtype=np.float32)
    return _soft_orientation(arr).astype(np.float32)


def _run_length_hist(tiles: np.ndarray, med_stroke: float) -> np.ndarray:
    """Scale-normalized horizontal and vertical ink/gap run-length histograms."""
    masks = np.stack([cv2.GaussianBlur(t, (3, 3), 0.75) > 100 for t in tiles])
    h_ink, h_gap = _runs_along_last_axis(masks)
    v_ink, v_gap = _runs_along_last_axis(masks.transpose(0, 2, 1))
    scale = max(float(med_stroke), 1.0)
    parts = []
    for runs in (h_ink, h_gap, v_ink, v_gap):
        if runs.size:
            log_rel = np.log2(np.maximum(runs / scale, 1e-4))
            bins = np.clip(np.floor((log_rel + 2.0) * (16.0 / 7.0)).astype(np.int32), 0, 15)
            parts.append(np.bincount(bins, minlength=16))
        else:
            parts.append(np.zeros(16, dtype=np.int64))
    return _norm_sqrt_l2(np.concatenate(parts))


def quill_hinge(tiles: np.ndarray) -> np.ndarray:
    """Compute the 1280-D multi-view palaeography descriptor for a stack of tiles.

    Views (each independently power- and L2-normalized, then weighted):
      - Contour Hinge (1024-D, w=1.0): proven cross-volume anchor.
      - Quill width x tangent (128-D, w=0.7): nib cut angle and pressure contrast.
      - Soft Scharr orientation (64-D, w=1.5): faint hairlines without binarization,
        scaled up to offset its smaller dense-histogram angular variance.
      - Run-length histograms (64-D, w=0.6): scale-normalized stroke/gap texture.
    """
    arr = np.asarray(tiles, dtype=np.uint8)
    if arr.ndim != 3:
        raise ValueError("Expected 3D tile array of shape (K, H, W)")
    if arr.shape[0] == 0:
        return np.zeros(DESCRIPTOR_DIM, dtype=np.float32)

    # fingerprint.contour() already applies sqrt Hellinger mapping and L2 norm.
    v_hinge = np.asarray(contour(arr), dtype=np.float64)
    hn = float(np.linalg.norm(v_hinge))
    v_hinge = v_hinge / hn if hn > 1e-12 else np.zeros(1024, dtype=np.float64)

    v_quill, med_stroke = _quill_and_scale(arr)
    v_soft = _soft_orientation(arr)
    v_runs = _run_length_hist(arr, med_stroke)

    w_h, w_q, w_s, w_r = VIEW_WEIGHTS
    fused = np.concatenate((w_h * v_hinge, w_q * v_quill, w_s * v_soft, w_r * v_runs))
    norm = float(np.linalg.norm(fused))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.zeros(DESCRIPTOR_DIM, dtype=np.float32)
    return (fused / norm).astype(np.float32)


def quill_signature(tiles: np.ndarray) -> np.ndarray:
    """Return a validated unit-norm 1280-D descriptor or raise on blank tiles."""
    code = quill_hinge(tiles)
    if not np.isfinite(code).all() or float(np.linalg.norm(code)) < 0.99:
        raise ValueError("Insufficient stroke evidence")
    return code


def quill_line_signature(line: np.ndarray) -> np.ndarray:
    """Compute a 1280-D descriptor for one 2D text-line strip without warping."""
    arr = np.asarray(line, dtype=np.uint8)
    if arr.ndim != 2 or arr.size == 0 or min(arr.shape) < 8:
        return np.zeros(DESCRIPTOR_DIM, dtype=np.float32)
    if int((arr > 90).sum()) < 16:
        return np.zeros(DESCRIPTOR_DIM, dtype=np.float32)

    h, w = arr.shape
    if h > TILE_SIZE:
        scale = float(TILE_SIZE) / h
        new_w = max(8, int(round(w * scale)))
        arr = cv2.resize(arr, (new_w, TILE_SIZE), interpolation=cv2.INTER_AREA)
        h, w = arr.shape

    # Zero-pad vertically instead of reflecting so stroke angles are never mirrored.
    if h < TILE_SIZE:
        top = (TILE_SIZE - h) // 2
        bottom = TILE_SIZE - h - top
        arr = np.pad(arr, ((top, bottom), (0, 0)), mode="constant", constant_values=0)

    if w <= TILE_SIZE:
        left = (TILE_SIZE - w) // 2
        right = TILE_SIZE - w - left
        chunk = np.pad(arr, ((0, 0), (left, right)), mode="constant", constant_values=0)
        return quill_hinge(chunk[None])

    step = TILE_SIZE // 2
    starts = list(range(0, w - TILE_SIZE + 1, step))
    if starts[-1] != w - TILE_SIZE:
        starts.append(w - TILE_SIZE)
    chunks = [arr[:, s : s + TILE_SIZE] for s in starts if int((arr[:, s : s + TILE_SIZE] > 90).sum()) >= 16]
    if not chunks:
        return np.zeros(DESCRIPTOR_DIM, dtype=np.float32)
    return quill_hinge(np.stack(chunks))


def line_handover(lines: list[np.ndarray], minimum: int = 3) -> dict:
    """Locate a likely intra-page scribe handover across ordered text-line strips."""
    if minimum < 1:
        raise ValueError("minimum must be positive")
    kept: list[int] = []
    sigs: list[np.ndarray] = []
    for idx, line in enumerate(lines):
        sig = quill_line_signature(line)
        if np.isfinite(sig).all() and float(np.linalg.norm(sig)) >= 0.99:
            kept.append(idx)
            sigs.append(sig)

    scores = np.zeros(len(lines), dtype=np.float64)
    if len(kept) < 2 * minimum:
        return {"index": None, "scores": scores, "cuts": [], "kept": kept}

    z = np.stack(sigs).astype(np.float64)
    local_mmd = mmd_scores(z, window=minimum)
    _, local_cuts = pelt(z, minimum=minimum)

    for k in range(1, len(kept)):
        scores[kept[k]] = local_mmd[k]
    cuts = [kept[c] for c in local_cuts]

    interior_cuts = [c for c in local_cuts if minimum <= c <= len(kept) - minimum]
    if interior_cuts:
        best_local = max(interior_cuts, key=lambda c: float(local_mmd[c]))
    else:
        window_slice = local_mmd[minimum : len(kept) - minimum + 1]
        best_local = minimum + int(np.argmax(window_slice))

    return {
        "index": int(kept[best_local]),
        "scores": scores,
        "cuts": cuts,
        "kept": kept,
    }
