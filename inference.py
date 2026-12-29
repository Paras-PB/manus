"""Select a representation without repeating patch analysis or reference extraction."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from typing import Callable

import numpy as np

from fast_contour import signature
from fingerprint import contour


def load_metric(path=Path("models/metric.npz")):
    with np.load(path) as data:
        return {k:data[k] for k in data.files}


def load_quill_metric(path=Path("models/quill_metric.npz")):
    with np.load(path) as data:
        return {k:data[k] for k in data.files}


def _project_named(views, metric: dict, prefix: str) -> np.ndarray:
    from texture import project
    return project(views, {"weight": metric[f"{prefix}_weight"], "bias": metric[f"{prefix}_bias"]}).astype(np.float32)


def features(tiles,model,method,metric,need_reference=False):
    if method=="fast":
        code = signature(tiles)
        return code, code if need_reference else None
    if method=="quill":
        from quill import quill_signature
        code = np.asarray(quill_signature(tiles), dtype=np.float32)
        if np.linalg.norm(code)<1e-6:
            raise ValueError("Insufficient stroke evidence")
        return code, code if need_reference else None
    if method=="soft_lda":
        from quill import soft_orientation
        raw = soft_orientation(tiles)
        code = _project_named((raw,), metric, "soft")
        return code, raw if need_reference else None
    if method=="quill_lda":
        from quill import _quill_and_scale, _run_length_hist, soft_orientation
        vh = contour(tiles).astype(np.float32)
        vq, med_s = _quill_and_scale(tiles)
        vs = soft_orientation(tiles)
        vr = _run_length_hist(tiles, med_s).astype(np.float32)
        code = _project_named((vh, vq.astype(np.float32), vs, vr), metric, "quill")
        raw = np.concatenate((vh, vq.astype(np.float32), vs, vr))
        raw = (raw / max(float(np.linalg.norm(raw)), 1e-8)).astype(np.float32)
        return code, raw if need_reference else None
    if method=="joint":
        from texture import describe, project
        cnn,shape,stats = describe(model,tiles)
        code = project((cnn,shape,stats),metric)
    elif method=="shape":
        code = shape = contour(tiles).astype(np.float32)
        if need_reference:
            from encoder import encode
            cnn = encode(model,tiles)
    elif method=="cnn":
        from encoder import encode
        code = cnn = encode(model,tiles)
        if need_reference:
            shape = contour(tiles)
    else:
        raise ValueError(f"Unknown method {method}")
    if np.linalg.norm(code)<1e-6:
        raise ValueError("Insufficient stroke evidence")
    return code, np.r_[cnn,shape] if need_reference else None


def extract_batch(items, extract_fn: Callable, max_workers: int | None = None) -> list:
    """Run extraction in parallel threads while preserving exact input order."""
    seq = list(items)
    if max_workers is not None and max_workers < 1:
        raise ValueError("max_workers must be positive or None")
    if len(seq) <= 1 or max_workers == 1:
        return [extract_fn(item) for item in seq]
    workers = max_workers if max_workers is not None else min(len(seq), 6, max(1, os.cpu_count() or 1))
    if workers <= 1:
        return [extract_fn(item) for item in seq]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(extract_fn, seq))


def _contiguous_windows(indices: list[int]) -> list[list[int]]:
    if not indices:
        return []
    windows = [[indices[0]]]
    for idx in indices[1:]:
        if idx == windows[-1][-1] + 1:
            windows[-1].append(idx)
        else:
            windows.append([idx])
    return windows


def cascade_scan(
    count: int,
    stage1_scores: np.ndarray,
    stage2_embed_fn: Callable[[int], np.ndarray],
    radius: int = 2,
    z_thresh: float = 1.5,
    minimum: int = 2,
) -> dict:
    """Two-stage coarse-to-fine handover scan invoking stage 2 only near suspect cuts."""
    if count < 0 or radius < 0 or minimum < 1:
        raise ValueError("Invalid cascade_scan parameters")
    scores = np.asarray(stage1_scores, dtype=np.float64)
    if scores.shape != (count,):
        raise ValueError(f"Expected stage1_scores shape ({count},), got {scores.shape}")
    if count <= 1:
        return {
            "stage1_candidates": [],
            "evaluated_pages": [],
            "fraction_evaluated": 0.0,
            "refined_scores": {},
            "flagged": [],
        }

    active = scores[1:]
    med = float(np.median(active))
    mad = float(np.median(np.abs(active - med)))
    std = float(np.std(active))
    scale = max(1.4826 * mad, std * 0.25, 1e-6)
    cutoff = med + z_thresh * scale
    candidates = [int(i) for i in range(1, count) if scores[i] > cutoff]

    eval_set: set[int] = set()
    for cand in candidates:
        lo = max(0, cand - radius)
        hi = min(count - 1, cand + radius)
        eval_set.update(range(lo, hi + 1))
    evaluated = sorted(eval_set)
    if not evaluated:
        return {
            "stage1_candidates": candidates,
            "evaluated_pages": [],
            "fraction_evaluated": 0.0,
            "refined_scores": {},
            "flagged": [],
        }

    from decision import local_scores

    embeds = {idx: np.asarray(stage2_embed_fn(idx), dtype=np.float64) for idx in evaluated}
    refined_scores: dict[int, float] = {}
    for win in _contiguous_windows(evaluated):
        if len(win) < 2:
            continue
        zw = np.stack([embeds[idx] for idx in win])
        local = local_scores(zw)
        for pos in range(1, len(win)):
            refined_scores[win[pos]] = float(local[pos])

    flagged: list[int] = []
    if refined_scores:
        vals = np.array(list(refined_scores.values()), dtype=np.float64)
        if len(vals) >= 3:
            r_med = float(np.median(vals))
            r_mad = float(np.median(np.abs(vals - r_med)))
            r_std = float(np.std(vals))
            r_scale = max(1.4826 * r_mad, r_std * 0.25, 1e-6)
            r_cutoff = max(r_med + 2.5 * r_scale, r_med * 2.0, 0.05)
        else:
            r_cutoff = 0.05
        blocked: set[int] = set()
        for idx, val in sorted(refined_scores.items(), key=lambda kv: kv[1], reverse=True):
            if val <= r_cutoff:
                break
            if idx not in blocked:
                flagged.append(int(idx))
                blocked.update(range(idx - minimum + 1, idx + minimum))
        flagged.sort()

    return {
        "stage1_candidates": candidates,
        "evaluated_pages": evaluated,
        "fraction_evaluated": float(len(evaluated) / count),
        "refined_scores": refined_scores,
        "flagged": flagged,
    }
