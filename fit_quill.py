"""Fit leak-free OOF-calibrated classical/hybrid discriminant projections on CATMuS train.

Uses 5-fold book-disjoint cross-validation strictly inside the pinned `train` split
(47 books, 235 pages) to choose ridge regularization and calibrate cosine thresholds.
Validation, test, and external panels remain completely untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from dataset import manifest
from decision import calibrate, pairs
from encoder import cache_page
from quill import (
    _quill_and_scale,
    _run_length_hist,
    prepare_adaptive,
    soft_orientation,
)
from fingerprint import contour
from texture import describe, fit, load_encoder, project


def _oof_calibrate(
    views: tuple[np.ndarray, ...],
    books: np.ndarray,
    ridge_grid: tuple[float, ...],
    folds: int = 5,
) -> tuple[float, float, float, float]:
    """Select ridge and cosine threshold using book-disjoint OOF pairs on train only."""
    uniq = np.sort(np.unique(books))
    book_fold = {b: idx % folds for idx, b in enumerate(uniq)}
    fold_ids = np.array([book_fold[b] for b in books])
    best: tuple[float, float, float, float] | None = None
    for ridge in ridge_grid:
        same_d, diff_d = [], []
        for f in range(folds):
            tr = fold_ids != f
            va = fold_ids == f
            params = fit([v[tr] for v in views], books[tr], ridge=ridge)
            z = project([v[va] for v in views], params)
            rows = [dict(writer=b, book=b) for b in books[va]]
            d, y = pairs(rows, z)
            same_d.append(d[~y])
            diff_d.append(d[y])
        all_d = np.concatenate(same_d + diff_d)
        all_y = np.r_[
            np.zeros(sum(len(a) for a in same_d), dtype=bool),
            np.ones(sum(len(a) for a in diff_d), dtype=bool),
        ]
        th, ba = calibrate(all_d, all_y)
        same_s = np.sort(np.concatenate(same_d))
        diff_a = np.concatenate(diff_d)
        auc = float(
            (np.searchsorted(same_s, diff_a, "left") + np.searchsorted(same_s, diff_a, "right")).mean()
            / (2.0 * len(same_s))
        )
        score = (auc, ba, ridge, th)
        if best is None or score[:2] > best[:2]:
            best = score
    assert best is not None
    return best


def main(out_path: Path = Path("models/quill_metric.npz")) -> None:
    rows = manifest("catmus.csv")
    known = json.loads(Path("catmus_subset.json").read_text())
    keys = {Path(r["path"]).relative_to("data/catmus").as_posix(): r["split"] for r in rows}
    if keys != known or any(r.get("target") != "book" for r in rows):
        raise ValueError("Expected the pinned book split from catmus.py")

    train_rows = [r for r in rows if r["split"] == "train"]
    books = np.array([r["book"] for r in train_rows])
    net = load_encoder()

    cnn_list, stats_list = [], []
    vh_list, vq_list, vs_list, vr_list = [], [], [], []
    for r in train_rows:
        t_ink1 = np.load(cache_page(r))
        cnn, _, st = describe(net, t_ink1)
        cnn_list.append(cnn)
        stats_list.append(st)
        with Image.open(r["path"]) as im:
            ta = prepare_adaptive(im)
        vh_list.append(contour(ta).astype(np.float32))
        vq, med_s = _quill_and_scale(ta)
        vq_list.append(vq.astype(np.float32))
        vs_list.append(soft_orientation(ta))
        vr_list.append(_run_length_hist(ta, med_s).astype(np.float32))

    cnn_a = np.stack(cnn_list)
    stats_a = np.stack(stats_list)
    vh_a = np.stack(vh_list)
    vq_a = np.stack(vq_list)
    vs_a = np.stack(vs_list)
    vr_a = np.stack(vr_list)

    saved: dict[str, np.ndarray] = {}
    specs = {
        "soft": ((vs_a,), (0.05, 0.1, 0.25, 0.5, 1.0)),
        "quill": ((vh_a, vq_a, vs_a, vr_a), (0.1, 0.25, 0.5, 1.0)),
        "joint_quill": ((cnn_a, stats_a, vh_a, vq_a, vs_a, vr_a), (0.1, 0.25, 0.5, 1.0)),
    }
    for name, (views, grid) in specs.items():
        auc, ba, ridge, th = _oof_calibrate(views, books, grid, folds=5)
        params = fit(views, books, ridge=ridge)
        saved[f"{name}_weight"] = params["weight"]
        saved[f"{name}_bias"] = params["bias"]
        saved[f"{name}_threshold"] = np.float32(th)
        saved[f"{name}_ridge"] = np.float32(ridge)
        print(f"{name:12s} ridge={ridge:.2f} OOF_AUC={auc:.4f} OOF_BA={ba:.4f} threshold={th:.5f}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **saved)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
