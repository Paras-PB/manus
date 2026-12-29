"""Reproducible ablation benchmark for Manus upgrades.

Works fully offline using models/example.npz and deterministic synthetic suites.
Optionally evaluates real CATMuS external panels when images are present locally.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from decision import calibrate, local_scores, report, scan, sustained
from encoder import build_encoder
from fast_contour import prepare as prepare_fast
from fast_contour import signature as fast_signature
from fingerprint import strongest
from inference import cascade_scan, extract_batch, features, load_metric
from texture import load_encoder


def _try_import_track_a():
    extras = {}
    try:
        from decision import mmd_scores, pelt, whiten_in_book

        extras["mmd_scores"] = mmd_scores
        extras["pelt"] = pelt
        extras["whiten_in_book"] = whiten_in_book
    except ImportError:
        pass
    try:
        from quill import prepare_adaptive, quill_signature

        extras["prepare_adaptive"] = prepare_adaptive
        extras["quill_signature"] = quill_signature
    except ImportError:
        pass
    return extras


def _adaptive_mmd_cuts(scores: np.ndarray, minimum: int = 2, z_thresh: float = 2.5) -> list[int]:
    if len(scores) <= 1:
        return []
    active = scores[1:]
    med = float(np.median(active))
    mad = float(np.median(np.abs(active - med)))
    std = float(np.std(active))
    scale = max(1.4826 * mad, std * 0.25, 1e-6)
    cutoff = med + z_thresh * scale
    blocked: set[int] = set()
    cuts: list[int] = []
    for idx in np.argsort(-scores):
        if idx == 0 or scores[idx] <= cutoff:
            continue
        if int(idx) not in blocked:
            cuts.append(int(idx))
            blocked.update(range(int(idx) - minimum + 1, int(idx) + minimum))
    return sorted(cuts)


def _labels_from_cuts(n: int, cuts: list[int]) -> list[int]:
    labels = [0] * n
    group = 0
    cut_set = set(cuts)
    for i in range(n):
        if i in cut_set:
            group += 1
        labels[i] = group
    return labels


def _cuts_from_labels(labels) -> list[int]:
    arr = np.asarray(labels)
    return (np.flatnonzero(np.diff(arr)) + 1).tolist()


def benchmark_example(extras: dict) -> dict:
    """Compare representations and detectors on the bundled 8-page BnF sample."""
    model = load_encoder(Path("models/catmus.pt"))
    ck = torch.load("models/catmus.pt", map_location="cpu", weights_only=True)
    metric = load_metric(Path("models/metric.npz"))
    with np.load("models/example.npz") as data:
        tiles = data["tiles"]
        names = [str(n) for n in data["names"]]

    methods = ["cnn", "shape", "joint"]
    if "quill_signature" in extras:
        methods.append("quill")

    thresholds = {
        "cnn": float(ck["threshold"]),
        "shape": float(metric["shape"]),
        "joint": float(metric["joint"]),
    }

    results: dict = {"pages": len(tiles), "names": names, "expected_cuts": [2, 6], "methods": {}}
    for method in methods:
        t0 = time.perf_counter()
        z = np.stack([features(t, model, method, metric)[0] for t in tiles])
        feat_ms = (time.perf_counter() - t0) * 1000.0
        best = strongest(z, minimum=2, permutations=0)
        det: dict = {}

        cutoff = thresholds.get(method)
        if cutoff is not None:
            t1 = time.perf_counter()
            lbl, _ = scan(z, cutoff, minimum=2)
            det["scan"] = {
                "labels": [int(v) for v in lbl],
                "cuts": _cuts_from_labels(lbl),
                "latency_ms": round((time.perf_counter() - t1) * 1000.0, 3),
            }
            t1 = time.perf_counter()
            lbl_s = sustained(z, cutoff, minimum=2)
            det["sustained"] = {
                "labels": [int(v) for v in lbl_s],
                "cuts": _cuts_from_labels(lbl_s),
                "latency_ms": round((time.perf_counter() - t1) * 1000.0, 3),
            }
        else:
            raw = local_scores(z)
            active = raw[1:]
            med = float(np.median(active))
            mad = float(np.median(np.abs(active - med)))
            auto_cut = max(med + 2.5 * 1.4826 * mad, med * 1.5, 1e-4)
            t1 = time.perf_counter()
            lbl, _ = scan(z, auto_cut, minimum=2)
            det["scan"] = {
                "labels": [int(v) for v in lbl],
                "cuts": _cuts_from_labels(lbl),
                "threshold": round(auto_cut, 5),
                "threshold_source": "adaptive_mad",
                "latency_ms": round((time.perf_counter() - t1) * 1000.0, 3),
            }
            t1 = time.perf_counter()
            lbl_s = sustained(z, auto_cut, minimum=2)
            det["sustained"] = {
                "labels": [int(v) for v in lbl_s],
                "cuts": _cuts_from_labels(lbl_s),
                "threshold": round(auto_cut, 5),
                "threshold_source": "adaptive_mad",
                "latency_ms": round((time.perf_counter() - t1) * 1000.0, 3),
            }

        if "pelt" in extras:
            t1 = time.perf_counter()
            lbl_p, cuts_p = extras["pelt"](z, threshold=None, minimum=2)
            det["pelt"] = {
                "labels": [int(v) for v in lbl_p],
                "cuts": [int(c) for c in cuts_p],
                "latency_ms": round((time.perf_counter() - t1) * 1000.0, 3),
            }
        if "mmd_scores" in extras:
            t1 = time.perf_counter()
            sc = np.asarray(extras["mmd_scores"](z, window=min(4, max(1, len(z) // 2))))
            cuts_m = _adaptive_mmd_cuts(sc, minimum=2, z_thresh=1.5)
            det["mmd_scores"] = {
                "scores": [round(float(v), 5) for v in sc],
                "cuts": cuts_m,
                "labels": _labels_from_cuts(len(z), cuts_m),
                "latency_ms": round((time.perf_counter() - t1) * 1000.0, 3),
            }

        results["methods"][method] = {
            "dim": int(z.shape[1]),
            "feature_ms": round(feat_ms, 3),
            "strongest_index": int(best["index"]),
            "variance_explained": round(float(best["variance_explained"]), 5),
            "detectors": det,
        }
    return results


def _unit_cluster(rng: np.random.Generator, center: np.ndarray, count: int, sigma: float) -> np.ndarray:
    x = center[None, :] + rng.normal(0.0, sigma, size=(count, len(center)))
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def benchmark_threshold_transfer(extras: dict, trials_per_book: int = 20) -> dict:
    """Multi-book stress test with 5x differing within-hand baseline variances."""
    rng = np.random.default_rng(2026)
    dim = 64
    sigmas = [0.04, 0.06, 0.10, 0.15, 0.20]
    shift = 0.90

    # Calibrate a single fixed cosine threshold on the lowest-variance book (sigma=0.04)
    # using the exact same angular shift as the test books.
    e0, e1 = np.eye(dim)[0], np.eye(dim)[1]
    cal_a = _unit_cluster(rng, e0, 20, sigmas[0])
    cal_b = _unit_cluster(rng, e0 * np.cos(shift) + e1 * np.sin(shift), 20, sigmas[0])
    cal_z = np.vstack((cal_a, cal_b))
    cal_y = np.repeat([0, 1], 20)
    ii, jj = np.triu_indices(len(cal_z), 1)
    fixed_thresh, cal_ba = calibrate(1.0 - (cal_z @ cal_z.T)[ii, jj], cal_y[ii] != cal_y[jj])

    det_names = ["scan_fixed", "sustained_fixed"]
    if "pelt" in extras:
        det_names.append("pelt")
    if "mmd_scores" in extras:
        det_names.append("mmd_scores")

    totals = {d: {"tp": 0, "fp": 0, "fn": 0, "clean": 0, "controls": 0} for d in det_names}
    per_sigma = {}

    for sigma in sigmas:
        bucket = {d: {"tp": 0, "fp": 0, "fn": 0, "clean": 0, "controls": 0} for d in det_names}
        for _ in range(trials_per_book):
            u = rng.standard_normal(dim)
            u /= np.linalg.norm(u)
            v_raw = rng.standard_normal(dim)
            v_raw -= (v_raw @ u) * u
            v_raw /= np.linalg.norm(v_raw)
            v = u * np.cos(shift) + v_raw * np.sin(shift)

            a1 = _unit_cluster(rng, u, 6, sigma)
            b = _unit_cluster(rng, v, 6, sigma)
            a2 = _unit_cluster(rng, u, 6, sigma)
            seq = np.vstack((a1, b, a2))
            ctrl = _unit_cluster(rng, u, 18, sigma)
            truth = {6, 12}

            for name in det_names:
                if name == "scan_fixed":
                    cuts = set(_cuts_from_labels(scan(seq, fixed_thresh, minimum=2)[0]))
                    ctrl_cuts = _cuts_from_labels(scan(ctrl, fixed_thresh, minimum=2)[0])
                elif name == "sustained_fixed":
                    cuts = set(_cuts_from_labels(sustained(seq, fixed_thresh, minimum=2)))
                    ctrl_cuts = _cuts_from_labels(sustained(ctrl, fixed_thresh, minimum=2))
                elif name == "pelt":
                    cuts = set(int(c) for c in extras["pelt"](seq, threshold=None, minimum=2)[1])
                    ctrl_cuts = list(extras["pelt"](ctrl, threshold=None, minimum=2)[1])
                elif name == "mmd_scores":
                    cuts = set(_adaptive_mmd_cuts(np.asarray(extras["mmd_scores"](seq, window=4)), minimum=2, z_thresh=2.0))
                    ctrl_cuts = _adaptive_mmd_cuts(np.asarray(extras["mmd_scores"](ctrl, window=4)), minimum=2, z_thresh=2.0)
                else:
                    continue
                tp = len(cuts & truth)
                fp = len(cuts - truth)
                fn = len(truth - cuts)
                for dst in (bucket[name], totals[name]):
                    dst["tp"] += tp
                    dst["fp"] += fp
                    dst["fn"] += fn
                    dst["controls"] += 1
                    dst["clean"] += int(len(ctrl_cuts) == 0)

        per_sigma[f"{sigma:.2f}"] = {
            name: {
                "f1": round(2 * s["tp"] / max(2 * s["tp"] + s["fp"] + s["fn"], 1), 4),
                "fp": s["fp"],
                "tp": s["tp"],
                "quiet_control_rate": round(s["clean"] / max(s["controls"], 1), 4),
            }
            for name, s in bucket.items()
        }

    overall = {
        name: {
            "f1": round(2 * s["tp"] / max(2 * s["tp"] + s["fp"] + s["fn"], 1), 4),
            "tp": s["tp"],
            "fp": s["fp"],
            "fn": s["fn"],
            "quiet_control_rate": round(s["clean"] / max(s["controls"], 1), 4),
        }
        for name, s in totals.items()
    }
    return {
        "sigmas": sigmas,
        "variance_ratio": round((sigmas[-1] / sigmas[0]) ** 2, 1),
        "sigma_ratio": round(sigmas[-1] / sigmas[0], 1),
        "calibrated_sigma": sigmas[0],
        "fixed_threshold": round(fixed_thresh, 5),
        "calibration_ba": round(cal_ba, 4),
        "trials_per_sigma": trials_per_book,
        "overall": overall,
        "by_sigma": per_sigma,
    }


def _synthetic_manuscript_pages(count: int = 12, width: int = 1200, height: int = 1600) -> list[Image.Image]:
    rng = np.random.default_rng(7)
    pages = []
    for p in range(count):
        canvas = np.full((height, width), 232, dtype=np.uint8)
        canvas = np.clip(
            canvas.astype(np.int16) + rng.integers(-6, 7, size=(height, width)),
            0,
            255,
        ).astype(np.uint8)
        slant = -4 + (p % 3) * 4
        for y in range(180, height - 180, 46):
            for x in range(140, width - 160, 26):
                if rng.random() < 0.08:
                    continue
                h = int(rng.integers(14, 24))
                cv2.line(canvas, (x, y), (x + slant, y - h), 35, 3)
                if rng.random() < 0.65:
                    cv2.line(canvas, (x + slant, y - h), (x + 12, y - h // 2), 45, 2)
                if rng.random() < 0.45:
                    cv2.ellipse(canvas, (x + 6, y - h // 2), (6, 8), 0, 0, 260, 40, 2)
        pages.append(Image.fromarray(canvas, mode="L"))
    return pages


def benchmark_parallel_batch(extras: dict, count: int = 12) -> dict:
    """Measure sequential vs ThreadPoolExecutor extraction on 1200x1600 synthetic pages."""
    pages = _synthetic_manuscript_pages(count=count)

    def _run_mode(name: str, fn) -> dict:
        t0 = time.perf_counter()
        seq = extract_batch(pages, fn, max_workers=1)
        seq_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        par = extract_batch(pages, fn, max_workers=None)
        par_ms = (time.perf_counter() - t1) * 1000.0
        match = all(np.allclose(a, b, atol=1e-6) for a, b in zip(seq, par))
        return {
            "pages": count,
            "sequential_ms": round(seq_ms, 2),
            "parallel_ms": round(par_ms, 2),
            "ms_per_page_seq": round(seq_ms / count, 2),
            "ms_per_page_par": round(par_ms / count, 2),
            "speedup": round(seq_ms / max(par_ms, 1e-6), 3),
            "parity_ok": bool(match),
        }

    out = {
        "fast": _run_mode("fast", lambda im: fast_signature(prepare_fast(im))),
    }
    if "prepare_adaptive" in extras and "quill_signature" in extras:
        out["quill"] = _run_mode(
            "quill",
            lambda im: np.asarray(extras["quill_signature"](extras["prepare_adaptive"](im)), dtype=np.float32),
        )
    return out


def benchmark_cascade(trials: int = 20, length: int = 100) -> dict:
    """Measure two-stage recall and fraction skipped on 100-page sequences with 2 switches."""
    true_cuts = [32, 71]
    false_bump = 52
    dim = 32
    tp = fp = fn = 0
    fracs = []
    exact = 0

    for seed in range(trials):
        rng = np.random.default_rng(1000 + seed)
        # Orthonormal centers for 3 distinct hands.
        basis, _ = np.linalg.qr(rng.standard_normal((dim, 3)))
        centers = [basis[:, 0], basis[:, 1], basis[:, 2]]
        seq_centers = (
            [centers[0]] * true_cuts[0]
            + [centers[1]] * (true_cuts[1] - true_cuts[0])
            + [centers[2]] * (length - true_cuts[1])
        )
        embeds = []
        for c in seq_centers:
            v = c + rng.normal(0.0, 0.03, size=dim)
            embeds.append(v / np.linalg.norm(v))

        s1 = np.clip(rng.normal(0.10, 0.02, size=length), 0.0, 1.0)
        s1[0] = 0.0
        for cut in true_cuts:
            s1[cut] = 0.55 + float(rng.uniform(0.0, 0.15))
        s1[false_bump] = 0.32

        calls = 0

        def stage2(idx: int) -> np.ndarray:
            nonlocal calls
            calls += 1
            return embeds[idx]

        res = cascade_scan(length, s1, stage2, radius=2, z_thresh=1.5, minimum=2)
        pred = set(res["flagged"])
        truth = set(true_cuts)
        tp += len(pred & truth)
        fp += len(pred - truth)
        fn += len(truth - pred)
        exact += int(pred == truth)
        fracs.append(res["fraction_evaluated"])

    mean_frac = float(np.mean(fracs))
    return {
        "trials": trials,
        "sequence_length": length,
        "planted_cuts": true_cuts,
        "false_stage1_bump": false_bump,
        "recall": round(tp / max(tp + fn, 1), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4),
        "exact_trials": exact,
        "false_positives": fp,
        "mean_fraction_evaluated": round(mean_frac, 4),
        "mean_pct_skipped": round((1.0 - mean_frac) * 100.0, 2),
    }


def benchmark_external(catmus_dir: Path, extras: dict) -> dict:
    """Optional benchmark across CATMuS external.json scans when present locally."""
    ext_file = Path("external.json")
    if not ext_file.is_file():
        return {"status": "skipped", "reason": "external.json not found"}
    names = json.loads(ext_file.read_text())
    paths = [catmus_dir / f for f in names]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        return {
            "status": "skipped",
            "reason": f"{len(missing)}/{len(paths)} external scans missing under {catmus_dir}",
        }

    from encoder import patches
    from texture import describe, project

    net = load_encoder(Path("models/catmus.pt"))
    ck = torch.load("models/catmus.pt", map_location="cpu", weights_only=True)
    metric = load_metric(Path("models/metric.npz"))

    cnn_list, shape_list, stats_list, fast_list, quill_list = [], [], [], [], []
    for p in paths:
        with Image.open(p) as im:
            c, s, st = describe(net, patches(im))
            cnn_list.append(c)
            shape_list.append(s)
            stats_list.append(st)
        with Image.open(p) as im:
            fast_list.append(fast_signature(prepare_fast(im)))
        if "prepare_adaptive" in extras and "quill_signature" in extras:
            with Image.open(p) as im:
                quill_list.append(np.asarray(extras["quill_signature"](extras["prepare_adaptive"](im)), dtype=np.float32))

    views = {
        "cnn": np.stack(cnn_list),
        "shape": np.stack(shape_list),
        "joint": project((np.stack(cnn_list), np.stack(shape_list), np.stack(stats_list)), metric),
        "fast": np.stack(fast_list),
    }
    if quill_list:
        views["quill"] = np.stack(quill_list)

    labels = np.array([p.parent.name for p in paths])
    provider = np.array([b.split("-")[0] for b in labels])
    i_idx, j_idx = np.triu_indices(len(paths), 1)
    same_prov = provider[i_idx] == provider[j_idx]
    thresholds = {
        "cnn": float(ck["threshold"]),
        "shape": float(metric["shape"]),
        "joint": float(metric["joint"]),
    }
    fast_cfg = Path("models/fast.json")
    if fast_cfg.is_file():
        thresholds["fast"] = float(json.loads(fast_cfg.read_text())["threshold"])

    from benchmarks.sequences import compare

    out = {}
    for name, z in views.items():
        books = [z[labels == b] for b in np.unique(labels)]
        thresh = thresholds.get(name)
        if thresh is None:
            raw = local_scores(z)
            med = float(np.median(raw[1:]))
            mad = float(np.median(np.abs(raw[1:] - med)))
            thresh = max(med + 2.5 * 1.4826 * mad, 1e-4)
        entry = {
            "pairs": report(1.0 - (z @ z.T)[i_idx, j_idx], labels[i_idx] != labels[j_idx], thresh),
            "same_institution": report(
                1.0 - (z @ z.T)[i_idx[same_prov], j_idx[same_prov]],
                labels[i_idx[same_prov]] != labels[j_idx[same_prov]],
                thresh,
            ),
            "detectors": compare(books, thresh),
        }
        if "pelt" in extras:
            tp = fp = fn = clean = 0
            n_seq = 0
            for a_i, a in enumerate(books):
                for b_i, b in enumerate(books):
                    if a_i == b_i:
                        continue
                    seq = np.vstack((a[:2], b[:4], a[2:4]))
                    cuts = set(int(c) for c in extras["pelt"](seq, threshold=None, minimum=2)[1])
                    tp += len(cuts & {2, 6})
                    fp += len(cuts - {2, 6})
                    fn += len({2, 6} - cuts)
                    n_seq += 1
            for a in books:
                clean += int(len(extras["pelt"](a, threshold=None, minimum=2)[1]) == 0)
            entry["detectors"]["pelt"] = {
                "exact_f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4),
                "quiet_controls": clean,
                "controls": len(books),
            }
        out[name] = entry
    return {"status": "ok", "pages": len(paths), "methods": out}


def main():
    parser = argparse.ArgumentParser(description="Offline + optional CATMuS ablation benchmark")
    parser.add_argument("--catmus-dir", type=Path, default=Path("data/catmus"))
    parser.add_argument("--external", action="store_true", help="Run CATMuS external panel if available")
    parser.add_argument("--out", type=Path, default=Path("runs/ablation.json"))
    args = parser.parse_args()

    extras = _try_import_track_a()
    report_data = {
        "track_a_available": sorted(extras.keys()),
        "encoder_params": {
            "v1": sum(p.numel() for p in build_encoder("v1").parameters()),
            "v2": sum(p.numel() for p in build_encoder("v2").parameters()),
        },
        "example_npz": benchmark_example(extras),
        "threshold_transfer": benchmark_threshold_transfer(extras),
        "parallel_batch": benchmark_parallel_batch(extras),
        "cascade_scan": benchmark_cascade(),
    }
    if args.external or args.catmus_dir.is_dir():
        report_data["external_catmus"] = benchmark_external(args.catmus_dir, extras)
    else:
        report_data["external_catmus"] = {"status": "skipped", "reason": f"{args.catmus_dir} not present"}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report_data, indent=2) + "\n")

    print("=== Manus Upgrade Ablation Summary ===")
    print("Track A modules:", ", ".join(report_data["track_a_available"]) or "none")
    print("Encoder params:", report_data["encoder_params"])
    print("\n[1] models/example.npz (expected cuts: [2, 6]):")
    for m, info in report_data["example_npz"]["methods"].items():
        cuts_map = {d: v["cuts"] for d, v in info["detectors"].items()}
        print(f"  {m:6s} ({info['feature_ms']:6.1f} ms) var_exp={info['variance_explained']:.3f} cuts={cuts_map}")
    print("\n[2] Threshold-transfer stress test (5x noise sigma ratio):")
    for d, stats in report_data["threshold_transfer"]["overall"].items():
        print(f"  {d:16s} F1={stats['f1']:.3f} FP={stats['fp']:3d} quiet={stats['quiet_control_rate']:.2%}")
    print("\n[3] Parallel batch throughput (12 synthetic 1200x1600 pages):")
    for m, stats in report_data["parallel_batch"].items():
        print(
            f"  {m:6s} seq={stats['sequential_ms']:.1f}ms par={stats['parallel_ms']:.1f}ms "
            f"speedup={stats['speedup']:.2f}x parity={stats['parity_ok']}"
        )
    c = report_data["cascade_scan"]
    print(
        f"\n[4] Two-stage cascade (100 pages, 2 switches): "
        f"recall={c['recall']:.2%} precision={c['precision']:.2%} "
        f"exact={c['exact_trials']}/{c['trials']} skipped={c['mean_pct_skipped']:.1f}%"
    )
    print(f"\n[5] External CATMuS: {report_data['external_catmus']['status']}")
    if args.out:
        print(f"\nSaved JSON report to {args.out}")


if __name__ == "__main__":
    main()
