"""Regression and behavior tests for decision.py upgrades and quill.py."""
import time
import unittest

import cv2
import numpy as np
from PIL import Image

from decision import mmd_scores, pelt, robust_pool, sustained, whiten_in_book
from quill import (
    DESCRIPTOR_DIM,
    extract_lines,
    line_handover,
    normalize_ink,
    prepare_adaptive,
    quill_hinge,
    quill_line_signature,
    quill_signature,
)


def _brute_force_dp(x: np.ndarray, penalty: float, minimum: int) -> tuple[float, list[int]]:
    """Exact O(n^2) DP minimizing sum(within_SSE) + penalty * K over [0, n)."""
    n = len(x)
    best = np.full(n + 1, np.inf, dtype=np.float64)
    prev = np.zeros(n + 1, dtype=int)
    best[0] = -penalty

    def seg_sse(a: int, b: int) -> float:
        seg = x[a:b]
        centered = seg - seg.mean(axis=0, keepdims=True)
        return float(np.sum(centered * centered))

    for stop in range(minimum, n + 1):
        for start in range(0, stop - minimum + 1):
            cand = best[start] + seg_sse(start, stop) + penalty
            if cand < best[stop] - 1e-12:
                best[stop] = cand
                prev[stop] = start
    ends = [n]
    while ends[-1]:
        ends.append(int(prev[ends[-1]]))
    ends.reverse()
    return float(best[n]), ends


def _unit_cluster(rng: np.random.Generator, center: np.ndarray, count: int, target_cos_dist: float) -> np.ndarray:
    """Sample unit vectors around `center` with expected within-cluster cosine distance."""
    c = center / np.linalg.norm(center)
    d = c.size
    # For unit vectors with isotropic tangent noise, E[1 - x_i@x_j] ~= sigma^2.
    # For c + eps normalized, tang_var ~= (d - 1) * s^2 -> s = sqrt(target / (d - 1)).
    s = np.sqrt(target_cos_dist / max(d - 1, 1))
    raw = c[None, :] + rng.normal(0.0, s, size=(count, d))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    return raw


def _draw_stroke_line(
    canvas: np.ndarray,
    y_center: int,
    angle_deg: float,
    thickness: int,
    x_start: int = 80,
    x_end: int = 920,
    step: int = 24,
    height: int = 30,
    intensity: int = 25,
) -> None:
    """Draw a synthetic row of repeated calligraphic strokes on a bright paper canvas."""
    rad = np.deg2rad(angle_deg)
    dx = int(round(np.cos(rad) * (height / 2)))
    dy = int(round(np.sin(rad) * (height / 2)))
    for x in range(x_start, x_end, step):
        cv2.line(canvas, (x - dx, y_center + dy), (x + dx, y_center - dy), intensity, thickness, cv2.LINE_AA)
        # Add a thin crossbar to create realistic nib-pressure contrast.
        bar_w = max(1, thickness // 3)
        cv2.line(canvas, (x - 5, y_center), (x + 7, y_center), intensity + 15, bar_w, cv2.LINE_AA)


def _draw_glyph_page(
    size: tuple[int, int] = (1024, 1024),
    margin: tuple[int, int, int, int] = (100, 100, 100, 100),
    angle_deg: float = 68.0,
    thickness: int = 3,
    line_step: int = 44,
    bg_val: int = 228,
    ink_val: int = 28,
) -> Image.Image:
    """Render a synthetic manuscript page with controllable margins, nib angle, and width."""
    h, w = size
    canvas = np.full((h, w), bg_val, dtype=np.uint8)
    top, bottom, left, right = margin
    for y in range(top + 22, h - bottom - 18, line_step):
        _draw_stroke_line(
            canvas,
            y_center=y,
            angle_deg=angle_deg,
            thickness=thickness,
            x_start=left,
            x_end=w - right,
            step=22,
            height=26,
            intensity=ink_val,
        )
    return Image.fromarray(canvas, mode="L")


class TestDecisionCPD(unittest.TestCase):
    def test_sustained_scale_fix_and_edge_cases(self):
        # 10 pages of A followed by 2 pages of B with exact cosine distance d.
        # SSE gain = (10 * 2 / 12) * 2 * d = (10/3) * d.
        # Fixed cost = 2 * threshold * minimum = 4 * threshold.
        # With old buggy cost (= 2 * threshold), d = 0.8 * threshold falsely split.
        a = np.array([1.0, 0.0], dtype=np.float64)
        threshold = 0.25

        d_sub = 0.8 * threshold  # gain = 0.667 < 1.0 (fixed), > 0.5 (old buggy)
        cos_sub = 1.0 - d_sub
        b_sub = np.array([cos_sub, np.sqrt(1.0 - cos_sub ** 2)], dtype=np.float64)
        seq_sub = np.vstack([np.repeat(a[None, :], 10, axis=0), np.repeat(b_sub[None, :], 2, axis=0)])
        np.testing.assert_array_equal(sustained(seq_sub, threshold, minimum=2), np.zeros(12, dtype=int))

        # Clearly above asymptotic 2*threshold*minimum limit (long baseline of 40 + 2).
        # gain = (40*2/42) * 2 * d = 3.8095 * d. For d = 1.15 * threshold, gain = 4.38 * thr > 4 * thr.
        d_hi = 1.15 * threshold
        cos_hi = 1.0 - d_hi
        b_hi = np.array([cos_hi, np.sqrt(1.0 - cos_hi ** 2)], dtype=np.float64)
        seq_hi = np.vstack([np.repeat(a[None, :], 40, axis=0), np.repeat(b_hi[None, :], 2, axis=0)])
        np.testing.assert_array_equal(
            sustained(seq_hi, threshold, minimum=2),
            np.array([0] * 40 + [1] * 2, dtype=int),
        )

        # Non-unit inputs behave identically to unit inputs.
        np.testing.assert_array_equal(sustained(5.0 * seq_hi, threshold, minimum=2), [0] * 40 + [1] * 2)

        # Edge cases: n == 1 with minimum=1 works; n < minimum raises ValueError.
        np.testing.assert_array_equal(sustained(a[None, :], threshold, minimum=1), np.array([0], dtype=int))
        with self.assertRaises(ValueError):
            sustained(a[None, :], threshold, minimum=2)

    def test_pelt_matches_brute_force_dp(self):
        rng = np.random.default_rng(7)
        for minimum in (1, 2, 3):
            for n in (16, 18, 20):
                # Construct multi-regime noisy unit vectors so pruning is exercised heavily.
                parts = [
                    _unit_cluster(rng, np.array([1.0, 0.0, 0.0, 0.0]), n // 3, 0.03),
                    _unit_cluster(rng, np.array([0.0, 1.0, 0.0, 0.0]), n // 3, 0.03),
                    _unit_cluster(rng, np.array([0.0, 0.0, 1.0, 0.0]), n - 2 * (n // 3), 0.03),
                ]
                x = np.vstack(parts)
                for pen in (0.15, 0.6, 2.0, 10.0):
                    _, bf_ends = _brute_force_dp(x, penalty=pen, minimum=minimum)
                    bf_cuts = bf_ends[1:-1]
                    # Set merge_threshold=0.0 so we compare raw PELT cuts directly.
                    _, pelt_cuts = pelt(x, minimum=minimum, penalty=pen, merge_threshold=0.0)
                    self.assertEqual(pelt_cuts, bf_cuts, msg=f"min={minimum}, n={n}, pen={pen}")

    def test_pelt_large_sequence_and_returning_merge(self):
        rng = np.random.default_rng(19)
        c0 = rng.normal(size=32)
        c1 = rng.normal(size=32)
        c1 -= (c1 @ c0) / (c0 @ c0) * c0
        x = np.vstack([
            _unit_cluster(rng, c0, 150, 0.02),
            _unit_cluster(rng, c1, 100, 0.02),
            _unit_cluster(rng, c0, 150, 0.02),
        ])
        t0 = time.perf_counter()
        labels, cuts = pelt(x, minimum=2)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.0)
        self.assertEqual(cuts, [150, 250])
        np.testing.assert_array_equal(labels[:150], 0)
        np.testing.assert_array_equal(labels[150:250], 1)
        np.testing.assert_array_equal(labels[250:], 0)

    def test_pelt_quiet_control_and_scale_shift_invariance(self):
        rng = np.random.default_rng(123)
        center = rng.normal(size=64)
        for baseline in (0.014, 0.10):
            # Quiet single-hand controls should stay uncut across multiple draws.
            for _ in range(5):
                quiet = _unit_cluster(rng, center, 40, baseline)
                labels, cuts = pelt(quiet, minimum=2)
                self.assertEqual(cuts, [], msg=f"False cut at baseline={baseline}")
                np.testing.assert_array_equal(labels, np.zeros(40, dtype=int))

            # Clear shift at the same SNR relative to baseline should be recovered in both books.
            other = rng.normal(size=64)
            other -= (other @ center) / (center @ center) * center
            other = other / np.linalg.norm(other)
            c_unit = center / np.linalg.norm(center)
            # Cosine shift between means scales proportionally with baseline (SNR kept fixed).
            alpha = np.sqrt(min(0.95, 5.0 * baseline))
            c_b = np.sqrt(1.0 - alpha ** 2) * c_unit + alpha * other
            shifted = np.vstack([
                _unit_cluster(rng, c_unit, 15, baseline),
                _unit_cluster(rng, c_b, 15, baseline),
                _unit_cluster(rng, c_unit, 15, baseline),
            ])
            labels, cuts = pelt(shifted, minimum=2)
            self.assertEqual(cuts, [15, 30], msg=f"Missed shift at baseline={baseline}")
            self.assertEqual(int(labels[0]), int(labels[-1]))
            self.assertNotEqual(int(labels[0]), int(labels[20]))

    def test_pelt_constant_input(self):
        x = np.tile(np.array([1.0, 0.0, 0.0]), (12, 1))
        labels, cuts = pelt(x, minimum=2)
        self.assertEqual(cuts, [])
        np.testing.assert_array_equal(labels, np.zeros(12, dtype=int))

    def test_mmd_scores_behavior(self):
        rng = np.random.default_rng(5)
        a = _unit_cluster(rng, np.array([1.0, 0.0, 0.0, 0.0]), 8, 0.01)
        b = _unit_cluster(rng, np.array([0.0, 1.0, 0.0, 0.0]), 8, 0.01)
        seq = np.vstack([a, b])
        scores = mmd_scores(seq, window=4)
        self.assertEqual(scores.shape, (16,))
        self.assertEqual(scores.dtype, np.float64)
        self.assertEqual(scores[0], 0.0)
        self.assertEqual(int(np.argmax(scores)), 8)
        self.assertGreater(scores[8], 5.0 * float(np.median(scores[1:])))

        # Stationary noise stays low and flat.
        stat = _unit_cluster(rng, np.array([1.0, 0.0, 0.0, 0.0]), 24, 0.05)
        stat_scores = mmd_scores(stat, window=4)
        self.assertLess(float(stat_scores.max()), 2.0)

        # Tiny windows and constant inputs stay finite.
        for n in (1, 2, 3, 4):
            s = mmd_scores(seq[:n], window=4)
            self.assertEqual(s.shape, (n,))
            self.assertTrue(np.isfinite(s).all())
            self.assertEqual(s[0], 0.0)
        np.testing.assert_array_equal(mmd_scores(np.ones((6, 4)), window=3), np.zeros(6))

        # Exact invariance to uniform scaling of the embedding coordinates.
        base = rng.normal(size=(18, 6))
        base[9:] += 3.0
        np.testing.assert_allclose(mmd_scores(base, window=4), mmd_scores(base * 12.5, window=4), atol=1e-10)

    def test_whiten_in_book_and_robust_pool(self):
        rng = np.random.default_rng(11)
        # n < d (20 x 1280) with strong shared anisotropy along dim 0.
        x = rng.normal(0.0, 1.0, size=(20, DESCRIPTOR_DIM))
        x[:, 0] *= 25.0
        w = whiten_in_book(x, shrink=0.25)
        self.assertEqual(w.shape, x.shape)
        self.assertTrue(np.isfinite(w).all())
        np.testing.assert_allclose(np.linalg.norm(w, axis=1), 1.0, atol=1e-6)
        # Dominant variance direction should be markedly suppressed relative to raw normalized input.
        raw_u = x / np.linalg.norm(x, axis=1, keepdims=True)
        self.assertLess(float(np.var(w[:, 0])), 0.5 * float(np.var(raw_u[:, 0])))

        # Constant and single-row inputs stay finite and unit-norm.
        const = np.tile(np.array([3.0, 4.0, 0.0]), (8, 1))
        wc = whiten_in_book(const)
        self.assertTrue(np.isfinite(wc).all())
        np.testing.assert_allclose(np.linalg.norm(wc, axis=1), 1.0, atol=1e-6)
        ws = whiten_in_book(const[:1])
        np.testing.assert_allclose(np.linalg.norm(ws, axis=1), 1.0, atol=1e-6)

        # robust_pool trims a gross outlier vector cleanly.
        good = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (6, 1))
        outlier = np.array([[0.0, 1.0, 0.0, 0.0]])
        pooled = robust_pool(np.vstack([good, outlier]), trim=0.15)
        np.testing.assert_allclose(pooled, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-12)
        np.testing.assert_allclose(robust_pool(np.zeros((3, 4))), np.zeros(4))


class TestQuillDescriptor(unittest.TestCase):
    def test_normalize_ink_immutability_and_sparse_rescue(self):
        # Large margins around a 50% x 50% text block (sparse page).
        page = _draw_glyph_page(
            size=(1000, 1000),
            margin=(240, 240, 240, 240),
            angle_deg=65.0,
            thickness=3,
            line_step=36,
        )
        orig_bytes = page.tobytes()
        orig_size = page.size
        orig_mode = page.mode

        ink = normalize_ink(page, target=1024)
        self.assertEqual(page.size, orig_size)
        self.assertEqual(page.mode, orig_mode)
        self.assertEqual(page.tobytes(), orig_bytes)
        self.assertEqual(ink.dtype, np.uint8)
        # Adaptive crop should trim most of the 240-px blank margins.
        self.assertLess(max(ink.shape), 720)
        self.assertGreater(float((ink > 110).mean()), 0.04)

        # Too-small and blank pages raise ValueError.
        with self.assertRaises(ValueError):
            normalize_ink(Image.new("L", (100, 100), 220))
        with self.assertRaises(ValueError):
            normalize_ink(Image.new("L", (512, 512), 230))

    def test_prepare_adaptive_and_blank(self):
        page = _draw_glyph_page(size=(900, 900), margin=(80, 80, 80, 80), angle_deg=70.0, thickness=3)
        tiles = prepare_adaptive(page, target=900, max_tiles=24, tile_size=128)
        self.assertEqual(tiles.ndim, 3)
        self.assertEqual(tiles.shape[1:], (128, 128))
        self.assertEqual(tiles.dtype, np.uint8)
        self.assertGreaterEqual(len(tiles), 6)
        self.assertLessEqual(len(tiles), 24)

        with self.assertRaises(ValueError):
            prepare_adaptive(Image.new("L", (512, 512), 235))

        # Verify prepare_adaptive also handles tiles assembled into a real page canvas.
        with np.load("models/example.npz") as pages:
            sample_tiles = pages["tiles"][0]
        rows = [np.hstack(sample_tiles[r * 4 : (r + 1) * 4]) for r in range(min(4, len(sample_tiles) // 4))]
        canvas = Image.fromarray(255 - np.vstack(rows), mode="L")
        re_tiles = prepare_adaptive(canvas, max_tiles=16, tile_size=128)
        self.assertGreaterEqual(len(re_tiles), 3)

    def test_quill_signature_properties(self):
        thin_angled = prepare_adaptive(_draw_glyph_page(angle_deg=42.0, thickness=2, bg_val=228, ink_val=30))
        thick_angled = prepare_adaptive(_draw_glyph_page(angle_deg=42.0, thickness=8, bg_val=228, ink_val=30))
        thin_upright = prepare_adaptive(_draw_glyph_page(angle_deg=88.0, thickness=2, bg_val=228, ink_val=30))
        shifted = prepare_adaptive(_draw_glyph_page(angle_deg=42.0, thickness=2, bg_val=200, ink_val=55))

        s_thin_a = quill_signature(thin_angled)
        s_thick_a = quill_signature(thick_angled)
        s_thin_u = quill_signature(thin_upright)
        s_shifted = quill_signature(shifted)

        self.assertEqual(s_thin_a.shape, (DESCRIPTOR_DIM,))
        self.assertEqual(s_thin_a.dtype, np.float32)
        self.assertTrue(np.isfinite(s_thin_a).all())
        self.assertAlmostEqual(float(np.linalg.norm(s_thin_a)), 1.0, places=5)

        # Determinism.
        # OpenCV AVX fast paths can differ by 1 ULP in float32 across buffer alignments.
        np.testing.assert_allclose(s_thin_a, quill_signature(thin_angled), rtol=1e-6, atol=1e-7)

        # Mild brightness/contrast shift stays much closer than angle or width changes.
        d_shift = float(1.0 - s_thin_a @ s_shifted)
        d_angle = float(1.0 - s_thin_a @ s_thin_u)
        d_width = float(1.0 - s_thin_a @ s_thick_a)
        self.assertLess(d_shift, 0.05)
        self.assertGreater(d_angle, 0.15)
        self.assertGreater(d_width, 0.15)
        self.assertGreater(d_angle, 5.0 * d_shift)
        self.assertGreater(d_width, 5.0 * d_shift)

        # Blank tiles raise in quill_signature and return zero vector in quill_hinge.
        blank = np.zeros((4, 128, 128), dtype=np.uint8)
        np.testing.assert_array_equal(quill_hinge(blank), np.zeros(DESCRIPTOR_DIM, dtype=np.float32))
        with self.assertRaises(ValueError):
            quill_signature(blank)

    def test_extract_lines_and_line_handover(self):
        canvas = np.full((960, 1000), 230, dtype=np.uint8)
        # 6 lines of angled thin strokes followed by 6 lines of upright thick strokes.
        for i in range(6):
            _draw_stroke_line(canvas, y_center=100 + i * 62, angle_deg=38.0, thickness=2, height=30)
        for i in range(6):
            _draw_stroke_line(canvas, y_center=100 + (i + 6) * 62, angle_deg=88.0, thickness=7, height=30)
        ink = normalize_ink(Image.fromarray(canvas, mode="L"), target=1000)
        lines = extract_lines(ink, min_height=18, max_lines=32)
        self.assertEqual(len(lines), 12)

        result = line_handover(lines, minimum=3)
        self.assertEqual(len(result["kept"]), 12)
        self.assertEqual(result["scores"].shape, (12,))
        self.assertIsNotNone(result["index"])
        self.assertLessEqual(abs(result["index"] - 6), 1)
        self.assertTrue(any(abs(c - 6) <= 1 for c in result["cuts"]))

        # Interleaved blank line preserves original line indices.
        padded = lines[:3] + [np.zeros((24, 300), dtype=np.uint8)] + lines[3:]
        res_pad = line_handover(padded, minimum=3)
        self.assertNotIn(3, res_pad["kept"])
        self.assertEqual(len(res_pad["scores"]), 13)
        self.assertLessEqual(abs(res_pad["index"] - 7), 1)

        # Too few usable lines returns index=None.
        short = line_handover(lines[:4], minimum=3)
        self.assertIsNone(short["index"])
        self.assertEqual(short["cuts"], [])

        # Blank line returns zeros safely.
        np.testing.assert_array_equal(
            quill_line_signature(np.zeros((24, 200), dtype=np.uint8)),
            np.zeros(DESCRIPTOR_DIM, dtype=np.float32),
        )

    def test_bundled_bnf_example_with_quill_and_pelt(self):
        from quill import soft_orientation

        with np.load("models/example.npz") as pages:
            tiles = pages["tiles"]
            z_soft = np.stack([soft_orientation(t) for t in tiles])
            z_quill = np.stack([quill_signature(t) for t in tiles])
        labels_soft, cuts_soft = pelt(z_soft, minimum=2)
        np.testing.assert_array_equal(labels_soft, [0, 0, 1, 1, 1, 1, 0, 0])
        self.assertEqual(cuts_soft, [2, 6])

        # Verify unwhitened Quill-Hinge keeps strong cross-book vs same-book separation
        # without overfitting view weights to the 8-page example.
        y = np.array([0, 0, 1, 1, 1, 1, 0, 0])
        i, j = np.triu_indices(len(tiles), 1)
        d = 1.0 - (z_quill @ z_quill.T)[i, j]
        ratio = float(d[y[i] != y[j]].mean() / max(d[y[i] == y[j]].mean(), 1e-9))
        self.assertGreater(ratio, 2.0)


if __name__ == "__main__":
    unittest.main()
