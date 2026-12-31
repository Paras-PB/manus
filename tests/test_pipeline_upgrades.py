"""Regression and behavior tests for pipeline upgrades."""
import importlib.util
import unittest

import numpy as np
import torch
from PIL import Image

from decision import scan
from encoder import GeM, Manus, ManusV2, augment, build_encoder, encode, patches
from inference import cascade_scan, extract_batch, features
from train import multi_similarity_loss, supcon_loss


def _synthetic_page(width: int, height: int, mode: str = "L") -> Image.Image:
    with np.load("models/example.npz") as data:
        a = data["tiles"][0]
    grid = np.vstack([np.hstack(row) for row in np.array_split(a, 6)])
    img = Image.fromarray(255 - grid, mode="L").resize((width, height), Image.Resampling.BILINEAR)
    return img.convert(mode) if mode != "L" else img


class PipelineUpgradeTests(unittest.TestCase):
    def test_patches_does_not_mutate_pil_image(self):
        large_l = _synthetic_page(2600, 3200, mode="L")
        orig_size = large_l.size
        orig_bytes = large_l.tobytes()
        tiles = patches(large_l)
        self.assertGreaterEqual(len(tiles), 6)
        self.assertEqual(large_l.size, orig_size)
        self.assertEqual(large_l.tobytes(), orig_bytes)

        medium_l = _synthetic_page(1000, 1200, mode="L")
        orig_size_m = medium_l.size
        orig_bytes_m = medium_l.tobytes()
        _ = patches(medium_l)
        self.assertEqual(medium_l.size, orig_size_m)
        self.assertEqual(medium_l.tobytes(), orig_bytes_m)

        large_rgb = _synthetic_page(2600, 3100, mode="RGB")
        orig_size_r = large_rgb.size
        _ = patches(large_rgb)
        self.assertEqual(large_rgb.size, orig_size_r)
        self.assertEqual(large_rgb.mode, "RGB")

    def test_v1_checkpoint_parity(self):
        state = torch.load("models/catmus.pt", map_location="cpu", weights_only=True)
        model = build_encoder("v1")
        ref = Manus()
        self.assertIsInstance(model, Manus)
        self.assertEqual(list(model.state_dict().keys()), list(ref.state_dict().keys()))
        model.load_state_dict(state["model"])
        model.eval()
        with np.load("models/example.npz") as pages:
            z = np.stack([encode(model, t) for t in pages["tiles"]])
        np.testing.assert_array_equal(scan(z, state["threshold"])[0], [0, 0, 1, 1, 1, 1, 0, 0])

    def test_manus_v2_properties(self):
        model = build_encoder("v2").eval()
        self.assertIsInstance(model, ManusV2)
        params = sum(p.numel() for p in model.parameters())
        self.assertGreaterEqual(params, 900_000)
        self.assertLessEqual(params, 1_600_000)

        for k in (1, 4, 9):
            x = torch.randint(0, 256, (2, k, 128, 128), dtype=torch.uint8)
            z = model(x)
            self.assertEqual(z.shape, (2, 128))
            torch.testing.assert_close(z.norm(dim=1), torch.ones(2), atol=1e-5, rtol=1e-4)
            zt = model.forward_tiles(x)
            self.assertEqual(zt.shape, (2, k, 128))
            torch.testing.assert_close(zt.norm(dim=-1), torch.ones(2, k), atol=1e-5, rtol=1e-4)
            expected = torch.nn.functional.normalize(zt.mean(dim=1), dim=-1)
            torch.testing.assert_close(z, expected, atol=1e-5, rtol=1e-4)
            # Permutation invariance across tiles
            z_flip = model(x.flip(1))
            torch.testing.assert_close(z, z_flip, atol=1e-5, rtol=1e-4)

        model.train()
        x = torch.randint(0, 256, (2, 3, 128, 128), dtype=torch.uint8)
        out = model(x)
        loss = (out[0] @ out[1]) + out.square().mean()
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

        with self.assertRaises(ValueError):
            build_encoder("unknown")

    def test_gem_zero_and_fp16_safety(self):
        gem = GeM(p=3.0, eps=1e-6)
        zeros = torch.zeros(2, 8, 8, 8, dtype=torch.float32, requires_grad=True)
        out = gem(zeros)
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        self.assertTrue(torch.isfinite(zeros.grad).all())
        self.assertTrue(torch.isfinite(gem.p.grad).all())

        gem_half = GeM(p=4.0, eps=1e-6).half()
        big_half = torch.full((2, 4, 4, 4), 100.0, dtype=torch.float16)
        out_half = gem_half(big_half)
        self.assertEqual(out_half.dtype, torch.float16)
        self.assertTrue(torch.isfinite(out_half).all())

        neg_fp32 = torch.full((1, 4, 4, 4), -2.5, dtype=torch.float32, requires_grad=True)
        out_neg = gem(neg_fp32)
        self.assertTrue(torch.isfinite(out_neg).all())
        out_neg.sum().backward()
        self.assertTrue(torch.isfinite(neg_fp32.grad).all())

    def test_augment_determinism_and_small_pages(self):
        with np.load("models/example.npz") as data:
            tiles = data["tiles"][0]
        a = augment(tiles, np.random.default_rng(7))
        b = augment(tiles, np.random.default_rng(7))
        self.assertEqual(a.shape, (4, 128, 128))
        self.assertEqual(a.dtype, np.uint8)
        np.testing.assert_array_equal(a, b)

        small = augment(tiles[:2], np.random.default_rng(7))
        self.assertEqual(small.shape, (2, 128, 128))
        self.assertEqual(small.dtype, np.uint8)

    def test_supcon_and_ms_losses(self):
        y = torch.tensor([0, 0, 1, 1, 2, 2])
        # Collapsed embeddings: all identical directions.
        collapsed = torch.ones((6, 16), requires_grad=True)
        # Perfectly separated embeddings: orthogonal classes.
        sep_data = torch.eye(6, 16)[[0, 0, 1, 1, 2, 2]]
        separated = sep_data.clone().requires_grad_(True)

        for loss_fn in (supcon_loss, multi_similarity_loss):
            l_col = loss_fn(collapsed, y)
            l_sep = loss_fn(separated, y)
            self.assertTrue(torch.isfinite(l_col))
            self.assertTrue(torch.isfinite(l_sep))
            self.assertLess(float(l_sep.item()), float(l_col.item()))
            l_col.backward(retain_graph=True)
            self.assertTrue(torch.isfinite(collapsed.grad).all())
            collapsed.grad = None

            # Edge cases: single item, no valid positives, all identical labels.
            one = torch.randn(1, 8, requires_grad=True)
            self.assertTrue(torch.isfinite(loss_fn(one, torch.tensor([0]))))
            unique = torch.randn(4, 8, requires_grad=True)
            l_u = loss_fn(unique, torch.tensor([0, 1, 2, 3]))
            self.assertTrue(torch.isfinite(l_u))
            l_u.backward()
            self.assertTrue(torch.isfinite(unique.grad).all())
            same = torch.randn(4, 8, requires_grad=True)
            l_s = loss_fn(same, torch.tensor([5, 5, 5, 5]))
            self.assertTrue(torch.isfinite(l_s))
            l_s.backward()
            self.assertTrue(torch.isfinite(same.grad).all())

    def test_extract_batch_ordering_and_guards(self):
        def fn(x):
            return x * x + 1

        self.assertEqual(extract_batch([], fn), [])
        self.assertEqual(extract_batch([5], fn), [26])
        items = list(range(12))
        seq = extract_batch(items, fn, max_workers=1)
        par = extract_batch(items, fn, max_workers=4)
        self.assertEqual(seq, [fn(i) for i in items])
        self.assertEqual(par, seq)
        with self.assertRaises(ValueError):
            extract_batch(items, fn, max_workers=0)

    def test_cascade_scan_skips_most_pages_and_finds_switches(self):
        rng = np.random.default_rng(11)
        n = 100
        dim = 16
        basis, _ = np.linalg.qr(rng.standard_normal((dim, 3)))
        centers = [basis[:, 0]] * 30 + [basis[:, 1]] * 40 + [basis[:, 2]] * 30
        embeds = []
        for c in centers:
            v = c + rng.normal(0.0, 0.02, size=dim)
            embeds.append(v / np.linalg.norm(v))

        s1 = np.clip(rng.normal(0.10, 0.015, size=n), 0.0, 1.0)
        s1[0] = 0.0
        s1[30] = 0.65
        s1[70] = 0.62
        s1[52] = 0.30  # false stage-1 bump

        calls = []

        def stage2(idx: int) -> np.ndarray:
            calls.append(idx)
            return embeds[idx]

        res = cascade_scan(n, s1, stage2, radius=2, z_thresh=2.0, minimum=2)
        self.assertLess(res["fraction_evaluated"], 0.25)
        self.assertEqual(len(calls), len(res["evaluated_pages"]))
        self.assertEqual(set(res["flagged"]), {30, 70})
        self.assertIn(30, res["refined_scores"])
        self.assertIn(70, res["refined_scores"])

        # Default z_thresh=1.5 still catches exact switches while skipping most pages.
        res_default = cascade_scan(n, s1, lambda i: embeds[i])
        self.assertLess(res_default["fraction_evaluated"], 0.35)
        self.assertEqual(set(res_default["flagged"]), {30, 70})

        # Flat sequence triggers zero stage-2 calls.
        zero_res = cascade_scan(20, np.full(20, 0.1), lambda i: embeds[i])
        self.assertEqual(zero_res["evaluated_pages"], [])
        self.assertEqual(zero_res["fraction_evaluated"], 0.0)
        self.assertEqual(zero_res["flagged"], [])

        with self.assertRaises(ValueError):
            cascade_scan(5, np.zeros(4), lambda i: embeds[i])

    def test_quill_method_lazy_interface(self):
        if importlib.util.find_spec("quill") is None:
            self.skipTest("quill module not available yet")
        with np.load("models/example.npz") as data:
            tiles = data["tiles"][0]
        code, ref = features(tiles, None, "quill", {}, need_reference=True)
        self.assertEqual(code.shape, (1280,))
        self.assertAlmostEqual(float(np.linalg.norm(code)), 1.0, places=5)
        self.assertIs(code, ref)
        self.assertIsNone(features(tiles, None, "quill", {}, need_reference=False)[1])


if __name__ == "__main__":
    unittest.main()
