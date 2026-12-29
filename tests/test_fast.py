import io
import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from decision import report
from fast_contour import LONG_SIDE, fit_known, luminance, prepare, signature
from inference import features


class FastTests(unittest.TestCase):
    def test_jpeg_and_reference_reuse(self):
        # Make a large, oriented JPEG from the redistributable sample tiles.
        with np.load("models/example.npz") as data:
            a = data["tiles"][0]
        grid = np.vstack([np.hstack(row) for row in np.array_split(a,6)])
        img = Image.fromarray(255-grid).convert("RGB").resize((1536,2304))
        buf = io.BytesIO()
        img.save(buf,"JPEG",exif=self.orientation())
        with Image.open(buf) as page:
            gray = luminance(page)
            self.assertGreater(gray.shape[1],gray.shape[0])
            self.assertLessEqual(max(page.size),1152)
        with Image.open(buf) as page:
            tiles = prepare(page)
        z,ref = features(tiles,None,"fast",{},True)
        self.assertIs(z,ref)
        self.assertEqual(z.shape,(1024,))
        self.assertAlmostEqual(np.linalg.norm(z),1.,places=5)
        np.testing.assert_array_equal(z,signature(tiles))
        self.assertIsNone(features(tiles,None,"fast",{})[1])
        self.assertEqual(json.loads(Path("models/fast.json").read_text())["long_side"],LONG_SIDE)

    @staticmethod
    def orientation():
        exif = Image.Exif()
        exif[274] = 6
        return exif

    def test_low_evidence(self):
        for size in [(100,100),(1024,1024),(160,3000)]:
            with self.assertRaises(ValueError):
                prepare(Image.new("L",size,240))
        with self.assertRaises(ValueError):
            signature(np.zeros((6,128,128),np.uint8))

    def test_reference_options(self):
        y = np.repeat([0,1],4)
        rng = np.random.default_rng(46)
        x = np.eye(3)[y]+rng.uniform(0,.04,(8,3))
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        (w,b),cut = fit_known(x,y)
        np.testing.assert_array_equal(x@w+b>0,y)
        i,j = np.triu_indices(8,1)
        self.assertEqual(report((1-x@x.T)[i,j],y[i]!=y[j],cut)["balanced_accuracy"],1.)
        self.assertIsNone(fit_known(x[::2],y[::2])[1])
        self.assertIsNone(fit_known(np.eye(8),y)[1])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            fit_known(np.tile(x[:4],(2,1)),y)
        with self.assertRaises(ValueError):
            fit_known(x[:-1],y[:-1])

    def test_follow_up_is_disjoint(self):
        panels = json.loads(Path("panels.json").read_text())
        paths = sum(panels.values(),[])
        self.assertEqual(len(paths),len(set(paths)))
        for copy in ("a","b"):
            self.assertEqual(len(panels[copy]),24)
            self.assertEqual(len(panels[copy+"_next"]),24)
