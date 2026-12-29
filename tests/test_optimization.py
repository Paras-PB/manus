"""Parity, memory-path and frozen-checkpoint regression checks."""
import unittest

import numpy as np

from decision import local_scores, scan
from encoder import encode, select_tiles
from fingerprint import contour
from inference import features, load_metric
from texture import load_encoder


class OptimizedTests(unittest.TestCase):
    def test_tiles_match_window_loop(self):
        rng = np.random.default_rng(9)
        for shape in ((391,571),(505,639)):
            im = (rng.random(shape)<.21).astype(np.uint8)*255
            im[:130,:130] = 0
            im[-130:,-130:] = 255
            candidates=[]
            for y in range(0,len(im)-127,64):
                for x in range(0,im.shape[1]-127,64):
                    t=im[y:y+128,x:x+128]
                    mask=t>110
                    if .045<mask.mean()<.43 and mask.any(0).mean()>.48:
                        candidates.append(t)
            ix=np.linspace(0,len(candidates)-1,min(24,len(candidates))).round().astype(int)
            np.testing.assert_array_equal(select_tiles(im),np.stack(candidates)[ix])

    def test_batched_contour_wrap(self):
        rng=np.random.default_rng(91)
        data=np.zeros((3,128,128),np.uint8)
        data[0,20:80,40:80]=255
        data[1,15:75,25:65]=255
        data[2]=rng.integers(0,256,(128,128),dtype=np.uint8)
        np.testing.assert_array_equal(contour(data),contour(data[::-1]))
        np.testing.assert_allclose(contour(data[:1]),contour(data[:2]))
        np.testing.assert_array_equal(contour(np.zeros_like(data)),0)

    def test_diagonals_match_full_matrix(self):
        rng = np.random.default_rng(123)
        for n in (1,2,3,4,5,40,128):
            z=rng.standard_normal((n,46))
            z/=np.linalg.norm(z,axis=1,keepdims=True)
            dist=np.clip(1-z@z.T,0,2)
            direct=[0]+[.5*(dist[i-1,i]+np.median(dist[max(0,i-2):i,i:i+2]))
                        for i in range(1,n)]
            np.testing.assert_allclose(local_scores(z),direct,atol=1e-7)

    def test_long_return(self):
        z=np.eye(2)[np.repeat([0,1,0],1100)]
        groups,_=scan(z,.2)
        np.testing.assert_array_equal(groups,z[:,1])

    def test_inference_modes_and_readout(self):
        model=load_encoder()
        metric=load_metric()
        with np.load("models/example.npz") as data:
            pages=data["tiles"]
        shape,_=features(pages[0],None,"shape",metric)
        np.testing.assert_allclose(shape,contour(pages[0]),atol=1e-7)
        expected=np.r_[encode(model,pages[0]),shape]
        for method,width in [("shape",1024),("cnn",128),("joint",46)]:
            z,ref=features(pages[0],model,method,metric,True)
            self.assertEqual(z.shape,(width,))
            self.assertAlmostEqual(np.linalg.norm(z),1.,places=5)
            np.testing.assert_allclose(ref,expected,atol=1e-6)
        z=np.stack([features(t,model,"joint",metric)[0] for t in pages])
        np.testing.assert_array_equal(scan(z,metric["joint"])[0],[0,0,1,1,1,1,0,0])
