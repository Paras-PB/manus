import unittest
import numpy as np
import torch
from PIL import Image
from encoder import Manus, patches
from decision import scan, calibrate, report, pairs, sequences
from split import grouped


class TestManus(unittest.TestCase):
    def test_linked_books(self):
        rows = [dict(book=str(i),writer=str(i)) for i in range(12)]
        rows.extend([dict(book="1",writer="2"),dict(book="2",writer="3")])
        result = grouped(rows,["1"],42)
        for row in result:
            if row["writer"] in ("1","2","3"):
                self.assertEqual(row["split"],"test")

    def test_threshold(self):
        d = np.array([.1,.2,.7,.7])
        y = np.array([False,False,True,True])
        threshold,acc = calibrate(d,y)
        self.assertEqual(acc,1.)
        self.assertEqual(report(d,y,threshold)["auc"],1.)
        tied = np.ones(4)
        self.assertEqual(report(tied,y,.5)["auc"],.5)

    def test_returning_writer_and_controls(self):
        z = np.eye(2)[[0]*9+[1]*9]
        rows = [dict(writer=i//9,book="603") for i in range(18)]
        result = sequences(rows,z,.5)["603"]
        self.assertEqual(result["unchanged"],1.)
        self.assertEqual(result["exact_ABA"],1.)
        self.assertEqual(len(pairs(rows,z)[0]),153)
        labels,_ = scan(z[[0,1,9,10,2,3]],.5)
        np.testing.assert_array_equal(labels,[0,0,1,1,0,0])

    def test_blank(self):
        with self.assertRaises(ValueError):
            patches(Image.new("L",(512,512),230))

    def test_siamese(self):
        m = Manus().eval()
        x = torch.randint(256,(2,4,128,128),dtype=torch.uint8)
        a = m(x)
        self.assertEqual(a.shape,(2,128))
        torch.testing.assert_close(a.norm(dim=1),torch.ones(2))
        torch.testing.assert_close(a,m(x.flip(1)),atol=1e-5,rtol=1e-4)
        (a[0]@a[1]).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))


if __name__=="__main__":
    unittest.main()
