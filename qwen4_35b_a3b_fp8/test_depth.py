"""Small, no-model-download checks of the frozen selection/scoring conventions."""
from unittest import TestCase,main
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from gallery_cache import readonly_member
from choose_depth import rank,row
from score_depth import label,near,rects
class TestLayers(TestCase):
    def test_label(self):
        self.assertEqual(label('4',110),'4/10A')
        self.assertEqual(label('38',10),'3.8/10')
    def test_preference(self):
        self.assertGreater(rank([18,1,3,3]),rank([11,0,4,0]))
        self.assertGreater(rank([15,1,5,1]),rank([18,1,5,1]))
        self.assertGreater(rank([18,1,5,0]),rank([15,1,5,1]))
    def test_depth_box_cell_counts(self):
        d={f'C{i}':{'type':1+i//5,'solo':{'8':{'local_confirmed':int(i%5 in (0,1))}}}for i in range(15)}
        d['T0']=d.pop('C0')
        self.assertEqual(row(d,8),[8,1,2,4,2,2])
    def test_near_and_equivalence(self):
        self.assertIsNone(near([0,0,8,8],[]))
        self.assertEqual(near([0,0,8,8],[[3,.1,[8,8,16,16]],[22,.1,[1,0,9,8]]])['sid'],22)
        self.assertEqual(rects([[3,.1,[0,0,8,8]]]),rects([[3,.2,[0,0,8,8]]]))
    def test_shared_cache(self):
        with TemporaryDirectory(dir=Path.cwd())as d:
            f=Path(d)/'gallery.npz';r=np.arange(12,dtype=np.float32).reshape(3,4)
            np.savez(f,values=r)
            a=readonly_member(f,'values')
            self.assertTrue(np.array_equal(a,r))
            a[0,0]=99
            with np.load(f,allow_pickle=False)as z:
                self.assertTrue(np.array_equal(z['values'],r))
if __name__=='__main__':main()

