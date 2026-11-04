import unittest
import numpy as np
import torch
from torch import nn
from fast_inference import components,postprocess,fast_probability
from v2_object_audit import components8
from inference_search import probability_views


class FastTests(unittest.TestCase):
    def test_run_components_matches_sparse_bfs(self):
        rng=np.random.default_rng(3)
        for density in (0.,.1,.5,1.):
            binary=rng.random((31,43))<density
            labels,sizes=components(binary);old,old_sizes=components8(binary)
            self.assertEqual(sorted(sizes.tolist()),sorted(old_sizes.tolist()))
            for label in range(1,len(sizes)+1):self.assertEqual(len(np.unique(old[labels==label])),1)

    def test_additive_morphology_does_not_remove_original_oil(self):
        p=np.zeros((5,21,21),np.float32);p[0]=1.;p[:,6:14,6:14]=0.;p[1,6:14,6:14]=.7;p[0,6:14,6:14]=.3
        p[1,9,9]=.1;p[0,9,9]=.9
        raw=p[1]>=.3
        for method in ('close3_add','holes8'):
            out=postprocess(p,.3,method)
            self.assertTrue((out[raw]==1).all())

    def test_confident_tiny_oil_retained_by_weak_filter(self):
        p=np.zeros((5,17,19),np.float32);p[0]=1.
        p[0,5,5]=.1;p[1,5,5]=.9
        self.assertEqual(postprocess(p,.3,'weak16')[5,5],1)
        self.assertNotEqual(postprocess(p,.3,'area16')[5,5],1)

    def test_cpu_stitch_fast_engine_matches_reference(self):
        torch.set_num_threads(2);model=nn.Conv2d(3,5,1).eval()
        image=np.random.default_rng(4).integers(0,256,(270,310,3),dtype=np.uint8)
        c={'stride':64,'tta':True,'v2_weight':0.}
        _,ref=probability_views(model,image,64,True)
        engine={'name':'test_cpu','batch':8,'gpu_stitch':False,'amp':False}
        actual=fast_probability({'V3':model},image,c,engine)
        np.testing.assert_allclose(actual,ref,atol=3e-7)


if __name__=='__main__':unittest.main()
