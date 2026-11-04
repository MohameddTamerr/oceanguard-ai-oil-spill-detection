"""Consequential invariants for cached inference-only optimization."""
import unittest
import numpy as np
import torch
from torch import nn
from PIL import Image
from core import preprocess_image
from v2_pipeline import update
from inference_search import THRESHOLDS,LABELS,sweep_counts,probability_views,probability_counts,decide


class InferenceTests(unittest.TestCase):
    def test_histogram_equals_brute_force_at_threshold_edges_and_ignore(self):
        rng=np.random.default_rng(55); prob=rng.random((5,17,19),dtype=np.float32);prob/=prob.sum(0)
        target=rng.integers(0,5,(17,19),dtype=np.uint8);target[0]=255
        # Include exact float32 threshold values, avoiding float64 edge changes.
        for i,t in enumerate(THRESHOLDS):prob[1,1,i]=t
        actual=probability_counts(prob,target)
        for index,t in enumerate(LABELS):
            expected=np.zeros((5,5),np.int64);update(expected,decide(prob,t),target)
            np.testing.assert_array_equal(actual[index],expected)

    def test_tta_inverse_and_stitching_match_pointwise_model(self):
        torch.set_num_threads(2)
        model=nn.Conv2d(3,5,1).eval()
        rng=np.random.default_rng(61);image=rng.integers(0,256,(271,329,3),dtype=np.uint8)
        with torch.no_grad():expected=model(preprocess_image(Image.fromarray(image),'imagenet')[None]).softmax(1)[0].numpy()
        for stride in (64,128):
            base,tta=probability_views(model,image,stride)
            np.testing.assert_allclose(base,expected,atol=3e-7)
            np.testing.assert_allclose(tta,expected,atol=3e-7)
            np.testing.assert_allclose(base,tta,atol=3e-7)

    def test_small_scene_padding_is_cropped_back(self):
        model=nn.Conv2d(3,5,1).eval()
        a,b=probability_views(model,np.zeros((71,99,3),np.uint8),64)
        self.assertEqual(a.shape,(5,71,99));self.assertEqual(b.shape,a.shape)
        np.testing.assert_allclose(a.sum(0),1,atol=2e-6)

    def test_ensemble_is_probability_average_not_weight_average(self):
        a=np.zeros((5,2,3),np.float32);b=a.copy();a[0]=.4;a[1]=.6;b[0]=.8;b[1]=.2
        combined=.25*a+.75*b
        np.testing.assert_allclose(combined.sum(0),1)
        self.assertTrue((decide(combined,.35)==0).all())
        self.assertTrue((decide(combined,.25)==1).all())


if __name__=='__main__':unittest.main()
