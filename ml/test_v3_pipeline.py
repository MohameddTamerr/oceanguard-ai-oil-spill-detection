"""Tests of V3's data, inference, selection, and interrupted-run invariants."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from v2_pipeline import TrainingSet, detailed
import v3_pipeline as v3


class V3Tests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(2)

    def store(self):
        class Store: pass
        store=Store(); y=np.zeros((300,350),np.uint8)
        y[20:80,30:90]=1; y[130:170,120:190]=2; y[220:240,260:280]=3
        im=np.repeat((y*50)[:,:,None],3,2)
        store.scenes={'training':(im,y),'validation':(im,y)}
        store.anchors={(n,c):np.flatnonzero(y==c) for n in store.scenes for c in (1,2,3)}
        return store

    def test_control_matches_v2_and_validation_never_in_pool(self):
        store=self.store(); new=v3.OilSet(store,['training'])
        old=TrainingSet(store,['training'],'patch',True)
        for epoch in range(15):
            new.epoch=old.epoch=epoch
            x,y=new[0]; xx,yy=old[0]
            self.assertTrue(torch.equal(x,xx)); self.assertTrue(torch.equal(y,yy))
        self.assertTrue(all(pool==['training'] for pool in new.pools.values()))

    def test_oil_sampler_anchor_alignment(self):
        ds=v3.OilSet(self.store(),['training'],True)
        selections=[]
        for epoch in range(100):
            ds.epoch=epoch; im,y,name,selected=ds.crop(0)
            self.assertEqual(name,'training')
            self.assertTrue(np.array_equal(im[:,:,0],y*50))
            if selected: self.assertTrue((y==selected).any())
            selections.append(selected)
        self.assertGreater(selections.count(1),selections.count(3))

    def test_native_tiling_preserves_dimensions_and_constant_logits(self):
        class Constant(nn.Module):
            def __init__(self): super().__init__(); self.value=nn.Parameter(torch.arange(5.).reshape(1,5,1,1))
            def forward(self,x): return self.value.expand(len(x),5,*x.shape[-2:])
        for shape in ((99,120),(257,510),(650,1250)):
            for stride in (128,256):
                z=v3.scene_logits(Constant(),np.zeros((*shape,3),np.uint8),stride)
                self.assertEqual(z.shape,(5,*shape))
                self.assertTrue(np.all(z==np.arange(5.)[:,None,None]))

    def test_oil_threshold_and_non_oil_fallback(self):
        z=np.array([[[1.,1.]],[[1.1,5.]],[[.9,2.]],[[0.,0.]],[[0.,0.]]],np.float32)
        cache=v3.compact(z)
        self.assertEqual(v3.decision(cache).tolist(),[[1,1]])
        self.assertEqual(v3.decision(cache,.5).tolist(),[[0,1]])
        self.assertEqual(v3.decision(cache,1.).tolist(),[[0,2]])

    def test_one_pass_calibration_matches_individual_threshold_evaluations(self):
        class Store: pass
        store=Store(); store.scenes={}
        rng=np.random.default_rng(81)
        with tempfile.TemporaryDirectory() as temp:
            for name in ('a','b'):
                target=rng.integers(0,5,(17,19),dtype=np.uint8); target[0]=255
                store.scenes[name]=(None,target)
                z=rng.normal(size=(5,17,19)).astype(np.float32)
                np.savez_compressed(Path(temp)/(name+'.npz'),**v3.compact(z))
            thresholds=[None,.15,.25,.30,.35,.45,.55,.65]
            many=v3.cache_metrics_many(store,list(store.scenes),temp,thresholds)
            for threshold in thresholds:
                self.assertEqual(many[threshold],v3.cache_metrics(store,list(store.scenes),temp,threshold))

    def test_precision_guard_rejects_high_recall_false_alarms(self):
        good=detailed(np.diag([100,20,30,10,30]))
        guards={'oil_precision':.57,'miou':.55,'accuracy':.9,'sea_iou':.91,'land_iou':.67}
        self.assertTrue(v3.eligible(good,guards))
        bad={**good,'precision':[1.,.4,1.,1.,1.]}
        self.assertFalse(v3.eligible(bad,guards))

    def test_fast_boundary_morphology_matches_rank_filters(self):
        from PIL import Image,ImageFilter
        from v3_analysis import morph
        y=np.random.default_rng(7).random((77,93))>.8
        for radius in (1,3):
            for erode in (False,True):
                rank=ImageFilter.MinFilter if erode else ImageFilter.MaxFilter
                expected=np.asarray(Image.fromarray(y.astype(np.uint8)*255).filter(rank(2*radius+1)))>0
                self.assertTrue(np.array_equal(morph(y,radius,erode),expected))

    @unittest.skipUnless(torch.cuda.is_available(),'RNG resume test requires CUDA')
    def test_interrupted_epoch_resume_keeps_completed_history(self):
        store=self.store(); split={'train':['training'],'val':['validation']}
        metrics=detailed(np.diag([100,20,30,10,30])); metrics.update(loss=.1,seconds=.01,optimizer_steps=1,amp_skipped_steps=0,peak_allocated_mib=1.)
        model=nn.Conv2d(3,5,1)
        def load(*args):
            m=nn.Conv2d(3,5,1); m.load_state_dict(model.state_dict())
            return m,{'state_dict':{k:v.clone() for k,v in model.state_dict().items()},'model':'fake','encoder':'fake'}
        guards={'oil_precision':.5,'miou':.5,'accuracy':.5,'sea_iou':.5,'land_iou':.5}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'models').mkdir()
            with patch.object(v3,'OUT',root/'results'),patch.object(v3,'MODELS',root/'models'),patch.object(v3,'ROOT',root),patch.object(v3,'SOURCE',root/'V2_A.pth'),patch.object(v3,'load_model',load),patch.object(v3,'evaluate',return_value=metrics):
                with patch.object(v3,'train_epoch',side_effect=[metrics,RuntimeError('simulated interruption')]):
                    with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                        v3.experiment('TEST',v3.SPECS['V3_R'],store,split,{'guardrails':guards})
                self.assertEqual(len(v3.READ(root/'results/checkpoints/TEST/history.json')),1)
                with patch.object(v3,'train_epoch',return_value=metrics) as train:
                    result=v3.experiment('TEST',v3.SPECS['V3_R'],store,split,{'guardrails':guards})
                self.assertEqual(result['epochs_completed'],3)  # patience=2 after epoch 1
                self.assertEqual(train.call_count,2)
                self.assertEqual(result['optimizer_steps'],3)


if __name__=='__main__': unittest.main()
