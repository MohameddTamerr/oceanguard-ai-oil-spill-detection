"""Tests for V2's scientifically consequential invariants."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from torch import nn
from core import create_model
from v2_pipeline import initialize_decoder, state_sha, segmentation_loss, letterbox, positions, detailed, TrainingSet
import v2_pipeline as v2


class V2Tests(unittest.TestCase):
    def test_initialization_encoder_and_common_head(self):
        torch.set_num_threads(2)
        model=create_model('deeplab',False)
        encoder=state_sha(model.encoder.state_dict())
        initial=state_sha(model.decoder.state_dict())
        torch.manual_seed(42); report=initialize_decoder(model,'he')
        he=state_sha(model.decoder.state_dict()); head=state_sha(model.segmentation_head.state_dict())
        self.assertTrue(report['encoder_preserved'])
        self.assertEqual(encoder,state_sha(model.encoder.state_dict()))
        self.assertNotEqual(initial,he)
        torch.manual_seed(42); initialize_decoder(model,'xavier')
        self.assertEqual(encoder,state_sha(model.encoder.state_dict()))
        self.assertNotEqual(he,state_sha(model.decoder.state_dict()))
        self.assertEqual(head,state_sha(model.segmentation_head.state_dict()))
        for module in model.decoder.modules():
            if isinstance(module,nn.BatchNorm2d):
                self.assertTrue(torch.equal(module.weight,torch.ones_like(module.weight)))
                self.assertTrue(torch.equal(module.bias,torch.zeros_like(module.bias)))

    def test_ignored_pixels_have_zero_gradient(self):
        for focal in (False,True):
            logits=torch.randn(1,5,3,4,requires_grad=True); target=torch.zeros(1,3,4,dtype=torch.long)
            target[:,:,2:]=255
            loss=segmentation_loss(logits,target,torch.tensor([.5,2.,1.,5.,1.]),focal)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(logits.grad[:,:,:,2:].abs().sum().item(),0)
            self.assertGreater(logits.grad[:,:,:,:2].abs().sum().item(),0)

    def test_all_ignored(self):
        z=torch.randn(1,5,4,4,requires_grad=True)
        loss=segmentation_loss(z,torch.full((1,4,4),255,dtype=torch.long))
        loss.backward(); self.assertEqual(float(loss.detach()),0); self.assertEqual(float(z.grad.abs().sum()),0)

    def test_letterbox_and_coverage(self):
        image=np.full((650,1250,3),123,np.uint8); mask=np.ones((650,1250),np.uint8)
        im,y,(left,top,w,h)=letterbox(image,mask)
        self.assertEqual(im.shape,(256,256,3)); self.assertTrue(np.all(y[:top]==255))
        self.assertTrue(np.all(y[top:top+h,left:left+w]==1))
        for length in (100,256,257,650,1250):
            cover=np.zeros(max(length,256),np.int32)
            for start in positions(length): cover[start:start+256]+=1
            self.assertTrue(np.all(cover>0))

    def test_class_aware_crop_alignment_and_reproducibility(self):
        class Store: pass
        store=Store(); image=np.zeros((320,500,3),np.uint8); target=np.zeros((320,500),np.uint8)
        image[130:140,250:260]=255; target[130:140,250:260]=3
        store.scenes={'ship':(image,target)}; store.anchors={('ship',3):np.flatnonzero(target==3)}
        ds=TrainingSet(store,['ship'],'patch',True)
        for epoch in range(20):
            ds.epoch=epoch; x,y=ds[0]; xx,yy=ds[0]
            self.assertTrue(torch.equal(x,xx)); self.assertTrue(torch.equal(y,yy))
            # Image intensities and mask undergo exactly the same crop/flips/rotation.
            self.assertTrue(torch.equal(x[0]>0,y==3))

    def test_metrics_zero_prediction_is_not_missing(self):
        matrix=np.diag([100,20,20,0,20]); matrix[3,0]=5
        metrics=detailed(matrix)
        self.assertEqual(metrics['iou'][3],0)
        self.assertEqual(metrics['recall'][3],0)
        self.assertIsNone(metrics['precision'][3])

    def test_scratch_unet_he_xavier(self):
        from core import UNet
        from v2_initialization import initialize_scratch_unet
        torch.set_num_threads(2)
        for method in ('he','xavier'):
            model=initialize_scratch_unet(UNet(),method)
            logits=model(torch.randn(2,3,32,32))
            loss=segmentation_loss(logits,torch.randint(0,5,(2,32,32)))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(float(model.e1.net[0].weight.grad.abs().sum()),0)
        with self.assertRaises(TypeError): initialize_scratch_unet(nn.Conv2d(3,5,1))

    def test_training_anchors_independent_of_validation_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for folder in ('images','labels'): (root/'data/train'/folder).mkdir(parents=True)
            for name in ('a_validation','z_training'):
                Image.new('RGB',(400,300),'white').save(root/f'data/train/images/{name}.png')
                Image.new('RGB',(400,300),(153,76,0)).save(root/f'data/train/labels/{name}.png')
            with patch.object(v2,'ROOT',root):
                a=v2.SceneStore('train',['z_training.png'],anchor_names=['z_training.png'])
                b=v2.SceneStore('train',['a_validation.png','z_training.png'],anchor_names=['z_training.png'])
                self.assertEqual(set(b.anchors),{('z_training.png',3)})
                np.testing.assert_array_equal(a.anchors[('z_training.png',3)],b.anchors[('z_training.png',3)])
                x,y=v2.TrainingSet(a,['z_training.png'],'patch',True)[0]
                xx,yy=v2.TrainingSet(b,['z_training.png'],'patch',True)[0]
                self.assertTrue(torch.equal(x,xx)); self.assertTrue(torch.equal(y,yy))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_v2_epoch_boundary_resume_and_strict_configuration(self):
        # Real CUDA optimizer/AMP steps on a tiny temporary fixture. Metrics here
        # are fixture diagnostics, never project benchmark or quality evidence.
        class Store: pass
        store=Store(); store.anchors={}; rng=np.random.default_rng(10)
        store.scenes={str(i):(rng.integers(0,256,(32,32,3),dtype=np.uint8),rng.integers(0,5,(32,32),dtype=np.uint8)) for i in range(6)}
        split={'train':['0','1','2','3'],'val':['4','5']}
        baseline={'miou':0.,'accuracy':0.}
        def tiny_loader(*args,**kwargs):
            return nn.Conv2d(3,5,1).cuda(),{'model':'deeplab','encoder':'fixture','size':256,'normalization':'imagenet','classes':v2.CLASSES}
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'models').mkdir(); source=root/'source'; source.write_text('fixture')
            with patch.object(v2,'OUT',root),patch.object(v2,'MODELS',root/'models'),patch.object(v2,'SOURCE',source),patch.object(v2,'load_model',side_effect=tiny_loader):
                full=v2.experiment('full',{'geometry':'global'},store,split,baseline,np.ones(5,np.float32),epochs=2)
                original=v2.evaluate; calls=0
                def interrupted(*args,**kwargs):
                    nonlocal calls
                    calls+=1
                    if calls==2: raise RuntimeError('simulated interruption')
                    return original(*args,**kwargs)
                with patch.object(v2,'evaluate',side_effect=interrupted),self.assertRaisesRegex(RuntimeError,'simulated'):
                    v2.experiment('resume',{'geometry':'global'},store,split,baseline,np.ones(5,np.float32),epochs=2)
                resumed=v2.experiment('resume',{'geometry':'global'},store,split,baseline,np.ones(5,np.float32),epochs=2)
                a=torch.load(root/'checkpoints/full/last.pt',map_location='cpu',weights_only=False)
                b=torch.load(root/'checkpoints/resume/last.pt',map_location='cpu',weights_only=False)
                for name in a['model']: torch.testing.assert_close(a['model'][name],b['model'][name],rtol=0,atol=0)
                self.assertEqual(resumed['epochs_completed'],2)
                self.assertEqual(full['best_epoch'],resumed['best_epoch'])
                with self.assertRaisesRegex(ValueError,'configuration differs'):
                    v2.experiment('resume',{'geometry':'global','weighted':True},store,split,baseline,np.ones(5,np.float32),epochs=2)


if __name__=='__main__': unittest.main()
