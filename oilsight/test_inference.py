import io
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest
from oilsight.inference import decode_image, decode_annotation, evaluate, rendered
from oilsight.registry import BY_KEY, FAMILIES
from oilsight.dashboard import render
from oilsight.evaluation import confusion, metrics, export_csv


def image_bytes(array,mode=None,fmt='PNG'):
    stream=io.BytesIO();Image.fromarray(array,mode=mode).save(stream,format=fmt);return stream.getvalue()


class OilSightTests(unittest.TestCase):
    def test_grayscale_is_replicated_without_contrast_stretch(self):
        gray=np.array([[0,22],[151,255]],dtype=np.uint8)
        rgb=np.asarray(decode_image(image_bytes(gray)))
        np.testing.assert_array_equal(rgb[:,:,0],gray)
        np.testing.assert_array_equal(rgb[:,:,1],gray)
        np.testing.assert_array_equal(rgb[:,:,2],gray)

    def test_high_bit_tiff_is_rejected_not_silently_clipped(self):
        data=image_bytes(np.array([[0,1024]],dtype=np.uint16),fmt='TIFF')
        with self.assertRaisesRegex(ValueError,'16-bit'):decode_image(data)

    def test_ground_truth_and_live_metrics(self):
        gt=np.array([[0,1],[1,2]],np.uint8)
        decoded=decode_annotation(image_bytes(gt),(2,2))
        prediction=np.array([[0,1],[2,2]],np.uint8)
        scores=evaluate(prediction,decoded)
        self.assertAlmostEqual(scores['iou'][1],.5)
        self.assertAlmostEqual(scores['miou'],(1+.5+.5)/3)
        self.assertIsNone(scores['iou'][3])
        with self.assertRaisesRegex(ValueError,'dimensions'):decode_annotation(image_bytes(gt),(3,2))
        with self.assertRaisesRegex(ValueError,'class IDs'):decode_annotation(image_bytes(np.array([[7]],np.uint8)),(1,1))

    def test_mask_and_overlay(self):
        image=Image.fromarray(np.full((2,2,3),100,dtype=np.uint8))
        mask,overlay=rendered(image,np.array([[0,1],[2,4]],np.uint8),.5)
        np.testing.assert_array_equal(np.asarray(mask)[0,1],[0,255,255])
        np.testing.assert_array_equal(np.asarray(overlay)[0,0],[100,100,100])

    def test_unimplemented_architectures_are_unavailable(self):
        self.assertEqual(len(FAMILIES),4)
        for key in ['LINKNET','PSPNET','DLV2','DLV2MS']:self.assertFalse(BY_KEY[key].available)

    def test_dashboard_shows_iou_only_for_supplied_truth(self):
        image=Image.fromarray(np.zeros((2,2,3),dtype=np.uint8))
        result={'ids':np.array([[0,1],[1,2]],dtype=np.uint8),'seconds':.5}
        without=render(image,result,.5,None)
        self.assertIn('Upload a ground-truth mask',without)
        self.assertNotIn('metric-cell',without)
        with_truth=render(image,result,.5,result['ids'])
        self.assertEqual(with_truth.count('metric-cell'),5)
        self.assertIn('Oil coverage 50.00%',with_truth)
        self.assertIn('Oil Spill',with_truth)

    def test_official_confusion_excludes_unknown_pixels(self):
        gt=np.array([[0,1,255],[1,2,3]],dtype=np.uint8)
        pred=np.array([[0,1,1],[2,2,0]],dtype=np.uint8)
        cm=confusion(pred,gt);self.assertEqual(int(cm.sum()),5)
        result=metrics(cm);self.assertAlmostEqual(result['iou'][1],.5)
        res={'metrics':result,'images':1,'seconds':1.,'identity':{'metric_protocol':'test'}}
        content=export_csv([('Model',res)]).decode('utf-8-sig')
        self.assertIn('Confusion',content);self.assertIn('Per-class',content)

    def test_three_pages_and_unavailable_selection_render(self):
        at=AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=50).run()
        self.assertFalse(at.exception)
        [r for r in at.radio if r.label=='Navigation'][0].set_value('Compare models').run(timeout=90)
        self.assertFalse(at.exception)
        at.get('segmented_control')[0].set_value('Uploaded image').run()
        self.assertTrue(any('upload a scene' in x.value.lower() for x in at.info))
        [r for r in at.radio if r.label=='Navigation'][0].set_value('Model insights').run()
        self.assertFalse(at.exception)
        self.assertTrue(any('published benchmark' in x.value.lower() for x in at.markdown))
        at.selectbox[0].select('Advanced Experiments').run()
        at.selectbox[1].select('LinkNet').run()
        self.assertFalse(at.exception)
        self.assertTrue(any('Unavailable' in str(x.value) for x in at.get('html')))


if __name__=='__main__':unittest.main()
