import base64
import io
import unittest
from unittest.mock import AsyncMock,patch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from backend import fast_main as site
from fast_inference import ROOT,OUT,READ
from core import COLORS


class FastSiteTests(unittest.TestCase):
    def setUp(self):self.client=TestClient(site.app)
    def test_health(self):
        r=self.client.get('/api/health');self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()['runtime_engine'],'batch16_gpu')
    def test_invalid_input(self):
        r=self.client.post('/api/predict',data={'experiment':'D2'},files={'file':('bad.png',b'invalid','image/png')})
        self.assertEqual(r.status_code,400)
    def test_original_d2_preserved(self):
        with patch.object(site.baseline,'predict',new_callable=AsyncMock,return_value={'experiment':'D2'}) as old:
            r=self.client.post('/api/predict',data={'experiment':'D2_BASELINE'},files={'file':('x.png',b'x','image/png')})
            self.assertEqual(r.status_code,200);self.assertEqual(old.await_args.args[1],'D2')
    def test_real_cuda_prediction_matches_saved_validation_mask(self):
        chosen=READ(OUT/'optimized_configuration.json');name=READ(ROOT/'runs/split.json')['val'][0]
        with (ROOT/'data/train/images'/name).open('rb') as stream:
            r=self.client.post('/api/predict',data={'experiment':'D2'},files={'file':(name,stream,'image/jpeg')})
        self.assertEqual(r.status_code,200);data=r.json()
        actual=np.array(Image.open(io.BytesIO(base64.b64decode(data['mask'].split(',',1)[1]))).convert('RGB'))
        expected=np.load(OUT/'validation_predictions'/chosen['policy']['tag']/(name+'.npy'))
        np.testing.assert_array_equal(actual,COLORS[expected]);self.assertEqual(sum(data['counts'].values()),expected.size)


if __name__=='__main__':unittest.main()
