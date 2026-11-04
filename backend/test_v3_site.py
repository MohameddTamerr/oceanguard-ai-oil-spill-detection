"""Website contract and real locked-model CUDA integration tests."""
import base64
import io
import unittest
from unittest.mock import AsyncMock,patch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from backend import v3_main as site
from core import COLORS
from v3_infer import infer
from v3_pipeline import ROOT, OUT, READ


class V3SiteTests(unittest.TestCase):
    def setUp(self): self.client=TestClient(site.app)

    def test_health_identifies_actual_winner(self):
        response=self.client.get('/api/health'); self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['active_experiments']['V3_OIL'],READ(OUT/'selected_model.json')['tag'])

    def test_invalid_upload(self):
        response=self.client.post('/api/predict',data={'experiment':'V3_OIL'},files={'file':('bad.png',b'invalid','image/png')})
        self.assertEqual(response.status_code,400)

    def test_original_d2_is_still_available(self):
        with patch.object(site.baseline,'predict',new_callable=AsyncMock,return_value={'experiment':'D2'}) as original:
            response=self.client.post('/api/predict',data={'experiment':'D2_BASELINE'},files={'file':('x.png',b'x','image/png')})
            self.assertEqual(response.status_code,200); self.assertEqual(response.json()['resolved_experiment'],'D2_BASELINE')
            self.assertEqual(original.await_args.args[1],'D2')

    def test_standalone_checkpoint_matches_native_website_prediction(self):
        # Training image only: this integration test never reads the test set.
        image_path=ROOT/'data/train/images/img_0001.jpg'
        selected=READ(OUT/'selected_model.json')
        ids,payload=infer(image_path,ROOT/selected['checkpoint'],'cuda')
        with image_path.open('rb') as stream:
            response=self.client.post('/api/predict',data={'experiment':'V3_OIL'},files={'file':('img.jpg',stream,'image/jpeg')})
        self.assertEqual(response.status_code,200); result=response.json()
        self.assertEqual(result['resolved_experiment'],selected['tag'])
        self.assertEqual(result['checkpoint_sha256'],selected['sha256'])
        mask=np.array(Image.open(io.BytesIO(base64.b64decode(result['mask'].split(',',1)[1]))).convert('RGB'))
        self.assertTrue(np.array_equal(mask,COLORS[ids]))
        self.assertEqual(sum(result['counts'].values()),ids.size)
        self.assertEqual((result['height'],result['width']),ids.shape)


if __name__=='__main__': unittest.main()
