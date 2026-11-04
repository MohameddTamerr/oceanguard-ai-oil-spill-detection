import base64
import io
import unittest
from unittest.mock import AsyncMock,patch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from backend import inference_main as site
from inference_search import ROOT,OUT,READ
from inference_artifacts import expected
from core import COLORS


class InferenceSiteTests(unittest.TestCase):
    def setUp(self):self.client=TestClient(site.app)
    def test_health_reports_locked_configuration(self):
        c=READ(OUT/'selected_model.json');r=self.client.get('/api/health')
        self.assertEqual(r.status_code,200);self.assertEqual(r.json()['active_experiments']['D2'],c['tag'])
        self.assertEqual(r.json()['tile_stride'],c['stride']);self.assertEqual(r.json()['tta'],c['tta'])
    def test_invalid_input(self):
        r=self.client.post('/api/predict',data={'experiment':'D2'},files={'file':('bad.png',b'invalid','image/png')})
        self.assertEqual(r.status_code,400)
    def test_original_d2_route_preserved(self):
        with patch.object(site.baseline,'predict',new_callable=AsyncMock,return_value={'experiment':'D2'}) as original:
            r=self.client.post('/api/predict',data={'experiment':'D2_BASELINE'},files={'file':('x.png',b'x','image/png')})
            self.assertEqual(r.status_code,200);self.assertEqual(original.await_args.args[1],'D2')
    def test_cuda_website_matches_locked_validation_cache(self):
        c=READ(OUT/'selected_model.json');name=READ(ROOT/'runs/split.json')['val'][0]
        with (ROOT/'data/train/images'/name).open('rb') as stream:
            r=self.client.post('/api/predict',data={'experiment':'D2'},files={'file':(name,stream,'image/jpeg')})
        self.assertEqual(r.status_code,200);data=r.json()
        color=np.array(Image.open(io.BytesIO(base64.b64decode(data['mask'].split(',',1)[1]))).convert('RGB'))
        ids=expected(name,c);np.testing.assert_array_equal(color,COLORS[ids])
        self.assertEqual(sum(data['counts'].values()),ids.size);self.assertEqual(data['checkpoint_sha256'],c['sha256'])


if __name__=='__main__':unittest.main()
