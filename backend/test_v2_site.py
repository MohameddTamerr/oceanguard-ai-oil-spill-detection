"""Website-contract checks; only a training image is used for real inference."""
import base64
import gc
import io
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
from PIL import Image
import torch
from fastapi.testclient import TestClient
from backend import v2_main as api
from core import COLORS


class V2WebsiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.client = TestClient(api.app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        api.native_model.cache_clear()
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    def test_health_identifies_actual_model(self):
        response = self.client.get('/api/health')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['active_experiments']['D2'], 'V2_A')
        self.assertEqual(response.json()['inference_geometry'], 'patch')
        self.assertTrue(response.json()['models']['D2_BASELINE'])

    def test_invalid_input_and_unknown_model(self):
        bad = self.client.post('/api/predict', data={'experiment': 'D2'}, files={'file': ('bad.png', b'not an image')})
        self.assertEqual(bad.status_code, 400)
        unknown = self.client.post('/api/predict', data={'experiment': 'unknown'}, files={'file': ('bad.png', b'x')})
        self.assertEqual(unknown.status_code, 400)

    def test_original_d2_remains_explicitly_available(self):
        with patch.object(api.baseline, 'predict', new_callable=AsyncMock, return_value={'experiment': 'D2'}) as original:
            response = self.client.post('/api/predict', data={'experiment': 'D2_BASELINE'}, files={'file': ('fixture.png', b'fixture')})
        self.assertEqual(response.json()['resolved_experiment'], 'D2_BASELINE')
        original.assert_awaited_once()
        self.assertEqual(original.await_args.args[1], 'D2')

    @unittest.skipUnless(torch.cuda.is_available(), 'Real CUDA inference check requires CUDA')
    def test_winner_actual_cuda_inference_matches_standalone(self):
        path = api.ROOT / 'data/train/images/img_0001.jpg'
        with patch.dict('os.environ', {'INFERENCE_DEVICE': 'cuda'}):
            response = self.client.post('/api/predict', data={'experiment': 'D2'}, files={'file': (path.name, path.read_bytes(), 'image/jpeg')})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result['resolved_experiment'], 'V2_A')
        self.assertEqual(result['checkpoint_sha256'], api.selected_configuration()['sha256'])
        self.assertEqual(result['inference_geometry'], 'patch')
        self.assertEqual((result['height'], result['width']), (650, 1250))
        self.assertEqual(sum(result['counts'].values()), 650 * 1250)
        with Image.open(api.OUT / 'inference_example.png') as source:
            expected = COLORS[np.asarray(source)]
        decoded = np.array(Image.open(io.BytesIO(base64.b64decode(result['mask'].split(',')[1]))))
        np.testing.assert_array_equal(decoded, expected)
        self.assertTrue(next(api.native_model()[0].parameters()).is_cuda)


if __name__ == '__main__': unittest.main()
