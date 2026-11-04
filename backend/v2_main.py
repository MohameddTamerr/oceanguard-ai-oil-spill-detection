"""Optional website backend for the locked V2 model; baseline files untouched.

Run: python -m uvicorn backend.v2_main:app --host 127.0.0.1 --port 8000
The existing website's D2 button serves the locked V2_A native-tile predictor.
U1/U2/D1 remain baseline routes; D2_BASELINE explicitly requests original D2.
"""
import base64
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from backend import main as baseline
from core import CLASSES, colorize
from v2_pipeline import ROOT, OUT, load_model, predict_scene, sha

app = FastAPI(title='OceanGuard AI V2 API', description='D2 website selection serves the locked V2 winner using native tiling.')
app.add_middleware(CORSMiddleware,
                   allow_origins=os.getenv('CORS_ORIGINS', 'http://localhost:5173').split(','),
                   allow_methods=['GET', 'POST'], allow_headers=['*'])
INFERENCE_LOCK = threading.Lock()


def selected_configuration():
    return json.loads((OUT / 'selected_model.json').read_text())


@lru_cache(maxsize=1)
def native_model():
    selected = selected_configuration()
    checkpoint = Path(selected['checkpoint'])
    if not checkpoint.exists():
        filename = selected['checkpoint'].replace('\\', '/').split('/')[-1]
        checkpoint = ROOT / 'saved_models_v2' / filename
    if sha(checkpoint) != selected['sha256']:
        raise RuntimeError('Selected V2 checkpoint checksum mismatch')
    device = torch.device(os.getenv('INFERENCE_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
    model, metadata = load_model(checkpoint, device)
    if metadata.get('experiment') != selected['tag'] or metadata.get('normalization') != 'imagenet':
        raise RuntimeError('Checkpoint does not match the locked V2 configuration')
    return model, selected, device


def native_prediction(data, requested):
    try:
        with Image.open(io.BytesIO(data)) as source:
            image = np.array(source.convert('RGB'))
    except Exception as error:
        raise HTTPException(400, 'Unsupported image') from error
    # Serialize native inference so concurrent requests cannot multiply GPU use.
    with INFERENCE_LOCK:
        model, selected, device = native_model()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        ids = predict_scene(model, image, geometry=selected['geometry'], batch=1)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        milliseconds = (time.perf_counter() - start) * 1000
    stream = io.BytesIO()
    colorize(ids).save(stream, format='PNG')
    height, width = ids.shape
    return {'experiment': requested, 'resolved_experiment': selected['tag'],
            'checkpoint_sha256': selected['sha256'], 'inference_geometry': selected['geometry'],
            'width': width, 'height': height, 'inference_ms': round(milliseconds, 1),
            'mask': 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode(),
            'counts': {name: int((ids == index).sum()) for index, name in enumerate(CLASSES)},
            'percentages': {name: round(float((ids == index).mean() * 100), 2) for index, name in enumerate(CLASSES)}}


@app.get('/api/health')
def health():
    ready = (OUT / 'selected_model.json').exists()
    selected = selected_configuration() if ready else {}
    models = {tag: baseline.checkpoint_path(tag).exists() for tag in ('U1', 'U2', 'D1')}
    models.update(D2=ready, V2_A=ready, D2_BASELINE=baseline.checkpoint_path('D2').exists())
    return {'status': 'ok', 'models': models, 'active_experiments': {'D2': selected.get('tag')},
            'inference_geometry': selected.get('geometry'), 'loaded_checkpoint_verified': bool(native_model.cache_info().currsize)}


@app.post('/api/predict')
async def predict(file: UploadFile = File(...), experiment: str = Form('D2')):
    if experiment in ('D2', 'V2_A'):
        data = await file.read()
        if len(data) > 15 * 1024 * 1024:
            raise HTTPException(413, 'Image exceeds 15 MB')
        return await run_in_threadpool(native_prediction, data, experiment)
    if experiment == 'D2_BASELINE':
        result = await baseline.predict(file, 'D2')
        result['resolved_experiment'] = 'D2_BASELINE'
        return result
    return await baseline.predict(file, experiment)
