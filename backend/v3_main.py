"""Optional V3 API. V3_OIL selects the locked oil model; original experiment IDs remain unchanged.

Run python -m uvicorn backend.v3_main:app --host 127.0.0.1 --port 8000
Original backend, V2 backend, frontend, and baseline models remain untouched.
"""
import base64
from functools import lru_cache
import io
import os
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
from v2_pipeline import load_model, sha
from v3_pipeline import ROOT, OUT, READ, predict as predict_ids

app=FastAPI(title='OceanGuard AI V3 — Oil Priority')
app.add_middleware(CORSMiddleware,allow_origins=os.getenv('CORS_ORIGINS','http://localhost:5173,http://127.0.0.1:5173').split(','),allow_methods=['GET','POST'],allow_headers=['*'])
INFERENCE_LOCK=threading.Lock()


@lru_cache(maxsize=1)
def native_model():
    selected=READ(OUT/'selected_model.json'); checkpoint=ROOT/selected['checkpoint']
    if sha(checkpoint)!=selected['sha256']: raise RuntimeError('Locked V3 checkpoint hash mismatch')
    device=torch.device(os.getenv('INFERENCE_DEVICE','cuda' if torch.cuda.is_available() else 'cpu'))
    torch.set_num_threads(4)
    model,payload=load_model(checkpoint,device)
    if payload['experiment']!=selected['tag'] or payload['normalization']!='imagenet' or payload['classes']!=CLASSES:
        raise RuntimeError('Checkpoint identity or preprocessing differs from lock')
    if payload['inference']['stride']!=selected['stride'] or payload['inference'].get('oil_threshold')!=selected['oil_threshold']:
        raise RuntimeError('Checkpoint policy differs from validation lock')
    return model,selected,device


def native_prediction(data,requested):
    try:
        with Image.open(io.BytesIO(data)) as image: rgb=np.array(image.convert('RGB'))
    except Exception as error: raise HTTPException(400,'Unsupported image') from error
    with INFERENCE_LOCK:
        model,selected,device=native_model()
        if device.type=='cuda': torch.cuda.synchronize()
        start=time.perf_counter()
        ids=predict_ids(model,rgb,selected['stride'],selected['oil_threshold'],batch=2)
        if device.type=='cuda': torch.cuda.synchronize()
        milliseconds=(time.perf_counter()-start)*1000
    stream=io.BytesIO(); colorize(ids).save(stream,format='PNG'); h,w=ids.shape
    return {'experiment':requested,'resolved_experiment':selected['tag'],'checkpoint_sha256':selected['sha256'],
            'inference_geometry':'native tiled','tile_stride':selected['stride'],'oil_threshold':selected['oil_threshold'],
            'width':w,'height':h,'inference_ms':round(milliseconds,1),
            'mask':'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode(),
            'counts':{name:int((ids==i).sum()) for i,name in enumerate(CLASSES)},
            'percentages':{name:round(float((ids==i).mean()*100),2) for i,name in enumerate(CLASSES)}}


@app.get('/api/health')
def health():
    ready=(OUT/'selected_model.json').exists(); selected=READ(OUT/'selected_model.json') if ready else {}
    models={tag:baseline.checkpoint_path(tag).exists() for tag in ('U1','U2','D1')}
    models.update(D2=baseline.checkpoint_path('D2').exists(),V3_OIL=ready,D2_BASELINE=baseline.checkpoint_path('D2').exists())
    return {'status':'ok','models':models,'active_experiments':{'V3_OIL':selected.get('tag')},
            'oil_priority':True,'tile_stride':selected.get('stride'),'oil_threshold':selected.get('oil_threshold'),
            'checkpoint_verified':bool(native_model.cache_info().currsize)}


@app.post('/api/predict')
async def predict(file:UploadFile=File(...),experiment:str=Form('D2')):
    if experiment == 'V3_OIL':
        data=await file.read()
        if len(data)>15*1024*1024: raise HTTPException(413,'Image exceeds 15 MB')
        return await run_in_threadpool(native_prediction,data,experiment)
    if experiment=='D2_BASELINE':
        result=await baseline.predict(file,'D2'); result['resolved_experiment']='D2_BASELINE'; return result
    return await baseline.predict(file,experiment)
