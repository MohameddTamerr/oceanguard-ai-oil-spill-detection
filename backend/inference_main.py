"""Optional inference-optimized API; original backend and checkpoints untouched."""
import base64
import io
import os
import threading
import time
from functools import lru_cache
import numpy as np
from PIL import Image
import torch
from fastapi import FastAPI,File,Form,UploadFile,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from backend import main as baseline
from core import CLASSES,colorize
from inference_search import OUT,READ,load_bundle,predict as predict_ids

app=FastAPI(title='OceanGuard AI inference optimization')
app.add_middleware(CORSMiddleware,allow_origins=os.getenv('CORS_ORIGINS','http://localhost:5173,http://127.0.0.1:5173').split(','),allow_methods=['GET','POST'],allow_headers=['*'])
LOCK=threading.Lock()


@lru_cache(maxsize=1)
def active():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    return load_bundle(os.getenv('INFERENCE_DEVICE','cuda' if torch.cuda.is_available() else 'cpu'))


def native(data,requested):
    try:
        with Image.open(io.BytesIO(data)) as im:image=np.array(im.convert('RGB'))
    except Exception as error:raise HTTPException(400,'Unsupported image') from error
    with LOCK:
        models,c=active();device=next(next(iter(models.values())).parameters()).device
        if device.type=='cuda':torch.cuda.synchronize()
        start=time.perf_counter();ids=predict_ids(models,image,c)
        if device.type=='cuda':torch.cuda.synchronize()
        elapsed=(time.perf_counter()-start)*1000
    stream=io.BytesIO();colorize(ids).save(stream,format='PNG');h,w=ids.shape
    return {'experiment':requested,'resolved_experiment':c['tag'],'checkpoint_sha256':c['sha256'],
        'width':w,'height':h,'inference_ms':round(elapsed,1),'tile_stride':c['stride'],'tta':c['tta'],
        'oil_threshold':c['threshold'],'v2_probability_weight':c['v2_weight'],
        'mask':'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode(),
        'counts':{name:int((ids==i).sum()) for i,name in enumerate(CLASSES)},
        'percentages':{name:round(float((ids==i).mean()*100),2) for i,name in enumerate(CLASSES)}}


@app.get('/api/health')
def health():
    ready=(OUT/'selected_model.json').exists();c=READ(OUT/'selected_model.json') if ready else {}
    return {'status':'ok','models':{**{tag:baseline.checkpoint_path(tag).exists() for tag in ('U1','U2','D1')},'D2':ready},
        'active_experiments':{'D2':c.get('tag')},'tile_stride':c.get('stride'),'tta':c.get('tta'),
        'oil_threshold':c.get('threshold'),'v2_probability_weight':c.get('v2_weight')}


@app.post('/api/predict')
async def predict(file:UploadFile=File(...),experiment:str=Form('D2')):
    if experiment in ('D2','INFERENCE_SELECTED'):
        data=await file.read()
        if len(data)>15*1024*1024:raise HTTPException(413,'Image exceeds 15 MB')
        return await run_in_threadpool(native,data,experiment)
    if experiment=='D2_BASELINE':return await baseline.predict(file,'D2')
    return await baseline.predict(file,experiment)
