"""Opt-in fast GPU API; existing ensemble API/configuration stays unchanged."""
import base64
import io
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
from fast_inference import OUT,READ,load_optimized,fast_probability,postprocess

app=FastAPI(title='OceanGuard AI — validated fast GPU inference')
app.add_middleware(CORSMiddleware,allow_origins=['http://localhost:5173','http://127.0.0.1:5173'],allow_methods=['GET','POST'],allow_headers=['*'])
LOCK=threading.Lock()


@lru_cache(maxsize=1)
def active():
    if not torch.cuda.is_available():raise HTTPException(503,'CUDA is required for this optimized backend; the original backend remains available')
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    return load_optimized()


def native(data,requested):
    try:
        with Image.open(io.BytesIO(data)) as im:image=np.array(im.convert('RGB'))
    except Exception as error:raise HTTPException(400,'Unsupported image') from error
    with LOCK:
        models,c=active();torch.cuda.synchronize();start=time.perf_counter()
        probability=fast_probability(models,image,c['policy'],c['engine'])
        ids=postprocess(probability,c['policy']['threshold'],c['postprocess']);torch.cuda.synchronize();elapsed=time.perf_counter()-start
    stream=io.BytesIO();colorize(ids).save(stream,format='PNG');h,w=ids.shape
    return {'experiment':requested,'resolved_experiment':c['policy']['tag'],'runtime_engine':c['engine']['name'],
        'width':w,'height':h,'inference_ms':round(elapsed*1000,1),'postprocessing':c['postprocess'],
        'mask':'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode(),
        'counts':{name:int((ids==i).sum()) for i,name in enumerate(CLASSES)},
        'percentages':{name:round(float((ids==i).mean()*100),2) for i,name in enumerate(CLASSES)}}


@app.get('/api/health')
def health():
    ready=(OUT/'optimized_configuration.json').exists();c=READ(OUT/'optimized_configuration.json') if ready else {}
    return {'status':'ok','models':{**{tag:baseline.checkpoint_path(tag).exists() for tag in ('U1','U2','D1')},'D2':ready},
        'active_experiments':{'D2':c.get('policy',{}).get('tag')},'runtime_engine':c.get('engine',{}).get('name'),
        'postprocessing':c.get('postprocess'),'original_ensemble_unchanged':True}


@app.post('/api/predict')
async def predict(file:UploadFile=File(...),experiment:str=Form('D2')):
    if experiment in ('D2','FAST_SELECTED'):
        data=await file.read()
        if len(data)>15*1024*1024:raise HTTPException(413,'Image exceeds 15 MB')
        return await run_in_threadpool(native,data,experiment)
    if experiment=='D2_BASELINE':return await baseline.predict(file,'D2')
    return await baseline.predict(file,experiment)
