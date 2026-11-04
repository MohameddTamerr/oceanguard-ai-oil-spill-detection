import io,sys,os,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ml'))
import numpy as np
from PIL import Image
from fastapi import FastAPI,UploadFile,File,Form,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import torch
from core import create_model,colorize,CLASSES,preprocess_image
app=FastAPI(title='OceanGuard AI API')
app.add_middleware(CORSMiddleware,allow_origins=os.getenv('CORS_ORIGINS','http://localhost:5173').split(','),allow_methods=['GET','POST'],allow_headers=['*'])
ROOT=Path(os.getenv('CHECKPOINT_DIR',str(Path(__file__).resolve().parents[1]/'runs')))
CACHE={}
SAVED_ROOT=Path(os.getenv('SAVED_MODEL_DIR',str(Path(__file__).resolve().parents[1]/'saved_models')))

def checkpoint_path(tag):
    legacy=ROOT/tag/'best.pt'
    return legacy if legacy.exists() else SAVED_ROOT/f'{tag}_best.pth'
def load(tag):
    if tag not in ('U1','U2','D1','D2'):raise HTTPException(400,'Invalid experiment')
    path=checkpoint_path(tag)
    if not path.exists():raise HTTPException(503,f'No trained checkpoint for {tag}. Train models first.')
    if tag not in CACHE:
        # Keep laptop VRAM available for training. Opt into GPU inference explicitly.
        device=torch.device(os.getenv('INFERENCE_DEVICE','cpu'))
        CACHE.clear()
        ck=torch.load(path,map_location='cpu',weights_only=False)
        model=create_model(ck['model'],pretrained=False,encoder=ck.get('encoder') or 'resnet34',model_config=ck.get('model_config'))
        model.load_state_dict(ck['state_dict']);model.to(device).eval();CACHE[tag]=(model,ck,device)
    return CACHE[tag]
@app.get('/api/health')
def health():return {'status':'ok','models':{tag:checkpoint_path(tag).exists() for tag in ('U1','U2','D1','D2')}}
@app.post('/api/predict')
async def predict(file:UploadFile=File(...),experiment:str=Form('U1')):
    model,ck,device=load(experiment)
    data=await file.read()
    if len(data)>15*1024*1024:raise HTTPException(413,'Image exceeds 15 MB')
    try: im=Image.open(io.BytesIO(data)).convert('RGB')
    except Exception:raise HTTPException(400,'Unsupported image')
    original_size=im.size; size=ck.get('size',256)
    tensor=preprocess_image(im.resize((size,size),Image.Resampling.BILINEAR),ck.get('normalization','none')).unsqueeze(0).to(device)
    if device.type=='cuda':torch.cuda.synchronize()
    start=time.monotonic()
    with torch.inference_mode():pred=model(tensor).argmax(1)[0].cpu().numpy().astype('uint8')
    if device.type=='cuda':torch.cuda.synchronize()
    ms=time.monotonic()-start
    # nearest-neighbor preserves discrete labels
    ids=np.asarray(Image.fromarray(pred).resize(original_size,Image.Resampling.NEAREST))
    import base64
    def png64(pil):
        b=io.BytesIO();pil.save(b,format='PNG');return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
    return {'experiment':experiment,'width':original_size[0],'height':original_size[1], 'inference_ms':round(ms*1000,1),
            'mask':png64(colorize(ids)), 'counts':{CLASSES[i]:int((ids==i).sum()) for i in range(5)},
            'percentages':{CLASSES[i]:round(float((ids==i).mean()*100),2) for i in range(5)}}
