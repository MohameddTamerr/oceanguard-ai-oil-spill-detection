"""Inference and annotation handling. Inputs are never written to disk."""
import hashlib
import io
import json
import sys
import threading
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from oilsight.registry import ROOT, BY_KEY
sys.path.insert(0, str(ROOT / 'ml'))
from core import CLASSES, COLORS, create_model, preprocess_image, rgb_to_ids
from v2_pipeline import predict_scene
from v3_pipeline import predict as predict_v3
from fast_inference import fast_probability, postprocess

MAX_PIXELS = 4_000_000


def decode_image(data):
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.width * im.height > MAX_PIXELS: raise ValueError('Image exceeds the 4 megapixel inference limit.')
            if im.mode not in ('1','L','P','RGB','RGBA','LA'):
                raise ValueError(f'Image mode {im.mode} is not supported. Supply an 8-bit grayscale or RGB image; scientific 16-bit/float TIFF scaling must be defined before conversion.')
            return ImageOps.exif_transpose(im).convert('RGB').copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError('Cannot decode this image. Use an 8-bit PNG, JPEG or TIFF.') from exc


def decode_annotation(data, size):
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            if im.size != size: raise ValueError('Annotation dimensions must match the image exactly.')
            return rgb_to_ids(im)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError('Cannot decode annotation. Supply an indexed or exact-palette PNG/TIFF.') from exc


def signature(spec):
    paths=[spec.path]
    if spec.adapter == 'ensemble':paths += [ROOT/'results_fast/optimized_configuration.json', ROOT/'results_fast/plan.json']
    return tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths if p and p.is_file())


def load_payload(checkpoint, device):
    kind=checkpoint.get('model') or checkpoint.get('architecture')
    if kind not in ('unet','deeplab'): raise ValueError(f'Unsupported checkpoint model: {kind!r}')
    norm=checkpoint.get('normalization');size=checkpoint.get('size',checkpoint.get('image_size'))
    if checkpoint.get('classes') != CLASSES or size != 256 or norm != ('imagenet' if kind=='deeplab' else 'none'):
        raise ValueError('Checkpoint class mapping, input size or normalization is incompatible.')
    model=create_model(kind,False,checkpoint.get('encoder') or 'resnet34',checkpoint.get('model_config'))
    state=checkpoint.get('state_dict',checkpoint.get('model_state_dict'))
    if state is None:raise ValueError('Checkpoint has no model state dict.')
    model.load_state_dict(state,strict=True);model.to(device).eval()
    return model,kind,norm,size


class Loaded:
    def __init__(self,spec,device):
        self.spec=spec;self.device=torch.device(device);self.lock=threading.RLock()
        if not spec.available:raise ValueError(f'{spec.family}: {spec.status}')
        if spec.adapter=='ensemble':
            config_path=ROOT/'results_fast/optimized_configuration.json'
            if not config_path.is_file():raise ValueError('Optimized ensemble configuration missing.')
            config=json.loads(config_path.read_text(encoding='utf-8'))
            digest=hashlib.sha256(spec.path.read_bytes()).hexdigest()
            if digest != config['source_bundle_sha256']:raise ValueError('Ensemble bundle SHA256 mismatch.')
            if hashlib.sha256((ROOT/'results_fast/plan.json').read_bytes()).hexdigest()!=config['plan_sha256']:
                raise ValueError('Ensemble plan SHA256 mismatch.')
            self.config=config;bundle=torch.load(spec.path,map_location='cpu',weights_only=True)
            if set(bundle['members']) != {'V2_A','V3'}:raise ValueError('Ensemble member mismatch.')
            self.models={name:load_payload(payload,self.device)[0] for name,payload in bundle['members'].items()}
        else:
            payload=torch.load(spec.path,map_location='cpu',weights_only=True)
            self.model,self.kind,self.norm,self.size=load_payload(payload,self.device)

    @torch.inference_mode()
    def run(self,image):
        with self.lock:
            if self.device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter();rgb=np.asarray(image.convert('RGB'));w,h=image.size
            if self.spec.adapter=='resize':
                tensor=preprocess_image(image.resize((self.size,self.size),Image.Resampling.BILINEAR),self.norm)[None].to(self.device)
                pred=self.model(tensor).argmax(1)[0].cpu().numpy().astype(np.uint8)
                ids=np.asarray(Image.fromarray(pred).resize((w,h),Image.Resampling.NEAREST))
            elif self.spec.adapter=='v2':ids=predict_scene(self.model,rgb,'patch',batch=2)
            elif self.spec.adapter=='v3':ids=predict_v3(self.model,rgb,stride=128,threshold=.3,batch=2)
            elif self.spec.adapter=='v3_raw':ids=predict_v3(self.model,rgb,stride=256,threshold=None,batch=2)
            elif self.spec.adapter=='ensemble':
                engine=dict(self.config['engine'])
                if self.device.type=='cpu':engine.update(name='cpu_reference',batch=2,gpu_stitch=False,amp=False)
                prob=fast_probability(self.models,rgb,self.config['policy'],engine)
                ids=postprocess(prob,self.config['policy']['threshold'],self.config['postprocess'])
            else:raise ValueError('Unsupported adapter')
            if self.device.type=='cuda':torch.cuda.synchronize()
            return np.array(ids,dtype=np.uint8),time.perf_counter()-start


def evaluate(ids,truth):
    if ids.shape!=truth.shape:raise ValueError('Prediction and annotation dimensions differ.')
    matrix=np.bincount((truth.astype(np.int64)*5+ids).ravel(),minlength=25).reshape(5,5)
    tp=np.diag(matrix);union=matrix.sum(0)+matrix.sum(1)-tp
    iou=[float(tp[i]/union[i]) if union[i] else None for i in range(5)]
    present=[v for v in iou if v is not None]
    return {'iou':iou,'miou':float(np.mean(present)) if present else None,'confusion':matrix.tolist()}


def rendered(image, ids, opacity):
    colors=COLORS[ids];rgb=np.asarray(image.convert('RGB'),dtype=np.float32)
    mask=Image.fromarray(colors);overlay=rgb.copy();nonsea=ids!=0
    overlay[nonsea]=rgb[nonsea]*(1-opacity)+colors[nonsea]*opacity
    return mask,Image.fromarray(overlay.astype(np.uint8))


def png_bytes(image):
    out=io.BytesIO();image.save(out,format='PNG');return out.getvalue()
