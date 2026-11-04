"""Reproducible official-test evaluation and saved training-history readers.

No training, threshold tuning or checkpoint selection takes place here.
"""
import hashlib
import io
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from oilsight.registry import ROOT, BY_KEY
from oilsight.inference import CLASSES, COLORS, Loaded
from core import paired_files, mask_directory, rgb_to_ids

OUT=ROOT/'results/oceanguard_evaluation'
SCHEMA=1


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2),encoding='utf-8');os.replace(temp,path)


def pairs():
    image_dir=ROOT/'data/test/images'
    if not image_dir.is_dir():raise FileNotFoundError(f'Missing test images: {image_dir}')
    mask_dir=mask_directory(ROOT/'data/test')
    return paired_files(image_dir,mask_dir)


def dataset_signature():
    data=pairs()
    return tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for pair in data for p in pair)


def audit_test():
    data=pairs();digest=hashlib.sha256();unknown=0;found=set();counts=np.zeros(5,np.int64);files=[]
    manifest_path=ROOT/'results_v2/audit/baseline_manifest.json'
    reference=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else None
    if reference is None:raise FileNotFoundError(f'Missing dataset provenance manifest: {manifest_path}')
    reference={k.replace('\\','/'):v for k,v in reference.items()}
    for im_path,mask_path in data:
        with Image.open(im_path) as image,Image.open(mask_path) as mask:
            if image.size!=mask.size:raise ValueError(f'Image/mask dimension mismatch: {im_path.name}')
            if image.mode not in ('1','L','P','RGB','RGBA','LA'):raise ValueError(f'Unsupported image mode {image.mode}: {im_path.name}')
            array=np.asarray(mask.convert('RGB'))
            ids=rgb_to_ids(mask,ignore_unknown=True);unknown+=int((ids==255).sum())
            if np.any(ids==255):found.update(tuple(map(int,c)) for c in np.unique(array[ids==255],axis=0))
            counts+=np.bincount(ids[ids!=255],minlength=5)
        for path in (im_path,mask_path):
            token=sha(path);relative=path.relative_to(ROOT).as_posix()
            if relative not in reference or reference[relative]['sha256']!=token:
                raise ValueError(f'Test input differs from the original dataset manifest: {relative}')
            digest.update((relative+':'+token+'\n').encode())
        files.append(im_path.name)
    extra=sorted(found)
    return {'images':len(data),'mask_folder':str(mask_directory(ROOT/'data/test')),
        'fingerprint':digest.hexdigest(),'unknown_pixels_ignored':unknown,
        'verified_palette':COLORS.tolist(),'observed_class_pixels':counts.tolist(),
        'unknown_rgb_values':[list(x) for x in extra], 'files':files,
        'matches_original_manifest':True,'policy':'exact class RGB mapping; unknown RGB pixels ignored, never remapped'}


def mask_ids(path):
    with Image.open(path) as mask:return rgb_to_ids(mask,ignore_unknown=True).astype(np.uint8)


def confusion(pred,truth):
    if pred.shape!=truth.shape:raise ValueError('Prediction/mask dimensions differ')
    valid=(truth>=0)&(truth<5)&(pred>=0)&(pred<5)
    return np.bincount((truth[valid].astype(np.int64)*5+pred[valid]).ravel(),minlength=25).reshape(5,5)


def metrics(matrix):
    m=np.asarray(matrix,dtype=np.int64);tp=np.diag(m);actual=m.sum(1);pred=m.sum(0);union=actual+pred-tp
    iou=[float(tp[i]/union[i]) if union[i] else None for i in range(5)]
    dice=[float(2*tp[i]/(actual[i]+pred[i])) if actual[i]+pred[i] else None for i in range(5)]
    return {'miou':float(np.mean([x for x in iou if x is not None])),'iou':iou,'dice':dice,
            'accuracy':float(tp.sum()/m.sum()) if m.sum() else None,'confusion_matrix':m.tolist()}


def model_identity(spec,audit,device):
    source={str(spec.path.relative_to(ROOT)):sha(spec.path)}
    for path in ['oilsight/evaluation.py','oilsight/inference.py','ml/core.py','ml/v2_pipeline.py','ml/v3_pipeline.py','ml/fast_inference.py']:
        source[path]=sha(ROOT/path)
    if spec.adapter=='ensemble':
        for path in ['results_fast/optimized_configuration.json','results_fast/plan.json']:
            source[path]=sha(ROOT/path)
    return {'schema':SCHEMA,'key':spec.key,'checkpoint_and_code_sha256':source,
            'dataset_fingerprint':audit['fingerprint'],'device':str(device),'preprocessing':spec.preprocessing,
            'torch_version':str(torch.__version__),'torch_cuda_version':torch.version.cuda,
            'metric_protocol':'native target resolution, unknown RGB pixels ignored; aggregate 5x5 confusion',
            'test_only':True,'tuning_or_training':False}


def model_dir(spec,audit,device):
    identity=model_identity(spec,audit,device)
    token=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    return OUT/spec.key/token,identity


def run_model(spec,audit,device,progress=None):
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    folder,identity=model_dir(spec,audit,device);folder.mkdir(parents=True,exist_ok=True)
    plan=folder/'protocol.json'
    if plan.exists() and json.loads(plan.read_text())!=identity:raise ValueError('Evaluation protocol mismatch')
    write_json(plan,identity);done=[];adapter=None;total=len(audit['files'])
    for i,(image_path,mask_path) in enumerate(pairs()):
        out=folder/(image_path.name+'.npy');record=folder/(image_path.name+'.json')
        if out.exists() and record.exists():
            r=json.loads(record.read_text());ids=np.load(out,allow_pickle=False)
            if r.get('prediction_sha256')!=sha(out) or ids.shape!=tuple(r['shape']) or ids.dtype!=np.uint8:
                raise ValueError(f'Cached prediction failed integrity check: {out}')
        else:
            if adapter is None:adapter=Loaded(spec,device)
            with Image.open(image_path) as im:image=im.convert('RGB').copy()
            truth=mask_ids(mask_path);ids,seconds=adapter.run(image);m=confusion(ids,truth)
            temp=out.with_suffix('.tmp')
            with temp.open('wb') as file:np.save(file,ids,allow_pickle=False)
            os.replace(temp,out)
            r={'name':image_path.name,'shape':list(ids.shape),'prediction_sha256':sha(out),
                'confusion_matrix':m.tolist(),'seconds':seconds,'ignored_pixels':int((truth==255).sum())}
            write_json(record,r)
        done.append(r)
        if progress:progress(i+1,total)
        if (i+1)%20==0:print(f'{spec.key}: {i+1}/{total}',flush=True)
    matrix=sum((np.array(x['confusion_matrix'],np.int64) for x in done),np.zeros((5,5),np.int64))
    result={'identity':identity,'metrics':metrics(matrix),'images':len(done),
        'seconds':sum(x['seconds'] for x in done),'ignored_pixels':sum(x['ignored_pixels'] for x in done),
        'per_scene':done,'complete':len(done)==len(audit['files'])}
    write_json(folder/'summary.json',result);return result


def saved_result(spec,audit,device):
    folder,identity=model_dir(spec,audit,device);path=folder/'summary.json'
    if not path.exists():return None
    result=json.loads(path.read_text())
    if result.get('identity')!=identity or not result.get('complete') or result.get('images')!=audit['images']:
        return None
    matrix=sum((np.asarray(r['confusion_matrix'],dtype=np.int64) for r in result['per_scene']),np.zeros((5,5),np.int64))
    if metrics(matrix)!=result['metrics']:raise ValueError(f'Aggregate metrics do not match saved predictions: {path}')
    return result


def prediction(spec,audit,device,name):
    if name not in audit['files']:raise ValueError('Image is not in the official test split')
    folder,_=model_dir(spec,audit,device);out=folder/(name+'.npy');rec=folder/(name+'.json')
    if not out.exists() or not rec.exists():raise FileNotFoundError(f'No saved prediction: {out}. Evaluate this model first.')
    record=json.loads(rec.read_text());
    if sha(out)!=record['prediction_sha256']:raise ValueError('Saved prediction checksum mismatch')
    return np.load(out,allow_pickle=False)


def test_case(name):
    mapping={im.name:(im,mask) for im,mask in pairs()}
    if name not in mapping:raise ValueError('Image is not in the official test split')
    im,mask=mapping[name]
    with Image.open(im) as source:image=source.convert('RGB').copy()
    return image,mask_ids(mask)


def failures(result):
    rows=[]
    for r in result['per_scene']:
        m=np.asarray(r['confusion_matrix']);ships=int(m[3].sum());missed=ships-int(m[3,3])
        rows.append({'Image':r['name'],'Oil/look-alike confusion':int(m[1,2]+m[2,1]),
            'Missed ship pixels':missed,'Ship pixels':ships,
            'Small-ship pixels missed':missed if 0<ships<=1024 else 0,
            'False-positive oil pixels':int(m[:,1].sum()-m[1,1])})
    return pd.DataFrame(rows)


def history(spec):
    key=spec.key
    if key=='ENSEMBLE':return None,'The ensemble combines trained checkpoints and has no training history.'
    if key in ('U1','U2','D1','D2'):
        path=ROOT/f'runs/{key}/history.csv';result=ROOT/f'runs/{key}/results.json';rule='Highest validation mIoU'
        if not path.exists() or not result.exists():return None,f'Missing {path} or {result}'
        df=pd.read_csv(path);meta=json.loads(result.read_text());result_metric=ROOT/f'results/metrics/{key}_metrics.json'
        seconds=json.loads(result_metric.read_text()).get('training_seconds') if result_metric.exists() else None
        return {'frame':df.rename(columns={'train_miou':'train_mIoU','val_miou':'val_mIoU'}),
            'best_epoch':meta.get('best_epoch'),'rule':rule,'seconds':seconds,'source':str(path)},None
    if key in ('HE_FULL','XAVIER_FULL','FRESH_U1','FINETUNED_D2'):
        path=ROOT/f'results/explainable_training/explainable_run_01/{key}/history.csv'
        if not path.exists():return None,f'Missing {path}'
        df=pd.read_csv(path);seconds=float(df['elapsed_s_this_session'].iloc[-1]) if 'elapsed_s_this_session' in df and len(df) else None
        return {'frame':df,'best_epoch':int(df.loc[df.val_mIoU.idxmax(),'epoch']),
            'rule':'Highest validation mIoU','seconds':seconds,'source':str(path)},None
    run_key='V3_L' if key=='V3' else key
    group='v2' if run_key.startswith('V2_') else 'v3'
    path=ROOT/f'results_{group}/checkpoints/{run_key}/history.json';meta_path=path.with_name('result.json')
    if not path.exists() or not meta_path.exists():return None,f'Missing {path} or {meta_path}'
    records=json.loads(path.read_text());meta=json.loads(meta_path.read_text());rows=[]
    for r in records:
        rows.append({'epoch':r['epoch'],'train_loss':r['train'].get('loss'),'val_loss':r['val'].get('loss'),
            'train_mIoU':r['train'].get('miou'),'val_mIoU':r['val'].get('miou')})
    rule='Validation score: 0.4 oil IoU + 0.4 ship IoU + 0.2 mIoU, with guardrails' if group=='v2' else 'Validation score: 0.60 oil IoU + 0.25 oil recall + 0.15 mIoU, with guardrails'
    return {'frame':pd.DataFrame(rows),'best_epoch':meta.get('best_epoch'),'rule':rule,
            'seconds':meta.get('training_seconds'),'source':str(path)},None


def export_csv(results):
    rows=[]
    for label,result in results:
        m=result['metrics'];base={'Model':label,'Images':result['images'],'Inference seconds':result['seconds'],
            'mIoU':m['miou'],'Accuracy':m['accuracy'],'Protocol':result['identity']['metric_protocol']}
        for i,name in enumerate(CLASSES):
            rows.append({**base,'Section':'Per-class','Class / truth':name,'IoU':m['iou'][i],'Dice':m['dice'][i]})
            for j,predicted in enumerate(CLASSES):rows.append({**base,'Section':'Confusion','Class / truth':name,
                'Predicted class':predicted,'Pixels':m['confusion_matrix'][i][j]})
    return pd.DataFrame(rows).to_csv(index=False).encode('utf-8-sig')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Fixed inference-only evaluation of official test scenes.')
    parser.add_argument('--models',nargs='+',required=True,choices=list(BY_KEY))
    parser.add_argument('--device',default='cuda',choices=['cuda','cpu']);args=parser.parse_args()
    audit=audit_test();print('Test audit:',audit['images'],'pairs;',audit['unknown_pixels_ignored'],'unknown pixels ignored',flush=True)
    for key in args.models:
        spec=BY_KEY[key]
        if not spec.available:print(key,'unavailable:',spec.status,flush=True);continue
        result=run_model(spec,audit,args.device)
        print(spec.label,'completed',result['images'],'scenes; output:',model_dir(spec,audit,args.device)[0],flush=True)
