"""Inference-only validation search. No optimizer, backward, or training calls.

--run caches validation maps and locks selection; --final-test evaluates once.
--image PATH --out PATH performs standalone inference with the exported bundle.
"""
import argparse
import csv
import gc
import json
import os
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from core import CLASSES,COLORS,create_model,preprocess_image
from core import paired_files,mask_directory
from train import atomic_save,write_json,device_info
from v2_pipeline import ROOT,SceneStore,positions,load_model,sha,detailed,update
from v3_pipeline import READ,SPLIT_SHA

OUT=ROOT/'results_inference'
MODELS=ROOT/'saved_models_inference'
THRESHOLDS=np.array([.10,.15,.20,.25,.30,.35,.40,.45,.50],dtype=np.float32)
LABELS=[None]+[round(float(x),2) for x in THRESHOLDS]
SOURCES={'V2_A':ROOT/'saved_models_v2/V2_A_best.pth','V3':ROOT/'saved_models_v3/V3_OIL_SELECTED.pth'}
TRANSFORMS='tilewise horizontal mirror; inverse flip logits; stitch each view logits, then average view probabilities'


def metrics(matrix):
    result=detailed(matrix); m=np.asarray(matrix,np.float64); tp=m[1,1]; a=m[1].sum(); p=m[:,1].sum()
    result.update(oil_iou=float(tp/(a+p-tp)) if a+p>tp else 0.,
        oil_dice=float(2*tp/(a+p)) if a+p else 0.,oil_recall=float(tp/a) if a else 0.,
        oil_precision=float(tp/p) if p else 0.)
    return result


def sweep_counts(oil,non_oil,argmax,target):
    """Exact nine thresholds from one joint histogram; ignored labels excluded."""
    valid=target!=255; y=target[valid].astype(np.int64); q=non_oil[valid].astype(np.int64)
    bins=np.searchsorted(THRESHOLDS,oil[valid].astype(np.float32),side='right')
    joint=np.bincount(bins*25+y*5+q,minlength=250).reshape(10,5,5)
    prefix=joint.cumsum(0); total=joint.sum(0); output=[]
    direct=np.zeros((5,5),np.int64); update(direct,argmax,target); output.append(direct)
    for index in range(9):
        matrix=prefix[index].copy(); matrix[:,1]+=(total-prefix[index]).sum(1); output.append(matrix)
    return np.stack(output)


def probability_counts(prob,target):
    other=prob.copy(); other[1]=-np.inf
    return sweep_counts(prob[1],other.argmax(0),prob.argmax(0),target)


def decide(prob,threshold):
    if threshold is None:return prob.argmax(0).astype(np.uint8)
    other=prob.copy(); other[1]=-np.inf
    return np.where(prob[1]>=np.float32(threshold),1,other.argmax(0)).astype(np.uint8)


@torch.inference_mode()
def probability_views(model,image,stride,tta=True):
    """Two tiles per CUDA batch; views run sequentially, canvases stay on CPU."""
    if stride not in (64,128):raise ValueError('Stride must be 64 or 128')
    model.eval(); device=next(model.parameters()).device; h,w=image.shape[:2]
    image=np.pad(image,((0,max(256-h,0)),(0,max(256-w,0)),(0,0)))
    x=preprocess_image(Image.fromarray(image),'imagenet')
    ph,pw=image.shape[:2]; sums=np.zeros((2 if tta else 1,5,ph,pw),np.float32); cover=np.zeros((ph,pw),np.float32)
    coords=[(y,z) for y in positions(ph,stride=stride) for z in positions(pw,stride=stride)]
    for start in range(0,len(coords),2):
        chunk=coords[start:start+2]; batch=torch.stack([x[:,y:y+256,z:z+256] for y,z in chunk]).to(device)
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            output=model(batch).float()
        values=output.cpu().numpy()
        if tta:
            with torch.autocast(device.type,enabled=device.type=='cuda'):
                mirror=model(batch.flip(-1)).float().flip(-1).cpu().numpy()
        for index,(y,z) in enumerate(chunk):
            sums[0,:,y:y+256,z:z+256]+=values[index]
            if tta:sums[1,:,y:y+256,z:z+256]+=mirror[index]
            cover[y:y+256,z:z+256]+=1
    if not (cover>0).all():raise AssertionError('Incomplete coverage')
    probs=torch.from_numpy((sums/cover)[:,:,:h,:w]).softmax(1).numpy()
    return probs[0],probs.mean(0) if tta else None


def save_array(path,value):
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:np.save(stream,value,allow_pickle=False)
    os.replace(temporary,path)


def protected():
    path=OUT/'protected.json'
    if not path.exists():
        files=[]
        for folder in ('saved_models','saved_models_v2','saved_models_v3'):
            files.extend((ROOT/folder).glob('*.pth'))
        files.extend(ROOT/p for p in ('runs/split.json','results_v2/selected_model.json','results_v2/final_test.json',
            'results_v3/selected_model.json','results_v3/final_test.json'))
        write_json(path,{p.relative_to(ROOT).as_posix():sha(p) for p in files})
    entries=READ(path)
    changed=[p for p,h in entries.items() if sha(ROOT/p)!=h]
    if changed:raise RuntimeError(f'Protected originals changed: {changed}')
    return {'protected_files':len(entries),'unchanged':True}


def verify_inputs(partition,names=None):
    original=READ(ROOT/'results_v2/audit/baseline_manifest.json')
    allowed=set(names) if names is not None else None
    files=[p for image,mask in paired_files(ROOT/f'data/{partition}/images',mask_directory(ROOT/f'data/{partition}'))
           if allowed is None or image.name in allowed for p in (image,mask)]
    changed=[str(p.relative_to(ROOT)) for p in files if sha(p)!=original[str(p.relative_to(ROOT))]['sha256']]
    if changed:raise RuntimeError(f'Original dataset inputs changed: {changed[:5]}')
    return {'files_checked':len(files),'all_match_original_dataset_manifest':True,'split_sha256':sha(ROOT/'runs/split.json')}


def plan():
    baseline=READ(ROOT/'results_v3/audit/baseline_validation.json')
    guards=READ(ROOT/'results_v3/plan.json')['guardrails']
    value={'schema':1,'checkpoints':{k:{'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p)} for k,p in SOURCES.items()},
        'split_sha256':SPLIT_SHA,'thresholds':LABELS,'strides':[128,64],
        'tta':[False,True],'tta_definition':TRANSFORMS,'ensemble_V2_weights':[.25,.5,.75],
        'precision_floor':guards['oil_precision'],'recall_floor':baseline['recall'][1],
        'quality_guards':guards,'rank':'highest exact Oil IoU (same ranking as Oil Dice); then recall, precision, fewer tile/view/model forwards',
        'cache_dtype':'float32 lossless NPY, CPU canvases; no probability quantization',
        'training_steps':0,'test_policy':'one new post-lock pass on the previously evaluated official holdout; not a fresh untouched dataset'}
    path=OUT/'plan.json'
    if path.exists() and READ(path)!=value:raise RuntimeError('Inference plan mismatch')
    write_json(path,value); return value


def generate(store,names,p):
    measurements=[]
    for tag,path in SOURCES.items():
        model,_=load_model(path,'cuda')
        for stride in p['strides']:
            folder=OUT/f'cache/{tag}_s{stride}_b2';folder.mkdir(parents=True,exist_ok=True)
            meta={'source_sha256':p['checkpoints'][tag]['sha256'],'split_sha256':SPLIT_SHA,'stride':stride,'tta':TRANSFORMS,'dtype':'float32','batch_max':2}
            if (folder/'meta.json').exists() and READ(folder/'meta.json')!=meta:raise RuntimeError('Cache provenance differs')
            write_json(folder/'meta.json',meta)
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter(); fresh=0
            for index,name in enumerate(names):
                a,b=folder/(name+'.base.npy'),folder/(name+'.tta.npy')
                if a.exists() and b.exists():continue
                base,augmented=probability_views(model,store.scenes[name][0],stride)
                if not np.isfinite(augmented).all() or not np.allclose(augmented.sum(0),1,atol=2e-6):raise RuntimeError('Invalid probability map')
                save_array(a,base);save_array(b,augmented);fresh+=1
                if (index+1)%25==0:print(f'Cache {tag} stride{stride}: {index+1}/{len(names)}',flush=True)
            record={'tag':tag,'stride':stride,'new_scenes':fresh,'seconds':time.perf_counter()-start,
                'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20}
            measurements.append(record);write_json(folder/'measurement.json',record)
        del model;gc.collect();torch.cuda.empty_cache()
    write_json(OUT/'cache_measurements.json',measurements)


def eligible(m,p):
    g=p['quality_guards']
    return (m['oil_precision']>=p['precision_floor'] and m['oil_recall']>=p['recall_floor'] and
        m['miou']>=g['miou'] and m['accuracy']>=g['accuracy'] and m['iou'][0]>=g['sea_iou'] and m['iou'][4]>=g['land_iou'])


def configs():
    values=[]
    for stride in (128,64):
        for tta in (False,True):
            for alpha in (0.,1.,.25,.5,.75):
                tag='V3' if alpha==0 else 'V2_A' if alpha==1 else f'Ensemble_V2_{alpha}'
                values.append({'tag':tag,'stride':stride,'tta':tta,'v2_weight':alpha,
                    'cost_tiles':len(positions(650,stride=stride))*len(positions(1250,stride=stride))*(2 if tta else 1)*(2 if 0<alpha<1 else 1)})
    return values


def search(store,names,p):
    if (OUT/'selected_model.json').exists():return READ(OUT/'selected_model.json')
    cases=configs(); matrices=np.zeros((len(cases),10,5,5),np.int64)
    for index,name in enumerate(names):
        target=store.scenes[name][1]
        for stride in (128,64):
            for tta in (False,True):
                suffix='tta' if tta else 'base'
                a=np.load(OUT/f'cache/V2_A_s{stride}_b2/{name}.{suffix}.npy',mmap_mode='r')
                b=np.load(OUT/f'cache/V3_s{stride}_b2/{name}.{suffix}.npy',mmap_mode='r')
                for case_index,c in enumerate(cases):
                    if c['stride']!=stride or c['tta']!=tta:continue
                    alpha=c['v2_weight']; prob=b if alpha==0 else a if alpha==1 else np.float32(alpha)*a+np.float32(1-alpha)*b
                    matrices[case_index]+=probability_counts(prob,target)
        if (index+1)%25==0:print(f'Cached sweep {index+1}/{len(names)} scenes, all ensembles/thresholds',flush=True)
    rows=[]
    for c,counts in zip(cases,matrices):
        for threshold,matrix in zip(LABELS,counts):
            m=metrics(matrix);rows.append({**c,'threshold':threshold,'metrics':m,'eligible':eligible(m,p),'cache_reused':'full probability maps'})
    # Reuse old compact maps for the published pipeline and requested sweep.
    for tag,old_tag in (('V2_A','V2_A'),('V3','V3_L')):
        for stride in (256,128):
            total=np.zeros((10,5,5),np.int64)
            for name in names:
                with np.load(ROOT/f'results_v3/cache/{old_tag}_stride{stride}/{name}.npz') as a:
                    total+=sweep_counts(a['oil_probability'],a['non_oil'],a['argmax'],store.scenes[name][1])
            for threshold,matrix in zip(LABELS,total):
                m=metrics(matrix);rows.append({'tag':tag+'_legacy_cache','stride':stride,'tta':False,'v2_weight':1. if tag=='V2_A' else 0.,
                    'cost_tiles':len(positions(650,stride=stride))*len(positions(1250,stride=stride)),
                    'threshold':threshold,'metrics':m,'eligible':eligible(m,p),'cache_reused':'original compact cache'})
    write_json(OUT/'all_experiments.json',rows)
    columns=['tag','stride','tta','v2_weight','threshold','eligible','oil_iou','oil_dice','oil_recall','oil_precision','miou','accuracy','cost_tiles','cache_reused']
    with (OUT/'all_experiments.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for r in rows:writer.writerow({k:r[k] if k in r else r['metrics'][k] for k in columns})
    winner=max((r for r in rows if r['eligible']),key=lambda r:(r['metrics']['oil_iou'],r['metrics']['oil_recall'],r['metrics']['oil_precision'],-r['cost_tiles']))
    # Legacy-cache winners use the same exact batch2 original predictor at inference.
    selected={**winner,'locked_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'plan_sha256':sha(OUT/'plan.json'),'test_used':False}
    members={}
    tags=['V3'] if winner['v2_weight']==0 else ['V2_A'] if winner['v2_weight']==1 else ['V2_A','V3']
    for tag in tags:members[tag]=torch.load(SOURCES[tag],map_location='cpu',weights_only=True)
    bundle={'schema':1,'experiment':'INFERENCE_SELECTED','members':members,'configuration':winner,
        'plan':p,'normalization':'imagenet','classes':CLASSES,'training_steps':0,
        'selection_validation':winner['metrics'],'note':'Probability ensemble bundle, not weight averaging; source tensors unchanged.'}
    path=MODELS/'INFERENCE_SELECTED.pth'
    if path.exists():raise RuntimeError('Unpaired deployment export already exists; inspect before overwriting')
    atomic_save(bundle,path);selected.update(checkpoint=path.relative_to(ROOT).as_posix(),sha256=sha(path))
    write_json(OUT/'selected_model.json',selected)
    return selected


def load_bundle(device='cuda',checkpoint=None):
    selected=READ(OUT/'selected_model.json') if checkpoint is None else None
    path=ROOT/selected['checkpoint'] if selected else Path(checkpoint)
    digest=sha(path)
    if selected and digest!=selected['sha256']:raise RuntimeError('Bundle hash changed')
    payload=torch.load(path,map_location='cpu',weights_only=True);models={}
    if payload['classes']!=CLASSES or payload['normalization']!='imagenet':raise RuntimeError('Bundle preprocessing/classes differ')
    if selected is None:selected={**payload['configuration'],'checkpoint':str(path.resolve()),'sha256':digest}
    for tag,m in payload['members'].items():
        model=create_model(m['model'],False,m['encoder'],m.get('model_config'));model.load_state_dict(m['state_dict'],strict=True)
        models[tag]=model.to(device).eval()
    return models,selected


@torch.inference_mode()
def predict(models,image,configuration):
    combined=None
    for tag,model in models.items():
        if configuration['cache_reused']=='original compact cache':
            from v3_pipeline import scene_logits,compact,decision
            if len(models)!=1:raise RuntimeError('Legacy cache represents a single model')
            return decision(compact(scene_logits(model,image,configuration['stride'],2)),configuration['threshold'])
        else:
            base,augmented=probability_views(model,image,configuration['stride'],configuration['tta'])
            prob=augmented if configuration['tta'] else base
        weight=configuration['v2_weight'] if tag=='V2_A' else 1-configuration['v2_weight']
        combined=prob*np.float32(weight) if combined is None else combined+prob*np.float32(weight)
    return decide(combined,configuration['threshold'])


def final_test():
    selected=READ(OUT/'selected_model.json');path=OUT/'final_test.json'
    if sha(ROOT/selected['checkpoint'])!=selected['sha256']:raise RuntimeError('Locked bundle changed')
    if selected['plan_sha256']!=sha(OUT/'plan.json'):raise RuntimeError('Locked plan changed')
    if path.exists():
        saved=READ(path)
        if saved['selection_sha256']!=sha(OUT/'selected_model.json'):raise RuntimeError('Test belongs to different selection')
        return saved
    start=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    write_json(OUT/'test_data_provenance.json',verify_inputs('test'))
    models,_=load_bundle(); store=SceneStore('test');matrix=np.zeros((5,5),np.int64);clock=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for index,(name,(image,target)) in enumerate(store.scenes.items()):
        update(matrix,predict(models,image,selected),target)
        if (index+1)%25==0:print(f'Final official holdout {index+1}/{len(store.scenes)}',flush=True)
    result={'selected':metrics(matrix),'scenes':len(store.scenes),'selection_sha256':sha(OUT/'selected_model.json'),
        'test_started_at_utc':start,'test_completed_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'seconds':time.perf_counter()-clock,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
        'holdout_status':'Previously evaluated for V2/V3; one new pass after this selection lock; no post-test tuning.'}
    write_json(path,result);return result


def main():
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group();g.add_argument('--run',action='store_true');g.add_argument('--final-test',action='store_true');g.add_argument('--image');parser.add_argument('--out');parser.add_argument('--checkpoint');args=parser.parse_args()
    for folder in (OUT,OUT/'cache',MODELS):folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if args.image:
        if not args.out or Path(args.out).suffix.lower()!='.png':parser.error('Use --out FILE.png')
        models,selected=load_bundle(checkpoint=args.checkpoint)
        with Image.open(args.image) as im:ids=predict(models,np.array(im.convert('RGB')),selected)
        Image.fromarray(ids).save(args.out);Image.fromarray(COLORS[ids]).save(Path(args.out).with_name(Path(args.out).stem+'_color.png'));return
    write_json(OUT/'preservation_before.json',protected())
    if args.final_test:final_test()
    elif args.run:
        p=plan()
        if sha(ROOT/'runs/split.json')!=SPLIT_SHA:raise RuntimeError('Official split changed')
        write_json(OUT/'gpu.json',device_info(torch.device('cuda')))
        names=READ(ROOT/'runs/split.json')['val']
        write_json(OUT/'validation_data_provenance.json',verify_inputs('train',names))
        store=SceneStore('train',names)
        if not (OUT/'smoke_batch2.json').exists():
            model,_=load_model(SOURCES['V2_A']);torch.cuda.reset_peak_memory_stats();a,b=probability_views(model,store.scenes[names[0]][0],64)
            assert a.shape==b.shape and np.isfinite(b).all()
            write_json(OUT/'smoke_batch2.json',{'cuda':next(model.parameters()).is_cuda,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'tta_inverse_and_coverage_passed':True})
            del model;gc.collect();torch.cuda.empty_cache()
        if not (OUT/'selected_model.json').exists():generate(store,names,p)
        selected=search(store,names,p);print(f'Locked {selected["tag"]}: stride{selected["stride"]}, TTA {selected["tta"]}, threshold {selected["threshold"]}',flush=True)
    else:parser.error('Choose --run, --final-test, or --image')
    write_json(OUT/'preservation_after.json',protected())


if __name__=='__main__':
    try:main()
    except torch.cuda.OutOfMemoryError:
        gc.collect();torch.cuda.empty_cache();print('CUDA OOM: source checkpoints unchanged; cached completed scenes retained. Close other GPU apps and resume the same command.',flush=True);raise
