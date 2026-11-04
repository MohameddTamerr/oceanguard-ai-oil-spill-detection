"""Oil-first, validation-controlled V3. Old experiments are read-only.

python ml/v3_pipeline.py --audit
python ml/v3_pipeline.py --run
python ml/v3_pipeline.py --final-test  # requires an existing immutable lock
"""
import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset

from core import CLASSES, preprocess_image
from train import atomic_save, write_json, seed_all, device_info
from v2_pipeline import (ROOT, SceneStore, TrainingSet, detailed, update, positions,
                         load_model, sha, state_sha, train_epoch, verify_preserved)

OUT = ROOT / 'results_v3'
MODELS = ROOT / 'saved_models_v3'
SOURCE = ROOT / 'saved_models_v2/V2_A_best.pth'
SOURCE_SHA = '51a6d65c7b88581cfc5751049050d4ad0f0b84ba3431707f55caaee8aa855e9c'
SPLIT_SHA = '11e8252076b999d543d4953c68ad8122093aec95ea770de7b4235eb336c5ad58'
READ = lambda p: json.loads(Path(p).read_text())
SPECS = {'V3_R': {'oil_sampling': False, 'oil_weight': 1.},
         'V3_S': {'oil_sampling': True, 'oil_weight': 1.},
         'V3_L': {'oil_sampling': False, 'oil_weight': 1.75}}


def score(m, weights=(.60, .25, .15)):
    return weights[0]*(m['iou'][1] or 0) + weights[1]*(m['recall'][1] or 0) + weights[2]*m['miou']


def eligible(m, guards):
    return ((m['precision'][1] or 0) >= guards['oil_precision'] and
            m['miou'] >= guards['miou'] and m['accuracy'] >= guards['accuracy'] and
            (m['iou'][0] or 0) >= guards['sea_iou'] and (m['iou'][4] or 0) >= guards['land_iou'])


def preserve():
    """Snapshot old V2 sources/results once, then only verify them."""
    path = OUT/'audit/protected_v2.json'
    if not path.exists():
        paths = []
        for folder in ('saved_models_v2', 'results_v2'):
            paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        paths.extend((ROOT/'ml').glob('*v2*.py'))
        paths.extend((ROOT/'tools').glob('*v2*.py'))
        paths.extend((ROOT/'backend').glob('*v2*.py'))
        paths.extend((ROOT/'notebooks').glob('*V2*'))
        write_json(path, {str(p.relative_to(ROOT)).replace('\\','/'): sha(p) for p in paths})
    entries = READ(path)
    changed = [p for p, digest in entries.items() if not (ROOT/p).exists() or sha(ROOT/p) != digest]
    if changed: raise RuntimeError(f'Protected V2 files changed: {changed[:10]}')
    if sha(SOURCE) != SOURCE_SHA or sha(ROOT/'runs/split.json') != SPLIT_SHA:
        raise RuntimeError('Source checkpoint or official split changed')
    return {'v2_files': len(entries), 'v2_unchanged': True, 'original': verify_preserved()}


class OilSet(Dataset):
    """Identical paired patch augmentation, with a configurable training-only mix."""
    def __init__(self, store, names, oil_sampling=False, seed=42):
        self.store=store; self.names=list(names); self.seed=seed; self.epoch=0
        self.probabilities=[.40,.40,.05,.15] if oil_sampling else [.40,.25,.20,.15]
        self.pools={c:[n for n in self.names if (n,c) in store.anchors] for c in (1,2,3)}
        if not all(self.pools.values()): raise ValueError('Missing training-only anchors')
    def __len__(self): return len(self.names)
    def crop(self,index):
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch,index]))
        selected=int(rng.choice([0,1,3,2],p=self.probabilities)); name=self.names[index]
        if selected: name=str(rng.choice(self.pools[selected]))
        image,target=self.store.scenes[name]; h,w=target.shape
        if selected:
            cy,cx=divmod(int(rng.choice(self.store.anchors[(name,selected)])),w)
            x=int(np.clip(cx-rng.integers(0,256),0,max(w-256,0)))
            y=int(np.clip(cy-rng.integers(0,256),0,max(h-256,0)))
        else:
            x=int(rng.integers(0,max(w-256,0)+1)); y=int(rng.integers(0,max(h-256,0)+1))
        image=image[y:y+256,x:x+256]; target=target[y:y+256,x:x+256]
        ph,pw=256-target.shape[0],256-target.shape[1]
        image=np.pad(image,((0,ph),(0,pw),(0,0))); target=np.pad(target,((0,ph),(0,pw)),constant_values=255)
        if rng.random()<.5: image=np.flip(image,1); target=np.flip(target,1)
        if rng.random()<.5: image=np.flip(image,0); target=np.flip(target,0)
        k=int(rng.integers(0,4)); image=np.rot90(image,k); target=np.rot90(target,k)
        return np.ascontiguousarray(image),np.ascontiguousarray(target),name,selected
    def __getitem__(self,index):
        image,target,_,_=self.crop(index)
        return preprocess_image(Image.fromarray(image),'imagenet'),torch.from_numpy(target.astype(np.int64))


@torch.inference_mode()
def scene_logits(model,image,stride=256,batch=2):
    """Native pixels; edge-aligned 256 tiles; CPU float32 overlap-average logits."""
    if stride not in (128,256): raise ValueError('Supported strides: 128,256')
    model.eval(); device=next(model.parameters()).device; h,w=image.shape[:2]
    image=np.pad(image,((0,max(256-h,0)),(0,max(256-w,0)),(0,0)))
    ph,pw=image.shape[:2]; cover=np.zeros((ph,pw),np.float32); total=np.zeros((5,ph,pw),np.float32)
    coords=[(y,x) for y in positions(ph,stride=stride) for x in positions(pw,stride=stride)]
    for start in range(0,len(coords),batch):
        chunk=coords[start:start+batch]
        x=torch.stack([preprocess_image(Image.fromarray(image[y:y+256,x:x+256]),'imagenet') for y,x in chunk]).to(device)
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            values=model(x).float().cpu().numpy()
        for z,(y,x) in zip(values,chunk):
            total[:,y:y+256,x:x+256]+=z; cover[y:y+256,x:x+256]+=1
    if not (cover>0).all(): raise AssertionError('Uncovered native pixels')
    return (total/cover)[:,:h,:w]


def compact(logits):
    z=torch.from_numpy(logits)
    probability=z.softmax(0)[1].numpy()
    other=logits.copy(); other[1]=-np.inf
    return {'oil_probability': probability, 'non_oil': other.argmax(0).astype(np.uint8),
            'argmax': logits.argmax(0).astype(np.uint8)}


def decision(cache, threshold=None):
    """Threshold is a one-vs-rest softmax oil threshold, not an argmax bias."""
    if threshold is None: return cache['argmax']
    return np.where(cache['oil_probability']>=threshold,1,cache['non_oil']).astype(np.uint8)


def predict(model,image,stride=256,threshold=None,batch=2):
    return decision(compact(scene_logits(model,image,stride,batch)),threshold)


def evaluate(model,store,names,stride=256,threshold=None,cache_dir=None):
    start=time.perf_counter(); matrix=np.zeros((5,5),np.int64); per_scene=[]; ce_total=0.; dice_total=0.
    if cache_dir: Path(cache_dir).mkdir(parents=True,exist_ok=True)
    for index,name in enumerate(names):
        image,target=store.scenes[name]; z=scene_logits(model,image,stride)
        cache=compact(z); pred=decision(cache,threshold)
        # Native loss on the stitched full scene, independent of training CE weights.
        zz=torch.from_numpy(z)[None]; yy=torch.from_numpy(target.astype(np.int64))[None]
        from v2_pipeline import segmentation_loss
        loss=float(segmentation_loss(zz,yy))
        ce_total+=loss
        m=np.zeros((5,5),np.int64); update(m,pred,target); matrix+=m
        per_scene.append({'name':name,**detailed(m)})
        if cache_dir:
            # Float32 preserves exact calibration decisions. No lossy cache rounding.
            np.savez_compressed(Path(cache_dir)/(name+'.npz'),**cache)
        if (index+1)%50==0: print(f'  validation scenes {index+1}/{len(names)}',flush=True)
    return {**detailed(matrix),'loss':ce_total/max(1,len(names)),
            'loss_view':'unweighted CE + macro Dice on overlap-averaged native logits',
            'seconds':time.perf_counter()-start,'scenes':len(names),'per_scene':per_scene}


def cache_metrics(store,names,folder,threshold):
    matrix=np.zeros((5,5),np.int64)
    for name in names:
        with np.load(Path(folder)/(name+'.npz')) as cache: pred=decision(cache,threshold)
        update(matrix,pred,store.scenes[name][1])
    return detailed(matrix)


def cache_metrics_many(store,names,folder,thresholds):
    """Exact grid metrics with one decompression per scene, bounded host RAM."""
    matrices={threshold:np.zeros((5,5),np.int64) for threshold in thresholds}
    for name in names:
        with np.load(Path(folder)/(name+'.npz')) as archive:
            cache={key:archive[key] for key in ('oil_probability','non_oil','argmax')}
        target=store.scenes[name][1]
        for threshold,matrix in matrices.items(): update(matrix,decision(cache,threshold),target)
    return {threshold:detailed(matrix) for threshold,matrix in matrices.items()}


def baseline_and_plan(store,split):
    path=OUT/'audit/baseline_validation.json'
    if not path.exists():
        model,_=load_model(SOURCE)
        metrics=evaluate(model,store,split['val'],cache_dir=OUT/'cache/V2_A_stride256')
        write_json(path,metrics); del model; gc.collect(); torch.cuda.empty_cache()
    baseline=READ(path)
    old=READ(ROOT/'results_v2/checkpoints/V2_A/result.json')['val']
    if baseline['confusion_matrix']!=old['confusion_matrix']:
        raise RuntimeError('Fresh V2_A validation does not reproduce saved native results')
    guards={'oil_precision':max(.50,baseline['precision'][1]-.03),
            'miou':baseline['miou']-.02,'accuracy':baseline['accuracy']-.02,
            'sea_iou':baseline['iou'][0]-.03,'land_iou':baseline['iou'][4]-.03}
    plan={'source':str(SOURCE.relative_to(ROOT)), 'source_sha256':SOURCE_SHA,'split_sha256':SPLIT_SHA,
          'max_epochs_per_run':4,'patience':2,'initial_runs':SPECS,'conditional_run':
          'V3_C only if S and L both eligible and each beats R; warm start independently from V2_A',
          'max_runs':4,'max_total_epochs':16,'lr':1e-5,'batch':2,'accumulate':4,
          'loss':'bounded oil-only CE weight 1.75 in L; equal five-class Dice in every run',
          'primary_score_weights':[.60,.25,.15], 'alternative_weights':[[.70,.20,.10],[.50,.30,.20]],
          'guardrails':guards,'inference_grid':{'strides':[256,128],'thresholds':[None,.35,.45,.55,.65]},
          'inference_candidates':'V2_A and each eligible training-run best checkpoint',
          'selection':'highest eligible primary validation score; ties prefer V2_A, stride256, argmax in iteration order',
          'test_policy':'no test enumeration until selected_model.json exists; one post-lock evaluation',
          'weight_initialization':'all learned V2_A encoder, decoder, head retained; no He/Xavier reset'}
    existing=OUT/'plan.json'
    if existing.exists() and READ(existing)!=plan: raise RuntimeError('Existing V3 plan differs')
    write_json(existing,plan)
    return baseline,plan


def sampling_audit(store,split):
    path=OUT/'audit/sampling.json'
    if path.exists(): return READ(path)
    result={}
    for label,oil_sampling in [('V2_A matched sampler',False),('V3 oil sampler',True)]:
        ds=OilSet(store,split['train'],oil_sampling); ds.epoch=1
        counts=np.zeros(5,np.int64); positive=np.zeros(5,np.int64); selected=np.zeros(5,np.int64)
        for index in range(len(ds)):
            _,target,name,cls=ds.crop(index)
            if name not in set(split['train']): raise AssertionError('Nontraining crop source')
            c=np.bincount(target[target!=255],minlength=5); counts+=c; positive+=(c>0); selected[cls]+=1
        result[label]={'epoch':1,'samples':len(ds),'class_pixels':counts.tolist(),
            'class_fraction':(counts/counts.sum()).tolist(),
            'fraction_patches_containing_class':(positive/len(ds)).tolist(),
            'selected_anchor_counts':selected.tolist(),'selection_0_means':'random patch, not a sea anchor',
            'source_partition':'training only; original split unchanged'}
    write_json(path,result); return result


def smoke(store,split):
    path=OUT/'audit/smoke.json'
    if path.exists(): return READ(path)
    measurements={}
    for tag,spec in {**SPECS,'V3_C':{'oil_sampling':True,'oil_weight':1.75}}.items():
        seed_all(42); model,source=load_model(SOURCE)
        if state_sha(model.state_dict())!=state_sha(source['state_dict']): raise AssertionError('Warm start differs')
        ds=OilSet(store,split['train'],spec['oil_sampling'])
        opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=.01,foreach=False)
        scaler=torch.amp.GradScaler('cuda',init_scale=1024)
        weights=torch.tensor([1.,spec['oil_weight'],1.,1.,1.],device='cuda')
        measured=train_epoch(model,ds,opt,scaler,weights,batch=2,accumulate=2,limit=2)
        if measured['optimizer_steps']!=1 or not next(model.parameters()).is_cuda: raise AssertionError('CUDA smoke failed')
        measurements[tag]={'cuda':True,'all_initial_weights_preserved':True,**measured}
        print(f'Smoke {tag}: one CUDA optimizer step, {measured["peak_allocated_mib"]:.0f} MiB',flush=True)
        del model,opt,scaler; gc.collect(); torch.cuda.empty_cache()
    write_json(path,measurements); return measurements


def experiment(tag,spec,store,split,plan):
    folder=OUT/'checkpoints'/tag; folder.mkdir(parents=True,exist_ok=True)
    config={**spec,'epochs':4,'patience':2,'lr':1e-5,'batch':2,'accumulate':4,'seed':42,
            'source_sha256':SOURCE_SHA,'split_sha256':SPLIT_SHA,'bn_running_stats':'frozen',
            'amp':True,'workers':0,'weight_decay':.01,'clip_grad_norm':1.,'size':256}
    finished=folder/'result.json'
    if finished.exists():
        result=READ(finished)
        if result['config']!=config: raise RuntimeError('Completed configuration differs')
        if sha(ROOT/result['checkpoint'])!=result['checkpoint_sha256']: raise RuntimeError('Completed checkpoint changed')
        return result
    seed_all(42); model,source=load_model(SOURCE)
    initial_hash=state_sha(model.state_dict())
    if initial_hash!=state_sha(source['state_dict']): raise AssertionError('Full V2_A state was not retained')
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=.01,foreach=False)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    dataset=OilSet(store,split['train'],spec['oil_sampling'])
    weights=torch.tensor([1.,spec['oil_weight'],1.,1.,1.],device='cuda')
    history=[]; best=-10.; best_epoch=0; stale=0; last=folder/'last.pt'
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        if saved['config']!=config: raise RuntimeError('Resume configuration differs')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer']); scaler.load_state_dict(saved['scaler'])
        history=saved['history']; best=saved['best']; best_epoch=saved['best_epoch']; stale=saved['stale']
        torch.set_rng_state(saved['torch_rng']); torch.cuda.set_rng_state(saved['cuda_rng'])
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
    for epoch in range(len(history)+1,5):
        if stale>=2: break
        dataset.epoch=epoch
        train=train_epoch(model,dataset,optimizer,scaler,weights)
        val=evaluate(model,store,split['val'])
        quality=eligible(val,plan['guardrails']); rank=score(val) if quality else score(val)-2
        history.append({'epoch':epoch,'train':train,'val':val,'score':score(val),'eligible':quality})
        if rank>best:
            best=rank; best_epoch=epoch; stale=0
            payload={k:source[k] for k in ('model','encoder','size','classes','normalization','pretrained','model_config') if k in source}
            payload.update(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                experiment=tag,epoch=epoch,val=val,v3_config=config,source_checkpoint=str(SOURCE.relative_to(ROOT)),
                source_sha256=SOURCE_SHA,initial_state_sha256=initial_hash,
                initialization='Full learned V2_A weights retained; no reset',schema_version=3,
                inference={'geometry':'patch','size':256,'stride':256,'oil_threshold':None,'batch':2})
            atomic_save(payload,MODELS/f'{tag}_best.pth')
        else: stale+=1
        atomic_save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
            'config':config,'history':history,'best':best,'best_epoch':best_epoch,'stale':stale,
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
            'python_rng':random.getstate(),'numpy_rng':np.random.get_state()},last)
        write_json(folder/'history.json',history)
        print(f'{tag} epoch {epoch}: oilIoU {val["iou"][1]:.4f}, recall {val["recall"][1]:.4f}, precision {val["precision"][1]:.4f}, score {score(val):.4f}, guard {quality}; train {train["seconds"]:.1f}s val {val["seconds"]:.1f}s',flush=True)
    chosen=history[best_epoch-1]
    result={'tag':tag,'config':config,'checkpoint':str((MODELS/f'{tag}_best.pth').relative_to(ROOT)),
            'checkpoint_sha256':sha(MODELS/f'{tag}_best.pth'),
            'best_epoch':best_epoch,'epochs_completed':len(history),'val':chosen['val'],
            'score':chosen['score'],'eligible':chosen['eligible'],
            'optimizer_steps':sum(x['train']['optimizer_steps'] for x in history),
            'amp_skips':sum(x['train']['amp_skipped_steps'] for x in history),
            'training_seconds':sum(x['train']['seconds'] for x in history),
            'validation_seconds':sum(x['val']['seconds'] for x in history),
            'peak_allocated_mib':max(x['train']['peak_allocated_mib'] for x in history)}
    write_json(finished,result)
    del model,optimizer,scaler; gc.collect(); torch.cuda.empty_cache()
    return result


def calibrate(store,split,results,baseline,plan):
    if (OUT/'selected_model.json').exists():
        locked=READ(OUT/'selected_model.json')
        if sha(ROOT/locked['checkpoint'])!=locked['sha256'] or sha(OUT/'plan.json')!=locked['plan_sha256']:
            raise RuntimeError('Locked checkpoint or plan changed')
        if locked.get('refinement_plan_sha256') and sha(OUT/'inference_refinement_plan.json')!=locked['refinement_plan_sha256']:
            raise RuntimeError('Locked refinement plan changed')
        return locked
    candidates=[('V2_A',SOURCE,baseline)]
    candidates.extend((r['tag'],ROOT/r['checkpoint'],r['val']) for r in results if r['eligible'])
    rows=[]
    for tag,path,raw in candidates:
        model,_=load_model(path)
        for stride in plan['inference_grid']['strides']:
            folder=OUT/f'cache/{tag}_stride{stride}'; evidence=OUT/f'calibration/{tag}_stride{stride}.json'
            if not evidence.exists():
                metrics=evaluate(model,store,split['val'],stride,cache_dir=folder)
                write_json(evidence,metrics)
            metrics=READ(evidence)
            threshold_metrics=cache_metrics_many(store,split['val'],folder,plan['inference_grid']['thresholds'])
            if threshold_metrics[None]['confusion_matrix']!=metrics['confusion_matrix']:
                raise RuntimeError('Cached predictions disagree with their recorded raw validation metrics')
            for threshold in plan['inference_grid']['thresholds']:
                m=metrics if threshold is None else threshold_metrics[threshold]
                rows.append({'tag':tag,'checkpoint':str(path.relative_to(ROOT)),'stride':stride,
                             'oil_threshold':threshold,'metrics':m,'score':score(m),
                             'eligible':eligible(m,plan['guardrails'])})
                print(f'Calibration {tag} stride={stride} threshold={threshold}: score={score(m):.4f} guard={rows[-1]["eligible"]}',flush=True)
            write_json(OUT/'calibration/candidates.json',rows)
        del model; gc.collect(); torch.cuda.empty_cache()
    write_json(OUT/'calibration/initial_grid_candidates.json',rows)
    # One documented adaptive refinement, BEFORE any selection lock or test.
    # Added after observing initial-grid optima at its lowest threshold. This
    # is not described as part of the original predeclared grid.
    refine_path=OUT/'inference_refinement_plan.json'
    refinement={'thresholds':[.15,.25,.30],'max_additional_decisions':30,
        'reason':'Initial validation optima repeatedly occurred at the lowest tested oil threshold (.35); investigate the unexplored recall trade-off.',
        'adaptive':True,'predeclared_in_original_plan':False,
        'created_before_selection_lock':True,'test_used':False,
        'source':'same five run-best/source checkpoints and same cached full validation scenes',
        'unchanged':'primary score, guardrails, training budget, official split, learned weights',
        'stop_rule':'one refinement only; no further grid expansion regardless of outcome'}
    if refine_path.exists() and READ(refine_path)!=refinement: raise RuntimeError('Refinement plan differs')
    write_json(refine_path,refinement)
    for tag,path,raw in candidates:
        for stride in plan['inference_grid']['strides']:
            values=cache_metrics_many(store,split['val'],OUT/f'cache/{tag}_stride{stride}',refinement['thresholds'])
            for threshold,m in values.items():
                rows.append({'tag':tag,'checkpoint':str(path.relative_to(ROOT)),'stride':stride,
                    'oil_threshold':threshold,'metrics':m,'score':score(m),
                    'eligible':eligible(m,plan['guardrails'])})
                print(f'Refinement {tag} stride={stride} threshold={threshold}: score={score(m):.4f} guard={rows[-1]["eligible"]}',flush=True)
            write_json(OUT/'calibration/candidates.json',rows)
    chosen=max((r for r in rows if r['eligible']),key=lambda r:r['score'])
    sensitivity=[]
    for weights in [plan['primary_score_weights']]+plan['alternative_weights']:
        winner=max((r for r in rows if r['eligible']),key=lambda r:score(r['metrics'],weights))
        sensitivity.append({'weights':weights,'winner':{k:winner[k] for k in ('tag','stride','oil_threshold')},'score':score(winner['metrics'],weights)})
    # A new, standalone deployment copy protects every prior checkpoint, even on fallback.
    payload=torch.load(ROOT/chosen['checkpoint'],map_location='cpu',weights_only=True)
    payload['inference']={'geometry':'patch','size':256,'stride':chosen['stride'],'batch':2,
        'oil_threshold':chosen['oil_threshold'],'stitch':'uniform average float32 logits; softmax AFTER stitching',
        'threshold_rule':'oil iff softmax oil probability >= threshold; otherwise highest non-oil; None means multiclass argmax'}
    payload['v3_selection']={'score_weights':plan['primary_score_weights'],'guardrails':plan['guardrails'],'test_used':False}
    target=MODELS/'V3_OIL_SELECTED.pth'
    if target.exists(): raise RuntimeError('Unlocked deployment checkpoint already exists; inspect before continuing')
    atomic_save(payload,target)
    locked={k:chosen[k] for k in ('tag','stride','oil_threshold','score')}
    locked.update(checkpoint=str(target.relative_to(ROOT)),source_checkpoint=chosen['checkpoint'],
        sha256=sha(target),validation=chosen['metrics'],guardrails=plan['guardrails'],
        sensitivity=sensitivity,locked_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        plan_sha256=sha(OUT/'plan.json'),split_sha256=SPLIT_SHA,test_used_for_selection=False)
    locked.update(refinement_plan_sha256=sha(refine_path),adaptive_validation_refinement=True)
    write_json(OUT/'selected_model.json',locked)
    return locked


def final_test():
    locked=READ(OUT/'selected_model.json')
    if sha(ROOT/locked['checkpoint'])!=locked['sha256']: raise RuntimeError('Locked checkpoint changed')
    if sha(OUT/'plan.json')!=locked['plan_sha256'] or sha(OUT/'inference_refinement_plan.json')!=locked.get('refinement_plan_sha256'):
        raise RuntimeError('Locked validation plan changed')
    path=OUT/'final_test.json'
    if path.exists():
        existing=READ(path)
        if existing['selection_sha256']!=sha(OUT/'selected_model.json'): raise RuntimeError('Test belongs to a different lock')
        return existing
    # This is the only V3 code path that opens official test images/masks.
    started=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    store=SceneStore('test'); names=sorted(store.scenes)
    model,_=load_model(ROOT/locked['checkpoint'])
    metrics=evaluate(model,store,names,locked['stride'],locked['oil_threshold'])
    result={'selection_sha256':sha(OUT/'selected_model.json'),'locked_at_utc':locked['locked_at_utc'],
            'test_started_at_utc':started,
            'test_completed_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'selected':metrics,'scenes':len(names),'unknown_RGB_policy':'ignore255, same as V2; never assign to sea',
            'baseline':'Read already-published V2_A final_test.json; do not rerun or tune on it'}
    write_json(path,result); return result


def main():
    parser=argparse.ArgumentParser(); group=parser.add_mutually_exclusive_group()
    group.add_argument('--audit',action='store_true'); group.add_argument('--run',action='store_true')
    group.add_argument('--calibrate',action='store_true'); group.add_argument('--final-test',action='store_true')
    args=parser.parse_args()
    for folder in ('audit','checkpoints','calibration','cache','figures'): (OUT/folder).mkdir(parents=True,exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    torch.set_num_threads(4); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; no GPU benchmark or training claimed')
    write_json(OUT/'audit/gpu.json',device_info(torch.device('cuda')))
    write_json(OUT/'audit/preservation_before.json',preserve())
    if args.final_test:
        final_test(); write_json(OUT/'audit/preservation_after.json',preserve()); return
    split=READ(ROOT/'runs/split.json')
    assert not set(split['train']) & set(split['val'])
    if args.calibrate:
        # Resume inference analysis without rebuilding the multi-GB training cache.
        results=READ(OUT/'training_results.json'); plan=READ(OUT/'plan.json')
        for result in results:
            if sha(ROOT/result['checkpoint'])!=result['checkpoint_sha256']:
                raise RuntimeError('Completed training checkpoint changed')
        store=SceneStore('train',split['val'])
        selected=calibrate(store,split,results,READ(OUT/'audit/baseline_validation.json'),plan)
        folder=OUT/f'cache/{selected["tag"]}_stride{selected["stride"]}'
        from v3_analysis import audit
        audit(store,split['val'],folder,OUT/'audit/selected_oil_errors.json',OUT/'figures/selected_errors.png',selected['oil_threshold'])
        write_json(OUT/'audit/preservation_after.json',preserve())
        print(f'Calibration locked {selected["tag"]}, stride {selected["stride"]}, threshold {selected["oil_threshold"]}; no training entered.',flush=True)
        return
    store=SceneStore('train',split['train']+split['val'],anchor_names=split['train'])
    baseline,plan=baseline_and_plan(store,split)
    from v3_analysis import audit
    audit(store,split['val'],OUT/'cache/V2_A_stride256',OUT/'audit/oil_errors.json',OUT/'figures/baseline_errors.png')
    smoke(store,split)
    sampling_audit(store,split)
    if not args.run:
        print('Validation audit and CUDA smoke complete; bounded runs require --run',flush=True); return
    results=[experiment(tag,spec,store,split,plan) for tag,spec in SPECS.items()]
    by={r['tag']:r for r in results}
    combine=all(by[t]['eligible'] and by[t]['score']>by['V3_R']['score'] for t in ('V3_S','V3_L'))
    write_json(OUT/'combination_decision.json',{'run_combination':combine,'rule':plan['conditional_run'],'validation_only':True})
    if combine: results.append(experiment('V3_C',{'oil_sampling':True,'oil_weight':1.75},store,split,plan))
    write_json(OUT/'training_results.json',results)
    selected=calibrate(store,split,results,baseline,plan)
    folder=OUT/f'cache/{selected["tag"]}_stride{selected["stride"]}'
    audit(store,split['val'],folder,OUT/'audit/selected_oil_errors.json',OUT/'figures/selected_errors.png',selected['oil_threshold'])
    write_json(OUT/'audit/preservation_after.json',preserve())
    print(f'Locked {selected["tag"]}; stride {selected["stride"]}; oil threshold {selected["oil_threshold"]}. Test remains unopened by this command.',flush=True)


if __name__=='__main__':
    try: main()
    except torch.cuda.OutOfMemoryError:
        gc.collect(); torch.cuda.empty_cache()
        print('CUDA OOM: last completed epoch retained. Close other GPU apps and resume the same command/config. No automatic batch or objective changes.',flush=True)
        raise
