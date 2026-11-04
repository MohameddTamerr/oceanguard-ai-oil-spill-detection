"""Validation-only speed and recall-protected postprocessing investigation.

No training, test enumeration, or old search is called. All output is separate.
"""
import argparse
import csv
import gc
import json
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from core import CLASSES,COLORS,create_model,preprocess_image
from train import write_json
from v2_pipeline import ROOT,SceneStore,positions,sha,update
from v3_pipeline import READ
from v3_analysis import morph
from inference_search import metrics,decide,predict as reference_predict

OUT=ROOT/'results_fast'
OLD=ROOT/'results_inference'
ENGINES=[{'name':'reference','batch':2,'gpu_stitch':False,'amp':True},
         {'name':'batch8_cpu','batch':8,'gpu_stitch':False,'amp':True},
         {'name':'batch8_gpu','batch':8,'gpu_stitch':True,'amp':True},
         {'name':'batch16_gpu','batch':16,'gpu_stitch':True,'amp':True},
         {'name':'batch8_gpu_fp32_probe','batch':8,'gpu_stitch':True,'amp':False}]
POSTS=['none','area4','area16','weak16','weak64','close3_add','holes8','holes8_weak16','close3_weak4']


def components(binary):
    """8-connected run-length union-find; avoids a Python set per oil pixel."""
    h,w=binary.shape; labels=np.zeros((h,w),np.int32);parent=[0];runs=[];previous=[]
    def find(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return a
    for y in range(h):
        edge=np.diff(np.pad(binary[y].astype(np.int8),(1,1)))
        starts=np.flatnonzero(edge==1);ends=np.flatnonzero(edge==-1);current=[];j=0
        for start,end in zip(starts,ends):
            index=len(parent);parent.append(index);current.append((int(start),int(end),index));runs.append((y,int(start),int(end),index))
            while j<len(previous) and previous[j][1]<start:j+=1
            k=j
            while k<len(previous) and previous[k][0]<=end:
                a,b=find(index),find(previous[k][2])
                if a!=b:parent[a]=b
                k+=1
        previous=current
    roots={};sizes=[0]
    for y,start,end,index in runs:
        root=find(index)
        if root not in roots:roots[root]=len(sizes);sizes.append(0)
        label=roots[root];labels[y,start:end]=label;sizes[label]+=end-start
    return labels,np.asarray(sizes[1:],np.int64)


def postprocess(prob,threshold,method,prepared=None):
    original=decide(prob,threshold)
    if method=='none':return original
    oil=original==1;labels,sizes=prepared if prepared is not None else components(oil)
    result=oil.copy();fallback=prob.copy();fallback[1]=-np.inf;other=fallback.argmax(0)
    if method.startswith('close3'):result|=morph(morph(oil,1),1,erode=True)
    if method.startswith('holes8'):
        holes,areas=components(~oil);border=np.unique(np.concatenate([holes[0],holes[-1],holes[:,0],holes[:,-1]]))
        allowed=np.r_[False,areas<=8];allowed[border]=False
        result|=allowed[holes] & np.isin(original,[0,2]) & (fallback.max(0)<.7)
    if method in ('area4','area16','weak16','weak64','holes8_weak16','close3_weak4'):
        area=4 if method in ('area4','close3_weak4') else 64 if method=='weak64' else 16
        remove=np.r_[False,sizes<area]
        if 'weak' in method:
            maxima=np.full(len(sizes)+1,-np.inf,np.float32);np.maximum.at(maxima,labels[oil],prob[1][oil])
            remove &= maxima < threshold+(.05 if method=='weak64' else .10)
        result[remove[labels]]=False
    # Additive closing never deletes an original oil pixel unless filtering is explicit.
    return np.where(result,1,other).astype(np.uint8)


@lru_cache(maxsize=8)
def geometry(h,w,stride):
    coords=[(y,x) for y in positions(h,stride=stride) for x in positions(w,stride=stride)]
    cover=np.zeros((h,w),np.float32)
    for y,x in coords:cover[y:y+256,x:x+256]+=1
    return coords,cover


@torch.inference_mode()
def fast_probability(models,image,c,engine):
    if engine['name']=='reference':raise ValueError('Reference returns IDs through original predictor')
    h,w=image.shape[:2];padded=np.pad(image,((0,max(256-h,0)),(0,max(256-w,0)),(0,0)))
    # Normalize once for both networks, transfer once, reuse coordinate/coverage grids.
    normalized=preprocess_image(Image.fromarray(padded),'imagenet');device=next(next(iter(models.values())).parameters()).device
    x=normalized.to(device);ph,pw=padded.shape[:2];coords,coverage=geometry(ph,pw,c['stride'])
    total=None;gpu=engine['gpu_stitch'];cover=torch.from_numpy(coverage).to(device) if gpu else coverage
    for tag,model in models.items():
        model.eval();views=2 if c['tta'] else 1
        sums=torch.zeros((views,5,ph,pw),device=device,dtype=torch.float32) if gpu else np.zeros((views,5,ph,pw),np.float32)
        for start in range(0,len(coords),engine['batch']):
            chunk=coords[start:start+engine['batch']];batch=torch.stack([x[:,y:y+256,z:z+256] for y,z in chunk])
            for view in range(views):
                with torch.autocast(device.type,enabled=engine['amp'] and device.type=='cuda'):
                    output=model(batch if view==0 else batch.flip(-1)).float()
                if view:output=output.flip(-1)
                if not gpu:output=output.cpu().numpy()
                for j,(y,z) in enumerate(chunk):sums[view,:,y:y+256,z:z+256]+=output[j]
        if gpu:
            probability=(sums/cover)[:,:,:h,:w].softmax(1).mean(0).cpu().numpy()
        else:probability=torch.from_numpy((sums/cover)[:,:,:h,:w]).softmax(1).mean(0).numpy()
        weight=c['v2_weight'] if tag=='V2_A' else 1-c['v2_weight']
        total=probability*np.float32(weight) if total is None else total+probability*np.float32(weight)
    return total


def load_models(c):
    selected=READ(OLD/'selected_model.json');path=ROOT/selected['checkpoint']
    if sha(path)!=selected['sha256']:raise RuntimeError('Original ensemble bundle changed')
    bundle=torch.load(path,map_location='cpu',weights_only=True);models={}
    for tag,payload in bundle['members'].items():
        if (tag=='V2_A' and c['v2_weight']==0) or (tag=='V3' and c['v2_weight']==1):continue
        model=create_model(payload['model'],False,payload['encoder'],payload.get('model_config'))
        model.load_state_dict(payload['state_dict'],strict=True);models[tag]=model.cuda().eval()
    return models


def load_optimized():
    selected=READ(OUT/'optimized_configuration.json')
    original=READ(OLD/'selected_model.json')
    if selected['source_bundle_sha256']!=original['sha256'] or selected['plan_sha256']!=sha(OUT/'plan.json'):
        raise RuntimeError('Optimized configuration provenance changed')
    if selected['engine'] not in ENGINES or selected['postprocess'] not in POSTS:
        raise RuntimeError('Unsupported optimized configuration')
    return load_models(selected['policy']),selected


def cached(name,c):
    combined=None;suffix='tta' if c['tta'] else 'base'
    for tag,weight in [('V2_A',c['v2_weight']),('V3',1-c['v2_weight'])]:
        if not weight:continue
        array=np.load(OLD/f'cache/{tag}_s{c["stride"]}_b2/{name}.{suffix}.npy',mmap_mode='r')
        combined=array*np.float32(weight) if combined is None else combined+array*np.float32(weight)
    return combined


def protect():
    path=OUT/'protected.json'
    if not path.exists():
        items=[OLD/'selected_model.json',OLD/'plan.json',OLD/'all_experiments.json',OLD/'all_experiments.csv',OLD/'final_test.json',
               ROOT/READ(OLD/'selected_model.json')['checkpoint'],ROOT/'runs/split.json']
        for folder in ('saved_models','saved_models_v2','saved_models_v3'):items.extend((ROOT/folder).glob('*.pth'))
        write_json(path,{p.relative_to(ROOT).as_posix():sha(p) for p in items})
    before=READ(path);changed=[p for p,digest in before.items() if sha(ROOT/p)!=digest]
    if changed:raise RuntimeError(f'Protected originals changed: {changed}')
    return {'checked':len(before),'unchanged':True}


def benchmark(store,names,policies):
    path=OUT/'benchmark.json'
    if path.exists():return READ(path)
    records=[]
    for policy,c in policies.items():
        models=load_models(c)
        for engine in ENGINES:
            print(f'Benchmark {policy} / {engine["name"]}',flush=True)
            try:
                # Warm-up outside timing, then paired images in identical fixed order.
                image=store.scenes[names[0]][0]
                if engine['name']=='reference':reference_predict(models,image,c)
                else:fast_probability(models,image,c,engine)
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[];changes=[]
                for repeat in range(2):
                    for name in names:
                        image=store.scenes[name][0];torch.cuda.synchronize();start=time.perf_counter()
                        ids=reference_predict(models,image,c) if engine['name']=='reference' else decide(fast_probability(models,image,c,engine),c['threshold'])
                        torch.cuda.synchronize();times.append(time.perf_counter()-start)
                        baseline=decide(cached(name,c),c['threshold']);changes.append(int(np.count_nonzero(ids!=baseline)))
                records.append({'policy':policy,'engine':engine,'seconds':times,'mean_seconds':float(np.mean(times)),
                    'median_seconds':float(np.median(times)),'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                    'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,'cache_disagreement_pixels':changes,'status':'passed'})
            except torch.cuda.OutOfMemoryError:
                records.append({'policy':policy,'engine':engine,'status':'OOM; excluded'});gc.collect();torch.cuda.empty_cache()
            write_json(OUT/'benchmark_progress.json',records)
        del models;gc.collect();torch.cuda.empty_cache()
    write_json(path,records);return records


def quality_guard(m):
    g=READ(OLD/'plan.json')['quality_guards']
    return (m['oil_precision']>=g['oil_precision'] and m['miou']>=g['miou'] and m['accuracy']>=g['accuracy']
            and m['iou'][0]>=g['sea_iou'] and m['iou'][4]>=g['land_iou'])


def evaluate_post(store,names,policies):
    path=OUT/'postprocessing.json'
    if path.exists():return READ(path)
    counts={(p,m):np.zeros((5,5),np.int64) for p in policies for m in POSTS};small_hits={k:0 for k in counts};lost={k:0 for k in counts};times={k:0. for k in counts}
    small_pixels=0;small_regions=0
    for index,name in enumerate(names):
        target=store.scenes[name][1];labels,sizes=components(target==1);is_small=np.r_[False,sizes<1024];smallmask=is_small[labels]
        small_pixels+=int(smallmask.sum());small_regions+=int((sizes<1024).sum())
        original={p:cached(name,c) for p,c in policies.items()}
        reference=decide(original['ensemble'],policies['ensemble']['threshold'])
        ref_hits=np.bincount(labels[reference==1],minlength=len(sizes)+1)[1:]
        for policy,c in policies.items():
            prob=original[policy];raw=decide(prob,c['threshold']);prepared=components(raw==1)
            raw_hits=np.bincount(labels[raw==1],minlength=len(sizes)+1)[1:]
            for method in POSTS:
                start=time.perf_counter();ids=postprocess(prob,c['threshold'],method,prepared);times[(policy,method)]+=time.perf_counter()-start
                update(counts[(policy,method)],ids,target);small_hits[(policy,method)]+=int(((ids==1)&smallmask).sum())
                hits=np.bincount(labels[ids==1],minlength=len(sizes)+1)[1:]
                before_detected=(ref_hits>=np.maximum(1,.1*sizes)) | (raw_hits>=np.maximum(1,.1*sizes))
                lost[(policy,method)]+=int(((sizes<1024)&before_detected&(hits<np.maximum(1,.1*sizes))).sum())
        if (index+1)%25==0:print(f'Cached postprocessing {index+1}/{len(names)}',flush=True)
    baseline=metrics(counts[('ensemble','none')]);base_small=small_hits[('ensemble','none')];rows=[]
    for (policy,method),matrix in counts.items():
        m=metrics(matrix);raw=metrics(counts[(policy,'none')]);raw_small=small_hits[(policy,'none')]
        recall_ok=m['oil_recall']>=max(raw['oil_recall'],baseline['oil_recall'])-1e-12
        small_ok=small_hits[(policy,method)]>=max(base_small,raw_small) and lost[(policy,method)]==0
        quality=m['oil_iou']>=baseline['oil_iou']-.002 and quality_guard(m)
        rows.append({'policy':policy,'postprocess':method,'metrics':m,'small_oil_pixel_recall':small_hits[(policy,method)]/small_pixels,
            'lost_previously_detected_small_regions':lost[(policy,method)],'recall_guard':recall_ok,'small_guard':small_ok,
            'quality_guard':quality,'eligible':recall_ok and small_ok and quality,
            'postprocess_mean_seconds':times[(policy,method)]/len(names)})
    write_json(path,{'rows':rows,'small_regions':small_regions,'small_pixels':small_pixels,'baseline':baseline});return READ(path)


def validate_engine(store,names,c,engine,method,baseline_stats,raw_stats):
    models=load_models(c);matrix=np.zeros((5,5),np.int64);small_tp=small_total=lost=0;diff=0;start=time.perf_counter()
    for index,name in enumerate(names):
        image,target=store.scenes[name];prob=fast_probability(models,image,c,engine);ids=postprocess(prob,c['threshold'],method)
        folder=OUT/'validation_predictions'/c['tag'];folder.mkdir(parents=True,exist_ok=True)
        np.save(folder/(name+'.npy'),ids,allow_pickle=False)
        update(matrix,ids,target);labels,sizes=components(target==1);small=np.r_[False,sizes<1024][labels];small_total+=int(small.sum());small_tp+=int(((ids==1)&small).sum())
        ref=decide(cached(name,READ(OLD/'selected_model.json')),READ(OLD/'selected_model.json')['threshold'])
        oldhits=np.bincount(labels[ref==1],minlength=len(sizes)+1)[1:];hits=np.bincount(labels[ids==1],minlength=len(sizes)+1)[1:]
        raw=decide(cached(name,c),c['threshold']);rawhits=np.bincount(labels[raw==1],minlength=len(sizes)+1)[1:]
        detected=(oldhits>=np.maximum(1,.1*sizes)) | (rawhits>=np.maximum(1,.1*sizes))
        lost+=int(((sizes<1024)&detected&(hits<np.maximum(1,.1*sizes))).sum())
        diff+=int(np.count_nonzero(ids!=postprocess(cached(name,c),c['threshold'],method)))
        if (index+1)%25==0:print(f'New engine validation {index+1}/{len(names)}',flush=True)
    result={'metrics':metrics(matrix),'small_oil_pixel_recall':small_tp/small_total,'lost_previously_detected_small_regions':lost,
        'cache_disagreement_pixels':diff,'seconds':time.perf_counter()-start,'policy':c,'engine':engine,'postprocess':method}
    m=result['metrics'];b=baseline_stats['metrics'];r=raw_stats['metrics']
    result['eligible']=(m['oil_recall']>=max(b['oil_recall'],r['oil_recall'])-1e-12 and
        result['small_oil_pixel_recall']>=max(baseline_stats['small_oil_pixel_recall'],raw_stats['small_oil_pixel_recall'])-1e-12 and lost==0 and
        m['oil_iou']>=b['oil_iou']-.002 and quality_guard(m))
    del models;gc.collect();torch.cuda.empty_cache();return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--image');parser.add_argument('--out');args=parser.parse_args()
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if args.image:
        if not args.out or Path(args.out).suffix.lower()!='.png':parser.error('Use --out FILE.png')
        models,selected=load_optimized()
        with Image.open(args.image) as im:p=fast_probability(models,np.array(im.convert('RGB')),selected['policy'],selected['engine'])
        ids=postprocess(p,selected['policy']['threshold'],selected['postprocess']);Image.fromarray(ids).save(args.out)
        Image.fromarray(COLORS[ids]).save(Path(args.out).with_name(Path(args.out).stem+'_color.png'));return
    if not args.run:parser.error('Use --run or --image IMAGE --out mask.png')
    write_json(OUT/'preservation_before.json',protect())
    ensemble=READ(OLD/'selected_model.json');rows=READ(OLD/'all_experiments.json')
    single=next(r for r in rows if r['tag']=='V3' and r['stride']==64 and r['tta'] and r['threshold']==.25)
    policies={'ensemble':ensemble,'single':single}
    plan={'policies':{p:{k:c[k] for k in ('tag','stride','tta','threshold','v2_weight')} for p,c in policies.items()},
        'engines':ENGINES,'postprocessing':POSTS,'benchmark_scenes':5,'benchmark_repeats':2,
        'selection':'recall >= ensemble and same-policy raw; small pixel recall >= both raw references; no lost previously detected small GT region; IoU >= ensemble -.002; precision >= existing floor; >=10% speed gain; maximize eligible IoU, then speed',
        'small_definition':'8-connected GT oil components <1024 native pixels; detected if >=10% recovered',
        'quality_guards':READ(OLD/'plan.json')['quality_guards'],
        'small_guard_clarification':'No detected small region from either reference ensemble OR same-policy raw prediction may be lost',
        'old_240_search_repeated':False,'test_set_used':False,'training_steps':0}
    if (OUT/'plan.json').exists() and READ(OUT/'plan.json')!=plan:
        old=READ(OUT/'plan.json')
        if (OUT/'postprocessing.json').exists() or (OUT/'engine_validation.json').exists() or any(plan.get(k)!=v for k,v in old.items()):raise RuntimeError('Plan changed after evaluation or beyond safety clarification')
        write_json(OUT/'initial_plan.json',old)
    write_json(OUT/'plan.json',plan);names=READ(ROOT/'runs/split.json')['val'];store=SceneStore('train',names)
    bench=benchmark(store,names[:5],policies);post=evaluate_post(store,names,policies)
    if not (OUT/'engine_validation.json').exists():
        candidates=[];baseline=next(r for r in post['rows'] if r['policy']=='ensemble' and r['postprocess']=='none')
        for policy,c in policies.items():
            possible=[r for r in post['rows'] if r['policy']==policy and r['eligible']]
            if not possible:continue
            chosen=max(possible,key=lambda r:(r['metrics']['oil_iou'],-r['postprocess_mean_seconds']))
            engine=min((r for r in bench if r['policy']==policy and r['status']=='passed' and r['engine']['amp'] and r['engine']['name']!='reference'),key=lambda r:r['median_seconds'])['engine']
            raw=next(r for r in post['rows'] if r['policy']==policy and r['postprocess']=='none')
            result=validate_engine(store,names,c,engine,chosen['postprocess'],baseline,raw)
            # Final paired end-to-end timing includes actual selected postprocessing.
            models=load_models(c);times=[];torch.cuda.reset_peak_memory_stats()
            fast_probability(models,store.scenes[names[0]][0],c,engine);torch.cuda.synchronize()
            for repeat in range(2):
                for name in names[:5]:
                    torch.cuda.synchronize();start=time.perf_counter();prob=fast_probability(models,store.scenes[name][0],c,engine)
                    postprocess(prob,c['threshold'],chosen['postprocess']);torch.cuda.synchronize();times.append(time.perf_counter()-start)
            result.update(mean_seconds=float(np.mean(times)),median_seconds=float(np.median(times)),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            reference=next(r for r in bench if r['policy']=='ensemble' and r['engine']['name']=='reference')
            result['speedup_vs_ensemble']=reference['median_seconds']/result['median_seconds'];result['eligible'] &= result['speedup_vs_ensemble']>=1.10
            candidates.append(result);del models;gc.collect();torch.cuda.empty_cache();write_json(OUT/'engine_validation_progress.json',candidates)
        write_json(OUT/'engine_validation.json',candidates)
    candidates=READ(OUT/'engine_validation.json');eligible=[r for r in candidates if r['eligible']]
    if eligible:
        chosen=max(eligible,key=lambda r:(r['metrics']['oil_iou'],-r['median_seconds']))
        selected={**chosen,'source_bundle':ensemble['checkpoint'],'source_bundle_sha256':ensemble['sha256'],
            'plan_sha256':sha(OUT/'plan.json'),'validation_only':True,'test_used':False,'training_steps':0}
        if (OUT/'optimized_configuration.json').exists() and READ(OUT/'optimized_configuration.json')!=selected:raise RuntimeError('Existing optimized config differs')
        write_json(OUT/'optimized_configuration.json',selected)
    write_json(OUT/'preservation_after.json',protect());print(f'Complete: {len(eligible)} eligible faster configurations; separate configuration saved={bool(eligible)}',flush=True)


if __name__=='__main__':main()
