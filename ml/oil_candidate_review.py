"""Native validation review for the new notebook candidate; never loads test data."""
import gc
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from core import create_model, COLORS
from fast_inference import fast_probability, components, postprocess, cached
from inference_search import metrics, verify_inputs
from v2_pipeline import ROOT, SceneStore, sha, update


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2),encoding='utf-8');temporary.replace(path)


def plan(checkpoint, folder):
    checkpoint=Path(checkpoint).resolve();folder=Path(folder)
    split=read(ROOT/'runs/split.json')
    assert set(split['train']).isdisjoint(split['val'])
    original=read(ROOT/'results_inference/selected_model.json')
    value={'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
        'split_sha256':sha(ROOT/'runs/split.json'),'validation_names':split['val'],
        'baseline':original,'policy':{'tag':'FINETUNED_D2_NATIVE','v2_weight':0.,'stride':64,'tta':True},
        'engine':{'name':'batch16_gpu','batch':16,'gpu_stitch':True,'amp':True},
        'settings':[{'threshold':None,'postprocess':'none'}]+[
            {'threshold':t,'postprocess':p} for t in [.25,.30,.35,.40,.45,.50] for p in ['none','holes8']],
        'selection':'highest eligible validation Oil IoU, then Recall, Precision; Dice has identical IoU ranking',
        'guardrails':{'recall_no_lower_than_ensemble':True,'precision_drop_max':.02,'miou_drop_max':.01,
            'sea_land_iou_drop_max':.02,'small_pixel_recall_no_lower':True,'lost_small_regions_max':0},
        'small_definition':'8-connected GT oil components <1024 pixels; detected if >=10% pixels recovered',
        'code_sha256':{p:sha(ROOT/p) for p in ['ml/oil_candidate_review.py','ml/fast_inference.py','ml/core.py']},
        'test_used':False,'training_steps':0,'old_240_search_repeated':False}
    path=folder/'plan.json'
    if path.exists() and read(path)!=value:raise RuntimeError('Plan changed. Use a NEW result folder; never mix runs.')
    if sha(ROOT/original['checkpoint'])!=original['sha256']:raise RuntimeError('Original ensemble changed')
    save(path,value);return value


def load_candidate(p):
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. No full CPU fallback is started.')
    if sha(p['checkpoint'])!=p['checkpoint_sha256']:raise RuntimeError('Candidate weights changed')
    ck=torch.load(p['checkpoint'],map_location='cpu',weights_only=False)
    if ck.get('normalization')!='imagenet' or ck.get('image_size')!=256:
        raise RuntimeError('Expected the notebook DeepLab checkpoint with ImageNet normalization and size 256')
    model=create_model('deeplab',pretrained=False)
    state=ck.get('model_state_dict',ck.get('state_dict'))
    model.load_state_dict(state,strict=True);model=model.cuda().eval()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    return {'V3':model}


def predict(models,image,p):
    try:return fast_probability(models,image,p['policy'],p['engine'])
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise RuntimeError('CUDA OOM: stop other GPU jobs; use a NEW result folder with a predeclared smaller tile batch. Existing results remain safe.') from exc


def decisions(prob, setting):
    if setting['threshold'] is None:return prob.argmax(0).astype(np.uint8)
    return postprocess(prob,setting['threshold'],setting['postprocess'])


def smoke(p):
    store=SceneStore('train',p['validation_names'][:1]);models=load_candidate(p)
    name=p['validation_names'][0];image,target=store.scenes[name]
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    probability=predict(models,image,p);torch.cuda.synchronize()
    assert probability.shape==(5,*target.shape) and np.isfinite(probability).all()
    assert np.allclose(probability.sum(0),1,atol=1e-5)
    result={'scene':name,'shape':list(probability.shape),'seconds':time.perf_counter()-start,
        'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'cuda_passed':True,
        'checkpoint_sha256':p['checkpoint_sha256'],'engine':p['engine'],
        'note':'One-scene smoke check, not a quality benchmark; cold start included'}
    del models;gc.collect();torch.cuda.empty_cache();return result


def generate_cache(p,folder):
    """One pass of only the new model. Resume complete scenes without recomputation."""
    folder=Path(folder);cache=folder/'probabilities';cache.mkdir(parents=True,exist_ok=True)
    verify_inputs('train',p['validation_names'])
    store=SceneStore('train',p['validation_names']);models=load_candidate(p)
    for index,name in enumerate(p['validation_names']):
        image,target=store.scenes[name];path=cache/(name+'.npy');meta=path.with_suffix('.json')
        fingerprint=__import__('hashlib').sha256(image.tobytes()+target.tobytes()).hexdigest()
        signature={'plan_sha256':sha(folder/'plan.json'),'scene_sha256':fingerprint}
        if path.exists() and meta.exists() and read(meta)==signature:
            array=np.load(path,mmap_mode='r',allow_pickle=False)
            if array.shape!=(5,*target.shape) or array.dtype!=np.float32 or not np.isfinite(array).all():
                raise RuntimeError(f'Invalid cached scene: {name}')
            continue
        probability=predict(models,image,p)
        with path.with_suffix('.tmp').open('wb') as stream:np.save(stream,probability,allow_pickle=False)
        path.with_suffix('.tmp').replace(path);save(meta,signature)
        if (index+1)%10==0:print(f'New candidate cache: {index+1}/{len(store.scenes)}',flush=True)
    del models;gc.collect();torch.cuda.empty_cache()


def region_stats(ids,target,reference=None):
    labels,sizes=components(target==1);small=np.r_[False,sizes<1024][labels]
    hits=np.bincount(labels[ids==1],minlength=len(sizes)+1)[1:]
    lost=0
    if reference is not None:
        old=np.bincount(labels[reference==1],minlength=len(sizes)+1)[1:]
        lost=int(((sizes<1024)&(old>=np.maximum(1,.1*sizes))&(hits<np.maximum(1,.1*sizes))).sum())
    return int(((ids==1)&small).sum()),int(small.sum()),lost


def eligible(m,b,small,base_small,lost,g):
    return (m['oil_recall']>=b['oil_recall']-1e-12 and m['oil_precision']>=b['oil_precision']-g['precision_drop_max']
        and m['miou']>=b['miou']-g['miou_drop_max'] and small>=base_small-1e-12 and lost==0
        and all(m['iou'][i]>=b['iou'][i]-g['sea_land_iou_drop_max'] for i in [0,4]))


def evaluate(p,folder):
    verify_inputs('train',p['validation_names'])
    folder=Path(folder);store=SceneStore('train',p['validation_names'])
    settings=p['settings'];matrices=[np.zeros((5,5),np.int64) for _ in settings]
    base=np.zeros((5,5),np.int64);counts=np.zeros((len(settings),3),np.int64);base_small=np.zeros(2,np.int64)
    no_oil=[{'images':0,'fp_pixels':0,'images_with_fp':0} for _ in settings];scenes=[]
    for index,name in enumerate(p['validation_names']):
        _,target=store.scenes[name]
        ref=postprocess(cached(name,p['baseline']),p['baseline']['threshold'],'none');update(base,ref,target)
        a,b,_=region_stats(ref,target);base_small+=[a,b]
        path=folder/'probabilities'/(name+'.npy')
        expected={'plan_sha256':sha(folder/'plan.json'),'scene_sha256':__import__('hashlib').sha256(store.scenes[name][0].tobytes()+target.tobytes()).hexdigest()}
        if read(path.with_suffix('.json'))!=expected:raise RuntimeError('Cache metadata mismatch; regenerate cache')
        prob=np.load(path,mmap_mode='r',allow_pickle=False)
        for j,setting in enumerate(settings):
            ids=decisions(prob,setting);update(matrices[j],ids,target);counts[j]+=region_stats(ids,target,ref)
            fp=int(((ids==1)&(target!=1)).sum());fn=int(((ids!=1)&(target==1)).sum())
            scenes.append({'name':name,'setting':j,'fp_pixels':fp,'fn_pixels':fn,'oil_pixels':int((target==1).sum())})
            if not (target==1).any():
                no_oil[j]['images']+=1;no_oil[j]['fp_pixels']+=fp;no_oil[j]['images_with_fp']+=int(fp>0)
        if (index+1)%25==0:print(f'Validation-only cached comparison {index+1}/{len(store.scenes)}',flush=True)
    baseline=metrics(base);baseline_small=float(base_small[0]/max(1,base_small[1]));rows=[]
    for j,setting in enumerate(settings):
        m=metrics(matrices[j]);small=float(counts[j,0]/max(1,counts[j,1]));lost=int(counts[j,2])
        rows.append({'setting_index':j,**setting,'metrics':m,'small_oil_pixel_recall':small,'lost_small_regions':lost,
            'no_oil':no_oil[j],'eligible':eligible(m,baseline,small,baseline_small,lost,p['guardrails'])})
    result={'baseline':baseline,'baseline_small_pixel_recall':baseline_small,'rows':rows,'validation_scenes':len(store.scenes),
        'plan_sha256':sha(folder/'plan.json'),'test_used':False}
    save(folder/'comparison.json',result);save(folder/'scene_errors.json',scenes)
    return result


def benchmark(p,setting):
    store=SceneStore('train',p['validation_names'][:5]);models=load_candidate(p);times=[]
    image=store.scenes[p['validation_names'][0]][0];decisions(predict(models,image,p),setting);torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        for name in p['validation_names'][:5]:
            torch.cuda.synchronize();start=time.perf_counter()
            decisions(predict(models,store.scenes[name][0],p),setting);torch.cuda.synchronize();times.append(time.perf_counter()-start)
    result={'seconds':times,'mean_seconds':float(np.mean(times)),'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
        'scope':'five validation scenes x2, warm, decode/load excluded, postprocessing included; no same-run ensemble benchmark'}
    del models;gc.collect();torch.cuda.empty_cache();return result


def lock_selection(p,result,folder):
    folder=Path(folder)
    if result['plan_sha256']!=sha(folder/'plan.json'):raise RuntimeError('Comparison plan mismatch')
    qualified=[r for r in result['rows'] if r['eligible'] and r['metrics']['oil_iou']>result['baseline']['oil_iou']]
    value={'recommended':'keep_existing_ensemble','reason':'No new candidate passed every guardrail and exceeded baseline Oil IoU',
        'plan_sha256':sha(folder/'plan.json'),'validation_only':True,'test_used':False}
    if qualified:
        winner=max(qualified,key=lambda r:(r['metrics']['oil_iou'],r['metrics']['oil_recall'],r['metrics']['oil_precision']))
        value.update(recommended='candidate_pending_website_parity',reason='Higher validation oil IoU with all guardrails passed',
            candidate=winner,checkpoint=p['checkpoint'],checkpoint_sha256=p['checkpoint_sha256'],policy=p['policy'],engine=p['engine'])
    path=folder/'selection_locked.json'
    if path.exists() and read(path)!=value:raise RuntimeError('Selection already locked; use a new run folder')
    save(path,value);return value


def examples(p,result,folder):
    import matplotlib.pyplot as plt
    folder=Path(folder);rows=result['rows'];chosen=max(rows,key=lambda r:r['metrics']['oil_iou']);idx=chosen['setting_index']
    records=[r for r in read(folder/'scene_errors.json') if r['setting']==idx]
    names=list(dict.fromkeys([max(records,key=lambda r:r['fn_pixels'])['name'],max(records,key=lambda r:r['fp_pixels'])['name']]))
    no_oil=[r for r in records if r['oil_pixels']==0]
    if no_oil:names+= [max(no_oil,key=lambda r:r['fp_pixels'])['name']]
    names=list(dict.fromkeys(names));store=SceneStore('train',names)
    fig,axes=plt.subplots(len(names),5,figsize=(19,4*len(names)),squeeze=False,layout='constrained')
    for row,name in enumerate(names):
        image,target=store.scenes[name];prob=np.load(folder/'probabilities'/(name+'.npy'),mmap_mode='r')
        ids=decisions(prob,chosen);error=np.zeros_like(image);error[(target==1)&(ids!=1)]=[255,0,0];error[(target!=1)&(ids==1)]=[255,210,0]
        reference=postprocess(cached(name,p['baseline']),p['baseline']['threshold'],'none')
        for ax,pixels,title in zip(axes[row],[image,COLORS[target],COLORS[reference],COLORS[ids],error],[name,'Ground truth','Fixed ensemble','Candidate (not deployed)','Oil errors: red FN / yellow FP']):
            ax.imshow(pixels);ax.set_title(title,fontsize=9);ax.axis('off')
    fig.savefig(folder/'validation_errors.png',dpi=130);return fig
