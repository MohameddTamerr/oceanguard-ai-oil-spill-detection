"""Isolated, bounded V2 ablations. Never writes baseline artifacts.

Run from project root: .venv\\Scripts\\python.exe ml\\v2_pipeline.py --run
Native-resolution validation is used for every candidate; test is opened only
after the final selection has been recorded. See results_v2/plan.json.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from core import CLASSES, COLORS, create_model, mask_directory, paired_files, preprocess_image, rgb_to_ids, scores
from train import atomic_save, write_json, seed_all, device_info

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results_v2'
MODELS = ROOT / 'saved_models_v2'
SOURCE = ROOT / 'saved_models/D2_best.pth'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def state_sha(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def initialize_decoder(model, method):
    """Explicitly scope initialization: an encoder is NEVER passed to apply().

    ReLU decoder: He normal fan_in or Xavier uniform gain sqrt(2).
    Linear output head: identical Xavier uniform gain 1 in both controls.
    BN: gamma 1, beta 0, reset running statistics. Biases zero.
    """
    if method not in ('he', 'xavier'):
        raise ValueError(method)
    before = state_sha(model.encoder.state_dict())
    def initialize(module, head=False):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if head:
                nn.init.xavier_uniform_(module.weight, gain=1.)
            elif method == 'he':
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            else:
                nn.init.xavier_uniform_(module.weight, gain=nn.init.calculate_gain('relu'))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.modules.batchnorm._BatchNorm):
            if module.affine:
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            module.reset_running_stats()
    model.decoder.apply(initialize)
    # Reset seed locally for an identical output head across the two methods.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(314159)
        model.segmentation_head.apply(lambda m: initialize(m, head=True))
    after = state_sha(model.encoder.state_dict())
    if before != after:
        raise AssertionError('Initialization modified pretrained encoder')
    statistics=[]
    for name,module in model.decoder.named_modules():
        if isinstance(module,nn.Conv2d):
            fan_in,fan_out=nn.init._calculate_fan_in_and_fan_out(module.weight)
            statistics.append({'layer':name,'groups':module.groups,'fan_in':fan_in,'fan_out':fan_out,
                               'measured_std':float(module.weight.detach().std()),
                               'expected_std':math.sqrt(2/fan_in) if method=='he' else math.sqrt(4/(fan_in+fan_out))})
    return {'method': method, 'scope': 'decoder only; common Xavier-linear head',
            'encoder_sha_before': before, 'encoder_sha_after': after,
            'encoder_preserved': True,'convolution_statistics':statistics}


def detailed(matrix):
    matrix = torch.as_tensor(matrix, dtype=torch.long).cpu()
    result = scores(matrix)
    m = matrix.double(); tp = m.diag(); actual = m.sum(1); predicted = m.sum(0)
    ratio = lambda a, b: [float(x/y) if y else None for x, y in zip(a, b)]
    result.update(precision=ratio(tp, predicted), recall=ratio(tp, actual),
                  actual_pixels=actual.long().tolist(), predicted_pixels=predicted.long().tolist(),
                  actual_frequency=ratio(actual, actual.sum().expand(5)),
                  predicted_frequency=ratio(predicted, predicted.sum().expand(5)))
    return result


def update(matrix, prediction, target):
    p = np.asarray(prediction).reshape(-1); y = np.asarray(target).reshape(-1)
    valid = y != 255
    matrix += np.bincount(y[valid].astype(np.int64)*5+p[valid], minlength=25).reshape(5, 5)


def segmentation_loss(logits, target, weights=None, focal=False):
    valid = target != 255
    if not valid.any():
        return logits.float().sum()*0
    z = logits.float()
    if focal:
        ce = F.cross_entropy(z, target, ignore_index=255, reduction='none')
        pt = torch.exp(-ce)
        factors = torch.ones_like(ce) if weights is None else weights[target.masked_fill(~valid, 0)]
        ce = ((1-pt[valid])**2 * ce[valid] * factors[valid]).sum()/factors[valid].sum()
    else:
        ce = F.cross_entropy(z, target, weight=weights, ignore_index=255)
    p = z.softmax(1)*valid[:, None]
    y = F.one_hot(target.masked_fill(~valid, 0), 5).permute(0, 3, 1, 2)*valid[:, None]
    dice = 1-((2*(p*y).sum((0,2,3))+1)/((p+y).sum((0,2,3))+1)).mean()
    return ce+dice


class SceneStore:
    """Only the requested split is loaded. Training selection never sees test."""
    def __init__(self, partition='train', names=None, anchor_names=None):
        pairs = paired_files(ROOT/f'data/{partition}/images', mask_directory(ROOT/f'data/{partition}'))
        allowed = set(names) if names is not None else None
        self.scenes = {}; self.anchors = {}; self.counts = np.zeros(5, np.int64)
        anchor_names=set(anchor_names or [])
        if allowed is not None and not anchor_names.issubset(allowed):
            raise ValueError('Anchor names must belong to the loaded training subset')
        for image_path, mask_path in pairs:
            if allowed is not None and image_path.name not in allowed:
                continue
            with Image.open(image_path) as im:
                image = np.array(im.convert('RGB'))
            with Image.open(mask_path) as mask:
                target = rgb_to_ids(mask, ignore_unknown=partition == 'test').astype(np.uint8)
            if image.shape[:2] != target.shape:
                raise ValueError(f'Misaligned image/mask: {image_path.name}')
            self.scenes[image_path.name] = (image, target)
            self.counts += np.bincount(target[target != 255], minlength=5)
            if partition == 'train' and image_path.name in anchor_names:
                for cls in (1, 2, 3):
                    indices = np.flatnonzero(target == cls)
                    if len(indices):
                        # Independent of file iteration, validation membership,
                        # other masks, and how many anchors another class has.
                        token=hashlib.sha256(f'42:{image_path.name}:{cls}'.encode()).digest()
                        rng=np.random.default_rng(int.from_bytes(token[:8],'little'))
                        self.anchors[(image_path.name, cls)] = rng.choice(indices, min(2048, len(indices)), replace=False)
        if allowed is not None and allowed != set(self.scenes):
            raise ValueError('Some split filenames were not found')


def letterbox(image, target=None, size=256):
    h, w = image.shape[:2]; scale = min(size/w, size/h)
    nw, nh = round(w*scale), round(h*scale)
    left, top = (size-nw)//2, (size-nh)//2
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[top:top+nh, left:left+nw] = np.asarray(Image.fromarray(image).resize((nw, nh), Image.Resampling.BILINEAR))
    labels = None
    if target is not None:
        labels = np.full((size,size), 255, np.uint8)
        labels[top:top+nh, left:left+nw] = np.asarray(Image.fromarray(target).resize((nw,nh), Image.Resampling.NEAREST))
    return canvas, labels, (left, top, nw, nh)


class TrainingSet(Dataset):
    def __init__(self, store, names, geometry, aware=False, seed=42):
        self.store=store; self.names=list(names); self.geometry=geometry; self.aware=aware; self.seed=seed; self.epoch=0
        self.pools = {c: [n for n in self.names if (n,c) in store.anchors] for c in (1,2,3)}
        if aware and not any(self.pools.values()):
            raise ValueError('Class-aware training requires training-only anchor caches')
    def __len__(self):
        return len(self.names)
    def __getitem__(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch,index]))
        name = self.names[index]; selected = None
        if self.aware:
            selected = rng.choice([0,1,3,2], p=[.4,.25,.2,.15])
            if selected and self.pools[selected]:
                name = str(rng.choice(self.pools[selected]))
        image, target = self.store.scenes[name]
        h,w = target.shape
        if self.geometry == 'patch':
            if selected and (name,selected) in self.store.anchors:
                point = int(rng.choice(self.store.anchors[(name,selected)])); cy,cx=divmod(point,w)
                x=int(np.clip(cx-rng.integers(0,256),0,max(w-256,0)))
                y=int(np.clip(cy-rng.integers(0,256),0,max(h-256,0)))
            else:
                x=int(rng.integers(0,max(w-256,0)+1)); y=int(rng.integers(0,max(h-256,0)+1))
            image=image[y:y+256,x:x+256]; target=target[y:y+256,x:x+256]
            ph,pw=256-target.shape[0],256-target.shape[1]
            image=np.pad(image,((0,ph),(0,pw),(0,0))); target=np.pad(target,((0,ph),(0,pw)),constant_values=255)
        elif self.geometry == 'letterbox':
            image,target,_ = letterbox(image,target)
        else:
            image=np.asarray(Image.fromarray(image).resize((256,256),Image.Resampling.BILINEAR))
            target=np.asarray(Image.fromarray(target).resize((256,256),Image.Resampling.NEAREST))
        if rng.random()<.5: image=np.flip(image,1); target=np.flip(target,1)
        if rng.random()<.5: image=np.flip(image,0); target=np.flip(target,0)
        k=int(rng.integers(0,4)); image=np.rot90(image,k); target=np.rot90(target,k)
        return preprocess_image(Image.fromarray(np.ascontiguousarray(image)),'imagenet'),torch.from_numpy(np.ascontiguousarray(target,dtype=np.int64))


def positions(length, size=256, stride=256):
    return sorted(set(list(range(0,max(length-size,0)+1,stride))+[max(length-size,0)]))


@torch.inference_mode()
def predict_scene(model, image, geometry='global', batch=2):
    model.eval(); device=next(model.parameters()).device; h,w=image.shape[:2]
    if geometry != 'patch':
        if geometry == 'letterbox':
            small,_,box=letterbox(image)
        else:
            small=np.asarray(Image.fromarray(image).resize((256,256),Image.Resampling.BILINEAR))
        with torch.autocast(device.type, enabled=device.type=='cuda'):
            pred=model(preprocess_image(Image.fromarray(small),'imagenet')[None].to(device)).argmax(1)[0].cpu().numpy().astype(np.uint8)
        if geometry == 'letterbox':
            left,top,nw,nh=box; pred=pred[top:top+nh,left:left+nw]
        return np.asarray(Image.fromarray(pred).resize((w,h),Image.Resampling.NEAREST))
    padded=np.pad(image,((0,max(256-h,0)),(0,max(256-w,0)),(0,0)))
    ph,pw=padded.shape[:2]; coords=[(y,x) for y in positions(ph) for x in positions(pw)]
    logits=np.zeros((5,ph,pw),np.float32); cover=np.zeros((ph,pw),np.float32)
    for start in range(0,len(coords),batch):
        chunk=coords[start:start+batch]
        xs=torch.stack([preprocess_image(Image.fromarray(padded[y:y+256,x:x+256]),'imagenet') for y,x in chunk]).to(device)
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            values=model(xs).float().cpu().numpy()
        for value,(y,x) in zip(values,chunk):
            logits[:,y:y+256,x:x+256]+=value; cover[y:y+256,x:x+256]+=1
    assert np.all(cover>0)
    return (logits/cover).argmax(0)[:h,:w].astype(np.uint8)


@torch.inference_mode()
def evaluate(model, store, names, geometry, weights=None, batch=2):
    start=time.perf_counter(); matrix=np.zeros((5,5),np.int64); small=np.zeros((5,5),np.int64)
    loss_total=0.; pixels=0; per_scene=[]
    # Loss is deterministic on a global/letterbox view; patch inference metrics
    # use complete native scenes. Loss is a diagnostic, not the selection rule.
    device=next(model.parameters()).device; model.eval()
    for name in names:
        image,target=store.scenes[name]; pred=predict_scene(model,image,geometry,batch)
        update(matrix,pred,target)
        scene_matrix=np.zeros((5,5),np.int64); update(scene_matrix,pred,target)
        scene_metrics=detailed(scene_matrix)
        per_scene.append({'name':name,'iou':scene_metrics['iou'],'recall':scene_metrics['recall'],
                          'actual_pixels':scene_metrics['actual_pixels'],'predicted_pixels':scene_metrics['predicted_pixels']})
        resized=lambda a: np.asarray(Image.fromarray(a).resize((256,256),Image.Resampling.NEAREST))
        update(small,resized(pred),resized(target))
        im,t,_=letterbox(image,target) if geometry=='letterbox' else (np.asarray(Image.fromarray(image).resize((256,256),Image.Resampling.BILINEAR)),resized(target),None)
        x=preprocess_image(Image.fromarray(im),'imagenet')[None].to(device)
        y=torch.as_tensor(t.astype(np.int64),device=device)[None]
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            loss=segmentation_loss(model(x),y,weights)
        loss_total+=float(loss); pixels+=1
    torch.cuda.synchronize() if device.type=='cuda' else None
    return {**detailed(matrix),'grid256':detailed(small),'loss':loss_total/max(pixels,1),
            'loss_view':'letterbox' if geometry=='letterbox' else 'global256 diagnostic view',
            'seconds':time.perf_counter()-start,'scenes':len(names),'per_scene':per_scene}


def selection(metrics):
    return .4*(metrics['iou'][1] or 0)+.4*(metrics['iou'][3] or 0)+.2*metrics['miou']


def load_model(path, device='cuda'):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    model=create_model(payload['model'],False,payload['encoder'],payload.get('model_config'))
    model.load_state_dict(payload['state_dict'],strict=True)
    return model.to(device),payload


def train_epoch(model, dataset, optimizer, scaler, weights, batch=2, accumulate=4, limit=0):
    model.train(); device=next(model.parameters()).device
    # Freeze all BN running statistics consistently across all tiny-batch runs.
    for module in model.modules():
        if isinstance(module,nn.modules.batchnorm._BatchNorm): module.eval()
    loader=DataLoader(dataset,batch_size=batch,shuffle=True,num_workers=0,pin_memory=device.type=='cuda',
                      generator=torch.Generator().manual_seed(dataset.seed+dataset.epoch))
    matrix=np.zeros((5,5),np.int64); total=0.; n=0; group=0; skipped=0; steps=0
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    count=min(len(loader),limit) if limit else len(loader)
    for index,(x,y) in enumerate(loader):
        if index>=count: break
        x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            logits=model(x); loss=segmentation_loss(logits,y,weights)
        if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
        size=len(x); scaler.scale(loss*size).backward(); group+=size
        if (index+1)%accumulate==0 or index+1==count:
            scaler.unscale_(optimizer)
            for p in model.parameters():
                if p.grad is not None: p.grad.div_(group)
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            old=scaler.get_scale(); scaler.step(optimizer); scaler.update()
            skipped+=int(scaler.get_scale()<old); steps+=int(scaler.get_scale()>=old)
            optimizer.zero_grad(set_to_none=True); group=0
        total+=float(loss.detach())*size; n+=size
        update(matrix,logits.detach().argmax(1).cpu().numpy(),y.cpu().numpy())
        if (index+1)%100==0: print(f'  batch {index+1}/{count}, loss={total/n:.4f}',flush=True)
    torch.cuda.synchronize()
    return {**detailed(matrix),'loss':total/max(n,1),'seconds':time.perf_counter()-start,'samples':n,
            'optimizer_steps':steps,'amp_skipped_steps':skipped,
            'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,
            'free_mib':torch.cuda.mem_get_info()[0]/2**20}


def verify_preserved():
    manifest=json.loads((OUT/'audit/baseline_manifest.json').read_text())
    entries=manifest.get('files',manifest)
    if isinstance(entries,list):
        entries={x['path']:x for x in entries}
    changed=[]
    for name,record in entries.items():
        if not isinstance(record,dict) or 'sha256' not in record: continue
        path=ROOT/name
        if not path.exists() or sha(path)!=record['sha256']: changed.append(name)
    if changed: raise RuntimeError(f'Protected baseline files changed: {changed[:10]}')
    return {'checked_files':len(entries),'all_unchanged':True}


def audit_training(store, split):
    counts=np.zeros(5,np.int64); reduced=np.zeros(5,np.int64); vanished=ship_scenes=0
    anchors=[]
    for name in split['train']:
        image,target=store.scenes[name]; counts+=np.bincount(target.reshape(-1),minlength=5)
        shrunk=np.asarray(Image.fromarray(target).resize((256,256),Image.Resampling.NEAREST))
        reduced+=np.bincount(shrunk.reshape(-1),minlength=5)
        if (target==3).any():
            ship_scenes+=1; vanished+=int(not (shrunk==3).any())
            if len(anchors)<6:
                y,x=np.argwhere(target==3)[0]; y=max(0,min(int(y)-64,target.shape[0]-128)); x=max(0,min(int(x)-64,target.shape[1]-128))
                crop=Image.fromarray(image[y:y+128,x:x+128]); filtered=crop.filter(ImageFilter.MedianFilter(3))
                crop.save(OUT/f'audit/ship_{len(anchors)}_raw.png'); filtered.save(OUT/f'audit/ship_{len(anchors)}_median3.png')
                mask=target[y:y+128,x:x+128]==3
                raw=np.array(crop).mean(2); fil=np.array(filtered).mean(2)
                anchors.append({'name':name,'raw_ship_mean':float(raw[mask].mean()),'filtered_ship_mean':float(fil[mask].mean()),
                                'raw_other_mean':float(raw[~mask].mean()),'filtered_other_mean':float(fil[~mask].mean())})
    freq=counts/counts.sum(); weights=np.clip(np.sqrt(np.median(freq)/freq),.5,5).astype(np.float32)
    old={}
    for tag in ('U1','U2','D1','D2'):
        payload=torch.load(ROOT/f'saved_models/{tag}_best.pth',map_location='cpu',weights_only=True)
        if payload['training_config']['split'] != split: raise ValueError('Baseline split mismatch')
        old[tag]=detailed(payload['val']['confusion_matrix'])
    # Validate content-group disjointness, including known duplicate triplet.
    groups={}
    for part in ('train','val'):
        for name in split[part]:
            digest=sha(ROOT/'data/train/images'/name)
            if digest in groups and groups[digest]!=part: raise ValueError('Duplicate image crosses split')
            groups[digest]=part
    result={'training_counts':counts.tolist(),'training_frequencies':freq.tolist(),'class_weights':weights.tolist(),
            'global256_training_counts':reduced.tolist(),'train_scenes_with_ships':ship_scenes,
            'scenes_losing_all_ship_pixels_on_resize':vanished,'median3_diagnostic':anchors,
            'filter_policy':'off: median filtering may attenuate tiny bright ships; no validation evidence supports it',
            'baseline_validation_grid256':old,'split_sizes':{k:len(split[k]) for k in ('train','val')},
            'duplicate_groups_disjoint':True,'unique_train_val_image_hashes':len(groups),
            'official_test_opened':False,'mask_mapping':dict(zip(CLASSES,COLORS.tolist())), 'ignore_index':255}
    write_json(OUT/'audit/diagnostics.json',result)
    return weights


def experiment(tag, spec, store, split, baseline, weights, epochs=6, batch=2):
    folder=OUT/'checkpoints'/tag; folder.mkdir(parents=True,exist_ok=True)
    config={**spec,'epochs':epochs,'batch':batch,'accumulate':8//batch,'lr':5e-5,'seed':42,'patience':3,
            'source_sha256':sha(SOURCE),'split_sha256':sha(ROOT/'runs/split.json'),
            'bn_running_stats':'frozen','clip_grad_norm':1.,'size':256,'amp':True,'workers':0}
    if spec.get('aware'):
        config['anchor_seed_policy']='v2: SHA256(42:training_image_name:class); training labels only'
    finished=folder/'result.json'
    if finished.exists():
        result=json.loads(finished.read_text())
        if result['config']!=config: raise ValueError('Existing V2 result configuration differs')
        return result
    seed_all(42); model,source=load_model(SOURCE)
    init={'method':'D2 learned weights retained','encoder_preserved':True}
    if spec.get('initialization'): init=initialize_decoder(model,spec['initialization'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.01,foreach=False)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    history=[]; best=-10.; best_epoch=0; stale=0; last=folder/'last.pt'
    dataset=TrainingSet(store,split['train'],spec['geometry'],spec.get('aware',False))
    class_weights=torch.tensor(weights,device='cuda') if spec.get('weighted') else None
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False)
        if state['config']!=config: raise ValueError('Resume config mismatch')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scaler.load_state_dict(state['scaler'])
        history=state['history']; best=state['best']; best_epoch=state['best_epoch']; stale=state['stale']; init=state['initialization']
        torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state(state['cuda_rng']); random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
    print(f'{tag}: {config}; resume after {len(history)} epochs',flush=True)
    for epoch in range(len(history)+1,epochs+1):
        if stale>=3: break
        dataset.epoch=epoch
        train=train_epoch(model,dataset,optimizer,scaler,class_weights,batch,8//batch)
        val=evaluate(model,store,split['val'],spec['geometry'],class_weights,batch)
        score=selection(val); eligible=val['miou']>=baseline['miou']-.02 and val['accuracy']>=baseline['accuracy']-.03
        # Ranking includes guards; an ineligible checkpoint cannot displace an eligible one.
        rank=score if eligible else score-2
        history.append({'epoch':epoch,'train':train,'val':val,'selection_score':score,'eligible':eligible})
        if rank>best:
            best=rank; best_epoch=epoch; stale=0
            export={k:source[k] for k in ('model','encoder','size','classes','normalization','pretrained','model_config') if k in source}
            export.update(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},experiment=tag,
                          epoch=epoch,val=val,v2_config=config,inference={'geometry':spec['geometry'],'size':256,'stride':256,'overlap':'average logits'},
                          initialization=init,source_checkpoint=str(SOURCE),source_sha256=config['source_sha256'],schema_version=2)
            atomic_save(export,MODELS/f'{tag}_best.pth')
        else: stale+=1
        atomic_save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
                     'history':history,'best':best,'best_epoch':best_epoch,'stale':stale,'config':config,'initialization':init,
                     'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
                     'python_rng':random.getstate(),'numpy_rng':np.random.get_state()},last)
        write_json(folder/'history.json',history)
        print(f'{tag} epoch {epoch}: train {train["seconds"]:.1f}s, val {val["seconds"]:.1f}s, oil={val["iou"][1]:.4f}, ship={val["iou"][3]:.4f}, score={score:.4f}, eligible={eligible}, VRAM={train["peak_allocated_mib"]:.0f}MiB',flush=True)
    chosen=history[best_epoch-1]
    result={'tag':tag,'status':'completed','config':config,'initialization':init,'best_epoch':best_epoch,
            'val':chosen['val'],'selection_score':chosen['selection_score'],'eligible':chosen['eligible'],
            'epochs_completed':len(history),'training_seconds':sum(h['train']['seconds'] for h in history),
            'validation_seconds':sum(h['val']['seconds'] for h in history),'peak_allocated_mib':max(h['train']['peak_allocated_mib'] for h in history),
            'peak_reserved_mib':max(h['train']['peak_reserved_mib'] for h in history),
            'checkpoint':str(MODELS/f'{tag}_best.pth')}
    write_json(finished,result)
    del model,optimizer,scaler; gc.collect(); torch.cuda.empty_cache()
    return result


def export_comparison(results, baseline):
    rows=[{'experiment':'D2 baseline','oil_iou':baseline['iou'][1],'ship_iou':baseline['iou'][3],
           'miou':baseline['miou'],'accuracy':baseline['accuracy'],'score':selection(baseline),
           'eligible':True,'epochs':0,'training_seconds':0,'peak_allocated_mib':None}]
    for r in results:
        rows.append({'experiment':r['tag'],'oil_iou':r['val']['iou'][1],'ship_iou':r['val']['iou'][3],
                     'miou':r['val']['miou'],'accuracy':r['val']['accuracy'],'score':r['selection_score'],
                     'eligible':r['eligible'],'epochs':r['epochs_completed'],'training_seconds':r['training_seconds'],
                     'peak_allocated_mib':r['peak_allocated_mib']})
    with (OUT/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run',action='store_true'); parser.add_argument('--final-test',action='store_true')
    parser.add_argument('--epochs',type=int,default=6); parser.add_argument('--batch',type=int,choices=(1,2),default=2)
    args=parser.parse_args()
    if not 1<=args.epochs<=6: parser.error('Bounded V2 budget: 1..6 epochs per run')
    for directory in ('audit','training_curves','predictions','confusion_matrices','checkpoints'):
        (OUT/directory).mkdir(parents=True,exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    torch.set_num_threads(4); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable: this GPU experiment suite requires CUDA')
    write_json(OUT/'audit/gpu.json',device_info(torch.device('cuda')))
    write_json(OUT/'audit/preservation_before.json',verify_preserved())
    split=json.loads((ROOT/'runs/split.json').read_text()); store=SceneStore('train',split['train']+split['val'],anchor_names=split['train'])
    weights=audit_training(store,split)
    specs=[('V2_R',{'geometry':'global'}),('V2_P',{'geometry':'patch'}),('V2_A',{'geometry':'patch','aware':True}),
           ('V2_B',{'geometry':'global','weighted':True})]
    plan={'max_runs':7,'max_epochs_each':args.epochs,'patience':3,'batch':args.batch,'effective_batch':8,
          'runs':dict(specs),'conditional_runs':{'V2_C':'combine validated patch/sampling and loss; otherwise matched confirmation',
          'V2_INIT_HE':'reset decoder He normal fan_in ReLU; common Xavier-linear head',
          'V2_INIT_XAVIER':'reset decoder Xavier uniform ReLU gain; common Xavier-linear head'},
          'selection':'0.4 oil IoU + 0.4 ship IoU + 0.2 mIoU on full native validation scenes; mIoU >= D2 - .02, accuracy >= D2 - .03; include D2 fallback',
          'initialization_scope':'Never reinitialize encoder. Main runs retain full D2. Paired init controls use common validation-selected recipe.',
          'official_test':'only explicit --final-test after all runs and locked selection; never used for tuning'}
    if (OUT/'plan.json').exists() and json.loads((OUT/'plan.json').read_text())!=plan: raise ValueError('Existing plan differs')
    write_json(OUT/'plan.json',plan)
    # Smoke tests do not export trained checkpoints; each starts from D2.
    if not (OUT/'audit/smoke.json').exists() or 'V2_C' not in json.loads((OUT/'audit/smoke.json').read_text()):
        smoke={}
        for tag,spec in specs+[('V2_C',{'geometry':'patch','aware':True,'weighted':True}),('V2_INIT_HE',{'geometry':'patch','initialization':'he'}),('V2_INIT_XAVIER',{'geometry':'patch','initialization':'xavier'})]:
            seed_all(42); model,payload=load_model(SOURCE)
            init=initialize_decoder(model,spec['initialization']) if spec.get('initialization') else {'method':'D2 preserved'}
            ds=TrainingSet(store,split['train'],spec['geometry'],spec.get('aware',False))
            opt=torch.optim.AdamW(model.parameters(),lr=5e-5,foreach=False); scaler=torch.amp.GradScaler('cuda',init_scale=1024)
            measured=train_epoch(model,ds,opt,scaler,torch.tensor(weights,device='cuda') if spec.get('weighted') else None,args.batch,2,2)
            if not measured['optimizer_steps']: raise RuntimeError('Smoke test did not make an optimizer step')
            smoke[tag]={'measurement':measured,'initialization':init,'cuda_parameters':next(model.parameters()).is_cuda}
            print(f'Smoke {tag}: passed, {measured["peak_allocated_mib"]:.0f} MiB allocated',flush=True)
            del model,opt,scaler; gc.collect(); torch.cuda.empty_cache()
        write_json(OUT/'audit/smoke.json',smoke)
    baseline_path=OUT/'audit/baseline_native_validation.json'
    if baseline_path.exists(): baseline=json.loads(baseline_path.read_text())
    else:
        model,_=load_model(SOURCE); baseline=evaluate(model,store,split['val'],'global',batch=args.batch)
        write_json(baseline_path,baseline); del model; gc.collect(); torch.cuda.empty_cache()
    if not args.run:
        print('Audit and GPU smoke tests complete; use --run for bounded training.',flush=True); return
    results=[]
    for tag,spec in specs:
        results.append(experiment(tag,spec,store,split,baseline,weights,args.epochs,args.batch)); export_comparison(results,baseline)
    # Validate each single-factor comparison before constructing the combination.
    by={r['tag']:r for r in results}
    geometry='patch' if by['V2_P']['eligible'] and by['V2_P']['selection_score']>by['V2_R']['selection_score'] else 'global'
    aware=geometry=='patch' and by['V2_A']['eligible'] and by['V2_A']['selection_score']>by['V2_P']['selection_score']
    if by['V2_A']['eligible'] and by['V2_A']['selection_score']>by['V2_R']['selection_score']:
        geometry='patch'; aware=True
    weighted=by['V2_B']['eligible'] and by['V2_B']['selection_score']>by['V2_R']['selection_score']
    recipe={'geometry':geometry,'aware':aware,'weighted':weighted}
    write_json(OUT/'combination_decision.json',{'recipe':recipe,'source':'validation only','rule':'P vs R geometry; A vs P or R sampling; B vs R loss',
                                               'duplicate_recipe_policy':'If recipe repeats an existing run, C is a deterministic reproducibility check, not a new factor.'})
    for tag,spec in [('V2_C',recipe),('V2_INIT_HE',{**recipe,'initialization':'he'}),('V2_INIT_XAVIER',{**recipe,'initialization':'xavier'})]:
        results.append(experiment(tag,spec,store,split,baseline,weights,args.epochs,args.batch)); export_comparison(results,baseline)
    candidates=[r for r in results if r['eligible'] and r['selection_score']>selection(baseline)]
    winner=max(candidates,key=lambda r:r['selection_score']) if candidates else None
    path=Path(winner['checkpoint']) if winner else SOURCE
    locked={'tag':winner['tag'] if winner else 'D2 baseline','checkpoint':str(path),'sha256':sha(path),
            'geometry':winner['config']['geometry'] if winner else 'global','validation':winner['val'] if winner else baseline,
            'normalization':'imagenet','classes':CLASSES,'size':256,'tile_stride':256,'batch':args.batch,
            'inference_function':'ml.v2_pipeline.predict_scene (use recorded geometry)','no_test_tuning':True}
    if (OUT/'selected_model.json').exists() and json.loads((OUT/'selected_model.json').read_text())!=locked: raise ValueError('Locked selection differs')
    write_json(OUT/'selected_model.json',locked)
    if args.final_test and not (OUT/'final_test.json').exists():
        # Selection is saved before test paths are enumerated.
        del store; gc.collect(); test=SceneStore('test'); names=sorted(test.scenes)
        final={'locked_selection':locked,'test_scenes':len(names),'evaluation_policy':'native target; 256-grid companion; baseline and selected evaluated once after lock'}
        model,_=load_model(SOURCE); final['baseline']=evaluate(model,test,names,'global',batch=args.batch)
        del model; gc.collect(); torch.cuda.empty_cache()
        if path==SOURCE: final['selected']=final['baseline']
        else:
            model,_=load_model(path); final['selected']=evaluate(model,test,names,locked['geometry'],batch=args.batch)
            del model; gc.collect(); torch.cuda.empty_cache()
        write_json(OUT/'final_test.json',final)
    write_json(OUT/'audit/preservation_after.json',verify_preserved())
    print(f'Completed bounded suite; selected {locked["tag"]}. Final test saved: {(OUT/"final_test.json").exists()}',flush=True)


if __name__=='__main__':
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        gc.collect(); torch.cuda.empty_cache()
        print('CUDA out of memory. Last completed epochs are recoverable. Close other GPU apps; resume with the SAME --batch setting. A fresh suite may use --batch 1; never silently mix configurations.',flush=True)
        raise
