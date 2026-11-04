"""Validation-only oil error analysis and reproducible figures."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from core import COLORS, CLASSES
from train import write_json
from v2_pipeline import detailed, update
from v2_object_audit import components8


def morph(binary,radius=3,erode=False):
    """Separable binary morphology; equivalent to square PIL rank filters.

    Avoid sorting 49 values per pixel on every native-resolution scene.
    Edge replication agrees with PIL's MaxFilter/MinFilter border convention.
    """
    padded=np.pad(binary,((radius,radius),(0,0)),mode='edge')
    result=np.ones_like(binary) if erode else np.zeros_like(binary)
    op=np.logical_and if erode else np.logical_or
    for offset in range(2*radius+1): op(result,padded[offset:offset+binary.shape[0]],out=result)
    padded=np.pad(result,((0,0),(radius,radius)),mode='edge')
    result=np.ones_like(binary) if erode else np.zeros_like(binary)
    for offset in range(2*radius+1): op(result,padded[:,offset:offset+binary.shape[1]],out=result)
    return result


def dilate(binary,radius=3): return morph(binary,radius)


def boundary(binary):
    eroded=morph(binary,1,erode=True)
    return binary & ~eroded


def audit(store,names,cache_dir,destination,figure,threshold=None):
    if Path(destination).exists(): return json.loads(Path(destination).read_text())
    from v3_pipeline import decision
    matrix=np.zeros((5,5),np.int64); records=[]
    bins={key:{'regions':0,'detected_regions':0,'actual_pixels':0,'true_positive_pixels':0} for key in ('small (<1024 px)','medium (1024–16383 px)','large (>=16384 px)')}
    bp=br=pn=tn=boundary_oil=boundary_fn=interior_oil=interior_fn=0
    for name in names:
        _,target=store.scenes[name]
        with np.load(Path(cache_dir)/(name+'.npz')) as cached: pred=decision(cached,threshold)
        valid=target!=255; truth=(target==1)&valid; oil=(pred==1)&valid
        m=np.zeros((5,5),np.int64); update(m,pred,target); matrix+=m
        tp=int((truth&oil).sum()); fp=int((~truth&oil).sum()); fn=int((truth&~oil).sum())
        labels,sizes=components8(truth)
        overlaps=np.bincount(labels[oil],minlength=len(sizes)+1)[1:]
        for area,overlap in zip(sizes,overlaps):
            key='small (<1024 px)' if area<1024 else 'medium (1024–16383 px)' if area<16384 else 'large (>=16384 px)'
            b=bins[key]; b['regions']+=1; b['detected_regions']+=int(overlap/area>=.10)
            b['actual_pixels']+=int(area); b['true_positive_pixels']+=int(overlap)
        tb=boundary(truth); pb=boundary(oil)
        bp+=int((pb&dilate(tb)).sum()); br+=int((tb&dilate(pb)).sum()); pn+=int(pb.sum()); tn+=int(tb.sum())
        band=truth&dilate(tb); interior=truth&~band
        boundary_oil+=int(band.sum()); boundary_fn+=int((band&~oil).sum())
        interior_oil+=int(interior.sum()); interior_fn+=int((interior&~oil).sum())
        # Seam bands use the same edge-aligned geometry as the cache.
        from v2_pipeline import positions
        stride=128 if 'stride128' in str(cache_dir) else 256
        seam=np.zeros(target.shape,bool)
        for y in positions(target.shape[0],stride=stride):
            for edge in (y,y+256):
                if 0<edge<target.shape[0]: seam[max(0,edge-3):edge+4]=True
        for x in positions(target.shape[1],stride=stride):
            for edge in (x,x+256):
                if 0<edge<target.shape[1]: seam[:,max(0,edge-3):edge+4]=True
        records.append({'name':name,'oil_pixels':int(truth.sum()),'tp':tp,'fp':fp,'fn':fn,
            'oil_iou':tp/max(1,tp+fp+fn),'look_to_oil':int(m[2,1]),'oil_to_look':int(m[1,2]),
            'small_regions':int((sizes<1024).sum()),
            'seam_oil_pixels':int((truth&seam).sum()),'seam_oil_fn':int((truth&seam&~oil).sum()),
            'nonseam_oil_pixels':int((truth&~seam).sum()),'nonseam_oil_fn':int((truth&~seam&~oil).sum())})
    ratio=lambda n,d: n/d if d else None
    for b in bins.values():
        b['region_detection_recall']=ratio(b['detected_regions'],b['regions'])
        b['pixel_recall']=ratio(b['true_positive_pixels'],b['actual_pixels'])
    no_oil=[r for r in records if not r['oil_pixels']]
    p=ratio(bp,pn); r=ratio(br,tn)
    result={'metrics':detailed(matrix),'oil_to_look_fraction':ratio(int(matrix[1,2]),int(matrix[1].sum())),
        'look_to_oil_fraction':ratio(int(matrix[2,1]),int(matrix[2].sum())),
        'oil_false_positive_sources':{CLASSES[c]:int(matrix[c,1]) for c in (0,2,3,4)},
        'oil_false_negative_destinations':{CLASSES[c]:int(matrix[1,c]) for c in (0,2,3,4)},
        'region_size':bins,'region_definition':'8-connected annotation components, not verified individual spills. Detection: >=10% of component pixels predicted oil. Pixel recall excludes FP; not a size-conditioned IoU.',
        'no_oil':{'scenes':len(no_oil),'scenes_with_any_false_oil':sum(r['fp']>0 for r in no_oil),
                  'false_oil_pixels':sum(r['fp'] for r in no_oil),'records':no_oil},
        'boundary':{'tolerance_pixels':3,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p and r else 0.,
            'oil_boundary_band_fn_rate':ratio(boundary_fn,boundary_oil),'oil_interior_fn_rate':ratio(interior_fn,interior_oil)},
        'seams':{'band_pixels_each_side':3,'oil_fn_rate':ratio(sum(r['seam_oil_fn'] for r in records),sum(r['seam_oil_pixels'] for r in records)),
                 'nonseam_oil_fn_rate':ratio(sum(r['nonseam_oil_fn'] for r in records),sum(r['nonseam_oil_pixels'] for r in records)),
                 'caveat':'Spatially confounded diagnostic; overlap comparison is the controlled inference ablation.'},
        'per_scene':records,'partition':'official validation only','threshold':threshold}
    write_json(destination,result)
    choices=[]
    for label,key,pool in [('Largest missed oil','fn',records),('Largest false oil','fp',records),
                           ('Look-alike false oil','look_to_oil',records),('No-oil scene','fp',no_oil),
                           ('Small-region scene','small_regions',records)]:
        if pool: choices.append((label,max(pool,key=lambda r:r[key])))
    fig,axes=plt.subplots(len(choices),4,figsize=(16,3.3*len(choices)),squeeze=False)
    for row,(label,record) in enumerate(choices):
        name=record['name']; image,target=store.scenes[name]
        with np.load(Path(cache_dir)/(name+'.npz')) as cached: pred=decision(cached,threshold)
        error=np.zeros((*target.shape,3),np.uint8)
        error[(target==1)&(pred==1)]=[0,170,120]
        error[(target==1)&(pred!=1)]=[240,70,70]
        error[(target!=1)&(pred==1)]=[255,195,40]
        for ax,value,title in zip(axes[row],[image,COLORS[target],COLORS[pred],error],
            [f'{label}\n{name}', 'Ground truth', 'Prediction',f'Oil errors: FN {record["fn"]:,}, FP {record["fp"]:,}']):
            ax.imshow(value); ax.set_title(title,fontsize=10); ax.axis('off')
    fig.legend(handles=[Patch(color='#00aa78',label='Correct oil'),Patch(color='#f04646',label='Missed oil (FN)'),Patch(color='#ffc328',label='False oil (FP)')],loc='lower center',ncol=3)
    fig.suptitle('Validation oil failure examples — selected from validation errors, not test',fontsize=15)
    fig.tight_layout(rect=(0,.025,1,.97)); fig.savefig(figure,dpi=120); plt.close(fig)
    return result
