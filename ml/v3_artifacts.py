"""Rebuild V3 figures from saved validation evidence; no training/test inference."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from core import CLASSES, COLORS
from v2_pipeline import SceneStore
from v3_pipeline import ROOT, OUT, READ, decision, score


def figures():
    plt.rcParams.update({'font.size':10,'figure.dpi':120})
    out=OUT/'figures'; out.mkdir(exist_ok=True)
    baseline=READ(OUT/'audit/baseline_validation.json'); selected=READ(OUT/'selected_model.json')
    results=READ(OUT/'training_results.json'); rows=READ(OUT/'calibration/candidates.json')
    fig,axes=plt.subplots(1,4,figsize=(16,4))
    metrics=[('iou','Oil IoU'),('recall','Oil Recall'),('precision','Oil Precision'),('dice','Oil Dice')]
    for ax,(key,title) in zip(axes,metrics):
        values=[baseline[key][1],selected['validation'][key][1]]
        bars=ax.bar(['V2_A','V3 selected'],np.array(values)*100,color=['#58788e','#008c83'])
        ax.set(title=title,ylabel='Validation (%)',ylim=(0,100))
        for b,v in zip(bars,values): ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f'{v:.2%}',ha='center')
    fig.suptitle('Same 150 validation scenes, native pixels — selection evidence')
    fig.tight_layout(); fig.savefig(out/'comparison.png'); plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for result in results:
        history=READ(OUT/f'checkpoints/{result["tag"]}/history.json'); epochs=[h['epoch'] for h in history]
        curves=[([h['train']['loss'] for h in history],'Training objective'),
                ([h['val']['loss'] for h in history],'Native validation CE + Dice'),
                ([h['val']['iou'][1]*100 for h in history],'Validation Oil IoU (%)'),
                ([h['val']['recall'][1]*100 for h in history],'Validation Oil Recall (%)'),
                ([h['val']['precision'][1]*100 for h in history],'Validation Oil Precision (%)'),
                ([h['score'] for h in history],'Primary validation selection score')]
        for ax,(values,title) in zip(axes.flat,curves):
            ax.plot(epochs,values,marker='o',label=result['tag']); ax.set(title=title,xlabel='Completed epoch',xticks=range(1,5)); ax.grid(alpha=.2)
    axes[0,0].legend(); axes[0,0].text(.02,.02,'L uses oil-weighted CE; objective values\nare not directly comparable across losses.',transform=axes[0,0].transAxes,fontsize=8)
    fig.suptitle('Bounded warm-start experiments — no encoder or decoder reset')
    fig.tight_layout(); fig.savefig(out/'training_curves.png'); plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,6))
    groups=[]
    for r in rows:
        group=(r['tag'],r['stride'])
        if group not in groups: groups.append(group)
    for tag,stride in groups:
        values=sorted([r for r in rows if r['tag']==tag and r['stride']==stride and r['oil_threshold'] is not None],key=lambda r:r['oil_threshold'],reverse=True)
        ax.plot([r['metrics']['recall'][1]*100 for r in values],[r['metrics']['precision'][1]*100 for r in values],marker='o',label=f'{tag} / stride {stride}')
    ax.axhline(selected['guardrails']['oil_precision']*100,color='gray',linestyle='--',label='Minimum validation oil precision')
    ax.scatter([baseline['recall'][1]*100],[baseline['precision'][1]*100],c='black',s=80,marker='X',label='V2_A argmax / stride256',zorder=5)
    ax.scatter([selected['validation']['recall'][1]*100],[selected['validation']['precision'][1]*100],c='red',s=150,marker='*',label='Locked choice',zorder=6)
    ax.set(xlabel='Oil recall (%)',ylabel='Oil precision (%)',title='Validation threshold trade-offs — finite grid, not test tuning',xlim=(0,100),ylim=(0,100)); ax.grid(alpha=.2); ax.legend(fontsize=8,loc='lower left')
    fig.tight_layout(); fig.savefig(out/'precision_recall.png'); plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,m,title in zip(axes,[baseline,selected['validation']],['V2_A','Selected V3 policy']):
        matrix=np.array(m['confusion_matrix'],float); matrix=matrix/matrix.sum(1,keepdims=True)*100
        ax.imshow(matrix,vmin=0,vmax=100,cmap='Blues')
        for y in range(5):
            for x in range(5): ax.text(x,y,f'{matrix[y,x]:.1f}%',ha='center',va='center',color='white' if matrix[y,x]>50 else 'black')
        ax.set(xticks=range(5),yticks=range(5),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Prediction',ylabel='True class',title=title)
        ax.tick_params(axis='x',rotation=30)
    fig.suptitle('Row-normalized native validation confusion — oil / look-alike trade-off')
    fig.tight_layout(); fig.savefig(out/'confusion.png'); plt.close(fig)

    errors=[READ(OUT/'audit/oil_errors.json'),READ(OUT/'audit/selected_oil_errors.json')]
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    keys=list(errors[0]['region_size']); x=np.arange(3)
    for j,(e,label) in enumerate(zip(errors,['V2_A','V3 selected'])):
        for ax,key,title in zip(axes,['pixel_recall','region_detection_recall'],['Oil pixel recall by GT component size','Oil region detection (>=10% overlap)']):
            ax.bar(x+(j-.5)*.35,[100*(e['region_size'][k][key] or 0) for k in keys],width=.35,label=label)
            ax.set(xticks=x,xticklabels=['<1,024 px','1,024–16,383 px','>=16,384 px'],ylim=(0,100),ylabel='Validation (%)',title=title)
    axes[0].legend(); fig.tight_layout(); fig.savefig(out/'region_sizes.png'); plt.close(fig)
    comparison_examples(errors,selected)
    overlap_example(errors[0])


def overlap_example(errors):
    """Same checkpoint, same scene, argmax: only tile stride differs."""
    name=max(errors['per_scene'],key=lambda r:r['fn'])['name']
    store=SceneStore('train',names=[name]); image,target=store.scenes[name]
    predictions=[]
    for stride in (256,128):
        with np.load(OUT/f'cache/V2_A_stride{stride}/{name}.npz') as cache: predictions.append(decision(cache))
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for ax,value,title in zip(axes.flat,[image,COLORS[target],COLORS[predictions[0]],COLORS[predictions[1]]],
        [f'Validation {name}', 'Ground truth', 'V2_A stride256, argmax', 'V2_A stride128, argmax']):
        ax.imshow(value); ax.set_title(title); ax.axis('off')
    from v2_pipeline import positions
    for ax,stride in zip(axes[1],(256,128)):
        for x in positions(target.shape[1],stride=stride):
            if x: ax.axvline(x,color='white',alpha=.35,linewidth=.7,linestyle='--')
        for y in positions(target.shape[0],stride=stride):
            if y: ax.axhline(y,color='white',alpha=.35,linewidth=.7,linestyle='--')
    fig.suptitle('Controlled overlap comparison — unchanged V2_A weights; dashed tile starts')
    fig.tight_layout(); fig.savefig(OUT/'figures/overlap_example.png'); plt.close(fig)


def comparison_examples(errors,selected):
    records=errors[0]['per_scene']; choices=[]
    for title,key,pool in [('Missed oil','fn',records),('False oil','fp',records),('Look-alike confusion','look_to_oil',records),
                           ('No-oil scene','fp',[r for r in records if not r['oil_pixels']]),('Small oil regions','small_regions',records)]:
        unused=[r for r in pool if r['name'] not in {n for _,n in choices}]
        if unused: choices.append((title,max(unused,key=lambda r:r[key])['name']))
    store=SceneStore('train',names=list({n for _,n in choices}))
    fig,axes=plt.subplots(len(choices),4,figsize=(13,3.4*len(choices)),squeeze=False)
    for row,(title,name) in enumerate(choices):
        image,target=store.scenes[name]
        with np.load(OUT/f'cache/V2_A_stride256/{name}.npz') as cache: base=decision(cache)
        with np.load(OUT/f'cache/{selected["tag"]}_stride{selected["stride"]}/{name}.npz') as cache: pred=decision(cache,selected['oil_threshold'])
        focus=((target==1)&(base!=1)) if title=='Missed oil' else ((target!=1)&(base==1)) if title in ('False oil','No-oil scene','Look-alike confusion') else target==1
        coords=np.argwhere(focus)
        cy,cx=coords[len(coords)//2] if len(coords) else (target.shape[0]//2,target.shape[1]//2)
        y=int(np.clip(cy-160,0,max(0,target.shape[0]-320))); x=int(np.clip(cx-160,0,max(0,target.shape[1]-320)))
        for ax,value,label in zip(axes[row],[image,COLORS[target],COLORS[base],COLORS[pred]],
            [f'{title}: {name}\nNative crop x={x}, y={y}', 'Ground truth', 'V2_A argmax / stride256',f'{selected["tag"]} / stride{selected["stride"]}\nthreshold={selected["oil_threshold"]}']):
            ax.imshow(value[y:y+320,x:x+320]); ax.axis('off'); ax.set_title(label,fontsize=9)
    fig.legend(handles=[Patch(color=COLORS[c]/255,label=CLASSES[c]) for c in range(5)],loc='lower center',ncol=5)
    fig.suptitle('Matched validation crops — cyan oil, red look-alike; no image resizing in inference')
    fig.tight_layout(rect=(0,.025,1,.97)); fig.savefig(OUT/'figures/matched_examples.png',dpi=130); plt.close(fig)


if __name__=='__main__': figures()
