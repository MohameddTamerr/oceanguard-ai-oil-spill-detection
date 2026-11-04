"""Read recorded inference results, verify deployment, and write comparisons."""
import argparse
import csv
import time
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train import write_json
from core import CLASSES
from v2_pipeline import ROOT,sha,state_sha
from inference_search import OUT,READ,SOURCES,load_bundle,predict,decide,protected


def expected(name,c):
    if c['cache_reused']=='original compact cache':
        from v3_pipeline import decision
        tag='V2_A' if c['v2_weight']==1 else 'V3_L'
        with np.load(ROOT/f'results_v3/cache/{tag}_stride{c["stride"]}/{name}.npz') as cache:return decision(cache,c['threshold'])
    suffix='tta' if c['tta'] else 'base';combined=None
    for tag,weight in [('V2_A',c['v2_weight']),('V3',1-c['v2_weight'])]:
        if not weight:continue
        p=np.load(OUT/f'cache/{tag}_s{c["stride"]}_b2/{name}.{suffix}.npy',mmap_mode='r')
        combined=p*np.float32(weight) if combined is None else combined+p*np.float32(weight)
    return decide(combined,c['threshold'])


def verify():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    models,c=load_bundle();payload=torch.load(ROOT/c['checkpoint'],map_location='cpu',weights_only=True)
    for tag,m in payload['members'].items():
        original=torch.load(SOURCES[tag],map_location='cpu',weights_only=True)
        assert state_sha(m['state_dict'])==state_sha(original['state_dict'])
    names=READ(ROOT/'runs/split.json')['val'][:3]; times=[];disagreements=[]
    torch.cuda.reset_peak_memory_stats()
    for name in names:
        with Image.open(ROOT/'data/train/images'/name) as im:image=np.array(im.convert('RGB'))
        torch.cuda.synchronize();start=time.perf_counter();ids=predict(models,image,c);torch.cuda.synchronize();times.append(time.perf_counter()-start)
        disagreements.append(int(np.count_nonzero(ids!=expected(name,c))))
    if any(disagreements):raise RuntimeError(f'Deployed inference does not reproduce cached decisions: {disagreements}')
    reproduction={}
    for tag,old in [('V2_A','V2_A'),('V3','V3_L')]:
        name=names[0];p=np.load(OUT/f'cache/{tag}_s128_b2/{name}.base.npy',mmap_mode='r')
        with np.load(ROOT/f'results_v3/cache/{old}_stride128/{name}.npz') as prior:
            reproduction[tag]={'max_oil_probability_difference':float(np.max(np.abs(p[1]-prior['oil_probability']))),
                'argmax_disagreement_pixels':int(np.count_nonzero(p.argmax(0)!=prior['argmax']))}
    write_json(OUT/'verification.json',{'strict_bundle_load':True,'source_member_weights_unchanged':True,
        'validation_cache_vs_standalone_disagreements':disagreements,'measured_seconds_per_native_scene':times,
        'mean_seconds':float(np.mean(times)),'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
        'original_cache_reproduction_sample':reproduction,'preservation':protected(),'training_steps':0})
    print('Bundle source weights and cached/standalone CUDA decisions verified.')


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])


def report():
    rows=READ(OUT/'all_experiments.json');selected=READ(OUT/'selected_model.json');p=READ(OUT/'plan.json');percent=lambda x:f'{x:.2%}'
    columns=['tag','stride','tta','v2_weight','threshold','eligible','oil_iou','oil_dice','oil_recall','oil_precision','miou','accuracy','cost_tiles','cache_reused']
    with (OUT/'all_experiments.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in rows:
            record={k:row[k] if k in row else row['metrics'][k] for k in columns}
            if record['threshold'] is None:record['threshold']='argmax'
            writer.writerow(record)
    groups={}
    for r in rows:groups.setdefault((r['tag'],r['stride'],r['tta']),[]).append(r)
    best=[]
    for key,values in groups.items():
        feasible=[r for r in values if r['eligible']]
        winner=max(feasible or values,key=lambda r:r['metrics']['oil_iou']);best.append(winner)
    text=[f'''# OceanGuard AI — inference-only optimization

Selected: **{selected['tag']}**, stride **{selected['stride']}**, TTA **{selected['tta']}**, oil threshold **{selected['threshold']}**, V2_A probability weight **{selected['v2_weight']}**.

Checkpoint bundle: `{ROOT/selected['checkpoint']}`

SHA256: `{selected['sha256']}`

No model training or weight averaging was performed. The bundle stores the unchanged source checkpoint tensor(s) and the selected inference policy. An ensemble requires both members and their probability averaging rule; it is not a newly trained single network.

## Method and selection

Official train/validation split preserved. Full validation uses 150 native scenes. Initial GPU smoke passed; AMP batches contain at most two tiles, with CPU float32 stitching/probability maps. TTA uses the original and horizontal mirror **of each tile**, with the mirrored output inverted. Each view's logits are stitched before softmax, then view probabilities are averaged. There is no resizing, morphology, or component filtering.

Oil thresholds: .10, .15, .20, .25, .30, .35, .40, .45, .50, plus argmax controls. Strides: 128 and 64. Model averages use V2_A weights .25/.50/.75 and complementary V3 weights. Every tested configuration appears in `all_experiments.csv` / `.json`.

Primary selection maximizes exact validation Oil IoU. Oil Dice = 2 × IoU / (1 + IoU), so its ranking is identical. Recall must be at least {percent(p['recall_floor'])}, precision at least {percent(p['precision_floor'])}; the pre-existing mIoU, sea, land and accuracy guards also apply. Ties favor recall, precision, then fewer tile/view/model forwards. These requirements were recorded before tuning. All four metrics need not improve simultaneously; the full trade-offs are shown.

Existing compact caches are reused directly for the original model threshold sweeps. They contain no non-oil probabilities, so full five-class float32 maps were generated once for proper multiclass probability ensembles. All ensemble weights and thresholds reuse these full maps without further GPU prediction. A partial batch-size engineering probe is excluded from selection; the final inference/cache implementation uses batch two consistently.

## All variants, best eligible threshold per variant

An ineligible row is displayed only if a variant has no eligible threshold. The unfiltered CSV contains every threshold, including failures. `argmax` is a distinct decision rule from a .50 oil threshold. Tile-forward counts below are analytical compute proxies for 1250×650 images, not measured latency.
''']
    headers=['Variant','Stride','TTA','Oil threshold','Oil IoU','Dice','Recall','Precision','mIoU','Eligible','Tile forwards']
    values=[]
    for r in best:
        m=r['metrics'];values.append([r['tag'],r['stride'],r['tta'],'argmax' if r['threshold'] is None else r['threshold']]+[percent(m[k]) for k in ('oil_iou','oil_dice','oil_recall','oil_precision','miou')]+[r['eligible'],r['cost_tiles']])
    text.append(table(headers,values))
    text.append(f'\n[All {len(rows)} configurations, including every threshold and failed guardrail]({(OUT/"all_experiments.csv").as_posix()}).')
    single=max((r for r in rows if r['eligible'] and r['v2_weight'] in (0.,1.) and r['cache_reused']=='full probability maps'),key=lambda r:r['metrics']['oil_iou'])
    text.append(f'\nLower-compute validation alternative: {single["tag"]}, stride {single["stride"]}, TTA {single["tta"]}, threshold {single["threshold"]}: Oil IoU {percent(single["metrics"]["oil_iou"])}, Dice {percent(single["metrics"]["oil_dice"])}, Recall {percent(single["metrics"]["oil_recall"])}, Precision {percent(single["metrics"]["oil_precision"])}. It uses {single["cost_tiles"]} tile forwards versus {selected["cost_tiles"]} for the selected ensemble. This alternative was not test-evaluated; this compute proxy is not a measured latency. Small validation gaps are not evidence of statistical significance.')
    baseline2=READ(ROOT/'results_v2/selected_model.json')['validation'];baseline3=READ(ROOT/'results_v3/selected_model.json')['validation']
    text.append('\n## Validation comparison\n')
    text.append(table(['Model','Oil IoU','Dice','Recall','Precision','mIoU'],[
        ['V2_A original']+[percent(baseline2[k][1]) for k in ('iou','dice','recall','precision')]+[percent(baseline2['miou'])],
        ['V3 original']+[percent(baseline3[k][1]) for k in ('iou','dice','recall','precision')]+[percent(baseline3['miou'])],
        ['Selected inference']+[percent(selected['metrics'][k]) for k in ('oil_iou','oil_dice','oil_recall','oil_precision','miou')]]))
    if (OUT/'final_test.json').exists():
        test=READ(OUT/'final_test.json');v2=READ(ROOT/'results_v2/final_test.json')['selected'];v3=READ(ROOT/'results_v3/final_test.json')['selected']
        text.append('''\n## Single post-lock test pass

The official test set was already evaluated during V2/V3 development. It is a reused benchmark holdout, not a fresh untouched dataset. This search used validation only and performed one new final pass after the configuration lock. Previous test results are read from their saved JSON files, without rerunning or retuning them. No settings change after this pass.
''')
        text.append(table(['Model','Oil IoU','Dice','Recall','Precision','mIoU'],[
            ['Published V2_A']+[percent(v2[k][1]) for k in ('iou','dice','recall','precision')]+[percent(v2['miou'])],
            ['Published V3']+[percent(v3[k][1]) for k in ('iou','dice','recall','precision')]+[percent(v3['miou'])],
            ['Locked inference']+[percent(test['selected'][k]) for k in ('oil_iou','oil_dice','oil_recall','oil_precision','miou')]]))
        text.append(f'\nSelection lock UTC: {selected["locked_at_utc"]}. Test start UTC: {test["test_started_at_utc"]}. Test end UTC: {test["test_completed_at_utc"]}.')
    if (OUT/'verification.json').exists():
        v=READ(OUT/'verification.json');text.append(f'\nMeasured synchronized native inference mean: {v["mean_seconds"]:.3f} seconds over three validation scenes; GPU allocation peak {v["peak_allocated_mib"]:.2f} MiB. Includes CPU stitching; laptop load varies. Source tensors, bundle load, and cached versus standalone decisions verified. No training steps.')
    text.append(r'''
## Use the saved configuration

From the project root:

```powershell
.\.venv\Scripts\python.exe ml\inference_search.py --image data\train\images\img_0001.jpg --out results_inference\example_ids.png
```

The exported bundle can also be loaded independently with `--checkpoint saved_models_inference\INFERENCE_SELECTED.pth`; it includes both unchanged networks and the averaging/threshold policy.

Optional website backend (stop the old backend first if port8000 is occupied):

```powershell
$env:INFERENCE_DEVICE = "cuda"
.\.venv\Scripts\python.exe -m uvicorn backend.inference_main:app --host 127.0.0.1 --port 8000
```

Keep the frontend running and select D2. `/api/health` identifies the actual ensemble configuration. The previous backend entry points and checkpoints remain available.

`--run` resumes/reuses this fixed validation search; `--final-test` returns the saved post-lock result once it exists. Do not delete the lock to retune against the reported test result. A new independent geographic/sensor holdout would provide stronger deployment evidence.
''')
    (OUT/'INFERENCE_REPORT.md').write_text('\n\n'.join(text),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(9,6))
    scatter=ax.scatter([r['metrics']['oil_recall']*100 for r in rows],[r['metrics']['oil_iou']*100 for r in rows],
        c=[r['metrics']['oil_precision']*100 for r in rows],cmap='viridis',alpha=.55,s=20)
    ax.scatter([selected['metrics']['oil_recall']*100],[selected['metrics']['oil_iou']*100],marker='*',s=200,color='red',label='Locked validation choice')
    ax.axvline(p['recall_floor']*100,color='gray',linestyle='--',label='Recall floor')
    ax.set(xlabel='Validation Oil Recall (%)',ylabel='Validation Oil IoU (%)',title='All inference settings — validation only',xlim=(0,100),ylim=(0,100));ax.legend();fig.colorbar(scatter,ax=ax,label='Oil Precision (%)')
    fig.tight_layout();fig.savefig(OUT/'validation_tradeoffs.png',dpi=140);plt.close(fig)
    print(f'Wrote comparison for {len(rows)} configurations, {len(best)} variants.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    if args.verify:verify()
    else:report()
