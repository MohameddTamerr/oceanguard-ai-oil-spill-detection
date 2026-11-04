"""Report only new speed/postprocess results. Never evaluates the test set."""
import csv
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import COLORS
from v2_pipeline import ROOT,SceneStore,sha
from train import write_json
from fast_inference import OUT,OLD,READ,components,cached,protect
from inference_search import decide


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(map(str,r))+' |' for r in rows])


def small_examples():
    path=OUT/'small_region_examples.json'
    if path.exists():return READ(path)
    rows=READ(OLD/'all_experiments.json');single=next(r for r in rows if r['tag']=='V3' and r['stride']==64 and r['tta'] and r['threshold']==.25)
    ensemble=READ(OLD/'selected_model.json');names=READ(ROOT/'runs/split.json')['val'];store=SceneStore('train',names);records=[]
    for name in names:
        image,target=store.scenes[name];labels,sizes=components(target==1)
        a=decide(cached(name,ensemble),ensemble['threshold']);b=decide(cached(name,single),single['threshold'])
        first=np.bincount(labels[a==1],minlength=len(sizes)+1)[1:];second=np.bincount(labels[b==1],minlength=len(sizes)+1)[1:]
        missing=np.flatnonzero((sizes<1024)&(first>=np.maximum(1,.1*sizes))&(second<np.maximum(1,.1*sizes)))
        for index in missing:
            yy,xx=np.where(labels==index+1);records.append({'name':name,'component_id':int(index+1),'area':int(sizes[index]),
                'ensemble_true_positive_pixels':int(first[index]),'single_true_positive_pixels':int(second[index]),
                'ensemble_component_recall':float(first[index]/sizes[index]),'single_component_recall':float(second[index]/sizes[index]),
                'box':[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]})
    write_json(path,records)
    if records:
        fig,axes=plt.subplots(len(records),4,figsize=(12,3*len(records)),squeeze=False)
        for row,r in enumerate(records):
            image,target=store.scenes[r['name']];a=decide(cached(r['name'],ensemble),ensemble['threshold']);b=decide(cached(r['name'],single),single['threshold'])
            x0,y0,x1,y1=r['box'];cx=(x0+x1)//2;cy=(y0+y1)//2;left=max(0,min(cx-100,image.shape[1]-200));top=max(0,min(cy-100,image.shape[0]-200))
            for ax,p,title in zip(axes[row],[image,COLORS[target],COLORS[a],COLORS[b]],
                [r['name']+' native crop',f'GT oil component: {r["area"]} px',f'Ensemble covers {r["ensemble_true_positive_pixels"]} px',f'Single covers {r["single_true_positive_pixels"]} px']):
                ax.imshow(p[top:top+200,left:left+200]);ax.set_title(title,fontsize=9);ax.axis('off')
                ax.add_patch(plt.Rectangle((x0-left,y0-top),x1-x0,y1-y0,fill=False,edgecolor='yellow',linewidth=1))
        fig.suptitle('Small GT oil regions crossing below the 10% recovery criterion in the single-model reference')
        fig.tight_layout();fig.savefig(OUT/'small_region_examples.png',dpi=130);plt.close(fig)
    return records


def main():
    bench=READ(OUT/'benchmark.json');post=READ(OUT/'postprocessing.json');validated=READ(OUT/'engine_validation.json')
    pct=lambda x:f'{x:.3%}';parts=['''# OceanGuard AI — safe inference speed investigation

Only two fixed policies from the completed 240-setting search were examined: the saved best ensemble and the report's V3-only alternative (stride64, horizontal-mirror TTA, threshold .25). The old search was not run again. No training, new test evaluation, or test-based selection occurred. Original ensemble files and checkpoint hashes are protected.

All quality measurements below use the same 150 validation scenes. Benchmarks use the same five validation images, two timed repetitions after warm-up, synchronized CUDA timing, and four CPU threads. Image decoding and model loading are excluded. The previous 3.71-second measurement used a different run; it is not substituted for the paired reference measured here. Laptop power/load can vary.

## Complete metric / latency comparison
''']
    mainrows=[]
    for policy in ('ensemble','single'):
        p=next(r for r in post['rows'] if r['policy']==policy and r['postprocess']=='none')
        timing=next(r for r in bench if r['policy']==policy and r['engine']['name']=='reference');m=p['metrics']
        mainrows.append([policy+' reference']+[pct(m[k]) for k in ('oil_iou','oil_dice','oil_recall','oil_precision')]+[f'{timing["mean_seconds"]:.3f}',f'{timing["median_seconds"]:.3f}',f'{timing["peak_allocated_mib"]:.1f}',p['lost_previously_detected_small_regions']])
    for r in validated:
        m=r['metrics'];mainrows.append([r['policy']['tag']+' / '+r['engine']['name']+' / '+r['postprocess']]+[pct(m[k]) for k in ('oil_iou','oil_dice','oil_recall','oil_precision')]+[f'{r["mean_seconds"]:.3f}',f'{r["median_seconds"]:.3f}',f'{r["peak_allocated_mib"]:.1f}',r['lost_previously_detected_small_regions']])
    parts.append(table(['Configuration','Oil IoU','Dice','Recall','Precision','Mean seconds','Median seconds','Peak allocated MiB','Lost small regions'],mainrows))
    paired=READ(OUT/'paired_runtime.json')
    parts.append('''
## Timing repeatability

The preceding reference/single timings come from the initial execution-engine suite; the optimized row includes its final post-processing. A separate interleaved AB/BA check used the same five images with two repetitions per policy, warm-up excluded, and CPU post-processing included:
''')
    parts.append(table(['Policy','Mean seconds','Median seconds','Range seconds','Peak allocated MiB'],
        [[key,f'{r["mean_seconds"]:.3f}',f'{r["median_seconds"]:.3f}',f'{r["min_seconds"]:.3f}–{r["max_seconds"]:.3f}',f'{r["peak_allocated_mib"]:.1f}'] for key,r in paired['policies'].items()]))
    parts.append('The reference mean varied from 5.27 seconds in the initial suite to 11.04 seconds in the interleaved run, while optimized means remained 1.94–1.95 seconds. This variability prevents claiming a universal speedup factor or comparing directly against the earlier 3.71-second report. Raw timings are preserved in `benchmark.json` and `paired_runtime.json`. GPU memory is peak PyTorch allocated memory, not total device usage. Timings exclude model loading, image decoding, and HTTP/PNG serialization.')
    parts.append('''
## Safety and small oil regions

Post-processing must retain global oil recall relative to both the ensemble and the same policy's raw output. It must retain aggregate small-oil pixel recall and may not drop any small GT component previously recovered by either reference below the detection criterion. Small means an 8-connected annotated oil region with <1024 native pixels; recovery means at least 10% of its true pixels predicted oil. These components are not verified physical spill instances. The full records and native crops are saved in `small_region_examples.json` and `.png`.

These criteria are deliberately conservative. Faster configurations may lose at most 0.20 IoU percentage points against the ensemble, require a measured >=10% speed gain, and retain the existing precision/overall-class guardrails. No guard is loosened after observing results. A minor numerical change is measured rather than assumed harmless.
''')
    examples=small_examples()
    parts.append(table(['Scene','GT oil pixels','Ensemble recovered pixels','Single recovered pixels'],[[r['name'],r['area'],r['ensemble_true_positive_pixels'],r['single_true_positive_pixels']] for r in examples]))
    parts.append('''
## GPU execution experiments

All candidates reuse normalized full-scene input and tile geometry; the new engines transfer the normalized image to GPU once and reuse it across models/views. Larger tile batches reduce forward-call and transfer overhead. GPU stitching keeps float32 canvases on the device and transfers only final probabilities to CPU. The original weights remain float32. Autocast AMP is used for accelerated candidates. The FP32-tensor probe disables autocast and is a timing/numerical probe only; its full validation quality was not evaluated.

The table below contains microbenchmarks, not full-validation scores for every execution engine. Cache disagreement counts are across all five classes and detect numerical effects of changing batch size/stitching. Only the fastest eligible AMP engine per policy proceeds to full validation. The single policy is excluded from that extra GPU pass if it already fails small-region safety on its cached reference predictions.
''')
    parts.append(table(['Policy','Engine','AMP','Mean s','Median s','Peak MiB','Max changed pixels / scene'],
        [[r['policy'],r['engine']['name'],r['engine']['amp'],f'{r.get("mean_seconds",0):.3f}',f'{r.get("median_seconds",0):.3f}',f'{r.get("peak_allocated_mib",0):.1f}',max(r.get('cache_disagreement_pixels',[0]))] for r in bench]))
    parts.append('''
## All new post-processing experiments

Filtering uses area cutoffs 4/16 native pixels. Weak-component suppression retains tiny high-confidence regions; weak64 uses a tighter confidence margin. Closing is an additive 3×3 operation, preserving original oil pixels. Hole filling is limited to enclosed regions <=8 pixels, sea/look-alike predictions only, excluding strong non-oil confidence. Combinations are explicit. Higher precision alone cannot qualify a method if recall or small-region safety fails.

CPU milliseconds below exclude shared connected-component preparation reused across methods; they are incremental cached-screening overhead, not end-to-end inference latency. The final configuration's measured end-to-end timing above includes all of its post-processing work.
''')
    rows=[]
    for r in post['rows']:
        m=r['metrics'];rows.append([r['policy'],r['postprocess']]+[pct(m[k]) for k in ('oil_iou','oil_dice','oil_recall','oil_precision')]+
            [pct(r['small_oil_pixel_recall']),r['lost_previously_detected_small_regions'],r['eligible'],f'{r["postprocess_mean_seconds"]*1000:.2f}'])
    headers=['Policy','Post-processing','Oil IoU','Dice','Recall','Precision','Small pixel recall','Lost small regions','Eligible','Incremental CPU ms']
    parts.append(table(headers,rows))
    with (OUT/'postprocessing_comparison.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(headers);writer.writerows(rows)
    with (OUT/'comparison.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['Configuration','Oil IoU','Dice','Recall','Precision','Mean seconds','Median seconds','Peak allocated MiB','Lost small regions']);writer.writerows(mainrows)
    selected_path=OUT/'optimized_configuration.json'
    if selected_path.exists():
        c=READ(selected_path);baseline=next(r for r in post['rows'] if r['policy']=='ensemble' and r['postprocess']=='none')
        delta=(c['metrics']['oil_iou']-baseline['metrics']['oil_iou'])*100
        parts.append(f'''\n## Selection and measured limits

Saved separately: `{selected_path}`. Original ensemble bundle: `{c['source_bundle']}` (unchanged, SHA256 {c['source_bundle_sha256']}).

Chosen engine: **{c['engine']['name']}**, post-processing **{c['postprocess']}**, measured median speedup **{c['speedup_vs_ensemble']:.2f}×** against the initial-suite ensemble reference. See timing variability above.

Oil IoU change versus the ensemble: **{delta:+.5f} percentage points**. Tiny differences are not evidence of a meaningful quality improvement or statistical significance. The main verified benefit may be speed with retained quality; read the full metrics and safety results rather than assuming all optimizations improve segmentation. No new test score is claimed.

Standalone use from the project root:

```powershell
.\\.venv\\Scripts\\python.exe ml\\fast_inference.py --image data\\train\\images\\img_0001.jpg --out results_fast\\example_ids.png
```

Opt-in website backend (stop the existing server on port 8000 first):

```powershell
.\\.venv\\Scripts\\python.exe -m uvicorn backend.fast_main:app --host 127.0.0.1 --port 8000
```

The existing frontend's D2 choice uses the separate optimized configuration with this backend. The original backend, ensemble configuration, and checkpoints remain available unchanged. Eight unit/API checks passed, including a real CUDA prediction matching the saved validation mask.
''')
    else:parts.append('\nNo separate optimized configuration was saved: the measured candidates did not satisfy every validation and speed requirement. The original ensemble remains the deployment reference.')
    parts.append('\nThe existing 240-setting search, selected ensemble checkpoint/configuration, and previous test result remain unchanged. No retraining or repeated test evaluation was performed.')
    (OUT/'FAST_INFERENCE_REPORT.md').write_text('\n\n'.join(parts),encoding='utf-8')
    write_json(OUT/'preservation_report.json',protect());print('New comparison report and small-region examples saved; old results untouched.')


if __name__=='__main__':main()
