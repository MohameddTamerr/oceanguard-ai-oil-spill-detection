"""Render recorded V2 evidence. Never computes new official-test metrics."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import torch
from PIL import Image
from core import CLASSES, COLORS
from v2_pipeline import ROOT, OUT, SOURCE, SceneStore, load_model, predict_scene, verify_preserved

plt.rcParams.update({'figure.dpi':120,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})


def read(path): return json.loads(Path(path).read_text())


def plot_confusion(metrics,title,destination):
    m=np.array(metrics['confusion_matrix'],float)
    percent=np.divide(m,m.sum(1,keepdims=True),out=np.zeros_like(m),where=m.sum(1,keepdims=True)>0)*100
    fig,ax=plt.subplots(figsize=(8,6)); image=ax.imshow(percent,vmin=0,vmax=100,cmap='Blues')
    ax.set(xticks=range(5),yticks=range(5),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted class',ylabel='True class',title=title)
    plt.setp(ax.get_xticklabels(),rotation=25,ha='right')
    for i in range(5):
        for j in range(5): ax.text(j,i,f'{percent[i,j]:.1f}%',ha='center',va='center',color='white' if percent[i,j]>55 else 'black')
    fig.colorbar(image,ax=ax,label='Share of true class (%)'); fig.tight_layout(); fig.savefig(destination); plt.close(fig)


def plot_history(tag,history):
    epochs=[h['epoch'] for h in history]
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for split,style in [('train','--'),('val','-')]:
        for ax,key,title in [(axes[0,0],'loss','CE + Dice loss'),(axes[0,1],'miou','Mean IoU'),(axes[0,2],'accuracy','Pixel accuracy')]:
            ax.plot(epochs,[h[split][key] for h in history],style,marker='o',label=split); ax.set_title(title)
        for ax,cls,title in [(axes[1,0],1,'Oil IoU'),(axes[1,1],3,'Ship IoU')]:
            ax.plot(epochs,[h[split]['iou'][cls] or 0 for h in history],style,marker='o',label=split); ax.set_title(title)
    axes[1,2].plot(epochs,[h['selection_score'] for h in history],marker='o'); axes[1,2].set_title('Validation selection score')
    for ax in axes.flat:
        ax.set_xlabel('Epoch'); ax.grid(alpha=.2)
    axes[0,0].legend(); fig.suptitle(f'{tag}: training patches/views vs full-scene validation (different populations)')
    fig.tight_layout(); fig.savefig(OUT/f'training_curves/{tag}.png'); plt.close(fig)


def visual_examples(selected):
    # Failure cases selected from validation only; no new official-test inference.
    metrics=selected['validation']; scenes=metrics.get('per_scene',[])
    scenes=[s for s in scenes if s['actual_pixels'][1] or s['actual_pixels'][3]]
    ranked=sorted(scenes,key=lambda s:((s['iou'][1] or 0)+(s['iou'][3] or 0)))
    selected_scenes=[]
    for cls in (1,3):
        pool=[s for s in scenes if s['actual_pixels'][cls]>0]
        if pool:
            worst=min(pool,key=lambda s:s['iou'][cls] or 0)
            if worst not in selected_scenes: selected_scenes.append(worst)
    for item in ranked:
        if len(selected_scenes)>=3: break
        if item not in selected_scenes: selected_scenes.append(item)
    scenes=selected_scenes
    if not scenes: return []
    store=SceneStore('train',[s['name'] for s in scenes]); model,_=load_model(selected['checkpoint'])
    failures=[]
    for index,item in enumerate(scenes):
        name=item['name']; image,target=store.scenes[name]; pred=predict_scene(model,image,selected['geometry'],batch=1)
        color=COLORS[pred]; overlay=(image.astype(float)*.6+color*.4).astype(np.uint8)
        arrays=[image,COLORS[target],color,overlay]
        fig,axes=plt.subplots(2,4,figsize=(15,7))
        for ax,arr,title in zip(axes[0],arrays,['SAR image','Ground truth','Prediction','Overlay']):
            ax.imshow(arr); ax.set_title(title); ax.axis('off')
        cls=3 if (target==3).any() else 1
        # Ground truth selects this display-only zoom AFTER full-scene inference.
        cy,cx=np.argwhere(target==cls)[0]; h,w=target.shape
        top=max(0,min(int(cy)-128,h-256)); left=max(0,min(int(cx)-128,w-256))
        for ax,arr in zip(axes[1],arrays):
            ax.imshow(arr[top:top+256,left:left+256]); ax.set_title('Display zoom: '+CLASSES[cls]); ax.axis('off')
        fig.suptitle(f'Validation failure case: {name} | oil IoU {item["iou"][1]} | ship IoU {item["iou"][3]}')
        fig.legend(handles=[Patch(facecolor=np.array(color)/255,label=name) for name,color in zip(CLASSES,COLORS)],
                   loc='lower center',ncol=5,frameon=False)
        fig.tight_layout(rect=(0,.05,1,.96)); fig.savefig(OUT/f'predictions/validation_failure_{index}.png'); plt.close(fig)
        Image.fromarray(pred).save(OUT/f'predictions/{Path(name).stem}_ids.png')
        failures.append(item)
    del model; torch.cuda.empty_cache()
    return failures


def main():
    torch.set_num_threads(4)
    audit=read(OUT/'audit/diagnostics.json'); baseline=read(OUT/'audit/baseline_native_validation.json')
    results=[read(p) for p in sorted((OUT/'checkpoints').glob('*/result.json'))]
    selected=read(OUT/'selected_model.json') if (OUT/'selected_model.json').exists() else None
    final=read(OUT/'final_test.json') if (OUT/'final_test.json').exists() else None
    fig,ax=plt.subplots(figsize=(9,4)); values=np.array(audit['training_frequencies'])*100
    bars=ax.bar(CLASSES,values,color=['#426580','#1599a8','#b35555','#ab752a','#45845a'])
    ax.set(yscale='log',ylabel='Training pixels (%) — logarithmic scale',title='Rare classes in the fixed 852-scene training partition')
    for bar,value in zip(bars,values): ax.text(bar.get_x()+bar.get_width()/2,value*1.15,f'{value:.3f}%',ha='center')
    ax.set_ylim(.01,150); fig.tight_layout(); fig.savefig(OUT/'audit/class_distribution.png'); plt.close(fig)
    for tag,metrics in audit['baseline_validation_grid256'].items():
        plot_confusion(metrics,f'{tag}: original validation grid, row-normalized',OUT/f'confusion_matrices/{tag}_baseline.png')
    for result in results:
        tag=result['tag']; history=read(OUT/f'checkpoints/{tag}/history.json')
        plot_history(tag,history); plot_confusion(result['val'],f'{tag}: native validation target',OUT/f'confusion_matrices/{tag}.png')
    comparison=pd.read_csv(OUT/'comparison.csv') if (OUT/'comparison.csv').exists() else pd.DataFrame()
    if len(comparison):
        x=np.arange(len(comparison)); fig,ax=plt.subplots(figsize=(12,5))
        ax.bar(x-.2,comparison.oil_iou*100,.4,label='Oil IoU',color='#1599a8'); ax.bar(x+.2,comparison.ship_iou*100,.4,label='Ship IoU',color='#ab752a')
        ax.set(xticks=x,xticklabels=comparison.experiment,ylabel='Native validation IoU (%)',title='All executed ablations; selection also enforces overall-quality guards')
        plt.setp(ax.get_xticklabels(),rotation=25,ha='right'); ax.legend(); ax.grid(axis='y',alpha=.2)
        fig.tight_layout(); fig.savefig(OUT/'validation_comparison.png'); plt.close(fig)
    probe=read(OUT/'audit/initialization_probe.json') if (OUT/'audit/initialization_probe.json').exists() else None
    if probe:
        p=probe['measurements']; x=np.arange(len(p)); fig,axes=plt.subplots(1,2,figsize=(12,4))
        axes[0].bar(list(p),[m['logit_std'] for m in p.values()]); axes[0].set(yscale='log',ylabel='Logit standard deviation (log scale)',title='Initial signal scale: same two training scenes')
        for offset,group in [(-.25,'encoder'),(0,'decoder'),(.25,'head')]:
            axes[1].bar(x+offset,[m['unclipped_gradient_l2'][group] for m in p.values()],.25,label=group)
        axes[1].set(xticks=x,xticklabels=list(p),yscale='log',ylabel='Gradient L2 norm (log scale)',title='Float32 gradients before clipping or optimizer steps'); axes[1].legend()
        fig.tight_layout(); fig.savefig(OUT/'audit/initialization_scales.png'); plt.close(fig)
    failures=visual_examples(selected) if selected else []
    if selected: (OUT/'validation_failure_cases.json').write_text(json.dumps(failures,indent=2))
    # The inference loader reconstructs every exported architecture strictly.
    compatibility={}
    for result in results:
        model,payload=load_model(result['checkpoint'],'cpu')
        compatibility[result['tag']]={'strict_state_dict_load':True,'geometry':payload['inference']['geometry'],'epoch':payload['epoch']}
        del model
    if selected:
        model,payload=load_model(selected['checkpoint'],'cpu')
        deployment={'schema_version':1,'selected_experiment':selected['tag'],
                    'checkpoint_relative_to_project':Path(selected['checkpoint']).relative_to(ROOT).as_posix(),
                    'checkpoint_sha256':selected['sha256'],'model':payload['model'],'encoder':payload['encoder'],
                    'model_config':payload.get('model_config'), 'normalization':'imagenet',
                    'classes':[{'id':i,'name':name,'rgb':COLORS[i].tolist()} for i,name in enumerate(CLASSES)],
                    'inference_geometry':selected['geometry'],'input_size':256,'tile_stride':256,
                    'tile_overlap_reduction':'average logits','mask_output':'lossless uint8 PNG; ids 0..4',
                    'inference_adapter':'ml/v2_infer.py','inference_requires_training':False,
                    'strict_checkpoint_load_passed':True,'torch_tested':str(torch.__version__),
                    'existing_frontend_backend':'unchanged; V2 adapter is supplied separately'}
        (OUT/'deployment.json').write_text(json.dumps(deployment,indent=2))
        del model
    (OUT/'audit/checkpoint_compatibility.json').write_text(json.dumps(compatibility,indent=2))
    preservation=verify_preserved(); (OUT/'audit/preservation_after.json').write_text(json.dumps(preservation,indent=2))
    lines=['# OceanGuard AI V2 improvement report','',
           'All results below are recorded measurements. Original dataset, models, notebook, frontend/backend and baseline result files are preserved.',
           '',f'Preservation check: {preservation["checked_files"]} original files have unchanged SHA-256 hashes.',
           '', '## Diagnosis', '',
           f'Train/validation split: 852/150 scenes from data/train, reused verbatim from D2. Exact image-content duplicate groups are disjoint. The official test contains 110 scenes and is excluded from development.',
           '',f'Ship pixels are {100*audit["training_frequencies"][3]:.4f}% of training pixels; oil is {100*audit["training_frequencies"][1]:.4f}%. Sea accounts for {100*audit["training_frequencies"][0]:.2f}%. High pixel accuracy can therefore hide rare-class failures.',
           '', 'U1/U2/D1 have an entirely empty predicted-ship column on saved validation matrices. Their zero ship IoU means collapse to other classes. D2 recovers some ships, but most ship pixels are classified as sea.',
           '',f'All {audit["train_scenes_with_ships"]} training scenes containing ships retain at least some ship pixels after 256-square resizing ({audit["scenes_losing_all_ship_pixels_on_resize"]} lose all). This is a scene-level diagnostic, not proof that every individual ship survives. Native patches avoid the roughly 12.4-fold pixel-area reduction and square distortion, but introduce a scale/context shift from D2.',
           '', 'RGB labels use the original five-color palette exactly. Unknown training colors fail loudly; the baseline policy for known non-palette test colors is ignore 255. Mask interpolation is nearest neighbor. Ignore pixels are excluded from CE, Dice, focal, and confusion matrices. Letterbox padding uses 255, never sea.',
           '', 'Median-3 filtering was inspected on six training ship crops. It changes tiny bright structures and lacks validation support; it remains disabled. Aspect-preserving letterbox support is implemented and unit-tested, but not trained in this finite budget. No performance claim is made for either.',
           '', '## Controlled training and selection', '',
           'At most seven runs, six epochs each, patience three. D2 best epoch 23 initializes every main run; fresh AdamW lr 5e-5, weight decay .01, AMP, physical batch 2, accumulation 4, effective batch 8, clipping norm 1, workers 0, seed 42, fixed BN running statistics. BN freezing differs from original D2 training but is held constant across all new controls. Training sample selection is deterministic per epoch/index. Last checkpoints contain optimizer, scaler and RNG state for epoch-boundary resume.',
           '', 'R: matched continuation, global square. P: random native patches. A: 40% random / 25% oil / 20% ships / 15% look-alike class-aware patches, using training labels only. B: global square with weighted CE + Dice. C: validation-guided combination (or an explicitly labeled reproducibility check if it repeats a recipe). He/Xavier: paired decoder-reset controls on the same C recipe.',
           '',f'Training-only class weights, sqrt(median frequency / class frequency), clipped [.5,5]: {audit["class_weights"]}. These weights apply to CE; Dice remains an equally weighted five-class term. Focal gamma 2 + Dice is implemented and ignore-gradient tested but was not trained; no outcome is attributed to it.',
           '', 'Every candidate is compared against D2 on the same original-resolution validation masks. Patch inference covers the full scene with deterministic 256 tiles, including edge tiles, averaging overlapping logits. Tile coordinates never depend on labels. Global predictions are restored to native dimensions with nearest neighbor. Loss is separately measured on deterministic global256 views (letterbox if specified), so validation loss is a diagnostic and not the selection criterion.',
           '', 'Selection score = 0.4 oil IoU + 0.4 ship IoU + 0.2 mean IoU. Eligibility requires mean IoU >= common D2 baseline - .02 and accuracy >= baseline - .03. Include D2 as fallback. All candidates use validation only; original published test results are context, not an optimization target. Selection is written to selected_model.json before the single final test comparison.',
           '', '## Weight initialization: He and Xavier', '',
           'Installed-code audit: SMP 0.5 already uses He uniform for a new DeepLab decoder and Xavier uniform for its segmentation head. The original scratch U-Net uses PyTorch Conv2d defaults: kaiming_uniform_ with a=sqrt(5), equivalent to a uniform fan-in bound rather than explicit ReLU-He scaling. See audit/installed_initializers.json. Zero ship IoU alone does not prove an initialization problem.',
           '', 'Main improvement runs preserve every learned D2 weight. They do not reinitialize pretrained features. Paired controls deliberately reset only the DeepLab decoder: He normal with fan_in/ReLU (variance 2/fan_in), versus Xavier uniform with ReLU gain sqrt(2) (variance 4/(fan_in+fan_out)). Both use the same separately seeded Xavier-linear output head (gain 1), zero biases, BN gamma 1/beta 0 and reset decoder BN statistics. Encoder SHA-256 before/after initialization must match. Layer fan counts, empirical standard deviations and expected deviations are recorded. The encoder is then fine-tuned during training; it is preserved by initialization, not frozen forever.',
           '', 'He is a sensible ReLU default; Xavier balances fan-in and fan-out. DeepLab uses depthwise convolutions: PyTorch fan-out can be much larger than fan-in, so Xavier can yield substantially smaller depthwise weights. The controlled measurements matter more than a blanket claim that either method always wins. The pair compares decoder initialization under a short common budget with frozen BN running statistics; it cannot establish universal superiority or compare fairly to a fresh decoder trained longer with different BN/LR settings. A scratch U-Net would usually use He for ReLU blocks and a linear-gain output initializer, but original U1/U2 checkpoints are retained and not reset.',
           '', 'Sources: [PyTorch initialization](https://docs.pytorch.org/docs/stable/nn.init), [He et al.](https://arxiv.org/abs/1502.01852), [Glorot & Bengio](https://proceedings.mlr.press/v9/glorot10a.html), [weighted CE and ignore index](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html), [focal loss](https://arxiv.org/abs/1708.02002).',
           '', '## Validation results (native targets)', '',
           '| Experiment | Epochs | Best epoch | Oil IoU | Ship IoU | Mean IoU | Accuracy | Eligible | Train seconds | Peak allocated MiB |',
           '|---|---:|---:|---:|---:|---:|---:|---|---:|---:|',
           f'| D2 baseline | — | 23 | {baseline["iou"][1]:.2%} | {baseline["iou"][3]:.2%} | {baseline["miou"]:.2%} | {baseline["accuracy"]:.2%} | yes | — | — |']
    for r in results:
        v=r['val']; lines.append(f'| {r["tag"]} | {r["epochs_completed"]} | {r["best_epoch"]} | {v["iou"][1]:.2%} | {v["iou"][3]:.2%} | {v["miou"]:.2%} | {v["accuracy"]:.2%} | {r["eligible"]} | {r["training_seconds"]:.1f} | {r["peak_allocated_mib"]:.1f} |')
    if (OUT/'audit/ship_components.json').exists():
        objects=read(OUT/'audit/ship_components.json')
        lines+=['', '### Small-region retention measurement', '',
                f'At 8-connected annotated-region level, square256 removes {objects["train"]["lost_global256"]}/{objects["train"]["components"]} training ship regions and {objects["val"]["lost_global256"]}/{objects["val"]["components"]} validation regions. Letterbox256 removes {objects["train"]["lost_letterbox256"]} training regions and {objects["val"]["lost_letterbox256"]} validation regions. The median training ship region shrinks from {objects["train"]["native_area_quantiles"][2]:.0f} native pixels to {objects["train"]["surviving_global_area_quantiles"][2]:.0f} pixels among surviving global256 regions. Connected annotated regions are not verified counts of physical ships. See audit/ship_components.json.']
    if probe:
        lines+=['', '### Measured initialization signal and gradients', '',
                'Two fixed training images, global256, float32, eval BN/dropout, no optimizer steps. These are scale diagnostics, not accuracy measurements or evidence that a method must converge better.', '',
                '| Start | Initial CE+Dice | Logit std | Predictive entropy (nats) | Encoder grad L2 | Decoder grad L2 |',
                '|---|---:|---:|---:|---:|---:|']
        for name,m in probe['measurements'].items():
            lines.append(f'| {name} | {m["float32_loss"]:.4f} | {m["logit_std"]:.4f} | {m["mean_predictive_entropy_nats"]:.4f} | {m["unclipped_gradient_l2"]["encoder"]:.3f} | {m["unclipped_gradient_l2"]["decoder"]:.3f} |')
        lines+=['', 'He starts with much larger gradients here; Xavier starts near uniform probabilities. This supports using gradient clipping and preserving the learned D2 path as a control rather than assuming decoder resets improve performance.']
    if (OUT/'audit/sampling.json').exists():
        sampling=read(OUT/'audit/sampling.json')
        lines+=['', '### Exact epoch-one crop exposure', '',
                '| Sampler | Samples containing oil | Samples containing ships | Oil pixel share | Ship pixel share |',
                '|---|---:|---:|---:|---:|']
        for tag,m in sampling.items():
            history_path=OUT/f'checkpoints/{tag}/history.json'
            if history_path.exists() and read(history_path)[0]['train']['actual_pixels']!=m['class_pixels']:
                raise AssertionError(f'{tag}: sampling audit does not match actual training counts')
            lines.append(f'| {tag} | {m["fraction_samples_containing_class"][1]:.2%} | {m["fraction_samples_containing_class"][3]:.2%} | {m["class_frequency"][1]:.3%} | {m["class_frequency"][3]:.3%} |')
        lines+=['', 'These are the exact deterministic 852-sample epoch-one schedules, not estimates. Counts are checked against the actual training confusion-matrix row sums. Global images expose many tiny objects; native crops expose fewer scenes but retain larger objects.']
    lines+=['', 'See comparison.csv, full per-class metrics/precision/recall/frequencies/confusion matrices in checkpoints/*/result.json, and every-epoch history.json. Undefined precision for an unpredicted class is null, not an invented zero.',
            '', '## GPU measurements and estimates', '',f'Actual device test: {read(OUT/"audit/gpu.json")}. Smoke tests include real backward/optimizer steps; peak allocated and reserved are PyTorch allocator measurements, not total board memory. Other processes and CUDA context consume additional memory. Physical batch 2 is measured safe here; batch 1 is supported for a fresh suite with accumulation 8. Resume must keep the original configuration.', '',
            '| Run | Measured train seconds/epoch | Measured validation seconds/epoch | Estimated 25 epochs including validation | Peak reserved MiB |',
            '|---|---:|---:|---:|---:|']
    for r in results:
        n=r['epochs_completed']; train=r['training_seconds']/n; val=r['validation_seconds']/n
        lines.append(f'| {r["tag"]} | {train:.1f} | {val:.1f} | {(train+val)*25/60:.1f} min | {r["peak_reserved_mib"]:.1f} |')
    lines+=['', 'The 25-epoch figures are extrapolations from this laptop run, not 25-epoch measurements. Startup, thermal throttling, other apps and early stopping change elapsed time. No 25-epoch run was launched.', '', '## Locked test comparison', '']
    if final:
        lines+= [f'Locked selection: **{selected["tag"]}**, checkpoint SHA-256 `{selected["sha256"]}`. Test evaluation is saved once and reused when rendering this report.', '',
                 '| Model / native target | Oil IoU | Ship IoU | Mean IoU | Mean Dice | Accuracy |',
                 '|---|---:|---:|---:|---:|---:|']
        for tag in ('baseline','selected'):
            m=final[tag]; lines.append(f'| {tag} | {m["iou"][1]:.2%} | {m["iou"][3]:.2%} | {m["miou"]:.2%} | {m["mean_dice"]:.2%} | {m["accuracy"]:.2%} |')
            plot_confusion(m,f'Final locked test: {tag}, native target',OUT/f'confusion_matrices/final_test_{tag}.png')
        m=final['selected']; b=final['baseline']
        lines+= ['',f'Oil change: {(m["iou"][1]-b["iou"][1])*100:+.2f} percentage points; ship change: {(m["iou"][3]-b["iou"][3])*100:+.2f} points. Aspirational oil >50%: {m["iou"][1]>.5}; ships >40%: {m["iou"][3]>.4}.',
                  '', 'Published original D2 test values (49.34% mean IoU, oil 32.20%, ships 19.39%) were measured on globally resized 256 targets. Native-target numbers above use a different denominator and must be compared against the common native D2 baseline. final_test.json also includes grid256 companions obtained by downsampling restored predictions; those may differ slightly from direct original-grid predictions because of nearest-neighbor round trips.']
        lines+=['', '### Remaining rare-class errors', '',
                '| Model | Oil precision | Oil recall | Ship precision | Ship recall |',
                '|---|---:|---:|---:|---:|']
        for tag in ('baseline','selected'):
            m=final[tag]
            lines.append(f'| {tag} | {m["precision"][1]:.2%} | {m["recall"][1]:.2%} | {m["precision"][3]:.2%} | {m["recall"][3]:.2%} |')
        lines+=['', 'The recall gains come with lower rare-class precision. False positives remain a material limitation, especially for ships; the model is not yet at the requested overlap targets.', '',
                '| Model | True oil → sea | True oil → look-alike | True look-alike → oil | True ship → sea |',
                '|---|---:|---:|---:|---:|']
        for tag in ('baseline','selected'):
            mat=np.array(final[tag]['confusion_matrix'],float); rates=mat/mat.sum(1,keepdims=True)
            lines.append(f'| {tag} | {rates[1,0]:.2%} | {rates[1,2]:.2%} | {rates[2,1]:.2%} | {rates[3,0]:.2%} |')
    else: lines+=['Final test not available; no test performance claim is made.']
    lines+=['', '## Verification', '',
            'Original training/backend suite: 14 passed. V2 suite: 9 passed, including a real CUDA interrupted-versus-uninterrupted resume fixture with exactly equal final weights, changed-configuration rejection, and training-anchor independence from validation caches. Original notebook-support suite: 5 passed, 1 failed because the user-saved original notebook contains RUN_TRAINING=True while its legacy test expects False. That original notebook is preserved byte-for-byte; this failure does not indicate a V2 training failure. The new V2 notebook defaults to False. Logs are in results_v2/audit/. Syntax/import checks pass for the new modules. Notebook execution and visual QA are recorded separately after rendering. One class-aware attempt was invalidated by the anchor-RNG reproducibility audit and archived under results_v2/aborted/V2_A_anchor_rng_v1; it is excluded from selection and was restarted from D2 after the fix. Original R/P ablations did not use anchors and were unaffected.',
            '', '## Failure analysis and deployment', '',
            'Validation failure images include the worst oil-containing scene, the worst ship-containing scene, and an additional low oil+ship IoU case without duplicate examples. Display-only zooms use ground-truth locations after full-scene inference; they do not select training crops or evaluation tiles. Absence of a true class can still produce false positives, so class precision and full confusion matrices must be considered alongside recall. The images and per-scene records are saved under predictions/ and validation_failure_cases.json.', '',
            'Visual review of the saved validation examples: img_0993 has a thin annotated oil region that is predicted as look-alike; img_0470 still misses very small ship annotations amid look-alike regions. These difficult selected cases do not describe average performance. Native patches improve aggregate recall but do not solve every small-object or oil/look-alike ambiguity.', '',
            f'Failure records: {json.dumps(failures)}', '',
            'selected_model.json locks the selected model; deployment.json adds portable checkpoint paths, architecture, the RGB palette and inference settings. v2_infer.py verifies the checksum and honors global-versus-native-tile preprocessing. All exported candidates are strictly reconstructed and loaded without retraining; see audit/checkpoint_compatibility.json. Existing FastAPI/React code remains unchanged. Its original global256 inference route must not be used for a tiled V2 model; use the provided V2 inference adapter when integrating the selected model.', '',
            '## Windows commands', '', 'Run in the project root with the existing CUDA virtual environment:', '', '```powershell',
            '.\\.venv\\Scripts\\python.exe ml\\v2_pipeline.py',
            '.\\.venv\\Scripts\\python.exe ml\\v2_pipeline.py --run --final-test',
            '.\\.venv\\Scripts\\python.exe ml\\v2_artifacts.py',
            '.\\.venv\\Scripts\\python.exe tools\\build_v2_notebook.py',
            '.\\.venv\\Scripts\\python.exe ml\\v2_infer.py data\\train\\images\\img_0001.jpg --out results_v2\\inference_example.png',
            '```', '', 'The second command resumes the same bounded suite, skips completed runs, and reuses the saved final test. It does not launch additional experiments. For a clean new suite, use separately named output directories in a reviewed plan rather than overwriting these artifacts. Training is off by default in the educational notebook.']
    (ROOT/'reports/V2_IMPROVEMENT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Rendered {len(results)} executed runs; final test available={final is not None}; baseline hashes unchanged.')


if __name__=='__main__': main()
