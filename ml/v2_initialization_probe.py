"""Measure initialization signal/gradient scales on two real training scenes.

No optimizer step, checkpoint output, validation selection, or test access.
"""
import json
import math
import numpy as np
import torch
from torch import nn
from core import SARSet, mask_directory
from v2_pipeline import ROOT,OUT,SOURCE,load_model,initialize_decoder,segmentation_loss,seed_all


def main():
    torch.set_num_threads(2)
    split=json.loads((ROOT/'runs/split.json').read_text())
    ds=SARSet(ROOT/'data/train/images',mask_directory(ROOT/'data/train'),split['train'][:2],size=256,normalization='imagenet')
    pairs=[ds[i] for i in range(2)]; x=torch.stack([a for a,b in pairs]).cuda(); y=torch.stack([b for a,b in pairs]).cuda()
    results={}
    for method in ('D2_warm_start','he','xavier'):
        seed_all(42); model,payload=load_model(SOURCE)
        initialization=initialize_decoder(model,method) if method!='D2_warm_start' else {'method':'learned D2 retained'}
        model.eval(); activations={}; handles=[]
        def hook(name):
            def capture(module,args,output):
                value=output.detach().float()
                activations[name]={'std':float(value.std()),'mean':float(value.mean()),
                                   'zero_fraction':float((value==0).float().mean())}
            return capture
        for name,module in model.decoder.named_modules():
            if isinstance(module,nn.Conv2d): handles.append(module.register_forward_hook(hook(name)))
        # Float32 isolates initialization signal scale from AMP rounding effects.
        logits=model(x); loss=segmentation_loss(logits,y); loss.backward()
        norms={}
        for prefix,module in [('encoder',model.encoder),('decoder',model.decoder),('head',model.segmentation_head)]:
            norm=math.sqrt(sum(float(p.grad.detach().float().square().sum()) for p in module.parameters() if p.grad is not None))
            norms[prefix]=norm
        prob=logits.detach().float().softmax(1)
        results[method]={'initialization':initialization,'float32_loss':float(loss.detach()),
                         'logit_std':float(logits.detach().float().std()),
                         'mean_predictive_entropy_nats':float(-(prob*prob.clamp_min(1e-12).log()).sum(1).mean()),
                         'unclipped_gradient_l2':norms,'decoder_convolution_activations':activations}
        for handle in handles: handle.remove()
        del model,logits,loss,prob
        torch.cuda.empty_cache()
    result={'training_images':split['train'][:2],'view':'global256','precision':'float32','BN':'eval; running statistics unchanged',
            'optimizer_steps':0,'purpose':'signal and gradient scale diagnostic, not accuracy or convergence benchmark','measurements':results}
    (OUT/'audit/initialization_probe.json').write_text(json.dumps(result,indent=2))
    print({k:{q:v for q,v in m.items() if q not in ('initialization','decoder_convolution_activations')} for k,m in results.items()})


if __name__=='__main__': main()
