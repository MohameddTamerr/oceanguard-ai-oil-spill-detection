"""Count foreground presence for the exact epoch-one training crop schedule."""
import json
import numpy as np
import torch
from v2_pipeline import ROOT,OUT,SceneStore,TrainingSet


def main():
    torch.set_num_threads(2)
    split=json.loads((ROOT/'runs/split.json').read_text())
    store=SceneStore('train',split['train'],anchor_names=split['train']); result={}
    for tag,geometry,aware in [('V2_R','global',False),('V2_P','patch',False),('V2_A','patch',True)]:
        ds=TrainingSet(store,split['train'],geometry,aware); ds.epoch=1
        counts=np.zeros(5,np.int64); present=np.zeros(5,np.int64)
        for index in range(len(ds)):
            _,y=ds[index]; a=y.numpy(); c=np.bincount(a[a!=255],minlength=5)
            counts+=c; present+=c>0
        result[tag]={'epoch':1,'samples':len(ds),'class_pixels':counts.tolist(),
                     'class_frequency':(counts/counts.sum()).tolist(),
                     'samples_containing_class':present.tolist(),
                     'fraction_samples_containing_class':(present/len(ds)).tolist()}
        history=OUT/f'checkpoints/{tag}/history.json'
        if history.exists():
            original=json.loads(history.read_text())[0]['train']['actual_pixels']
            if original!=counts.tolist(): raise AssertionError(f'{tag} crop audit differs from actual training')
            result[tag]['matches_actual_training_counts']=True
    (OUT/'audit/sampling.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__': main()
