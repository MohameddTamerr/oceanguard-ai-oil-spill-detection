"""Standalone V3 inference. The exported checkpoint includes its inference policy."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from core import COLORS
from v2_pipeline import load_model, sha
from v3_pipeline import ROOT, OUT, READ, predict


def infer(image_path,checkpoint=None,device=None):
    if checkpoint is None:
        selected=READ(OUT/'selected_model.json'); checkpoint=ROOT/selected['checkpoint']
        if sha(checkpoint)!=selected['sha256']: raise RuntimeError('Locked checkpoint hash mismatch')
    model,payload=load_model(checkpoint,device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    policy=payload['inference']
    with Image.open(image_path) as image: rgb=np.array(image.convert('RGB'))
    return predict(model,rgb,policy['stride'],policy.get('oil_threshold'),batch=policy.get('batch',2)),payload


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('image'); parser.add_argument('--checkpoint'); parser.add_argument('--out',required=True); parser.add_argument('--device')
    args=parser.parse_args(); target=Path(args.out)
    if target.suffix.lower()!='.png': parser.error('Output must be .png for lossless class IDs')
    torch.set_num_threads(4)
    ids,metadata=infer(args.image,args.checkpoint,args.device)
    target.parent.mkdir(parents=True,exist_ok=True); Image.fromarray(ids).save(target)
    Image.fromarray(COLORS[ids]).save(target.with_name(target.stem+'_color.png'))
    print(f'Saved {target}; source={metadata["experiment"]}; native shape={ids.shape}; inference={metadata["inference"]}')
