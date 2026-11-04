"""Standalone inference adapter that honors the locked V2 geometry policy."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from v2_pipeline import ROOT, OUT, sha, load_model, predict_scene
from core import COLORS


def predict(image_path, device=None):
    selected=json.loads((OUT/'selected_model.json').read_text())
    checkpoint=Path(selected['checkpoint'])
    if not checkpoint.exists():
        filename=selected['checkpoint'].replace('\\','/').split('/')[-1]
        checkpoint=ROOT/('saved_models' if selected['tag']=='D2 baseline' else 'saved_models_v2')/filename
    if sha(checkpoint)!=selected['sha256']: raise ValueError('Selected checkpoint checksum changed')
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model,_=load_model(checkpoint,device)
    with Image.open(image_path) as im: image=np.array(im.convert('RGB'))
    ids=predict_scene(model,image,selected['geometry'],batch=1)
    return ids,selected


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('image'); parser.add_argument('--out',required=True); parser.add_argument('--device',default=None)
    args=parser.parse_args()
    if Path(args.out).suffix.lower()!='.png': parser.error('Use a .png output to preserve integer class labels losslessly')
    ids,metadata=predict(args.image,args.device)
    destination=Path(args.out); destination.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(ids).save(destination)
    Image.fromarray(COLORS[ids]).save(destination.with_name(destination.stem+'_color.png'))
    print(f'Saved {destination}; model={metadata["tag"]}; geometry={metadata["geometry"]}; shape={ids.shape}')
