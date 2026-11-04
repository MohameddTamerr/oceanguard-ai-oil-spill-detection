"""Dataset, models, loss and metrics for five-class SAR segmentation."""
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset
import torch.nn.functional as F

CLASSES = ['Sea surface', 'Oil spill', 'Look-alike', 'Ships', 'Land']
COLORS = np.array([[0,0,0],[0,255,255],[255,0,0],[153,76,0],[0,153,0]],dtype=np.uint8)
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}

def mask_directory(split):
    split = Path(split)
    available = [split / name for name in ('masks', 'labels') if (split / name).is_dir()]
    if len(available) != 1:
        raise ValueError(f'{split}: expected exactly one masks/ or labels/ folder; found {available}')
    return available[0]

def paired_files(image_dir, mask_dir):
    images = sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    masks = [p for p in Path(mask_dir).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    by_stem = {}
    for p in masks:
        if p.stem.casefold() in by_stem:
            raise ValueError(f'Ambiguous mask stem: {p.stem}')
        by_stem[p.stem.casefold()] = p
    if len({p.stem.casefold() for p in images}) != len(images):
        raise ValueError('Duplicate image stems')
    pairs = []
    for p in images:
        mask = by_stem.get(p.stem.casefold())
        if mask is None:
            raise ValueError(f'Missing mask for {p}')
        pairs.append((p, mask))
    extras = set(by_stem) - {p.stem.casefold() for p in images}
    if extras:
        raise ValueError(f'Orphan masks: {sorted(extras)[:10]}')
    return pairs

def preprocess_image(image, normalization='none'):
    x = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.
    if normalization == 'imagenet':
        x = (x - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
    elif normalization != 'none':
        raise ValueError(f'Unknown normalization: {normalization}')
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

def rgb_to_ids(mask, ignore_unknown=False):
    # P-mode masks carry an RGB palette; true grayscale masks may contain class IDs.
    if mask.mode in ('L', 'I', 'I;16'):
        ids = np.asarray(mask)
        if ids.min() < 0 or ids.max() >= len(CLASSES):
            raise ValueError('Indexed masks must contain class IDs 0..4; no automatic remapping')
        return ids.astype(np.int64)
    a = np.asarray(mask.convert('RGB'))
    packed = (a[...,0].astype(np.uint32) << 16) | (a[...,1].astype(np.uint32) << 8) | a[...,2]
    ids = np.full(a.shape[:2], 255, dtype=np.uint8)
    for index, (red, green, blue) in enumerate(COLORS.astype(np.uint32)):
        ids[packed == ((red << 16) | (green << 8) | blue)] = index
    if np.any(ids == 255) and not ignore_unknown:
        unknown = np.unique(a[ids == 255].reshape(-1,3),axis=0)
        raise ValueError(f'Unknown mask RGB colors: {unknown[:12].tolist()}. Verify dataset mapping!')
    return ids.astype(np.int64)

def colorize(ids):
    return Image.fromarray(COLORS[np.asarray(ids,dtype=np.int64)], 'RGB')

class SARSet(Dataset):
    def __init__(self, image_dir, mask_dir, names, size=256, augment=False, normalization='none', ignore_unknown=False):
        self.images=Path(image_dir); self.masks=Path(mask_dir); self.names=list(names)
        self.size=size; self.augment=augment; self.normalization=normalization
        self.ignore_unknown=ignore_unknown
        self.paths = {im.name: mask for im, mask in paired_files(self.images, self.masks)}
    def __len__(self): return len(self.names)
    def __getitem__(self, index):
        name=self.names[index]
        with Image.open(self.images/name) as source:
            im=source.convert('RGB').resize((self.size,self.size),Image.Resampling.BILINEAR)
        # Matching mask filename by stem, supporting PNG masks and same-name files
        with Image.open(self.paths[name]) as mask:
            # Decode before resize so unknown colors cannot disappear during downsampling.
            ids=rgb_to_ids(mask,self.ignore_unknown)
        ids=np.asarray(Image.fromarray(ids.astype(np.uint8)).resize((self.size,self.size),Image.Resampling.NEAREST),dtype=np.int64)
        x=preprocess_image(im,self.normalization).numpy().transpose(1,2,0)
        if self.augment:
            if random.random()<0.5: x=np.flip(x,1); ids=np.flip(ids,1)
            if random.random()<0.5: x=np.flip(x,0); ids=np.flip(ids,0)
            k=random.randint(0,3); x=np.rot90(x,k); ids=np.rot90(ids,k)
        x=np.ascontiguousarray(x.transpose(2,0,1)); ids=np.ascontiguousarray(ids)
        return torch.from_numpy(x),torch.from_numpy(ids)

class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True),nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True))
    def forward(self,x): return self.net(x)

class UNet(nn.Module):
    def __init__(self,n_classes=5):
        super().__init__(); self.pool=nn.MaxPool2d(2)
        self.e1=Block(3,32);self.e2=Block(32,64);self.e3=Block(64,128);self.e4=Block(128,256)
        self.mid=Block(256,512)
        self.d4=Block(512+256,256);self.d3=Block(256+128,128);self.d2=Block(128+64,64);self.d1=Block(64+32,32)
        self.out=nn.Conv2d(32,n_classes,1)
    def up(self,x,skip,block):
        x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        return block(torch.cat([x,skip],dim=1))
    def forward(self,x):
        a=self.e1(x);b=self.e2(self.pool(a));c=self.e3(self.pool(b));d=self.e4(self.pool(c))
        z=self.mid(self.pool(d));z=self.up(z,d,self.d4);z=self.up(z,c,self.d3)
        z=self.up(z,b,self.d2);z=self.up(z,a,self.d1)
        return self.out(z)

DEEPLAB_CONFIG = {'in_channels': 3, 'classes': 5, 'encoder_depth': 5, 'encoder_output_stride': 16,
                  'decoder_channels': 256, 'decoder_atrous_rates': (12, 24, 36),
                  'decoder_aspp_separable': True, 'decoder_aspp_dropout': .5,
                  'activation': None, 'upsampling': 4, 'aux_params': None}

def create_model(kind,pretrained=False,encoder='resnet34',model_config=None):
    config = dict(model_config or {})
    if kind=='unet':
        if config and config != {'in_channels': 3, 'classes': 5}:
            raise ValueError('This scratch U-Net requires in_channels=3, classes=5')
        return UNet()
    if kind=='deeplab':
        import segmentation_models_pytorch as smp
        if set(config) - set(DEEPLAB_CONFIG):
            raise ValueError(f'Unsupported DeepLab configuration keys: {set(config) - set(DEEPLAB_CONFIG)}')
        return smp.DeepLabV3Plus(encoder_name=encoder,encoder_weights='imagenet' if pretrained else None,**{**DEEPLAB_CONFIG, **config})
    raise ValueError(f'Unknown model: {kind}')

def loss_for(logits,y,mode):
    valid=y!=255
    ce=F.cross_entropy(logits,y,ignore_index=255) if valid.any() else logits.float().sum()*0
    if mode=='ce': return ce
    probs=logits.float().softmax(1)
    onehot=F.one_hot(y.masked_fill(~valid,0),5).permute(0,3,1,2).float()
    probs=probs*valid.unsqueeze(1)
    onehot=onehot*valid.unsqueeze(1)
    intersection=(probs*onehot).sum((0,2,3)); denom=(probs+onehot).sum((0,2,3))
    dice=1-((2*intersection+1)/(denom+1)).mean()
    if mode=='ce_dice': return ce+dice
    raise ValueError(mode)

def confusion_update(matrix, logits, labels):
    pred=logits.argmax(1).reshape(-1).long(); truth=labels.reshape(-1).long()
    valid=truth!=255;pred=pred[valid];truth=truth[valid]
    idx=truth*5+pred
    matrix += torch.bincount(idx,minlength=25).reshape(5,5).to(matrix.device)

def scores(matrix):
    matrix=matrix.cpu();m=matrix.double();tp=m.diag(); actual=m.sum(1); predicted=m.sum(0)
    union=actual+predicted-tp
    iou=torch.where(union>0,tp/union,torch.nan)
    dice=torch.where(actual+predicted>0,2*tp/(actual+predicted),torch.nan)
    return {'miou':float(torch.nanmean(iou)), 'mean_dice':float(torch.nanmean(dice)), 'accuracy':float(tp.sum()/m.sum().clamp(min=1)),
            'iou': [None if torch.isnan(v) else round(float(v),5) for v in iou],
            'dice':[None if torch.isnan(v) else round(float(v),5) for v in dice],
            'confusion_matrix':matrix.tolist()}
