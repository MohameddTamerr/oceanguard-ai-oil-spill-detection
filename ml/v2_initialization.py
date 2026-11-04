"""Explicit initialization for a NEW scratch U-Net, never a loaded checkpoint.

DeepLab pretrained encoders must use v2_pipeline.initialize_decoder instead.
"""
import torch
from torch import nn
from core import UNet


def initialize_scratch_unet(model, method='he'):
    if type(model) is not UNet:
        raise TypeError('Only a newly constructed scratch core.UNet is supported')
    if method not in ('he','xavier'):
        raise ValueError(method)
    for name,module in model.named_modules():
        if isinstance(module,nn.Conv2d):
            if name=='out':
                nn.init.xavier_uniform_(module.weight,gain=1.)
            elif method=='he':
                nn.init.kaiming_normal_(module.weight,mode='fan_in',nonlinearity='relu')
            else:
                nn.init.xavier_uniform_(module.weight,gain=nn.init.calculate_gain('relu'))
            if module.bias is not None: nn.init.zeros_(module.bias)
        elif isinstance(module,nn.BatchNorm2d):
            nn.init.ones_(module.weight); nn.init.zeros_(module.bias); module.reset_running_stats()
    return model
