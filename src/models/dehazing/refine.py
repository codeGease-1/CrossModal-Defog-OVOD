"""Frozen RGB restoration plus a small bounded, zero-initialized RGB correction."""
import torch
from torch import nn
from .compact import CompactDehazer
from scripts.dehazing.guide import FrozenGuide
from src.models.haze_density.guided_filter import _mean_filter

class FrozenRGB(nn.Module):
    def __init__(self,parent):
        super().__init__()
        self.body=CompactDehazer(parent["base"],False);self.body.load_state_dict(parent["model"])
        self.body.requires_grad_(False).eval()
    def forward(self,rgb):
        x=rgb.float().contiguous(memory_format=torch.channels_last)
        with torch.no_grad(),torch.autocast(x.device.type,enabled=False):
            return self.body(x).float().clamp(0,1)
    def train(self,mode=True):
        super().train(False);self.body.eval();return self

class FrozenRefiner(nn.Module):
    def __init__(self,parent,mode="rgb",guide_bundle=None,width=24,limit=.1):
        super().__init__()
        if mode not in ["rgb","prior"]:raise ValueError(mode)
        self.mode=mode;self.width=width
        self.base=FrozenRGB(parent)
        self.guide=FrozenGuide(guide_bundle,"dynamic") if mode=="prior" else None
        self.register_buffer("gray_weights",torch.tensor([.299,.587,.114])[None,:,None,None])
        self.register_buffer("limit",torch.tensor(float(limit)))
        self.head=nn.Sequential(nn.Conv2d(7,width,3,padding=1),nn.GELU(),
            nn.Conv2d(width,width,3,padding=2,dilation=2),nn.GELU(),nn.Conv2d(width,3,3,padding=1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def train(self,mode=True):
        super().train(mode);self.base.eval()
        if self.guide is not None:self.guide.eval()
        return self
    def forward(self,rgb,details=False):
        x=rgb.float().contiguous(memory_format=torch.channels_last)
        with torch.no_grad(),torch.autocast(x.device.type,enabled=False):
            base=self.base(x);gray=(x*self.gray_weights).sum(1,keepdim=True)
            if self.guide is None:cue=gray
            else:
                f,_=self.guide.extractor(x);mean=_mean_filter(gray,31)
                context=torch.cat((mean,_mean_filter((gray-mean).abs(),31)),1)
                h,_=self.guide.network(torch.cat((f,context),1));cue=h.float().clamp(0,1)
        features=torch.cat((x,base,cue),1)
        delta=self.limit*torch.tanh(self.head(features).float())
        pred=base+delta
        return (pred,{"base":base,"delta":delta,"cue":cue}) if details else pred

def build_refiner(parent,mode,guide_bundle,width,limit,seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        # Both candidates allocate the identical head under the same RNG state.
        model=FrozenRefiner(parent,mode,guide_bundle,width,limit)
        torch.manual_seed(seed+1701)
        for layer in model.head:
            if isinstance(layer,nn.Conv2d):layer.reset_parameters()
        nn.init.zeros_(model.head[-1].weight);nn.init.zeros_(model.head[-1].bias)
        return model
