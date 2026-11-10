"""No real-image random split. Entire RSHaze source is training-only this round."""
import hashlib
import numpy as np
import torch
from PIL import Image,ImageDraw
from torch.nn import functional as F

def procedural(seed,size=256):
    rng=np.random.default_rng(seed)
    coarse=rng.uniform(.05,.95,(12,12,3))
    a=np.asarray(Image.fromarray((coarse*255).astype("uint8")).resize((size,size),Image.Resampling.BILINEAR)).astype(np.float32)/255
    a=np.clip(.5*a+.15+rng.normal(0,.025,(size,size,1)),0,1)
    im=Image.fromarray((a*255).astype("uint8"));draw=ImageDraw.Draw(im)
    for _ in range(45):
        x,y=rng.integers(0,size,2);dx,dy=rng.integers(4,max(5,size//8),2)
        col=tuple(int(v) for v in rng.integers(12,244,3))
        draw.rectangle((int(x),int(y),int(x+dx),int(y+dy)),fill=col)
    return np.asarray(im).copy()

def to_tensor(a,device):return torch.as_tensor(np.asarray(a).copy(),device=device).permute(0,3,1,2).float()/255
def srgb_to_linear(x):return torch.where(x<=.04045,x/12.92,((x+.055)/1.055).pow(2.4))
def linear_to_srgb(x):
    x=x.clamp_min(0)
    return torch.where(x<=.0031308,12.92*x,1.055*x.pow(1/2.4)-.055)
def synthesize(clear,generator,domain="linear_srgb",allow_clear=True):
    b,_,h,w=clear.shape;dev=clear.device
    low=torch.rand((b,1,4,4),generator=generator,device=dev)
    field=F.interpolate(low,size=(h,w),mode="bicubic",align_corners=False).clamp(0,1)
    base=torch.rand((b,1,1,1),generator=generator,device=dev)*.65+.15
    amplitude=torch.rand((b,1,1,1),generator=generator,device=dev)*.5
    t=(base+amplitude*(field-.5)).clamp(.08,1)
    uniform=torch.rand((b,1,1,1),generator=generator,device=dev)<.35
    t=torch.where(uniform,base.expand_as(t),t)
    if allow_clear:
        t=torch.where(torch.rand((b,1,1,1),generator=generator,device=dev)<.1,torch.ones_like(t),t)
    air=torch.rand((b,3,1,1),generator=generator,device=dev)*.4+.6
    if domain=="linear_srgb":hazy=linear_to_srgb(srgb_to_linear(clear)*t+air*(1-t))
    elif domain=="display_rgb":hazy=clear*t+air*(1-t)
    else:raise ValueError(domain)
    return hazy.clamp(0,1),1-t

class TrainingPairs:
    def __init__(self,cache,device,patch=128):
        self.clear=np.load(str(cache/"train_clean.npy"),mmap_mode="r")
        self.hazy=np.load(str(cache/"train_hazy.npy"),mmap_mode="r")
        self.device=device;self.patch=patch
    def batch(self,indices,rng,synthetic_fraction=.25):
        xs=[];ys=[]
        for ix in indices:
            y=np.array(self.clear[int(ix)]);x=np.array(self.hazy[int(ix)])
            h,w=y.shape[:2];top=int(rng.integers(0,h-self.patch+1));left=int(rng.integers(0,w-self.patch+1))
            x=x[top:top+self.patch,left:left+self.patch];y=y[top:top+self.patch,left:left+self.patch]
            k=int(rng.integers(0,4));x=np.rot90(x,k);y=np.rot90(y,k)
            if rng.random()<.5:x=x[:,::-1];y=y[:,::-1]
            xs.append(x.copy());ys.append(y.copy())
        return to_tensor(np.stack(xs),self.device),to_tensor(np.stack(ys),self.device)
