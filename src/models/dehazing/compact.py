"""Small residual encoder-decoder; RGB and frozen-map guidance share the body."""
import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.GELU(),nn.Conv2d(c,c,3,padding=1))
    def forward(self,x):
        return x + .1*self.body(x)

class CompactDehazer(nn.Module):
    def __init__(self, base=24, guided=False):
        super().__init__(); self.base=base; self.guided=guided
        self.stem=nn.Conv2d(4 if guided else 3,base,3,padding=1)
        self.e1=nn.Sequential(Block(base),Block(base))
        self.down1=nn.Conv2d(base,base*2,3,stride=2,padding=1)
        self.e2=nn.Sequential(Block(base*2),Block(base*2))
        self.down2=nn.Conv2d(base*2,base*4,3,stride=2,padding=1)
        self.middle=nn.Sequential(Block(base*4),Block(base*4),Block(base*4),Block(base*4))
        self.up2=nn.Conv2d(base*6,base*2,1)
        self.d2=nn.Sequential(Block(base*2),Block(base*2))
        self.up1=nn.Conv2d(base*3,base,1)
        self.d1=nn.Sequential(Block(base),Block(base))
        self.head=nn.Conv2d(base,3,3,padding=1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self,rgb,guide=None):
        if rgb.ndim!=4 or rgb.shape[1]!=3: raise ValueError("Expected N,3,H,W RGB")
        h,w=rgb.shape[-2:]
        if self.guided:
            if guide is None or guide.shape!=(rgb.shape[0],1,h,w): raise ValueError("A matching predicted guide is required")
            x=torch.cat((rgb,guide.to(rgb.dtype)),1)
        else:
            if guide is not None: raise ValueError("RGB baseline does not consume a guide")
            x=rgb
        ph,pw=(-h)%4,(-w)%4
        x=F.pad(x,(0,pw,0,ph),mode="replicate")
        a=self.e1(self.stem(x)); b=self.e2(self.down1(a)); c=self.middle(self.down2(b))
        b=self.d2(self.up2(torch.cat((F.interpolate(c,size=b.shape[-2:],mode="bilinear",align_corners=False),b),1)))
        a=self.d1(self.up1(torch.cat((F.interpolate(b,size=a.shape[-2:],mode="bilinear",align_corners=False),a),1)))
        return rgb + self.head(a)[...,:h,:w]

def build_model(base, guided, seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        reference=CompactDehazer(base,False)
        if not guided:return reference
        model=CompactDehazer(base,True)
        state=reference.state_dict(); target=model.state_dict()
        for k,v in state.items():
            if k=="stem.weight":
                target[k].zero_(); target[k][:,:3].copy_(v)
            else:target[k].copy_(v)
        model.load_state_dict(target)
        return model
