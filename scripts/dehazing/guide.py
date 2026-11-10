import torch
from torch import nn
from src.models.haze_density.joint_correction import JointCorrection
from src.models.haze_density.learned_correction import RGBReference,observed_context
from src.models.haze_density.fast_candidates import FastCandidates

class FrozenGuide(nn.Module):
    def __init__(self,bundle,mode):
        super().__init__();self.mode=mode
        if mode=="rgb":self.network=RGBReference(16)
        else:
            self.network=JointCorrection([.9,.05,.05],dynamic=True)
            self.extractor=FastCandidates(bundle["calibration"])
        self.network.load_state_dict(bundle["network"])
        self.register_buffer("fixed_weights",torch.tensor(bundle.get("fixed_weights",[.9,.05,.05]))[None,:,None,None])
        self.eval();self.requires_grad_(False)
    @torch.no_grad()
    def forward(self,rgb):
        if self.mode=="rgb":
            with torch.autocast(rgb.device.type,enabled=False):h,_=self.network(rgb.float())
        else:
            with torch.autocast(rgb.device.type,enabled=False):
                f,_=self.extractor(rgb.float());f=torch.cat((f,observed_context(rgb.float())),1)
                h,extra=self.network(f)
                if self.mode=="fixed":h=(extra["candidates"]*self.fixed_weights).sum(1,keepdim=True)
        return h.float().clamp(0,1)
