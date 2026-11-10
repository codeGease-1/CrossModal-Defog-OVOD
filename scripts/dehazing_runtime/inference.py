"""Optional exact-arithmetic CUDA graph execution for complete dehazing, including H."""
import copy,time
import torch
from torch import nn
from src.models.haze_density.captured_inference import TrustedCandidates,validate_rgb
from src.models.haze_density.guided_filter import _mean_filter
from scripts.dehazing.predict import Pipeline

class Core(nn.Module):
    def __init__(self,checkpoint,example,amp=None):
        super().__init__()
        self.use_amp=bool((example.shape[-2]*example.shape[-1]>=512*512) if amp is None else amp)
        reference=Pipeline(checkpoint,"cuda",self.use_amp,self.use_amp)
        self.network=reference.network
        self.guide=reference.guide
        self.register_buffer("context_weights",torch.tensor([.299,.587,.114],device=example.device)[None,:,None,None])
        if self.guide is not None and self.guide.mode!="rgb":
            original=self.guide.extractor
            self.extractor=TrustedCandidates(original.calibration).to(example.device)
            self.extractor.load_state_dict(original.state_dict())
        self.eval().requires_grad_(False)
    def forward(self,rgb):
        x=rgb.contiguous(memory_format=torch.channels_last if self.use_amp else torch.contiguous_format)
        h=None
        if self.guide is not None:
            with torch.autocast("cuda",enabled=False):
                if self.guide.mode=="rgb":h,_=self.guide.network(x.float())
                else:
                    f,_=self.extractor(x.float())
                    gray=(x.float()*self.context_weights).sum(1,keepdim=True)
                    mean=_mean_filter(gray,31)
                    context=torch.cat((mean,_mean_filter((gray-mean).abs(),31)),1)
                    f=torch.cat((f,context),1)
                    h,extra=self.guide.network(f)
                    if self.guide.mode=="fixed":h=(extra["candidates"]*self.guide.fixed_weights).sum(1,keepdim=True)
                h=h.float().clamp(0,1)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.use_amp):p=self.network(x,h)
        return p.float().clamp(0,1)

class CapturedDehazer:
    """Single caller, fixed shape/dtype/device; owned output; new sizes need new executors."""
    def __init__(self,checkpoint,example,amp=None):
        validate_rgb(example)
        if example.device.type!="cuda":raise ValueError("CUDA input required")
        self.core=Core(checkpoint,example,amp)
        self.static=example.detach().clone();self.build_start=time.perf_counter()
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(),torch.cuda.stream(stream):
            for _ in range(4):self.core(self.static)
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.no_grad(),torch.cuda.graph(self.graph):self.output=self.core(self.static)
        torch.cuda.synchronize();self.build_seconds=time.perf_counter()-self.build_start
    def __call__(self,rgb):
        validate_rgb(rgb)
        if rgb.shape!=self.static.shape or rgb.dtype!=self.static.dtype or rgb.device!=self.static.device:
            raise ValueError("Captured shape/dtype/device differs; construct a separate executor")
        with torch.no_grad():
            self.static.copy_(rgb);self.graph.replay()
            return self.output.clone()

class EagerDehazer:
    def __init__(self,checkpoint,device="cuda",amp=None):
        self.device=device;self.amp=amp;self.pipe=Pipeline(checkpoint,device,amp,None)
        self.layout=False
    def __call__(self,rgb):
        validate_rgb(rgb)
        use_amp=bool(rgb.device.type=="cuda" and ((rgb.shape[-2]*rgb.shape[-1]>=512*512) if self.amp is None else self.amp))
        if use_amp!=self.layout:
            self.pipe.network.to(memory_format=torch.channels_last if use_amp else torch.contiguous_format);self.layout=use_amp
        x=rgb.contiguous(memory_format=torch.channels_last if use_amp else torch.contiguous_format)
        h=self.pipe.guide(x) if self.pipe.guide is not None else None
        with torch.no_grad(),torch.autocast(rgb.device.type,dtype=torch.bfloat16,enabled=use_amp):
            return self.pipe.network(x,h).float().clamp(0,1)
