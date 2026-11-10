import copy,time
import torch
from src.models.haze_density.captured_inference import validate_rgb,TrustedCandidates
from scripts.dehazing_refine.common import load_refiner_checkpoint
from src.models.dehazing.refine import FrozenRGB
def model_from_checkpoint(ck,device="cuda"):
    if ck.get("format")=="frozen_rgb_refiner_v1":return load_refiner_checkpoint(ck,device)
    if ck.get("guided",False):raise ValueError("Expected RGB baseline or frozen refiner checkpoint")
    return FrozenRGB(ck).to(device).to(memory_format=torch.channels_last).eval().requires_grad_(False)
class Eager:
    def __init__(self,model):self.model=model
    def __call__(self,x):
        validate_rgb(x)
        with torch.no_grad(),torch.autocast(x.device.type,enabled=False):return self.model(x).float().clamp(0,1)
class Captured:
    def __init__(self,model,example):
        validate_rgb(example)
        if not example.is_cuda:raise ValueError("CUDA input required")
        self.model=copy.deepcopy(model).eval().requires_grad_(False)
        guide=getattr(self.model,"guide",None)
        if guide is not None:
            ext=TrustedCandidates(guide.extractor.calibration).to(example.device)
            ext.load_state_dict(guide.extractor.state_dict());guide.extractor=ext
        self.static=example.detach().clone();start=time.perf_counter()
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(),torch.cuda.stream(stream):
            for _ in range(4):self.model(self.static)
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.no_grad(),torch.cuda.graph(self.graph):self.out=self.model(self.static).float().clamp(0,1)
        torch.cuda.synchronize();self.build_seconds=time.perf_counter()-start
    def __call__(self,x):
        validate_rgb(x)
        if x.shape!=self.static.shape or x.dtype!=self.static.dtype or x.device!=self.static.device:raise ValueError("Fixed shape/dtype/device required")
        with torch.no_grad():
            self.static.copy_(x);self.graph.replay();return self.out.clone()
