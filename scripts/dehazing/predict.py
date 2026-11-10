import argparse,io,time,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import load_own,write
from scripts.dehazing.guide import FrozenGuide
from src.models.dehazing.compact import CompactDehazer

class Pipeline(torch.nn.Module):
    def __init__(self,checkpoint,device="cuda",amp=None,channels_last=None):
        super().__init__();self.amp=amp;self.channels_last=channels_last;self.cuda_device=device.startswith("cuda")
        self.network=CompactDehazer(checkpoint["base"],checkpoint["guided"])
        self.network.load_state_dict(checkpoint["model"])
        self.guide=FrozenGuide(checkpoint["guide_bundle"],checkpoint["guide_mode"]) if checkpoint["guided"] else None
        self.to(device).eval().requires_grad_(False)
        if channels_last:self.network.to(memory_format=torch.channels_last)
    def forward(self,x):
        if x.ndim!=4 or x.shape[1]!=3 or not x.numel():raise ValueError("Expected nonempty NCHW RGB")
        if not bool(torch.isfinite(x).all() & (x>=0).all() & (x<=1).all()):raise ValueError("Input must be finite display RGB in [0,1]")
        use_amp=(x.shape[-2]*x.shape[-1]>=512*512) if self.amp is None else self.amp
        use_amp=bool(use_amp and self.cuda_device)
        layout=use_amp if self.channels_last is None else self.channels_last
        self.network.to(memory_format=torch.channels_last if layout else torch.contiguous_format)
        if layout:x=x.contiguous(memory_format=torch.channels_last)
        else:x=x.contiguous()
        h=self.guide(x) if self.guide is not None else None
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=use_amp):p=self.network(x,h)
        return p.float().clamp(0,1)
def main():
    p=argparse.ArgumentParser();p.add_argument("--weights",required=True);p.add_argument("--image",required=True);p.add_argument("--output",required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--fp32",action="store_true");a=p.parse_args()
    dest=Path(a.output)
    if dest.exists():raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    ck=load_own(a.weights);pipe=Pipeline(ck,a.device,False if a.fp32 else None,False if a.fp32 else None)
    im=Image.open(a.image).convert("RGB");arr=np.asarray(im).copy()
    x=torch.from_numpy(arr).permute(2,0,1)[None].to(a.device).float()/255
    if a.device.startswith("cuda"):torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.inference_mode():y=pipe(x)
    if a.device.startswith("cuda"):torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    out=(y[0].permute(1,2,0).cpu().numpy()*255).round().clip(0,255).astype("uint8")
    Image.fromarray(out).save(dest)
    write(dest.with_suffix(".json"),{"weights":a.weights,"mode":ck["mode"],"device":a.device,"shape":list(arr.shape),
        "first_forward_seconds_including_initialization":seconds,"input":"hazy RGB only","output":str(dest),"execution_policy":"FP32/contiguous below 512x512; BF16/channels_last at or above; --fp32 overrides"})
if __name__=="__main__":main()
