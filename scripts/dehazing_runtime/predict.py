import argparse,time,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import load_own,write
from scripts.dehazing_runtime.inference import EagerDehazer,CapturedDehazer

def main():
    p=argparse.ArgumentParser();p.add_argument("--weights",required=True);p.add_argument("--image",required=True);p.add_argument("--output",required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--execution",choices=["eager","captured"],default="eager");p.add_argument("--fp32",action="store_true");a=p.parse_args()
    dest=Path(a.output)
    if dest.exists() or dest.with_suffix(".json").exists():raise FileExistsError("Use a new output prefix")
    ck=load_own(a.weights);arr=np.asarray(Image.open(a.image).convert("RGB")).copy()
    x=torch.from_numpy(arr).permute(2,0,1)[None].to(a.device).float()/255
    if a.execution=="captured":
        runner=CapturedDehazer(ck,x,False if a.fp32 else None);build=runner.build_seconds
    else:runner=EagerDehazer(ck,a.device,False if a.fp32 else None);build=0
    if x.is_cuda:torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.inference_mode():y=runner(x)
    if x.is_cuda:torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    image=(y[0].permute(1,2,0).cpu().numpy()*255).round().clip(0,255).astype("uint8")
    dest.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(image).save(dest)
    write(dest.with_suffix(".json"),{"mode":ck["mode"],"input":"hazy RGB only","shape":list(arr.shape),"device":a.device,
         "execution":a.execution,"build_seconds_excluding_model_loading":build,"forward_seconds":elapsed,
         "weights":a.weights,"execution_policy":"FP32 below 512x512; BF16 at/above; --fp32 overrides",
         "cold_eager_warning":"first eager forward may initialize kernels; use repeated benchmark for steady latency"})
    print(dest)
if __name__=="__main__":main()
