import argparse,time,sys
from pathlib import Path
import torch,numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import read,write,load_own,seed_all
from scripts.dehazing_refine_tools.runtime import model_from_checkpoint,Eager,Captured
def main():
    p=argparse.ArgumentParser();p.add_argument("--weights",required=True);p.add_argument("--image",required=True);p.add_argument("--output",required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--execution",choices=["eager","captured"],default="eager");a=p.parse_args()
    dest=Path(a.output)
    if dest.exists() or dest.with_suffix(".json").exists():raise FileExistsError("Use a new output name")
    seed_all(42);ck=load_own(a.weights);model=model_from_checkpoint(ck,a.device)
    arr=np.asarray(Image.open(a.image).convert("RGB")).copy();x=torch.tensor(arr,device=a.device).permute(2,0,1)[None].float()/255
    runner=Eager(model) if a.execution=="eager" else Captured(model,x)
    if x.is_cuda:torch.cuda.synchronize()
    t=time.perf_counter();out=runner(x)
    if x.is_cuda:torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    rgb=(out[0].permute(1,2,0).cpu().numpy()*255).round().clip(0,255).astype("uint8")
    dest.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(rgb).save(dest)
    write(dest.with_suffix(".json"),{"format":ck.get("format","baseline"),"mode":ck.get("mode","rgb"),"execution":a.execution,
        "shape":list(arr.shape),"device":a.device,"precision":"FP32","forward_seconds":elapsed,
        "capture_build_seconds":getattr(runner,"build_seconds",0.),"input":"hazy RGB only"})
    print(dest)
if __name__=="__main__":main()
