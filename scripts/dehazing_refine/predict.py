import argparse,time,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing_refine.common import load_own,load_refiner_checkpoint,write,seed_all
from src.models.haze_density.captured_inference import validate_rgb
def main():
    p=argparse.ArgumentParser();p.add_argument("--weights",required=True);p.add_argument("--image",required=True);p.add_argument("--output",required=True);p.add_argument("--device",default="cuda");a=p.parse_args()
    dest=Path(a.output)
    if dest.exists() or dest.with_suffix(".json").exists():raise FileExistsError("Use a new output name")
    seed_all(42);ck=load_own(a.weights);model=load_refiner_checkpoint(ck,a.device)
    image=np.asarray(Image.open(a.image).convert("RGB")).copy()
    x=torch.from_numpy(image).to(a.device).permute(2,0,1)[None].float()/255;validate_rgb(x)
    if x.is_cuda:torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.inference_mode(),torch.autocast(x.device.type,enabled=False):out=model(x).float().clamp(0,1)
    if x.is_cuda:torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    data=(out[0].permute(1,2,0).cpu().numpy()*255).round().clip(0,255).astype("uint8")
    dest.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(data).save(dest)
    write(dest.with_suffix(".json"),{"format":ck["format"],"mode":ck["mode"],"input":"hazy RGB only","shape":list(image.shape),
        "device":a.device,"precision":"FP32","first_forward_seconds_excluding_model_load":elapsed,"test_evaluation":False})
    print(dest)
if __name__=="__main__":main()
