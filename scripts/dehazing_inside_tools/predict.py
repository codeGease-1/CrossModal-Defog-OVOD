import argparse,sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from PIL import Image
from scripts.dehazing_inside.experiment import load_model
from scripts.dehazing.common import load_own,seed_all,digest
from src.models.haze_density.captured_inference import validate_rgb
def main(a):
    target=Path(a.output)
    if target.exists() or target.with_suffix(".json").exists():raise FileExistsError("Choose a new output path")
    seed_all(42);c=load_own(a.weights)
    if c.get("format")!="internal_h_v1":raise ValueError("Expected internal_h_v1 checkpoint")
    m=load_model(c,a.device).requires_grad_(False)
    x=np.array(Image.open(a.image).convert("RGB"),copy=True)
    x=torch.from_numpy(x).permute(2,0,1)[None].to(a.device).float()/255;validate_rgb(x)
    with torch.inference_mode(),torch.autocast(a.device,enabled=False):z=m(x).float().clamp(0,1)
    result=np.rint(z[0].permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
    target.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(result).save(target)
    target.with_suffix(".json").write_text(json.dumps({"format":c["format"],"mode":c["mode"],"seed":c["seed"],"step":c["step"],
        "weights_sha256":digest(a.weights),"input_sha256":digest(a.image),"device":a.device,"precision":"FP32"},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--weights",required=True);p.add_argument("--image",required=True);p.add_argument("--output",required=True);p.add_argument("--device",choices=["cpu","cuda"],default="cuda");main(p.parse_args())
