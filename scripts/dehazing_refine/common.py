import csv,hashlib,json
from pathlib import Path
import numpy as np
import torch
from scripts.dehazing.common import *
from scripts.dehazing_grouped.data import NativePairs,SUBSETS,sources as grouped_sources
from scripts.dehazing_grouped.run import aggregate
from src.models.dehazing.refine import FrozenRGB,build_refiner
def source_hashes():
    result=grouped_sources()
    for p in (ROOT/"scripts/dehazing_refine").glob("*.py"):result[str(p.relative_to(ROOT))]=digest(p)
    return result
def data(cfg,split):
    if split not in ["train","development"]:raise ValueError("This experiment prohibits test evaluation")
    return NativePairs(Path(cfg["parent"]),"cuda",cfg["patch"],split)
def parents(cfg):
    p=Path(cfg["parent"])
    return load_own(p/"models/rgb/best.pth"),load_own(p/"guidance/dynamic/portable.pth")
def baseline(cfg):
    b,_=parents(cfg);return FrozenRGB(b).cuda().to(memory_format=torch.channels_last).eval()
def refiner(cfg,mode,seed=None):
    b,h=parents(cfg)
    return build_refiner(b,mode,h if mode=="prior" else None,cfg["width"],cfg["delta_limit"],cfg["seed"] if seed is None else seed).cuda().to(memory_format=torch.channels_last)
def parameter_digest(module):
    h=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def csv_write(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)
def evaluate(model,dataset,clear=False):
    model.eval();rows=[];indices=list(range(len(dataset.meta)))
    if clear:
        indices=[]
        for sub in SUBSETS:
            seen=set()
            for i,m in enumerate(dataset.meta):
                if m["subset"]==sub and m["group_id"] not in seen:
                    seen.add(m["group_id"]);indices.append(i)
                    if len(seen)==16:break
    with torch.inference_mode(),torch.autocast("cuda",enabled=False):
        for start in range(0,len(indices),4):
            ids=indices[start:start+4];x,y=dataset.full(ids,clear);pred=model(x).float().clamp(0,1)
            ps,ss,ma=metric_rows(pred,y)
            for j,i in enumerate(ids):
                m=dataset.meta[i];rows.append({"id":m["id"],"subset":m["subset"],"group_id":m["group_id"],
                    "psnr":float(ps[j]),"ssim":float(ss[j]),"mae":float(ma[j])})
    return rows
def make_checkpoint(cfg,model,mode,step,score,source):
    return {"format":"frozen_rgb_refiner_v1","mode":mode,"step":step,"development_psnr":score,
        "body_base":model.base.body.base,"body_state":model.base.body.state_dict(),
        "head_state":model.head.state_dict(),"guide_bundle":parents(cfg)[1] if mode=="prior" else None,
        "width":cfg["width"],"delta_limit":cfg["delta_limit"],"config":cfg,"source_sha256":source}
def load_refiner_checkpoint(ck,device="cuda"):
    parent={"base":ck["body_base"],"model":ck["body_state"]}
    model=build_refiner(parent,ck["mode"],ck["guide_bundle"],ck["width"],ck["delta_limit"],ck["config"]["seed"])
    model.head.load_state_dict(ck["head_state"])
    return model.to(device).to(memory_format=torch.channels_last).eval().requires_grad_(False)
