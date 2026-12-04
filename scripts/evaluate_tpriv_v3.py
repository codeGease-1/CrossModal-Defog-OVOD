import argparse, hashlib, json, os
from pathlib import Path
import torch, yaml
from torch.utils.data import DataLoader
from pphd.data import SateHaze1k
from pphd.data.satehaze1k import SUBSETS
from pphd.engine.trainer import _metric_batch, _to_device
from pphd.models import JointThreePriorFusion, PrivilegedTeacher, RGBTeacher, GrayTeacher
from pphd.models.blocks import parameter_count

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def state_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def eval_one(model, fusion, loader, device, name, checkpoint):
    model.eval(); fusion.eval()
    totals={}; hvals={}; wvals={}
    with torch.inference_mode():
        for batch in loader:
            rgb,target,_=_to_device(batch,device)
            if name=="T_priv":
                h, w = fusion(rgb, return_weights=True)
                pred=model(rgb,h)
                hvals.setdefault(batch["subset"][0],[]).append(h.flatten().cpu())
                wvals.setdefault(batch["subset"][0],[]).append(w.mean(dim=(0,2,3)).cpu())
            elif name=="T_rgb":
                pred=model(rgb)
            else:
                pred=model(rgb)
            psnr,ssim=_metric_batch(pred,target)
            subset=batch["subset"][0]
            row=totals.setdefault(subset,[0.,0.,0])
            row[0]+=float(psnr[0]); row[1]+=float(ssim[0]); row[2]+=1
    metrics={s:{"count":int(v[2]),"psnr":v[0]/v[2],"ssim":v[1]/v[2]} for s,v in sorted(totals.items())}
    overall={"count":sum(v["count"] for v in metrics.values()),
             "psnr":sum(v["psnr"]*v["count"] for v in metrics.values())/sum(v["count"] for v in metrics.values()),
             "ssim":sum(v["ssim"]*v["count"] for v in metrics.values())/sum(v["count"] for v in metrics.values())}
    out={"metrics":metrics,"overall":overall}
    if name=="T_priv":
        out["H_distribution"]={}
        out["weight_mean"]={}
        for s in sorted(hvals):
            x=torch.cat(hvals[s]); q=torch.quantile(x,torch.tensor([.1,.5,.9]))
            out["H_distribution"][s]={"mean":float(x.mean()),"p10":float(q[0]),"p50":float(q[1]),"p90":float(q[2]),"min":float(x.min()),"max":float(x.max())}
            wm=torch.stack(wvals[s]).mean(0)
            out["weight_mean"][s]={"DCP":float(wm[0]),"contrast":float(wm[1]),"color":float(wm[2])}
    return out

def load_model(name, state, device, cfg):
    depths=tuple(cfg["teachers"]["depths"]); width=cfg["teachers"]["base_dim"]
    if name=="T_priv": model=PrivilegedTeacher(width,depths).to(device); model.load_state_dict(state["model"])
    elif name=="T_rgb": model=RGBTeacher(width,depths).to(device); model.load_state_dict(state["model"])
    else: model=GrayTeacher(width,depths).to(device); model.load_state_dict(state["model"])
    return model

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--output",required=True); a=ap.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text()); device=torch.device("cuda")
    root=os.path.expandvars(cfg["data"]["root"])
    ds=SateHaze1k(root,split="test",subsets="all",crop_size=None,augment=False,clear_fraction=0.,split_manifest=cfg["data"]["split_manifest"])
    counts={s:sum(x[2]==s for x in ds.samples) for s in SUBSETS}; assert counts=={s:45 for s in SUBSETS},counts
    loader=DataLoader(ds,batch_size=1,shuffle=False,num_workers=4,pin_memory=True)
    fusion=JointThreePriorFusion(**cfg["teachers"]["fusion"]).to(device)
    cal=torch.load(cfg["fusion_checkpoint"],map_location=device,weights_only=False); fusion.load_state_dict(cal["fusion"])
    fusion_hash=state_hash(fusion.state_dict())
    reports={}
    paths={
      "T_priv":{"best":"runs/gate1_tpriv_v3/checkpoints/best.pt","last":"runs/gate1_tpriv_v3/checkpoints/last.pt"},
      "T_rgb":{"best":"runs/gate1_teachers/checkpoints/T_rgb/best.pt","last":"runs/gate1_teachers/checkpoints/T_rgb/last.pt"},
      "T_gray":{"best":"runs/gate1_teachers/checkpoints/T_gray/best.pt","last":"runs/gate1_teachers/checkpoints/T_gray/last.pt"}}
    for name,kinds in paths.items():
        reports[name]={}
        for kind,path in kinds.items():
            ck=torch.load(path,map_location="cpu",weights_only=False)
            model=load_model(name,ck,device,cfg)
            reports[name][kind]=eval_one(model,fusion if name=="T_priv" else fusion,loader,device,name,ck)
            reports[name][kind]["checkpoint_path"]=path
            reports[name][kind]["checkpoint_sha256"]=sha256_file(path)
            reports[name][kind]["epoch"]=ck.get("epoch")
    training=json.loads(Path("runs/gate1_tpriv_v3/training_report.json").read_text())
    result={"test_pair_counts":counts,"fusion_checkpoint":cfg["fusion_checkpoint"],
            "fusion_sha256_calibration":cal.get("parameter_sha256_after"),
            "fusion_sha256_loaded":fusion_hash,
            "fusion_hash_unchanged":fusion_hash==cal.get("parameter_sha256_after"),
            "fusion_parameters":parameter_count(fusion),
            "teacher_parameters":parameter_count(PrivilegedTeacher(cfg["teachers"]["base_dim"],tuple(cfg["teachers"]["depths"]))),
            "training":training,"teachers":reports}
    Path(a.output).write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__": main()
