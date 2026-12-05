from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from pphd.data import RICE
from pphd.engine.trainer import _metric_batch
from pphd.models import JointThreePriorFusion, PrivilegedTeacher, RGBTeacher, PureRGBStudent

def load_teacher(cls, path, device):
    state=torch.load(path,map_location=device,weights_only=False)
    model=cls(48,(1,1,1,2)).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model

def load_student(path, device):
    state=torch.load(path,map_location=device,weights_only=False)
    model=PureRGBStudent(base_dim=32,depths=(1,1,1,2)).to(device)
    model.load_state_dict(state["student"])
    model.eval()
    return model

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def distribution(values):
    a=torch.cat(values).numpy()
    return {"mean":float(a.mean()),"p10":float(np.percentile(a,10)),"p50":float(np.percentile(a,50)),"p90":float(np.percentile(a,90))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default="/root/gpufree-share/datasets/RICE")
    ap.add_argument("--manifest",default="/root/gpufree-share/datasets/RICE/rice1_split_manifest_seed42.json")
    ap.add_argument("--run-root",default="runs/rice1_zero_tuning")
    ap.add_argument("--allow-sealed-eval",action="store_true")
    ap.add_argument("--output",default="reports/rice1_zero_tuning_2026-12-04.json")
    args=ap.parse_args()
    if not args.allow_sealed_eval: raise SystemExit("refusing sealed-test read without --allow-sealed-eval")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds=RICE(args.root,"test",crop_size=None,augment=False,clear_fraction=0.0,seed=42,split_manifest=args.manifest)
    loader=DataLoader(ds,batch_size=1,shuffle=False,num_workers=8,pin_memory=device.type=="cuda")
    run=Path(args.run_root)
    fusion_state=torch.load(run/"calibration/fusion_calibrated.pt",map_location=device,weights_only=False)
    fusion=JointThreePriorFusion(window_size=15,guided_radius=15,guided_eps=0.01,use_rgb_context=True).to(device)
    fusion.load_state_dict(fusion_state.get("fusion",fusion_state)); fusion.eval()
    metrics={}
    hvals=[]; pvals=[[],[],[]]; wvals=[[],[],[]]
    for kind in ("best","last"):
        tp=load_teacher(PrivilegedTeacher,run/f"teachers/T_priv_v3/checkpoints/T_priv/{kind}.pt",device)
        tr=load_teacher(RGBTeacher,run/f"teachers/T_rgb/checkpoints/T_rgb/{kind}.pt",device)
        students={n:load_student(run/f"students/{n}/checkpoints/{kind}.pt",device) for n in ["S0_baseline","E0_rgb_distill_ctrl","E1_priv_uniform","E2_priv_freq_H"]}
        models={"T_priv_v3":tp,"T_rgb":tr,**students}
        accum={name:[0.0,0.0,0] for name in models}
        with torch.inference_mode():
            for batch in loader:
                x=batch["input"].to(device,non_blocking=True); y=batch["target"].to(device,non_blocking=True)
                h,w=fusion(x,return_weights=True)
                if kind=="best":
                    priors=fusion.fixed_priors(x)
                    hvals.append(h.flatten().cpu())
                    for i in range(3):
                        pvals[i].append(priors[i].flatten().cpu())
                        wvals[i].append(w[:,i:i+1].flatten().cpu())
                pred={"T_priv_v3":tp(x,h),"T_rgb":tr(x)}
                pred.update({name:model(x) for name,model in students.items()})
                for name,z in pred.items():
                    ps,ss=_metric_batch(z,y)
                    accum[name][0]+=float(ps[0]); accum[name][1]+=float(ss[0]); accum[name][2]+=1
        metrics[kind]={name:{"count":v[2],"psnr":v[0]/v[2],"ssim":v[1]/v[2]} for name,v in accum.items()}
    manifest_payload=json.loads(Path(args.manifest).read_text())
    result={
      "dataset":"RICE1","split":"sealed_test","count":len(ds),"device":str(device),
      "manifest":str(args.manifest),"manifest_sha256":manifest_payload["manifest_sha256"],
      "metrics":metrics,"h_stats":distribution(hvals),
      "prior_stats":[distribution(x) for x in pvals],
      "fusion_weight_stats":[distribution(x) for x in wvals],
      "fusion_training_hashes":fusion_state.get("parameter_sha256_before"),
      "fusion_calibrated_hash":fusion_state.get("parameter_sha256_after"),
      "checksums":{
        "fusion_calibrated.pt":sha256_file(run/"calibration/fusion_calibrated.pt"),
        "T_priv_v3_best.pt":sha256_file(run/"teachers/T_priv_v3/checkpoints/T_priv/best.pt"),
        "T_priv_v3_last.pt":sha256_file(run/"teachers/T_priv_v3/checkpoints/T_priv/last.pt"),
        "T_rgb_best.pt":sha256_file(run/"teachers/T_rgb/checkpoints/T_rgb/best.pt"),
        "T_rgb_last.pt":sha256_file(run/"teachers/T_rgb/checkpoints/T_rgb/last.pt"),
      },
    }
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result,indent=2,sort_keys=True))
if __name__=="__main__": main()
