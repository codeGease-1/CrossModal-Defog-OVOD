"""Development-only image error decomposition; no oracle correction used in inference."""
import argparse,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing_refine.common import *
from scripts.dehazing_runtime.inference import EagerDehazer
from scripts.dehazing.train import edge_loss
def main(cfg):
    out=Path(cfg["output"])/"analysis";out.mkdir(parents=True,exist_ok=True)
    if (out/"COMPLETE.json").exists():return
    dev=data(cfg,"development");allrows=[];summary={}
    for mode in ["rgb","rgb_h","fixed_h","dynamic_h"]:
        ck=load_own(Path(cfg["parent"])/"models"/mode/"best.pth")
        # Public all-RGB inference; clean targets enter diagnostics only.
        runner=EagerDehazer(ck,"cuda",False);rows=[]
        with torch.inference_mode():
            for start in range(0,len(dev.meta),4):
                ids=list(range(start,min(start+4,len(dev.meta))));x,y=dev.full(ids);pred=runner(x).float().clamp(0,1)
                ps,ss,ma=metric_rows(pred,y);err=pred-y
                bias=err.mean((2,3));mse=err.square().mean((1,2,3));bias_energy=bias.square().mean(1)
                gray=(x*x.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1)
                for j,i in enumerate(ids):
                    m=dev.meta[i];e=float(edge_loss(pred[j:j+1],y[j:j+1]))
                    rows.append({"method":mode,"id":m["id"],"subset":m["subset"],"group_id":m["group_id"],
                        "psnr":float(ps[j]),"ssim":float(ss[j]),"mae":float(ma[j]),"mse":float(mse[j]),
                        "bias_r":float(bias[j,0]),"bias_g":float(bias[j,1]),"bias_b":float(bias[j,2]),
                        "global_color_bias_energy":float(bias_energy[j]),"global_color_bias_fraction":float(bias_energy[j]/mse[j].clamp_min(1e-12)),
                        "edge_mae":e,"input_brightness":float(gray[j].mean())})
        allrows+=rows;summary[mode]={}
        for sub in SUBSETS+["all_weighted"]:
            rr=rows if sub=="all_weighted" else [r for r in rows if r["subset"]==sub]
            summary[mode][sub]={key:float(np.mean([r[key] for r in rr])) for key in ["psnr","ssim","mae","mse","global_color_bias_energy","global_color_bias_fraction","edge_mae"]}
        del runner;torch.cuda.empty_cache()
    csv_write(out/"development_error_decomposition.csv",allrows)
    # Paired group wins/losses, not treating every fog version as an independent scene.
    changes={}
    for mode in ["rgb_h","fixed_h","dynamic_h"]:
        result={}
        for sub in SUBSETS:
            by={}
            for method in ["rgb",mode]:
                groups={}
                for r in allrows:
                    if r["method"]==method and r["subset"]==sub:groups.setdefault(r["group_id"],[]).append(r)
                by[method]={g:{k:np.mean([r[k] for r in rr]) for k in ["psnr","edge_mae","global_color_bias_energy"]} for g,rr in groups.items()}
            delta=[by[mode][g]["psnr"]-by["rgb"][g]["psnr"] for g in by["rgb"]]
            result[sub]={"groups":len(delta),"improved_groups":int(sum(x>0 for x in delta)),"worse_groups":int(sum(x<0 for x in delta)),
                "group_mean_psnr_difference":float(np.mean(delta)),
                "group_mean_edge_mae_difference":float(np.mean([by[mode][g]["edge_mae"]-by["rgb"][g]["edge_mae"] for g in by["rgb"]])),
                "group_mean_global_color_bias_energy_difference":float(np.mean([by[mode][g]["global_color_bias_energy"]-by["rgb"][g]["global_color_bias_energy"] for g in by["rgb"]]))}
        changes[mode]=result
    write(out/"summary.json",summary);write(out/"paired_group_error_changes.json",changes)
    write(out/"COMPLETE.json",{"development_pairs":len(dev.meta),"test_evaluated":False,
        "decomposition":"MSE(error)=mean_channel(mean_spatial(error)^2)+remaining spatial variation; target-based diagnostic only, never used for inference correction",
        "content_proxy":"input brightness is an RGB statistic, not land-cover semantics"})
    print("DEVELOPMENT_DIAGNOSIS",changes,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(read(a.config))
