import argparse,hashlib,json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing_refine.common import *
from scripts.dehazing.train import edge_loss
def setup(cfg):
    out=Path(cfg["output"]);out.mkdir(parents=True,exist_ok=True);path=out/"protocol.json"
    parent=Path(cfg["parent"])
    lineage={"parent_protocol":digest(parent/"protocol.json"),"split_manifest":digest(parent/"split_manifest.json"),
        "frozen_rgb_checkpoint":digest(parent/"models/rgb/best.pth"),"frozen_dynamic_guide":digest(parent/"guidance/dynamic/portable.pth")}
    if path.exists():
        p=read(path);assert p["config"]==cfg and p["lineage"]==lineage and p["source_sha256"]==source_hashes();return p
    p={"config":cfg,"source_sha256":source_hashes(),"lineage":lineage,"test_policy":"NO test predictions, scores, selection or oracle inputs in this run.",
       "data":"Reuse parent train/development content groups. Raw cache filenames train/test refer to original storage split, not the new partition.",
       "model":"Frozen parent RGB body; optional frozen three-prior dynamic H estimator; only 7395-parameter bounded zero-initialized RGB correction trained.",
       "control":"Both heads receive RGB, baseline restoration and one cue. RGB-only cue is deterministic grayscale; prior cue is predicted H. Same instantiated/active parameter count; H pretraining and inference overhead reported separately.",
       "selection":"Development group/subset macro PSNR; include zero-correction step0; clear condition and all subgroups reported. No claim of independent confirmation."}
    write(path,p)
    for name in p["source_sha256"]:
        dest=out/"source_snapshot"/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    return p
def train(cfg,mode,p):
    out=Path(cfg["output"]);dest=out/"models"/mode;dest.mkdir(parents=True,exist_ok=True)
    if (dest/"COMPLETE.json").exists():return
    seed_all(cfg["seed"]);model=refiner(cfg,mode);train=data(cfg,"train");dev=data(cfg,"development")
    frozen={"rgb":parameter_digest(model.base),"guide":None if model.guide is None else parameter_digest(model.guide)}
    opt=torch.optim.AdamW(model.head.parameters(),lr=cfg["lr"],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["steps"],eta_min=1e-6)
    rng=np.random.default_rng(cfg["seed"]+1501);first=0;stream=hashlib.sha256(b"").hexdigest();history=[];elapsed_base=0.
    if (dest/"latest.pth").exists():
        c=load_own(dest/"latest.pth");assert c["source_sha256"]==p["source_sha256"] and c["config"]==cfg
        model.head.load_state_dict(c["head_state"]);opt.load_state_dict(c["optimizer"]);sched.load_state_dict(c["scheduler"])
        rng.bit_generator.state=c["data_rng"];restore_rng(c["rng"]);first=c["step"];stream=c["stream_digest"];best=c["best"];history=read(dest/"history.json");elapsed_base=c["elapsed_seconds"]
    else:
        vals=evaluate(model,dev);best=aggregate(vals)["subset_macro"]["group_psnr"]
        ck=make_checkpoint(cfg,model,mode,0,best,p["source_sha256"]);save_checkpoint(dest/"best.pth",ck)
        csv_write(dest/"selected_development.csv",vals);write(dest/"selected_summary.json",aggregate(vals))
        history=[{"step":0,"development_group_macro_psnr":best,"initial_zero_correction":True,"elapsed_seconds":0.}]
    start=time.monotonic();losses=[]
    for step in range(first+1,cfg["steps"]+1):
        ids=train.indices(rng,cfg["batch_size"],step);x,y,info=train.batch_indices(ids,rng,cfg["clear_fraction"])
        stream=hashlib.sha256((stream+json.dumps(info,separators=(",",":"))).encode()).hexdigest()
        model.train();opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred,extra=model(x,True)
            loss=charbonnier(pred,y)+cfg["edge_weight"]*edge_loss(pred.float(),y)+cfg["delta_penalty"]*extra["delta"].abs().mean()
        if not bool(torch.isfinite(loss)):raise FloatingPointError("Nonfinite loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(model.head.parameters(),1.);opt.step();sched.step();losses.append(float(loss))
        if step%cfg["eval_every"]==0 or step==cfg["steps"]:
            vals=evaluate(model,dev);score=aggregate(vals)["subset_macro"]["group_psnr"]
            clear=evaluate(model,dev,True);clear_mae=aggregate(clear)["subset_macro"]["group_mae"]
            elapsed=elapsed_base+time.monotonic()-start
            row={"step":step,"loss_mean":float(np.mean(losses)),"development_group_macro_psnr":score,
                "development_clear_group_macro_mae":clear_mae,"elapsed_seconds":elapsed};history.append(row);losses=[]
            print("REFINEMENT",mode,row,flush=True)
            ck=make_checkpoint(cfg,model,mode,step,score,p["source_sha256"])
            if score>best:
                best=score;save_checkpoint(dest/"best.pth",ck);csv_write(dest/"selected_development.csv",vals)
                write(dest/"selected_summary.json",aggregate(vals))
            write(dest/"history.json",history)
            save_checkpoint(dest/"latest.pth",dict(ck,optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=rng_state(),
                data_rng=rng.bit_generator.state,stream_digest=stream,best=best,elapsed_seconds=elapsed))
    assert parameter_digest(model.base)==frozen["rgb"]
    assert model.guide is None or parameter_digest(model.guide)==frozen["guide"]
    write(dest/"COMPLETE.json",{"mode":mode,"steps":cfg["steps"],"best_development_group_macro_psnr":best,
        "trainable_parameters":sum(v.numel() for v in model.head.parameters()),"all_parameters":sum(v.numel() for v in model.parameters()),
        "frozen_state_unchanged":frozen,"stream_digest":stream,"best_sha256":digest(dest/"best.pth"),
        "seconds":elapsed_base+time.monotonic()-start})
def main(config):
    cfg=read(config);out=Path(cfg["output"])
    if (out/"status.json").exists() and read(out/"status.json")["status"]=="complete":
        print("Completed experiment preserved");return
    seed_all(cfg["seed"]);p=setup(cfg);out.mkdir(parents=True,exist_ok=True);started=time.time()
    try:
        write(out/"status.json",{"stage":"diagnosis","status":"running","started_unix":started})
        subprocess.run([sys.executable,"-u","scripts/dehazing_refine/analyze.py","--config",config],cwd=ROOT,check=True)
        subprocess.run([sys.executable,"-u","scripts/dehazing_refine/checks.py","--config",config],cwd=ROOT,check=True)
        for mode in ["rgb","prior"]:
            write(out/"status.json",{"stage":mode,"status":"running","started_unix":started});train(cfg,mode,p)
        write(out/"status.json",{"stage":"complete","status":"complete","started_unix":started,"finished_unix":time.time()})
        print("REFINEMENT_TRAINING_COMPLETE",flush=True)
    except BaseException as exc:
        write(out/"status.json",{"status":"failed","error":repr(exc),"updated_unix":time.time()});raise
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(a.config)
