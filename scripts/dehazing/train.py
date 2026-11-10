import argparse,time,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import *
from scripts.dehazing.data import TrainingPairs,synthesize
from scripts.dehazing.guide import FrozenGuide
from src.models.dehazing.compact import build_model

def edge_loss(x,y):
    return .5*((x[...,1:,:]-x[...,:-1,:]-y[...,1:,:]+y[...,:-1,:]).abs().mean()+
                (x[...,:,1:]-x[...,:,:-1]-y[...,:,1:]+y[...,:,:-1]).abs().mean())
def validation(model,guide,data,amp):
    model.eval();rows=[]
    with torch.inference_mode():
        for start in range(0,len(data["hazy"]),4):
            x=torch.tensor(data["hazy"][start:start+4],device="cuda").contiguous(memory_format=torch.channels_last)
            y=torch.tensor(data["clean"][start:start+4],device="cuda")
            h=guide(x) if guide is not None else None
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):p=model(x,h)
            ps,ss,ma=metric_rows(p,y)
            for j in range(len(ps)):rows.append({"psnr":float(ps[j]),"ssim":float(ss[j]),"mae":float(ma[j])})
    model.train();return rows

def main(cfg,mode):
    assert mode in ["rgb","rgb_h","fixed_h","dynamic_h"]
    out=Path(cfg["output"]);protocol=read(out/"protocol.json");assert protocol["config"]==cfg and protocol["source_sha256"]==sources()
    folder=out/"models"/mode;folder.mkdir(parents=True,exist_ok=True)
    if (folder/"COMPLETE.json").exists():return
    seed_all(cfg["seed"]);guided=mode!="rgb";bundle=None;guide=None
    if guided:
        kind="rgb" if mode=="rgb_h" else "dynamic"
        bundle=load_own(out/"guidance"/kind/"portable.pth")
        guide=FrozenGuide(bundle,{"rgb_h":"rgb","fixed_h":"fixed","dynamic_h":"dynamic"}[mode]).cuda()
    model=build_model(cfg["base"],guided,cfg["seed"]).cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["steps"],eta_min=1e-6)
    pairs=TrainingPairs(out/"cache","cuda",cfg["patch"])
    rng=np.random.default_rng(cfg["seed"]+51);gen=torch.Generator(device="cuda").manual_seed(cfg["seed"]+52)
    data=np.load(out/"cache/development.npz");meta=read(out/"development_manifest.json")
    best=-float("inf");first=0;rows=[];elapsed_base=0;seen_digest=__import__("hashlib").sha256()
    if (folder/"latest.pth").exists():
        ck=load_own(folder/"latest.pth");assert ck["source_sha256"]==sources()
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);schedule.load_state_dict(ck["scheduler"])
        rng.bit_generator.state=ck["data_rng"];gen.set_state(ck["synthetic_rng"]);restore_rng(ck["rng"])
        first=ck["step"];best=ck["best"];rows=read(folder/"history.json");elapsed_base=ck["elapsed_seconds"]
    start=time.monotonic()
    for step in range(first+1,cfg["steps"]+1):
        ids=rng.integers(0,len(pairs.clear),cfg["batch_size"])
        x,y=pairs.batch(ids,rng)
        fake,h=synthesize(y,gen,"display_rgb" if rng.random()<.25 else "linear_srgb")
        mix=torch.rand((len(x),1,1,1),generator=gen,device="cuda")
        is_clear=mix<cfg.get("clear_fraction",0.)
        is_synthetic=mix<(cfg.get("clear_fraction",0.)+cfg["synthetic_fraction"])
        x=torch.where(is_clear,y,torch.where(is_synthetic,fake,x)).contiguous(memory_format=torch.channels_last)
        if step<=3 or step%100==0:
            seen_digest.update(x.detach().cpu().numpy().tobytes());seen_digest.update(y.detach().cpu().numpy().tobytes())
        predicted_h=guide(x) if guide is not None else None
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=cfg["amp"]):
            pred=model(x,predicted_h)
            loss=charbonnier(pred,y)+cfg["edge_weight"]*edge_loss(pred.float(),y)
        if not bool(torch.isfinite(loss)):raise FloatingPointError("Nonfinite training loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();schedule.step()
        if step%cfg["eval_every"]==0 or step==cfg["steps"]:
            vals=validation(model,guide,data,cfg.get("evaluation_amp",False))
            scores=[v["psnr"] for v,m in zip(vals,meta) if m["condition"]!="clear"]
            score=float(np.mean(scores));clear_mae=float(np.mean([v["mae"] for v,m in zip(vals,meta) if m["condition"]=="clear"]))
            selection_score=score-cfg.get("clear_selection_penalty",0.)*clear_mae
            elapsed=elapsed_base+time.monotonic()-start
            row={"step":step,"loss":float(loss),"procedural_development_psnr":score,"clear_mae":clear_mae,"selection_score":selection_score,"elapsed_seconds":elapsed}
            rows.append(row);print("DEHAZE",mode,row,flush=True)
            portable={"format":"compact_dehaze_v1","model":model.state_dict(),"base":cfg["base"],"guided":guided,"mode":mode,"guide_bundle":bundle,
                "guide_mode":None if not guided else {"rgb_h":"rgb","fixed_h":"fixed","dynamic_h":"dynamic"}[mode],
                "step":step,"development_psnr":score,"clear_mae":clear_mae,"selection_score":selection_score,"config":cfg,"source_sha256":sources()}
            if selection_score>best:
                best=selection_score;save_checkpoint(folder/"best.pth",portable)
            write(folder/"history.json",rows)
            save_checkpoint(folder/"latest.pth",dict(portable,optimizer=opt.state_dict(),scheduler=schedule.state_dict(),rng=rng_state(),
                data_rng=rng.bit_generator.state,synthetic_rng=gen.get_state(),best=best,elapsed_seconds=elapsed))
    write(folder/"COMPLETE.json",{"mode":mode,"steps":cfg["steps"],"best_selection_score":best,"best_procedural_development_psnr":load_own(folder/"best.pth")["development_psnr"],"seed":cfg["seed"],
        "restoration_parameters":sum(p.numel() for p in model.parameters()),"frozen_guide_parameters":0 if guide is None else sum(p.numel() for p in guide.parameters()),
        "seconds":elapsed_base+time.monotonic()-start,"sampled_training_stream_sha256":seen_digest.hexdigest(),
        "stream_hash_scope":"full run only; resumed runs record remaining sampled stream","best_sha256":digest(folder/"best.pth")})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--mode",required=True);a=p.parse_args();main(read(a.config),a.mode)
