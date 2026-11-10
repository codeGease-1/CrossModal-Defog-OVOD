import argparse,csv,time,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import *
from scripts.dehazing.data import synthesize
from scripts.dehazing_grouped.data import TrainingPairs,sources
from src.models.haze_density.calibrated_prior import raw_cues,fit_monotone
from src.models.haze_density.fast_candidates import FastCandidates
from src.models.haze_density.learned_correction import RGBReference,observed_context
from src.models.haze_density.joint_correction import JointCorrection

def batches(cfg,pairs,count):
    rng=np.random.default_rng(cfg["seed"]+301)
    gen=torch.Generator(device="cuda").manual_seed(cfg["seed"]+302)
    for _ in range(count):
        ids=pairs.indices(rng,cfg["batch_size"],_)
        _,clear=pairs.batch(ids,rng)
        domain="display_rgb" if rng.random()<.25 else "linear_srgb"
        yield synthesize(clear,gen,domain),ids

def calibrate(cfg,pairs,out):
    path=out/"calibration.json"
    if path.exists():return read(path)
    raw=[];truth=[]
    with torch.no_grad():
        for (x,h),_ in batches(cfg,pairs,32):
            raw.append(raw_cues(x)[...,::8,::8].permute(1,0,2,3).reshape(3,-1).cpu().numpy())
            truth.append(h[...,::8,::8].reshape(-1).cpu().numpy())
    values=np.concatenate(raw,1)
    limits=np.quantile(values,[.01,.99],axis=1).T.tolist()
    identity={"x":[0.,1.],"y":[0.,1.]}
    cal={"prior":{"window_size":15,"guided_radius":15,"guided_eps":.01},"limits":limits,"candidate_tables":[identity]*3,
         "fit":"32 deterministic training-source batches; generated scalar H=1-t; no real trans/air target"}
    extractor=FastCandidates(cal).cuda();scores=[]
    with torch.no_grad():
        for (x,h),_ in batches(cfg,pairs,32):
            _,q=extractor(x);scores.append(q[...,::8,::8].permute(1,0,2,3).reshape(3,-1).cpu().numpy())
    scores=np.concatenate(scores,1);y=np.concatenate(truth)
    cal["candidate_tables"]=[fit_monotone(scores[k],y,64) for k in range(3)]
    write(path,cal);return cal

def evaluate(model,extractor,data):
    vals=[]
    model.eval()
    with torch.no_grad():
        for start in range(0,len(data["hazy"]),4):
            x=torch.tensor(data["hazy"][start:start+4],device="cuda")
            y=torch.tensor(data["H"][start:start+4],device="cuda")
            if extractor is None:f=x
            else:
                f,_=extractor(x);f=torch.cat((f,observed_context(x)),1)
            h,_=model(f);vals.extend((h-y).abs().mean((1,2,3)).cpu().tolist())
    model.train();return float(np.mean(vals))

def main(cfg):
    out=Path(cfg["output"]);assert read(out/"protocol.json")["source_sha256"]==sources()
    dest=out/"guidance";dest.mkdir(exist_ok=True)
    pairs=TrainingPairs(out/"cache","cuda",cfg["patch"])
    seed_all(cfg["seed"]);cal=calibrate(cfg,pairs,dest);data=np.load(out/"cache/development.npz")
    ext=FastCandidates(cal).cuda()
    for kind in ["dynamic","rgb"]:
        folder=dest/kind;folder.mkdir(exist_ok=True)
        if (folder/"COMPLETE.json").exists():continue
        seed_all(cfg["seed"])
        model=(JointCorrection([.9,.05,.05],True) if kind=="dynamic" else RGBReference(16)).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["guidance_steps"],eta_min=1e-5)
        best=float("inf");start_step=0;rows=[];start=time.monotonic()
        if (folder/"latest.pth").exists():
            ck=load_own(folder/"latest.pth");assert ck["source_sha256"]==sources()
            model.load_state_dict(ck["network"]);opt.load_state_dict(ck["optimizer"]);schedule.load_state_dict(ck["scheduler"])
            start_step=ck["step"];best=ck["best"];rows=read(folder/"history.json");restore_rng(ck["rng"])
        for step,((x,y),ids) in enumerate(batches(cfg,pairs,cfg["guidance_steps"]),1):
            if step<=start_step:continue
            if kind=="dynamic":
                with torch.no_grad():f,_=ext(x);f=torch.cat((f,observed_context(x)),1)
            else:f=x
            pred,extra=model(f)
            loss=(pred-y).abs().mean()+.25*(pred-y).square().mean()
            if kind=="dynamic":
                losses=(extra["candidates"]-y).abs().mean((0,2,3))
                loss=loss+.25*(losses*losses.new_tensor([1.,.25,.25])).sum()/1.5
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();schedule.step()
            if step%cfg["eval_every"]==0 or step==cfg["guidance_steps"]:
                mae=evaluate(model,ext if kind=="dynamic" else None,data)
                row={"step":step,"loss":float(loss),"development_H_mae":mae,"elapsed_seconds":time.monotonic()-start}
                rows.append(row);print("GUIDANCE",kind,row,flush=True)
                if mae<best:
                    best=mae;save_checkpoint(folder/"best.pth",{"network":model.state_dict(),"calibration":cal,"kind":kind,"step":step,"development_H_mae":mae})
                write(folder/"history.json",rows)
                save_checkpoint(folder/"latest.pth",{"network":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":schedule.state_dict(),
                    "rng":rng_state(),"step":step,"best":best,"source_sha256":sources()})
        ck=load_own(folder/"best.pth");model.load_state_dict(ck["network"])
        if kind=="dynamic":
            gram=torch.zeros(3,3,device="cuda");linear=torch.zeros(3,device="cuda");count=0
            model.eval()
            with torch.no_grad():
                for (x,y),_ in batches(cfg,pairs,32):
                    f,_=ext(x);f=torch.cat((f,observed_context(x)),1);_,extra=model(f)
                    q=extra["candidates"].permute(1,0,2,3).reshape(3,-1);v=y.reshape(-1)
                    gram+=q@q.T;linear+=q@v;count+=v.numel()
                grid=torch.tensor([[a/50,b/50,1-(a+b)/50] for a in range(51) for b in range(51-a)],device="cuda")
                objectives=torch.einsum("ni,ij,nj->n",grid,gram/count,grid)-2*(grid*(linear/count)).sum(1)
                ck["fixed_weights"]=grid[objectives.argmin()].cpu().tolist()
                ck["fixed_fit"]="training-only MSE on same frozen joint candidates; simplex grid resolution .02"
        save_checkpoint(folder/"portable.pth",ck)
        write(folder/"COMPLETE.json",{"best_development_H_mae":best,"steps":cfg["guidance_steps"],"parameters":sum(p.numel() for p in model.parameters()),
            "portable_sha256":digest(folder/"portable.pth"),"seconds":time.monotonic()-start,
            "control_limit":"same generated pairs and steps, different auxiliary loss; not identical optimization objectives"})
    print("GUIDANCE_COMPLETE",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(read(a.config))
