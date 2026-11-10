"""Development-only internal H conditioning, with paired RGB control."""
import argparse,copy,hashlib,json,sys,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.dehazing_refine.common import *
from scripts.dehazing.train import edge_loss
from scripts.dehazing.guide import FrozenGuide
from src.models.dehazing.compact import CompactDehazer

class Inside(nn.Module):
    def __init__(self,parent,bundle,mode,seed=42):
        super().__init__();self.mode=mode
        self.body=CompactDehazer(parent["base"],False);self.body.load_state_dict(parent["model"])
        self.guide=FrozenGuide(bundle,"dynamic") if mode=="prior" else None
        with torch.random.fork_rng():
            torch.manual_seed(seed+1701)
            self.adjust=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.GELU(),nn.Conv2d(16,parent["base"],1))
            nn.init.zeros_(self.adjust[-1].weight);nn.init.zeros_(self.adjust[-1].bias)
        self.register_buffer("gray",torch.tensor([.299,.587,.114])[None,:,None,None])
    def train(self,mode=True):
        super().train(mode)
        if self.guide is not None:self.guide.eval()
        return self
    def cue(self,x):
        with torch.no_grad(),torch.autocast(x.device.type,enabled=False):
            return self.guide(x.float()) if self.guide is not None else (x.float()*self.gray).sum(1,keepdim=True)
    def forward(self,x,override=None):
        h,w=x.shape[-2:];cue=self.cue(x) if override is None else override
        b=self.body;p=F.pad(x,(0,(-w)%4,0,(-h)%4),mode="replicate")
        a=b.e1(b.stem(p));v=b.e2(b.down1(a));c=b.middle(b.down2(v))
        v=b.d2(b.up2(torch.cat((F.interpolate(c,size=v.shape[-2:],mode="bilinear",align_corners=False),v),1)))
        a=b.d1(b.up1(torch.cat((F.interpolate(v,size=a.shape[-2:],mode="bilinear",align_corners=False),a),1)))
        cue=F.pad(cue,(0,(-w)%4,0,(-h)%4),mode="replicate")
        a=a*(1+.1*torch.tanh(self.adjust(cue)))
        return x+b.head(a)[...,:h,:w]

def hashes():
    s=source_hashes()
    s.update({str(p.relative_to(ROOT)):digest(p) for p in (ROOT/"scripts/dehazing_inside").glob("*.py")})
    return s
def build(cfg,mode,seed):
    b,h=parents(cfg);return Inside(b,h,mode,seed).cuda().to(memory_format=torch.channels_last)
def checkpoint(cfg,m,seed,step,source):
    return {"format":"internal_h_v1","mode":m.mode,"seed":seed,"step":step,"config":cfg,"source_sha256":source,
        "base":m.body.base,"model":m.state_dict(),"guide_bundle":parents(cfg)[1] if m.mode=="prior" else None}
def load_model(c,device="cuda"):
    p={"base":c["base"],"model":{k[5:]:v for k,v in c["model"].items() if k.startswith("body.")}}
    m=Inside(p,c["guide_bundle"],c["mode"],c["seed"]);m.load_state_dict(c["model"])
    return m.to(device).to(memory_format=torch.channels_last).eval()

def corr(a,b):
    a=a-a.mean();b=b-b.mean();d=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(a@b/d) if d>1e-12 else 0.
def diagnose(cfg):
    out=Path(cfg["output"])/"diagnosis";out.mkdir()
    seed_all(42);dev=data(cfg,"development");base=baseline(cfg);_,bundle=parents(cfg);guide=FrozenGuide(bundle,"dynamic").cuda()
    old=load_refiner_checkpoint(load_own(Path(cfg["previous"])/"models/prior/best.pth"))
    rows=[];abl=[]
    with torch.inference_mode():
        for i,m in enumerate(dev.meta):
            x,y=dev.full([i]);b=base(x);h=guide(x)
            pool=lambda z:F.adaptive_avg_pool2d(z,(16,16)).flatten().cpu().numpy()
            hv=pool(h);raw=pool((x-y).square().mean(1,keepdim=True));rem=pool((b-y).square().mean(1,keepdim=True))
            hi=hv>=np.quantile(hv,.75)
            row=dict(id=m["id"],subset=m["subset"],group_id=m["group_id"],H_raw_error_corr=corr(hv,raw),H_remaining_error_corr=corr(hv,rem),
                high_H_remaining_mse=float(rem[hi].mean()),all_remaining_mse=float(rem.mean()),H_mean=float(h.mean()))
            rows.append(row)
            # Replace cue only, holding x, restored base and all model parameters fixed.
            pred=old(x).clamp(0,1);restored=old.base(x);gray=(x*old.gray_weights).sum(1,keepdim=True)
            for name,cue in [("actual",h),("constant",h.mean((2,3),keepdim=True).expand_as(h)),("shifted",torch.roll(h,(h.shape[-2]//2,h.shape[-1]//2),(-2,-1)))]:
                z=(restored+old.limit*torch.tanh(old.head(torch.cat((x,restored,cue),1)).float())).clamp(0,1)
                ps,ss,ma=metric_rows(z,y)
                abl.append(dict(id=m["id"],subset=m["subset"],group_id=m["group_id"],cue=name,psnr=float(ps[0]),ssim=float(ss[0]),mae=float(ma[0]),
                    output_change_mae=float((z-pred).abs().mean()),total_correction_mae=float((z-restored).abs().mean())))
    csv_write(out/"spatial_errors.csv",rows);csv_write(out/"previous_head_cue_ablation.csv",abl)
    summary={}
    for sub in SUBSETS:
        rr=[r for r in rows if r["subset"]==sub];gg={}
        for r in rr:gg.setdefault(r["group_id"],[]).append(r)
        def avg(key):return float(np.mean([np.mean([v[key] for v in group]) for group in gg.values()]))
        summary[sub]={"groups":len(gg),"raw_error_correlation":avg("H_raw_error_corr"),"remaining_error_correlation":avg("H_remaining_error_corr"),
            "high_H_remaining_mse":avg("high_H_remaining_mse"),"all_remaining_mse":avg("all_remaining_mse")}
    # Broad pilot eligibility, not a claim of H accuracy: at least one subset shows
    # positive spatial association and elevated residual error in the high-H quartile.
    eligible=any(v["remaining_error_correlation"]>.05 and v["high_H_remaining_mse"]>1.05*v["all_remaining_mse"] for v in summary.values())
    result={"subsets":summary,"pilot_eligible":eligible,"threshold_registered_before_diagnosis":True,
        "scope":"16x16 pooled cells within each image; equal clean-group weighting. Pearson association, not H truth, causality or confidence. Constant/shift replacements are out-of-distribution diagnostic interventions.",
        "previous_head_ablation":{k:aggregate([r for r in abl if r["cue"]==k]) for k in ["actual","constant","shifted"]}}
    write(out/"summary.json",result);print("DIAGNOSIS",result,flush=True);return eligible

def checks(cfg):
    seed_all(42);a=build(cfg,"rgb",42);b=build(cfg,"prior",42);base=baseline(cfg)
    assert parameter_digest(a.adjust)==parameter_digest(b.adjust)
    x=torch.rand(1,3,65,67,device="cuda");before=parameter_digest(b.guide)
    with torch.no_grad():
        z=base(x);assert torch.equal(a(x).clamp(0,1),z);assert torch.equal(b(x).clamp(0,1),z)
    loss=b(x).square().mean();loss.backward()
    assert b.body.head.weight.grad is not None and b.adjust[-1].weight.grad is not None
    assert all(v.grad is None for v in b.guide.parameters()) and parameter_digest(b.guide)==before
    write(Path(cfg["output"])/"checks.json",{"same_adapter_initialization":True,"zero_adapter_equals_baseline_odd_size":True,
        "body_and_adapter_receive_gradients":True,"H_frozen":True,"adapter_parameters":sum(v.numel() for v in a.adjust.parameters())})
    del a,b,base;torch.cuda.empty_cache()

def train(cfg,mode,seed,p):
    dest=Path(cfg["output"])/"models"/(mode+"_seed"+str(seed));dest.mkdir(parents=True)
    seed_all(seed);m=build(cfg,mode,seed);tr=data(cfg,"train");dev=data(cfg,"development")
    h0=parameter_digest(m.guide) if m.guide else None;body0=parameter_digest(m.body)
    opt=torch.optim.AdamW([{"params":m.body.parameters(),"lr":cfg["body_lr"]},{"params":m.adjust.parameters(),"lr":cfg["adapter_lr"]}],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["steps"],eta_min=1e-6)
    rng=np.random.default_rng(seed+1501);stream=hashlib.sha256(b"").hexdigest()
    vals=evaluate(m,dev);best=aggregate(vals)["subset_macro"]["group_psnr"];history=[{"step":0,"psnr":best}]
    save_checkpoint(dest/"best.pth",checkpoint(cfg,m,seed,0,p["sources"]));csv_write(dest/"development.csv",vals)
    start=time.monotonic();losses=[]
    for step in range(1,cfg["steps"]+1):
        ids=tr.indices(rng,cfg["batch_size"],step);x,y,info=tr.batch_indices(ids,rng,.1)
        stream=hashlib.sha256((stream+json.dumps(info,separators=(",",":"))).encode()).hexdigest()
        m.train();opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred=m(x);loss=charbonnier(pred,y)+.05*edge_loss(pred.float(),y)
        if not bool(torch.isfinite(loss)):raise FloatingPointError("nonfinite loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(list(m.body.parameters())+list(m.adjust.parameters()),1.)
        opt.step();sched.step();losses.append(float(loss))
        if step%cfg["eval_every"]==0 or step==cfg["steps"]:
            vals=evaluate(m,dev);score=aggregate(vals)["subset_macro"]["group_psnr"]
            clear=evaluate(m,dev,True)
            row={"step":step,"psnr":score,"loss":float(np.mean(losses)),"clear_mae":aggregate(clear)["subset_macro"]["group_mae"],"seconds":time.monotonic()-start}
            history.append(row);losses=[];print("INTERNAL",mode,seed,row,flush=True)
            ck=checkpoint(cfg,m,seed,step,p["sources"])
            if score>best:
                best=score;save_checkpoint(dest/"best.pth",ck);csv_write(dest/"development.csv",vals)
            write(dest/"history.json",history)
            save_checkpoint(dest/"latest.pth",dict(ck,optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=rng_state(),data_rng=rng.bit_generator.state,stream_digest=stream,best=best))
    assert m.guide is None or parameter_digest(m.guide)==h0
    assert parameter_digest(m.body)!=body0
    bm=load_model(load_own(dest/"best.pth"));vals=evaluate(bm,dev);clear=evaluate(bm,dev,True)
    csv_write(dest/"clear.csv",clear);write(dest/"summary.json",{"development":aggregate(vals),"clear":aggregate(clear)})
    write(dest/"COMPLETE.json",{"best":best,"best_sha256":digest(dest/"best.pth"),"latest_sha256":digest(dest/"latest.pth"),
        "stream_digest":stream,"H_unchanged":True,"body_updated":True,"seconds":time.monotonic()-start,
        "all_parameters":sum(v.numel() for v in m.parameters()),"trained_parameters":sum(v.numel() for v in m.parameters() if v.requires_grad)})
    del m,bm,tr,dev;torch.cuda.empty_cache()

def acceptance(cfg,seed):
    r=Path(cfg["output"])/"models"
    a=read(r/("rgb_seed"+str(seed))/"summary.json");b=read(r/("prior_seed"+str(seed))/"summary.json")
    delta=b["development"]["subset_macro"]["group_psnr"]-a["development"]["subset_macro"]["group_psnr"]
    base=read(Path(cfg["previous"])/"review/clear_summary.json")["baseline"]["subset_macro"]["group_mae"]
    checks={"gain_at_least_0.10dB":delta>=.1,
        "beats_frozen_baseline":b["development"]["subset_macro"]["group_psnr"]>=26.851397672197805,
        "all_subsets_within_0.10dB":all(b["development"][s]["group_psnr"]>=a["development"][s]["group_psnr"]-.1 for s in SUBSETS),
        "ssim_within_0.002":b["development"]["subset_macro"]["group_ssim"]>=a["development"]["subset_macro"]["group_ssim"]-.002,
        "clear_within_0.002":b["clear"]["subset_macro"]["group_mae"]<=base+.002}
    return {"delta_db":delta,"checks":checks,"passed":all(checks.values())}

def main(path):
    cfg=read(path);out=Path(cfg["output"]);assert not out.exists(),"Use a new output; completed/failure evidence is immutable"
    out.mkdir(parents=True);seed_all(42)
    parent=Path(cfg["parent"])
    p={"config":cfg,"sources":hashes(),"lineage":{k:digest(parent/v) for k,v in {"rgb":"models/rgb/best.pth","H":"guidance/dynamic/portable.pth","split":"split_manifest.json","parent_protocol":"protocol.json"}.items()},
        "test_policy":"Only existing train/development content groups. Exposed test prohibited. Geographic independence remains unverified.",
        "selection":"Step0 and every1000; group/subset macro PSNR; one-seed pilot followed by seeds43/44 only if all prespecified gates pass.",
        "intervention":"Train body plus bounded 0.1*tanh feature scaling at final decoder features. H estimator frozen. Matched grayscale control; identical body, adapter, sampling, budget.",
        "eligibility":"At least one subset: mean within-image H/remaining-error Pearson >0.05 and high-H quartile pooled residual MSE >1.05 times full mean."}
    write(out/"protocol.json",p)
    for rel in p["sources"]:
        d=out/"source_snapshot"/rel;d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,d)
    try:
        write(out/"status.json",{"status":"diagnosis"})
        eligible=diagnose(cfg);checks(cfg)
        if eligible:
            for mode in ["rgb","prior"]:
                write(out/"status.json",{"status":"training","mode":mode,"seed":42});train(cfg,mode,42,p)
            result=acceptance(cfg,42);write(out/"pilot_acceptance.json",result)
            if result["passed"]:
                for seed in [43,44]:
                    for mode in ["rgb","prior"]:
                        write(out/"status.json",{"status":"replication","mode":mode,"seed":seed});train(cfg,mode,seed,p)
                write(out/"replication_acceptance.json",{str(s):acceptance(cfg,s) for s in [42,43,44]})
        assert p["sources"]==hashes()
        for k,v in {"rgb":"models/rgb/best.pth","H":"guidance/dynamic/portable.pth","split":"split_manifest.json","parent_protocol":"protocol.json"}.items():assert digest(parent/v)==p["lineage"][k]
        write(out/"status.json",{"status":"complete","pilot_eligible":eligible,"test_evaluated":False})
        print("EXPERIMENT_COMPLETE",flush=True)
    except BaseException as e:
        write(out/"status.json",{"status":"failed","error":repr(e)});raise
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--config",required=True);main(a.parse_args().config)
