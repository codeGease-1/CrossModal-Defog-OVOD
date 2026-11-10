import argparse,csv,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import read,write,digest,seed_all,save_checkpoint,load_own,rng_state,restore_rng,charbonnier,metric_rows
from scripts.dehazing_grouped.data import prepare,NativePairs,sources,SUBSETS
from scripts.dehazing.guide import FrozenGuide
from scripts.dehazing.train import edge_loss
from scripts.dehazing_runtime.inference import EagerDehazer
from src.models.dehazing.compact import build_model
MODES=["rgb","rgb_h","fixed_h","dynamic_h"]
def setup(cfg):
    out=Path(cfg["output"]);out.mkdir(parents=True,exist_ok=True)
    if (out/"run_config.json").exists():assert read(out/"run_config.json")==cfg
    else:write(out/"run_config.json",cfg)
    if (out/"protocol.json").exists():
        p=read(out/"protocol.json");assert p["source_sha256"]==sources() and p["config"]==cfg;return p
    prepare(cfg)
    p={"config":cfg,"source_sha256":sources(),"split_sha256":digest(out/"split_manifest.json"),
       "base_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
       "selection":"Best native real-development equal-subset / equal-clear-group PSNR; fixed 8000 update budget; no test model scores before freeze.",
       "test":"NEW content-grouped RSHaze+ holdout; NOT original author split; no original-scene/geographic independence claim.",
       "inference":"Hazy RGB only. Clear/t/A used only as targets or training-time synthesis. All estimators trained from scratch on new training groups.",
       "metrics":"Native512 RGB FP32, no resize/border crop/TTA; RGB PSNR and Gaussian11 sigma1.5 valid SSIM; image and content-group averages both retained."}
    write(out/"protocol.json",p)
    for relative in p["source_sha256"]:
        dest=out/"source_snapshot"/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,dest)
    return p
def evaluate_body(model,guide,data,clear_probe=False):
    model.eval();rows=[]
    indices=list(range(len(data.meta)))
    if clear_probe:
        chosen=[]
        for sub in SUBSETS:
            seen=set()
            for k,m in enumerate(data.meta):
                if m["subset"]==sub and m["group_id"] not in seen:
                    seen.add(m["group_id"]);chosen.append(k)
                    if len(seen)==16:break
        indices=chosen
    with torch.inference_mode():
        for start in range(0,len(indices),4):
            ids=indices[start:start+4];x,y=data.full(ids,clear_probe)
            h=guide(x) if guide is not None else None
            # FP32 evaluation, same public arithmetic as deployment.
            pred=model(x,h).float().clamp(0,1);ps,ss,ma=metric_rows(pred,y)
            for j,i in enumerate(ids):
                m=data.meta[i];rows.append({"id":m["id"],"subset":m["subset"],"group_id":m["group_id"],
                    "psnr":float(ps[j]),"ssim":float(ss[j]),"mae":float(ma[j])})
    model.train();return rows
def aggregate(rows):
    result={}
    for sub in SUBSETS+["all_weighted"]:
        values=rows if sub=="all_weighted" else [r for r in rows if r["subset"]==sub]
        groups={}
        for r in values:groups.setdefault(r["group_id"],[]).append(r)
        result[sub]={"images":len(values),"clear_groups":len(groups)}
        for metric in ["psnr","ssim","mae"]:
            result[sub][metric]=float(np.mean([r[metric] for r in values]))
            result[sub]["group_"+metric]=float(np.mean([np.mean([r[metric] for r in g]) for g in groups.values()]))
    result["subset_macro"]={key:float(np.mean([result[s][key] for s in SUBSETS])) for key in ["psnr","ssim","mae","group_psnr","group_ssim","group_mae"]}
    return result
def csv_write(path,rows):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,path)
def train(cfg,mode,p):
    out=Path(cfg["output"]);folder=out/"models"/mode;folder.mkdir(parents=True,exist_ok=True)
    if (folder/"COMPLETE.json").exists():return
    seed_all(cfg["seed"]);bundle=None;guide=None
    if mode!="rgb":
        bundle=load_own(out/"guidance"/("rgb" if mode=="rgb_h" else "dynamic")/"portable.pth")
        guide=FrozenGuide(bundle,{"rgb_h":"rgb","fixed_h":"fixed","dynamic_h":"dynamic"}[mode]).cuda()
    model=build_model(cfg["base"],mode!="rgb",cfg["seed"]).cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["steps"],eta_min=1e-6)
    data=NativePairs(out,"cuda",cfg["patch"]);dev=NativePairs(out,"cuda",256,"development")
    rng=np.random.default_rng(cfg["seed"]+901);first=0;history=[];best=-1e9;stream=hashlib.sha256(b"").hexdigest();elapsed_base=0.
    if (folder/"latest.pth").exists():
        c=load_own(folder/"latest.pth");assert c["source_sha256"]==p["source_sha256"]
        model.load_state_dict(c["model"]);opt.load_state_dict(c["optimizer"]);sched.load_state_dict(c["scheduler"])
        rng.bit_generator.state=c["data_rng"];restore_rng(c["rng"]);first=c["step"];stream=c["stream_digest"];best=c["best"];elapsed_base=c["elapsed_seconds"]
        history=read(folder/"history.json")
    start=time.monotonic();losses=[]
    for step in range(first+1,cfg["steps"]+1):
        indices=data.indices(rng,cfg["batch_size"],step)
        x,y,info=data.batch_indices(indices,rng,cfg["clear_fraction"])
        stream=hashlib.sha256((stream+json.dumps(info,separators=(",",":"))).encode()).hexdigest()
        h=guide(x) if guide is not None else None
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred=model(x,h);loss=charbonnier(pred,y)+cfg["edge_weight"]*edge_loss(pred.float(),y)
        if not bool(torch.isfinite(loss)):raise FloatingPointError("Nonfinite loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();sched.step();losses.append(float(loss))
        if step%cfg["save_every"]==0 or step==cfg["steps"]:
            vals=evaluate_body(model,guide,dev);score=aggregate(vals)["subset_macro"]["group_psnr"]
            clear=evaluate_body(model,guide,dev,True);clear_mae=aggregate(clear)["subset_macro"]["group_mae"]
            elapsed=elapsed_base+time.monotonic()-start
            row={"step":step,"training_loss_mean":float(np.mean(losses)),"development_group_macro_psnr":score,
                "development_clear_group_macro_mae":clear_mae,"elapsed_seconds":elapsed};losses=[];history.append(row)
            print("GROUPED_TRAIN",mode,row,flush=True)
            ck={"format":"compact_dehaze_v1","model":model.state_dict(),"base":cfg["base"],"guided":mode!="rgb","mode":mode,
                "guide_bundle":bundle,"guide_mode":None if mode=="rgb" else {"rgb_h":"rgb","fixed_h":"fixed","dynamic_h":"dynamic"}[mode],
                "step":step,"development_psnr":score,"config":cfg,"source_sha256":p["source_sha256"]}
            if score>best:
                best=score;save_checkpoint(folder/"best.pth",ck);csv_write(folder/"selected_development.csv",vals)
                write(folder/"selected_development_summary.json",aggregate(vals))
            write(folder/"history.json",history)
            save_checkpoint(folder/"latest.pth",dict(ck,optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=rng_state(),
                data_rng=rng.bit_generator.state,stream_digest=stream,best=best,elapsed_seconds=elapsed))
    write(folder/"COMPLETE.json",{"steps":cfg["steps"],"best_development_group_macro_psnr":best,"best_sha256":digest(folder/"best.pth"),
        "training_stream_digest":stream,"seconds":elapsed_base+time.monotonic()-start,"restoration_parameters":sum(x.numel() for x in model.parameters()),
        "guide_parameters":0 if guide is None else sum(x.numel() for x in guide.parameters())})
def freeze_and_test(cfg,p):
    out=Path(cfg["output"]);ev=out/"heldout_test";ev.mkdir(exist_ok=True)
    models={m:digest(out/"models"/m/"best.pth") for m in MODES}
    assert len({read(out/"models"/m/"COMPLETE.json")["training_stream_digest"] for m in MODES})==1
    freeze=out/"TEST_FREEZE.json"
    if freeze.exists():assert read(freeze)["models"]==models
    else:write(freeze,{"models":models,"protocol_sha256":digest(out/"protocol.json"),"split_sha256":p["split_sha256"],
        "frozen_unix":time.time(),"all_models_selected_before_test":True,"old_weights_used":False})
    if (ev/"COMPLETE.json").exists():return
    data=NativePairs(out,"cuda",256,"test");summary={}
    for mode in ["identity"]+MODES:
        path=ev/(mode+"_per_image.csv")
        if path.exists():
            rows=list(csv.DictReader(path.open()))
            for r in rows:
                for key in ["psnr","ssim","mae"]:r[key]=float(r[key])
            assert len(rows)==len(data.meta)
        else:
            if mode=="identity":
                rows=[]
                for k in range(0,len(data.meta),4):
                    ids=list(range(k,min(k+4,len(data.meta))));x,y=data.full(ids);ps,ss,ma=metric_rows(x,y)
                    for j,i in enumerate(ids):
                        m=data.meta[i];rows.append({"id":m["id"],"subset":m["subset"],"group_id":m["group_id"],"psnr":float(ps[j]),"ssim":float(ss[j]),"mae":float(ma[j])})
            else:
                assert digest(out/"models"/mode/"best.pth")==models[mode]
                ck=load_own(out/"models"/mode/"best.pth")
                body=build_model(cfg["base"],mode!="rgb",cfg["seed"]).cuda();body.load_state_dict(ck["model"])
                guide=None if mode=="rgb" else FrozenGuide(ck["guide_bundle"],ck["guide_mode"]).cuda()
                rows=evaluate_body(body,guide,data)
                del body,guide;torch.cuda.empty_cache()
            csv_write(path,rows)
        summary[mode]=aggregate(rows);print("HELDOUT_TEST",mode,summary[mode],flush=True)
    write(ev/"summary.json",summary)
    write(ev/"COMPLETE.json",{"all_models":list(summary),"test_pairs":len(data.meta),"precision":"FP32","native_size":[512,512],
        "original_official_split":False,"same_clear_content_groups_disjoint":True,"parent_scene_geographic_independence":"not established",
        "test_exposed_now":True,"subsequent_tuning":"development only; this test is no longer fresh confirmation"})
def main(config):
    cfg=read(config);seed_all(cfg["seed"]);out=Path(cfg["output"]);out.mkdir(parents=True,exist_ok=True);start=time.time()
    try:
        write(out/"status.json",{"stage":"prepare","status":"running","started_unix":start})
        p=setup(cfg)
        write(out/"status.json",{"stage":"guidance","status":"running","started_unix":start})
        subprocess.run([sys.executable,"-u","scripts/dehazing_grouped/fit_guidance.py","--config",config],cwd=ROOT,check=True)
        for mode in MODES:
            write(out/"status.json",{"stage":mode,"status":"running","started_unix":start});train(cfg,mode,p)
        write(out/"status.json",{"stage":"freeze_and_test","status":"running","started_unix":start});freeze_and_test(cfg,p)
        write(out/"status.json",{"stage":"complete","status":"complete","started_unix":start,"finished_unix":time.time()})
        print("GROUPED_EXPERIMENT_COMPLETE",flush=True)
    except BaseException as e:
        write(out/"status.json",{"status":"failed","error":repr(e),"updated_unix":time.time()});raise
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--config",required=True);args=a.parse_args();main(args.config)
