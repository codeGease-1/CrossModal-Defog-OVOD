import argparse,copy,csv,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing_refine.common import *
from scripts.dehazing_refine_tools.runtime import model_from_checkpoint,Eager,Captured
def measure(runner,x):
    with torch.inference_mode():
        for _ in range(8):runner(x)
        torch.cuda.synchronize();times=[]
        for _ in range(30):
            start=time.perf_counter();runner(x);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
    return {"p50_ms":float(np.median(times)),"p95_ms":float(np.percentile(times,95))}
def panel_image(x):
    return Image.fromarray((x.detach().cpu().clamp(0,1).permute(1,2,0).numpy()*255).round().astype("uint8"))
def main(config):
    cfg=read(config);out=Path(cfg["output"])
    for _ in range(720):
        state=read(out/"status.json") if (out/"status.json").exists() else {}
        if state.get("status")=="failed":raise RuntimeError(state)
        if state.get("status")=="complete":break
        time.sleep(5)
    else:raise TimeoutError("Refinement training incomplete")
    result=out/"review";result.mkdir(exist_ok=True)
    if (result/"COMPLETE.json").exists():return
    seed_all(cfg["seed"]);protocol=read(out/"protocol.json");assert protocol["source_sha256"]==source_hashes()
    parent=Path(cfg["parent"])
    assert digest(parent/"models/rgb/best.pth")==protocol["lineage"]["frozen_rgb_checkpoint"]
    assert digest(parent/"guidance/dynamic/portable.pth")==protocol["lineage"]["frozen_dynamic_guide"]
    assert digest(parent/"split_manifest.json")==protocol["lineage"]["split_manifest"]
    # Repeat the initial descriptive diagnosis with precisely the training/evaluation FP32 backend policy.
    from scripts.dehazing_refine.analyze import main as diagnose
    strict=copy.deepcopy(cfg);strict["output"]=str(out/"strict_fp32_diagnosis");diagnose(strict)
    dev=data(cfg,"development")
    names=["baseline","rgb","prior"];summary={};clear_summary={};allrows={};cost=[]
    models={"baseline":baseline(cfg)}
    for mode in ["rgb","prior"]:
        p=out/"models"/mode
        assert digest(p/"best.pth")==read(p/"COMPLETE.json")["best_sha256"]
        models[mode]=load_refiner_checkpoint(load_own(p/"best.pth"))
    for name,model in models.items():
        rows=evaluate(model,dev);clear=evaluate(model,dev,True)
        summary[name]=aggregate(rows);clear_summary[name]=aggregate(clear);allrows[name]=rows
        csv_write(result/(name+"_development.csv"),rows);csv_write(result/(name+"_clear.csv"),clear)
        if name!="baseline":
            selected=read(out/"models"/name/"selected_summary.json")
            assert abs(selected["subset_macro"]["group_psnr"]-summary[name]["subset_macro"]["group_psnr"])<1e-4
    a=cfg["acceptance"];b=summary["baseline"]["subset_macro"];r=summary["rgb"]["subset_macro"];h=summary["prior"]["subset_macro"]
    gates={"prior_vs_rgb_head_psnr":bool(h["group_psnr"]-r["group_psnr"]>=a["prior_vs_rgb_head_psnr_db"]),
        "prior_vs_baseline_psnr":bool(h["group_psnr"]-b["group_psnr"]>=a["prior_vs_base_psnr_db"]),
        "subgroup_nonregression":bool(all(summary["prior"][s]["group_psnr"]-summary["rgb"][s]["group_psnr"]>=-a["maximum_subgroup_psnr_drop_db"] for s in SUBSETS)),
        "ssim_nonregression":bool(h["group_ssim"]-r["group_ssim"]>=-a["maximum_ssim_drop"]),
        "clear_preservation":bool(clear_summary["prior"]["subset_macro"]["group_mae"]<=clear_summary["baseline"]["subset_macro"]["group_mae"]+a["maximum_clear_mae_increase_over_base"]),
        "rgb_head_useful":bool(r["group_psnr"]-b["group_psnr"]>=a["rgb_head_vs_base_psnr_db"])}
    gates["adopt_prior"]=bool(all(gates[k] for k in ["prior_vs_rgb_head_psnr","prior_vs_baseline_psnr","subgroup_nonregression","ssim_nonregression","clear_preservation"]))
    gates["deltas"]={"rgb_head_minus_baseline_db":r["group_psnr"]-b["group_psnr"],"prior_minus_baseline_db":h["group_psnr"]-b["group_psnr"],"prior_minus_rgb_head_db":h["group_psnr"]-r["group_psnr"]}
    streams={m:read(out/"models"/m/"COMPLETE.json")["stream_digest"] for m in ["rgb","prior"]};assert len(set(streams.values()))==1
    write(result/"development_summary.json",summary);write(result/"clear_summary.json",clear_summary);write(result/"acceptance.json",gates)
    # Descriptive paired bootstrap on DEVELOPMENT groups; selection has already used these groups.
    boot={}
    for name,reference in [("rgb","baseline"),("prior","baseline"),("prior","rgb")]:
        by={}
        for sub in SUBSETS:
            groups={}
            for mode in [name,reference]:
                g={}
                for row in allrows[mode]:
                    if row["subset"]==sub:g.setdefault(row["group_id"],[]).append(row["psnr"])
                groups[mode]={k:np.mean(v) for k,v in g.items()}
            by[sub]=np.array([groups[name][k]-groups[reference][k] for k in sorted(groups[name])])
        rng=np.random.default_rng(cfg["seed"]+777)
        vals=np.array([np.mean([rng.choice(v,len(v),replace=True).mean() for v in by.values()]) for _ in range(2000)])
        boot[name+"_minus_"+reference]={"mean_db":float(np.mean([v.mean() for v in by.values()])),"descriptive_95_interval":np.quantile(vals,[.025,.975]).tolist(),
            "scope":"development data used for checkpoint selection; single seed; not an unbiased confirmation interval"}
    write(result/"development_group_bootstrap.json",boot)
    chosen=[next(i for i,m in enumerate(dev.meta) if m["subset"]==s) for s in SUBSETS]
    for name,model in models.items():
        for size in [256,512]:
            x,_=dev.full([chosen[0]])
            if size==256:x=x[:,:,128:384,128:384].contiguous()
            eager=Eager(model);captured=Captured(model,x);difference=0.
            with torch.inference_mode():
                for i in chosen:
                    value,_=dev.full([i])
                    if size==256:value=value[:,:,128:384,128:384].contiguous()
                    difference=max(difference,float((eager(value)-captured(value)).abs().max()))
            assert difference<=1e-6,(name,size,difference)
            held=captured(x);saved=held.clone();captured(x*.5);assert torch.equal(held,saved)
            for bad in [x[:,:,:-1,:],torch.full_like(x,float("nan"))]:
                try:captured(bad)
                except ValueError:pass
                else:raise AssertionError("Invalid capture input accepted")
            cost.append({"mode":name,"size":size,"precision":"FP32","all_parameters":sum(v.numel() for v in model.parameters()),
                "trainable_head_parameters":0 if name=="baseline" else sum(v.numel() for v in model.head.parameters()),
                "eager":measure(eager,x),"captured":measure(captured,x),"max_output_difference":difference,"checked_images":3,
                "capture_build_seconds":captured.build_seconds,
                "scope":"Full frozen RGB, optional priors/calibration/context/H and refiner, validation and owned output; synchronized resident-input wall time; batch1"})
            print("REFINEMENT_RUNTIME",cost[-1],flush=True)
            del captured;torch.cuda.empty_cache()
    write(result/"full_pipeline_cost.json",cost)
    # Fixed first development sample per subset, never chosen for attractive scores.
    for i in chosen:
        x,y=dev.full([i]);images=[("DEV input",x[0]),("target",y[0])]
        with torch.inference_mode():
            for name,model in models.items():images.append((name,model(x).float().clamp(0,1)[0]))
        im=Image.new("RGB",(512*len(images),540),"white");draw=ImageDraw.Draw(im)
        for j,(label,value) in enumerate(images):im.paste(panel_image(value),(j*512,28));draw.text((j*512+5,7),label,fill="black")
        im.save(result/("DEVELOPMENT_"+dev.meta[i]["subset"]+".png"))
    # Actual odd-size CPU, GPU and captured public-file inference.
    odd=result/"DEVELOPMENT_odd_input.png";Image.open(dev.meta[chosen[0]]["hazy"]).convert("RGB").resize((129,133)).save(odd)
    for device,execution in [("cpu","eager"),("cuda","eager"),("cuda","captured")]:
        subprocess.run([sys.executable,"scripts/dehazing_refine_tools/predict.py","--weights",str(out/"models/prior/best.pth"),
            "--image",str(odd),"--output",str(result/("DEVELOPMENT_odd_"+device+"_"+execution+".png")),"--device",device,"--execution",execution],cwd=ROOT,check=True)
    # Full actual PNG file path; no test images or labels used.
    io=[]
    for name,model in models.items():
        x,_=dev.full([chosen[0]]);src=Path(dev.meta[chosen[0]]["hazy"])
        for execution in ["eager","captured"]:
            runner=Eager(model) if execution=="eager" else Captured(model,x);times=[]
            for j in range(8):
                dest=result/("TIMING_"+name+"_"+execution+"_"+str(j)+".png");assert not dest.exists()
                torch.cuda.synchronize();t=time.perf_counter()
                arr=np.asarray(Image.open(src).convert("RGB")).copy()
                value=torch.tensor(arr,device="cuda").permute(2,0,1)[None].float()/255
                pred=runner(value);panel_image(pred[0]).save(dest);torch.cuda.synchronize()
                times.append((time.perf_counter()-t)*1000)
            io.append({"mode":name,"execution":execution,"size":[512,512],"p50_ms":float(np.median(times)),"p95_ms":float(np.percentile(times,95)),
                "scope":"Actual warmed PNG read/decode/normalize/H2D/full pipeline/D2H/quantize/PNG encode/write; excludes model/capture construction, fsync and network"})
            del runner;torch.cuda.empty_cache()
    write(result/"file_to_file_cost.json",io)
    write(result/"COMPLETE.json",{"all_checks_pass":True,"test_evaluated":False,"development_pairs":len(dev.meta),
        "same_training_streams":streams,"source_sha256":protocol["source_sha256"],"extra_sources":{str(Path(__file__).relative_to(ROOT)):digest(__file__)},
        "frozen_rgb_and_guide_parent_files_unchanged":True})
    print("REFINEMENT_REVIEW_COMPLETE",gates,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(a.config)
