import argparse,csv,json,sys,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import read,write,digest,seed_all,load_own,metric_rows
from scripts.dehazing_grouped.data import NativePairs,SUBSETS,sources
from scripts.dehazing_grouped.run import aggregate
from scripts.dehazing_runtime.inference import EagerDehazer,CapturedDehazer
MODES=["rgb","rgb_h","fixed_h","dynamic_h"]
def timing(runner,x):
    with torch.inference_mode():
        for _ in range(8):runner(x)
        torch.cuda.synchronize();values=[]
        for _ in range(40):
            t=time.perf_counter();runner(x);torch.cuda.synchronize();values.append((time.perf_counter()-t)*1000)
    return {"p50_ms":float(np.median(values)),"p95_ms":float(np.percentile(values,95))}
def image(x):return Image.fromarray((x.detach().cpu().clamp(0,1).permute(1,2,0).numpy()*255).round().astype("uint8"))
def main(config):
    cfg=read(config);out=Path(cfg["output"])
    for _ in range(720):
        state=read(out/"status.json")
        if state["status"]=="failed":raise RuntimeError(state)
        if state["status"]=="complete":break
        time.sleep(5)
    else:raise TimeoutError("Training did not complete")
    result=out/"review";result.mkdir(exist_ok=True)
    if (result/"COMPLETE.json").exists():return
    seed_all(cfg["seed"]);assert read(out/"protocol.json")["source_sha256"]==sources()
    split=read(out/"split_manifest.json");groups={s:{m["group_id"] for m in v} for s,v in split.items()}
    assert not(groups["train"]&groups["development"] or groups["train"]&groups["test"] or groups["development"]&groups["test"])
    assert not read(out/"rotation_flip_overlap_audit.json")["cross_partition_rotated_flipped_pairs"]
    freeze=read(out/"TEST_FREEZE.json");summary=read(out/"heldout_test/summary.json");raw={}
    for mode in ["identity"]+MODES:
        rows=list(csv.DictReader((out/"heldout_test"/(mode+"_per_image.csv")).open()))
        for r in rows:
            for key in ["psnr","ssim","mae"]:r[key]=float(r[key])
        recomputed=aggregate(rows)
        assert recomputed==summary[mode],mode
        raw[mode]=rows
        if mode!="identity":
            assert digest(out/"models"/mode/"best.pth")==freeze["models"][mode]
            assert digest(out/"models"/mode/"best.pth")==read(out/"models"/mode/"COMPLETE.json")["best_sha256"]
    streams={m:read(out/"models"/m/"COMPLETE.json")["training_stream_digest"] for m in MODES};assert len(set(streams.values()))==1
    comparison={}
    for mode in ["rgb_h","fixed_h","dynamic_h"]:
        rng=np.random.default_rng(cfg["seed"]+123);by={}
        for sub in SUBSETS:
            base={}
            for r in raw["rgb"]:
                if r["subset"]==sub:base.setdefault(r["group_id"],[]).append(r["psnr"])
            guided={}
            for r in raw[mode]:
                if r["subset"]==sub:guided.setdefault(r["group_id"],[]).append(r["psnr"])
            by[sub]=np.array([np.mean(guided[g])-np.mean(base[g]) for g in sorted(base)])
        boot=np.array([np.mean([rng.choice(v,len(v),replace=True).mean() for v in by.values()]) for _ in range(2000)])
        comparison[mode]={"macro_group_psnr_difference_db":float(np.mean([v.mean() for v in by.values()])),
            "stratified_content_group_bootstrap_95":np.quantile(boot,[.025,.975]).tolist(),
            "scope":"single fixed training seed; exact-clear-content groups only; does not include training-seed or geographic uncertainty"}
    write(result/"paired_group_comparisons.json",comparison)
    data=NativePairs(out,"cuda",256,"test")
    chosen=[next(i for i,m in enumerate(data.meta) if m["subset"]==sub) for sub in SUBSETS]
    panels={i:[("HELDOUT input",data.full([i])[0][0]),("target",data.full([i])[1][0])] for i in chosen}
    costs=[];clear_scores={}
    for mode in MODES:
        ck=load_own(out/"models"/mode/"best.pth")
        with torch.inference_mode():
            eager=EagerDehazer(ck,"cuda",False)
            clear=[]
            for sub in SUBSETS:
                ids=[];seen=set()
                for i,m in enumerate(data.meta):
                    if m["subset"]==sub and m["group_id"] not in seen:
                        seen.add(m["group_id"]);ids.append(i)
                        if len(ids)==16:break
                for i in ids:
                    x,y=data.full([i],True);p=eager(x);ps,ss,ma=metric_rows(p,y)
                    clear.append({"id":data.meta[i]["id"],"subset":sub,"mae":float(ma[0]),"psnr":float(ps[0]),"ssim":float(ss[0])})
            clear_scores[mode]={"subset_macro_mae":float(np.mean([np.mean([r["mae"] for r in clear if r["subset"]==s]) for s in SUBSETS])),"per_case":clear}
            for i in chosen:
                x,_=data.full([i]);panels[i].append((mode,eager(x)[0]))
        for size in [256,512]:
            x,_=data.full([chosen[0]])
            if size==256:x=x[:,:,128:384,128:384].contiguous()
            # Use FP32 for BOTH sizes and ALL controls; match test quality precision.
            eager=EagerDehazer(ck,"cuda",False);captured=CapturedDehazer(ck,x,False)
            difference=0.
            with torch.inference_mode():
                for i in chosen:
                    value,_=data.full([i])
                    if size==256:value=value[:,:,128:384,128:384].contiguous()
                    a=eager(value);b=captured(value);difference=max(difference,float((a-b).abs().max()))
            assert difference<=1e-6,(mode,size,difference)
            held=captured(x);saved=held.clone();captured(x*.5);assert torch.equal(held,saved)
            costs.append({"mode":mode,"size":size,"precision":"FP32","parameters":sum(p.numel() for p in eager.pipe.parameters()),
                "eager":timing(eager,x),"captured":timing(captured,x),"max_output_abs_difference":difference,
                "tested_images":len(chosen),"build_seconds":captured.build_seconds,
                "scope":"Full validated hazy RGB to restored RGB, including priors/calibration/context/H and output ownership; synchronized resident-input wall time; batch1"})
            print("GROUPED_RUNTIME",costs[-1],flush=True)
            del eager,captured;torch.cuda.empty_cache()
    for i,values in panels.items():
        w=h=512;im=Image.new("RGB",(w*len(values),h+28),"white");draw=ImageDraw.Draw(im)
        for j,(name,p) in enumerate(values):im.paste(image(p),(j*w,28));draw.text((j*w+5,7),name,fill="black")
        im.save(result/("HELDOUT_"+data.meta[i]["subset"]+".png"))
    write(result/"full_pipeline_cost.json",costs);write(result/"heldout_clear_condition.json",clear_scores)
    # Verify public file inference against native heldout-size expectations, without using labels as input.
    i=chosen[0];m=data.meta[i]
    for execution in ["eager","captured"]:
        import subprocess
        subprocess.run([sys.executable,"scripts/dehazing_runtime/predict.py","--weights",str(out/"models/dynamic_h/best.pth"),
            "--image",m["hazy"],"--output",str(result/("HELDOUT_dynamic_"+execution+".png")),"--fp32","--execution",execution],cwd=ROOT,check=True)
    write(result/"COMPLETE.json",{"independent_summary_recompute":True,"clear_groups_disjoint":True,"four_training_streams_identical":streams,
        "frozen_models_unchanged":True,"source_sha256":{str(Path(__file__).relative_to(ROOT)):digest(__file__)},
        "official_split_failure_retained":True,"limitations":"one seed; unknown parent-crop geography; regrouped dataset, not original official split"})
    print("GROUPED_REVIEW_COMPLETE",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(a.config)
