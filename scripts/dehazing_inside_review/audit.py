import argparse,csv,json,sys,time,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from PIL import Image
from scripts.dehazing_inside.experiment import *
from src.models.haze_density.captured_inference import validate_rgb

def timed(fn,n=12):
    for _ in range(3):fn()
    torch.cuda.synchronize();v=[]
    for _ in range(n):
        st=time.perf_counter();fn();torch.cuda.synchronize();v.append((time.perf_counter()-st)*1000)
    return {"p50_ms":float(np.percentile(v,50)),"p95_ms":float(np.percentile(v,95)),"repetitions":n}

def main(cfg):
    out=Path(cfg["output"])
    for _ in range(1440):
        if (out/"status.json").exists():
            s=read(out/"status.json")
            if s["status"]=="failed":raise RuntimeError(s)
            if s["status"]=="complete":break
        time.sleep(5)
    else:raise TimeoutError()
    review=out/"review";review.mkdir();seed_all(42)
    p=read(out/"protocol.json");assert p["sources"]==hashes()
    dev=data(cfg,"development");models={"baseline":baseline(cfg)}
    for d in sorted((out/"models").glob("*")) if (out/"models").exists() else []:
        c=read(d/"COMPLETE.json");assert digest(d/"best.pth")==c["best_sha256"] and digest(d/"latest.pth")==c["latest_sha256"]
        models[d.name]=load_model(load_own(d/"best.pth"))
    results={};cost=[];filecost=[]
    with torch.inference_mode():
        for name,m in models.items():
            rows=[];clear=evaluate(m,dev,True)
            for start in range(0,len(dev.meta),4):
                ids=list(range(start,min(start+4,len(dev.meta))));x,y=dev.full(ids);z=m(x).float().clamp(0,1)
                ps,ss,ma=metric_rows(z,y);bias=(z-y).mean((2,3))
                for j,i in enumerate(ids):
                    meta=dev.meta[i];rows.append(dict(id=meta["id"],subset=meta["subset"],group_id=meta["group_id"],
                        psnr=float(ps[j]),ssim=float(ss[j]),mae=float(ma[j]),
                        global_color_bias_energy=float(bias[j].square().mean())))
            results[name]={"development":aggregate(rows),"clear":aggregate(clear)}
            csv_write(review/(name+"_development.csv"),rows);csv_write(review/(name+"_clear.csv"),clear)
            if name!="baseline":
                saved=read(out/"models"/name/"summary.json")
                assert abs(saved["development"]["subset_macro"]["group_psnr"]-results[name]["development"]["subset_macro"]["group_psnr"])<1e-4
                a=read(out/"models"/name.replace("prior","rgb")/"COMPLETE.json")
                b=read(out/"models"/name.replace("rgb","prior")/"COMPLETE.json")
                assert a["stream_digest"]==b["stream_digest"]
            # Public eager inference includes validation, all modules, output clamping.
            def infer(x):
                validate_rgb(x)
                return m(x).float().clamp(0,1)
            for size in [256,512]:
                x,_=dev.full([0]);x=x[...,:size,:size].contiguous(memory_format=torch.channels_last)
                t=timed(lambda:infer(x))
                cost.append(dict(model=name,size=size,precision="FP32",all_parameters=sum(v.numel() for v in m.parameters()),
                    scope="Batch1 validated resident RGB through full eager pipeline and clamp, synchronized wall time; excludes model loading and file I/O",**t))
            # Fixed first development example in each subset, no visual selection.
            for sub in SUBSETS:
                i=next(i for i,v in enumerate(dev.meta) if v["subset"]==sub);x,y=dev.full([i]);z=infer(x)
                arr=lambda a:np.rint(a[0].permute(1,2,0).cpu().numpy().clip(0,1)*255).astype(np.uint8)
                Image.fromarray(np.concatenate([arr(x),arr(y),arr(z)],1)).save(review/("DEVELOPMENT_"+name+"_"+sub+".png"))
            x,_=dev.full([0]);x=x[...,:129,:133];z=infer(x);assert z.shape==x.shape and bool(torch.isfinite(z).all())
            if name!="baseline":
                ck=load_own(out/"models"/name/"best.pth");cpu=load_model(ck,"cpu")
                diff=float((cpu(x.cpu()).clamp(0,1)-z.cpu()).abs().max());assert diff<2e-4,diff
                write(review/(name+"_cpu_gpu_odd.json"),{"size":[129,133],"max_abs":diff,"threshold":2e-4})
                del cpu
            # Time an actual warmed PNG path; includes host/device transfers and writing.
            input_file=review/"io_input.png"
            Image.fromarray(np.rint(dev.full([0])[0][0].permute(1,2,0).cpu().numpy()*255).astype(np.uint8)).save(input_file)
            output_file=review/("io_"+name+".png")
            def io():
                xx=np.array(Image.open(input_file).convert("RGB"),copy=True)
                xx=torch.from_numpy(xx).permute(2,0,1)[None].float().cuda()/255
                zz=infer(xx)[0].permute(1,2,0).cpu().numpy()
                Image.fromarray(np.rint(zz*255).astype(np.uint8)).save(output_file)
            t=timed(io,8);filecost.append(dict(model=name,size=512,scope="PNG read/decode/H2D/full eager/D2H/encode/write; excludes model load, fsync and network",**t))
    write(review/"results.json",results);write(review/"full_pipeline_cost.json",cost);write(review/"file_to_file_cost.json",filecost)
    write(review/"COMPLETE.json",{"recomputed_all_selected_dev_scores":True,"same_streams":True,"odd_CPU_GPU_checked":True,
        "test_evaluated":False,"training_sources_unchanged":hashes()==p["sources"]})
    print("AUDIT_COMPLETE",results,flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--config",required=True);main(read(a.parse_args().config))
