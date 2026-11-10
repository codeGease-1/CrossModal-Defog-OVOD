import argparse,csv,io,time,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import *
from scripts.dehazing.predict import Pipeline

def write_csv(path,rows):
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def png(a):
    return Image.fromarray((a.detach().cpu().clamp(0,1).permute(1,2,0).numpy()*255).round().astype("uint8"))
def benchmark(pipe,size,amp,channels_last):
    pipe.amp=amp;pipe.channels_last=channels_last
    pipe.network.to(memory_format=torch.channels_last if channels_last else torch.contiguous_format)
    x=torch.full((1,3,size,size),.5,device="cuda")
    torch.cuda.synchronize();resident=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(10):pipe(x)
        torch.cuda.synchronize();times=[]
        for _ in range(30):
            start=time.perf_counter();pipe(x);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
    return {"size":size,"precision":"bf16" if amp else "fp32","layout":"channels_last" if channels_last else "contiguous",
            "resident_input_full_pipeline_wall_p50_ms":float(np.median(times)),"p95_ms":float(np.percentile(times,95)),
            "resident_allocated_bytes":resident,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
            "scope":"input validation, frozen guide including priors/calibration/context, complete restoration and clamp; batch=1; warm resident input; wall time synchronized"}
def png_time(pipe):
    buf=io.BytesIO();Image.fromarray(np.full((256,256,3),128,dtype="uint8")).save(buf,format="PNG");raw=buf.getvalue();times=[]
    with torch.inference_mode():
        for _ in range(12):
            torch.cuda.synchronize();start=time.perf_counter()
            arr=np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).copy()
            x=torch.from_numpy(arr).permute(2,0,1)[None].cuda().float()/255
            y=pipe(x);image=png(y[0]);output=io.BytesIO();image.save(output,format="PNG")
            torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
    return {"size":256,"png_decode_to_png_encode_p50_ms":float(np.median(times)),
            "scope":"PNG bytes decode, normalization, transfers, full pipeline, output quantization and PNG bytes encode; excludes filesystem/network IO"}
def main(cfg):
    out=Path(cfg["output"]);dest=out/"evaluation"
    assert read(out/"protocol.json")["source_sha256"]==sources()
    if (dest/"COMPLETE.json").exists():return
    dest.mkdir(exist_ok=True)
    data=np.load(out/"cache/development.npz");meta=read(out/"development_manifest.json")
    rows=[];summary={};cost=[];predictions={}
    for mode in ["identity","rgb","rgb_h","fixed_h","dynamic_h"]:
        pipe=None if mode=="identity" else Pipeline(load_own(out/"models"/mode/"best.pth"))
        pvalues=[]
        with torch.inference_mode():
            for k,m in enumerate(meta):
                x=torch.tensor(data["hazy"][k:k+1],device="cuda");y=torch.tensor(data["clean"][k:k+1],device="cuda")
                pred=x if pipe is None else pipe(x)
                ps,ss,ma=metric_rows(pred,y)
                rows.append(dict(m,mode=mode,psnr=float(ps[0]),ssim=float(ss[0]),mae=float(ma[0])))
                pvalues.append(pred.cpu()[0])
        predictions[mode]=pvalues
        summary[mode]={}
        for condition in ["linear_srgb","display_rgb","clear"]:
            these=[r for r in rows if r["mode"]==mode and r["condition"]==condition]
            summary[mode][condition]={key:float(np.mean([r[key] for r in these])) for key in ["psnr","ssim","mae"]}
        if pipe is not None:
            ref=[];approx=[]
            with torch.inference_mode():
                for k in range(len(meta)):
                    x=torch.tensor(data["hazy"][k:k+1],device="cuda")
                    pipe.amp=False;a=pipe(x);pipe.amp=cfg["amp"];b=pipe(x)
                    y=torch.tensor(data["clean"][k:k+1],device="cuda")
                    pa,sa,_=metric_rows(a,y);pb,sb,_=metric_rows(b,y)
                    ref.append(float(pa[0]));approx.append({"max_output_abs_difference":float((a-b).abs().max()),"psnr_difference":float(pb[0]-pa[0]),"ssim_difference":float(sb[0]-sa[0])})
            total=sum(p.numel() for p in pipe.parameters())
            for size in [256,512]:
                for amp,layout in [(False,False),(cfg["amp"],True)]:
                    cost.append(dict(mode=mode,all_network_parameters=total,**benchmark(pipe,size,amp,layout)))
            pipe.amp=cfg["amp"];pipe.channels_last=True;pipe.network.to(memory_format=torch.channels_last)
            write(dest/(mode+"_execution_quality.json"),{"scope":"all procedural development cases; same weights FP32 vs BF16; not numerical equivalence",
                "max_output_abs_difference":max(v["max_output_abs_difference"] for v in approx),
                "mean_psnr_difference_db":float(np.mean([v["psnr_difference"] for v in approx])),
                "worst_psnr_difference_db":min(v["psnr_difference"] for v in approx),
                "mean_ssim_difference":float(np.mean([v["ssim_difference"] for v in approx])),
                "png_path":png_time(pipe)})
            del pipe;torch.cuda.empty_cache()
        print("EVALUATED",mode,summary[mode],flush=True)
    write_csv(dest/"per_case.csv",rows);write(dest/"summary.json",summary);write(dest/"full_inference_cost.json",cost)
    diffs={}
    for mode in ["rgb_h","fixed_h","dynamic_h"]:
        values=[]
        for scene in sorted({m["scene"] for m in meta}):
            base=np.mean([r["psnr"] for r in rows if r["mode"]=="rgb" and r["scene"]==scene and r["condition"]!="clear"])
            val=np.mean([r["psnr"] for r in rows if r["mode"]==mode and r["scene"]==scene and r["condition"]!="clear"])
            values.append(float(val-base))
        rng=np.random.default_rng(cfg["seed"]+111)
        boot=np.array([np.mean(rng.choice(values,len(values),replace=True)) for _ in range(2000)])
        diffs[mode]={"mean_psnr_difference_db":float(np.mean(values)),"scene_bootstrap_95_interval":np.quantile(boot,[.025,.975]).tolist(),
                     "scope":"fixed one training seed and artificial development originals; not confirmation or real-image generalization"}
    write(dest/"paired_development_comparison.json",diffs)
    # Fixed first two artificial originals in all conditions; never select attractive cases.
    for k,m in enumerate(meta[:6]):
        panels=[("Input",torch.tensor(data["hazy"][k])),("Target",torch.tensor(data["clean"][k]))]+[(name,predictions[name][k]) for name in ["rgb","rgb_h","fixed_h","dynamic_h"]]
        width=data["hazy"].shape[-1];height=data["hazy"].shape[-2];im=Image.new("RGB",(width*len(panels),height+24),"white");draw=ImageDraw.Draw(im)
        for j,(title,a) in enumerate(panels):im.paste(png(a),(j*width,24));draw.text((j*width+5,5),title,fill="black")
        im.save(dest/(m["id"]+".png"))
    # Actual paired training-fit illustrations and metrics, explicitly not validation.
    audit=read(out/"train_manifest.json");chosen=[next(i for i,m in enumerate(audit) if m["subset"]==s) for s in ["RSHaze_G","RSHaze_L","RSHaze_S"]]
    real_x=np.load(out/"cache/train_hazy.npy",mmap_mode="r");real_y=np.load(out/"cache/train_clean.npy",mmap_mode="r");real_rows=[]
    for idx in chosen:
        x=torch.tensor(real_x[idx].copy(),device="cuda").permute(2,0,1)[None].float()/255
        y=torch.tensor(real_y[idx].copy(),device="cuda").permute(2,0,1)[None].float()/255
        panels=[("TRAIN input",x[0]),("TRAIN target",y[0])]
        for mode in ["identity","rgb","rgb_h","fixed_h","dynamic_h"]:
            if mode=="identity":pred=x
            else:
                pipe=Pipeline(load_own(out/"models"/mode/"best.pth"))
                with torch.inference_mode():pred=pipe(x)
                del pipe
            ps,ss,ma=metric_rows(pred,y)
            real_rows.append({"subset":audit[idx]["subset"],"filename":audit[idx]["filename"],"mode":mode,"psnr":float(ps[0]),"ssim":float(ss[0]),"mae":float(ma[0]),"scope":"TRAINING_FIT_NOT_VALIDATION"})
            if mode!="identity":panels.append((mode,pred[0]))
        w=x.shape[-1];h=x.shape[-2];im=Image.new("RGB",(w*len(panels),h+24),"white");draw=ImageDraw.Draw(im)
        for j,(title,a) in enumerate(panels):im.paste(png(a),(j*w,24));draw.text((j*w+5,5),title,fill="black")
        im.save(dest/("TRAINING_FIT_"+audit[idx]["subset"]+".png"))
    write_csv(dest/"training_fit_examples.csv",real_rows)
    write(dest/"COMPLETE.json",{"all_modes_complete":True,"real_test_scored":False,"fresh_confirmation_scenes":0,"trained_seeds":[cfg["seed"]]})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(read(a.config))
