import argparse,json,subprocess,time,sys,tempfile,csv
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import *
from scripts.dehazing_runtime.inference import EagerDehazer,CapturedDehazer
from src.models.dehazing.compact import build_model

def measure(runner,x):
    with torch.inference_mode():
        for _ in range(8):runner(x)
        torch.cuda.synchronize();times=[]
        for _ in range(40):
            start=time.perf_counter();runner(x);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
    return {"p50_ms":float(np.median(times)),"p95_ms":float(np.percentile(times,95))}
def main(cfg):
    out=Path(cfg["output"])
    for _ in range(120):
        status=read(out/"status.json") if (out/"status.json").exists() else {}
        if status.get("status")=="failed":raise RuntimeError(status)
        if status.get("status")=="complete":break
        time.sleep(5)
    else:raise TimeoutError("Training not complete")
    dest=out/"runtime_checks";dest.mkdir(exist_ok=True)
    if (dest/"COMPLETE.json").exists():return
    seed_all(cfg["seed"])
    data=np.load(out/"cache/development.npz");rows=[];checks={}
    for mode in ["rgb","rgb_h","fixed_h","dynamic_h"]:
        ck=load_own(out/"models"/mode/"best.pth")
        for size in [256,512]:
            example=torch.tensor(data["hazy"][:1],device="cuda")
            if size==512:example=torch.nn.functional.interpolate(example,size=(512,512),mode="bilinear",align_corners=False)
            eager=EagerDehazer(ck);captured=CapturedDehazer(ck,example)
            maxdiff=0.
            with torch.inference_mode():
                count=len(data["hazy"]) if size==256 else 4
                for k in range(count):
                    x=torch.tensor(data["hazy"][k:k+1],device="cuda")
                    if size==512:x=torch.nn.functional.interpolate(x,size=(512,512),mode="bilinear",align_corners=False)
                    a=eager(x);b=captured(x);maxdiff=max(maxdiff,float((a-b).abs().max()))
            tolerance=1e-6 if size==256 else 1e-5
            assert maxdiff<=tolerance,(mode,size,maxdiff)
            held=captured(example);saved=held.clone();captured(example*.5)
            assert torch.equal(held,saved),"Replay mutated previous output"
            for bad in [example[:,:,:-1,:],torch.full_like(example,float("nan"))]:
                try:captured(bad)
                except ValueError:pass
                else:raise AssertionError("Invalid input was accepted")
            rows.append({"mode":mode,"size":size,"all_network_parameters":sum(p.numel() for p in captured.core.parameters()),
                "eager":measure(eager,example),"captured":measure(captured,example),"max_output_difference":maxdiff,
                "tested_images":count,"capture_build_seconds":captured.build_seconds,
                "scope":"full pipeline, validation, static input copy, graph replay, independently owned output; synchronized wall time; batch1; same precision and weights"})
            print("RUNTIME",rows[-1],flush=True)
            del eager,captured;torch.cuda.empty_cache()
        checks[mode]={"input_rejection_and_output_ownership":True,"capture_matches_reference_on_tested_images":True}
    # A real paired tiny training task verifies useful image learning rather than only finite gradients.
    xs=np.load(out/"cache/train_hazy.npy",mmap_mode="r");ys=np.load(out/"cache/train_clean.npy",mmap_mode="r")
    x=torch.tensor(xs[:4,:64,:64].copy(),device="cuda").permute(0,3,1,2).float()/255
    y=torch.tensor(ys[:4,:64,:64].copy(),device="cuda").permute(0,3,1,2).float()/255
    model=build_model(8,False,cfg["seed"]).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001)
    with torch.no_grad():before=float(metric_rows(model(x),y)[0].mean())
    for _ in range(300):
        opt.zero_grad(set_to_none=True);loss=charbonnier(model(x),y);loss.backward();opt.step()
    with torch.no_grad():after=float(metric_rows(model(x),y)[0].mean())
    assert after>before+3,(before,after)
    checks["tiny_real_pair_overfit"]={"before_psnr":before,"after_psnr":after,"updates":300,"scope":"training-only functional check; separate disposable model, not a comparison candidate"}
    streams={mode:read(out/"models"/mode/"COMPLETE.json")["sampled_training_stream_sha256"] for mode in ["rgb","rgb_h","fixed_h","dynamic_h"]}
    assert len(set(streams.values()))==1,streams
    checks["four_restoration_training_streams_identical"]=streams
    write(dest/"full_pipeline_runtime.json",rows);write(dest/"checks.json",checks)
    # Actual file CLI on a training image, CPU+GPU, with odd-size input.
    real=Image.open(read(out/"train_manifest.json")[0]["hazy"]).convert("RGB").resize((129,133))
    inp=dest/"TRAIN_INPUT_odd.png";real.save(inp)
    for device in ["cpu","cuda"]:
        args=[sys.executable,"scripts/dehazing_runtime/predict.py","--weights",str(out/"models/dynamic_h/best.pth"),
              "--image",str(inp),"--output",str(dest/("TRAIN_OUTPUT_"+device+".png")),"--device",device,"--fp32"]
        subprocess.run(args,cwd=ROOT,check=True)
        assert Image.open(dest/("TRAIN_OUTPUT_"+device+".png")).size==(129,133)
    runtime_sources={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/"scripts/dehazing_runtime").glob("*.py")}
    write(dest/"COMPLETE.json",{"all_pass":True,"source_sha256":runtime_sources,"captured_single_caller_fixed_shape":True})
    print("RUNTIME_AND_FILE_INFERENCE_PASS",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(read(a.config))
