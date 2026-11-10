import argparse,time,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import read,write,load_own,seed_all
from scripts.dehazing_runtime.inference import EagerDehazer,CapturedDehazer
def main(config):
    cfg=read(config);out=Path(cfg["output"])
    for _ in range(720):
        if (out/"review/COMPLETE.json").exists():break
        if read(out/"status.json").get("status")=="failed":raise RuntimeError(read(out/"status.json"))
        time.sleep(5)
    else:raise TimeoutError("Review incomplete")
    dest=out/"review/file_io_timings";dest.mkdir(exist_ok=True)
    if (dest/"summary.json").exists():return
    seed_all(42);meta=read(out/"split_manifest.json")["test"];path=Path(meta[0]["hazy"])
    a=np.asarray(Image.open(path).convert("RGB")).copy();example=torch.tensor(a,device="cuda").permute(2,0,1)[None].float()/255
    rows=[]
    for mode in ["rgb","rgb_h","fixed_h","dynamic_h"]:
        ck=load_own(out/"models"/mode/"best.pth")
        for execution in ["eager","captured"]:
            torch.cuda.synchronize();start=time.perf_counter()
            runner=EagerDehazer(ck,"cuda",False) if execution=="eager" else CapturedDehazer(ck,example,False)
            torch.cuda.synchronize();construction=time.perf_counter()-start
            times=[]
            with torch.inference_mode():
                runner(example);torch.cuda.synchronize()
                for i in range(12):
                    target=dest/(mode+"_"+execution+"_"+str(i)+".png")
                    if target.exists():raise FileExistsError(target)
                    torch.cuda.synchronize();start=time.perf_counter()
                    arr=np.asarray(Image.open(path).convert("RGB")).copy()
                    x=torch.from_numpy(arr).to("cuda").permute(2,0,1)[None].float()/255
                    p=runner(x);rgb=(p[0].permute(1,2,0).cpu().numpy()*255).round().clip(0,255).astype("uint8")
                    Image.fromarray(rgb).save(target);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
            rows.append({"mode":mode,"execution":execution,"size":[512,512],"precision":"FP32","p50_ms":float(np.median(times)),
                "p95_ms":float(np.percentile(times,95)),"runner_construction_seconds_excluding_checkpoint_read":construction,
                "scope":"actual warmed-file read+PNG decode+normalize+H2D+full inference+D2H+quantize+PNG encode+file write; excludes checkpoint loading and fsync/durable storage/network latency",
                "source_id":meta[0]["id"]})
            del runner;torch.cuda.empty_cache()
    write(dest/"summary.json",rows);print("FILE_TO_FILE_COST_COMPLETE",rows,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(a.config)
