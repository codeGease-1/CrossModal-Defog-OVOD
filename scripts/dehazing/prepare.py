import argparse,concurrent.futures,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import read,write,digest,sources
from scripts.dehazing.data import procedural,synthesize,to_tensor
import torch

def main(cfg):
    out=Path(cfg["output"]);out.mkdir(parents=True,exist_ok=True);cache=out/"cache";cache.mkdir(exist_ok=True)
    protocol=out/"protocol.json"
    if protocol.exists():
        assert read(protocol)["config"]==cfg,"Frozen protocol changed"
        assert read(protocol)["source_sha256"]==sources(),"Source changed; use a new run directory"
        return
    data=Path(cfg["dataset"])
    items=[]
    for subset in ["RSHaze_G","RSHaze_L","RSHaze_S"]:
        cd=data/subset/"train/cleanpng";hd=data/subset/"train/synhazypng"
        names=sorted(p.name for p in cd.glob("*.png"))
        assert set(names)=={p.name for p in hd.glob("*.png")},"Unpaired training files"
        for name in names:items.append({"subset":subset,"filename":name,"clear":str(cd/name),"hazy":str(hd/name),"source_group":"RSHaze_plus_unresolved_geography"})
    def scan(item):
        with Image.open(item["clear"]) as im:
            a=np.asarray(im.convert("RGB"));sz=im.size
            pixel=hashlib.sha256(a.tobytes()).hexdigest()
            y=np.asarray(im.convert("RGB").resize((cfg["cache_size"],)*2,Image.Resampling.BICUBIC)).copy()
        with Image.open(item["hazy"]) as im:
            assert im.size==sz,item
            x=np.asarray(im.convert("RGB").resize((cfg["cache_size"],)*2,Image.Resampling.BICUBIC)).copy()
        return dict(item,pixel_sha256=pixel,source_size=sz),x,y
    n=len(items);size=cfg["cache_size"]
    xx=np.lib.format.open_memmap(cache/"train_hazy.npy",mode="w+",dtype="uint8",shape=(n,size,size,3))
    yy=np.lib.format.open_memmap(cache/"train_clean.npy",mode="w+",dtype="uint8",shape=(n,size,size,3))
    manifest=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for i,(meta,x,y) in enumerate(pool.map(scan,items)):
            manifest.append(meta);xx[i]=x;yy[i]=y
            if (i+1)%1000==0:print("CACHE",i+1,n,flush=True)
    xx.flush();yy.flush();del xx,yy
    groups={}
    for m in manifest:groups.setdefault(m["pixel_sha256"],[]).append(m["subset"]+"/"+m["filename"])
    write(out/"train_manifest.json",manifest)
    write(out/"data_audit.json",{"train_pairs":n,"duplicate_clean_groups":[v for v in groups.values() if len(v)>1],
         "official_test":"not loaded, scored, selected on, or used for calibration",
         "real_split":"all RSHaze official train belongs to one conservative source supergroup; no real train/development split",
         "warning":"same-original crop mapping absent; real held-out generalization is not established"})
    dev=[];ds=cfg["development_seed"]
    for i in range(cfg["development_scenes"]):
        clean=procedural(ds+i,size)
        for condition in ["linear_srgb","display_rgb","clear"]:
            gen=torch.Generator().manual_seed(ds+i+50000)
            truth=to_tensor(clean[None],"cpu")
            x,h=synthesize(truth,gen,"linear_srgb" if condition=="clear" else condition,False)
            if condition=="clear":x=truth;h=torch.zeros_like(h)
            dev.append({"id":f"procedural_{ds+i}_{condition}","scene":f"procedural_{ds+i}","condition":condition,
                        "clear":truth.numpy()[0],"hazy":x.numpy()[0],"H":h.numpy()[0]})
    np.savez(cache/"development.npz",hazy=np.stack([d["hazy"] for d in dev]),clean=np.stack([d["clear"] for d in dev]),H=np.stack([d["H"] for d in dev]))
    write(out/"development_manifest.json",[{k:v for k,v in d.items() if k not in ["hazy","clear","H"]} for d in dev])
    base=__import__("subprocess").check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    write(protocol,{"config":cfg,"base_commit":base,"source_sha256":sources(),"data":{
        "training":"official RSHaze training pairs only; all geographic origins conservatively grouped",
        "development":"independently generated artificial originals; cross-domain engineering reference, not a real-image validation set",
        "confirmation":"none; official test images remain untouched",
        "guidance":"new restricted estimator trained on train-source clean images with explicitly generated scalar t/A; never use supplied trans/air PNG as unverified truth"},
        "environment":{"torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0)},
        "budget":{"guidance_steps_per_model":cfg["guidance_steps"],"dehazing_steps_per_model":cfg["steps"],"seeds":[cfg["seed"]]},
        "inference":"hazy RGB only; clear images and synthetic t/A are training-only"})
    print("PREPARED",n,"pairs",len(dev),"independent procedural development cases",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(read(a.config))
