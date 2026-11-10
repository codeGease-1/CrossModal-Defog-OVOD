import concurrent.futures,hashlib,json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scripts.dehazing.common import read,write,digest
SUBSETS=["RSHaze_G","RSHaze_L","RSHaze_S"]
def prepare(cfg):
    out=Path(cfg["output"]);cache=out/"cache";cache.mkdir(parents=True,exist_ok=True)
    if (out/"data_ready.json").exists():return
    root=Path(cfg["dataset"]);allmeta={}
    for split in ["train","test"]:
        items=[]
        for subset in SUBSETS:
            clean=root/subset/split/"cleanpng";hazy=root/subset/split/"synhazypng"
            names=sorted(p.name for p in clean.glob("*.png"))
            assert names and set(names)=={p.name for p in hazy.glob("*.png")}
            for name in names:items.append({"id":subset+"_"+split+"_"+Path(name).stem,"subset":subset,"split":split,
                "filename":name,"clean":str(clean/name),"hazy":str(hazy/name)})
        n=len(items)
        xx=np.lib.format.open_memmap(cache/(split+"_hazy.npy"),mode="w+",dtype="uint8",shape=(n,512,512,3))
        yy=np.lib.format.open_memmap(cache/(split+"_clean.npy"),mode="w+",dtype="uint8",shape=(n,512,512,3))
        def load(m):
            x=np.asarray(Image.open(m["hazy"]).convert("RGB")).copy();y=np.asarray(Image.open(m["clean"]).convert("RGB")).copy()
            assert x.shape==y.shape==(512,512,3),m["id"]
            return dict(m,clean_pixel_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
                clean_file_sha256=digest(m["clean"]),hazy_file_sha256=digest(m["hazy"])),x,y
        meta=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for k,(m,x,y) in enumerate(pool.map(load,items)):
                xx[k]=x;yy[k]=y;meta.append(m)
                if (k+1)%1000==0:print("NATIVE_CACHE",split,k+1,n,flush=True)
        xx.flush();yy.flush();del xx,yy
        allmeta[split]=meta;write(out/(split+"_manifest.json"),meta)
    trainhash={m["clean_pixel_sha256"] for m in allmeta["train"]}
    overlaps=[m["id"] for m in allmeta["test"] if m["clean_pixel_sha256"] in trainhash]
    assert not overlaps,"Exact train/test clean-pixel overlap; do not proceed with frozen pretrained guidance"
    write(out/"data_ready.json",{"train_pairs":len(allmeta["train"]),"test_pairs":len(allmeta["test"]),
        "native_size":[512,512],"resize":False,"exact_cross_split_pixel_duplicates":overlaps,
        "grouping":"Use supplied official split without random file subdivision; all known duplicates remain within their supplied split.",
        "limitation":"No original-scene/crop IDs or geolocation. Official split scores are benchmark references, not proof of geographic or parent-scene independence.",
        "test_exposure":"Data qualification and hashes only at preparation; no model scores until checkpoints and protocol freeze."})

class NativePairs:
    def __init__(self,out,device,patch=256):
        self.x=np.load(out/"cache/train_hazy.npy",mmap_mode="r");self.y=np.load(out/"cache/train_clean.npy",mmap_mode="r")
        meta=read(out/"train_manifest.json");self.groups=[np.array([i for i,m in enumerate(meta) if m["subset"]==s]) for s in SUBSETS]
        self.device=device;self.patch=patch
    def batch(self,rng,batch,step,clear_fraction):
        xs=[];ys=[];info=[]
        for j in range(batch):
            group=(step*batch+j)%3;ix=int(rng.choice(self.groups[group]))
            top,left=rng.integers(0,512-self.patch+1,2);k=int(rng.integers(0,4));flip=bool(rng.random()<.5)
            x=self.x[ix,top:top+self.patch,left:left+self.patch];y=self.y[ix,top:top+self.patch,left:left+self.patch]
            x=np.rot90(x,k);y=np.rot90(y,k)
            if flip:x=x[:,::-1];y=y[:,::-1]
            is_clear=bool(rng.random()<clear_fraction)
            if is_clear:x=y
            xs.append(x.copy());ys.append(y.copy());info.append([ix,int(top),int(left),k,int(flip),int(is_clear)])
        def tensor(a):return torch.from_numpy(np.stack(a)).to(self.device).permute(0,3,1,2).float()/255
        return tensor(xs).contiguous(memory_format=torch.channels_last),tensor(ys),info
