from pathlib import Path
import hashlib,json,collections
import numpy as np
import torch
from scripts.dehazing.common import read,write,digest,sources as base_sources
from scripts.dehazing.data import synthesize
ROOT=Path(__file__).resolve().parents[2]
SUBSETS=["RSHaze_G","RSHaze_L","RSHaze_S"]
def sources():
    result=base_sources()
    for folder in ["scripts/dehazing_grouped","scripts/dehazing_runtime"]:
        result.update({str(p.relative_to(ROOT)):digest(p) for p in (ROOT/folder).glob("*.py")})
    return result
def prepare(cfg):
    out=Path(cfg["output"]);out.mkdir(parents=True,exist_ok=True);source=Path(cfg["native_cache_source"])
    if (out/"split_manifest.json").exists():return
    items=[]
    for split in ["train","test"]:
        for k,m in enumerate(read(source/(split+"_manifest.json"))):
            items.append(dict(m,cache_split=split,cache_index=k,group_id=m["clean_pixel_sha256"]))
    bygroup=collections.defaultdict(list)
    for m in items:bygroup[m["group_id"]].append(m)
    families=collections.defaultdict(list)
    for gid,entries in bygroup.items():families["+".join(sorted({m["subset"] for m in entries}))].append(gid)
    assignments={};rng=np.random.default_rng(cfg["split_seed"])
    for family,gids in sorted(families.items()):
        gids=np.array(sorted(gids));rng.shuffle(gids);n=len(gids)
        nd=nt=max(1,int(n*.125)) if n>=3 else 0
        for i,gid in enumerate(gids):assignments[str(gid)]="development" if i<nd else ("test" if i<nd+nt else "train")
    splits={s:[] for s in ["train","development","test"]}
    for m in items:splits[assignments[m["group_id"]]].append(m)
    groups={s:{m["group_id"] for m in entries} for s,entries in splits.items()}
    assert not(groups["train"]&groups["development"] or groups["train"]&groups["test"] or groups["development"]&groups["test"])
    counts={s:{sub:{"pairs":sum(m["subset"]==sub for m in entries),
        "clear_groups":len({m["group_id"] for m in entries if m["subset"]==sub})} for sub in SUBSETS} for s,entries in splits.items()}
    write(out/"split_manifest.json",splits);write(out/"split_audit.json",{"counts":counts,
        "exact_clear_group_intersections_zero":True,"original_official_split_reused":False,
        "motivation":"Original official split has 651 test clear targets repeated in training; filenames and encoded-file hashes miss re-encoded identical pixels.",
        "remaining_limit":"Decoded identical clear images grouped globally; unavailable original-parent crop/geolocation map prevents proving all adjacent crops or geographic regions are disjoint."})
    cache=out/"cache";cache.mkdir(exist_ok=True)
    # Auxiliary H-development uses ONLY new development clear groups, never test groups.
    clearmaps={s:np.load(source/"cache"/(s+"_clean.npy"),mmap_mode="r") for s in ["train","test"]}
    dev=[]
    for sub in SUBSETS:
        seen=set()
        for m in splits["development"]:
            if m["subset"]!=sub or m["group_id"] in seen:continue
            seen.add(m["group_id"])
            y=clearmaps[m["cache_split"]][m["cache_index"],128:384,128:384]
            truth=torch.from_numpy(y.copy()).permute(2,0,1)[None].float()/255
            for condition in ["linear_srgb","display_rgb","clear"]:
                gen=torch.Generator().manual_seed(int(m["group_id"][:8],16))
                x,h=synthesize(truth,gen,"linear_srgb" if condition=="clear" else condition,False)
                if condition=="clear":x=truth;h=torch.zeros_like(h)
                dev.append({"hazy":x.numpy()[0],"clean":truth.numpy()[0],"H":h.numpy()[0]})
            if len(seen)==8:break
    np.savez(cache/"development.npz",**{k:np.stack([d[k] for d in dev]) for k in ["hazy","clean","H"]})
    write(out/"data_provenance.json",{"native_cache":str(source/"cache"),"native_train_manifest_sha256":digest(source/"train_manifest.json"),
        "native_test_manifest_sha256":digest(source/"test_manifest.json"),"archive_identity":read(source/"archive_identity.json"),
        "old_weights":"NONE reused; previous models saw most new holdouts and are ineligible as independent controls."})

class NativePairs:
    def __init__(self,out,device="cuda",patch=256,split="train"):
        self.out=Path(out);self.cfg=read(self.out/"run_config.json");self.meta=read(self.out/"split_manifest.json")[split]
        src=Path(self.cfg["native_cache_source"])/"cache"
        self.x={s:np.load(src/(s+"_hazy.npy"),mmap_mode="r") for s in ["train","test"]}
        self.y={s:np.load(src/(s+"_clean.npy"),mmap_mode="r") for s in ["train","test"]}
        self.device=device;self.patch=patch
        self.groups=[]
        for sub in SUBSETS:
            groups=collections.defaultdict(list)
            for i,m in enumerate(self.meta):
                if m["subset"]==sub:groups[m["group_id"]].append(i)
            assert groups,sub
            self.groups.append(list(groups.values()))
    def indices(self,rng,batch,step):
        return [int(rng.choice(self.groups[(step*batch+j)%3][int(rng.integers(len(self.groups[(step*batch+j)%3])))])) for j in range(batch)]
    def batch_indices(self,indices,rng,clear_fraction=0.):
        xx=[];yy=[];info=[]
        for i in indices:
            m=self.meta[int(i)];top,left=rng.integers(0,512-self.patch+1,2);rotation=int(rng.integers(4));flip=bool(rng.random()<.5);clear=bool(rng.random()<clear_fraction)
            x=self.x[m["cache_split"]][m["cache_index"],top:top+self.patch,left:left+self.patch]
            y=self.y[m["cache_split"]][m["cache_index"],top:top+self.patch,left:left+self.patch]
            x=np.rot90(x,rotation);y=np.rot90(y,rotation)
            if flip:x=x[:,::-1];y=y[:,::-1]
            if clear:x=y
            xx.append(x.copy());yy.append(y.copy());info.append([int(i),int(top),int(left),rotation,int(flip),int(clear)])
        return self.tensor(xx),self.tensor(yy),info
    def tensor(self,values):
        return torch.from_numpy(np.stack(values)).to(self.device).permute(0,3,1,2).float()/255
    def full(self,indices,clean_input=False):
        xx=[];yy=[]
        for i in indices:
            m=self.meta[int(i)];y=self.y[m["cache_split"]][m["cache_index"]];x=y if clean_input else self.x[m["cache_split"]][m["cache_index"]]
            xx.append(x);yy.append(y)
        return self.tensor(xx),self.tensor(yy)

class TrainingPairs(NativePairs):
    def __init__(self,cache,device,patch=256):
        super().__init__(Path(cache).parent,device,patch,"train");self.clear=self.meta
    def batch(self,indices,rng):
        x,y,_=self.batch_indices(indices,rng);return x,y
