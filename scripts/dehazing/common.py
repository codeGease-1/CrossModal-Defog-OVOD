import hashlib,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,p)
def digest(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
def save_checkpoint(path,obj):
    p=Path(path);tmp=p.with_name(p.name+".tmp")
    torch.save(obj,tmp);os.replace(tmp,p)
def rng_state():
    return {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),
            "cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
def restore_rng(s):
    random.setstate(s["python"]);np.random.set_state(s["numpy"]);torch.set_rng_state(s["torch"])
    if s["cuda"] is not None:torch.cuda.set_rng_state_all(s["cuda"])
def sources():
    paths=list((ROOT/"scripts/dehazing").glob("*.py"))+list((ROOT/"src/models/dehazing").glob("*.py"))
    paths += list((ROOT/"src/models/haze_density").glob("*.py"))
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}
def charbonnier(pred,truth):return ((pred.float()-truth.float()).square()+1e-6).sqrt().mean()
def ssim(pred,truth):
    pred=pred.float();truth=truth.float()
    if min(pred.shape[-2:])<11:raise ValueError("SSIM needs at least 11x11 pixels")
    axis=torch.arange(11,device=pred.device,dtype=torch.float32)-5
    g=torch.exp(-axis.square()/(2*1.5**2));g=g/g.sum()
    kernel=(g[:,None]*g[None,:])[None,None].expand(pred.shape[1],1,11,11)
    def avg(x):return F.conv2d(x,kernel,groups=pred.shape[1])
    mx,my=avg(pred),avg(truth)
    vx,vy=avg(pred.square())-mx.square(),avg(truth.square())-my.square()
    cov=avg(pred*truth)-mx*my
    score=((2*mx*my+.01**2)*(2*cov+.03**2))/((mx.square()+my.square()+.01**2)*(vx+vy+.03**2))
    return score.mean((1,2,3))
def metric_rows(pred,truth):
    x=pred.float().clamp(0,1);y=truth.float()
    mse=(x-y).square().mean((1,2,3)).clamp_min(1e-12)
    return -10*torch.log10(mse),ssim(x,y),(x-y).abs().mean((1,2,3))
def load_own(path,device="cpu"):
    # Only load checkpoints created by this pipeline, never arbitrary downloaded pickle files.
    return torch.load(path,map_location=device,weights_only=False)
