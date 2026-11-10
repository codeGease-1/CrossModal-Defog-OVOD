"""Behavioral checks on initialization, guidance ownership, metrics, gradients and disk resume."""
import argparse,sys,tempfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.models.dehazing.compact import build_model
from scripts.dehazing.common import *
def main(out):
    seed_all(42);checks={}
    baseline=build_model(8,False,42);guided=build_model(8,True,42)
    x=torch.rand(2,3,29,35);h=torch.rand(2,1,29,35)
    assert torch.equal(baseline(x),x) and torch.equal(guided(x,h),x)
    checks["identity_initialization_and_odd_sizes"]=True
    with torch.no_grad():baseline.head.weight.fill_(.01);guided.head.weight.copy_(baseline.head.weight)
    assert torch.allclose(baseline(x),guided(x,h),atol=1e-6)
    y=torch.rand_like(x);opt=torch.optim.AdamW(guided.parameters(),lr=.001)
    opt.zero_grad();charbonnier(guided(x,h),y).backward()
    assert guided.stem.weight.grad[:,3:].abs().sum()>0
    checks["predicted_map_can_affect_restoration"]=True
    opt.step()
    with tempfile.TemporaryDirectory(prefix="dehaze_contract_",dir=out) as tmp:
        p=Path(tmp)/"resume.pth";save_checkpoint(p,{"model":guided.state_dict(),"optimizer":opt.state_dict(),"rng":rng_state()})
        target=build_model(8,True,5);other=torch.optim.AdamW(target.parameters(),lr=.001)
        ck=load_own(p);target.load_state_dict(ck["model"]);other.load_state_dict(ck["optimizer"])
        assert torch.equal(target(x,h),guided(x,h))
        for net,optimizer in [(guided,opt),(target,other)]:
            optimizer.zero_grad();charbonnier(net(x,h),y).backward();optimizer.step()
        assert all(torch.equal(a,b) for a,b in zip(guided.state_dict().values(),target.state_dict().values()))
    checks["disk_optimizer_resume_next_update_equal"]=True
    a=torch.full((1,3,16,16),.4);b=torch.full_like(a,.5)
    ps,ss,ma=metric_rows(a,b)
    assert abs(float(ps)-20)<1e-4 and abs(float(ma)-.1)<1e-6
    assert abs(float(ssim(a,a))-1)<1e-6
    # Analytic constant-image SSIM: zero variance and covariance.
    expected=(2*.4*.5+.01**2)/(.4**2+.5**2+.01**2)
    assert abs(float(ss)-expected)<1e-4
    checks["rgb_psnr_and_gaussian_valid_ssim"]=True
    write(Path(out)/"contracts.json",checks);print("CONTRACTS_PASS",checks,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);a=p.parse_args();Path(a.output).mkdir(parents=True,exist_ok=True);main(a.output)
