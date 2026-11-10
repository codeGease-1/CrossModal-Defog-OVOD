import argparse,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing_refine.common import *
def main(cfg):
    out=Path(cfg["output"]);seed_all(cfg["seed"])
    rgb=refiner(cfg,"rgb");prior=refiner(cfg,"prior")
    assert parameter_digest(rgb.head)==parameter_digest(prior.head)
    x=torch.rand(2,3,65,67,device="cuda")
    with torch.no_grad():
        b=rgb.base(x);a=rgb(x);c,details=prior(x,True)
        assert torch.equal(a,b) and torch.equal(c,b)
        same_guide=prior.guide(x.contiguous(memory_format=torch.channels_last))
        guide_difference=float((same_guide-details["cue"]).abs().max())
        assert guide_difference<2e-5,guide_difference
    frozen=parameter_digest(prior.base);hg=parameter_digest(prior.guide)
    opt=torch.optim.AdamW(prior.head.parameters(),lr=.001)
    y=torch.rand_like(x);opt.zero_grad();charbonnier(prior(x),y).backward()
    assert prior.head[-1].weight.grad.abs().sum()>0
    assert all(v.grad is None for v in prior.base.parameters()) and all(v.grad is None for v in prior.guide.parameters())
    opt.step()
    assert parameter_digest(prior.base)==frozen and parameter_digest(prior.guide)==hg
    with tempfile.TemporaryDirectory(prefix="head_resume_",dir=out) as temp:
        p=Path(temp)/"state.pth"
        save_checkpoint(p,{"head":prior.head.state_dict(),"optimizer":opt.state_dict()})
        a=refiner(cfg,"prior");other=torch.optim.AdamW(a.head.parameters(),lr=.001)
        ck=load_own(p);a.head.load_state_dict(ck["head"]);other.load_state_dict(ck["optimizer"])
        for model,optimizer in [(prior,opt),(a,other)]:
            optimizer.zero_grad();charbonnier(model(x),y).backward();optimizer.step()
        assert all(torch.equal(v,w) for v,w in zip(prior.head.state_dict().values(),a.head.state_dict().values()))
    write(out/"checks.json",{"initial_head_weights_identical":True,"zero_correction_equals_frozen_baseline":True,
        "odd_size_and_shape":True,"frozen_body_and_prior_no_grad_and_unchanged":True,
        "head_disk_optimizer_next_update_equal":True,"guide_matches_reference_max_abs":guide_difference,
        "head_trainable_parameters":sum(p.numel() for p in prior.head.parameters())})
    print("REFINEMENT_CHECKS_PASS",read(out/"checks.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(read(a.config))
