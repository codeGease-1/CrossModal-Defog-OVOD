import argparse,copy,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing_grouped.data import NativePairs,TrainingPairs
from scripts.dehazing.common import read,write
def main(config):
    cfg=read(config);out=Path(cfg["output"]);data=NativePairs(out,"cpu",cfg["patch"])
    a=np.random.default_rng(991);ids=data.indices(a,8,17);x,y,info=data.batch_indices(ids,a,1.)
    assert torch.equal(x,y) and x.shape==(8,3,256,256)
    state=copy.deepcopy(a.bit_generator.state)
    ids1=data.indices(a,8,18);x1,y1,info1=data.batch_indices(ids1,a,.1)
    b=np.random.default_rng();b.bit_generator.state=state
    ids2=data.indices(b,8,18);x2,y2,info2=data.batch_indices(ids2,b,.1)
    assert ids1==ids2 and info1==info2 and torch.equal(x1,x2) and torch.equal(y1,y2)
    assert bool(torch.isfinite(x1).all() & (x1>=0).all() & (x1<=1).all())
    split=read(out/"split_manifest.json");groups={s:{m["group_id"] for m in v} for s,v in split.items()}
    assert not(groups["train"]&groups["development"] or groups["train"]&groups["test"] or groups["development"]&groups["test"])
    guide=TrainingPairs(out/"cache","cpu",cfg["patch"]);assert {m["group_id"] for m in guide.meta}==groups["train"]
    write(out/"grouped_data_contracts.json",{"paired_clear_identity_exact":True,"augmentation_and_data_rng_resume_exact":True,
        "training_and_H_groups_exclude_development_and_test":True,"finite_normalized_native_crops":True})
    print("GROUPED_DATA_CONTRACTS_PASS")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(a.config)
