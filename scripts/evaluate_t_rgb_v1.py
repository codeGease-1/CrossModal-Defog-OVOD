from __future__ import annotations
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from pphd.data import SateHaze1k
from pphd.engine.trainer import _metric_batch
from pphd.models import RGBTeacher

root='/root/gpufree-share/datasets/SateHaze1k'
model=RGBTeacher(base_dim=48,depths=(1,1,1,2)).cuda().eval()
rows={}
for version in ('best','last'):
    path=Path('runs/gate1_teachers/checkpoints/T_rgb')/f'{version}.pt'
    state=torch.load(path,map_location='cpu',weights_only=False)
    weights=state.get('teachers',{}).get('rgb',state.get('teacher',state.get('model',state)))
    model.load_state_dict(weights,strict=True); model.eval()
    entries={}; total=[0.0,0.0,0]
    for subset in ('Thin','Moderate','Thick'):
        ds=SateHaze1k(root,split='test',subsets=subset,crop_size=None,augment=False)
        loader=DataLoader(ds,batch_size=1,num_workers=2,pin_memory=True)
        sums=[0.0,0.0,0]
        with torch.inference_mode():
            for batch in loader:
                x=batch['input'].cuda(non_blocking=True); y=batch['target'].cuda(non_blocking=True)
                pred=model(x); p,s=_metric_batch(pred,y); sums[0]+=float(p[0]); sums[1]+=float(s[0]); sums[2]+=1
        entries[subset]={'count':sums[2],'psnr':sums[0]/sums[2],'ssim':sums[1]/sums[2]}
        for j in (0,1,2): total[j]+=sums[j]
    entries['Overall']={'count':total[2],'psnr':total[0]/total[2],'ssim':total[1]/total[2]}
    rows[version]=entries
out=Path('runs/sota_and_figs/pphd_t_rgb_v1_test.json'); out.write_text(json.dumps(rows,indent=2)+'\n'); print(out, json.dumps(rows))
