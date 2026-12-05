from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from pphd.data import RICE, SateHaze1k
from pphd.engine.trainer import _metric_batch
from pphd.baselines.models import build_baseline


def make_test(args, subset=None):
    if args.dataset == 'satehaze1k':
        return SateHaze1k(args.root, split='test', subsets=subset or 'all', crop_size=None, augment=False, clear_fraction=0.0)
    return RICE(args.root, split='test', crop_size=None, augment=False, clear_fraction=0.0, split_manifest=args.manifest)


def evaluate(model, ds, device):
    loader=DataLoader(ds,batch_size=1,num_workers=2,pin_memory=True)
    rows=[]; total=[0.0,0.0,0]
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            x=batch['input'].to(device); y=batch['target'].to(device)
            pred=model(x).float().clamp(0,1)
            psnr,ssim=_metric_batch(pred,y)
            name=batch['name'][0]; subset=batch['subset'][0]
            p=float(psnr[0]); s=float(ssim[0])
            rows.append({'name':name,'subset':subset,'psnr':p,'ssim':s})
            total[0]+=p; total[1]+=s; total[2]+=1
    n=total[2]
    return {'count':n,'psnr':total[0]/n,'ssim':total[1]/n},rows


def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['satehaze1k','rice1'],required=True)
    p.add_argument('--root',required=True); p.add_argument('--manifest',default=None)
    p.add_argument('--output',required=True); p.add_argument('--models',nargs='+',default=['AOD-Net','GridDehazeNet','FFA-Net','DehazeFormer-S'])
    a=p.parse_args(); device=torch.device('cuda')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    subsets=['Thin','Moderate','Thick'] if a.dataset=='satehaze1k' else [None]
    results={'dataset':a.dataset,'models':{},'protocol':{'split':'sealed_test_after_all_training','batch_size':1,'precision':'FP32','metric_aggregation':'per-image arithmetic mean'}}
    for name in a.models:
        model=build_baseline(name).to(device)
        params=sum(p.numel() for p in model.parameters())
        record={'parameters':params,'best':{},'last':{},'per_image':{'best':{},'last':{}}}
        for version in ('best','last'):
            ckpt=Path('runs/sota_and_figs')/a.dataset/name/f'{version}.pt'
            state=torch.load(ckpt,map_location='cpu',weights_only=False)
            model.load_state_dict(state['model']); model.eval()
            by_subset={}; image_rows=[]
            for subset in subsets:
                ds=make_test(a,subset)
                metric,rows=evaluate(model,ds,device)
                key=subset or 'RICE1'
                by_subset[key]=metric; image_rows.extend(rows)
            total_count=sum(v['count'] for v in by_subset.values())
            overall={k:sum(v[k]*v['count'] for v in by_subset.values())/total_count for k in ('psnr','ssim')}
            by_subset['Overall']={'count':total_count,**overall}
            record[version]=by_subset; record['per_image'][version]=image_rows
            print(json.dumps({'dataset':a.dataset,'model':name,'version':version,'metrics':by_subset}),flush=True)
        record['checkpoint_sha256']={v:__import__('hashlib').sha256((Path('runs/sota_and_figs')/a.dataset/name/f'{v}.pt').read_bytes()).hexdigest() for v in ('best','last')}
        results['models'][name]=record
        del model; torch.cuda.empty_cache()
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(results,indent=2)+'\n')
    print(f'Wrote {out}')

if __name__=='__main__': main()
