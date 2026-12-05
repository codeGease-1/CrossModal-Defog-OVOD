from __future__ import annotations
import argparse, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from pphd.data import RICE, SateHaze1k
from pphd.engine.trainer import _charbonnier_edge, _metric_batch
from pphd.baselines.models import build_baseline


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def dataset(args, split):
    if args.dataset == 'satehaze1k':
        subsets = ('Thin', 'Moderate', 'Thick') if split == 'test' else 'all'
        return SateHaze1k(args.root, split=split, subsets=subsets,
            crop_size=256 if split == 'train' else None, augment=split == 'train',
            clear_fraction=0.05 if split == 'train' else 0.0, seed=42,
            split_manifest=args.manifest)
    return RICE(args.root, split=split, crop_size=256 if split == 'train' else None,
        augment=split == 'train', clear_fraction=0.05 if split == 'train' else 0.0,
        seed=42, split_manifest=args.manifest)


def make_loader(ds, args, train):
    generator = torch.Generator().manual_seed(42) if train else None
    return DataLoader(ds, batch_size=args.batch_size, shuffle=train,
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
        generator=generator, drop_last=False)


def evaluate(model, loader, device):
    totals = {}
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            x = batch['input'].to(device, non_blocking=True)
            y = batch['target'].to(device, non_blocking=True)
            pred = model(x).float().clamp(0, 1)
            psnr, ssim = _metric_batch(pred, y)
            for i, subset in enumerate(batch['subset']):
                v = totals.setdefault(subset, [0.0, 0.0, 0])
                v[0] += float(psnr[i]); v[1] += float(ssim[i]); v[2] += 1
    return {k: {'count': n, 'psnr': p/n, 'ssim': s/n} for k,(p,s,n) in sorted(totals.items())}


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp'); torch.save(state, temp); temp.replace(path)


def run(args):
    seed_all(args.seed)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for full SOTA training')
    device = torch.device('cuda')
    model = build_baseline(args.model).to(device)
    params = sum(p.numel() for p in model.parameters())
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    train_loader = make_loader(dataset(args, 'train'), args, True)
    val_loader = make_loader(dataset(args, 'val'), args, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp_dtype = torch.bfloat16 if args.amp == 'bf16' else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp == 'fp16')
    history_path = out / 'metrics.jsonl'
    best_psnr = -1.0; best_epoch = -1; started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(args.epochs):
        model.train(); sums = [0.0, 0]
        for batch in train_loader:
            x = batch['input'].to(device, non_blocking=True)
            y = batch['target'].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            use_amp = args.amp != 'none'
            micro_size = args.micro_batch_size or x.shape[0]
            batch_count = x.shape[0]
            batch_loss = 0.0
            for start_index in range(0, batch_count, micro_size):
                end_index = min(start_index + micro_size, batch_count)
                with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
                    pred = model(x[start_index:end_index])
                    loss, _ = _charbonnier_edge(pred.float(), y[start_index:end_index])
                if not torch.isfinite(loss): raise FloatingPointError(f'nonfinite loss at epoch {epoch}')
                sample_fraction = (end_index - start_index) / batch_count
                scaler.scale(loss * sample_fraction).backward()
                batch_loss += float(loss.detach()) * sample_fraction
            scaler.step(optimizer); scaler.update()
            sums[0] += batch_loss; sums[1] += 1
        val = evaluate(model, val_loader, device)
        all_count = sum(v['count'] for v in val.values())
        mean_psnr = sum(v['psnr'] * v['count'] for v in val.values()) / all_count
        mean_ssim = sum(v['ssim'] * v['count'] for v in val.values()) / all_count
        row = {'epoch': epoch, 'train_loss': sums[0]/max(sums[1],1), 'val': val,
               'val_overall': {'count': all_count, 'psnr': mean_psnr, 'ssim': mean_ssim},
               'lr': optimizer.param_groups[0]['lr'], 'elapsed_seconds': time.perf_counter()-started,
               'peak_gpu_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
               'model': args.model, 'dataset': args.dataset, 'amp': args.amp,
                'batch_size': args.batch_size, 'micro_batch_size': args.micro_batch_size or args.batch_size}
        with history_path.open('a', encoding='utf-8') as f: f.write(json.dumps(row)+'\n')
        state = {'model': model.state_dict(), 'epoch': epoch, 'params': params,
                 'model_name': args.model, 'dataset': args.dataset, 'seed': args.seed,
                 'optimizer': optimizer.state_dict(), 'metrics': row}
        save(out/'last.pt', state)
        if mean_psnr > best_psnr:
            best_psnr, best_epoch = mean_psnr, epoch
            save(out/'best.pt', state)
        print(json.dumps({'epoch':epoch,'val_psnr':mean_psnr,'val_ssim':mean_ssim,
            'best_epoch':best_epoch,'elapsed_s':row['elapsed_seconds']}), flush=True)
    result = {'dataset':args.dataset, 'model':args.model, 'seed':args.seed,
        'epochs':args.epochs, 'best_epoch':best_epoch, 'params':params,
        'amp':args.amp, 'batch_size':args.batch_size, 'micro_batch_size':args.micro_batch_size or args.batch_size, 'learning_rate':args.lr,
        'weight_decay':args.weight_decay, 'elapsed_seconds':time.perf_counter()-started,
        'peak_gpu_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
        'best_validation_psnr':best_psnr}
    (out/'training_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result), flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['satehaze1k','rice1'], required=True)
    p.add_argument('--model', choices=['AOD-Net','GridDehazeNet','FFA-Net','DehazeFormer-S'], required=True)
    p.add_argument('--root', required=True); p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True); p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=8); p.add_argument('--micro-batch-size',type=int,default=0); p.add_argument('--workers',type=int,default=8)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--amp',choices=['none','bf16','fp16'],default='none')
    run(p.parse_args())

if __name__=='__main__': main()
