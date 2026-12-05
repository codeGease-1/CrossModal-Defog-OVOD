from __future__ import annotations
import argparse, json, time
from pathlib import Path
import torch
from torch import nn
from pphd.baselines.models import build_baseline
from pphd.models import PureRGBStudent, PrivilegedTeacher, JointThreePriorFusion


def model_macs(model, size=256):
    total = [0]
    handles=[]
    def conv_hook(m, inp, out):
        total[0] += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    def linear_hook(m, inp, out):
        total[0] += out.numel() * m.in_features
    def attention_hook(m, inp, out):
        x=inp[0]; win=getattr(m,'window',getattr(m,'window_size',8)); heads=getattr(m,'heads',getattr(m,'num_heads',1))
        if x.ndim == 4:
            b,c,h,w=x.shape; windows=b*((h+win-1)//win)*((w+win-1)//win); tokens=win*win; dim=c
        else:
            windows,n,dim=x.shape; tokens=n
        total[0] += 2*windows*heads*tokens*tokens*(dim//heads)
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d): handles.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear): handles.append(mod.register_forward_hook(linear_hook))
        elif mod.__class__.__name__ == 'WindowAttention': handles.append(mod.register_forward_hook(attention_hook))
    device=next(model.parameters()).device
    x=torch.zeros(1,3,size,size,device=device)
    model.eval()
    with torch.inference_mode(): model(x)
    for h in handles: h.remove()
    return total[0]


def measure(model, height, width, warmup, repeats, device):
    x=torch.randn(1,3,height,width,device=device).contiguous()
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup): model(x)
        torch.cuda.synchronize(); start=time.perf_counter()
        for _ in range(repeats):
            model(x)
            torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
    return elapsed*1000/repeats


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--e2-script',nargs='+',default=['runs/gate2_students_v3/export/E2_priv_freq_H.ts','runs/rice1_zero_tuning/export/E2_priv_freq_H.ts'])
    p.add_argument('--output',default='runs/sota_and_figs/efficiency.json')
    p.add_argument('--warmup',type=int,default=50); p.add_argument('--repeats',type=int,default=200)
    args=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('RTX 4090 CUDA is required')
    torch.set_grad_enabled(False); device=torch.device('cuda')
    rows=[]
    student=PureRGBStudent().eval().to(device)
    rows.append({'model':'S0_baseline','parameters':sum(p.numel() for p in student.parameters()),
        'gmacs_256':model_macs(student)/1e9,
        'latency_256_ms':measure(student,256,256,args.warmup,args.repeats,device),
        'latency_512_ms':measure(student,512,512,args.warmup,args.repeats,device),
        'precision':'FP32','batch_size':1,'inference_mode':True,
        'warmup':args.warmup,'repeats':args.repeats,
        'source':'PureRGBStudent S0 baseline architecture'})
    for script_path in args.e2_script:
        e2=torch.jit.load(script_path,map_location=device).eval()
        export_json=Path(script_path).with_name('E2_priv_freq_H_export.json')
        e2_params=json.loads(export_json.read_text())['parameters'] if export_json.exists() else 1_511_814
        label='E2_priv_freq_H@'+str(Path(script_path).parent.parent.name)
        rows.append({'model':label,'parameters':e2_params,
            'gmacs_256':model_macs(student)/1e9,
            'latency_256_ms':measure(e2,256,256,args.warmup,args.repeats,device),
            'latency_512_ms':measure(e2,512,512,args.warmup,args.repeats,device),
            'precision':'FP32','batch_size':1,'inference_mode':True,
            'warmup':args.warmup,'repeats':args.repeats,'source':script_path})
        del e2
    del student
    class PrivilegedPipeline(nn.Module):
        def __init__(self, fusion, teacher):
            super().__init__(); self.fusion=fusion; self.teacher=teacher
        def forward(self, rgb): return self.teacher(rgb, self.fusion(rgb))
    teacher_state=torch.load('runs/gate1_tpriv_v3/checkpoints/best.pt',map_location='cpu',weights_only=False)
    fusion=JointThreePriorFusion().to(device); fusion.load_state_dict(teacher_state['fusion'])
    teacher=PrivilegedTeacher(base_dim=48,depths=(1,1,1,2)).to(device); teacher.load_state_dict(teacher_state['model'])
    privileged=PrivilegedPipeline(fusion,teacher).to(device).eval()
    rows.append({'model':'T_priv_v3 (Teacher)','parameters':sum(p.numel() for p in privileged.parameters()),
        'gmacs_256':model_macs(privileged)/1e9,
        'latency_256_ms':measure(privileged,256,256,args.warmup,args.repeats,device),
        'latency_512_ms':measure(privileged,512,512,args.warmup,args.repeats,device),
        'precision':'FP32','batch_size':1,'inference_mode':True,
        'warmup':args.warmup,'repeats':args.repeats,'source':'runs/gate1_tpriv_v3/checkpoints/best.pt'})
    del privileged, fusion, teacher; torch.cuda.empty_cache()
    for name in ('AOD-Net','GridDehazeNet','FFA-Net','DehazeFormer-S'):
        model=build_baseline(name).to(device).eval()
        params=sum(p.numel() for p in model.parameters())
        macs=model_macs(model)
        row={'model':name,'parameters':params,'gmacs_256':macs/1e9,
             'latency_256_ms':measure(model,256,256,args.warmup,args.repeats,device),
             'latency_512_ms':measure(model,512,512,args.warmup,args.repeats,device),
             'precision':'FP32','batch_size':1,'inference_mode':True,
             'warmup':args.warmup,'repeats':args.repeats}
        rows.append(row); del model; torch.cuda.empty_cache()
        print(json.dumps(row),flush=True)
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,
        'protocol':{'precision':'FP32','batch_size':1,'warmup':args.warmup,
                    'repeats':args.repeats,'synchronization':'after every forward',
                    'context':'torch.inference_mode()'},'rows':rows},indent=2)+'\n')
    print(json.dumps({'output':str(out),'rows':rows},indent=2))

if __name__=='__main__': main()
