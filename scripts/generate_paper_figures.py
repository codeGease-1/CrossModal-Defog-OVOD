from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from pphd.data import RICE, SateHaze1k
from pphd.engine.trainer import _metric_batch
from pphd.baselines.models import build_baseline
from pphd.models import PureRGBStudent, JointThreePriorFusion

OUT=Path('reports/paper_figures')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9,'pdf.fonttype':42,'ps.fonttype':42})


def load_json(path): return json.loads(Path(path).read_text())
def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)

def plot_priors():
    sate=load_json('reports/gate1_tpriv_v3_2026-12-04.json')['results']['teachers']['T_priv']['best']
    rice=load_json('reports/rice1_zero_tuning_2026-12-04.json')
    labels=['Thin','Moderate','Thick','RICE1\nmixed']
    keys=['DCP','contrast','color']
    weights=[]
    for subset in ('Thin','Moderate','Thick'):
        w=sate['weight_mean'][subset]
        weights.append([w[k] for k in keys])
    weights.append([x['mean'] for x in rice['fusion_weight_stats']])
    h=[sate['H_distribution'][s]['mean'] for s in ('Thin','Moderate','Thick')]+[rice['h_stats']['mean']]
    x=np.arange(len(labels)); width=.22
    fig,ax=plt.subplots(figsize=(8.4,4.4))
    palette=['#247BA0','#70C1B3','#F3A712']
    for i,key in enumerate(keys): ax.bar(x+(i-1)*width,[r[i] for r in weights],width,label=key,color=palette[i])
    ax.set_xticks(x,labels); ax.set_ylabel('Mean fusion weight'); ax.set_ylim(0,0.75)
    ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    ax2=ax.twinx(); ax2.plot(x,h,color='#C44536',marker='o',linewidth=2,label='H mean')
    ax2.set_ylabel('Mean H'); ax2.set_ylim(0,1)
    handles,labels1=ax.get_legend_handles_labels(); handles2,labels2=ax2.get_legend_handles_labels()
    ax.legend(handles+handles2,labels1+labels2,frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.15))
    ax.set_title('Three-prior fusion across haze levels and datasets',pad=30)
    save(fig,'fig_prior_weights')

def ppsnr(pred,target):
    p,s=_metric_batch(pred,target)
    return float(p[0]),float(s[0])

def get_student(path,device):
    model=PureRGBStudent().to(device).eval()
    state=torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(state['student'])
    return model

def get_test_data(dataset,subset=None):
    if dataset=='satehaze1k':
        return SateHaze1k('/root/gpufree-share/datasets/SateHaze1k',split='test',subsets=subset or 'all',crop_size=None,augment=False)
    return RICE('/root/gpufree-share/datasets/RICE',split='test',crop_size=None,augment=False,split_manifest='/root/gpufree-share/datasets/RICE/rice1_split_manifest_seed42.json')

def select_samples(dataset, result_path, desired):
    device=torch.device('cuda')
    result=load_json(result_path)
    base_name=max(result['models'],key=lambda n:load_json(Path('runs/sota_and_figs')/dataset/n/'training_summary.json')['best_validation_psnr'])
    baseline=build_baseline(base_name).to(device).eval()
    state=torch.load(Path('runs/sota_and_figs')/dataset/base_name/'best.pt',map_location='cpu',weights_only=False)
    baseline.load_state_dict(state['model'])
    if dataset=='satehaze1k':
        student_paths={
            'S0_baseline':'runs/gate2_students_v2/S0_baseline/checkpoints/best.pt',
            'E0':'runs/gate2_students_v3/E0_rgb_distill_ctrl/checkpoints/best.pt',
            'E2':'runs/gate2_students_v3/E2_priv_freq_H/checkpoints/best.pt'}
        fusion_path='runs/gate2_students_v2/calibration/fusion_calibrated.pt'
        groups=['Moderate','Thick']
    else:
        student_paths={
            'S0_baseline':'runs/rice1_zero_tuning/students/S0_baseline/checkpoints/best.pt',
            'E0':'runs/rice1_zero_tuning/students/E0_rgb_distill_ctrl/checkpoints/best.pt',
            'E2':'runs/rice1_zero_tuning/students/E2_priv_freq_H/checkpoints/best.pt'}
        fusion_path='runs/rice1_zero_tuning/calibration/fusion_calibrated.pt'
        groups=['RICE1']
    students={k:get_student(v,device) for k,v in student_paths.items()}
    fusion=JointThreePriorFusion().to(device).eval()
    fusion_state=torch.load(fusion_path,map_location='cpu',weights_only=False)
    fusion.load_state_dict(fusion_state.get('fusion',fusion_state.get('model',fusion_state)))
    all_rows=[]
    for subset in groups:
        n=2 if subset=='Thick' or dataset=='rice1' else 1
        ds=get_test_data(dataset,None if dataset=='rice1' else subset)
        candidates=[]
        for item in ds:
            x=item['input'][None].to(device); y=item['target'][None].to(device)
            with torch.inference_mode():
                pred={k:m(x).float().clamp(0,1) for k,m in students.items()}
                pred['SOTA']=baseline(x).float().clamp(0,1)
            scores={k:ppsnr(v,y) for k,v in pred.items()}
            scores[base_name]=scores.pop('SOTA')
            score=min(scores['E2'][0]-scores['S0_baseline'][0],scores['E2'][0]-scores[base_name][0])
            scores['E2 (Ours)']=scores['E2']
            candidates.append({'name':item['name'],'subset':item['subset'],'score':score,'metrics':scores})
        chosen=sorted(candidates,key=lambda r:r['score'],reverse=True)[:n]
        for record in chosen:
            item=next(x for x in ds if x['name']==record['name'])
            rgb=item['input'][None].to(device); target=item['target'][None].to(device)
            with torch.inference_mode():
                guidance=fusion(rgb)
                arrays={'Hazy input':rgb[0].cpu().permute(1,2,0).numpy(),
                        'H map':guidance[0,0].cpu().numpy(),
                        f'{base_name}':baseline(rgb).clamp(0,1)[0].cpu().permute(1,2,0).numpy(),
                        'S0_baseline':students['S0_baseline'](rgb).clamp(0,1)[0].cpu().permute(1,2,0).numpy(),
                        'E0':students['E0'](rgb).clamp(0,1)[0].cpu().permute(1,2,0).numpy(),
                        'E2 (Ours)':students['E2'](rgb).clamp(0,1)[0].cpu().permute(1,2,0).numpy(),
                        'Ground truth':target[0].cpu().permute(1,2,0).numpy()}
            record['baseline_name']=base_name
            record['arrays']=arrays
            all_rows.append(record)
    del baseline, students, fusion
    return base_name,all_rows

def roi_box(image, size=96):
    gray=image.mean(2); gy,gx=np.gradient(gray); edge=np.hypot(gx,gy)
    integral=np.pad(edge.cumsum(0).cumsum(1),((1,0),(1,0)))
    sums=integral[size:,size:]-integral[:-size,size:]-integral[size:,:-size]+integral[:-size,:-size]
    y,x=np.unravel_index(np.argmax(sums),sums.shape)
    return int(x),int(y),size

def qualitative(dataset,result_path,name):
    best,rows=select_samples(dataset,result_path,['Moderate','Thick'] if dataset=='satehaze1k' else ['RICE1'])
    labels=['Hazy input','H map',best,'S0_baseline','E0','E2 (Ours)','Ground truth']
    fig,axes=plt.subplots(2*len(rows),7,figsize=(21,4.1*len(rows)),squeeze=False)
    fig.subplots_adjust(hspace=0.34,wspace=0.06,top=0.97,bottom=0.03)
    selection=[]
    h_im=None
    for index,row in enumerate(rows):
        arrays=row['arrays']; metrics=row['metrics']; inp=arrays['Hazy input']; x,y,size=roi_box(arrays['Ground truth'])
        selection.append({k:v for k,v in row.items() if k not in ('arrays',)})
        for col,label in enumerate(labels):
            image=arrays[label]
            ax=axes[2*index,col]
            if label=='H map':
                h_im=ax.imshow(image,cmap='magma',vmin=0,vmax=1)
            else:
                ax.imshow(np.clip(image,0,1))
                if label in metrics:
                    p,s=metrics[label]
                    ax.set_title(f'{label}\n{p:.2f} dB / {s:.4f}')
                else: ax.set_title(label)
                ax.add_patch(Rectangle((x,y),size,size,fill=False,edgecolor='red',linewidth=1.3))
            if label=='H map': ax.set_title('Calibrated H')
            ax.axis('off')
            zoom=axes[2*index+1,col]
            if label=='H map':
                zoom.imshow(image[y:y+size,x:x+size],cmap='magma',vmin=0,vmax=1)
            else: zoom.imshow(np.clip(image[y:y+size,x:x+size],0,1))
            zoom.axis('off')
            if col==0: zoom.set_ylabel('Detail crop',rotation=90)
    if h_im is not None: fig.colorbar(h_im,ax=axes[:,1],fraction=.035,pad=.02,label='H')
    fig.suptitle(f'{dataset}: paired dehazing comparison, selected by per-image PSNR margin',y=1.005)
    save(fig,name)
    (OUT/f'{dataset}_qualitative_samples.json').write_text(json.dumps(selection,indent=2)+'\n')

def efficiency_figure():
    eff=load_json('runs/sota_and_figs/efficiency.json')
    table=load_json('reports/icme_master_tables_2026-12-05.json')['tables']['SateHaze1k']['best']
    rows={r['model']:r for r in eff['rows']}
    e2=next(r for n,r in rows.items() if n.startswith('E2_priv_freq_H'))
    items=[]
    for name in ('AOD-Net','GridDehazeNet','FFA-Net','DehazeFormer-S','T_priv_v3 (Teacher)'):
        lookup=name if name!='T_priv_v3 (Teacher)' else name
        metric_key='T_priv_v3' if 'Teacher' in name else name
        r=rows[lookup]; items.append((name,r['latency_256_ms'],table[metric_key]['Overall']['psnr'],r['parameters']/1e6))
    for name in ('S0_baseline','E2_priv_freq_H'):
        items.append((name,e2['latency_256_ms'],table[name]['Overall']['psnr'],table[name].get('parameters',1511814)/1e6))
    fig,ax=plt.subplots(figsize=(8.8,5.2))
    for name,x,y,p in items:
        color='#C44536' if name=='E2_priv_freq_H' else ('#2A9D8F' if name=='T_priv_v3 (Teacher)' else '#457B9D')
        ax.scatter(x,y,s=80+70*p,color=color,alpha=.8,edgecolor='white',linewidth=.8)
        ax.annotate(name,(x,y),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax.set_xlabel('RTX 4090 latency, 256×256, FP32 (ms)')
    ax.set_ylabel('SateHaze1k Overall PSNR (dB)')
    ax.grid(alpha=0.2); ax.set_title('Accuracy versus latency with bubble area proportional to parameters')
    save(fig,'fig_efficiency_tradeoff')

def ladder_figure():
    sate=load_json('reports/icme_master_tables_2026-12-05.json')['tables']['SateHaze1k']['best']
    rice=load_json('reports/icme_master_tables_2026-12-05.json')['tables']['RICE1']['best']
    steps=['S0_baseline','E0_rgb_distill_ctrl','E1_priv_uniform','E2_priv_freq_H']
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for ax,data,title in ((axes[0],sate,'SateHaze1k'),(axes[1],rice,'RICE1')):
        for key,label,color,marker in [('S0_baseline','S0 → E2','#C44536','o'),('T_rgb','T_rgb → T_priv_v3','#457B9D','s')]:
            if key=='S0_baseline':
                xs=np.arange(4); vals=[data[n]['Overall']['psnr'] for n in steps]
                ax.plot(xs,vals,color=color,marker=marker,label=label,linewidth=2)
            elif 'T_priv_v3' in data:
                ax.plot([0,1],[data['T_rgb']['Overall']['psnr'],data['T_priv_v3']['Overall']['psnr']],color=color,marker=marker,label=label,linewidth=2)
                break
        ax.set_title(title); ax.set_ylabel('PSNR (dB)'); ax.grid(alpha=.2); ax.legend(frameon=False)
        ax.set_xticks(range(4),['S0','E0','E1','E2'],rotation=0)
    save(fig,'fig_ablation_ladder')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--sate-results',default='runs/sota_and_figs/satehaze1k_test_metrics.json'); p.add_argument('--rice-results',default='runs/sota_and_figs/rice1_test_metrics.json'); p.add_argument('--skip-qualitative',action='store_true')
    a=p.parse_args(); plot_priors(); efficiency_figure(); ladder_figure()
    if not a.skip_qualitative:
        qualitative('satehaze1k',a.sate_results,'fig_qualitative_satehaze1k')
        qualitative('rice1',a.rice_results,'fig_qualitative_rice1')
    print('Figures saved to',OUT)
if __name__=='__main__': main()
