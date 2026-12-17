"""Read-only, post-hoc qualitative selection. Run at the repository root."""
from pathlib import Path
import csv, json
import numpy as np
import torch
from PIL import Image
from scripts.wave2_detection import front, detector, predict, geometry_check, probe, OUT, ARMS
from pphd.engine.trainer import _metric_batch

dest=Path('paper_assets/fig4_data')
dest.mkdir(exist_ok=True)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(2)
arms=[ARMS[i] for i in (0,2,4,5)]
base=probe.HAZY/'real_world/test'
truth,rows,geom=geometry_check(base.parent/'test_real.json',base,200)

def iou(a,b):
    x,y,w,h=a
    u,v,s,t=b
    inter=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
    return inter/(w*h+s*t-inter)

def match(r,records):
    gt=list(truth.imgToAnns[r['id']])
    assert not any(g.get('iscrowd') for g in gt)
    boxes={'TP':[],'FN':[],'FP':[]}
    for p in sorted(records,key=lambda p:-p['score']):
        if p['image_id']!=r['id'] or p['score']<.25: continue
        best,j=max([(iou(g['bbox'],p['bbox']),j) for j,g in enumerate(gt)
                    if g['category_id']==p['category_id']]+[(0,-1)])
        boxes['TP' if best>=.5 else 'FP'].append(p['bbox'])
        if best>=.5: gt.pop(j)
    boxes['FN']=[g['bbox'] for g in gt]
    return boxes

choices=[]
for start in range(0,200,4):
    for r in rows[start:start+4]:
        n=len(truth.imgToAnns[r['id']])
        ratio=r['width']/r['height']
        if not (8<=n<=20 and abs(ratio-16/9)<.12):continue
        boxes=[match(r,json.loads((OUT/'blind'/k/f'numeric_{start:03d}.json').read_text())['clear']) for k in arms]
        counts=[list(map(len,b.values())) for b in boxes]
        err=[fn+fp for tp,fn,fp in counts]
        if err[1]>=max(err[2:]):continue
        spread=np.std(np.asarray(Image.open(base/r['file_name']).convert('L')))
        key=(err[1]>=min(err[2:]),counts[0]==counts[1],abs(ratio-16/9)>.015,abs(n-14),spread,r['id'])
        choices.append((key,start,r,boxes,counts))
choices.sort()
print('choices',len(choices),[(v[2]['file_name'],v[4],v[0]) for v in choices[:4]])
key,start,r,boxes,counts=choices[0]
print(r)
rr=probe.HAZY.parent/'RRSHID'
scores={}
for q in csv.DictReader(open('reports/wave2_tier2_images.csv')):
    if q['seed']=='42' and q['checkpoint']=='last' and q['haze_tier']!='Thin' and 'fog/' in q['image_id']:
        scores.setdefault(q['image_id'],{})[q['model']]=float(q['psnr'])
pool=[]
for q in json.load(open('configs/rrshid_clean_cluster_split_seed42.json'))['test']:
    if q['tier']=='thin_fog':continue
    z=scores[q['target']]
    gap=abs(z[arms[1]]-z[ARMS[3]])
    if gap>.18:continue
    gt=np.asarray(Image.open(rr/q['target']).convert('L'),float)
    edge=np.minimum(abs(np.diff(gt,axis=0)[:,:-1]),abs(np.diff(gt,axis=1)[:-1,:]))
    pool.append((np.percentile(edge,97)+edge.mean(),q))
pool.sort(key=lambda z:-z[0])
print(len(pool))
nets={k:front(k) for k in ARMS}
def tensor(path):
    return torch.tensor(np.asarray(Image.open(path).convert('RGB')),device='cuda').permute(2,0,1)[None].float()/255
def pixels(t):
    return t[0].permute(1,2,0).mul(255).round().byte().cpu().numpy()
sat=[]
for texture,q in pool:
    x=tensor(rr/q['input'])
    y=tensor(rr/q['target'])
    outputs=[nets[k](x).clamp(0,1) for k in ARMS[1:]]
    m=[torch.cat(_metric_batch(t,y)).tolist() for t in outputs]
    ps=[v[0] for v in m]
    gain=ps[1]-ps[0]
    if abs(ps[1]-scores[q["target"]][arms[1]])>=.002: print("mismatch",q,ps[1],scores[q["target"]]); continue
    if .5<=gain<=1.2:
        contrast=float(x.std(dim=(2,3)).mean())
        rank=max(abs(ps[1]-v) for v in ps[3:])+abs(ps[1]-ps[2])+.3*abs(gain-.85)
        print(q["input"],np.round(ps,2),round(contrast,3),round(m[1][1],3),round(rank,3))
        if contrast<.05: continue
        sat.append((rank,q,m,[pixels(t) for t in [x,*outputs,y]]))
print('eligible',len(sat))
rank,q,m,images=min(sat,key=lambda a:a[0])
print(q,m)
for i,img in enumerate(images):Image.fromarray(img).save(dest/f'satellite{i}.png')
gray=images[-1].mean(2)
def detail(x,y):
    patch=gray[y:y+40,x:x+40]
    return patch.std()+np.percentile(patch,90)*.2
_,x,y=max((detail(x,y),x,y) for x in range(12,208,4) for y in range(12,208,4) if x<108 or y<108)
det={'clear':detector('clear')}
for i,k in enumerate(arms):
    frames=[]
    def capture(net,args):
        frames.append(args[0].clone())
    hook=det['clear'][0].register_forward_pre_hook(capture)
    records=predict(rows[start:start+4],base,nets[k],det,False)['clear']
    hook.remove()
    new=match(r,records)
    print(k,list(map(len,new.values())))
    assert list(map(len,new.values()))==counts[i]
    rw,rh,l,t=probe.geometry(r['height'],r['width'])
    img=pixels(frames[0][rows.index(r)-start:]) [t:t+rh,l:l+rw]
    Image.fromarray(img).save(dest/f'aerial{i}.png')
meta=dict(satellite=q,metrics=m,crop=[x,y,40],aerial=r,boxes=boxes,conf=.25,iou=.5,
          candidates=[len(pool),len(sat),len(choices)],swapped=r['id'] in [v['id'] for v in geom['swaps']])
(dest/'frame.json').write_text(json.dumps(meta,indent=2))
