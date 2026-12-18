"""Offline Fig. 4: python paper_assets/plot_fig4_qualitative.py (Matplotlib, Pillow)."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"fig4_data"
d=json.loads((DATA/"frame.json").read_text(encoding="utf-8"))
TOP_PAD = 6  # extra points above the first panel, preserving all panel sizes
W,H=7.16*72,236 + TOP_PAD
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":7.5,"pdf.fonttype":42,
                     "ps.fonttype":42,"savefig.facecolor":"white"})
fig=plt.figure(figsize=(W/72,H/72))
def text(x,y,s,align="center",bold=False):
    fig.text(x/W,1-(y+TOP_PAD)/H,s,ha=align,va="center",size=8 if bold else 7.5,
             weight="bold" if bold else "normal")

def panel(x,y,w,h,image,extent):
    ax=fig.add_axes([x/W,1-(y+h+TOP_PAD)/H,w/W,h/H])
    ax.imshow(image,extent=extent,interpolation="none",aspect="auto")
    ax.set_axis_off()
    ax.set_autoscale_on(False)
    return ax

def columns(n,gap):
    w=(W-6-gap*(n-1))/n
    for i in range(n):
        yield i,3+i*(w+gap),w

text(3,8,"(a) Remote sensing dehazing (RRSHID)","left",True)
names=["Hazy Input","RGB Student","RGB-KD","Prior-KD","MixDehazeNet-S","DehazeFormer-S","Ground Truth"]
x,y,size=d["crop"]
for i,left,width in columns(7,3):
    text(left+width/2,23,names[i])
    im=Image.open(DATA/f"satellite{i}.png")
    ax=panel(left,31,width,width,im,(0,im.width,im.height,0))
    ax.add_patch(Rectangle((x,y),size,size,fill=False,ec="#C83E2B",lw=.65))
    inset=2.5*width*size/im.width
    zoom=panel(left+width-inset-.45,31+width-inset-.45,inset,inset,
               im.crop((x,y,x+size,y+size)),(0,size,size,0))
    zoom.add_patch(Rectangle((0,0),size,size,fill=False,ec="white",lw=.6,clip_on=False))
    if 0<i<6:
        psnr,ssim=d["metrics"][i-1]
        text(left+width/2,110,f"{psnr:.2f} / {ssim:.3f}")

text(3,130,"(b) Cross-view aerial detection (HazyDet v2)","left",True)
styles={"TP":("#2E8B57",1.0,"-"),"FN":("#C83E2B",1.1,(0,(1.75,1))),"FP":("#D9822B",1.0,"-")}
for (c,lw,ls),pos,label in zip(styles.values(),[339,380,480],["TP","Missed GT (FN)","FP"]):
    fig.add_artist(Line2D([pos/W,(pos+14)/W],[1-(130+TOP_PAD)/H]*2,transform=fig.transFigure,
                          color=c,lw=lw,ls=ls))
    text(pos+18,130,label,"left")
aerial=d["aerial"]
for i,left,width in columns(4,5):
    text(left+width/2,145,["Raw (Direct)",names[2],names[4],names[5]][i])
    im=Image.open(DATA/f"aerial{i}.png")
    ax=panel(left,153,width,width*9/16,im,(0,aerial["width"],aerial["height"],0))
    boxes=d["boxes"][i]
    for k,(color,lw,ls) in styles.items():
        for x,y,w,h in boxes[k]:
            ax.add_patch(Rectangle((x,y),w,h,fill=False,ec=color,lw=lw,ls=ls))
    text(left+width/2,230," | ".join(f"{k}: {len(boxes[k])}" for k in styles))

fig.canvas.draw()
bounds=[t.get_window_extent() for t in fig.texts]
for i,b in enumerate(bounds):
    assert fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max)
    assert not any(b.overlaps(other) for other in bounds[:i]), fig.texts[i].get_text()
for ext in ("pdf","png"):
    fig.savefig(ROOT/f"fig4_qualitative_comparison.{ext}",dpi=600,
                metadata={"CreationDate":None,"ModDate":None} if ext=="pdf" else None)
