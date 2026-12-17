"""Render frozen figures with Python, Matplotlib, Pillow and NumPy."""
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FILES = ["fig1_scene_overlap_audit", "fig2_prior_ablation_and_intervention",
         "fig3_efficiency_and_deployment", "fig_s1_exposure_and_selection"]
S, E, P, O, Z = "RGB Student", "RGB-KD", "Prior-KD", "Oracle-KD", "Zero-KD"
GRID, MIX, DF = "GridDehazeNet", "MixDehazeNet-S", "DehazeFormer-S"
NAMES = dict(zip((S,E,P,O,Z),("S0_hold80","E0_u80","E1_u80","E_lupi","E_lupi_zero")))
B,T,A,R,G,V = "#1F4E79","#3D8B80","#C98A2C","#B83A2D","#555555","#888888"
INK="black"
COL=dict(zip(NAMES,(G,B,T,A,V)))
COL.update({GRID:G,MIX:V,DF:G,"Raw":R})
SPLITS=["train","val","test"]
FONT=next(x for x in ("Helvetica","Arial","DejaVu Sans")
          if x in {f.name for f in fm.fontManager.ttflist})
mpl.rcParams.update({"font.family":FONT,"pdf.fonttype":42,"ps.fonttype":42,
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.8,
    "axes.edgecolor":INK,"axes.labelsize":8,"xtick.labelsize":8,"ytick.labelsize":8,
    "xtick.major.size":2,"ytick.major.size":2,"xtick.major.pad":2,"ytick.major.pad":2,
    "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
    "legend.fontsize":8,"font.size":8,"legend.frameon":False,"axes.axisbelow":True})

W=7.16*72-2*.04*72


def canvas(h):
    global fig,H
    H=h
    fig=plt.figure(figsize=(W/72,h/72),facecolor="white")
    fig.add_artist(Rectangle((0,0),1,1,transform=fig.transFigure,fc="none",ec="none"))
    return fig


def axis(x,y,w,h,grid=None):
    a=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    if grid:
        a.grid(axis=grid,color=V,alpha=.25,lw=.55)
    return a


def txt(x,y,s,size=8,c=INK,bold=False,align="left",**kw):
    return fig.text(x/W,1-y/H,s,fontsize=size,color=c,weight="bold" if bold else "normal",
                    ha=align,va="center",**kw)


def head(x,y,key,title):
    txt(x,y,f"({key}) {title}",8.5,bold=True)


def scene(d,folder):
    canvas(288)
    head(1,7,"a","Overlapping satellite crops")
    head(215,7,"b","Registered pairs")
    pair=d["examples"][0]
    train,test=[np.asarray(Image.open(folder/img["file"]).convert("RGB")) for img in pair["images"]]
    stride=-pair["dx"]
    assert pair["dy"]==0 and 0<stride<train.shape[1]
    h,w=train.shape[:2]
    mosaic=np.concatenate((test[:,:stride],train),axis=1)
    a=axis(2,25,198,117)
    a.imshow(mosaic,extent=(0,w+stride,h,0),interpolation="none")
    a.axis("off")
    for x,color,label in [(0,A,"Test"),(stride,B,"Train")]:
        a.add_patch(Rectangle((x,0),w,h,fc="none",ec=color,lw=1.4,clip_on=False))
        a.text(x+w/2,h+9,label,va="top",ha="center",color=color)
    a.add_patch(Rectangle((stride,0),w-stride,h,fc="none",hatch="//",ec=R,lw=.8))
    a.annotate("",(0,-11),(stride,-11),annotation_clip=False,
               arrowprops=dict(arrowstyle="<->",lw=.8,shrinkA=0,shrinkB=0))
    a.text(stride+7,-11,f"Stride {stride} px",va="center")
    for x,c,label in [(342,B,"Train"),(393,A,"Test"),(440,R,"Overlap")]:
        fig.add_artist(Rectangle((x/W,1-10/H),12/W,6/H,transform=fig.transFigure,
                                 fc="none",ec=c,ls="--" if c==R else "-",lw=1))
        txt(x+16,7,label)
    for i,p in enumerate(d["examples"]):
        y=20+i*68
        for j,img in enumerate(p["images"]):
            path=folder/img["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==img["sha256"]
            a=axis(216+68*j,y,61,61)
            with Image.open(path) as im:
                a.imshow(np.asarray(im),extent=(0,im.width,im.height,0),interpolation="none")
                a.add_patch(Rectangle((0,0),im.width,im.height,fc="none",ec=[B,A][j],lw=1.3,clip_on=False))
                x0,y0,w,h=img["box_xywh"]
                a.add_patch(Rectangle((x0,y0),w,h,fc="none",ec=R,lw=1.2,ls="--",clip_on=False))
            a.axis("off")
        txt(357,y+9,p["dataset"],bold=True)
        txt(357,y+23,f'(dx, dy) = ({p["dx"]}, {p["dy"]}) px')
        txt(357,y+37,f'Overlap {p["area"]:.2%}')
        txt(357,y+51,f'Luma/Grad r  {p["luma"]:.4f} / {p["gradient"]:.4f}')
    head(1,166,"c","RRSHID (9 clusters)")
    head(320,166,"d","Test overlap coverage (%)")
    for i,(c,n) in enumerate(zip([B,T,A],["Train","Val","Test"])):
        txt(155+i*48,166,"■",8,c)
        txt(166+i*48,166,n)
    for j,title in enumerate(["Official","Scene-disjoint"]):
        a=axis(21+j*141,194,133,91)
        a.set(xlim=(0,1),ylim=(8.5,-.5))
        a.axis("off")
        txt(85+j*144,183,title,8,INK,True,"center")
        for i,row in enumerate(d["clusters"]):
            left=0
            for key,n,c in zip(SPLITS,row["official"],[B,T,A]):
                width=n/sum(row["official"]) if not j else float(key==row["new"])
                a.barh(i,width,height=.70,left=left,color=c)
                left+=width
            if j==0:
                a.text(-.035,i,"C"+str(row["cluster"]),va="center",ha="right",size=8)

    a=axis(331,182,174,84,"y")
    for i,((n,m),c) in enumerate(zip(d["coverage"],[R,A,G])):
        pct=100*n/m
        a.bar(i,pct,width=.47,color=c)
        a.text(i,pct+4,f"{n}/{m}\n{pct:.1f}%",ha="center",va="bottom",size=8)
    a.set(xlim=(-.55,2.55),ylim=(0,135),yticks=[0,50,100],xticks=range(3),
          xticklabels=["RRSHID","SateHaze1k*","RICE1¹"])
def dots(a,x,stats,c,vertical=True):
    m,sd=stats["mean"],stats["sd"]
    shift=x+np.array([-.13,.055,.18] if vertical else [-.27,.16,.31])
    vals=stats["values"]
    a.scatter(*( (shift,vals) if vertical else (vals,shift) ),s=10,fc=c,alpha=.83,
              ec="white",lw=.35,zorder=5)
    a.errorbar(*((x,m) if vertical else (m,x)),**({"yerr":sd} if vertical else {"xerr":sd}),
               fmt="D",ms=4.5,mfc=c,mec=INK,mew=.7,ecolor=INK,elinewidth=1,capsize=2.5,zorder=3)



def intervention(d):
    canvas(196)
    head(1,7,"a","Teacher intervention")
    head(165,7,"b","Student PSNR")
    head(309,7,"c","Paired gains")
    txt(499,21,"W:L",align="center")
    a=axis(28,37,126,111,"y")
    for i,(label,c) in enumerate(zip(["Normal","Zero","Shuffled"],[B,V,A])):
        for j,row in enumerate(d["teacher_val"]):
            x=j+(i-1)*.26
            a.bar(x,row[i],width=.235,color=c,label=label if not j else None)
            if i:
                a.text(x,row[i]+.32,f"{row[i]-row[0]:.2f}".replace("-","−"),
                       ha="center",rotation=90,va="bottom")
    a.set(ylim=(15,29),yticks=range(15,30,2),ylabel="Val PSNR (dB)",xticks=[0,1],
          xticklabels=["Prior\nTeacher","Oracle\nTeacher"])
    a.legend(ncol=3,loc="lower center",bbox_to_anchor=(.42,1),columnspacing=.6,
             handlelength=.8,handletextpad=.3,borderaxespad=0)
    ref=a.axhline(d["rgb_val"],lw=.55,ls="--",color="black",zorder=3)
    a.add_artist(a.get_legend())
    a.legend([ref],[f'RGB Teacher ({d["rgb_val"]:.2f} dB)'],loc="upper center",
             bbox_to_anchor=(.42,-.22),handlelength=1.6,handletextpad=.4)
    b=axis(193,37,101,111,"y")
    b.set_ylabel("Test PSNR (dB)",labelpad=2)
    txt(240,23,"3 seeds, mean ± SD",align="center")
    for i,(n,v) in enumerate(d["students"].items()):
        dots(b,i,v,COL[n])
    b.set(ylim=(20.35,23.65),xlim=(-.6,4.55),yticks=[21,22,23],xticks=range(5))
    b.set_xticklabels(["RGB Student",E,P,O,Z],rotation=44,ha="right",rotation_mode="anchor")
    b.annotate("",(.52,d["students"][S]["mean"]),(.52,d["students"][E]["mean"]),
               arrowprops=dict(arrowstyle="<->",lw=1,color=B))
    b.text(.70,21.76,f'+{d["gain"]:.2f} dB',size=8,color=B,weight="bold")

    c=axis(399,30,85,136,"x")
    bound=max(max(abs(x) for x in s["values"]+[s["mean"]+s["sd"],s["mean"]-s["sd"]]) for s in d["pairs"])
    c.set(xlim=(-bound*1.12,bound*.68),ylim=(4.5,-.5),yticks=[],xticks=[-.6,-.3,0,.3],xlabel="ΔPSNR (dB)")
    c.set_xticklabels(["−0.6","−0.3","0","+0.3"])
    c.spines["left"].set_visible(False)

    c.axvline(0,ls="--",lw=.8,color=R)
    c.tick_params(labelsize=7.2)
    for i,v in enumerate(d["pairs"]):
        domain="SateHaze1k" if v["domain"]=="sate" else "RRSHID"
        y=30+(i+.5)*136/5
        txt(306,y-4.6,domain+(" (Thick)" if v["tier"]=="Thick" else ""))
        txt(306,y+4.6,v["left"]+" − "+v["right"],7.5)
        txt(499,y,f'{v["wins"]}:{v["losses"]}',align="center")
        dots(c,i,v,COL[v["left"]],False)


def callout(a,x,y,tx,ty,text,color=INK,align="left"):
    a.annotate(text,(x,y),(tx,ty),ha=align,va="center",color=color,
               arrowprops=dict(arrowstyle="-",lw=.55,color=V,shrinkB=4,connectionstyle="arc3,rad=.24" if text.startswith("RGB-KD\n") else "arc3"))


def efficiency(d):
    canvas(192)
    head(1,7,"a","RRSHID restoration")
    head(265,7,"b","HazyDet v2 blind test")
    data=d["restoration"]
    a=axis(35,30,210,134,"both")
    a.set(xlim=(0,80),ylim=(21.26,22.19),yticks=[21.4,21.6,21.8,22],xticks=[0,20,40,60,80],
          ylabel="Test PSNR (dB, Last)",xlabel="512 × 512 latency (ms, FP32, RTX 4090)")
    labels={S:(12,21.34),E:(12,22.11),P:(11,21.79),MIX:(35,21.97),DF:(35,21.79),GRID:(44,21.37)}
    scale=21
    for n,row in data.items():
        x,y=row["ms"],row["mean"]
        c=COL[n]
        if "sd" in row:
            a.errorbar(x,y,yerr=row["sd"],fmt="none",color=INK,capsize=3,lw=.8,zorder=5)
        a.scatter(x,y,s=row["params"]/1e6*scale,ec=c,fc=c if "sd" in row else "none",lw=.8,alpha=.85,zorder=4)
        callout(a,x,y,*labels[n],n,B if n==E else INK)

    low,high=[data[k]["mean"] for k in (S,E)]
    x_gain=3.5
    for k,y in [(S,low),(E,high)]:
        a.plot([x_gain,data[k]["ms"]-1.2],[y,y],lw=.55,color=B)
    a.annotate("",(x_gain,high),(x_gain,low),
               arrowprops=dict(arrowstyle="<->",lw=.8,color=B,shrinkA=0,shrinkB=0))
    a.text(7,(high+low)/2,f"{high-low:+.2f} dB",rotation=90,ha="center",va="center",color=B)
    handles=[Line2D([],[],marker="o",mfc="none",mec=G,ls="none",ms=np.sqrt(k*scale),label=f"{k}M") for k in (1,3,5)]
    a.legend(handles=handles,ncol=3,handletextpad=.3,columnspacing=.5,handlelength=1.4,loc="upper right")
    txt(143,20,"● 3 seeds ± SD     ○ 1 seed",align="center")
    a.text(18,21.6,f'{d["savings"][MIX]:.1f}% lower latency vs MixDehazeNet-S\n{d["savings"][DF]:.1f}% vs DehazeFormer-S',
           color=B,fontsize=7.5,va="center")
    b=axis(292,30,211,134,"both")
    b.set(xlim=(0,80),ylim=(16,21.6),yticks=range(16,22),xticks=range(0,81,20),
          ylabel="AP50:95 (%)",xlabel="720p end-to-end p95 (ms, FP16, RTX 4090)")
    budget=33.33
    b.axvspan(0,budget,color=T,alpha=.08)
    b.axvline(budget,color=R,ls="--",lw=1)
    b.text(budget,21.97,f"30 FPS budget ({budget:.2f} ms)",ha="center",va="center",size=8,color=R)
    for n,v in d["deployment"].items():
        x,y=v["ms"],v["ap"]
        b.scatter(x,y,s=39,color=COL[n],marker="D" if n==E else "o",zorder=4)
        pos={"Raw":(1,20),E:(31,18.82),MIX:(39,17.38),DF:(77,20.49)}
        callout(b,x,y,*pos[n],n+f'\nAP50 {v["ap50"]:.1f}%',COL[n] if n in (E,"Raw") else INK,
                "right" if n in (DF,E) else "left")

def supplement(d):
    canvas(188)
    head(1,7,"a","Scene exposure sensitivity")
    head(264,7,"b","Checkpoint selection variability")
    a=axis(37,49,208,114,"y")
    a.axhline(0,color=R,ls="--",lw=.85)
    a.set(xlim=(-.58,2.54),ylim=(-1.3,1.61),yticks=[-1,-.5,0,.5,1,1.5],
          ylabel="ΔPSNR (dB)",xticks=range(3),xticklabels=["Overall","Exposed (45)","Unexposed (90)"])
    for j,(n,vals) in enumerate(d["exposure"].items()):
        for i,v in enumerate(vals):
            dots(a,i+(-.22 if j==0 else .05),v,[G,T][j])
    a.scatter(.33,d["exploratory"],marker="D",s=24,ec=V,fc="white",zorder=6)

    txt(28,23,"◆ RGB Student",8,G)
    txt(109,23,"◆ GridDehazeNet",8,T)
    txt(28,36,"◇ DehazeFormer-S (1 seed)")
    b=axis(292,49,211,114,"y")
    b.set(ylim=(0,1.45),yticks=[0,.4,.8,1.2],ylabel="Test PSNR sample SD (dB)",xticks=range(5),
          xticklabels=["RGB\nStudent","RGB-\nKD","Prior-\nKD","Oracle-\nKD","Zero-\nKD"])
    for i,c in enumerate([B,A]):
        bars=b.bar(np.arange(5)+(-.18 if not i else .18),[r[i] for r in d["selection"].values()],
                   width=.32,color=c,label=["Last","Best (Val PSNR)"][i])
        b.bar_label(bars,fmt="%.2f",padding=1.3,fontsize=7)
    b.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2,handlelength=1,handletextpad=.4)



if __name__=="__main__":
    out=ROOT/"figures"
    folder=out/"plot_data"
    data=json.loads((folder/"values.json").read_text(encoding="utf-8"))
    for fname,f,d in zip(FILES,[scene,intervention,efficiency,supplement],data["figures"]):
        f(d,folder) if f==scene else f(d)
        pdf,png=[out/(fname+"."+ext) for ext in ("pdf","png")]
        opts=dict(bbox_inches="tight",pad_inches=.04,dpi=600)
        fig.savefig(pdf,metadata={"CreationDate":None,"ModDate":None},**opts)
        fig.savefig(png,**opts)
        plt.close(fig)
