"""ICME figures. Offline: python scripts/plot_paper_figures.py --from-bundle figures/plot_data
Dependencies: numpy, pillow, matplotlib. CPU only. No project modules required.
"""
import argparse
import hashlib
import json
import re
import statistics as st
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import Rectangle, Polygon
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FILES = ["fig1_scene_overlap_audit", "fig2_prior_ablation_and_intervention",
         "fig3_efficiency_and_deployment", "fig_s1_exposure_and_selection"]
S, E, P, O, Z = "RGB Student", "RGB-KD", "Prior-KD", "Oracle-KD", "Zero-KD"
GRID, MIX, DF = "GridDehazeNet", "MixDehazeNet-S", "DehazeFormer-S"
NAMES = dict(zip((S,E,P,O,Z),("S0_hold80","E0_u80","E1_u80","E_lupi","E_lupi_zero")))
B,T,A,R,G,V = "#2B4C7E","#4B9A94","#E09632","#C84B31","#6E7781","#7A68A6"
INK="#182A40"
COL=dict(zip(NAMES,(G,B,T,A,V)))
COL.update({GRID:G,MIX:V,DF:G,"Raw":R})
SPLITS=["train","val","test"]
FONT=next(x for x in ("Times New Roman","Nimbus Roman","Liberation Serif","DejaVu Serif")
          if x in {f.name for f in fm.fontManager.ttflist})
mpl.rcParams.update({"font.family":FONT,"pdf.fonttype":42,"ps.fonttype":42,
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.55,
    "axes.edgecolor":G,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,
    "xtick.major.size":2,"ytick.major.size":2,"xtick.major.pad":2,"ytick.major.pad":2,
    "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
    "legend.fontsize":8,"font.size":7.25,"legend.frameon":False,"axes.axisbelow":True})


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def extract(folder):
    folder.mkdir(parents=True,exist_ok=True)
    sources={}
    def load(key,path,md=False):
        p=ROOT/path
        sources[key]=dict(path=str(p.resolve()),sha256=digest(p))
        raw=p.read_text(encoding="utf-8")
        return raw if md else json.loads(raw)
    def report(key,name):
        return load(key,"reports/"+name+".json")
    wave=report("W2","wave2_final_3seed_and_closure")
    first=report("W1","wave1_causal_and_dev_gates")
    audit=first["audit"]
    rr=load("RR","configs/rrshid_clean_cluster_split_seed42.json")
    sat=load("SAT","configs/satehaze1k_clean_split_manifest_seed42.json")
    rice=load("RICE","reports/phase1_split_audit.md",True).split("## RICE1")[-1]
    total=int(re.search(r'test=(\d+)',rice)[1])
    hits=int(re.search(r'and \*\*(\d+) test',rice.split("### train vs test")[1])[1])
    r=load("RE","runs/hold80_cos20/rrshid_cluster_audit.json")
    s=load("SE",next(ROOT.parent.glob("pphd-phase1-5-*/evidence/full_scene_scan_zero_floor.json")))
    assert sources["RE"]["sha256"]==audit["rrshid"]["sha256"]
    assert sources["SE"]["sha256"]==audit["sate"]["sha256"]
    rows=[dict(row,new=k) for k in SPLITS for row in rr[k]]
    rows.sort(key=lambda v:(SPLITS.index(v["official_split"]),
              ["thin_fog","moderate_fog","thick_fog"].index(v["tier"]),Path(v["target"]).name))
    clusters=[]
    for i in sorted({v["cluster"] for v in rows}):
        group=[v for v in rows if v["cluster"]==i]
        assert len({v["new"] for v in group})==1
        counts=Counter(v["official_split"] for v in group)
        clusters.append(dict(cluster=i,official=[counts[k] for k in SPLITS],new=group[0]["new"]))
    cross=sum(rows[e["left"]]["new"]!=rows[e["right"]]["new"] for e in r["edge_records"])
    assert cross==0
    examples=[]
    for dataset,items,edges,tag in [("RRSHID",rows,r["edge_records"],"official_split"),
                                    ("SateHaze1k",s["records"],s["edges"],"split")]:
        choices=[e for e in edges if items[e["left"]][tag]=="train" and items[e["right"]][tag]=="test"]
        if dataset=="RRSHID":
            choices=[e for e in choices if sorted(map(abs,e["shift"])) in ([0,179],[0,180])]
        else:
            choices=[e for e in choices if "moderate" in items[e["right"]]["target"].lower()]
        choices.sort(key=lambda e:-e["gradient_cosine"])
        def detail(edge):
            name=items[edge["left"]]["target"]
            with Image.open(ROOT.parent/"datasets"/dataset/name) as im:
                v=np.asarray(im.convert("L"),float)
            return np.std(v)+np.std(np.diff(v,axis=0))
        edge=max(choices[:16],key=detail) if dataset=="RRSHID" else choices[0]
        sy,sx=edge["shift"]
        pair=dict(dataset=dataset,dx=sx,dy=sy,area=edge["overlap"],luma=edge["luma_cosine"],
                  gradient=edge["gradient_cosine"],edge=[edge["left"],edge["right"]],images=[])
        crops=[]
        for side,sign in [("left",1),("right",-1)]:
            name=items[edge[side]]["target"]
            src=ROOT.parent/"datasets"/dataset/name
            dest=folder/(dataset+"_"+side+".png")
            with Image.open(src) as im:
                rgb=im.convert("RGB")
                rgb.save(dest)
                w,h=rgb.size
                x,y=max(0,sign*sx),max(0,sign*sy)
                box=[x,y,w-abs(sx),h-abs(sy)]
                crops.append(np.array(rgb.convert("L"))[y:y+box[3],x:x+box[2]])
            pair["images"].append(dict(image_id=name,file=dest.name,box_xywh=box,sha256=digest(dest)))
        assert np.corrcoef(*[v.ravel() for v in crops])[0,1]>.94
        examples.append(pair)
    sc=sat["counts"]
    fig1=dict(sources=["RR","SAT","RE","SE","RICE","W1"],examples=examples,clusters=clusters,
              new_counts=[len(rr[k]) for k in SPLITS],cross=cross,sate_clusters=len(set(sat["scene_membership"].values())),
              sate_counts=[sc["train"],sc["val"],sum(sc["test_by_subset"].values())],
              coverage=[[audit[d][key]["direct"][1],audit[d][key]["sizes"][1]] for d,key in
                        [("rrshid","train"),("sate","train+val")]]+[[hits,total]],
              sate_direct=audit["sate"]["train+val"]["direct"][0],sate_closure=sc["test_scene_excluded"],
              package=len(s["records"]))
    closure=report("C","phase3c2_external_sota_closure")
    prior=report("A","phase4a_ood_sft_hazydet_probe")["sft"]
    oracle=report("L","phase4_pivot_truelupi_v2_gate")["teacher"]["split"]
    rgb=closure["new_runs"]["sate"]["T_rgb_hold80"]
    def triple(x):
        v=x["psnr"]["values"]
        assert np.isclose(st.stdev(v),x["psnr"]["sd"])
        return dict(values=v,mean=st.mean(v),sd=st.stdev(v))
    def summary(d,name,k="last"):
        return triple(wave["summary"][f"{d}>{d}/{k}"][NAMES[name]]["Overall"])
    def contrast(d,a,b,t="Overall"):
        v=triple(wave["paired"][f"{d}>{d}/last"][a+" - "+b][t])
        return dict(v,wins=sum(x>0 for x in v["values"]),losses=sum(x<0 for x in v["values"]))
    teacher=[list(prior["sate"]["psnr"][k] for k in ("original","zero","spatial_shuffle")),
             [oracle["val"]["metrics"][k]["Overall"]["psnr"] for k in ("oracle","zero","shuffled")]]
    students={n:summary("sate",n) for n in NAMES}
    tests=[("sate",P,E,"Overall"),("sate",O,E,"Overall"),("sate",O,Z,"Overall"),
           ("rrshid",P,E,"Overall"),("rrshid",P,E,"Thick")]
    fig2=dict(sources=["W2","C","A","L"],teacher_val=teacher,rgb_val=rgb["validation_psnr_96_to_100"][-1],
              teacher_deltas=[[b-a,c-a] for a,b,c in teacher],
              teacher_test=[oracle["test"]["metrics"]["oracle"]["Overall"]["psnr"],
                            rgb["test"]["last"]["metrics"]["Overall"]["psnr"]],
              rr_shuffle=prior["rrshid"]["delta_psnr"]["spatial_shuffle"],students=students,
              seeds=wave["seeds"],gain=students[E]["mean"]-students[S]["mean"],
              pairs=[dict(domain=d,left=a,right=b,tier=t,**contrast(d,NAMES[a],NAMES[b],t)) for d,a,b,t in tests])
    timings={v["model"]:v for v in closure["efficiency"]["rows"]}
    restoration={}
    for n in (E,P,S,GRID,MIX,DF):
        key="S0_baseline" if n==S else NAMES[P] if n in (P,E) else n
        t=timings[key]
        values=summary("rrshid",n) if n in (E,P) else dict(mean=closure["complete_tables"]["rrshid"][
            "S0_u80" if n==S else n]["test"]["last"]["metrics"]["Overall"]["psnr"])
        restoration[n]=dict(ms=t["latency_512_ms"],params=t["parameters"],timing_source=key,**values)
    det=wave["detection"]
    deployment={}
    for k,t in det["timing"].items():
        v=det["scores"][k]["clear"]
        deployment[E if k==NAMES[E] else k]=dict(ms=t["p95"],ap50=100*v["ap50"],ap=100*v["ap5095"])
    fig3=dict(sources=["C","W2"],restoration=restoration,deployment=deployment,
              savings={n:100*(1-restoration[E]["ms"]/restoration[n]["ms"]) for n in (MIX,DF)},
              blind_n=det["geometry"]["count"])
    exp={n:[contrast("sate",a+"_ov118",a,k) for k in ("Overall","Exposed45","Unexposed90")]
         for n,a in [(S,NAMES[S]),(GRID,GRID)]}
    extra=dict(sources=["W1","W2"],exposure=exp,exploratory=first["overlaps"]["last"][DF]["delta"]["Overall"],
               selection={n:[students[n]["sd"],summary("sate",n,"best")["sd"]] for n in NAMES})
    data=dict(sources=sources,figures=[fig1,fig2,fig3,extra])
    (folder/"values.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return data


# Layout in typographic points, including a fixed tight-bbox anchor.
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
        a.grid(axis=grid,color="#96A3AB",ls=(0,(3,3)),alpha=.35,lw=.55)
    return a


def txt(x,y,s,size=7.25,c=INK,bold=False,align="left",**kw):
    return fig.text(x/W,1-y/H,s,fontsize=size,color=c,weight="bold" if bold else "normal",
                    ha=align,va="center",**kw)


def head(x,y,key,title):
    txt(x,y,"("+key+")",9,B,True)
    txt(x+18,y,title,9,INK,True)


def line(x,y,x2,y2,color="#CED6DC",lw=.6):
    fig.add_artist(Line2D([x/W,x2/W],[1-y/H,1-y2/H],transform=fig.transFigure,color=color,lw=lw))


def scene(d,folder):
    canvas(282)
    head(1,7,"a","Image-level splitting")
    head(202,7,"b","Registered GT pairs")
    txt(363,7,"Train",8,B,True)
    txt(405,7,"Test",8,"#995916",True)
    txt(439,7,"Shared area",8,R,True)
    line(192,0,192,132)
    a=axis(2,20,179,90)
    a.set(xlim=(0,179),ylim=(90,0))
    a.axis("off")
    a.add_patch(Rectangle((0,0),179,90,fc="#EEF2ED"))
    rng=np.random.default_rng(42)
    for i in range(15):
        for j in range(8):
            a.add_patch(Rectangle((i*12,j*12),11,11,fc=rng.choice(["#DFE7DE","#CEDBD3","#E2E1CC"]),ec="none"))
    for x in [12,36,96,132,168]:
        for y in [12,36,48,72]:
            a.add_patch(Rectangle((x+1,y+1),7,4,fc="#9CAAAA",ec="none"))
    a.add_patch(Polygon([(0,78),(55,59),(125,68),(179,14),(179,26),(129,77),(56,69),(0,90)],fc="#B6D1DB"))
    for x,c,t,tx in [(30,B,"Train",33),(77,A,"Test",118)]:
        a.add_patch(Rectangle((x,10),68,68,ec=c,lw=1.6,fc=c+"16"))
        a.text(tx,21,t,color="white",weight="bold",size=8,bbox=dict(fc=c if c==B else "#A86210",ec="none",pad=2))
    a.add_patch(Rectangle((77,10),21,68,fc=R+"29",ec=R,ls="--",lw=1.2,hatch="///"))
    a.annotate("",(77,84),(30,84),arrowprops=dict(arrowstyle="<->",color=INK,lw=.9))
    a.text(83,86,"Stride",size=7.5)
    txt(91,119,"Adjacent windows share ground content.",align="center")
    txt(91,130,"Random split  /  fixed stride",7,G,align="center")
    for i,p in enumerate(d["examples"]):
        y=18+i*60
        for j,img in enumerate(p["images"]):
            path=folder/img["file"]
            assert digest(path)==img["sha256"]
            a=axis(203+59*j,y,55,55)
            with Image.open(path) as im:
                a.imshow(np.asarray(im),extent=(0,im.width,im.height,0),interpolation="none")
                px=im.width/55
            x0,y0,w,h=img["box_xywh"]
            for color,lw,ls in [("white",2.1,"-"),(R,1.3,(0,(3,1.6)))]:
                a.add_patch(Rectangle((x0,y0),w,h,fill=False,ec=color,lw=lw,ls=ls,clip_on=False))
            a.axis("off")
            line(203+59*j,y-1,258+59*j,y-1,[B,A][j],1.8)
        txt(328,y+7,p["dataset"]+("  /  Moderate" if i else ""),8.4,INK,True)
        txt(328,y+21,f'(dx, dy) = ({p["dx"]}, {p["dy"]}) px',7.5)
        txt(328,y+34,f'Overlap   {p["area"]:.2%}',8,R,True)
        txt(328,y+47,f'Luma r = {p["luma"]:.4f}    Gradient r = {p["gradient"]:.4f}',7.1)
    line(1,140,W-1,140)
    head(1,151,"c","RRSHID cluster membership")
    for j,(label,c) in enumerate(zip(["Train","Val","Test"],[B,T,A])):
        txt(177+j*40,151,"■",8,c)
        txt(186+j*40,151,label,8)
    for j,title in enumerate(["Official","Scene-disjoint"]):
        a=axis(21+j*141,173,133,82)
        a.set(xlim=(0,1),ylim=(8.5,-.5))
        a.axis("off")
        txt(85+j*144,165,title,8,INK,True,"center")
        for i,row in enumerate(d["clusters"]):
            left=0
            for key,n,c in zip(SPLITS,row["official"],[B,T,A]):
                width=n/sum(row["official"]) if not j else float(key==row["new"])
                a.barh(i,width,height=.70,left=left,color=c)
                left+=width
            if j==0:
                a.text(-.035,i,"C"+str(row["cluster"]),va="center",ha="right",size=7)
    tr,va,te=d["new_counts"]
    txt(1,264,f'Train / Val / Test   {tr:,} / {va} / {te}     •     {d["cross"]} cross-split edges',7.35,B,True)
    txt(1,276,'SateHaze1k*   '+str(d["sate_clusters"])+' clusters   →   '+" / ".join(map(str,d["sate_counts"])),7.2)
    line(302,147,302,281)
    head(310,151,"d","Test overlap coverage (%)")
    a=axis(329,172,176,65,"y")
    for i,((n,m),c) in enumerate(zip(d["coverage"],[R,A,G])):
        pct=100*n/m
        a.bar(i,pct,width=.47,color=c)
        a.text(i,pct+4,f"{n}/{m}\n{pct:.1f}%",ha="center",va="bottom",size=7.2,weight="bold")
    a.set(xlim=(-.55,2.55),ylim=(0,118),yticks=[0,50,100],xticks=range(3),
          xticklabels=["RRSHID","SateHaze1k*","RICE1¹"])
    txt(309,257,f'* {d["package"]:,} RGB pairs. Train pool: {d["sate_direct"]} direct, {d["sate_closure"]} linked.',7)
    txt(309,269,"¹ RICE1: top-20 registration screen only.",7)


def dots(a,x,stats,c,vertical=True):
    m,sd=stats["mean"],stats["sd"]
    shift=x+np.array([-.13,.055,.18] if vertical else [-.27,.16,.31])
    vals=stats["values"]
    a.scatter(*( (shift,vals) if vertical else (vals,shift) ),s=10,fc=c,alpha=.83,
              ec="white",lw=.35,zorder=5)
    a.errorbar(*((x,m) if vertical else (m,x)),**({"yerr":sd} if vertical else {"xerr":sd}),
               fmt="D",ms=4.5,mfc=c,mec=INK,mew=.7,ecolor=INK,elinewidth=1,capsize=2.5,zorder=3)


def intervention(d):
    canvas(188)
    head(1,7,"a","Teacher intervention")
    head(164,7,"b","Student PSNR")
    head(316,7,"c","Paired gains")
    txt(1,22,"SateHaze1k Val  /  1-seed",7.5,G)
    txt(164,22,"SateHaze1k Test  /  Last",7.5,G)
    txt(316,22,"Test  /  Last       Mean ± SD",7.5,G)
    txt(506,22,"W / L",7.2,INK,True,"right")
    a=axis(26,49,125,81,"y")
    for i,(label,c) in enumerate(zip(["Normal","Zero","Shuffled"],[B,V,A])):
        a.bar(np.arange(2)+(i-1)*.235,[row[i] for row in d["teacher_val"]],width=.214,color=c,label=label)
    a.axhline(d["rgb_val"],ls="--",lw=.85,color=R)
    a.set(ylim=(0,31),yticks=[0,10,20,30],ylabel="Val PSNR (dB)",xticks=[0,1],xticklabels=["Prior Teacher","Oracle Teacher"])
    a.legend(ncol=3,loc="lower center",bbox_to_anchor=(.45,1.025),columnspacing=.55,
             handlelength=.8,handletextpad=.25,borderaxespad=0)
    txt(1,152,"Δ Zero / Shuffle (dB)",7,INK,True)
    for i,(z,s) in enumerate(d["teacher_deltas"]):
        txt(1,163+10*i,["Prior","Oracle"][i]+f"   {z:+.2f} / {s:+.2f}",7.15)
    txt(90,152,"RGB Val",7,R,True)
    txt(90,163,f'{d["rgb_val"]:.2f} dB',7,R)
    b=axis(185,41,119,89,"y")
    for i,(n,v) in enumerate(d["students"].items()):
        dots(b,i,v,COL[n])
    b.set(ylim=(20.35,23.65),xlim=(-.6,4.55),yticks=[21,22,23],xticks=range(5))
    b.set_xticklabels(["RGB Student",E,P,O,Z],rotation=37,ha="right",rotation_mode="anchor")
    band=[x for n,v in d["students"].items() if n!=S for x in v["values"]]
    b.axhspan(min(band)-.05,max(band)+.05,color=B,alpha=.055)
    b.annotate("",(.52,d["students"][S]["mean"]),(.52,d["students"][E]["mean"]),
               arrowprops=dict(arrowstyle="<->",lw=1,color=B))
    b.text(.70,21.76,f'+{d["gain"]:.2f} dB',size=8,color=B,weight="bold")
    txt(186,32,"3-seed mean ± SD (dB)",7.2,INK)
    c=axis(409,32,73,112,"x")
    bound=max(max(abs(x) for x in s["values"]+[s["mean"]+s["sd"],s["mean"]-s["sd"]]) for s in d["pairs"])
    c.set(xlim=(-bound*1.12,bound*.68),ylim=(4.5,-.5),yticks=[],xticks=[-.6,-.3,0,.3],xlabel="ΔPSNR (dB)")
    c.set_xticklabels(["−0.6","−0.3","0","+0.3"])
    c.spines["left"].set_visible(False)
    c.axvline(0,ls="--",lw=.9,color=R)
    for i,v in enumerate(d["pairs"]):
        domain="SateHaze1k" if v["domain"]=="sate" else "RRSHID"
        y=32+(i+.5)*112/5
        txt(315,y-4.5,domain+(" · Thick" if v["tier"]=="Thick" else ""),7,B,True)
        txt(315,y+4.5,v["left"]+" − "+v["right"],7)
        txt(505,y,f'{v["wins"]}/{v["losses"]}',7.3,INK,True,"right")
        dots(c,i,v,COL[v["left"]],False)
    txt(165,172,f'SateHaze1k Test: Oracle vs RGB teacher {d["teacher_test"][0]-d["teacher_test"][1]:+.2f} dB.    RRSHID Val: Prior shuffle {d["rr_shuffle"]:+.3f} dB.',7.1,B)
    txt(W/2,183,"Paired student seeds "+"/".join(map(str,d["seeds"]))+", conditional on fixed seed-42 teachers.",7.3,INK,False,"center")


def callout(a,x,y,tx,ty,text,color=INK,align="left"):
    a.annotate(text,(x,y),(tx,ty),ha=align,va="center",color=color,fontsize=7.25,
               arrowprops=dict(arrowstyle="-",lw=.55,color=G,shrinkA=1,shrinkB=3),
               bbox=dict(fc="white",ec="none",alpha=.9,pad=.55))


def efficiency(d):
    canvas(193)
    head(1,7,"a","RRSHID restoration")
    head(261,7,"b","HazyDet v2 blind test")
    data=d["restoration"]
    txt(1,21,"Last   /   3-seed ± SD (filled)   ·   1-seed (open)",7.3,G)
    txt(261,21,f'Clear-adapted YOLO11s   /   {d["blind_n"]} images   /   CUDA NMS',7.3,G)
    a=axis(35,44,211,120,"both")
    a.set(xlim=(0,78),ylim=(21.27,22.12),yticks=[21.4,21.6,21.8,22],xticks=[0,20,40,60],
          ylabel="RRSHID Test PSNR (dB, Last)",xlabel="512 × 512 latency (ms, FP32, RTX 4090)")
    labels={S:(13,21.46),E:(14,22.045),P:(12,21.78),MIX:(35,21.98),DF:(35,21.77),GRID:(44,21.37)}
    scale=52
    skyline=[]
    for n,row in sorted(data.items(),key=lambda item:(item[1]["ms"],-item[1]["mean"])):
        x,y=row["ms"],row["mean"]
        if not skyline or y>skyline[-1][1]:
            skyline.append((x,y))
        c=COL[n]
        if "sd" in row:
            a.errorbar(x,y,yerr=row["sd"],fmt="none",color=INK,capsize=3,lw=1.15,zorder=5)
        a.scatter(x,y,s=row["params"]/1e6*scale,ec=c,fc=c if "sd" in row else "none",lw=1.15,alpha=.85,zorder=4)
        callout(a,x,y,*labels[n],n,B if n==E else INK)
    a.text(3,21.65,"Frontier",rotation=90,size=7,color=B,ha="center",va="center")
    a.plot(*zip(*skyline),ls="--",lw=1,color=B,zorder=2)
    handles=[Line2D([],[],marker="o",mfc="none",mec=G,ls="none",ms=np.sqrt(k*scale),label=f"{k}M") for k in (1,3,5)]
    a.legend(handles=handles,ncol=3,handletextpad=.5,columnspacing=.65,handlelength=1.95,
             loc="center",bbox_to_anchor=(.58,1.09),borderaxespad=0)
    a.text(.01,1.09,"Params",ha="left",va="center",transform=a.transAxes,size=8)
    a.text(25,21.6,f'RGB-KD latency reduction\n{d["savings"][MIX]:.1f}% vs MixDehazeNet-S\n{d["savings"][DF]:.1f}% vs DehazeFormer-S',
           color=B,fontsize=7,va="center",bbox=dict(fc="#EFF4FA",ec="none",pad=3))
    b=axis(288,44,215,120,"both")
    b.set(xlim=(0,80),ylim=(16,21.6),yticks=range(16,22),xticks=range(0,81,20),
          ylabel="AP50:95 (%)",xlabel="720p end-to-end p95 (ms, FP16, RTX 4090)")
    budget=33.33
    b.axvspan(0,budget,color=T,alpha=.08)
    b.axvline(budget,color=R,ls="--",lw=1)
    b.text(budget,21.92,f"30 FPS budget ({budget:.2f} ms)",ha="center",va="center",size=8,color=R)
    for n,v in d["deployment"].items():
        x,y=v["ms"],v["ap"]
        b.scatter(x,y,s=39,color=COL[n],marker="D" if n==E else "o",zorder=4)
        pos={"Raw":(2,20),E:(30,18.82),MIX:(39,17.38),DF:(77,20.49)}
        callout(b,x,y,*pos[n],n+f'\nAP50 {v["ap50"]:.1f}%',COL[n] if n in (E,"Raw") else INK,
                "right" if n in (DF,E) else "left")


def supplement(d):
    canvas(178)
    head(1,7,"a","Scene exposure sensitivity")
    head(264,7,"b","Checkpoint selection variability")
    txt(1,21,"Overlap-118 − Clean-0   /   Last   /   3-seed mean ± SD",7.3,G)
    txt(264,21,"SateHaze1k Test   /   3 student seeds   /   1 Val cluster",7.3,G)
    a=axis(33,47,210,104,"y")
    a.axhline(0,color=R,ls="--",lw=.85)
    a.set(xlim=(-.58,2.54),ylim=(-1.3,1.61),yticks=[-1,-.5,0,.5,1,1.5],
          ylabel="ΔPSNR (dB)",xticks=range(3),xticklabels=["Overall","Exposed (45)","Unexposed (90)"])
    for j,(n,vals) in enumerate(d["exposure"].items()):
        for i,v in enumerate(vals):
            dots(a,i+(-.22 if j==0 else .05),v,[B,T][j])
    a.scatter(.33,d["exploratory"],marker="D",s=24,ec=V,fc="white",zorder=6)
    for x,c,label in [(6,B,S),(94,T,GRID)]:
        txt(x,35,"◆",8,c)
        txt(x+11,35,label,8)
    txt(176,35,"◇",9,V)
    txt(187,35,"1-seed¹",8)
    txt(3,172,"¹ DehazeFormer-S, exploratory (overall only).",7,G)
    b=axis(292,47,211,104,"y")
    b.set(ylim=(0,1.45),yticks=[0,.4,.8,1.2],ylabel="Test PSNR sample SD (dB)",xticks=range(5),
          xticklabels=["RGB\nStudent",E,P,O,Z])
    for i,c in enumerate([B,A]):
        bars=b.bar(np.arange(5)+(-.18 if not i else .18),[r[i] for r in d["selection"].values()],
                   width=.32,color=c,label=["Last","Best (Val PSNR)"][i])
        b.bar_label(bars,fmt="%.2f",padding=1.3,fontsize=7)
    b.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2,handlelength=1,handletextpad=.4)


def numeric_tables(index,d):
    lines=[]
    def table(cols,rows):
        lines.extend(["","| "+" | ".join(cols)+" |","|"+"---|"*len(cols)])
        for r in rows:
            lines.append("| "+" | ".join(map(str,r))+" |")
    def sample(k,v):
        return [k,*v["values"],v["mean"],v["sd"]]
    if index==0:
        table(["Dataset","dx","dy","Area fraction","Luma","Gradient"],
              [[p[k] for k in ("dataset","dx","dy","area","luma","gradient")] for p in d["examples"]])
        table(["RR cluster","Train","Val","Test","Reassigned to"],
              [[r["cluster"],*r["official"],r["new"]] for r in d["clusters"]])
        table(["Dataset","Matched","Test","Percent"],
              [[k,n,m,100*n/m] for k,(n,m) in zip(["RRSHID","SateHaze1k","RICE1 shortlist"],d["coverage"])])
    elif index==1:
        table(["Val PSNR","Normal","Zero","Shuffle","Zero delta","Shuffle delta"],
              [[k,*v,*delta] for k,v,delta in zip(["Prior","Oracle"],d["teacher_val"],d["teacher_deltas"])])
        lines.extend(["",f'Oracle minus RGB teacher (Test only) = {d["teacher_test"][0]-d["teacher_test"][1]} dB.'])
        table(["Last",*map(str,d["seeds"]),"Mean","SD"],[sample(n,v) for n,v in d["students"].items()])
        table(["Paired difference",*map(str,d["seeds"]),"Mean","SD","W/L"],
              [[*sample(v["domain"]+" "+v["tier"]+" "+v["left"]+" minus "+v["right"],v),
                str(v["wins"])+"/"+str(v["losses"])] for v in d["pairs"]])
    elif index==2:
        table(["RRSHID Last","ms","Params","PSNR","SD","Source key"],
              [[n,v["ms"],v["params"],v["mean"],v.get("sd","single"),v["timing_source"]]
               for n,v in d["restoration"].items()])
        table(["Front","p95 ms","AP50 (%)","AP50:95 (%)"],
              [[n,v["ms"],v["ap50"],v["ap"]] for n,v in d["deployment"].items()])
    else:
        table(["Exposure","42","123","2026","Mean","SD"],
              [sample(n+" "+k,v) for n,rows in d["exposure"].items()
               for k,v in zip(["overall","exposed","unexposed"],rows)])
        table(["Test SD","Last","Best"],[[n,*v] for n,v in d["selection"].items()])
    return lines


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--from-bundle",type=Path)
    cli.add_argument("--out",type=Path,default=ROOT/"figures")
    opt=cli.parse_args()
    out=opt.out
    folder=opt.from_bundle or out/"plot_data"
    data=json.loads((folder/"values.json").read_text(encoding="utf-8")) if opt.from_bundle else extract(folder)
    out.mkdir(parents=True,exist_ok=True)
    notes=["# ICME figure verification","",f"Font selected: {FONT}. Matplotlib {mpl.__version__}. "
           "PDF and PS font type 42. Raster export 600 dpi. All plotted values below use full precision.",
           "", "## Sources",""]
    for k,v in data["sources"].items():
        notes.extend([f'- {k}  {v["path"]}',f'  SHA-256 {v["sha256"]}'])
    descriptions=[
        "RRSHID official train versus test. SateHaze1k uses the archived 900-image training pool. "
        "RICE1 is a top-20 registration screen from the archived Phase 1 Markdown report, not an exhaustive scan. "
        "Panel a is schematic. Panel b shows Train left, Test right. Offsets place Test relative to Train, "
        "positive right and down. Boxes in native pixels, x,y,width,height. RR example maximizes texture "
        "among top 16 gradient matches at axial 179/180 px. Sate example maximizes Moderate gradient correlation. "
        "Stacked bars show within-cluster fractions in Train, Val, Test order.",
        "Teacher rows Prior then Oracle, columns normal, zero, shuffled. Test pair Oracle then RGB. "
        "Student figures use Last, paired PSNR, sample SD, fixed teachers. No Test points on the Val axis.",
        "Last only. C efficiency rows supply all standalone latencies. RGB-KD shares Prior-KD timing. "
        "Raw student uses S0 measurement. CPU plotting only. Bubble area proportional to parameters. "
        "Frontier uses the plotted means, not uncertainty. Detection AP in percent, 33.33 ms budget.",
        "Exposure order Overall, Exposed45, Unexposed90. Selection order Last, Best. Sample SD, ddof=1. "
        "Best denotes validation selection over the full training run, not early stopping."]
    for fname,f,d,note in zip(FILES,[scene,intervention,efficiency,supplement],data["figures"],descriptions):
        f(d,folder) if f==scene else f(d)
        pdf,png=[out/(fname+"."+ext) for ext in ("pdf","png")]
        opts=dict(bbox_inches="tight",pad_inches=.04,dpi=600)
        fig.savefig(pdf,metadata={"CreationDate":None,"ModDate":None},**opts)
        fig.savefig(png,**opts)
        plt.close(fig)
        raw=pdf.read_bytes()
        embedded=sorted({x.decode() for x in re.findall(rb"/BaseFont /([^\s/]+)",raw)})
        assert b"/FontFile2" in raw and b"/Type3" not in raw
        bounds=re.search(rb"/MediaBox\s*\[([^]]+)\]",raw)[1].split()
        with Image.open(png) as im:
            size=im.size
        notes.extend(["","## "+fname,"",note,"",f"Embedded TrueType: {', '.join(embedded)}",
            f"PDF {pdf.stat().st_size:,} bytes, {float(bounds[2])/72:.4f} x {float(bounds[3])/72:.4f} in. "
            f"PNG {png.stat().st_size:,} bytes, {size[0]} x {size[1]} px.",*numeric_tables(FILES.index(fname),d),"","~~~json",
            json.dumps(d,indent=2,ensure_ascii=False),"~~~"])
        assert abs(float(bounds[2])/72-7.16)<.002, "Width overflow"
        print(fname,size,embedded,flush=True)
    (out/"figures_manifest.md").write_text("\n".join(notes)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
