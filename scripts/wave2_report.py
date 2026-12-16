"""Compute seed-paired statistics from verified per-run records. No GPU work."""
import csv
import io
import json
import statistics
import sys
import time
from pathlib import Path
from scripts.wave2 import (ROOT, RUN, CFG, SEEDS, CORE, S0, E0, E1, ZERO, OR, GRID, SO, GO,
                           read, sha256, job, atomic_json)

REPORTS = ROOT/"reports"
TIERS = ["Overall","Thin","Moderate","Thick"]
M = ("psnr","ssim")


def stats(v):
    assert len(v)==3
    return dict(values=v,mean=statistics.mean(v),sd=statistics.stdev(v),
                wtl=[sum(x>0 for x in v),sum(x==0 for x in v),sum(x<0 for x in v)])


def write_new(p,text):
    if p.exists():
        assert p.read_text()==text
    else:
        with p.open("x") as f:
            f.write(text)


def verified(name):
    folder = RUN/name
    path = folder/"evaluation.json"
    rec = read(path)
    stamp = read(folder/"checksums.json")
    assert sha256(path)==stamp["evaluation"]
    assert sha256(ROOT/rec["images"])==stamp["images"]==rec["images_sha256"]
    assert rec["checkpoints"]==stamp["weights"]
    if rec["seed"]!=42:
        assert rec["config_sha256"]==sha256(CFG/(name+".yaml"))
        assert rec["history_sha256"]==sha256(folder/"metrics.jsonl")
        for k,h in rec["checkpoints"].items():
            assert h==sha256(folder/"checkpoints"/(k+".pt"))
        rec["assets"]=read(folder/"assets.json")
    rec["evaluation_sha256"]=stamp["evaluation"]
    rows=read(ROOT/rec["images"])
    for k in ("last","best"):
        subset=[r for r in rows if r["checkpoint"]==k]
        by_tier=rec["metrics"][rec["domain"]][k]
        for t in TIERS:
            part=[r for r in subset if t=="Overall" or r["haze_tier"]==t]
            assert len(part)==by_tier[t]["count"]
            for j in M:
                assert abs(statistics.mean(r[j] for r in part)-by_tier[t][j])<1e-9
        if rec["domain"]=="sate":
            for flag,t,n in [(True,"Exposed45",45),(False,"Unexposed90",90)]:
                part=[r for r in subset if r["is_exposed_cluster"]==flag]
                assert len(part)==n
                by_tier[t]=dict(count=n,**{j:statistics.mean(r[j] for r in part) for j in M})
    return rec,rows


def summary(runs,domain,arm,target,k,t):
    return {j:stats([runs[job(domain,arm,s)]["metrics"][target][k][t][j] for s in SEEDS]) for j in M}


def delta(left,right):
    return {j:stats([a-b for a,b in zip(left[j]["values"],right[j]["values"])]) for j in M}


def cell(s):
    return f'{s["mean"]:.4f} +/- {s["sd"]:.4f}'


def table(lines,title,cols,rows):
    lines.extend(["","## "+title,"","| "+" | ".join(cols)+" |","|"+"---|"*len(cols)])
    for row in rows:
        assert len(row)==len(cols)
        lines.append("| "+" | ".join(map(str,row))+" |")


def summarize(final):
    groups = {"sate":CORE+[SO]}
    if final:
        groups["sate"] += [GRID,GO]
        groups["rrshid"] = [E0,E1]
    runs,images={},[]
    for d,arms in groups.items():
        for a in arms:
            ids=None
            for seed in SEEDS:
                key=job(d,a,seed)
                runs[key],rows=verified(key)
                now=[(r["image_id"],r["checkpoint"],r["haze_tier"],r["scene_id"]) for r in rows]
                if ids is not None:
                    assert now==ids
                ids=now
                if not final or a in (GRID,GO) or d=="rrshid":
                    images.extend(rows)
    csvfile=REPORTS/("wave2_tier2_images.csv" if final else "wave2_tier1_images.csv")
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(images[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(images)
    write_new(csvfile,buf.getvalue())
    desc="conditional on fixed seed 42 teacher checkpoints"
    obj=dict(seeds=SEEDS,scope=desc,ddof=1,runs=runs,summary={},paired={},images={},
             preregistration_sha256=sha256(REPORTS/"wave2_preregistration.md"))
    for stage in range(1,3 if final else 2):
        p=REPORTS/f"wave2_tier{stage}_images.csv"
        obj["images"][p.name]=dict(sha256=sha256(p),rows=len(p.read_text().splitlines())-1)
    lines=["# Wave 2 "+("final results" if final else "Tier 1 checkpoint"),"",
           "Seeds 42, 123 and 2026. Sample SD (ddof=1), "+desc+". "
           "Last is primary. Best measures validation selection sensitivity. Independent units are student seeds. "
           "Evaluation domains and image crops do not supply additional seed replicates. "
           "Positive/tied/negative counts use unrounded differences. The measurements do not test equivalence.",
           "", "Per-image metrics are in "+", ".join(obj["images"])+". JSON includes all verification digests, "
           "per-seed summaries, selection epochs, paired differences and source paths. "
           "Seed 42 is re-evaluated with the shared code. Maximum absolute aggregate difference from archive "
           f'{max(r["archive_max_gap"] for r in runs.values()):.8f}. Grid uses a generator seeded per replicate.',
           "", "Overlap-118 measures controlled sensitivity to training-set scene exposure. "
           "Moderate and Exposed45 coincide. Unexposed90 combines Thin and Thick. "
           "Replacement changes training content. DehazeFormer-S is exploratory (Wave 1 only)."]
    agg,paired=[],[]
    for d,arms in groups.items():
        for target,k in [(d,"last"),(d,"best"),("rrshid" if d=="sate" else "sate","last"),("rice","last")]:
            key=f"{d}>{target}/{k}"
            domain=obj["summary"][key]={}
            tiers=TIERS if target!="rice" else ["Overall"]
            for a in arms:
                if d!=target and a not in CORE:
                    continue
                data=domain[a]={}
                for t in tiers+(["Exposed45","Unexposed90"] if d==target=="sate" else []):
                    data[t]=summary(runs,d,a,target,k,t)
                    if t in tiers:
                        agg.append([key,a,t,*[cell(data[t][j]) for j in M]])
            contrasts=[(E1,E0)]
            if d=="sate":
                contrasts=[(OR,ZERO),(OR,E0),(E1,E0),(E0,S0)]
                if d==target:
                    contrasts.append((SO,S0))
                    if final:
                        contrasts.append((GO,GRID))
            group=obj["paired"][key]={}
            for a,b in contrasts:
                pair=a+" - "+b
                cmp=group[pair]={}
                for t in domain[a]:
                    pairdata=cmp[t]=delta(domain[a][t],domain[b][t])
                    if t=="Overall" or (d==target=="rrshid" and t=="Thick") or a in [SO,GO]:
                        s=pairdata["psnr"]
                        paired.append([key,pair,t,*[f"{v:+.4f}" for v in s["values"]],cell(s),
                                       "/".join(map(str,s["wtl"])),cell(pairdata["ssim"])])
    table(lines,"Paired PSNR with complementary SSIM",["Source>target","A minus B","Subset","42","123","2026",
          "PSNR mean +/- SD","W/T/L","SSIM mean +/- SD"],paired)
    table(lines,"Aggregate by source, evaluation domain and checkpoint",
          ["Source>target","Model","Subset","PSNR","SSIM"],agg)
    decisions=obj["decisions"]={}
    def describe(key,pair,t="Overall"):
        s=obj["paired"][key][pair][t]["psnr"]
        outcome="mixed or tied" if max(s["wtl"][0],s["wtl"][2])!=3 else ("positive 3/3" if s["mean"]>0 else "negative 3/3")
        return f"{key} {pair} {t} {cell(s)} dB ({outcome})"
    for i,pair in enumerate([(OR,ZERO),(OR,E0),(E1,E0)],1):
        decisions[f"H{i}"]=[describe("sate>sate/"+k," - ".join(pair)) for k in ("last","best")]
    if final:
        decisions["H3"].extend(describe("rrshid>rrshid/last",E1+" - "+E0,t) for t in ("Overall","Thick"))
    decisions["H4"]=[describe("sate>sate/last",a+" - "+b) for a,b in [(SO,S0),(GO,GRID)] if a in groups["sate"]]
    if final:
        from scripts.wave2_tables import detection
        detection(obj,lines)
        obj["checkpoint_commit"]=(RUN/"checkpoint.commit").read_text().strip()
    lines.extend(["","## Locked questions",""])
    for h,items in decisions.items():
        lines.append("- "+h+" "+" · ".join(items))
    stem="wave2_final_3seed_and_closure" if final else "wave2_tier1_checkpoint"
    obj["wall_seconds"]=time.time()-int((RUN/"start").read_text())
    lines.extend(["",f'Elapsed wall time {obj["wall_seconds"]/3600:.3f} h.'])
    path=REPORTS/(stem+".json")
    assert not path.exists() and not path.with_suffix(".md").exists()
    atomic_json(path,obj)
    write_new(path.with_suffix(".md"),"\n".join(lines)+"\n")


if __name__=="__main__":
    summarize(sys.argv[1]=="final")
