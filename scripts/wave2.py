"""Prospective paired Wave 2. One fresh Python process per training arm."""
from pathlib import Path
import sys
import time
import shutil
import yaml
import torch
from scripts import wave1 as w
from scripts.prepare_phase3c2_closure import MANIFEST, SOURCE, manifest, ROOT, read, sha256, atomic_json
from scripts.probe_phase4a_satellite import student_assets, baseline_assets

RUN = ROOT / "runs/wave2_final"
CFG = ROOT / "configs/wave2_final"
LOCAL = Path("/tmp/wave2_final")
S0, E0, E1, OR, ZERO, GRID = "S0_hold80", "E0_u80", "E1_u80", "E_lupi", "E_lupi_zero", "GridDehazeNet"
SO, GO = S0+"_ov118", GRID+"_ov118"
CORE = [S0,E0,E1,OR,ZERO]
ARMS = {"sate": CORE+[SO,GRID,GO], "rrshid":[E0,E1]}
SEEDS = [42,123,2026]


def job(d, a, seed):
    return f"{d}_{a}_{seed}"


def old(d,a,k):
    if a in [ZERO,SO,GO]:
        path = w.RUN/a
        r = read(path/"evaluation.json")
        return path/"checkpoints"/(k+".pt"), r["checkpoints"][k], r["metrics"]["sate"][k]
    if a == OR:
        return (ROOT/"runs/satehaze1k_clean624_truelupi_v2/E_lupi/checkpoints"/(k+".pt"),
                w.PIVOT["check"][a][k+"_sha256"], w.PIVOT["in_domain"][k]["metrics"][a])
    path = (baseline_assets(d) if a == GRID else student_assets(d))["S0" if a == S0 else a][0]
    r = w.CLOSURE["complete_tables"][d][a]["test"][k]
    return path.with_name(k+".pt"),r.get("checkpoint_sha256",r.get("sha256")),r["metrics"]


@torch.inference_mode()
def assess(d,a,seed,folder):
    torch.backends.cudnn.benchmark = False
    models, hashes, epochs = {}, {}, {}
    external = a in [GRID,GO]
    for k in ("last","best"):
        if seed == 42:
            path,expected,_ = old(d,a,k)
        else:
            path = folder/"checkpoints"/(k+".pt")
            expected = sha256(LOCAL/folder.name/"checkpoints"/path.name) if (LOCAL/folder.name/"checkpoints"/path.name).exists() else sha256(path)
        hashes[k] = sha256(path)
        assert hashes[k] == expected, (path,expected)
        state = torch.load(path,map_location="cpu",weights_only=False)
        epochs[k] = state["epoch"]+1
        assert k != "last" or epochs[k] == 100
        model = w.build_baseline(GRID) if external else w.PureRGBStudent()
        model.load_state_dict(state["model" if external else "student"])
        models[k] = model.cuda().eval()
    m = manifest(d)
    scenes = m["scene_membership"] if d=="sate" else {r["target"]:r["cluster"] for r in m["test"]}
    exposed = {r["scene_id"] for r in m.get("excluded_test_scenes",[])}
    domains = [d]
    if a in CORE:
        domains.extend(["rice", "rrshid" if d=="sate" else "sate"])
    rows, results = [], {}
    for domain in domains:
        data, counts = w.data_of(domain)
        metrics = {k:w.Metrics() for k in models if k=="last" or domain==d}
        for i,b in enumerate(w.split_loader(data)):
            x,y = (b[j].cuda(non_blocking=True) for j in ("input","target"))
            t = "Overall" if domain=="rice" else b["subset"][0]
            for k,acc in metrics.items():
                p = models[k](x).float().clamp(0,1)
                score = torch.cat(w.trainer._metric_batch(p,y)).cpu().numpy()
                acc.add(t,score)
                if domain==d:
                    image = Path(data.samples[i][1]).relative_to(SOURCE[d]).as_posix()
                    scene = scenes[image]
                    rows.append(dict(image_id=image,scene_id=scene,haze_tier=t,
                                     is_exposed_cluster=scene in exposed if d=="sate" else None,
                                     model=a,seed=seed,checkpoint=k,psnr=float(score[0]),ssim=float(score[1])))
        results[domain] = {k:mtr.summarize(counts) for k,mtr in metrics.items()}
    assert len(set((r["image_id"],r["checkpoint"]) for r in rows)) == len(rows) == (270 if d=="sate" else 880)
    if d=="sate":
        assert all(r["is_exposed_cluster"] == (r["haze_tier"]=="Moderate") for r in rows)
    gap = 0
    if seed==42:
        for k in models:
            ref = old(d,a,k)[2]
            gap = max(gap,max(abs(v[j]-ref[t][j]) for t,v in results[d][k].items() for j in ("psnr","ssim")))
        print("archive max gap",gap,flush=True)
        assert gap < 0.001
    else:
        hist = w.history_at(folder/"metrics.jsonl")
        assert [r["epoch"] for r in hist]==list(range(100))
        values = [r["val_overall"]["psnr"] if external else next(iter(r["evaluation_by_subset"].values()))["psnr"] for r in hist]
        assert values.index(max(values))+1 == epochs["best"]
    atomic_json(folder/"images.json",rows)
    return dict(domain=d,model=a,seed=seed,epochs=epochs,checkpoints=hashes,metrics=results,
                archive_max_gap=gap,images=str((folder/"images.json").relative_to(ROOT)),images_sha256=sha256(folder/"images.json"))


def execute(d,a,seed):
    start = time.time()
    name = job(d,a,seed)
    folder = RUN/name
    folder.mkdir(exist_ok=True)
    out = folder/"evaluation.json"
    if out.exists():
        assert read(out)["images_sha256"]==sha256(folder/"images.json")
        return
    print("Start",name,time.ctime(),flush=True)
    if seed!=42:
        from scripts.wave2_train import launch
        launch(d,a,seed,name)
    result = assess(d,a,seed,folder)
    if seed!=42:
        result.update(config_sha256=sha256(CFG/(name+".yaml")),history_sha256=sha256(folder/"metrics.jsonl"))
    atomic_json(out,dict(result,seconds=time.time()-start))
    atomic_json(folder/"checksums.json",dict(evaluation=sha256(out),weights=result["checkpoints"],images=result["images_sha256"]))
    print("Done",name,round(time.time()-start,2),time.ctime(),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="backfill":
        for domain,arms in ARMS.items():
            for arm in arms:
                execute(domain,arm,42)
    else:
        execute(sys.argv[1],sys.argv[2],int(sys.argv[3]))
