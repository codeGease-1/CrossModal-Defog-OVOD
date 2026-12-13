"""Run the locked RICE1 chain and four clean624 baselines, persisting per-arm results."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
import yaml

from pphd.baselines.models import build_baseline
from pphd.data import RICE, SateHaze1k
from pphd.engine.trainer import evaluate_student
from pphd.models import JointThreePriorFusion, PrivilegedTeacher, PureRGBStudent, RGBTeacher
from scripts.evaluate_phase2a_clean624_cos import verify_dataset
from scripts.prepare_phase3b_locked import (
    CONFIG, CONTROL, MODELS, RICE_MANIFEST, RICE_ROOT, RICE_RUN, ROOT,
    SATE_CONFIG, SATE_MANIFEST, SATE_ROOT, SATE_RUN, STUDENTS, sha256,
)
from scripts.run_phase2b_from_last import atomic_json
from scripts.train_sota_baselines import evaluate as evaluate_sota


def log(arm, stage, **info):
    row={"arm":arm,"stage":stage,"utc":time.time(),**info}
    line=json.dumps(row,allow_nan=False)
    with (CONTROL/"stages.jsonl").open("a",encoding="utf-8") as out:
        out.write(line+"\n")
    print(line,flush=True)


def manifest(path):
    return json.loads(path.read_text())


def timings(directory, history, baseline=False):
    record = json.loads((directory/"wall.json").read_text())
    val = []
    for console in record["logs"]:
        for line in Path(console).read_text().splitlines():
            if line.startswith('{"phase3b_val_seconds":'):
                val.append(json.loads(line)["phase3b_val_seconds"])
    if len(val)==len(history):
        eval_times=[row["elapsed_seconds"]-(history[i-1]["elapsed_seconds"] if i else 0)
                    for i,row in enumerate(history)] if baseline else [row["epoch_seconds"] for row in history]
        # Raw benchmark durations are reported separately from the exact wall time.
        pairs=[(total,v) for total,v in zip(eval_times,val) if total>=v]
        if len(pairs)>=len(history)-1:
            record["seconds_per_validation_epoch"]=sum(v for _,v in pairs)/len(pairs)
            record["seconds_per_train_epoch"]=sum(total-v for total,v in pairs)/len(pairs)
    return record


def train(directory, arm, kind, args, domain, config=None):
    attempts = directory/"run_attempts.json"
    wall = directory/"wall.json"
    baseline = kind=="baseline"
    explicit_epochs=15 if kind=="calibrate" else 100
    if wall.is_file():
        return
    history_path = directory/"metrics.jsonl"
    last = directory/("last.pt" if baseline else "checkpoints/last.pt")
    saved = []
    completed = 0
    relative_elapsed = "elapsed_seconds" if baseline else "training_elapsed_seconds"
    if last.is_file() and kind=="pphd":
        state=torch.load(last,map_location="cpu",weights_only=False)
        completed=state["epoch"]+1
        assert state["scheduler"]["last_epoch"]==completed
        lines=history_path.read_text().splitlines(keepends=True)
        saved=[json.loads(line) for line in lines[:completed]]
        assert [row["epoch"] for row in saved]==list(range(completed))
        if len(lines)>completed:
            shutil.copy2(history_path,history_path.with_name(f"metrics_interrupted_{time.time_ns()}.jsonl"))
            history_path.write_text("".join(lines[:completed]))
        if completed<100:
            cfg=yaml.safe_load(config.read_text())
            cfg["training"]["resume"]=str(last)
            recovery=CONTROL/f"{arm}_resume_{completed}_{time.time_ns()}.yaml"
            with recovery.open("x") as out:
                yaml.safe_dump(cfg,out,sort_keys=False)
            args=["--config",str(recovery)]
    if directory.exists() and not completed and any(directory.iterdir()):
        # A partial non-resumable baseline/calibration is preserved under a unique sibling.
        backup=directory.with_name(f"{directory.name}_interrupted_{time.time_ns()}")
        directory.rename(backup)
        log(arm,"preserved_interrupted",path=str(backup))
    directory.mkdir(parents=True,exist_ok=True)
    old_logs=json.loads(attempts.read_text()) if attempts.exists() else []
    old_seconds=0.0
    if saved:
        elapsed=[row[relative_elapsed] for row in saved]
        old_seconds=elapsed[-1]+sum(a for a,b in zip(elapsed,elapsed[1:]) if b<a)
    if completed==explicit_epochs:
        atomic_json(wall,{"seconds":old_seconds,"logs":old_logs,
                          "basis":"sum of completed epoch loops recovered from checkpoint"})
        return
    console=directory/f"training_from_{completed}_{time.time_ns()}.log"
    attempts.write_text(json.dumps([*old_logs,str(console)])+"\n")
    command=[sys.executable,"-u","-m","scripts.phase3b_cached_entry",
             "--cache",str(CONTROL/f"{domain}_cache.json"),kind,*args]
    log(arm,"train_start",completed_epochs=completed,console=str(console))
    start=time.perf_counter()
    with console.open("x") as out:
        subprocess.run(command,cwd=ROOT,check=True,stdout=out,stderr=subprocess.STDOUT)
    seconds=time.perf_counter()-start+old_seconds
    marker = '{"verified_train_val_cache": '+str(800 if domain=="rice" else 1564)+"}"
    assert marker in console.read_text()
    atomic_json(wall,{"seconds":seconds,"logs":[*old_logs,str(console)],
                      "basis":"complete command wall" if not completed else "prior epoch loops plus resumed command wall"})
    log(arm,"train_done",seconds=seconds)


def loader(dataset):
    return DataLoader(dataset,batch_size=1,shuffle=False,num_workers=4,pin_memory=True)


def rice_loader(split):
    return loader(RICE(RICE_ROOT,split=split,crop_size=None,augment=False,clear_fraction=0,
                       split_manifest=RICE_MANIFEST))


def frozen_h(device):
    path=RICE_RUN/"H/fusion_calibrated.pt"
    config=yaml.safe_load((CONFIG/"H.yaml").read_text())
    model=JointThreePriorFusion(**config["teachers"]["fusion"]).to(device)
    state=torch.load(path,map_location="cpu",weights_only=False)["fusion"]
    model.load_state_dict(state)
    return model.eval(),state


@torch.inference_mode()
def rice_guidance():
    device=torch.device("cuda")
    fusion,_=frozen_h(device)
    result={}
    for split in ("train","val","test"):
        sums=torch.zeros(4,dtype=torch.float64,device=device)
        n=0
        for batch in rice_loader(split):
            h,w=fusion(batch["input"].to(device,non_blocking=True),return_weights=True)
            assert torch.allclose(w.sum(dim=1),torch.ones_like(h[:,0]),rtol=0,atol=1e-6)
            sums += torch.cat((h,w),dim=1).mean(dim=(-2,-1)).sum(dim=0)
            n+=h.shape[0]
        assert n=={"train":360,"val":40,"test":100}[split]
        result[split]={"images":n,**dict(zip(("H","DCP","contrast","rgb_color_difference"),(sums/n).tolist()))}
    return {"metrics":result,"fusion_sha256":sha256(RICE_RUN/"H/fusion_calibrated.pt"),
            "calibration_wall":json.loads((RICE_RUN/"H/wall.json").read_text()),
            "calibration_report":json.loads((RICE_RUN/"H/calibration_report.json").read_text())}


def read_history(directory, baseline=False):
    rows=[json.loads(line) for line in (directory/"metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows]==list(range(100)), directory
    for i,row in enumerate(rows):
        if baseline:
            assert row["val_overall"]["count"]==158 and row["lr"]==2e-4
        else:
            lr=1e-6+(2e-4-1e-6)*(1+math.cos(math.pi*i/100))/2
            assert math.isclose(row["learning_rate"],lr,rel_tol=1e-12)
    if not baseline:
        assert rows[-1]["next_learning_rate"]==1e-6
    return rows


def rice_eval(arm,role):
    device=torch.device("cuda")
    directory=RICE_RUN/role/arm
    history=read_history(directory)
    states={}
    selected=[]
    fusion=None
    if role=="teachers" and arm=="T_priv":
        fusion,expected=frozen_h(device)
    for row in history:
        values=row["evaluation_by_subset"]
        summary=values[arm]["RICE1"] if role=="teachers" else values["RICE1"]
        assert summary["count"]==40
        selected.append(summary["psnr"])
    best=max(range(100),key=selected.__getitem__)
    for kind in ("last","best"):
        parent=directory/"checkpoints"
        path=parent/arm/f"{kind}.pt" if role=="teachers" else parent/f"{kind}.pt"
        state=torch.load(path,map_location="cpu",weights_only=False)
        assert state["epoch"]==(99 if kind=="last" else best)
        if role=="teachers":
            model=(RGBTeacher if arm=="T_rgb" else PrivilegedTeacher)(48,(1,1,1,2))
            model.load_state_dict(state["model"])
        else:
            cfg=yaml.safe_load((CONFIG/f"students/{arm}.yaml").read_text())
            model=PureRGBStudent(**cfg["student"])
            model.load_state_dict(state["student"])
        model=model.to(device).eval()
        if fusion is None:
            metrics=evaluate_student(model,rice_loader("test"),device)["RICE1"]
        else:
            assert all(torch.equal(value.cpu(),state["fusion"][key]) for key,value in expected.items())
            from pphd.engine.trainer import evaluate_teachers
            metrics=evaluate_teachers(fusion,{"privileged":model},rice_loader("test"),device)["T_priv"]["RICE1"]
        assert metrics["count"]==100
        states[kind]={"epoch":state["epoch"]+1,"metrics":metrics,"sha256":sha256(path)}
    result={"arm":arm,"role":role,"test":states,"best_epoch":best+1,"best_val_psnr":selected[best],
            "last_five_val_psnr":selected[-5:],"last_five_val_range":max(selected[-5:])-min(selected[-5:]),
            "time":timings(directory,history),"epochs":history}
    atomic_json(directory/"test_metrics.json",result)
    log(arm,"rice_test_done",last=states["last"]["metrics"]["psnr"],best=states["best"]["metrics"]["psnr"])


def sate_eval(name,directory):
    history=read_history(directory,baseline=True)
    best=max(range(100),key=lambda i:history[i]["val_overall"]["psnr"])
    ds=SateHaze1k(SATE_ROOT,split="test",crop_size=None,clear_fraction=0,split_manifest=SATE_MANIFEST)
    verify_dataset(ds,manifest(SATE_MANIFEST),"test",SATE_ROOT)
    device=torch.device("cuda")
    states={}
    train_summary=json.loads((directory/"training_summary.json").read_text())
    for kind in ("last","best"):
        path=directory/f"{kind}.pt"
        state=torch.load(path,map_location="cpu",weights_only=False)
        assert state["epoch"]==(99 if kind=="last" else best)
        model=build_baseline(name)
        model.load_state_dict(state["model"])
        model=model.to(device).eval()
        metrics=evaluate_sota(model,loader(ds),device)
        assert set(metrics)=={"Thin","Moderate","Thick"} and all(m["count"]==45 for m in metrics.values())
        metrics["Overall"]={"count":135,**{key:sum(row[key] for row in metrics.values())/3 for key in ("psnr","ssim")}}
        states[kind]={"epoch":state["epoch"]+1,"metrics":metrics,"sha256":sha256(path)}
    vals=[row["val_overall"]["psnr"] for row in history[-5:]]
    result={"model":name,"test":states,"best_epoch":best+1,"best_val_psnr":history[best]["val_overall"]["psnr"],
            "last_five_val_psnr":vals,"last_five_val_range":max(vals)-min(vals),"time":timings(directory,history,True),
            "optimization":train_summary,"epochs":history}
    atomic_json(directory/"test_metrics.json",result)
    log(name,"sate_test_done",last=states["last"]["metrics"]["Overall"]["psnr"],best=states["best"]["metrics"]["Overall"]["psnr"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--only",choices=("rice","sate","both"),default="both")
    args=parser.parse_args()
    with (CONTROL/"gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
        preflight=json.loads((CONTROL/"preflight.json").read_text())
        for path, digest in preflight["config_sha256"].items():
            assert sha256(ROOT/path)==digest,path
        if args.only in ("rice","both"):
            config=CONFIG/"H.yaml"
            train(RICE_RUN/"H","RICE1_H","calibrate",["--config",str(config),"--output",str(RICE_RUN/"H")],"rice")
            for role,names in (("teachers",("T_rgb","T_priv")),("students",STUDENTS)):
                for arm in names:
                    config=CONFIG/role/f"{arm}.yaml"
                    train(RICE_RUN/role/arm,f"RICE1_{arm}","pphd",["--config",str(config)],"rice",config)
            assert all((RICE_RUN/part/arm/"wall.json").is_file() for part,names in
                       (("teachers",("T_rgb","T_priv")),("students",STUDENTS)) for arm in names)
            h=RICE_RUN/"H/guidance_metrics.json"
            if not h.exists():
                atomic_json(h,rice_guidance())
            for role,names in (("teachers",("T_rgb","T_priv")),("students",STUDENTS)):
                for arm in names:
                    if not (RICE_RUN/role/arm/"test_metrics.json").exists():
                        rice_eval(arm,role)
        if args.only in ("sate","both"):
            specs=yaml.safe_load(SATE_CONFIG.read_text())
            for name in MODELS:
                cfg=specs["models"][name]
                out=Path(cfg["output"])
                cli=["--dataset","satehaze1k","--model",name,"--root",str(SATE_ROOT),"--manifest",str(SATE_MANIFEST),
                     "--output",str(out),"--epochs","100","--batch-size","8","--micro-batch-size",str(cfg["micro_batch_size"]),
                     "--workers","8","--seed","42","--lr","0.0002","--weight-decay","0.0001","--amp",cfg["amp"]]
                train(out,name,"baseline",cli,"sate")
                if not (out/"test_metrics.json").exists():
                    sate_eval(name,out)
        log("Phase3B","training_and_evaluation_done")


if __name__=="__main__":
    main()
