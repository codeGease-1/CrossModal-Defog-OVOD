"""Summarize the Phase 3B checkpoint evaluations and timing estimates."""
import json
import math

from scripts.prepare_phase3b_locked import CONTROL, MODELS, RICE_MANIFEST, RICE_ROOT, RICE_RUN, ROOT, SATE_RUN, STUDENTS
from scripts.run_phase2b_from_last import atomic_json

TIERS=("Thin","Moderate","Thick","Overall")
KINDS=("last","best")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clock(seconds):
    hours,remainder=divmod(round(seconds),3600)
    minutes,seconds=divmod(remainder,60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def pair(row):
    return f"{row['psnr']:.4f} / {row['ssim']:.4f}"


def compact(row):
    return {key:value for key,value in row.items() if key!="epochs"}


def legacy_rice():
    source=ROOT/"runs/sota_and_figs"
    old=read(source/"rice1_test_metrics.json")
    current=read(RICE_MANIFEST)
    assert current==read(RICE_ROOT/RICE_MANIFEST.name)
    names={row["name"] for row in current["test"]}
    models={}
    for model in MODELS:
        row=old["models"][model]
        for which in KINDS:
            actual=[entry["name"] for entry in row["per_image"][which]]
            assert len(actual)==len(names)==100 and set(actual)==names
        models[model]={"test":{k:row[k]["Overall"] for k in KINDS},
                       "checkpoint_sha256":row["checkpoint_sha256"],"test_membership_verified":True,
                       "optimization":read(source/f"rice1/{model}/training_summary.json")}
    return {"models":models,"protocol":old["protocol"],"training_manifest_hash_logged_by_each_run":False,
            "training_path_sources":["configs/sota_and_figs/rice1.yaml","scripts/run_sota_matrix.sh"]}


def projection(h,rice,sate):
    cal=h["calibration_report"]
    assert cal["steps"]==15*45
    pace=cal["seconds"]/cal["steps"]
    steps=math.ceil(2441/8)
    one_time=max(0.0,h["calibration_wall"]["seconds"]-cal["seconds"])
    total=pace*steps*15+one_time
    rows={"H":{"source":"RICE1 H calibration","epochs":15,"steps_per_epoch":steps,
               "seconds_per_train_step":pace,"seconds":total,"source_val_clock_seconds":total}}
    jobs=[(n,rice[n],4 if n in {"T_rgb","T_priv"} else 8,360,40,"RICE1")
          for n in ("T_rgb","T_priv","S0","E0","E1","E2_LL_J")]
    jobs.append(("DehazeFormer-S",sate["DehazeFormer-S"],8,624,158,"SateHaze1k clean624"))
    for name,run,batch,n_train,n_val,source in jobs:
        base=run["time"]
        step=base["seconds_per_train_epoch"]/math.ceil(n_train/batch)
        per_val_image=base["seconds_per_validation_epoch"]/n_val
        steps=math.ceil(2441/batch)
        residual=max(0.0,base["seconds"]/100-base["seconds_per_train_epoch"]-base["seconds_per_validation_epoch"])
        rows[name]={"source":source,"epochs":100,"steps_per_epoch":steps,"seconds_per_train_step":step,
                    "source_seconds_per_val_image":per_val_image,"residual_seconds_per_epoch":residual,
                    "seconds":100*(steps*step+308*per_val_image/4+residual),
                    "source_val_clock_seconds":100*(steps*step+308*per_val_image+residual)}
    return {"arms":rows,"seconds":sum(r["seconds"] for r in rows.values()),
            "source_val_clock_seconds":sum(r["source_val_clock_seconds"] for r in rows.values())}


def main():
    h=read(RICE_RUN/"H/guidance_metrics.json")
    rice={name:compact(read(RICE_RUN/role/name/"test_metrics.json"))
          for role,names in (("teachers",("T_rgb","T_priv")),("students",STUDENTS)) for name in names}
    raw_sate={name:read(SATE_RUN/name/"test_metrics.json") for name in MODELS}
    sate={name:compact(row) for name,row in raw_sate.items()}
    sate["FFA-Net"]["val_psnr_curve"]=[row["val_overall"]["psnr"] for row in raw_sate["FFA-Net"]["epochs"]]
    assert all(row["test"][k]["metrics"]["count"]==100 for row in rice.values() for k in KINDS)
    assert all(row["test"][k]["metrics"]["Overall"]["count"]==135 for row in sate.values() for k in KINDS)
    old=legacy_rice()
    p=read(ROOT/"reports/phase3a_clean624_3seed_summary.json")["summaries"]
    pphd={k:{name:p[k][name] for name in ("S0","E0","E1","E2_LL_J")} for k in KINDS}
    rr=read(CONTROL/"rrshid_overlap.json")
    timing=projection(h,rice,sate)
    sources=read(ROOT/"reports/phase3c_compact_baselines_sources.json")
    payload={"rice1_locked":rice,"rice1_H":h,"rice1_archived_external":old,"sate624_external":sate,
             "sate624_pphd_three_seed":pphd,"rrshid_cross_split":rr,"rrshid_4090_projection":timing,
             "phase3c_sources":sources}
    lines=["# Phase 3B locked RICE1 and clean624 external baselines","",
           "RICE1 uses the frozen 360/40/100 manifest. SateHaze1k uses the clean624 624/158/135 manifest. "
           "All Train/Val jobs used byte-verified local reads. RICE1 students and teachers use seed 42, 256 crops "
           "and 100 AdamW Cosine epochs from 2e-4 to 1e-6. Train-only H calibration follows the archived "
           "15-epoch AdamW LR 1e-3 recipe.","",
           "## Rice1 frozen H","",
           "| Split | Count | H | DCP | Contrast | RGB color difference |","|---|---:|---:|---:|---:|---:|"]
    for split,row in h["metrics"].items():
        cells=" | ".join(f"{row[k]:.4f}" for k in ("H","DCP","contrast","rgb_color_difference"))
        lines.append(f"| {split} | {row['images']} | {cells} |")
    lines.extend(["","## RICE1 locked Test","",
                  "| Arm | Last PSNR / SSIM | Best PSNR / SSIM | Best epoch | Val last-five PSNR range | Training wall |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name,row in rice.items():
        last,best=(pair(row["test"][k]["metrics"]) for k in KINDS)
        lines.append(f"| {name} | {last} | {best} | {row['best_epoch']} | {row['last_five_val_range']:.4f} | {clock(row['time']['seconds'])} |")
    for k in KINDS:
        trend=" -> ".join(f"{rice[n]['test'][k]['metrics']['ssim']:.4f}" for n in ("S0","E0","E1","E2_LL_J"))
        lines.extend(["",f"{k.capitalize()} SSIM along S0, E0, E1 and E2_LL_J is {trend}."])
    lines.extend(["","## Archived RICE1 external references","",
                  "The four archived per-image Test lists match membership in the locked manifest. "
                  "Training configuration and the matrix runner point to the same dataset-root manifest. "
                  "Individual archived optimizer logs omit a training manifest digest. "
                  "Archives use constant LR and the recorded optimization recipes.","",
                  "| Model | Last PSNR / SSIM | Best PSNR / SSIM | Best epoch | Training AMP |",
                  "|---|---:|---:|---:|---:|"])
    for name,row in old["models"].items():
        last,best=(pair(row["test"][k]) for k in KINDS)
        lines.append(f"| {name} | {last} | {best} | {row['optimization']['best_epoch']+1} | {row['optimization']['amp']} |")
    for k in KINDS:
        lines.extend(["",f"## clean624 {k.capitalize()}","",
                      "| Arm | Thin | Moderate | Thick | Overall | Best epoch / training wall |",
                      "|---|---:|---:|---:|---:|---:|"])
        for name,row in sate.items():
            cells=[pair(row["test"][k]["metrics"][tier]) for tier in TIERS]
            lines.append("| "+" | ".join([name,*cells,f"{row['best_epoch']} / {clock(row['time']['seconds'])}"])+" |")
        for name,by_tier in pphd[k].items():
            cells=[" / ".join(f"{q['mean']:.4f} +/- {q['std']:.4f}" for q in by_tier[tier].values()) for tier in TIERS]
            lines.append("| "+" | ".join([name+" (3 seeds)",*cells,"-"])+" |")
    lines.extend(["","The external reruns use one seed, archived constant AdamW LR 2e-4, weight decay "
                  "1e-4 and batch 8. FFA-Net uses BF16 with micro-batch 2 and effective batch 8. The other three train in FP32. "
                  "Test uses FP32 and per-image means. PPHD rows report three-seed means and sample standard deviations.","",
                  "## RRSHID archive overlap","",
                  "| Cross-split pair | Compared | Exact decoded RGB | Translation matches | Unique images involved |",
                  "|---|---:|---:|---:|---|"])
    for pair_name,row in rr["pairs"].items():
        images=" / ".join(f"{side} {count}" for side,count in row["unique_images_with_match"].items())
        lines.append(f"| {pair_name} | {row['cross_pairs_checked']:,} | {row['exact_decoded_rgb_pairs']:,} | "
                     f"{row['additional_translation_pairs']:,} | {images} |")
    lines.extend(["",rr["procedure"],"","## RRSHID serial 4090 projection","",
                  "The estimate scales this run's measured train clock by the rounded optimizer-batch counts at 2,441 images. "
                  "It retains measured residual wall time per epoch. Validation uses 308 images. "
                  "The nominal column scales observed 512px Val cost by 256px pixel area. "
                  "The other column retains the measured Val cost per image. A future scene-disjoint split will change these counts.","",
                  "| Arm | Epochs | Steps per epoch | Train seconds per step | Nominal | With source Val clock |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name,row in timing["arms"].items():
        lines.append(f"| {name} | {row['epochs']} | {row['steps_per_epoch']} | {row['seconds_per_train_step']:.4f} | "
                     f"{clock(row['seconds'])} | {clock(row['source_val_clock_seconds'])} |")
    lines.extend(["",f"Serial total {clock(timing['seconds'])} nominal or {clock(timing['source_val_clock_seconds'])} "
                  "using the source Val clock.","","## Phase 3C compact candidates",""])
    for row in sources["candidates"]:
        links=", ".join(f"[{key}]({value})" for key,value in row["sources"].items())
        lines.append(f"- **{row['name']}** {row['assessment']} {links}")
    lines.append("")
    base=ROOT/"reports/phase3b_rice1_and_clean624_baselines"
    atomic_json(base.with_suffix(".json"),payload)
    tmp=base.with_suffix(".tmp")
    tmp.write_text("\n".join(lines),encoding="utf-8")
    tmp.replace(base.with_suffix(".md"))


if __name__=="__main__":
    main()
