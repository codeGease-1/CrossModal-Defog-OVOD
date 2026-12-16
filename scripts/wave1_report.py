"""Rebuild the Wave 1 tables from archived metrics and the verified new outputs."""
import csv

from scripts.wave1 import (PIVOT, REFERENCE, ZERO, WIDE, EXPOSED, RUN, CFG, ROOT, OVERLAP,
                           read, sha256, atomic_json)

TIERS = ("Thin", "Moderate", "Thick", "Overall")
OLD = ("E0_u80", "E_lupi")
STEM = ROOT / "reports/wave1_causal_and_dev_gates"


def pair(row):
    return f'{row["psnr"]:.4f}/{row["ssim"]:.4f}'


def table(lines, title, cols, rows):
    lines.extend(["", "## " + title, "", "| " + " | ".join(cols) + " |", "|" + "---|"*len(cols)])
    for row in rows:
        assert len(row) == len(cols)
        lines.append("| " + " | ".join(map(str, row)) + " |")


def main():
    runs = {}
    for arm in (ZERO, *WIDE, ZERO+"_w48", *EXPOSED):
        path = RUN / arm / "evaluation.json"
        if arm == ZERO+"_w48" and not path.exists():
            continue
        info = read(path)
        assert info["config_sha256"] == sha256(CFG / (arm+".yaml"))
        for k, digest in info["checkpoints"].items():
            assert sha256(path.parent / "checkpoints" / (k+".pt")) == digest
        runs[arm] = dict(info, evaluation_sha256=sha256(path),
                         history_sha256=sha256(path.parent / "metrics.jsonl"))
    result = dict(seed=42, runs=runs, audit=read(RUN/"audit.json"), width=read(RUN/"width.json"),
                  manifest=read(OVERLAP)["counts"], manifest_sha256=sha256(OVERLAP),
                  extra_index_sha256=sha256(RUN/"extra_cache.json"), satellite={}, ood={}, overlaps={},
                  dev={}, timing={}, detector=read(RUN/"detector/train.json"),
                  tests=(RUN / "unit.log").read_text().strip().splitlines()[-1])
    for name, digest in result["detector"]["sha256"].items():
        assert sha256(RUN / "detector" / name) == digest
    assert sha256(RUN / "detector/yolo11s_hazydet_clear.pt") == result["detector"]["sha256"]["best.pt"]
    result["detector"]["curve"] = list(csv.DictReader((RUN/"detector/results.csv").read_text().splitlines()))
    assert len(result["detector"]["curve"]) == 15
    result["detector"]["train_json_sha256"] = sha256(RUN/"detector/train.json")
    result["locked_teacher_sha256"] = dict(paired=PIVOT["check"]["T_priv_lupi"]["last_sha256"],
        rgb=REFERENCE["T_rgb_hold80"]["test"]["last"]["checkpoint_sha256"])
    lines = ["# Wave 1 | Scene exposure, paired guidance and aerial detection", "",
             "Single seed 42. All restoration cells are PSNR (dB) / SSIM. Last is primary. "
             "Best is selected on the unchanged validation set. All deltas use unrounded values.",
             "The same paired teacher is frozen for oracle and zero. Only its input veil changes. "
             "The zero arm is still a teacher trained with paired guidance. It is distinct from RGB-KD.",
             "Extra width-48 zero arm is triggered by a Last improvement of at least 0.30 dB over E0. "
             "This practical screening rule does not establish statistical significance."]
    rows = []
    for kind in ("last", "best"):
        old = PIVOT["in_domain"][kind]["metrics"]
        data = {a:old[a] for a in OLD}
        data.update({a:v["metrics"]["sate"][kind] for a,v in runs.items() if a not in EXPOSED})
        values = {a:v["Overall"]["psnr"] for a,v in data.items()}
        effects = dict(priv32=values["E_lupi"]-values["E0_u80"], priv48=values["E_lupi_w48"]-values["E0_w48"],
                       zero_vs_oracle=values[ZERO]-values["E_lupi"], zero_vs_rgb=values[ZERO]-values["E0_u80"])
        if kind == "last":
            assert (ZERO+"_w48" in runs) == (effects["zero_vs_rgb"] >= 0.30)
        result["satellite"][kind] = dict(metrics=data, effects=effects)
        for a, metrics in data.items():
            base = "E0_w48" if a.endswith("_w48") else "E0_u80"
            rows.append([kind, a, *[pair(metrics[t]) for t in TIERS], f"{values[a]-values[base]:+.4f}"])
    table(lines, "SateHaze1k clean624, 135 Test", ["Weight", "Arm", *TIERS, "vs RGB-KD at same width"], rows)
    width = result["width"]
    lines.extend(["", "Width 48, deployed RGB student only, RTX 4090 eager FP32, TF32 off, batch one, 50 warmup, 200 timed. "
                  f'{width["params"]:,} parameters, {width["gmacs"]:.4f} GMACs at 256, 512 latency '
                  f'{width["p50"]:.3f} / {width["p95"]:.3f} ms (median / p95).'])
    lines.extend(["", f'512 mean latency {width["mean"]:.4f} ms under the historical convention.',
                  "Under Last the paired input helps relative to zero within the same teacher, but falls below "
                  "the separate RGB teacher at both widths. At width 48 the sign flips with Best. "
                  "One seed and one held-out validation scene limit inference."])
    rows = []
    for domain in ("rrshid", "rice"):
        d = {a:PIVOT["ood"][domain]["metrics"][a] for a in OLD}
        d[ZERO] = runs[ZERO]["metrics"][domain]["last"]
        result["ood"][domain] = d
        for name, m in d.items():
            rows.append([domain, name, *[pair(m[t]) if t in m else "-" for t in TIERS],
                         f'{m["Overall"]["psnr"]-d["E0_u80"]["Overall"]["psnr"]:+.4f}'])
    table(lines, "Zero-shot Last, RRSHID 440 and RICE1 100", ["Domain", "Arm", *TIERS, "vs E0"], rows)
    rows = []
    for dataset, a in result["audit"].items():
        for left in ("train", "val", "train+val"):
            item = a[left]
            rows.append([dataset, left, item["edges"], *[" / ".join(map(str, item[k]))
                                                         for k in ("sizes", "direct", "closure")]])
    table(lines, "Archive audit, left pool / Test unique images",
          ["Dataset", "Pool", "Edges", "Sizes", "Direct", "Same component"], rows)
    lines.extend(["", "Sate rows refer to the old mixed 810/90 split and their 900-image union. "
                  "RRSHID uses the official split. Integer registration edges and connected components are distinct.",
                  "Controlled exposure only. Val 158 and Test 135 are fixed. The 624 training positions retain "
                  "192/229/203 proxy tiers. Replace 118 samples with the nearest available score in the same tier, "
                  "using seeded incoming order. Inserted Thin/Moderate/Thick counts are 1/59/58. "
                  "Only the Moderate test scene is exposed. Changing the training scenes also changes content. "
                  "These comparisons do not isolate a universal leakage effect."])
    rows = []
    for kind in ("last", "best"):
        block = result["overlaps"][kind] = {}
        for arm in EXPOSED:
            base = arm.removesuffix("_ov118")
            clean = REFERENCE[base]["test"][kind]["metrics"]
            exposed = runs[arm]["metrics"]["sate"][kind]
            delta = {t:exposed[t]["psnr"]-clean[t]["psnr"] for t in TIERS}
            block[base] = dict(clean=clean, exposed=exposed, delta=delta)
            rows.append([kind, base, pair(clean["Overall"]), pair(exposed["Overall"]),
                         *[f"{delta[t]:+.4f}" for t in TIERS]])
    table(lines, "Exposure sensitivity, PSNR changes", ["Weight", "Model", "Clean", "Overlap", *TIERS], rows)
    lines.extend(["", "Overall Last ordering is unchanged. S0 and Grid gain, DehazeFormer-S loses slightly. "
                  "In the directly exposed Moderate tier, DehazeFormer-S loses under Last and gains under Best. "
                  "The three arms do not support a blanket claim that exposure inflates every score.",
                  "", "## Detector protocol", "",
                  "Ultralytics 8.3.203, AdamW auto, initial rate 0.001429, momentum 0.9, weight decay 0.0005, "
                  "batch 16, 640, AMP, seed 42. Both clean splits use SHA-256 checked local copies. "
                  "Original COCO classes 2/7/5 map to car/truck/bus. Adapted classes use 0/1/2.",
                  "", "YOLO11s COCO and a clear-only 15-epoch adaptation selected on 1,000 clear validation images. "
                  "8,000 clear training images. Frozen RRSHID Last front ends. Development only, 400 real training images. "
                  "16 swapped dimensions use actual JPEG extents, boxes unchanged. Restore on a 640 letterboxed canvas, "
                  "retain original padding for detection. FP32, confidence 0.001, NMS IoU 0.70, up to 300 mapped boxes. "
                  "COCOeval maxDets 100, recall averaged over categories at IoU 0.50."])
    arms = ("Raw", "S0", "E0_u80", "E1_u80", "MixDehazeNet-S", "DehazeFormer-S")
    for arm in arms:
        path = RUN / f"dev_{arm}.json"
        result["dev"][arm] = dict(read(path), sha256=sha256(path))
    rows = []
    for kind in ("COCO", "clear"):
        for arm in arms:
            d = result["dev"][arm]["scores"][kind]
            fields = [d["ap50"], d["map50_95"], *[d["per_class"][c]["ap50"] for c in ("car","truck","bus")],
                      d["recall50"]]
            rows.append([kind, arm, *[f"{v:.4f}" for v in fields]])
    table(lines, "HazyDet development", ["Detector", "Front", "AP50", "AP50:95", "Car", "Truck", "Bus", "R50"], rows)
    lines.extend(["", "RTX 4090, batch one, TF32 disabled. 30 warmups then 120 distinct paired frames from the "
                  "development set resized to source dimensions before timing. GPU tensors through native restoration, "
                  "GPU letterbox to 640, detector, NMS and class selection with CUDA synchronization. "
                  "Excludes decoding, initial upload and rendering. Each entry is p50 / p95 ms."])
    fallback = RUN / "timing_clear_640_fp32.json"
    if fallback.exists():
        result["torch_nms_pilot"] = read(fallback)
        lines.extend(["", "Pilot using Ultralytics Python-loop TorchNMS on clear 640 FP32 had Raw "
                      f'p50 {read(fallback)["Raw"]["p50"]:.2f} ms. The JSON retains that pilot. '
                      "The complete matrix below uses torchvision CUDA NMS at the same thresholds for every arm. "
                      "Development AP used the original Ultralytics NMS path."])
    for kind in ("clear", "COCO"):
        keys = [f"{kind}_{w}_{p}" for w in (640,1280) for p in ("fp16","fp32")]
        result.setdefault("timing_sha256", {}).update({k:sha256(RUN / f"cuda_nms_{k}.json") for k in keys})
        for k in keys:
            result["timing"][k] = read(RUN / f"cuda_nms_{k}.json")
        rows = []
        for arm in arms:
            vals = [result["timing"][k][arm] for k in keys]
            rows.append([arm, *[f'{v["p50"]:.3f}/{v["p95"]:.3f}' for v in vals],
                         "pass" if vals[2]["p95"] <= 33.33 else "miss"])
        table(lines, kind+" detector latency", ["Front", "640 FP16", "640 FP32", "720p FP16", "720p FP32", "720p FP16 p95"], rows)
    lines.extend(["", "## Development decision", "",
                  "All five front ends reduce AP50 and AP50:95 versus Raw for both detectors. "
                  "The adapted Raw score exceeds the COCO Raw score. This is evidence against claiming "
                  "detection gains from these fixed satellite restorers under this development protocol. "
                  "At 720p FP16 with the adapted detector, E0 and E1 pass the p95 deadline, and both external "
                  "restorers miss it. Passing latency does not compensate for a drop in detection quality.",
                  "", "## Reproduction", "",
                  "Run scripts/wave1_queue.sh from the cloud checkout with the Phase 4A Python environment "
                  "and the matching Polars runtime. The script assumes the archived input weights, cache indices, "
                  "edge tables and manifests are present. Use a fresh output namespace for independent replications. "
                  "The embedded split is intentionally contaminated. Keep it out of clean benchmark selection."])
    lines.extend(["", "## Verification", "", result["tests"], "",
                  "The JSON includes final weight and evaluation digests, training histories by digest, "
                  "raw latency samples, and both clean and exposed test metrics. No real test images entered Wave 1."])
    for path in (STEM.with_suffix(".json"), STEM.with_suffix(".md")):
        assert not path.exists(), path
    atomic_json(STEM.with_suffix(".json"), result)
    STEM.with_suffix(".md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
