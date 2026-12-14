"""Build the Phase 3B-Fix report once every registered run is complete."""
import json
import math

from scripts.prepare_phase3b_locked import ROOT
from scripts.run_phase3b_fix_hold80 import ARMS, RUN, aggregate
from scripts.satehaze1k_scene_scan import canonical_sha

KINDS = ("last", "best")
TIERS = ("Thin", "Moderate", "Thick", "Overall")
LEGACY_RICE = {"S0": "S0_baseline", "E1": "E1_priv_uniform", "E2_LL_J": "E2_priv_freq_H"}


def read(path):
    return json.loads(path.read_text())


def text_pair(row):
    return f"{row['psnr']:.4f} / {row['ssim']:.4f}"


def duration(s):
    n = round(s)
    h, rem = divmod(n, 3600)
    return f"{h:02d}:{rem // 60:02d}:{rem % 60:02d}"


def epoch_values(history):
    assert [row["epoch"] for row in history] == list(range(100))
    val = [aggregate(row["evaluation_by_subset"]) for row in history]
    return {
        "epochs_50_80_100": {str(i): dict(pixel=history[i-1]["train"]["pixel"], **val[i-1])
                             for i in (50, 80, 100)},
        "validation_psnr_96_to_100": [row["psnr"] for row in val[-5:]],
        "validation_psnr_range": max(v["psnr"] for v in val[-5:]) - min(v["psnr"] for v in val[-5:]),
    }


def rice_comparison(new, prior):
    old = read(ROOT / "reports/rice1_zero_tuning_2026-12-04.json")["metrics"]
    comparison = {}
    for arm, old_name in LEGACY_RICE.items():
        old_log = ROOT / "runs/rice1_zero_tuning/students" / old_name / "metrics.jsonl"
        historical = [json.loads(line) for line in old_log.read_text().splitlines()]
        phase3b = read(ROOT / "runs/rice1_cos_locked/students" / arm / "test_metrics.json")
        comparison[arm] = {
            "old_const": {"arm": old_name, "test": {k: old[k][old_name] for k in KINDS},
                          **epoch_values(historical)},
            "cosine": {"arm": arm, "test": {k: prior["rice1_locked"][arm]["test"][k]["metrics"] for k in KINDS},
                       **epoch_values(phase3b["epochs"])},
            "hold80": {"arm": arm, "test": {k: new[arm]["test"][k]["metrics"]["Overall"] for k in KINDS},
                       **{key: new[arm][key] for key in ("validation_psnr_96_to_100", "validation_psnr_range", "epochs_50_80_100")}},
        }
    return comparison


def project_rrshid(prior, train, val):
    old = prior["rrshid_4090_projection"]["arms"]
    rows = {}
    for name, profile in old.items():
        batch = 4 if name in {"T_rgb", "T_priv"} else 8
        steps = math.ceil(train / batch)
        wall_step = profile["seconds_per_train_step"]
        epochs = profile["epochs"]
        if name == "H":
            overhead = profile["seconds"] - wall_step * profile["steps_per_epoch"] * epochs
            nominal = conservative = steps * epochs * wall_step + overhead
        else:
            base = steps * wall_step + profile["residual_seconds_per_epoch"]
            val_at_source = val * profile["source_seconds_per_val_image"]
            nominal = epochs * (base + val_at_source / 4)
            conservative = epochs * (base + val_at_source)
        rows[name] = dict(batch_size=batch, steps_per_epoch=steps, epochs=epochs,
                          seconds_per_train_step=wall_step, nominal_seconds=nominal,
                          source_val_clock_seconds=conservative, source=profile["source"])
    return {
        "arms": rows,
        "nominal_seconds": sum(v["nominal_seconds"] for v in rows.values()),
        "source_val_clock_seconds": sum(v["source_val_clock_seconds"] for v in rows.values()),
        "excludes": ["MixDehazeNet-S training", "one-time caching", "Test inference"],
    }


def build():
    prior = read(ROOT / "reports/phase3b_rice1_and_clean624_baselines.json")
    runs = {domain: {arm: read(RUN / domain / arm / "test_metrics.json") for arm in arms}
            for domain, arms in ARMS.items()}
    manifest = read(ROOT / "configs/rrshid_clean_cluster_split_seed42.json")
    audit = read(RUN / "rrshid_cluster_audit.json")
    assert manifest["manifest_sha256"] == canonical_sha(manifest) == audit["manifest_sha256"]
    assert all(row["confirmed_overlap"] == 0 for row in audit["cross_split"].values())
    counts = {s: len(manifest[s]) for s in ("train", "val", "test")}
    assert counts == dict(train=2173, val=440, test=440)
    baseline = read(RUN / "compact_baseline.json")
    old_sate = read(ROOT / "runs/gate2_students_v3/test_metrics.json")["S0_baseline"]
    cosine_sate = read(ROOT / "reports/phase2b_clean624_cos_students.json")["arms"]
    baseline_sate = {model: {k: prior["sate624_external"][model]["test"][k]["metrics"] for k in KINDS}
                     for model in ("AOD-Net", "GridDehazeNet", "FFA-Net", "DehazeFormer-S")}
    new_sate = {arm: {k: row["test"][k]["metrics"] for k in KINDS} for arm, row in runs["sate"].items()}
    for arm in ("S0", "E2_LL_J"):
        baseline_sate[arm + " full cosine"] = {k: cosine_sate[arm]["test"][k]["metrics"] for k in KINDS}
    s0_old = old_sate["last"]["Overall"]["psnr"]
    s0_const = new_sate["S0_const"]["last"]["Overall"]["psnr"]
    s0_cos = baseline_sate["S0 full cosine"]["last"]["Overall"]["psnr"]
    s0_hold = new_sate["S0_hold80"]["last"]["Overall"]["psnr"]
    attribution = dict(old_const=s0_old, clean_const=s0_const, clean_cosine=s0_cos,
                       clean_hold80=s0_hold, clean_split_delta=s0_const - s0_old,
                       clean_cosine_delta=s0_cos - s0_const, clean_hold80_delta=s0_hold - s0_const)
    attribution["before_annealing"] = {
        str(epoch): {arm: runs["sate"][arm]["epochs_50_80_100"][str(epoch)]
                     for arm in ("S0_const", "S0_hold80")}
        for epoch in (50, 80)
    }
    audit_summary = {k: v for k, v in audit.items() if k != "edge_records"}
    return {
        "preflight": read(RUN / "preflight.json"), "runs": runs,
        "rice1_comparison": rice_comparison(runs["rice"], prior),
        "satehaze1k_comparison": {**new_sate, **baseline_sate}, "sate_s0_attribution": attribution,
        "rrshid": {**audit_summary, "split_counts": counts, "clusters": manifest["clusters"]},
        "rrshid_4090_projection": project_rrshid(prior, counts["train"], counts["val"]),
        "compact_baseline": baseline,
    }


def markdown(payload):
    lines = [
        "# Phase 3B-Fix | 学生恒定段与余弦收尾", "",
        "全部学生使用 seed 42、100 轮、256 裁块、batch 8、已锁定 Train/Val 清单及逐文件校验缓存。"
        "蒸馏组复用冻结 H 和 Cosine 特权教师 Last。80+20 按实际用于每轮更新的 LR 积分为恒定 LR 的 "
        "90.5475%。第 81 轮从初始 LR 开始，退火在每轮结束后步进，第 100 轮结束时达到 1e-6。", "",
        "## RICE1 Test", "",
        "旧归档没有 E2_LL_J。该行的旧恒定 LR 指标来自 E2，低频监督目标与新组不同。", "",
        "| 组别 | 口径 | 旧恒定 LR | 全程 Cosine | 80+20 |",
        "|---|---|---:|---:|---:|",
    ]
    for arm, row in payload["rice1_comparison"].items():
        for kind in KINDS:
            cells = [text_pair(v["test"][kind]) for v in row.values()]
            lines.append(f"| {arm} | {kind} | " + " | ".join(cells) + " |")
    lines.append("")
    for arm, row in payload["rice1_comparison"].items():
        hold, cosine = (row[k]["test"]["last"] for k in ("hold80", "cosine"))
        lines.append(f"- {arm} 的 80+20 相对全程 Cosine，Last PSNR 为 "
                     f"{hold['psnr'] - cosine['psnr']:+.4f} dB，SSIM 为 "
                     f"{hold['ssim'] - cosine['ssim']:+.4f}。")
    lines += ["", "每个轮次的单元格依次为训练像素损失和 Val SSIM。", "",
              "| 组别 | 调度 | 第 50 轮 | 第 80 轮 | 第 100 轮 | Val 末五轮 PSNR 极差 |",
              "|---|---|---:|---:|---:|---:|"]
    for arm, modes in payload["rice1_comparison"].items():
        for mode, row in modes.items():
            values = [f"{v['pixel']:.4f} / {v['ssim']:.4f}" for v in row["epochs_50_80_100"].values()]
            lines.append(f"| {arm} | {mode} | " + " | ".join(values) + f" | {row['validation_psnr_range']:.4f} |")
    lines += ["", "## SateHaze1k clean624", ""]
    for kind in KINDS:
        lines += [f"### {kind}", "", "| 模型 | Thin | Moderate | Thick | 总体 |",
                  "|---|---:|---:|---:|---:|"]
        for arm, protocol in payload["satehaze1k_comparison"].items():
            lines.append(f"| {arm} | " + " | ".join(text_pair(protocol[kind][t]) for t in TIERS) + " |")
        lines.append("")
    comparison = payload["satehaze1k_comparison"]
    for kind in KINDS:
        candidate = comparison["E2_LL_J_hold80"][kind]["Overall"]
        deltas = {arm: candidate["psnr"] - comparison[arm][kind]["Overall"]["psnr"]
                  for arm in ("GridDehazeNet", "FFA-Net")}
        lines.append(f"E2_LL_J 80+20 的 {kind} 总体 PSNR 相对 GridDehazeNet "
                     f"{deltas['GridDehazeNet']:+.4f} dB，相对 FFA-Net {deltas['FFA-Net']:+.4f} dB。")
    lines.append("")
    s0 = payload["sate_s0_attribution"]
    lines += [f"S0 Last 从旧划分恒定 LR 的 {s0['old_const']:.4f} dB 变为干净划分恒定 LR 的 "
              f"{s0['clean_const']:.4f} dB（{s0['clean_split_delta']:+.4f} dB）。该差值包含场景成员变化、"
              f"训练池规模和选出的 Val 场景变化。固定 clean624 后，全程 Cosine 相对恒定 LR 为 "
              f"{s0['clean_cosine_delta']:+.4f} dB，80+20 相对恒定 LR 为 {s0['clean_hold80_delta']:+.4f} dB。", "",
              "两条 S0 从头独立训练，即使种子与第 1–80 轮的 LR 一致，退火前 Val 曲线也已有差异。"
              "第 50 / 80 轮的 80+20 减恒定 LR 的 Val PSNR 差值为 "
              + " / ".join(f"{r['S0_hold80']['psnr'] - r['S0_const']['psnr']:+.4f}"
                           for r in s0["before_annealing"].values())
              + " dB。独立复跑支持调度层面的对比，末段退火的净效应需用同一第 80 轮检查点分叉验证。", "",
              "## 新运行耗时与末段波动", "",
              "| 数据集 | 组别 | Best 轮次 | 末五轮 Val PSNR 极差 | 训练耗时 |",
              "|---|---|---:|---:|---:|"]
    for domain, runs in payload["runs"].items():
        for arm, row in runs.items():
            lines.append(f"| {domain} | {arm} | {row['best_epoch']} | {row['validation_psnr_range']:.4f} | {duration(row['time']['seconds'])} |")
    rr = payload["rrshid"]
    lines += ["", "## RRSHID 整簇协议", "",
              "Train 2,173 张（簇 1、2、3、5、7），Val 440 张（簇 8、9），Test 440 张（簇 4、6）。"
              "三档计数依次为 592/984/597、108/250/82、63/292/85。", "",
              f"清单 SHA-256 为 {rr['manifest_sha256']}。全对全共 {rr['pairs']:,} 对，"
              f"确认 {rr['matched_edges']:,} 条边。重分后各跨集计数如下。", "",
              "| 跨集 | 检查对数 | 确认重叠 |", "|---|---:|---:|"]
    for k, v in rr["cross_split"].items():
        lines.append(f"| {k} | {v['pairs_checked']:,} | {v['confirmed_overlap']} |")
    lines += ["", "### 4090 串行预算", "",
              "复用 Phase 3B 实测逐步训练和逐图验证时钟。名义验证按 256px 相对 512px 的像素面积缩放，"
              "保守列沿用原验证每图耗时。MixDehazeNet-S、首次缓存和 Test 推理未计入。", "",
              "| 组别 | 每轮步数 | 轮数 | 名义 | 保守 |", "|---|---:|---:|---:|---:|"]
    projection = payload["rrshid_4090_projection"]
    for arm, row in projection["arms"].items():
        lines.append(f"| {arm} | {row['steps_per_epoch']} | {row['epochs']} | "
                     f"{duration(row['nominal_seconds'])} | {duration(row['source_val_clock_seconds'])} |")
    lines += [f"| 合计 | | | {duration(projection['nominal_seconds'])} | "
              f"{duration(projection['source_val_clock_seconds'])} |", ""]
    b = payload["compact_baseline"]
    lines += ["## 紧凑外部基线", "",
              f"推荐 {b['model']}（{b['publication']}），MIT，{b['parameters']:,} 参数。已用官方 "
              f"commit {b['commit']} 的原模型在 4090 和 PyTorch {b['torch']} 上做 256×256 FP32 "
              "合成张量前向，输出尺寸正确、数值有限。模型仅依赖 Torch，无自定义 CUDA 扩展。"
              "接入时沿用官方模型，将 [0,1] 数据映射到 [-1,1]，统一用新 Val 选档与整图 RGB 评测。"
              "保留 MIT 版权及许可文本。"
              f" [许可证]({b['license_url']}) · [模型源码]({b['model_url']}) · "
              f"[训练配置]({b['recipe_url']}) · [数据接口]({b['loader_url']})", ""]
    return "\n".join(lines)


def main():
    payload = build()
    outputs = {
        ".json": json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        ".md": markdown(payload),
    }
    for extension, data in outputs.items():
        path = ROOT / "reports" / f"phase3b_fix_hold80_verify{extension}"
        if path.exists():
            assert path.read_text(encoding="utf-8") == data, path
        else:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(data)
    print("Reports verified", flush=True)


if __name__ == "__main__":
    main()
