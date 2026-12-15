"""Verify the six new runs and merge the complete scene-disjoint result tables."""
from datetime import timedelta
import json

from scripts.prepare_phase3c2_closure import (
    CONTROL, E0, JOBS, MIX, OUT, RGB, ROOT, TEST_COUNTS, UPSTREAM_MIX, read, sha256,
)
from scripts.run_phase3c1_rrshid import load_checkpoint

KINDS = ("last", "best")
TIERS = ("Thin", "Moderate", "Thick", "Overall")
SATE_ROWS = (
    "AOD-Net", "GridDehazeNet", "FFA-Net", MIX, "DehazeFormer-S", RGB,
    "S0_hold80", E0, "E1_u80", "E2_u80", "E2_LL_J_u80",
)
RR_ROWS = (
    "GridDehazeNet", MIX, "DehazeFormer-S", "T_rgb_hold80", "T_priv_hold80",
    "S0_u80", E0, "E1_u80", "E2_LL_J_u80",
)
REPORT = ROOT / "reports/phase3c2_external_sota_closure"


def format_duration(value):
    return str(timedelta(seconds=round(value)))


def validate_result(block, domain):
    counts = TEST_COUNTS[domain]
    for selection in KINDS:
        scores = block["test"][selection]["metrics"]
        assert {t: scores[t]["count"] for t in counts} == counts
        assert scores["Overall"]["count"] == sum(counts.values())


def slim(block):
    return {
        "test": block["test"],
        "best_epoch": block.get("best_epoch"),
        "validation_psnr_range": block.get("validation_psnr_range", block.get("last_five_val_range")),
    }


def build():
    protocol = read(CONTROL / "preflight.json")
    smoke = read(CONTROL / "mix_smoke.json")
    efficiency = read(CONTROL / "efficiency.json")
    stages = [json.loads(line) for line in (CONTROL / "stages.jsonl").read_text().splitlines()]
    assert stages[-1]["stage"] == "training_done"
    final_checkpoints, recovery_checkpoints = {}, {}
    new = {"sate": {}, "rrshid": {}}
    for job in protocol["jobs"]:
        d, a = job["domain"], job["arm"]
        cfg_path = job["config"]
        assert sha256(ROOT / cfg_path) == protocol["configs_sha256"][cfg_path]
        result = read(OUT[d] / a / "test_metrics.json")
        validate_result(result, d)
        assert result["test"]["last"]["epoch"] == 100 and result["test"]["best"]["epoch"] == result["best_epoch"]
        assert sum(x["domain"] == d and x["arm"] == a and x["stage"] == "test_done" for x in stages) == 1
        new[d][a] = result
        for path, pinned in result["checkpoint_hashes"].items():
            assert sha256(ROOT / path) == pinned, path
            final_checkpoints[path] = pinned
        directory = OUT[d] / a
        rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        assert [r["epoch"] for r in rows] == list(range(100))
        result["training_curve"] = rows
        for snapshot in sorted((directory/"recovery").glob("epoch_*")):
            completed = int(snapshot.name.removeprefix("epoch_"))
            state = load_checkpoint(snapshot / "last.pt")
            assert state["epoch"] + 1 == completed
            if "scheduler" in state:
                assert state["scheduler"]["last_epoch"] == completed
            for path in sorted(snapshot.rglob("*.pt")):
                recovery_checkpoints[str(path.relative_to(ROOT))] = sha256(path)
        initial = directory / "initial_fusion.pt"
        if initial.exists():
            recovery_checkpoints[str(initial.relative_to(ROOT))] = sha256(initial)
    assert len(final_checkpoints) == 14
    assert new["sate"][E0]["distillation_teacher_sha256"] == new["sate"][RGB]["test"]["last"]["checkpoint_sha256"]
    assert new["sate"][MIX]["test"]["best"]["checkpoint_sha256"] == efficiency["mix_checkpoint_sha256"]
    assert {k:v for k,v in new["sate"][MIX]["config"]["training"].items() if k != "output_dir"} == {
        k:v for k,v in new["rrshid"][MIX]["config"]["training"].items() if k != "output_dir"
    }

    b = read(ROOT / "reports/phase3b_rice1_and_clean624_baselines.json")
    fix = read(ROOT / "reports/phase3b_fix_hold80_verify.json")
    final = read(ROOT / "reports/phase3b_final_unified_hold80.json")
    rr = read(ROOT / "reports/phase3c1_rrshid_core_ladder.json")
    sate = {
        **{name: slim(b["sate624_external"][name]) for name in ("AOD-Net","GridDehazeNet","FFA-Net","DehazeFormer-S")},
        "S0_hold80": slim(fix["runs"]["sate"]["S0_hold80"]),
        **{name: slim(final["sate"]["runs"][name]) for name in ("E1_u80","E2_u80","E2_LL_J_u80")},
        **{name: slim(run) for name,run in new["sate"].items()},
    }
    rrshid = {**{name: slim(run) for name,run in rr["runs"].items()},
              **{name: slim(run) for name,run in new["rrshid"].items()}}
    ordered = {"sate": {a:sate[a] for a in SATE_ROWS}, "rrshid": {a:rrshid[a] for a in RR_ROWS}}
    for domain, models in ordered.items():
        for result in models.values():
            validate_result(result, domain)
    first = next(x for x in stages if x["stage"] == "train_start")
    return {
        "protocol": protocol, "mix_gpu_smoke": smoke, "efficiency": efficiency,
        "new_runs": new, "complete_tables": ordered,
        "checkpoint_sha256": {"final": final_checkpoints, "recovery_or_initial": recovery_checkpoints},
        "train_and_test_wall_seconds": stages[-1]["unix_time"] - first["unix_time"],
        "train_through_benchmark_wall_seconds": efficiency["finished_unix"] - first["unix_time"],
        "successfully_logged_stage_seconds": sum(v["training_wall"]["seconds"]+v["test_seconds"]
                                                for data in new.values() for v in data.values()),
    }


def pair(row):
    return f"{row['psnr']:.4f} / {row['ssim']:.4f}"


def markdown(r):
    e = r["efficiency"]
    hashes = r["checkpoint_sha256"]
    rows = [
        "# Phase 3C-2 | 同划分外部基线与 RGB-KD 补齐", "",
        f"六组新训练到 Test JSON 落盘的墙钟为 {format_duration(r['train_and_test_wall_seconds'])}，"
        f"到统一测速结束为 {format_duration(r['train_through_benchmark_wall_seconds'])}。"
        f"训练和 Test 阶段计时合计为 {format_duration(r['successfully_logged_stage_seconds'])}。"
        "两域均用本地 SHA-256 校验缓存，训练期间每 25 轮持久化恢复点。"
        "各组 Test 仅在训练和 Val 选档完成后读取。", "",
        "MixDehazeNet-S 使用官方结构与 L1 + 0.1 × ResNet152 对比损失。两域以完全相同的 "
        "AdamW 2e-4、weight decay 0.01、100 轮全段 Cosine 至 2e-6、FP16 AMP、有效 batch 8 运行。"
        "训练使用本项目统一的 256 裁块、随机翻转与旋转、5% clear identity、8 个 worker，"
        "Val 按逐图 PSNR 选档。AdamW 使用 PyTorch 默认 betas=(0.9, 0.999) 与 eps=1e-8。"
        "GridDehazeNet 和 DehazeFormer-S 沿用 clean624 的 FP32、恒定 LR 2e-4、weight decay 1e-4 与 "
        "Charbonnier + 0.05 × Edge。内部教师与学生沿用锁定的 80+20。", "",
        f"MixDehazeNet-S 来源为官方 commit {UPSTREAM_MIX}。"
        f"全 batch 8 GPU 烟测通过，峰值分配 {r['mix_gpu_smoke']['peak_mib']:.1f} MiB。"
        "归档包含完整 MIT 许可和 ResNet152 特征权重的来源与摘要。"
        f" [官方模型](https://github.com/AmeryXiong/MixDehazeNet/blob/{UPSTREAM_MIX}/models/MixDehazeNet.py)"
        f" · [MIT 许可](https://github.com/AmeryXiong/MixDehazeNet/blob/{UPSTREAM_MIX}/LICENSE)", "",
        "## 统一效率", "",
        "同一台 RTX 4090，原生 PyTorch Eager FP32，batch 1，TF32 和 AMP 关闭。"
        "各分辨率 50 次预热、200 次逐次同步计时，取算术平均。MAC 统计沿用归档的算子钩子。"
        "新测使用已训练的 clean624 Mix Best，并在同一会话复测历史模型。", "",
        "| 模型 | Params (M) | GMACs@256 | 256 ms 新测 | 512 ms 新测 | 256 ms 归档 | 512 ms 归档 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    archive = {x["model"]: x for x in e["archived_rows"]}
    for run in e["rows"]:
        old = archive.get(run["model"])
        v = [f"{old[k]:.4f}" for k in ("latency_256_ms","latency_512_ms")] if old else ["—","—"]
        rows.append(f"| {run['model']} | {run['parameters']/1e6:.4f} | {run['gmacs_256']:.4f} | "
                    f"{run['latency_256_ms']:.4f} | {run['latency_512_ms']:.4f} | {v[0]} | {v[1]} |")
    for domain, table in r["complete_tables"].items():
        title = "SateHaze1k clean624 · 135 张 Test" if domain == "sate" else "RRSHID cluster · 440 张 Test"
        rows += ["", f"## {title}", ""]
        for selection in KINDS:
            rows += [f"### {selection}", "", "| 模型 | Thin | Moderate | Thick | 总体 |",
                     "|---|---:|---:|---:|---:|"]
            for arm, result in table.items():
                v = result["test"][selection]["metrics"]
                rows.append(f"| {arm} | " + " | ".join(pair(v[t]) for t in TIERS) + " |")
            rows.append("")
    rows += ["## 新运行选档与耗时", "",
             "| 数据集 | 模型 | Best 轮次 | Val 末五轮 PSNR 极差 | 训练耗时 | Test 耗时 |",
             "|---|---|---:|---:|---:|---:|"]
    for domain, subset in r["new_runs"].items():
        for arm, result in subset.items():
            rows.append(f"| {domain} | {arm} | {result['best_epoch']} | {result['validation_psnr_range']:.4f} | "
                        f"{format_duration(result['training_wall']['seconds'])} | "
                        f"{format_duration(result['test_seconds'])} |")
    rows += ["", f"重算并匹配 {len(hashes['final'])} 项正式检查点的 SHA-256。"
             f"另登记 {len(hashes['recovery_or_initial'])} 项恢复快照或初始权重。"
             "分档评测使用同一 RGB 整图 PSNR/SSIM 实现。", ""]
    return "\n".join(rows)


def main():
    payload = build()
    for suffix, text in {
        "json": json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "md": markdown(payload),
    }.items():
        path = REPORT.with_suffix(f".{suffix}")
        if path.exists():
            assert path.read_text(encoding="utf-8") == text, path
        else:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
    print("Phase 3C-2 reports and new checkpoint hashes verified", flush=True)


if __name__ == "__main__":
    main()
