"""Verify the locked RRSHID ladder artifacts and write the final reports."""
from datetime import timedelta
import json
from pathlib import Path

from scripts.prepare_phase3c1_rrshid import (
    ARMS, CONFIG, DEPENDENCIES, FUSION, H, PRIV, ROOT, RUN, read, sha256,
)
from scripts.run_phase3c1_rrshid import KINDS, TEST_COUNTS, TIERS, load_checkpoint

GROUPS = (*TIERS, "Overall")
REFERENCES = ("S0_u80", "E0_u80")
METRICS = ("psnr", "ssim")
REPORT = ROOT / "reports/phase3c1_rrshid_core_ladder"


def duration(seconds):
    return str(timedelta(seconds=round(seconds)))


def pair(scores):
    return f"{scores['psnr']:.4f} / {scores['ssim']:.4f}"


def delta(scores):
    return f"{scores['psnr']:+.4f} / {scores['ssim']:+.4f}"


def verify_artifacts(h, arms, protocol):
    expected = {
        str(FUSION.relative_to(RUN)): h["frozen_checkpoint_sha256"],
        f"{H}/fusion_initial.pt": h["initial_checkpoint_sha256"],
    }
    for arm, row in arms.items():
        expected.update(row["final_checkpoint_sha256"])
        assert row["test"]["last"]["epoch"] == 100 and row["test"]["best"]["epoch"] == row["best_epoch"]
        for kind in KINDS:
            assert {tier: row["test"][kind]["metrics"][tier]["count"] for tier in TIERS} == TEST_COUNTS
            assert row["test"][kind]["metrics"]["Overall"]["count"] == 440
        if arm in DEPENDENCIES:
            teacher = DEPENDENCIES[arm]
            assert row["distillation_teacher_sha256"] == arms[teacher]["test"]["last"]["checkpoint_sha256"]
        if arm == PRIV or DEPENDENCIES.get(arm) == PRIV:
            assert row["frozen_fusion_sha256"] == h["frozen_checkpoint_sha256"]
    for arm in ARMS:
        path = CONFIG / f"{arm}.yaml"
        assert protocol["configs_sha256"][str(path.relative_to(ROOT))] == sha256(path)

    verified = {}
    for path, recorded in expected.items():
        actual = sha256(RUN / path)
        assert actual == recorded, path
        verified[path] = actual
    assert len(verified) == 18
    secondary = {}
    for arm in ARMS[1:]:
        directory = RUN / arm
        initial = directory / "initial_fusion.pt"
        if initial.is_file():
            assert "fusion" in load_checkpoint(initial)
            secondary[str(initial.relative_to(RUN))] = sha256(initial)
        for path in sorted((directory / "recovery").glob("epoch_*")):
            epoch = int(path.name.removeprefix("epoch_"))
            state = load_checkpoint(path / "last.pt")
            assert state["epoch"] == epoch - 1 and state["scheduler"]["last_epoch"] == epoch
            for snapshot in sorted(path.rglob("*.pt")):
                secondary[str(snapshot.relative_to(RUN))] = sha256(snapshot)
    return {"final": verified, "initial_and_recovery": secondary}


def build():
    protocol = read(RUN / "preflight.json")
    log = [json.loads(s) for s in (RUN / "stages.jsonl").read_text().splitlines()]
    assert log[-1]["arm"] == "all" and log[-1]["stage"] == "done"
    for arm in ARMS:
        assert sum(r["arm"] == arm and r["stage"] == "test_done" for r in log) == 1
    h = read(RUN / H / "test_metrics.json")
    arms = {arm: read(RUN / arm / "test_metrics.json") for arm in ARMS[1:]}
    ledger = verify_artifacts(h, arms, protocol)
    differences = {
        kind: {
            arm: {
                reference: {
                    tier: {key: run["test"][kind]["metrics"][tier][key]
                                - arms[reference]["test"][kind]["metrics"][tier][key] for key in METRICS}
                    for tier in GROUPS
                } for reference in REFERENCES
            } for arm, run in arms.items()
        } for kind in KINDS
    }
    interruption = RUN / "interruption_recovery.json"
    restart = RUN / "interruption_restart.json"
    phase_seconds = h["time"]["end_unix"] - h["time"]["start_unix"] + h["diagnostics_seconds"]
    phase_seconds += sum(v["training_wall"]["seconds"] + v["test_seconds"] for v in arms.values())
    return {
        "protocol": protocol, "fusion": h, "runs": arms, "reference_deltas": differences,
        "checkpoint_sha256": ledger, "wall_seconds": log[-1]["unix_time"] - h["time"]["start_unix"],
        "test_counts": {**TEST_COUNTS, "Overall": 440},
        "interruption_recovery": read(interruption) if interruption.is_file() else None,
        "interruption_restart": read(restart) if restart.is_file() else None,
        "summed_successful_stage_seconds": phase_seconds,
    }


def markdown(d):
    p, h = d["protocol"], d["fusion"]
    ledger = d["checkpoint_sha256"]
    rows = [
        "# Phase 3C-1 | RRSHID 场景分离核心阶梯", "",
        "按已锁定的 2,173 / 440 / 440 整簇清单执行。Train/Val 使用本地逐文件 SHA-256 校验缓存。"
        "H 仅用训练集做 15 轮校准，教师和学生均为 seed 42、256 裁块、AdamW、100 轮 80+20。"
        "教师 batch 4，学生 batch 8。教师 Last 权重和冻结 H 的哈希在每组启动前核对。"
        "Val 按逐图 PSNR 选 Best，Test 在各组训练完成后一次合并计算 Last 和 Best。", "",
        f"清单标识 {p['manifest_sha256']}。缓存 {p['cache_files']:,} 个文件，"
        f"共 {p['cache_bytes']:,} 字节。缓存校验耗时 {duration(p['preflight_seconds'])}。"
        f"从 H 启动至最终评测落盘的总墙钟为 {duration(d['wall_seconds'])}，"
        f"成功阶段的训练、校准和评测计时合计为 {duration(d['summed_successful_stage_seconds'])}。", "",
        "## 冻结 H 与三先验路由", "",
        "H 为当前协议下的有效遮蔽代理。表中路由是逐图平均后再按样本平均的权重。"
        "H 校准走完固定预算后冻结，保留初始与最终权重。", "",
        "| 划分 | 雾档 | 样本数 | H | DCP | 局部对比度 | RGB 色差 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    if d["interruption_recovery"]:
        event = d["interruption_recovery"]
        rows[6:6] = [
            f"实例停机时 {event['arm']} 的第 {event['recovered_completed_epoch']} 轮完整检查点仍在本地盘。"
            f"将其与第 {event['best_epoch_at_recovery']} 轮的 Val Best 一起核验并同步后，"
            f"从第 {event['recovered_completed_epoch'] + 1} 轮继续。已完成组沿用原评测，"
            "总墙钟含停机间隔。", "",
        ]
    if d["interruption_restart"]:
        event = d["interruption_restart"]
        where = rows.index("## 冻结 H 与三先验路由")
        rows[where:where] = [
            f"第二次中断发生在 {event['arm']} 记录第 {event['previous_logged_epochs']} 轮后。"
            "当时持久盘报 I/O 错误，首个周期快照尚未生成，本地临时权重已清理。"
            "只有最后一组从第 1 轮重跑，之前的日志保留。重跑将日志也写入实例本地盘，"
            "每 20 轮同步恢复点，异常退出保留本地暂存。", "",
        ]
    for split, v in h["splits"].items():
        for tier, row in v["tiers"].items():
            values = " | ".join(f"{x:.4f}" for x in row["mean_route"].values())
            rows.append(f"| {split} | {tier} | {row['count']} | {row['mean_h']:.4f} | {values} |")
    rows.extend(["", "| 划分 | H 按档严格递增 | DCP / 对比度 / 色差获最高权重的像素比例 | 任一路权重 >0.99 的像素占比上界 |",
                 "|---|---|---:|---:|"])
    for split, v in h["splits"].items():
        overall = v["tiers"]["Overall"]
        winners = " / ".join(f"{x:.2%}" for x in overall["winner_fraction"].values())
        saturation = sum(overall["weight_above_0_99"].values())
        rows.append(f"| {split} | {'是' if v['strictly_increasing_h'] else '否'} | {winners} | {saturation:.2%} |")
    rows.extend(["", "## RRSHID Test", ""])
    for kind in KINDS:
        rows.extend([f"### {kind}", "",
                     "| 组别 | Thin (63) | Moderate (292) | Thick (85) | 总体 (440) |",
                     "|---|---:|---:|---:|---:|"])
        for arm, view in d["runs"].items():
            metrics = view["test"][kind]["metrics"]
            rows.append(f"| {arm} | " + " | ".join(pair(metrics[t]) for t in GROUPS) + " |")
        rows.append("")
        for ref in REFERENCES:
            rows.extend([f"相对 {ref} 的 ΔPSNR / ΔSSIM。", "",
                         "| 组别 | Thin | Moderate | Thick | 总体 |",
                         "|---|---:|---:|---:|---:|"])
            for arm in d["runs"]:
                diff = d["reference_deltas"][kind][arm][ref]
                rows.append(f"| {arm} | " + " | ".join(delta(diff[t]) for t in GROUPS) + " |")
            rows.append("")
    rows.extend(["## Val 选档与墙钟", "",
                 "| 组别 | Best 轮次 | 末五轮 Val PSNR 极差 (dB) | 训练墙钟 | Test 墙钟 |",
                 "|---|---:|---:|---:|---:|",
                 f"| {H} | 15 轮后冻结 | — | {duration(h['time']['end_unix'] - h['time']['start_unix'])} | {duration(h['diagnostics_seconds'])} |"])
    for arm, v in d["runs"].items():
        rows.append(f"| {arm} | {v['best_epoch']} | {v['validation_psnr_range']:.4f} | "
                    f"{duration(v['training_wall']['seconds'])} | {duration(v['test_seconds'])} |")
    rows.extend(["", "## 检查点核验", "",
                 f"重算并匹配了 {len(ledger['final'])} 项正式权重的 SHA-256，"
                 f"另登记 {len(ledger['initial_and_recovery'])} 项初始权重及恢复快照文件。"
                 "每个恢复快照的 Last 检查点轮次与调度器步数均已核对，"
                 "完整文件摘要见 JSON。", ""])
    return "\n".join(rows)


def main():
    payload = build()
    outputs = {
        "json": json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "md": markdown(payload),
    }
    for suffix, content in outputs.items():
        path = REPORT.with_suffix(f".{suffix}")
        if path.exists():
            assert path.read_text(encoding="utf-8") == content, path
        else:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)
    print("RRSHID results and checkpoint SHA-256 verified", flush=True)


if __name__ == "__main__":
    main()
