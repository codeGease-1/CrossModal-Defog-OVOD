"""Summarize the unified hold80 runs and exact prior references."""
import json

from scripts.prepare_phase3b_locked import ROOT
from scripts.report_phase3b_fix_hold80 import duration, text_pair
from scripts.run_phase3b_final_unified_hold80 import DOMAINS, RUN, TEACHER, read

KINDS = ("last", "best")
METRICS = ("psnr", "ssim")
TIERS = ("Thin", "Moderate", "Thick", "Overall")
EXTERNAL = ("GridDehazeNet", "FFA-Net", "DehazeFormer-S")


def pairs(run):
    return {kind: run["test"][kind]["metrics"] for kind in KINDS}


def overall_pair(metrics):
    return {kind: metrics[kind]["Overall"] for kind in KINDS}


def difference(candidate, reference):
    return {key: candidate[key] - reference[key] for key in METRICS}


def build():
    preflight = read(RUN / "preflight.json")
    status = [json.loads(line) for line in (RUN / "stages.jsonl").read_text().splitlines()]
    assert status[-1]["domain"] == "all" and status[-1]["stage"] == "done"
    old = read(ROOT / "reports/phase3b_rice1_and_clean624_baselines.json")
    fix = read(ROOT / "reports/phase3b_fix_hold80_verify.json")
    prior_sate_teacher = read(ROOT / "reports/phase2a_clean624_cos_teachers_diag.json")["teacher_evaluation"]
    domains = {}
    for domain in DOMAINS:
        arms = preflight["arms"][domain]
        runs = {arm: read(RUN / domain / arm / "test_metrics.json") for arm in (TEACHER, *arms)}
        teacher = runs[TEACHER]
        assert all(r["fusion_sha256"] == preflight["fusion_sha256"][domain] for r in runs.values())
        assert all(runs[arm]["distillation_teacher_sha256"] == teacher["test"]["last"]["checkpoint_sha256"]
                   for arm in arms)
        if domain == "rice":
            ref = fix["runs"][domain]
            old_rice = old["rice1_locked"]["T_priv"]
            references = {
                "T_priv full cosine": {
                    kind: {"Overall": old_rice["test"][kind]["metrics"]} for kind in KINDS
                },
                "S0_hold80": pairs(ref["S0"]),
                "E1_hold80_old_teacher": pairs(ref["E1"]),
                "E2_LL_J_hold80_old_teacher": pairs(ref["E2_LL_J"]),
            }
            ref_tail = {
                "T_priv full cosine": old_rice["last_five_val_range"],
                "S0_hold80": ref["S0"]["validation_psnr_range"],
                "E1_hold80_old_teacher": ref["E1"]["validation_psnr_range"],
                "E2_LL_J_hold80_old_teacher": ref["E2_LL_J"]["validation_psnr_range"],
            }
        else:
            ref = fix["runs"][domain]
            references = {
                "T_priv full cosine": prior_sate_teacher["test"]["T_priv"],
                "S0_hold80": pairs(ref["S0_hold80"]),
                "S0_const": pairs(ref["S0_const"]),
                "E2_LL_J_hold80_old_teacher": pairs(ref["E2_LL_J_hold80"]),
                **{name: pairs(old["sate624_external"][name]) for name in EXTERNAL},
            }
            ref_tail = {
                "T_priv full cosine": prior_sate_teacher["training"]["T_priv"]["last_five_val_psnr_range"],
                "S0_hold80": ref["S0_hold80"]["validation_psnr_range"],
                "S0_const": ref["S0_const"]["validation_psnr_range"],
                "E2_LL_J_hold80_old_teacher": ref["E2_LL_J_hold80"]["validation_psnr_range"],
            }
        scores = {arm: overall_pair(pairs(result)) for arm, result in runs.items()}
        ref_scores = {arm: overall_pair(metrics) for arm, metrics in references.items()}
        rankings = {
            kind: {
                key: sorted(arms, key=lambda arm: scores[arm][kind][key], reverse=True) for key in METRICS
            } for kind in KINDS
        }
        deltas = {
            arm: {
                ref_name: {kind: difference(metrics[kind], ref_metrics[kind]) for kind in KINDS}
                for ref_name, ref_metrics in ref_scores.items()
            } for arm, metrics in scores.items()
        }
        domains[domain] = {
            "runs": runs, "references": references, "reference_val_tail_ranges": ref_tail,
            "overall_deltas": deltas, "rankings": rankings,
            "training_seconds": sum(v["time"]["seconds"] for v in runs.values()),
        }
    first = next(x for x in status if x["stage"] == "train_start")
    candidate = "E2_LL_J_u80"
    recommendation = {
        "phase3c_student_recipe": candidate,
        "teacher_checkpoint": "same-domain T_priv_hold80 last.pt",
        "seed_scope": [42],
        "rice_student_inversion_resolved": False,
        "candidate_minus_E1": {
            d: {kind: difference(overall_pair(pairs(domains[d]["runs"][candidate]))[kind],
                                 overall_pair(pairs(domains[d]["runs"]["E1_u80"]))[kind]) for kind in KINDS}
            for d in DOMAINS
        },
        "basis": "RICE1 Last/Best PSNR and SSIM lead the other students. In clean624, Last trails "
                 "E1 by under 0.10 dB and has similar SSIM, Best improves on E1 in both metrics, "
                 "and Last leads E2 in both metrics. All distillation arms remain below S0 on RICE1.",
    }
    return {"protocol": preflight, **domains,
            "elapsed_seconds": status[-1]["unix_time"] - first["unix_time"],
            "sate_E2_executed": "E2_u80" in domains["sate"]["runs"],
            "recommendation": recommendation}


def fmt_diff(metrics):
    return f"{metrics['psnr']:+.4f} / {metrics['ssim']:+.4f}"


def markdown(data):
    lines = [
        "# Phase 3B-Final | 师生统一 80+20", "",
        "冻结 H 与已锁定的 Train/Val 清单用于本轮。特权教师和各学生均从头训练，seed 42、100 轮、"
        "256 裁块、AdamW 初始 2e-4、前 80 轮恒定、后 20 轮余弦至 1e-6。保持归档教师 batch 4、"
        "学生 batch 8。各蒸馏学生使用本域新教师第 100 轮的 Last。", "",
        f"正式训练到最终评测落盘的串行墙钟为 {duration(data['elapsed_seconds'])}。"
        "首次启动的 RICE1 教师在 4 轮后因持久盘检查点写入过慢停止，原日志与权重保存在"
        " runs/unified_hold80/writeback_preflight_attempt，未用于任何正式结果。"
        "正式重启从第 1 轮开始，逐轮检查点写入实例本地暂存，每 20 轮发布恢复快照，"
        "正式 Last / Best 在每组结束后写到持久盘并读取校验。", "",
        "## RICE1 官方 100 张 Test", "",
        "| 组别 | Last PSNR / SSIM | Best PSNR / SSIM | Best 轮次 | 末五轮 Val PSNR 极差 |",
        "|---|---:|---:|---:|---:|",
    ]
    rice = data["rice"]
    for arm in ("T_priv full cosine", TEACHER, "S0_hold80", *data["protocol"]["arms"]["rice"]):
        run = rice["runs"].get(arm)
        metrics = overall_pair(pairs(run) if run else rice["references"][arm])
        tail = run["validation_psnr_range"] if run else rice["reference_val_tail_ranges"][arm]
        best = run["best_epoch"] if run else "—"
        lines.append(f"| {arm} | {text_pair(metrics['last'])} | {text_pair(metrics['best'])} | {best} | {tail:.4f} |")
    lines += ["", "| 学生 | Last 相对 S0_hold80 | Best 相对 S0_hold80 |",
              "|---|---:|---:|"]
    for arm in data["protocol"]["arms"]["rice"]:
        diff = rice["overall_deltas"][arm]["S0_hold80"]
        lines.append(f"| {arm} | {fmt_diff(diff['last'])} | {fmt_diff(diff['best'])} |")
    lines += ["", "## SateHaze1k clean624 官方 135 张 Test", ""]
    sate = data["sate"]
    for kind in KINDS:
        lines += [f"### {kind}", "", "| 组别 | Thin | Moderate | Thick | Overall |",
                  "|---|---:|---:|---:|---:|"]
        scores = {**sate["references"], **{a: pairs(v) for a, v in sate["runs"].items()}}
        for arm in (TEACHER, *data["protocol"]["arms"]["sate"], *sate["references"]):
            lines.append(f"| {arm} | " + " | ".join(text_pair(scores[arm][kind][t]) for t in TIERS) + " |")
        lines.append("")
    lines += ["| 新训练 | Best 轮次 | 末五轮 Val PSNR 极差 | 实测训练时长 |",
              "|---|---:|---:|---:|"]
    for arm, run in sate["runs"].items():
        lines.append(f"| {arm} | {run['best_epoch']} | {run['validation_psnr_range']:.4f} | {duration(run['time']['seconds'])} |")
    lines += ["", "下表为总体 PSNR / SSIM 差值。", "",
              "| 学生 / 口径 | 相对 GridDehazeNet | 相对 FFA-Net | 相对 DehazeFormer-S |",
              "|---|---:|---:|---:|"]
    for arm in data["protocol"]["arms"]["sate"]:
        for kind in KINDS:
            columns = [fmt_diff(sate["overall_deltas"][arm][model][kind]) for model in EXTERNAL]
            lines.append(f"| {arm} / {kind} | " + " | ".join(columns) + " |")
    lines += ["", "## 同名对照与配方排序", ""]
    for domain in DOMAINS:
        block = data[domain]
        cmp = block["overall_deltas"][TEACHER]["T_priv full cosine"]
        lines.append(f"- {domain} 教师对比全段 Cosine 的变化为 Last {fmt_diff(cmp['last'])}，"
                     f"Best {fmt_diff(cmp['best'])}。")
        for kind in KINDS:
            order = block["rankings"][kind]
            lines.append(f"- {domain} {kind} 学生 PSNR 排序为 {' > '.join(order['psnr'])}，"
                         f"SSIM 排序为 {' > '.join(order['ssim'])}。")
        for arm in data["protocol"]["arms"][domain]:
            reference = arm.removesuffix("_u80") + "_hold80_old_teacher"
            if reference in block["references"]:
                cmp = block["overall_deltas"][arm][reference]
                lines.append(f"- {domain} {arm} 相对沿用旧教师的 80+20，Last 变化为 "
                             f"{fmt_diff(cmp['last'])}，Best 变化为 {fmt_diff(cmp['best'])}。")
    if not data["sate_E2_executed"]:
        lines.append("- SateHaze1k 本轮完成两组必做学生。E2_u80 的同频教师数据仅来自 RICE1。")
    lines += ["", "## Phase 3C 配方建议", "",
              "建议锁定 E2_LL_J_u80。中间层蒸馏使用本域 T_priv_hold80 的第 100 轮权重，"
              "输出端用 H 引导 LL(J) 和 HF(J)。RICE1 上它在两套选档的两项指标均为蒸馏学生第一，"
              "仍低于裸训 S0。clean624 的 Last 小幅落后于 E1，Best 两项均高于 E1，"
              "Last 两项均高于 E2。所有新运行均为 seed 42，跨种子稳健性需按此范围解读。", ""]
    return "\n".join(lines)


def main():
    payload = build()
    outputs = {"json": json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
               "md": markdown(payload)}
    for suffix, content in outputs.items():
        out = ROOT / "reports" / f"phase3b_final_unified_hold80.{suffix}"
        if out.exists():
            assert out.read_text(encoding="utf-8") == content, out
        else:
            with out.open("x", encoding="utf-8") as stream:
                stream.write(content)
    print("Unified hold80 report verified", flush=True)


if __name__ == "__main__":
    main()
