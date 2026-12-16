"""Archive the fixed True-LUPI gate with matching Last and Best references."""
import re

from scripts.evaluate_phase4_pivot_truelupi import CANDIDATES, KIND, MODES, OOD_DIRECTIONS
from scripts.prepare_phase3c2_closure import ROOT, atomic_json, read, sha256
from scripts.probe_phase4a_satellite import TIERS
from scripts.run_phase4_pivot_truelupi import ARMS, CONFIG, RUN, TEACHER, history_at, val_score

TARGET = ROOT / "reports/phase4_pivot_truelupi_v2_gate"
SATE_REFERENCES = ("S0_hold80", "E0_u80", "E1_u80", "GridDehazeNet", "FFA-Net", "MixDehazeNet-S")


def delta(row, reference):
    return {tier: {m: scores[m]-reference[tier][m] for m in ("psnr", "ssim")}
            for tier, scores in row.items()}


def verdict(delta_psnr, delta_thick):
    if delta_psnr >= .30 and delta_thick >= .40:
        return "Strong Go"
    if delta_psnr < .20:
        return "No-Go"
    return "未达强 Go"


def build():
    protocol = read(RUN / "preflight.json")
    log = (RUN / "supervisor.log").read_text()
    unit_tests = re.search(r"(\d+) passed, (\d+) warnings", log)
    assert unit_tests and int(unit_tests[1]) >= 37
    evals = read(RUN / "evaluation.json")
    closure = read(ROOT / "reports/phase3c2_external_sota_closure.json")["complete_tables"]["sate"]
    phase4a = read(ROOT / "reports/phase4a_ood_sft_hazydet_probe.json")
    comparison = {}
    for kind in KIND:
        scores = {arm: closure[arm]["test"][kind]["metrics"] for arm in SATE_REFERENCES}
        scores.update({arm: evals["students"]["sate"][arm][kind] for arm in CANDIDATES})
        comparison[kind] = dict(metrics=scores, delta_vs_E0={arm: delta(m, scores["E0_u80"])
                                                          for arm, m in scores.items()})
    ood = {}
    for domain in OOD_DIRECTIONS:
        reference = (phase4a["ood"]["sate_to_rrshid"] if domain == "rrshid" else phase4a["rice"]["sate"])["table"]
        scores = {("S0_hold80" if name == "S0" else name): reference[name]
                  for name in ("S0", "E0_u80", "E1_u80")}
        scores.update({arm: evals["students"][domain][arm]["last"] for arm in CANDIDATES})
        ood[domain] = dict(metrics=scores, delta_vs_E0={arm: delta(m, scores["E0_u80"])
                                                      for arm, m in scores.items()})
    gate = {}
    for kind in KIND:
        metrics = comparison[kind]["delta_vs_E0"]
        gate[kind] = {arm: dict(delta_overall=metrics[arm]["Overall"]["psnr"],
                                delta_thick=metrics[arm]["Thick"]["psnr"],
                                result=verdict(metrics[arm]["Overall"]["psnr"], metrics[arm]["Thick"]["psnr"]))
                      for arm in CANDIDATES}
    checks = {}
    for arm in ARMS:
        rows = history_at(RUN / arm / "metrics.jsonl")
        tail = [val_score(arm, row) for row in rows[-5:]]
        best = max(range(100), key=lambda i: val_score(arm, rows[i]))
        assert sha256(CONFIG / f"{arm}.yaml") == protocol["configs_sha256"][arm]
        for kind in KIND:
            path = RUN / arm / "checkpoints" / f"{kind}.pt"
            if arm == TEACHER and kind == "best":
                continue
            record = evals["teacher"]["checkpoint"] if arm == TEACHER else evals["student_checkpoint_sha256"][arm][kind]
            assert sha256(path) == record["sha256"], path
        checks[arm] = dict(best_epoch=best+1, last_five_val_psnr=tail, last_five_psnr_range=max(tail)-min(tail),
                           training_seconds=read(RUN / arm / "wall.json")["seconds"],
                           last_sha256=sha256(RUN / arm / "checkpoints/last.pt"),
                           best_sha256=sha256(RUN / arm / "checkpoints/best.pt"))
    return dict(protocol=protocol, check=checks, unit_tests=int(unit_tests[1]), teacher=evals["teacher"],
                deployment=evals["deployments"], in_domain=comparison, ood=ood, gate=gate,
                evaluation_seconds=evals["seconds"],
                gate_primary_checkpoint="last", test_isolation=dict(hazydet_access=False))


def pair(metric, signed=False):
    fmt = "+.4f" if signed else ".4f"
    return f"{metric['psnr']:{fmt}} / {metric['ssim']:{fmt}}"


def metrics_table(row, tiers):
    out = ["| 模型 | " + " | ".join(tiers) + " | Δ总体 PSNR vs E0 |" +
           (" ΔThick PSNR vs E0 |" if "Thick" in tiers else ""),
           "|---|" + "---:|" * (len(tiers) + (2 if "Thick" in tiers else 1))]
    for arm, scores in row["metrics"].items():
        diff = row["delta_vs_E0"][arm]
        text = f"| {arm} | " + " | ".join(pair(scores[t]) for t in tiers)
        text += f" | {diff['Overall']['psnr']:+.4f} |"
        if "Thick" in tiers:
            text += f" {diff['Thick']['psnr']:+.4f} |"
        out.append(text)
    return out


def render(d):
    m = d["protocol"]["calibration"]
    out = ["# Phase 4 · True-LUPI v2 Go/No-Go", "",
           "单域训练使用 SateHaze1k clean624 锁定划分、seed 42、256 裁块、AdamW 2e-4 与 80+20 调度。"
           "Train/Val 使用本机高速盘校验缓存。所有教师 Test、域内学生 Test 与跨域 Test 在三组训练完成后执行。", "",
           "主判据比较 Last 与 E0 Last。总体至少 +0.30 dB 且 Thick 至少 +0.40 dB 为强 Go，总体低于 +0.20 dB 为 No-Go，其余为未达强 Go。", "",
           "| 学生 | 权重口径 | Δ总体 dB | ΔThick dB | 判定 |",
           "|---|---|---:|---:|---|"]
    for kind, arms in d["gate"].items():
        for arm, row in arms.items():
            out.append(f"| {arm} | {kind} | {row['delta_overall']:+.4f} | {row['delta_thick']:+.4f} | {row['result']} |")
    out.extend(["", "## M_gt 校准与教师干预", "",
                f"仅以 Train 的 {m['pairs']} 张整图对、{m['pooled_cells']:,} 个池化单元标定，"
                f"m_train = {m['m_train']:.8f}，s_train = {m['s_train']:.8f}。"
                "256 裁块使用 32×32×1 的标量残差，较 RGB 输入元素数压缩 192 倍。"
                "此信号衡量配对遮蔽残差。池化会抑制细节，边界和亮度变化仍可能保留。", "",
                "表中 M_gt 均值为逐图均值的平均。截顶占比在 8×8 池化网格上统计。打乱在每张图的池化网格置换后再上采样，保留其粗网格值分布。", "",
                "| 划分 / 雾档 | 样本 | M_gt 均值 | 池化格截顶 | Oracle PSNR / SSIM | 零 H PSNR / SSIM | 打乱 PSNR / SSIM |",
                "|---|---:|---:|---:|---:|---:|---:|"])
    for split, part in d["teacher"]["split"].items():
        groups = ("Overall",) if split == "val" else TIERS
        for tier in groups:
            stats = part["veil"][tier]
            modes = " | ".join(pair(part["metrics"][mode][tier]) for mode in MODES)
            out.append(f"| {split} / {tier} | {stats['count']} | {stats['mean']:.4f} | "
                       f"{100*stats['saturated_coarse_cell_fraction_mean']:.2f}% | {modes} |")
    out.extend(["", "Oracle 使用清晰真值派生的训练专享信号，教师指标用于机制诊断。部署推理计算只使用输入 RGB。", "",
                "## SateHaze1k clean624 135 张 Test", "",
                "每格为 PSNR / SSIM。Δ 为同权重口径、相对 E0 的 PSNR 差值。", ""])
    for kind, row in d["in_domain"].items():
        out.extend([f"### {kind}", "", *metrics_table(row, TIERS), ""])
    out.extend(["## 零样本 OOD", "", "SateHaze1k 权重直接迁移，统一用 Last。参照组复用 Phase 4A 原始指标。", ""])
    for domain, row in d["ood"].items():
        title, tiers = ("RRSHID 440 张 Test", TIERS) if domain == "rrshid" else ("RICE1 100 张 Test", ("Overall",))
        out.extend([f"### {title}", "", *metrics_table(row, tiers), ""])
    out.extend(["## 复核", "",
                f"{d['unit_tests']} 项单元测试通过。E_lupi 保留 E1 的 edge 0.05、中间特征 0.1 和均匀输出蒸馏 0.1。"
                "E_lupi_aux 只增加权重 0.25 的辅助 Charbonnier 损失。Oracle 教师冻结后提供学生蒸馏信号。", "",
                "| 模型 | 参数量 (M) | GMACs @256 | 256 ms | 512 ms |",
                "|---|---:|---:|---:|---:|"])
    for arm, row in d["deployment"].items():
        out.append(f"| {arm} | {row['parameters']/1e6:.4f} | {row['macs_256']/1e9:.4f} | "
                   f"{row['milliseconds_256']:.4f} | {row['milliseconds_512']:.4f} |")
    out.extend(["", "同一会话 RTX 4090 Eager FP32，batch 1，禁用 TF32 和 AMP，预热 50 次、同步计时 200 次。"
                "两组部署文件只含 student 权重，训练用辅助头可从完整恢复检查点找回。", "",
                "| 模型 | Best 轮次 | 末五轮 Val PSNR 极差 dB | 训练分钟 |",
                "|---|---:|---:|---:|"])
    for arm, row in d["check"].items():
        out.append(f"| {arm} | {row['best_epoch']} | {row['last_five_psnr_range']:.4f} | {row['training_seconds']/60:.2f} |")
    out.extend(["", f"评测与测速墙钟 {d['evaluation_seconds']:.2f} 秒。配置、检查点摘要和完整计数见对应 JSON。", ""])
    return "\n".join(out)


def main():
    payload = build()
    atomic_json(TARGET.with_suffix(".json"), payload)
    target = TARGET.with_suffix(".md")
    tmp = target.with_suffix(".md.tmp")
    tmp.write_text(render(payload))
    tmp.replace(target)


if __name__ == "__main__":
    main()
