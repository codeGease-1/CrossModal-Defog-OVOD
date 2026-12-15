"""Render the Phase 4A exploratory report from completed probe outputs."""
from scripts.prepare_phase3c2_closure import ROOT, atomic_json, read
from scripts.probe_phase4a_satellite import OUT_PROBE, TIERS

REPORT = ROOT / "reports/phase4a_ood_sft_hazydet_probe"
DIRECTIONS = {("rrshid", "sate"): "RRSHID → SateHaze1k clean624",
              ("sate", "rrshid"): "SateHaze1k clean624 → RRSHID"}


def pairs(values, signed=False):
    fmt = "+.4f" if signed else ".4f"
    return " | ".join(f"{v['psnr']:{fmt}} / {v['ssim']:{fmt}}" for v in values)


def direction_table(result, tiers):
    lines = ["| 模型 | " + " | ".join(tiers) + " |",
             "|---|" + "---:|" * len(tiers)]
    for arm, row in result["table"].items():
        name = ("S0_hold80" if result["source"] == "sate" else "S0_u80") if arm == "S0" else arm
        lines.append(f"| {name} | " + pairs((row[t] for t in tiers)) + " |")
    for baseline, row in result["e1_minus"].items():
        lines.append(f"| E1 − {baseline} | " + pairs((row[t] for t in tiers), signed=True) + " |")
    return lines


def build():
    ood = {f"{source}_to_{target}": read(OUT_PROBE / f"ood_{source}_to_{target}.json")
           for source, target in DIRECTIONS}
    rice = {domain: read(OUT_PROBE / f"ood_{domain}_to_rice.json") for domain in ("rrshid", "sate")
            if (OUT_PROBE / f"ood_{domain}_to_rice.json").is_file()}
    sft = {domain: read(OUT_PROBE / f"sft_{domain}.json") for domain in ("sate", "rrshid")}
    hazy = read(OUT_PROBE / "hazy_det_final.json")
    assert hazy["evaluation"]["images"] == 400 and hazy["evaluation"]["annotations"] == 13753
    assert {key: row["images"] for key, row in sft.items()} == {"sate": 158, "rrshid": 440}
    if (OUT_PROBE / "hazy_budget.json").is_file():
        hazy["compute_probe"] = read(OUT_PROBE / "hazy_budget.json")
    if hazy["evaluation"]["ap50"] < 0.25:
        assert "compute_probe" in hazy
    return dict(archive_base="ec8032216ff3d12f57f9bd0730b04caf179ef0a4", ood=ood, rice=rice,
                sft=sft, hazydet=hazy,
                original_detector_environment={
                    "torch": "2.7.1+cu128", "torchvision": "0.22.1+cu128",
                    "absent": ["ultralytics", "mmdet", "mmengine", "mmcv", "pycocotools",
                               "torchmetrics", "onnxruntime", "cv2", "scipy"],
                    "preexisting_common_detector_weights_found": [],
                },
                test_isolation={"hazy_real_read": "real_world/train 400 and train_real.json only",
                                "hazy_clear_read": "train/images direct file metadata only",
                                "hazy_real_test_access": False,
                                "training_or_weight_updates": False})


def markdown(payload):
    out = ["# Phase 4A · 零样本迁移、SFT 干预与 HazyDet 检测探测", "",
           "使用 RTX 4090。卫星去雾使用相应源域第 100 轮 Last，逐个核对归档 SHA-256，使用原始目标域全量 Test、整图 RGB 和原归档 PSNR/SSIM 实现。全程未更新权重。以下是固定单种子探索结果。", "",
           "## 双向卫星迁移", "", "每格为 PSNR (dB) / SSIM。差值为 E1 减对应对照。", ""]
    for (source, target), title in DIRECTIONS.items():
        result = payload["ood"][f"{source}_to_{target}"]
        n = result["table"]["S0"]["Overall"]["count"]
        out.extend([f"### {title}（{n} 张）", "", *direction_table(result, TIERS), "",
                    f"墙钟 {result['seconds']:.2f} 秒。", ""])
    if payload["rice"]:
        out.extend(["### 可选 RICE1 扩展", ""])
        for source, result in payload["rice"].items():
            out.extend([f"{source} → RICE1（100 张）", "",
                        *direction_table(result, ("Overall",)), ""])
    out.extend(["两条卫星迁移方向中，E1 相对 E0 的 PSNR 和 SSIM 在全部分档均为负。RRSHID → clean624 中，E1 相对 S0 的总体增益主要来自 Thin 和 Moderate，Thick 两项均回落。clean624 → RRSHID 中，两者总体 PSNR 接近。", "",
                "## 特权教师 SFT 干预", "",
                "验证集整图。一遍加载中对同一张图分别用原始 H、零 H 和固定 seed 42 的逐图空间像素置换。置换保留每张 H 的值分布并打破空间对齐。两个教师的 H 与归档冻结融合权重逐张量一致。", "",
                "| Val | 样本数 | 正常 PSNR | 零 H PSNR / Δ | 打乱 H PSNR / Δ |",
                "|---|---:|---:|---:|---:|"])
    for domain, v in payload["sft"].items():
        p, d = v["psnr"], v["delta_psnr"]
        out.append(f"| {domain} | {v['images']} | {p['original']:.4f} | {p['zero']:.4f} / {d['zero']:+.4f} "
                   f"| {p['spatial_shuffle']:.4f} / {d['spatial_shuffle']:+.4f} |")
    out.extend(["", "学习项 γ、β 和总乘法尺度偏移 scale − 1 = γ + 0.02(2H−1)。均值和总体标准差使用全部元素，绝对分位数使用每个通道每张图最多 64 个等距空间位置。", "",
                "| Val | 层 | 变量 | 均值 | Std | abs P50 | abs P95 |",
                "|---|---|---|---:|---:|---:|---:|"])
    for domain, v in payload["sft"].items():
        for layer, variables in v["affine"].items():
            for key, r in variables.items():
                out.append(f"| {domain} | {layer} | {key} | {r['mean']:.5f} | {r['std']:.5f} "
                           f"| {r['abs_p50']:.5f} | {r['abs_p95']:.5f} |")
    out.extend(["", "置零 H 时两域教师均下降约 0.18–0.21 dB，说明教师会使用 H。保留统计分布但去掉空间对齐后的量级较小，RRSHID 的变化接近零。结合 RGB-KD 迁移结果，当前 H 未显示出稳定的跨域增量。干预无法单独区分 RGB 信息的冗余程度和教师利用空间信息的不足。", "",
                "## HazyDet 真实训练集探测", "",
                "只读取 real_world/train 的 400 张原图及 train_real.json，清晰 train/images 只统计目录文件元信息。冻结检测器用 COCO 预训练 YOLO11s，映射 car、truck、bus。整图等比填充至 640，阈值 0.001，NMS IoU 0.70，COCO bbox 按 maxDets 100 评估。权重经过 SHA-256 记录。原环境已安装 torchvision，未找到现成常见检测器权重。Ultralytics 和 pycocotools 使用隔离临时目录加载。", ""])
    h = payload["hazydet"]
    m = h["evaluation"]
    out.extend([f"共 {m['images']} 张、{m['annotations']} 个标注。发现 {len(m['dimension_swaps'])} 张 JPEG 与标注宽高互换，"
                f"其中 {m['dimension_swap_extent_support_images']} 张的框横向延伸超过标注中的宽度。"
                "按 JPEG 实际坐标系还原检测框，单次评估在内存校正宽高，磁盘原图和标注保持原样。", "",
                "| 类别 | AP50 | AP50:95 | Recall@50 | AR50:95 |",
                "|---|---:|---:|---:|---:|"])
    for label, row in [("宏平均", m), *m["per_class"].items()]:
        out.append(f"| {label} | {row['ap50']:.4f} | {row['map50_95']:.4f} "
                   f"| {row['recall50']:.4f} | {row['ar50_95']:.4f} |")
    out.extend(["", f"权重来源为 [官方 YOLO11s COCO 发布资产]({h['checkpoint_url']})。"
                "AP 与 Recall 按 [COCO API](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) 汇总。", "",
                "### GPU 张量直传延迟", "",
                "输入是已驻显存的合成 RGB，原尺寸运行 E1，然后在 GPU 做 640 等比缩放、填充、YOLO 解码和 NMS。输出框留在 GPU。每项预热 30 次、同步墙钟计时 120 次，batch 1。计时从显存输入到显存输出框。合成帧上的候选密度可能低于真实航拍图。", "",
                "| 精度 | 输入尺寸 | RGB 检测 p50 / p95 ms | E1 + 检测 p50 / p95 ms | p95 ≤ 33.33 ms |",
                "|---|---|---:|---:|---|"])
    for precision, items in h["latency"].items():
        for shape, row in items.items():
            base, both = row["detector"], row["dehaze_and_detect"]
            gate = "是" if both["p95_ms"] <= 33.33 else "否"
            out.append(f"| {precision.upper()} | {shape} | {base['p50_ms']:.2f} / {base['p95_ms']:.2f} "
                       f"| {both['p50_ms']:.2f} / {both['p95_ms']:.2f} | {gate} |")
    dry = h.get("compute_probe")
    if dry:
        lo10, hi10 = dry["ten_epoch_minutes"]
        lo15, hi15 = dry["fifteen_epoch_minutes"]
        out.extend(["", "### 清晰航拍检测器预算", "",
                    "总体 AP50 略高于摸底线 0.25，truck AP50 为 0.1031。冻结 COCO 模型可保留为开发域对照。若 Phase 4B 要报告三类稳健的下游增益，先在清晰航拍训练图上适配一个检测器并冻结，可降低弱检测基线对比较的影响。",
                    f"清晰训练图有 {h['clear_train_file_metadata_count']:,} 张。RTX 4090 上以 640、batch {dry['batch']}、"
                    f"FP16 AMP 测得合成前反向 step p50/p95 为 {dry['step_p50_ms']:.1f}/{dry['step_p95_ms']:.1f} ms。"
                    f"按每轮 {dry['steps_per_epoch']} 步和 25%–60% 数据加载、优化器及评估开销估算，"
                    f"10 轮约 {lo10:.1f}–{hi10:.1f} 分钟，15 轮约 {lo15:.1f}–{hi15:.1f} 分钟。"
                    "开销为计划余量，合成计时未执行优化器更新，真实数据 IO 尚待测量。"])
    else:
        out.extend(["", "本轮 AP50 达到预设 0.25，可用冻结 COCO 模型先做 Phase 4B 开发域对照。"])
    out.extend(["", "已暂停等待 Phase 4B 指令。", ""])
    return "\n".join(out)


def main():
    payload = build()
    atomic_json(REPORT.with_suffix(".json"), payload)
    target = REPORT.with_suffix(".md")
    tmp = target.with_suffix(".md.tmp")
    tmp.write_text(markdown(payload))
    tmp.replace(target)


if __name__ == "__main__":
    main()
