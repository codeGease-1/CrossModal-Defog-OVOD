from __future__ import annotations

import argparse
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


REPORTS = Path("reports")
MASTER = REPORTS / "icme_master_tables_2026-12-05.json"
ORDER = (
    "AOD-Net", "GridDehazeNet", "FFA-Net", "DehazeFormer-S", "T_rgb", "T_priv_v3",
    "S0_baseline", "E0_rgb_distill_ctrl", "E1_priv_uniform", "E2_priv_freq_H",
)
LABELS = {
    "T_rgb": "RGB 教师",
    "T_priv_v3": "特权教师",
    "S0_baseline": "Baseline (S0)",
    "E0_rgb_distill_ctrl": "RGB-KD (E0)",
    "E1_priv_uniform": "Priv-KD (E1)",
    "E2_priv_freq_H": "Ours (E2)",
}
E2 = "E2_priv_freq_H"
S0 = "S0_baseline"
STAGES = (S0, "E0_rgb_distill_ctrl", "E1_priv_uniform", E2)


def node(parent, tag, **attrs):
    child = OxmlElement(f"w:{tag}")
    for name, value in attrs.items():
        child.set(qn(f"w:{name}"), str(value))
    parent.append(child)
    return child


def style(doc):
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.left_margin = section.right_margin = Inches(0.71)
    section.top_margin, section.bottom_margin = Inches(0.60), Inches(0.63)
    section.footer_distance = Inches(0.32)

    for name, size, cjk in (
        ("Normal", 11, "宋体"), ("Title", 25, "微软雅黑"),
        ("Heading 1", 16, "微软雅黑"), ("Heading 2", 12, "微软雅黑"),
        ("Caption", 10, "宋体"), ("Footer", 9, "宋体"),
    ):
        entry = doc.styles[name]
        entry.font.name = "Times New Roman"
        entry.font.size = Pt(size)
        entry.font.color.rgb = RGBColor(0, 0, 0)
        rpr = entry.element.get_or_add_rPr()
        rpr.rFonts.set(qn("w:eastAsia"), cjk)
        for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            rpr.rFonts.attrib.pop(qn(f"w:{attr}"), None)
        for child_tag in ("pBdr", "shd"):
            ppr = entry.element.get_or_add_pPr()
            child = ppr.find(qn(f"w:{child_tag}"))
            if child is not None:
                ppr.remove(child)
        pf = entry.paragraph_format
        pf.space_before = Pt(12 if name == "Heading 1" else 6 if name == "Heading 2" else 0)
        pf.space_after = Pt(5 if name in ("Normal", "Heading 1", "Heading 2", "Caption") else 9)
        pf.line_spacing = 1.19
        if name in ("Title", "Heading 1", "Heading 2"):
            entry.font.bold = True
            pf.keep_with_next = True
        elif name == "Caption":
            entry.font.bold = False
            entry.font.italic = False

    foot = section.footer.paragraphs[0]
    foot.style = doc.styles["Footer"]
    foot.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    foot.paragraph_format.space_after = Pt(0)
    node(foot._p, "fldSimple", instr="PAGE")
    node(doc.settings.element, "doNotAutoCompressPictures")


def add_table(doc, title, headers, rows, widths):
    caption = doc.add_paragraph(title, style="Caption")
    caption.paragraph_format.space_before = Pt(6)
    caption.paragraph_format.keep_with_next = True
    caption.runs[0].bold = True
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for col, width in zip(table.columns, widths, strict=True):
        col.width = Inches(width)
    pr = table._tbl.tblPr
    borders = node(pr, "tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if edge in ("top", "bottom"):
            node(borders, edge, val="single", sz=8, color="222222")
        else:
            node(borders, edge, val="nil")
    margins = node(pr, "tblCellMar")
    for edge in ("top", "bottom", "left", "right"):
        node(margins, edge, w=29 if edge in ("top", "bottom") else 70, type="dxa")

    for i, values in enumerate([headers, *rows]):
        trpr = table.rows[i]._tr.get_or_add_trPr()
        node(trpr, "cantSplit")
        if i == 0:
            node(trpr, "tblHeader")
        for j, value in enumerate(values):
            cell = table.cell(i, j)
            cell.width = Inches(widths[j])
            if i == 0:
                cb = node(cell._tc.get_or_add_tcPr(), "tcBorders")
                node(cb, "bottom", val="single", sz=5, color="222222")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.keep_with_next = i < len(rows)
            run = p.add_run(str(value))
            run.font.size = Pt(9.5)
            run.bold = (i == 0 or values[0] == LABELS[E2])


def cell(metric):
    return f"{metric['psnr']:.2f} / {metric['ssim']:.4f}"


def figure(doc, directory, name, width, caption_text, interpretation):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(directory / f"fig_{name}.png"), width=Inches(width))
    shape._inline.docPr.set("descr", caption_text)
    cap = doc.add_paragraph(caption_text, style="Caption")
    cap.paragraph_format.keep_with_next = True
    cap.runs[0].bold = True
    doc.add_paragraph(interpretation)


def build(master_path: Path, figure_dir: Path, destination: Path) -> None:
    data = json.loads(master_path.read_text(encoding="utf-8"))
    tables = data["tables"]
    sate, rice = (tables[key]["best"] for key in ("SateHaze1k", "RICE1"))
    protocol, efficiency = data["protocol"], data["efficiency"]
    timing = {row["model"]: row for row in efficiency["rows"]}
    comparison = efficiency["student_agreement"]
    sample_data = data["figures"]["qualitative_samples"]

    def psnr(table, model, tier="Overall"):
        return table[model][tier]["psnr"]

    def gain(table, tier="Overall"):
        return psnr(table, E2, tier) - psnr(table, S0, tier)

    doc = Document()
    style(doc)
    doc.core_properties.title = "遥感图像去雾研究进展与 ICME 投稿审阅"
    doc.core_properties.subject = "同协议对比和纯 RGB 学生的部署证据"
    doc.core_properties.author = "PPHD 研究项目"
    doc.add_paragraph("遥感图像去雾研究进展与 ICME 投稿审阅", style="Title")
    date = doc.add_paragraph("2026 年 12 月 10 日　·　导师审阅稿")
    date.paragraph_format.space_after = Pt(17)
    date.runs[0].font.color.rgb = RGBColor.from_string("505050")

    doc.add_heading("1 执行摘要", level=1)
    doc.add_paragraph(
        f"建议将 E2 作为论文主模型，围绕训练期特权指导改善轻量纯 RGB 去雾展开。"
        f"以验证集选出的检查点为准，E2 在 SateHaze1k 达到 {cell(sate[E2]['Overall'])}，"
        f"较同构 S0 提升 {gain(sate):.2f} dB。在 RICE1 达到 {cell(rice[E2]['Overall'])}，"
        f"提升 {gain(rice):.2f} dB。数值依次为 PSNR（dB）与 SSIM。"
    )
    doc.add_paragraph(
        f"E2 部署只输入有雾 RGB。与 S0 同为 {timing[E2]['parameters']:,} 个参数，"
        f"RTX 4090 上 256×256 的 Eager FP32 延迟分别为 "
        f"{timing[E2]['latency_256_ms']:.4f} 和 {timing[S0]['latency_256_ms']:.4f} ms。"
        f"DehazeFormer-S 的总体 PSNR 在两套数据上均更高，分别领先 E2 "
        f"{psnr(sate, 'DehazeFormer-S') - psnr(sate, E2):.2f} 和 "
        f"{psnr(rice, 'DehazeFormer-S') - psnr(rice, E2):.2f} dB。投稿主张宜聚焦准确率与延迟的取舍。"
    )

    doc.add_heading("2 方法设计与演进决策", level=1)
    doc.add_heading("三线索融合与训练期特权教师", level=2)
    doc.add_paragraph(
        "从有雾 RGB 提取暗通道、局部绝对对比度和 RGB 颜色差异，在训练集标定后融合为有效遮蔽 H（H = 1 − t）。"
        "RGB 颜色差异采用通道差异线索。H 描述本协议下的遮蔽程度，大气雾浓度需要独立实测。"
        "标定后的融合模块冻结，并为特权教师和学生训练提供指导。清晰图仅用于训练监督和离线评价。"
    )
    doc.add_heading("同构学生消融与最终选择", level=2)
    doc.add_paragraph(
        "S0 为纯 RGB 基线。E0 引入 RGB 教师蒸馏，E1 改用特权教师并采用均匀权重。"
        "E2 进一步按频带拆分输出监督，以特权教师指导低频，以清晰真值监督高频。"
        "这四条支路的学生架构一致，部署时只运行学生前向。"
    )
    stage_gains = []
    for table in (sate, rice):
        stage_gains.append("、".join(
            f"{psnr(table, curr) - psnr(table, prev):+.2f}"
            for prev, curr in zip(STAGES, STAGES[1:])
        ))
    doc.add_paragraph(
        f"沿 S0 → E0 → E1 → E2，SateHaze1k 的总体 PSNR 依次增加 "
        f"{stage_gains[0]} dB，RICE1 对应增加 {stage_gains[1]} dB。"
    )

    doc.add_page_break()
    doc.add_heading("3 双数据集同协议对比与效率表", level=1)
    doc.add_paragraph(
        f"统一对比采用 seed {protocol['seed']}、{protocol['epochs']} 轮训练和 "
        f"{protocol['crop_size']}×{protocol['crop_size']} 裁块，优化器为 {protocol['optimizer']}，"
        f"学习率为 {protocol['learning_rate']:.0e}。最佳检查点按验证集总体 PSNR 选取。"
        "SateHaze1k 官方测试集及 RICE1 测试集在前序实验中均已使用，以下为同协议对比。"
    )
    tiers = ("Thin", "Moderate", "Thick", "Overall")
    for number, tag, caption in ((1, "best", "最佳检查点"), (2, "last", "末轮检查点")):
        each = tables["SateHaze1k"][tag]
        add_table(doc, f"表 {number}　SateHaze1k {caption}　PSNR（dB） / SSIM",
                  ("模型", *tiers), [(LABELS.get(key, key), *[cell(each[key][tier]) for tier in tiers])
                                     for key in ORDER], (1.56, 1.30, 1.30, 1.30, 1.30))
    anomaly = data["training_anomalies"][0]
    ffa = tables["SateHaze1k"]
    note = doc.add_paragraph(
        f"FFA-Net 训练自第 {anomaly['epochs'][0]} 轮出现不稳定。其最佳与末轮测试总体 PSNR 为 "
        f"{psnr(ffa['best'], 'FFA-Net'):.2f} 与 {psnr(ffa['last'], 'FFA-Net'):.2f} dB。"
        "两类检查点一并保留，以呈现训练稳定性。"
    )
    note.paragraph_format.space_before = Pt(5)

    doc.add_page_break()
    doc.add_heading("RICE1 对比与部署效率", level=2)
    add_table(
        doc, "表 3　RICE1 总体指标　PSNR（dB） / SSIM", ("模型", "最佳检查点", "末轮检查点"),
        [(LABELS.get(key, key), cell(rice[key]["Overall"]), cell(tables["RICE1"]["last"][key]["Overall"]))
         for key in ORDER], (2.16, 2.30, 2.30),
    )
    note = doc.add_paragraph(
        "RICE1 沿用既定配置和验证集选档，并使用该数据集训练集训练模型。"
        "这组结果衡量在自然云数据上的协议复现。"
    )
    note.paragraph_format.space_before = Pt(5)
    add_table(
        doc, "表 4　RTX 4090 统一 Eager FP32 效率",
        ("模型", "参数（M）", "GMACs @256", "256×256（ms）", "512×512（ms）"),
        [(LABELS.get(r["model"], r["model"]), f"{r['parameters'] / 1e6:.4f}", f"{r['gmacs_256']:.4f}",
          f"{r['latency_256_ms']:.4f}", f"{r['latency_512_ms']:.4f}") for r in efficiency["rows"]],
        (1.52, 1.04, 1.22, 1.49, 1.49),
    )
    ep = efficiency["protocol"]
    note = doc.add_paragraph(
        f"计时使用 batch {ep['batch_size']}，关闭 TF32 和自动混合精度。每个尺寸预热 "
        f"{ep['warmup']} 次，测量 {ep['repeats']} 次，每次前向后同步 CUDA。"
        "特权教师包含融合与复原两段前向。"
        f"E2 的 TorchScript 独立结果为 {timing[E2]['torchscript_256_ms']:.4f} 与 "
        f"{timing[E2]['torchscript_512_ms']:.4f} ms，分别对应 256×256 和 512×512。"
    )
    note.paragraph_format.space_before = Pt(5)
    doc.add_paragraph(
        f"数值来源为 {master_path.name} 中的 tables、efficiency 和 prior_weights。"
        "定性逐图指标与红框坐标来自素材包的 per_image_metrics.json，随论文图的样本清单一并归档。"
    )

    doc.add_page_break()
    doc.add_heading("4 五张精修可视化解读", level=1)
    prior = data["prior_weights"]["rows"]
    sequence = "、".join(f"{row['h_mean']:.2f}" for row in prior[:3])
    figure(doc, figure_dir, "prior_weights", 5.70, "图 1　三先验融合权重与有效遮蔽",
           f"SateHaze1k 的 Thin、Moderate、Thick 三档 H 均值依次为 {sequence}，并伴随"
           f"局部对比度权重下降。RICE1 的 H 均值为 {prior[3]['h_mean']:.2f}，图中以独立菱形表示。")
    figure(doc, figure_dir, "ablation_ladder", 6.75, "图 2　学生消融及教师参考",
           f"最佳检查点上，E2 较 S0 在两套数据上分别增加 {gain(sate):.2f} 和 {gain(rice):.2f} dB。"
           f"SateHaze1k 的 E2 相对 E1 在 Moderate 提升 "
           f"{psnr(sate, E2, 'Moderate') - psnr(sate, STAGES[2], 'Moderate'):.2f} dB，"
           f"在 Thick 回落 {psnr(sate, STAGES[2], 'Thick') - psnr(sate, E2, 'Thick'):.2f} dB，"
           "仍需保留分档结果。")

    doc.add_page_break()
    figure(doc, figure_dir, "efficiency_tradeoff", 5.63, "图 3　SateHaze1k 准确率与 Eager FP32 延迟",
           f"两个同构学生在图中共享 {comparison['mean_256_ms']:.4f} ms 的平均横坐标。"
           f"实测 E2 相对 S0 的延迟差为 {comparison['e2_minus_s0_256_pct']:+.2f}%，"
           "图中竖向箭头表示统一测速条件下的同构学生对比。")
    rice_samples = sample_data["rice1_qualitative_samples"]
    rice_results = "、".join(f"{row['name']}（{row['e2_minus_s0_psnr_db']:+.2f} dB）" for row in rice_samples)
    figure(doc, figure_dir, "qualitative_rice1", 6.76, "图 4　RICE1 几何农田与厚云山地",
           f"入选 {rice_results}，括号内为 E2 较 S0 的逐图 PSNR 增益。"
           "两例中 DehazeFormer-S 的整图 PSNR 均更高。各复原模型的热图采用相同的局部区域和统一色阶，"
           "显示逐像素 RGB 平均绝对误差乘以 4 后的结果。色条刻度以放大前的误差为单位，超过 0.25 的值饱和。")

    doc.add_page_break()
    sate_samples = sample_data["satehaze1k_qualitative_samples"]
    moderate, thick = sate_samples
    m = thick["metrics"]
    figure(doc, figure_dir, "qualitative_satehaze1k", 6.76, "图 5　SateHaze1k 中雾和厚雾局部对照",
           f"保留 {moderate['subset']}/{moderate['name']}（E2 较 S0 增加 "
           f"{moderate['e2_minus_s0_psnr_db']:.2f} dB）。厚雾例选用 {thick['subset']}/{thick['name']}。"
           f"其 PSNR 为 E2 {m['E2']['psnr']:.2f}、DehazeFormer-S {m['DehazeFormer-S']['psnr']:.2f}、"
           f"E0 {m['E0']['psnr']:.2f}、GridDehazeNet {m['GridDehazeNet']['psnr']:.2f}、"
           f"S0 {m['S0']['psnr']:.2f} dB。E2 较 S0 增加 {thick['e2_minus_s0_psnr_db']:.2f} dB。"
           f"SSIM 为 E2 {m['E2']['ssim']:.4f}、E0 {m['E0']['ssim']:.4f}。")
    doc.add_heading("5 局限定位 ICME 论文大纲与提请导师拍板事项", level=1)
    doc.add_paragraph(
        "局限。已有测试集曾用于前序实验，SateHaze1k 展示样本按逐图 PSNR 筛选，量化结论以完整测试集为准。"
        "厚雾分档的 E2 相对 E1 有回落。当前材料支持同协议对比和部署取舍，独立确认需要新增冻结样本。"
    )
    doc.add_paragraph(
        "论文大纲。引言说明遥感去雾的部署约束，方法交代三线索融合和训练期特权蒸馏，"
        "实验按双数据集比较、分档消融、部署效率和定性案例展开，讨论说明 H 的物理解释边界与厚雾局限。"
    )
    doc.add_heading("请导师拍板", level=2)
    for index, question in enumerate((
        "是否以 E2 相对同构 S0 的准确率与延迟取舍作为论文主结论？",
        "正文是否同时保留 Thick 分档回落和 RICE1 中外部基线领先的案例？",
        "是否把独立场景的冻结验证列为投稿前补充实验？",
    ), 1):
        doc.add_paragraph(f"{index}. {question}")
    assert len(doc.tables) == 4 and len(doc.inline_shapes) == 5
    destination.parent.mkdir(parents=True, exist_ok=True)
    doc.save(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", type=Path, default=MASTER)
    parser.add_argument("--figures", type=Path, default=REPORTS / "paper_figures")
    parser.add_argument("--output", type=Path, default=REPORTS / "ICME_Advisor_Review_Report.docx")
    args = parser.parse_args()
    build(args.master, args.figures, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
