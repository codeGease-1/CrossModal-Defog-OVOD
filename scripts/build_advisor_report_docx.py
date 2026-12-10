from __future__ import annotations

import argparse
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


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


def add_table(doc, title, headers, rows, widths, emphasis=()):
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
            run.bold = i == 0 or values[0] in (LABELS[E2], *emphasis)


def text_table(doc, headers, rows, first_column_cm):
    # Tabbed rows align the planning tables without adding to the five data tables.
    for index, (label, detail) in enumerate((headers, *rows)):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(first_column_cm)
        pf.first_line_indent = -Cm(first_column_cm)
        pf.tab_stops.add_tab_stop(Cm(first_column_cm))
        pf.space_after = Pt(3)
        pf.keep_with_next = index < len(rows)
        p.add_run(label).bold = True
        p.add_run("\t" + detail).bold = index == 0


def cell(metric):
    return f"{metric['psnr']:.2f} / {metric['ssim']:.4f}"


def figure(doc, directory, name, caption_text, interpretation):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(directory / f"fig_{name}.png"), width=Cm(15.5))
    shape._inline.docPr.set("descr", caption_text)
    cap = doc.add_paragraph(caption_text, style="Caption")
    cap.paragraph_format.keep_with_next = True
    cap.runs[0].bold = True
    doc.add_paragraph(interpretation)


def build(master_path: Path, figure_dir: Path, destination: Path) -> None:
    data = json.loads(master_path.read_text(encoding="utf-8"))
    sources = {
        "rice": REPORTS / "rice1_zero_tuning_2026-12-04.json",
        "split": Path("configs/rice1_zero_tuning/rice1_split_manifest_seed42.json"),
        "gate1": REPORTS / "gate1_teachers_v2_2026-12-02.json",
        "gate2": REPORTS / "gate2_students_v2_2026-12-02.json",
    }
    rice_record, rice_split, gate1, gate2 = (
        json.loads(sources[key].read_text(encoding="utf-8")) for key in ("rice", "split", "gate1", "gate2")
    )
    tables = data["tables"]
    sate_archive = tables["SateHaze1k"]
    sate, rice = sate_archive["best"], tables["RICE1"]["best"]
    for model, first in rice_record["metrics"]["best"].items():
        assert all(rice[model]["Overall"][key] == first[key] for key in ("psnr", "ssim"))

    counts = rice_split["counts"]
    protocol, efficiency = data["protocol"], data["efficiency"]
    timing = {row["model"]: row for row in efficiency["rows"]}
    compare = efficiency["student_agreement"]
    sample_data = data["figures"]["qualitative_samples"]
    prior = data["prior_weights"]["rows"]
    thin, moderate, thick, natural = prior
    calibration, teacher_counts = gate2["calibration"], gate2["parameter_counts"]
    floor = data["prior_weights"]["weight_floor"]
    ceiling = 1 - 2 * floor
    collapse = gate1["joint_three_prior_fusion"]["weight_mean"]["best"]["Thin"]["DCP"]
    dehazeformer = "DehazeFormer-S"
    e0, e1 = STAGES[1:3]
    student = timing[E2]
    external = timing[dehazeformer]
    external_cost = external["gmacs_256"] / student["gmacs_256"]
    speedups = tuple(external[f"latency_{res}_ms"] / student[f"latency_{res}_ms"] for res in (256, 512))
    teacher_saving = 1 - timing["T_priv_v3"]["gmacs_256"] / external["gmacs_256"]

    def psnr(table, model, tier="Overall"):
        return table[model][tier]["psnr"]

    def gain(table, first, second, tier="Overall"):
        return psnr(table, first, tier) - psnr(table, second, tier)

    def note(text):
        p = doc.add_paragraph(text)
        p.paragraph_format.space_before = Pt(6)

    def labeled(label, text, *, style="Normal"):
        p = doc.add_paragraph(style=style)
        p.add_run(label + "　").bold = True
        p.add_run(text)
        return p

    doc = Document()
    style(doc)
    doc.core_properties.title = "遥感图像去雾研究进展与 ICME 投稿审阅"
    doc.core_properties.subject = "PPHD 的研究演进 封存评测与边缘部署证据"
    doc.core_properties.author = "PPHD 研究项目"
    doc.add_paragraph("遥感图像去雾研究进展与 ICME 投稿审阅", style="Title")
    date = doc.add_paragraph("2026 年 12 月 10 日　导师审阅稿")
    date.paragraph_format.space_after = Pt(13)
    date.runs[0].font.color.rgb = RGBColor.from_string("505050")

    doc.add_heading("1 执行摘要", level=1)
    doc.add_paragraph(
        "星载与无人机遥感需要在有限算力下实时复原图像。本文提出零额外推理开销的物理特权空频蒸馏框架"
        f" PPHD，将三先验融合、特权教师和 Haar 频带监督留在训练端。部署模型 E2 只输入有雾 RGB，"
        f"规模为 {student['parameters'] / 1e6:.2f}M 参数与 {student['gmacs_256']:.2f} GMACs（256×256）。"
    )
    labeled("① 开发对照", f"SateHaze1k 上 E2 达 {psnr(sate, E2):.2f} dB，较同构 S0 "
            f"提高 {gain(sate, E2, S0):.2f} dB。")
    labeled("② 封存验证", f"方法和超参数锁定后引入 RICE1，首次封存评测中 E2 达 {psnr(rice, E2):.2f} dB，"
            f"较 S0 提高 {rice_record['gains_best']['E2_minus_S0']['psnr']:.2f} dB。")
    labeled("③ 同构部署", f"RTX 4090、256×256、Eager FP32 下，E2 与 S0 分别为 "
            f"{student['latency_256_ms']:.2f} 与 {timing[S0]['latency_256_ms']:.2f} ms。"
            "增益来自训练，部署端沿用同一学生前向。")
    labeled("④ 投稿定位", f"E2 的 GMACs 约为 DehazeFormer-S 的 1/{external_cost:.1f}，"
            f"在 256 和 512 两档分别快 {speedups[0]:.1f}× 和 {speedups[1]:.1f}×。"
            f"采用窗口注意力的 DehazeFormer-S 在两套数据上仍分别领先 {gain(sate, dehazeformer, E2):.2f}"
            f" 和 {gain(rice, dehazeformer, E2):.2f} dB，投稿宜聚焦实时边缘部署的精度–延迟帕累托前沿。")

    doc.add_heading("2 研究演进脉络与 PPHD 方法详解", level=1)
    doc.add_heading("2.1 从直接融合到训练期特权蒸馏", level=2)
    doc.add_paragraph(
        "遥感图像中的遮蔽随位置变化。白屋顶、裸土等高反照率地物即使清晰，也可能在局部窗口内缺少足够暗的像素，"
        "使暗通道先验（DCP）把地物本身的亮度当成遮蔽。最初的方案联合暗通道、局部绝对对比度和 RGB 色彩差异，"
        "按位置动态加权得到有效遮蔽图 H，再用它直接辅助复原。"
    )
    doc.add_paragraph(
        "这条路线遇到两个瓶颈。第一，部署时每帧都要计算局部窗口、引导滤波和融合权重，增加实时路径的负担。"
        "如果把尺度较粗的遮蔽估计直接传入细节通路，白屋顶与建筑边缘的估计偏差还可能传到高频纹理。"
        f"第二，早期自由融合试验中，薄雾档 DCP 平均权重升至 {collapse:.3%}，其余两路几乎退出。"
        "此前还观察过遮蔽图集中在高值附近。这表明仅用复原损失训练，融合容易退化成单线索捷径。"
    )
    doc.add_paragraph(
        "因此改用特权信息学习（LUPI）。把 H 交给训练期容量更大的教师，先让教师学会借助遮蔽位置修正雾幕，"
        "再把这种能力蒸馏给只看 RGB 的学生。这样既能利用 H，也把先验计算和教师运算移出了实时前向路径。"
    )

    doc.add_page_break()
    doc.add_heading("2.2 PPHD 的三步训练与部署路径", level=2)
    flow = doc.add_paragraph()
    flow.paragraph_format.space_after = Pt(6)
    tint = node(flow._p.get_or_add_pPr(), "shd", fill="EEF2F5")
    tint.set(qn("w:val"), "clear")
    flow.add_run("训练期特权分支　").bold = True
    flow.add_run("有雾 RGB → 三先验融合 H → Haar 低频调制教师 → 学生低频监督")
    flow.add_run().add_break()
    flow.add_run("训练期真值分支　").bold = True
    flow.add_run("清晰真值 J → Haar 高频子带 → 学生高频保真监督")
    flow.add_run().add_break()
    flow.add_run("推理期纯 RGB 路径　").bold = True
    flow.add_run("有雾 RGB → E2 卷积学生与软重建头 → 去雾图像")

    labeled("第一步　标定并冻结三先验融合",
            "局部绝对对比度与 RGB 色差各自在训练集的中位数处映射为 0.5，使两条线索有可比较的尺度。"
            f"分配权重时，每条线索先保留 {floor:.2f}，再按 Softmax 分配余下的 {1 - 3 * floor:.2f}。"
            f"三权重和为 1，单路最多为 {ceiling:.2f}，任何一路都无法独占 H。融合网在训练集上拟合有雾图与清晰图的"
            f"低通绝对残差，按固定配方校准 {calibration['epochs']} 轮后冻结。"
            "H 可写为协议下的有效遮蔽 1 − t，表示复原所需的遮蔽提示。实际大气雾浓度需另行测量。")
    doc.add_paragraph(
        f"薄雾仍有较多可用纹理，SateHaze1k 的对比度权重均值为 {thin['weights']['contrast']:.2f}。"
        f"厚雾下它降至 {thick['weights']['contrast']:.2f}，颜色差异权重升至 {thick['weights']['color']:.2f}。"
        f"这样可降低只凭高亮屋顶判断雾的风险。RICE1 的 DCP 均值从城市合成雾近 {floor:.2f} 的水平升至 "
        f"{natural['weights']['DCP']:.2f}，显示在自然地貌上可以重新利用暗通道信息。"
    )

    teacher = labeled("第二步　让 H 只直接调制教师低频", "记特权教师为 ")
    teacher.add_run("T").italic = True
    teacher.add_run("priv").font.subscript = True
    teacher.add_run(
            "(I, H)，其中 I 为有雾 RGB。雾幕往往缓慢变化，屋顶边界与道路纹理则在较高频率上更突出。"
            "教师在编码层与瓶颈处用二维 Haar 变换将特征拆为低频 LL 和三个方向细节子带 LH、HL、HH。"
            "LowFrequencySFT 用 H 生成 LL 的空间仿射修正，三路高频子带原样进入逆变换。"
            f"两种教师骨干与调制结构同为 {teacher_counts['T_priv'] / 1e6:.2f}M 参数，RGB 教师使用空提示。"
            f"注入 H 的教师总体 PSNR 在 SateHaze1k、RICE1 分别提高 "
            f"{gain(sate, 'T_priv_v3', 'T_rgb'):.2f} 与 {gain(rice, 'T_priv_v3', 'T_rgb'):.2f} dB。")

    labeled("第三步　在学生输出端分工监督",
            "S0 仅以清晰配对图监督纯 RGB 学生。E0 加入 RGB 教师，测量常规蒸馏收益。"
            "E1 改用特权教师并保持均匀蒸馏，以检验物理特权是否可传递。E2 保留均匀特征蒸馏和基础重建损失，"
            "仅将输出监督按 Haar 频带拆开。低频 LL 向特权教师学习雾幕修正，高频 LH、HL、HH 直接向清晰真值 J 学细节。")
    formula = doc.add_paragraph()
    formula.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for sub, rhs in (("LF", "norm(1 + H)"), ("HF", "norm(1 + (1 − H))")):
        formula.add_run("w").italic = True
        formula.add_run(sub).font.subscript = True
        formula.add_run(f"(H) = {rhs}")
        if sub == "LF":
            formula.add_run("　　　　　")
    doc.add_paragraph(
        "先把 H 对齐到子带网格，再把各权重除以各自的空间均值。遮蔽强处给低频修正更多权重，遮蔽弱处"
        "更强调可辨认边缘，清晰训练样本采用均匀权重。上线后由同构卷积学生及其软重建头独立运行。"
    )

    doc.add_heading("2.3 三项决定保留了什么证据", level=2)
    text_table(doc, ("原方案", "最终选择与依据"), (
        ("自由融合", f"施加 {floor:.2f} 下界并冻结校准，避免单路权重达到 {collapse:.3%} 的退化。"),
        ("清晰自编码教师", f"用零参数 Haar 分解直接监督高频，省去额外预训练 {teacher_counts['T_clean'] / 1e6:.2f}M 参数的"
         "清晰自编码器，让对照集中检验 H 的价值。"),
        ("中间层强加权", "保留均匀特征蒸馏，仅在输出端使用温和的互补权重，降低复制教师浓雾区误差的风险。"),
    ), first_column_cm=3.4)

    doc.add_page_break()
    doc.add_heading("3 双数据集同协议实验与部署效率分析", level=1)
    doc.add_paragraph(
        "SateHaze1k 官方测试集在前序多轮开发中已有暴露，本稿将它用作开发与同协议对照。"
        "RICE1 在方法与超参数完全锁定后引入，"
        f"固定划分为 {counts['train']} 对训练、{counts['val']} 对验证和 {counts['test']} 对测试。"
        f"训练集用于标定和训练，验证集只选检查点，{counts['test']} 对测试封存至 PPHD 各模型训练结束后首次开封，"
        "完成预定的一次性确认评测。表 2 同时汇总后续同协议外部基线，方便直接定位精度差距。"
    )
    doc.add_paragraph(
        f"共同设置为随机种子 {protocol['seed']}、{protocol['epochs']} 轮、{protocol['crop_size']}×"
        f"{protocol['crop_size']} 裁块和 {protocol['optimizer']}。两套数据沿用锁定的模型和超参数，"
        "Best 依据各自验证集总体 PSNR 选出。"
    )
    tiers = ("Thin", "Moderate", "Thick", "Overall")
    sate_widths = (1.56, 1.30, 1.30, 1.30, 1.30)

    def sate_rows(checkpoint):
        return [(LABELS.get(key, key), *(cell(checkpoint[key][tier]) for tier in tiers)) for key in ORDER]

    add_table(doc, "表 1　SateHaze1k Best 主对比与消融　PSNR（dB） / SSIM",
              ("模型", *tiers), sate_rows(sate), sate_widths)
    note(
        f"同构学生总体 PSNR 由 {psnr(sate, S0):.2f}、{psnr(sate, e0):.2f}、{psnr(sate, e1):.2f} 升至 "
        f"{psnr(sate, E2):.2f} dB，常规蒸馏、物理特权和频带分工依次贡献 "
        f"{gain(sate, e0, S0):.2f}、{gain(sate, e1, e0):.2f} 和 {gain(sate, E2, e1):.2f} dB。"
        f"E2 末轮仍以 {psnr(sate_archive['last'], E2):.2f} dB 保持学生组最高总体 PSNR，详见附表 A1。"
        f"FFA-Net 自第 {data['training_anomalies'][0]['epochs'][0]} 轮出现训练不稳定，"
        f"正文采用验证集选出的第 {data['training']['satehaze1k']['FFA-Net']['best_epoch']} 轮 Best 检查点。"
    )
    add_table(doc, "表 2　RICE1 封存集零调参主对比　最佳检查点",
              ("模型", "总体 PSNR（dB）", "总体 SSIM"),
              [(LABELS.get(key, key), f"{psnr(rice, key):.2f}", f"{rice[key]['Overall']['ssim']:.4f}") for key in ORDER],
              (2.16, 2.30, 2.30))
    note(
        f"RICE1 的总体 PSNR 同样严格递增，四级依次为 "
        f"{'、'.join(f'{psnr(rice, key):.2f}' for key in STAGES)} dB。"
        f"E0 虽然提高了 PSNR，SSIM 却由 {rice[S0]['Overall']['ssim']:.4f} 降到 {rice[e0]['Overall']['ssim']:.4f}。"
        f"换用特权教师后 E1 回升至 {rice[e1]['Overall']['ssim']:.4f}，E2 达 {rice[E2]['Overall']['ssim']:.4f}。"
        "这说明像素误差减少未必同步保住结构，结果与遮蔽指导及清晰高频监督改善结构保真相符。"
    )

    doc.add_page_break()
    doc.add_heading("部署开销与遮蔽统计", level=2)
    add_table(doc, "表 3　RTX 4090 统一 Eager FP32 效率与算力对比",
              ("模型", "参数（M）", "GMACs @256", "256×256（ms）", "512×512（ms）"),
              [(LABELS.get(r["model"], r["model"]), f"{r['parameters'] / 1e6:.4f}", f"{r['gmacs_256']:.4f}",
                f"{r['latency_256_ms']:.4f}", f"{r['latency_512_ms']:.4f}") for r in efficiency["rows"]],
              (1.52, 1.04, 1.22, 1.49, 1.49))
    ep = efficiency["protocol"]
    note(
        f"统一测速使用 batch {ep['batch_size']}、{ep['warmup']} 次预热和 {ep['repeats']} 次同步计时，关闭 TF32 "
        "与自动混合精度。"
        f"E2 和 DehazeFormer-S 的参数量同一量级（{student['parameters'] / 1e6:.2f}M 与 "
        f"{external['parameters'] / 1e6:.2f}M），但后者在 256×256 的 GMACs 为 E2 的 "
        f"{external_cost:.1f} 倍，在 512×512 的实测延迟为 {speedups[1]:.1f} 倍。"
        "参数量相近时，每次前向的运算量和实际运行时间仍可能差很多。"
        f"含先验融合的卷积特权教师以少 {teacher_saving:.0%} 的 GMACs 达到 {psnr(sate, 'T_priv_v3'):.2f} dB，"
        f"与 DehazeFormer-S 的 {psnr(sate, dehazeformer):.2f} dB 基本持平。"
    )
    add_table(doc, "表 4　三先验动态融合 H 跨雾浓度与跨地貌统计",
              ("数据与分档", "平均 H", "暗通道", "局部对比度", "RGB 色差"),
              [(f"SateHaze1k {r['group']}" if r["group"] != "RICE1" else "RICE1 自然地貌",
                f"{r['h_mean']:.4f}", *(f"{r['weights'][k]:.4f}" for k in ("DCP", "contrast", "color"))) for r in prior],
              (2.26, 1.05, 1.05, 1.20, 1.20), emphasis=("SateHaze1k Thick", "RICE1 自然地貌"))
    note(
        f"随着合成雾分档加重，平均 H 从 {thin['h_mean']:.2f} 上升至 {thick['h_mean']:.2f}，"
        f"色差权重从 {thin['weights']['color']:.2f} 升至 {thick['weights']['color']:.2f}。"
        f"自然云数据上平均 H 为 {natural['h_mean']:.2f}，局部对比度仍是占比最高的线索，"
        f"暗通道均值则提高至 {natural['weights']['DCP']:.2f}。这些是按数据域和雾档汇总的统计，"
        "反映固定校准配方可在两种数据域形成不同的融合权重。"
    )

    doc.add_page_break()
    doc.add_heading("4 五张核心可视化图表解读", level=1)
    figure(doc, figure_dir, "prior_weights", "图 1　三先验融合权重与有效遮蔽",
           f"左侧三档的 H 均值从 {thin['h_mean']:.2f} 经 {moderate['h_mean']:.2f} 升至 {thick['h_mean']:.2f}。"
           f"看青色与橙色柱的交替，厚雾组色差超过局部对比度，暗通道在城市组一直贴近 {floor:.2f} 的保底线。"
           f"右侧自然云组以独立菱形表示，暗通道均值升至 {natural['weights']['DCP']:.2f}，显示权重在数据域变化后发生重分配。")
    figure(doc, figure_dir, "ablation_ladder", "图 2　四级同构学生与两类教师参考",
           f"两张阶梯图都从纯 RGB S0 出发，E2 分别净增 {gain(sate, E2, S0):.2f} 和 {gain(rice, E2, S0):.2f} dB。"
           "最大的第一步来自常规 RGB 蒸馏，后两步用于验证 H 指导和频带分工是否继续有效。"
           "虚线给出两种教师的同口径参考，学生曲线说明改善在固定部署架构上取得。")

    doc.add_page_break()
    figure(doc, figure_dir, "efficiency_tradeoff", "图 3　SateHaze1k 精度与 Eager FP32 延迟",
           f"红色箭头表示同构学生在近似相同的推理时间上提高 {gain(sate, E2, S0):.2f} dB。"
           f"图中用共同的 {compare['mean_256_ms']:.4f} ms 对齐横坐标，表 3 保留分别实测的两个数字。"
           f"沿淡灰帕累托前沿向右，DehazeFormer-S 再增 {gain(sate, dehazeformer, E2):.2f} dB，"
           f"在此尺寸的延迟约为 E2 的 {speedups[0]:.1f} 倍。")
    rice_samples = sample_data["rice1_qualitative_samples"]
    rice_cases = "、".join(f"{r['name']}（{r['e2_minus_s0_psnr_db']:+.2f} dB）" for r in rice_samples)
    figure(doc, figure_dir, "qualitative_rice1", "图 4　RICE1 农田和厚云山地",
           f"两图为 {rice_cases}，括号内是 E2 较 S0 的整图 PSNR 增益。"
           "看 4× 误差图的农田边界和山脊，S0 与 GridDehazeNet 的较亮区域在 E2 中更多转为深蓝，表示与真值的差距缩小。"
           "两例中 DehazeFormer-S 的整图 PSNR 与 SSIM 均更高。色条为原始误差，0.25 以上饱和。")

    doc.add_page_break()
    sate_examples = sample_data["satehaze1k_qualitative_samples"]
    mid_case, thick_case = sate_examples
    figure(doc, figure_dir, "qualitative_satehaze1k", "图 5　SateHaze1k 中雾与厚雾局部对照",
           f"{mid_case['subset']}/{mid_case['name']} 的屋顶区域中，S0 热图的黄红斑块在 E2 中明显减弱，"
           f"整图 PSNR 从 {mid_case['metrics']['S0']['psnr']:.2f} 升至 {mid_case['metrics']['E2']['psnr']:.2f} dB。"
           f"厚雾样本 {thick_case['subset']}/{thick_case['name']} 中，GridDehazeNet 和 S0 的道路与植被误差仍较亮，"
           f"E2 的深蓝区域更多，整图比 S0 提高 {thick_case['e2_minus_s0_psnr_db']:.2f} dB。"
           "统一裁块和色阶下，热图亮处表示残雾、偏色或细节偏差。")

    doc.add_heading("5 局限 投稿写作大纲与导师决策", level=1)
    doc.add_heading("客观局限", level=2)
    doc.add_paragraph(
        "纯卷积学生在大面积均匀薄云中可借用的远距离结构线索较少。DehazeFormer-S 使用分层移位窗口注意力，"
        f"在 SateHaze1k Thin 档领先 E2 {gain(sate, dehazeformer, E2, 'Thin'):.2f} dB，"
        "这与跨区域建模可能有利于低纹理场景的判断一致。当前数据用于比较整套模型，机制仍需单独验证。"
        f"E2 相对 E1 在 Moderate 为 {gain(sate, E2, e1, 'Moderate'):+.2f} dB，"
        f"在 Thick 为 {gain(sate, E2, e1, 'Thick'):+.2f} dB。"
        "下一步可在相同延迟预算下测试超轻量卷积与稀疏跨窗口建模的混合架构。"
    )
    doc.add_paragraph(
        "SateHaze1k 的多轮开发暴露影响独立性，适合用于分档诊断。RICE1 的独立证据来自方法锁定后首次封存评测，"
        "后续外部基线与定性选图用于解释。单种子结果仍需复核训练波动。"
    )
    doc.add_heading("ICME 六页论文草案", level=2)
    labeled("拟题", "PPHD: Physics-Privileged Spatial–Frequency Distillation for Real-Time Remote Sensing Dehazing")
    for i, contribution in enumerate((
        "Calibrate a bounded three-prior haze cue and freeze the fusion to prevent single-prior collapse.",
        "Inject the haze cue exclusively into a Haar teacher’s low-frequency bands, and supervise student details with clean targets.",
        f"Deploy one RGB-only CNN and improve matched-backbone PSNR by {gain(sate, E2, S0):.2f} / "
        f"{gain(rice, E2, S0):.2f} dB on the development and locked holdout benchmarks.",
    ), 1):
        labeled(f"Contribution {i}", contribution)

    doc.add_page_break()
    doc.add_heading("六页篇幅分配与审阅问题", level=2)
    text_table(doc, ("页次", "内容安排"), (
        ("第 1 页", "问题与相关工作。界定遥感边缘场景、运行约束和贡献。"),
        ("第 2 页", "方法上半。三先验标定、下界约束和训练／推理路径。"),
        ("第 3 页", "方法下半。Haar 低频教师、空频监督和四级同构消融。"),
        ("第 4 页", "实验协议与主结果。交代开发集、RICE1 封存设置和效率。"),
        ("第 5 页", "分析与图示。放分档消融、权重变化与定性残差示例。"),
        ("第 6 页", "局限、结论与参考文献。落回精度–延迟主张。"),
    ), first_column_cm=2.0)
    doc.add_heading("请导师拍板", level=2)
    for i, question in enumerate((
        "以三先验防坍缩融合 H → Haar 低频特权教师 → 输出空频互补蒸馏为主线，并舍弃 T_clean，这一叙事是否稳妥？",
        f"在 DehazeFormer-S 总体 PSNR 领先的前提下，是否以零额外推理开销、约 1/{external_cost:.1f} 算力和"
        "实时部署帕累托前沿作为核心投稿定位？",
        "动笔前是否补做三随机种子均值±标准差，或追加真实无参考遥感雾图定性展示？",
    ), 1):
        labeled(f"{i}.", question)

    doc.add_heading("附录 SateHaze1k 末轮检查点与文件溯源", level=2)
    add_table(doc, "附表 A1　SateHaze1k Last 全量对比　PSNR（dB） / SSIM",
              ("模型", *tiers), sate_rows(sate_archive["last"]), sate_widths)
    note("路径均相对于本地 v2 仓库。")
    for name, path in (
        ("主对比、统一计时、融合统计及选图指标", master_path),
        ("RICE1 首次封存评测与划分", sources["rice"]),
        ("RICE1 划分清单", sources["split"]),
        ("早期自由融合坍缩", sources["gate1"]),
        ("校准轮次、教师参数和历史消融", sources["gate2"]),
    ):
        labeled(name, path.as_posix(), style="Caption")
    doc.add_paragraph(
        "RICE1 的首次开封时间线以零调参实验档案为准。主表覆盖首次 PPHD 数据与后续同协议对照，"
        "图 4、图 5 的逐图数值来自主表图件清单与对应 per_image_metrics.json。"
    )

    assert len(doc.tables) == 5 and len(doc.inline_shapes) == 5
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
