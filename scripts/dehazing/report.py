import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import *
def main(cfg):
    out=Path(cfg["output"]);ev=out/"evaluation";summary=read(ev/"summary.json");cost=read(ev/"full_inference_cost.json")
    report=["# 去雾网络开发实验（2026-11-10）","","本轮是单种子开发实验，不是新确认或真实遥感泛化证明。",
    "整份 RSHaze+ 官方训练集作为一个保守来源组，仅用于训练；官方测试图像未评分。独立程序化原景用于跨域开发检查。缺少原始大图—裁块映射，不能进行可信的真实图像随机文件划分。","","## 方法",
    "紧凑残差编码器—解码器；有雾 RGB 直接重建清晰 RGB。新增引导版本在输入拼接预测遮蔽图；首次权重对齐，新增输入权重为零。四个恢复网络训练样本流、损失、更新次数相同。第二轮使用50%真实配对、25%新合成、25%清晰恒等样本；best按两雾条件平均PSNR减20倍清晰MAE选择。额外训练步数、学习率和选择规则均同时改变，不能单独归因于某一项。",
    "三先验仍为暗通道、局部绝对对比度、RGB 颜色差异；单独训练新的受限联合校正器。固定与动态引导共用同一套冻结校正候选，固定权重仅用训练数据拟合。",
    "RGB 遮蔽对照获得相同生成样本和更新机会，但没有完全同构的候选辅助损失；不能据此宣称完全公平的机制归因。引导估计器的额外监督、参数和训练成本均另行报告。",
    "推理只读取有雾 RGB。清晰图、生成 t/A 只用于训练。RSHaze G 原始 trans/air PNG 未经资格核验，不用作 H 真值。H=1-t 仅指本轮明确生成协议下的有效遮蔽。",
    "训练混合真实配对与明确成像协议下的合成雾；开发同时记录线性域加雾、显示域混合及清晰输入。训练 RGB 缓存缩放至 256，随机配对 128 裁块；所有后续裁块及雾版本留在其原来源组。","","## 程序化开发结果",
    "|方法|线性域加雾 PSNR|SSIM|显示域加雾 PSNR|SSIM|清晰输入 MAE|","|---|---:|---:|---:|---:|---:|"]
    for mode,v in summary.items():
        report.append(f"|{mode}|{v['linear_srgb']['psnr']:.3f}|{v['linear_srgb']['ssim']:.5f}|{v['display_rgb']['psnr']:.3f}|{v['display_rgb']['ssim']:.5f}|{v['clear']['mae']:.6f}|")
    report+=["","上表来自已用于检查点选择的人工开发场景，不能当作未使用测试。完整逐样本记录在 evaluation/per_case.csv。真实图片示例为训练拟合，单独标注 TRAINING_FIT，不代表验证效果。","","## 完整成本",
    "|方法|全部网络参数|尺寸|执行|完整驻留输入 p50 ms|p95 ms|","|---|---:|---:|---|---:|---:|"]
    for r in cost:
        report.append(f"|{r['mode']}|{r['all_network_parameters']}|{r['size']}|{r['precision']}/{r['layout']}|{r['resident_input_full_pipeline_wall_p50_ms']:.3f}|{r['p95_ms']:.3f}|")
    report+=["","成本含先验、标定、内容特征、冻结遮蔽网络和全部恢复网络；驻留输入计时与 PNG 字节解码到编码另报，均非整机/网络IO总耗时。AMP/BF16是近似执行，所有开发图与 FP32 的质量差异另存 execution_quality.json，不宣称数值等价。",
    "显存记录为 PyTorch allocated，非整卡占用。模型均驻留显存，按批量1测量。训练使用BF16和channels_last；冻结遮蔽网络及先验FP32。默认推理依据第一轮实测在小于512x512时用FP32连续布局，在512x512及以上用BF16/channels_last；可强制FP32。未知尺寸性能不保证最优。",
    "","## 保存与复现",
    f"云端工作树：{ROOT}。本轮输出：{out}。配置：configs/dehazing_20261110.json。",
    "运行 python scripts/dehazing/run.py --config configs/dehazing_20261110.json。已完成阶段跳过；最新检查点保留优化器、学习率状态和随机状态，源码/配置改变须新建实验目录。",
    "单图推理：python scripts/dehazing/predict.py --weights <models/模式/best.pth> --image <有雾RGB.png> --output <新的输出.png> --device cuda。权重内含所需遮蔽网络与标定。可选 --device cpu --fp32。",
    "权重、缓存、图片和恢复状态留在云盘，不进入Git。源码、协议、数据清单、完整成功/失败指标及报告应按精确清单交付，不推送。",
    "","## 限制与后续",
    "一轮单种子、有限更新、小型网络，尚未达到公开强模型的完整训练预算。先比较使用遮蔽图是否在两个开发条件下改善恢复且不明显损伤清晰输入；若未改善则如实保留。",
    "真实原景映射缺失、自然雾域偏移和旧权重缺失均未靠随机划分或真值推理掩盖。下一轮应优先取得原景分组依据和独立真实开发来源，再决定扩大训练；本轮不主张网络结构创新。"]
    text="\n".join(report)+"\n";(out/"report.md").write_text(text,encoding="utf-8")
    target=ROOT/"docs/dehazing_development_20261110.md"
    if not target.exists():target.write_text(text,encoding="utf-8")
    write(out/"delivery_manifest.json",{"source_sha256":sources(),"protocol":digest(out/"protocol.json"),
        "models":{mode:read(out/"models"/mode/"COMPLETE.json") for mode in ["rgb","rgb_h","fixed_h","dynamic_h"]},
        "evidence_sha256":{str(p.relative_to(out)):digest(p) for p in ev.iterdir() if p.suffix in [".json",".csv"]},
        "excluded":["weights","cache","PNG images","machine connection helpers"],"weights_stay_on_cloud":True})
    print(text,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(read(a.config))
