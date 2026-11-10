"""Final evidence export. Does not mutate any frozen training source or result."""
import csv,json,sys,time,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch,numpy as np
from scripts.dehazing_inside.experiment import *
def main(cfg):
    out=Path(cfg["output"])
    for _ in range(1440):
        if (out/"review/COMPLETE.json").exists():break
        if (out/"status.json").exists() and read(out/"status.json")["status"]=="failed":raise RuntimeError(read(out/"status.json"))
        time.sleep(5)
    else:raise TimeoutError()
    p=read(out/"protocol.json");assert p["sources"]==hashes();seed_all(42)
    review=out/"review";results=read(review/"results.json");diag=read(out/"diagnosis/summary.json")
    if "prior_seed42" in results:
        m=load_model(load_own(out/"models/prior_seed42/best.pth"));dev=data(cfg,"development");rows=[]
        with torch.inference_mode():
            for start in range(0,len(dev.meta),4):
                ids=list(range(start,min(start+4,len(dev.meta))));x,y=dev.full(ids);h=m.cue(x)
                for kind,cue in [("actual",h),("constant",h.mean((2,3),keepdim=True).expand_as(h)),("shifted",torch.roll(h,(256,256),(-2,-1)))]:
                    z=m(x,override=cue).float().clamp(0,1);ps,ss,ma=metric_rows(z,y)
                    for j,i in enumerate(ids):
                        meta=dev.meta[i];rows.append(dict(id=meta["id"],subset=meta["subset"],group_id=meta["group_id"],cue=kind,psnr=float(ps[j]),ssim=float(ss[j]),mae=float(ma[j])))
        csv_write(review/"internal_cue_ablation.csv",rows)
        write(review/"internal_cue_ablation.json",{k:aggregate([r for r in rows if r["cue"]==k]) for k in ["actual","constant","shifted"]})
        # Test public CLI on a fixed, already used development image; no test access.
        for device in ["cuda","cpu"]:
            subprocess.run([sys.executable,"scripts/dehazing_inside_tools/predict.py","--weights",str(out/"models/prior_seed42/best.pth"),
                "--image",str(review/"io_input.png"),"--output",str(review/("CLI_"+device+".png")),"--device",device],cwd=ROOT,check=True)
    gates=read(out/"pilot_acceptance.json") if (out/"pilot_acceptance.json").exists() else None
    lines=["# 去雾网络内部使用遮蔽图：开发实验结果","",
        "路线保持：暗通道、局部绝对对比度、RGB颜色差异 → 校正 → 动态加权 → H → 去雾网络。H是协议下有效遮蔽，不是实测雾浓度。本轮没有重新训练前三步。",
        "","## 先查H还有没有提示作用",
        "在983开发配对上，将图像分为16×16统计格。对每张图计算H与原始有雾误差、RGB基线剩余误差的相关，再按清晰内容组/子集汇总。没有把目标误差或真实t/A送入推理。",
        "","|子集|H与原始误差相关|H与剩余误差相关|高H四分位剩余MSE/全图MSE|","|---|---:|---:|---:|"]
    for sub,v in diag["subsets"].items():lines.append(f"|{sub}|{v['raw_error_correlation']:.4f}|{v['remaining_error_correlation']:.4f}|{v['high_H_remaining_mse']/v['all_remaining_mse']:.3f}|")
    lines+=["","三个子集仍存在正向空间关联，因此按预先登记条件进入小预算接入实验。这不是H真值准确性、因果或置信度证明；雾重也不等于基线剩余误差一定大。",
        "上轮成品修正模块的H替换诊断（均匀/平移）完整保存。分布外替换只能说明模型对该输入的敏感性，不能单独证明先验不可替代。",
        "","## 这次怎样使用H",
        "从同一个已训练RGB权重出发，继续训练主体；在最后一级内部恢复特征上添加568参数模块，以1+0.1*tanh调整乘以特征。末层零初始化，初始输出与原基线相同。三先验H估计器始终冻结。",
        "照片对照用RGB直接计算的灰度作为模块输入；H版改为预测H。两个模块初值、主体初值、采样/增强顺序、4000更新及学习率相同。主体lr=1e-5，模块lr=1e-4，batch8、256裁块、10%清晰恒等，Charbonnier+0.05边缘，BF16训练/严格FP32完整开发评价。",
        "评价step0及每1000更新，开发内容组/子集宏PSNR选best。每个模型都保留best/latest及全部优化器、调度器和随机状态；本入口只在全新目录运行，恢复状态保留但未声称实现命令行自动续训。",
        "","|模型|开发PSNR|开发SSIM|清晰输入MAE|","|---|---:|---:|---:|"]
    for name,v in results.items():
        d=v["development"]["subset_macro"];cl=v["clear"]["subset_macro"]
        lines.append(f"|{name}|{d['group_psnr']:.6f}|{d['group_ssim']:.6f}|{cl['group_mae']:.6f}|")
    lines+=["","|模型|G PSNR|L PSNR|S PSNR|","|---|---:|---:|---:|"]
    for name,v in results.items():lines.append("|"+name+"|"+"|".join(f"{v['development'][s]['group_psnr']:.5f}" for s in SUBSETS)+"|")
    if gates:
        lines+=["",f"seed42的H版相对照片对照：{gates['delta_db']:+.6f}dB。预先登记采纳条件："+("通过。" if gates["passed"] else "未通过。"),
            "门槛包含至少+0.10dB、不低于冻结基线、任何子集相对照片对照不退步超过0.10dB、SSIM不落后0.002、清晰MAE不超过原基线+0.002。",
            ("已触发seed43/44重复，逐种子结果完整保留。" if gates["passed"] else "按协议未继续增加种子或搜索结构；这次内部接入方式不作为默认方案。"),
            "H是否有空间提示，与当前网络是否把提示用出稳定增益，是两个不同结论。不得从本次失败推出三先验总体无效。"]
    lines+=["","## 完整成本与验证",
        "|模型|尺寸|全部网络参数|FP32常规推理p50 ms|","|---|---:|---:|---:|"]
    for v in read(review/"full_pipeline_cost.json"):lines.append(f"|{v['model']}|{v['size']}|{v['all_parameters']}|{v['p50_ms']:.3f}|")
    lines+=["","耗时包含完整RGB主体、可选三先验提取/标定/校正/动态H与新增模块、输入验证及输出截断，batch1同步墙钟。模型加载另计；实际PNG读写/传输/编码路径成本另见file_to_file_cost.json。不只报告568参数模块。",
        "独立重算全部模型983开发成绩、相同训练流哈希、H状态未变、主体确实更新、奇数尺寸CPU/GPU输出误差及实际CLI推理。每模型/子集固定首张开发图保存云盘，不按效果选图。",
        "","## 边界与复现",
        "仅6088训练配对、983开发配对；未重新预测或评分已曝光989测试配对。既有测试分数仅作为历史证据随旧归档保存，不参与本轮选择。按相同清晰像素内容分组，未知原景地理关系仍是限制。重复使用开发集不构成新确认。",
        f"代码：{ROOT}；输出：{out}。权重、PNG、缓存和完整重复源码快照留云端持久网盘。旧run04/run05b文件与哈希未改。",
        "推理：python scripts/dehazing_inside_tools/predict.py --weights <best.pth> --image <有雾PNG> --output <新PNG> --device cuda；CPU可用--device cpu。推理权重包含自身主体及需要的H网络/标定，不需要清晰图。",
        "从零复现：复制configs/rshaze_inside_20261110.json，output改为新目录，再运行python scripts/dehazing_inside/experiment.py --config <新配置>。训练源码和父权重由protocol.json固定。",
        "本次不提交或推送。所有完整数值、成功/未通过门槛和历史失败日志按精确清单纳入Git，最终由用户提交。"]
    report="\n".join(lines)+"\n";doc=ROOT/"docs/rshaze_inside_results_20261110.md";assert not doc.exists();doc.write_text(report,encoding="utf-8")
    (out/"report.md").write_text(report,encoding="utf-8")
    (ROOT/"docs/dehazing_progress_20261110.md").write_text("# 今日去雾项目入口\n\n按时间阅读：\n\n1. [内容重叠审计](rshaze_content_overlap_audit_20261110.md)与[重新分组实验](rshaze_grouped_results_20261110.md)：原官方划分有清晰像素重叠；旧测试已曝光。\n2. [成品小修正实验](rshaze_refinement_results_20261110.md)：冻结主体，H相对照片对照仅+0.0067dB，未采纳。\n3. [内部使用H](rshaze_inside_results_20261110.md)：本轮诊断、受控继续训练、完整成本与采纳结果。\n\n现有默认研究参考仍为run04 RGB冻结基线；后续方案须依据各报告预设门槛，不按单个最高数字擅自替换。今日云端位置为用户授权的/root/gpufree-data持久卷，/mnt在此实例不是持久卷。\n",encoding="utf-8")
    (ROOT/"docs/commit_message_dehazing_20261110.txt").write_text("feat: 整合三先验引导的RGB去雾基线与受控开发实验\n\n- 建立可复现RGB去雾、冻结遮蔽引导及独立文件推理入口\n- 审计RSHaze+清晰像素跨划分重叠，按清晰内容重新分组训练\n- 保留已曝光测试历史，后续仅使用训练/开发组选择方案\n- 完成冻结主体小修正与内部特征H接入的匹配照片对照\n- 归档H空间诊断、逐图指标、全部训练记录、失败与未通过门槛\n- 核验冻结权重、相同训练流、完整FP32成本及CPU/GPU推理\n- 数据集、权重、恢复状态和图片保留云端持久网盘\n",encoding="utf-8")
    arc=ROOT/"experiments/internal_h_delivery_20261110";arc.mkdir(parents=True)
    records=[]
    for src in sorted(out.rglob("*")):
        if not src.is_file() or "source_snapshot" in src.parts or src.suffix not in [".json",".csv",".md"]:continue
        dest=arc/"run06"/src.relative_to(out);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
        records.append({"source":str(src),"archive":str(dest.relative_to(ROOT)),"sha256":digest(src),"bytes":src.stat().st_size})
    for name in ["dehaze-run06-inside-20261110.log","dehaze-run06-audit-20261110.log"]:
        src=Path("/root/gpufree-data")/name;dest=arc/"logs"/name;dest.parent.mkdir(exist_ok=True);shutil.copy2(src,dest)
        records.append({"source":str(src),"archive":str(dest.relative_to(ROOT)),"sha256":digest(src),"bytes":src.stat().st_size})
    write(arc/"manifest.json",{"files":records,"training_sources":p["sources"],"extra_sources":{str(q.relative_to(ROOT)):digest(q) for folder in ["scripts/dehazing_inside_review","scripts/dehazing_inside_tools"] for q in (ROOT/folder).glob("*.py")},"test_evaluated":False})
    (arc/"README.md").write_text("# 网络内部使用H：完整开发证据\n\n源码、配置和报告在项目scripts/dehazing_inside、configs/rshaze_inside_20261110.json、docs/rshaze_inside_results_20261110.md。保存所有已运行模式/种子的逐图数值、训练记录与门槛，不仅保存最佳模式。manifest记录原始字节映射。数据、权重、缓存、PNG、重复源码快照留云盘。\n",encoding="utf-8")
    write(out/"DELIVERY_COMPLETE.json",{"evidence_files":len(records),"manifest_sha256":digest(arc/"manifest.json"),"test_evaluated":False})
    print("DELIVERY_COMPLETE",len(records),flush=True);print(report,flush=True)
if __name__=="__main__":main(read(sys.argv[1]))
