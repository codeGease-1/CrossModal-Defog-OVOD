import argparse,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing_refine.common import read,write,digest,source_hashes
def main(cfg):
    out=Path(cfg["output"])
    for _ in range(720):
        if (out/"review/COMPLETE.json").exists():break
        state=read(out/"status.json")
        if state["status"]=="failed":raise RuntimeError(state)
        time.sleep(5)
    else:raise TimeoutError("Audit not complete")
    if (out/"DELIVERY_COMPLETE.json").exists():return
    p=read(out/"protocol.json");assert p["source_sha256"]==source_hashes()
    summary=read(out/"review/development_summary.json");clear=read(out/"review/clear_summary.json")
    gates=read(out/"review/acceptance.json");cost=read(out/"review/full_pipeline_cost.json")
    diagnosis=read(out/"strict_fp32_diagnosis/analysis/paired_group_error_changes.json")
    parent=Path(cfg["parent"])
    assert digest(parent/"models/rgb/best.pth")==p["lineage"]["frozen_rgb_checkpoint"]
    assert digest(parent/"guidance/dynamic/portable.pth")==p["lineage"]["frozen_dynamic_guide"]
    labels={"baseline":"冻结RGB基线","rgb":"RGB基线＋只看照片的小修正","prior":"RGB基线＋三先验遮蔽提示的小修正"}
    lines=["# 冻结RGB主体的小修正实验结果（2026-11-10）","",
    "本轮只使用6088训练配对和983开发配对，未重新预测或评分已曝光的989个测试配对。以下全部为开发结果，不能与上轮测试27.41dB直接比较，也不是新的确认成绩。",
    "","## 诊断得到什么",
    "在相同严格FP32后端重新检查上轮四模型的983张开发图。三先验动态引导在G多数内容组有益，但L/S多数退步；后两者边缘误差略低，全图RGB均值偏差能量却增加。这支持检查整体色调/亮度偏移，但不证明所有误差均来自颜色或某一个模块。",
    "|子集|动态引导改善/总内容组|相对RGB组平均PSNR差|边缘MAE差|全局颜色偏差能量差|",
    "|---|---:|---:|---:|---:|"]
    for sub,v in diagnosis["dynamic_h"].items():
        lines.append(f"|{sub}|{v['improved_groups']}/{v['groups']}|{v['group_mean_psnr_difference']:+.4f}|{v['group_mean_edge_mae_difference']:+.7f}|{v['group_mean_global_color_bias_energy_difference']:+.7f}|")
    lines+=["","颜色偏差能量来自预测减清晰目标的每通道全图均值，按MSE精确分解；这是目标参与的离线诊断，不是给推理输出做真值校正。完整逐图分解与开发内容组变化均保留。亮度统计不称地物语义。",
    "","## 小修正实验",
    "冻结上轮RGB best主体和三先验动态遮蔽估计器，只训练7395参数的小头。基本恢复结果加上最多每通道±0.1的额外修正；最后卷积零初始化，step0精确等于RGB基线。",
    "两个头均接受原RGB、基本恢复RGB和一个额外通道。照片对照的额外通道为由RGB直接计算的灰度，先验头则为三先验＋受限校正＋动态加权预测遮蔽图；头大小相同且通道均有效。H额外训练和推理成本仍须计入，不能声称同总成本。",
    "每头seed42、4000更新、batch8、native256配对裁块、G/L/S及清晰内容组均衡、10%清晰恒等。主体/遮蔽FP32冻结、头BF16训练。每500更新在983开发配对native512 FP32评价，并将step0作为候选。两个头完整训练输入链式哈希相同，主体与遮蔽state值的哈希训练前后相同。",
    "零初始化只保证初始一致，不能保证学习后对任意图片不退步。所选最佳开发值存在选择偏差，不是新测试结论。",
    "","|方法|开发内容组/子集宏PSNR|对应SSIM|清晰输入MAE|",
    "|---|---:|---:|---:|"]
    for mode in ["baseline","rgb","prior"]:
        v=summary[mode]["subset_macro"];c=clear[mode]["subset_macro"]["group_mae"]
        lines.append(f"|{labels[mode]}|{v['group_psnr']:.6f}|{v['group_ssim']:.6f}|{c:.6f}|")
    lines+=["","|方法|G PSNR|L PSNR|S PSNR|","|---|---:|---:|---:|"]
    for mode in ["baseline","rgb","prior"]:
        values=summary[mode];lines.append(f"|{labels[mode]}|{values['RSHaze_G']['group_psnr']:.5f}|{values['RSHaze_L']['group_psnr']:.5f}|{values['RSHaze_S']['group_psnr']:.5f}|")
    lines+=["","## 是否采纳",
        f"照片头相对基线：{gates['deltas']['rgb_head_minus_baseline_db']:+.6f}dB；先验头相对基线：{gates['deltas']['prior_minus_baseline_db']:+.6f}dB；先验头相对照片头：{gates['deltas']['prior_minus_rgb_head_db']:+.6f}dB。",
        "训练前已登记照片头+.05dB、先验头相对照片头+.10dB、子集退步/SSIM/清晰损伤等门槛，完整判断见review/acceptance.json。",
        "先验头采纳门槛："+("通过。仍只是开发筛查，需要另行验证。" if gates["adopt_prior"] else "未通过。不推荐用这一小修正替代冻结RGB基线；不据此终止三先验路线。"),
        "照片头采纳门槛："+("通过。" if gates["rgb_head_useful"] else "未通过，增益不足以按预设规则采纳。"),
        "本轮不自动增加头宽、训练预算或新架构搜索；未达到明显收益门槛时，不把千分之几dB描述成先验成功。",
        "","## 完整推理成本",
        "|方法|尺寸|全部网络参数|常规p50 ms|捕获p50 ms|最大差|","|---|---:|---:|---:|---:|"]
    for r in cost:lines.append(f"|{labels[r['mode']]}|{r['size']}|{r['all_parameters']}|{r['eager']['p50_ms']:.3f}|{r['captured']['p50_ms']:.3f}|{r['max_output_difference']:.3g}|")
    lines+=["","FP32、batch1、驻留输入同步墙钟时间，包含RGB主体、可选三先验/标定/内容/H网络、修正头、输入校验与独立输出；不只报小头。模型加载和捕获构建另计。文件读取、PNG解码、传输、完整推理、编码和写入另见review/file_to_file_cost.json，不含网络、fsync和模型构建。捕获仅限单调用者固定形状/设备/dtype；检查3个固定开发输入的输出差、非法输入拒绝和输出所有权，不推广为所有输入全局等价。",
        "","## 使用与保存",
        f"云端代码：{ROOT}。输出：{out}。旧run04的权重/协议/指标未改。",
        "新模型best.pth包含冻结RGB主体、修正头及需要的H网络/标定；latest另含优化器、调度器和随机状态。由于门槛未通过，默认研究参考仍为原冻结RGB，新的两个模型仅供复核与分析。",
        "~~~bash",
        f"/opt/conda/bin/python scripts/dehazing_refine_tools/predict.py --weights {out}/models/prior/best.pth --image <有雾RGB.png> --output <新结果.png> --device cuda",
        "~~~",
        "可加--execution captured。CPU用--device cpu。全部FP32，使用新输出名。baseline权重也可交给同一入口。",
        "重新训练须复制配置到新文件、修改output为全新云端路径，再运行 scripts/dehazing_refine/run.py --config <新配置>。复用固定parent以保证相同分组和冻结主体，不能修改原parent或冻结协议。所有训练源/配置匹配时可恢复latest；已完成输出只读返回。",
        "","## 失败与限制",
        "原run05在诊断统计导出时因NumPy int64 JSON序列化停止，尚未训练。run05b在新工作树仅修正计数导出，预算与算法不变；旧源码、部分数值和失败日志保留。首个独立复核入口把配置字典误传给路径读取器，未进入复核；新增正确入口，未改训练源码或权重。两处导出/入口失败均纳入归档，不以删除失败记录伪装一次成功。",
        "初次诊断沿公共入口默认后端运行，复核时在与训练/开发评分一致的禁TF32严格FP32设置下重新计算；报告使用后者，原数值保留。",
        "一个种子、反复使用的开发数据、同清晰内容分组而非已核实地理原景分组。此结果不能承担新确认、自然实拍雾泛化或三先验不可替代性结论。没有用清晰图/真实t/A/oracle做实际有雾图推理。",
        "完整证据见experiments/refinement_delivery_20261110/manifest.json；权重、PNG、缓存、完整重复源码快照留云盘。源码和完整成功/失败数值按精确清单暂存，不提交或推送。"]
    text="\n".join(lines)+"\n"
    doc=ROOT/"docs/rshaze_refinement_results_20261110.md";assert not doc.exists();doc.write_text(text,encoding="utf-8");(out/"report.md").write_text(text,encoding="utf-8")
    archive=ROOT/"experiments/refinement_delivery_20261110";archive.mkdir(parents=True);records=[]
    def copy(src,relative):
        dest=archive/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
        records.append({"source":str(src),"archive":str(dest.relative_to(ROOT)),"bytes":dest.stat().st_size,"sha256":digest(dest)})
    for name in ["protocol.json","status.json","checks.json","review_launcher_fix.json","report.md"]:copy(out/name,"run05b/"+name)
    for folder in ["analysis","strict_fp32_diagnosis/analysis","review"]:
        for file in (out/folder).glob("*"):
            if file.suffix in [".json",".csv"]:copy(file,"run05b/"+folder+"/"+file.name)
    for mode in ["rgb","prior"]:
        for name in ["history.json","COMPLETE.json","selected_development.csv","selected_summary.json"]:copy(out/"models"/mode/name,"run05b/models/"+mode+"/"+name)
    failed=Path("/root/gpufree-data/dehaze-runs/20261110_run05_frozen_rgb_refinement")
    for name in ["protocol.json","status.json","analysis/development_error_decomposition.csv","analysis/summary.json"]:copy(failed/name,"failed_run05/"+name)
    original=read(failed/"protocol.json")["source_sha256"]["scripts/dehazing_refine/analyze.py"]
    write(archive/"export_fix.json",{"source_before":original,"source_after":p["source_sha256"]["scripts/dehazing_refine/analyze.py"],
        "fix":"Cast NumPy boolean count sums to Python int before JSON. Original frozen source snapshots retained on cloud.","training_before_failure":False})
    for name in ["dehaze-run05-frozen-refinement-20261110.log","dehaze-run05b-frozen-refinement-20261110.log",
                 "dehaze-run05b-review-20261110.log","dehaze-run05b-audit-20261110.log"]:copy(Path("/root/gpufree-data")/name,"logs/"+name)
    (archive/"README.md").write_text("# 冻结RGB小修正实验证据\n\n仅开发集，不重开测试。完整保留颜色/边缘诊断、两个7395参数小头、所有开发逐图数值、预设门槛、完整成本、冻结权重及恢复检查；同时保留导出和复核入口失败。\n\n核心协议与报告位于docs/rshaze_refinement_protocol_20261110.md及docs/rshaze_refinement_results_20261110.md。模型、图片、缓存和完整重复源码快照留云盘。原始字节路径映射及SHA256见manifest.json。\n",encoding="utf-8")
    write(archive/"manifest.json",{"files":records,"training_source_sha256":p["source_sha256"],
        "extra_source_sha256":{str(q.relative_to(ROOT)):digest(q) for folder in ["scripts/dehazing_refine_tools","scripts/dehazing_refine_audit"] for q in (ROOT/folder).glob("*.py")},
        "excluded":["weights","PNGs","cache","complete duplicate source snapshots","machine SSH helpers"],"test_evaluated":False})
    write(out/"DELIVERY_COMPLETE.json",{"evidence_files":len(records),"archive_manifest_sha256":digest(archive/"manifest.json"),
        "test_evaluated":False,"prior_adopted":gates["adopt_prior"],"rgb_head_adopted":gates["rgb_head_useful"]})
    print("REFINEMENT_DELIVERY_COMPLETE",len(records),flush=True);print(text,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(read(a.config))
