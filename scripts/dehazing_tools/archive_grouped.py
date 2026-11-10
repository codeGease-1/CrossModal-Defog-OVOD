import argparse,csv,json,shutil,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.dehazing.common import read,write,digest,seed_all,load_own
from scripts.dehazing_grouped.data import SUBSETS,sources
from scripts.dehazing.guide import FrozenGuide
def main(config):
    cfg=read(config);out=Path(cfg["output"])
    for _ in range(720):
        if (out/"review/file_io_timings/summary.json").exists():break
        if read(out/"status.json").get("status")=="failed":raise RuntimeError(read(out/"status.json"))
        time.sleep(5)
    else:raise TimeoutError("Review/file timings incomplete")
    seed_all(42)
    # Complete per-case auxiliary H diagnostics, on generated development labels only.
    dev=read(out/"split_manifest.json")["development"];hm=[]
    for sub in SUBSETS:
        seen=set()
        for m in dev:
            if m["subset"]!=sub or m["group_id"] in seen:continue
            seen.add(m["group_id"])
            for condition in ["linear_srgb","display_rgb","clear"]:hm.append({"id":m["id"],"group_id":m["group_id"],"subset":sub,"condition":condition})
            if len(seen)==8:break
    data=np.load(out/"cache/development.npz");assert len(hm)==len(data["hazy"])
    hrows=[]
    for mode in ["rgb","fixed","dynamic"]:
        bundle=load_own(out/"guidance"/("rgb" if mode=="rgb" else "dynamic")/"portable.pth");guide=FrozenGuide(bundle,mode).cuda()
        with torch.inference_mode():
            for k,m in enumerate(hm):
                x=torch.tensor(data["hazy"][k:k+1],device="cuda");y=torch.tensor(data["H"][k:k+1],device="cuda");h=guide(x)
                hrows.append(dict(m,mode=mode,mae=float((h-y).abs().mean()),mse=float((h-y).square().mean()),signed_bias=float((h-y).mean())))
        del guide;torch.cuda.empty_cache()
    hp=out/"review/H_development_per_case.csv"
    with hp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(hrows[0]));w.writeheader();w.writerows(hrows)
    summary=read(out/"heldout_test/summary.json");cost=read(out/"review/full_pipeline_cost.json");clear=read(out/"review/heldout_clear_condition.json");comparison=read(out/"review/paired_group_comparisons.json")
    labels={"identity":"不处理原图","rgb":"纯RGB去雾","rgb_h":"RGB预测遮蔽图引导","fixed_h":"三先验校正＋固定融合引导","dynamic_h":"三先验校正＋动态融合引导"}
    text=["# RSHaze+内容分组去雾实验结果（2026-11-10）","","本轮已在真实RSHaze+配对数据完成从头训练、真实开发集选模和冻结后的首次新测试。不是原官方文件划分成绩，不与论文原表格直接比较。","",
    "## 数据修复与可信范围",
    "原官方划分有651个测试清晰目标在训练中以相同解码像素出现，涉及1691个训练配对；原官方运行在任何模型训练/评分前主动停止。ZIP MD5与官方Zenodo一致。完整审查见rshaze_content_overlap_audit_20261110.md。",
    "现按清晰RGB像素SHA256全局分组，同一清晰图的所有雾版本同组。6088训练、983开发、989测试；清晰内容组分别4306、717、717。另核查旋转/镜像等价，未发现跨组重复。缺少更大原景和裁块映射，不能证明所有相邻裁块或地理独立。",
    "全部H估计器与恢复网络从头训练，不复用见过本轮留出内容的旧权重。先验标定和固定权重只用新训练组，开发集选择检查点，TEST_FREEZE记录全部best/源码/指标后才首次评分测试。测试现已暴露，未来不能再叫新确认。",
    "本数据是遥感实景底图构造的配对雾数据，不能把它当自然实拍雾泛化证明。","",
    "## 完整测试结果",
    "主指标：先在每张不同清晰内容的雾版本上平均，再对内容组平均，最后G/L/S三子集等权。避免L样本多和同景雾版本多主导结果。另保留常规逐图加权平均。",
    "|方法|内容组/子集宏PSNR dB|对应SSIM|逐图加权PSNR dB|清晰条件MAE|","|---|---:|---:|---:|---:|"]
    for mode,v in summary.items():
        text.append(f"|{labels[mode]}|{v['subset_macro']['group_psnr']:.4f}|{v['subset_macro']['group_ssim']:.5f}|{v['all_weighted']['psnr']:.4f}|{clear[mode]['subset_macro_mae']:.6f}|" if mode!="identity" else f"|{labels[mode]}|{v['subset_macro']['group_psnr']:.4f}|{v['subset_macro']['group_ssim']:.5f}|{v['all_weighted']['psnr']:.4f}|0.000000|")
    text+=["","|方法|G组宏PSNR|L组宏PSNR|S组宏PSNR|","|---|---:|---:|---:|"]
    for mode,v in summary.items():text.append(f"|{labels[mode]}|{v['RSHaze_G']['group_psnr']:.4f}|{v['RSHaze_L']['group_psnr']:.4f}|{v['RSHaze_S']['group_psnr']:.4f}|")
    text+=["","## 增益与失败同报",
    "以纯RGB为参照，单种子下的清晰内容组分层bootstrap仅描述本批测试内容，不包含训练随机性或地理不确定性。"]
    for mode,value in comparison.items():text.append(f"- {labels[mode]}：宏PSNR差 {value['macro_group_psnr_difference_db']:+.4f} dB；内容组区间 {value['stratified_content_group_bootstrap_95']}。")
    text+=["","不能把人工开发阶段曾有提升当作真实配对任务必有提升。若本表引导落后，应明确记为该接入方式没有通过，而不是删除失败记录或据此宣布三先验路线终止。","",
    "## 实现与优化",
    "仍为约93.4万参数紧凑残差编码器—解码器。引导版约115万总网络参数。输入拼接预测遮蔽图，未加入新语义、可信度开关或硬物理反演，不主张架构首创。",
    "native512提供配对，训练256随机裁块、G/L/S轮转均衡，并在子集内均匀采样清晰组再采雾版本；90%原配对、10%清晰恒等。无额外程序化雾加入恢复训练。四模式各8000次更新，batch8，公共权重同初始化，训练输入链式哈希一致。",
    "H估计器各2000次更新，监督来自训练清晰图显式生成的t/A，开发H只来自新开发组；H=1-t仅指该生成协议的有效遮蔽，不是实测浓度。三原始线索仍为暗通道、局部绝对对比度、RGB颜色差异；候选有界校正与凸融合不变。",
    "H额外预训练、网络与候选辅助损失均单报，RGB-H控制并非完全同构辅助监督。新协议同时改变了划分、图像尺度、抽样、训练预算与数据混合，不能把与旧人工开发数字的差别归因于单独某项优化。","",
    "## 完整推理成本",
    "|模式|尺寸|全部参数|常规p50 ms|捕获p50 ms|最大输出差|","|---|---:|---:|---:|---:|"]
    for r in cost:text.append(f"|{labels[r['mode']]}|{r['size']}|{r['parameters']}|{r['eager']['p50_ms']:.3f}|{r['captured']['p50_ms']:.3f}|{r['max_output_abs_difference']:.3g}|")
    text+=["","全部使用FP32，与测试质量路径一致；batch1，GPU驻留输入同步墙钟时间，含先验/标定/内容/遮蔽网络/恢复和独立输出拷贝，模型加载和捕获构建另计。对三个固定留出样本检查执行差，不能推广为所有输入全局等价。",
    "实际PNG文件读取到结果写入的完整耗时另见review/file_io_timings/summary.json；包含文件读写、解码、传输、全网络和编码，但不含checkpoint加载、fsync持久化或网络读取。不能用PNG开销掩盖GPU差距。",
    "捕获为可选执行，单调用者、固定形状/设备/dtype，新尺寸需新执行器。对RGB与各引导版本同样优化。","",
    "## 云端位置与使用",
    f"代码：{ROOT}。输出：{out}。模型：models/模式/best.pth，latest保留优化器、调度器与所有随机状态。",
    "模式：rgb、rgb_h、fixed_h、dynamic_h。best内含需要的H网络和标定。使用新输出名：","",
    "~~~bash",
    f"/opt/conda/bin/python scripts/dehazing_tools/predict.py --weights {out}/models/dynamic_h/best.pth --image <有雾RGB.png> --output <新的输出.png> --device cuda --fp32",
    "~~~",
    "可加--execution captured；CPU用--device cpu --fp32。该入口固定与报告相同的后端策略。","",
    "已有native缓存时，重新训练使用新目录；不修改旧配置和旧结果：","",
    "~~~bash",
    "/opt/conda/bin/python scripts/dehazing_tools/run_grouped.py --output /root/gpufree-data/dehaze-runs/NEW_CONTENT_GROUPED --dry-run",
    "/opt/conda/bin/python scripts/dehazing_tools/run_grouped.py --output /root/gpufree-data/dehaze-runs/NEW_CONTENT_GROUPED",
    "~~~",
    "中断后使用新目录run_config.json和--resume。已完成输出只读返回，不改写历史状态；冻结源码/配置不同则拒绝。全新机器先用build_native_cache.py --dataset <解压的RSHaze+> --output <新native-cache>生成缓存，再给运行入口添加--native-cache <新native-cache>。缓存约13GB，模型权重、缓存与图片留云盘。",
    "","## 证据与限制",
    "完整保留失败的原官方划分审查、所有开发训练曲线、每模型989个测试逐图指标、内容分组清单、旋转镜像审查、数据/优化器恢复检查、独立重算、权重SHA256、完整成本和H开发逐例诊断。精选归档见experiments/rshaze_grouped_delivery_20261110/manifest.json。",
    "只有seed42，未知原景/裁块关系，不能宣称已完成严格地理泛化或多种子验证。禁止在看过此次测试后继续调参并称其为新确认。后续优化只使用开发组；新的最终确认需另找未暴露来源。"]
    report="\n".join(text)+"\n"
    p=ROOT/"docs/rshaze_grouped_results_20261110.md";assert not p.exists();p.write_text(report,encoding="utf-8")
    (out/"report.md").write_text(report,encoding="utf-8")
    archive=ROOT/"experiments/rshaze_grouped_delivery_20261110";archive.mkdir(parents=True);records=[]
    def copy(src,relative):
        dest=archive/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
        records.append({"source":str(src),"archive":str(dest.relative_to(ROOT)),"bytes":dest.stat().st_size,"sha256":digest(dest)})
    for name in ["protocol.json","run_config.json","split_manifest.json","split_audit.json","data_provenance.json","environment.json","rotation_flip_overlap_audit.json","grouped_data_contracts.json","contracts.json","TEST_FREEZE.json","status.json","report.md"]:copy(out/name,"run04/"+name)
    for p in (out/"heldout_test").iterdir():copy(p,"run04/heldout_test/"+p.name)
    for mode in ["rgb","rgb_h","fixed_h","dynamic_h"]:
        for name in ["history.json","COMPLETE.json","selected_development.csv","selected_development_summary.json"]:copy(out/"models"/mode/name,"run04/models/"+mode+"/"+name)
    for kind in ["rgb","dynamic"]:
        for name in ["history.json","COMPLETE.json"]:copy(out/"guidance"/kind/name,"run04/guidance/"+kind+"/"+name)
    copy(out/"guidance/calibration.json","run04/guidance/calibration.json")
    for p in (out/"review").glob("*"):
        if p.suffix in [".json",".csv"]:copy(p,"run04/review/"+p.name)
    copy(out/"review/file_io_timings/summary.json","run04/review/file_io_timings/summary.json")
    failed=Path(cfg["native_cache_source"])
    for name in ["status.json","cross_split_overlap_audit.json","archive_identity.json","failed_source_manifest.json"]:copy(failed/name,"run03_rejected/"+name)
    copy(Path("/root/gpufree-data/CrossModal-Defog-OVOD-dehaze-official-20261110/configs/rshaze_official_20261110.json"),"run03_rejected/config.json")
    for name in ["dehaze-run03-native-official-20261110.log","dehaze-run04-content-grouped-20261110.log","dehaze-run04-review-20261110.log","dehaze-run04-filecost-20261110.log"]:copy(Path("/root/gpufree-data")/name,"logs/"+name)
    (archive/"README.md").write_text("# RSHaze+内容分组实验精选证据\n\n原官方划分存在651个测试配对清晰内容重叠，运行在训练前拒绝。新划分按清晰像素全局分组，完整保留所有四模式成功与退步，989配对的逐图结果，以及原失败审查。不是原官方划分成绩。\n\n权重、缓存、PNG和重复源码快照留云盘。源码与报告见项目scripts/dehazing_grouped和docs/rshaze_grouped_results_20261110.md。原始归档字节不改，映射与SHA256见manifest.json。\n",encoding="utf-8")
    write(archive/"manifest.json",{"files":records,"excluded":["weights","cache","PNGs","duplicate source snapshots","machine SSH helpers"],
        "source_sha256":read(out/"protocol.json")["source_sha256"],"extra_source_sha256":{str(p.relative_to(ROOT)):digest(p) for folder in ["scripts/dehazing_tools","scripts/dehazing_grouped_review","scripts/dehazing_official"] for p in (ROOT/folder).glob("*.py")}})
    write(out/"DELIVERY_COMPLETE.json",{"files":len(records),"archive_manifest_sha256":digest(archive/"manifest.json"),
        "test_pairs":989,"source_and_frozen_weights_preserved":True})
    print("GROUPED_DELIVERY_COMPLETE",len(records),flush=True);print(report,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();main(a.config)
