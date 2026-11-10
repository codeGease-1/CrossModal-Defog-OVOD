## 最新去雾实验入口（2026-11-10）

首次复现请使用 [新分步 notebook](../notebooks/reproduce_dehazing.ipynb)、[复现说明](guides/reproduce_dehazing.md) 和 [目录导航](PROJECT_LAYOUT.md)。下列更早的训练 notebook 与阶段报告保留为历史材料，不是本轮 RGB 去雾复现入口。

# 文档索引

整理于 2026-11-09；最近已完成实验为 2026-11-03。当前主推路线是**三先验＋内容特征辅助的受限候选校正＋动态加权**。最新实现与结论先读下表；后面的旧教师学生文档、v1.5/v2 和诊断记录按历史阶段理解。

## 最新方案与结果

|资料|主要内容|
|---|---|
|[项目首页](../README.md)|当前数据流、方案解释、对比组、结果边界与推理入口|
|[成果简报](research/昨日成果简报_20261102.md)|联合校正的简明解释、拟检验贡献和当时剩余差距；耗时更新见下方优化报告|
|[联合校正结果复核](joint_correction_review_20261102.md)|三种子对照、每候选误差、共同偏差、固定/动态融合、域外失败和完整成本|
|[优化主报告](optimization_results_20261103.md)|精确 CUDA 捕获、随机大气光训练的改善与退步|
|[近似执行审查](optimization_approximation_20261103.md)|独立近似执行的质量门槛、公平时延及其局限|
|[候选校正精选归档](../experiments/candidate_correction_delivery_20261102/README.md)|冻结与联合两轮的成功、失败和原始数值记录|
|[优化精选归档](../experiments/optimization_delivery_20261103/README.md)|执行优化与大气光试验的协议、日志和指标|

所有已暴露场景只作开发参考，不能再次当新确认集。内容特征不等于地物语义，当前没有新增物理响应约束；旧名义域权重仍是主参考，随机大气光增强只是试验分支。

## 当前代码、运行与保存位置

|用途|入口|
|---|---|
|模型及受限校正|[joint_correction.py](../src/models/haze_density/joint_correction.py)、[learned_correction.py](../src/models/haze_density/learned_correction.py)|
|联合实验与配置|[scripts/joint_correction/](../scripts/joint_correction/)、[joint_correction_20261102.json](../configs/joint_correction_20261102.json)|
|当前单图推理|[optimization_20261103/predict.py](../scripts/optimization_20261103/predict.py)：RGB 输入，精确捕获/CPU eager/显式实验近似选项|
|冻结训练与恢复边界|[联合校正协议](联合校正构建与运行协议_20261102.md)、[提交与复现记录](guides/candidate_correction_submission_20261102.md)|
|云端开发与安全同步|[GitHub 同步说明](guides/github_sync.md)、[GPU 平台指南](guides/cloud_gpu.md)|
|历史发布哈希核验|[对应提交核验办法](history/haze_density_versions.md#历史归档的哈希核验)|

Git 包含源码、配置、协议和精选证据。权重、数据、缓存和 latest 恢复状态保留在 `/mnt`。配置中的绝对路径须按实际实例核验；新实验使用新目录与配置，冻结实验不原地改写。上述旧提交说明中的“未提交”“用户推送”等措辞是当时记录，当前交付状态以 Git 记录为准。

## 历史路线与前序诊断

先看[历史路线说明](history/haze_density_versions.md)：旧教师伪标签流程、独立 H 监督的原候选融合、当前受限校正是不同版本。旧“最简实验流程”和 notebook 服务历史模型，不是当前联合校正训练入口。

|阶段|资料|
|---|---|
|v1.5 固定标定|[归一化审查与实验报告](v15归一化审查与实验报告.md)|
|v2 原候选动态融合|[第一轮验证](v2动态加权验证与v15继续核验报告.md)、[结构关系](v2模型关系与重构说明.md)、[深入探索](v2深入探索与学生重构验证报告.md)、[当时研究边界](v2研究状态与后续验证边界.md)|
|语义与物理可行性|[语义诊断](语义辅助校正阶段诊断报告.md)、[物理复核](research/三先验校正与物理约束可行性复核_20261102.md)|
|内容校正初步探索|[CPU 独立版](三先验内容校正独立实验报告_20261102.md)、[V100 初版对照](V100受限候选校正与RGB对照报告_20261102.md)|
|冻结候选的动态融合|[匹配训练机会报告](匹配训练机会的候选校正动态融合报告_20261102.md)、[结果复核](匹配融合结果复核与下一步_20261102.md)|
|旧教师学生模型、训练与 Benchmark|[历史流程、操作指南和 notebook 索引](history/haze_density_versions.md#旧操作指南与研究演变)|

旧代码的修复、训练、排序退步、语义回退等负结果均保留，不用最新模型的改善覆盖旧失败，也不把早期较乐观设想当成当前已证实结论。

## 早期实现与集成原型

|阶段|资料|
|---|---|
|数据实现|[5B 数据实现](stage_5_haze_density/5b_dataset_implementation.md)、[5B-1 报告](stage_5_haze_density/5b1_report.md)、[5B-2 集成](stage_5_haze_density/5b2_report.md)|
|旧过拟合与训练前检查|[5C](stage_5_haze_density/5c_overfit_test.md)、[5D](stage_5_haze_density/5d_preflight.md)|
|预测范围排错|[5D-1 分布审计](stage_5_haze_density/5d1_prediction_audit.md)、[5D-2 Decoder](stage_5_haze_density/5d2_decoder_verification.md)|
|测试评估模板|[5E](stage_5_haze_density/5e_test_evaluation.md)|
|集成原型|[6-1 规划](stage_6_integration/6-1_integration_plan.md)、[6-2 拼接基线](stage_6_integration/6-2_baseline.md)、[6-3A 引导模块](stage_6_integration/6-3a_guidance_module.md)、[6-3B 集成](stage_6_integration/6-3b_guidance_integration.md)|

原型与规划不代表完整去雾、超分辨率或检测链路已实现。

## 研究与数据调研

[三先验代表性前沿方法](research/三先验与物理先验前沿方法分析_20261101.md)、[论文主线重新评估](research/三先验论文主线重新评估_20261102.md)、[物理可行性复核](research/三先验校正与物理约束可行性复核_20261102.md)、[数据集调研](surveys/dataset_survey.md)、[数据清单](surveys/dataset_manifest.md)、[RSHaze+ 分析](surveys/rshazeplus_analysis.md)、[开放词汇分割可行性](surveys/ovs_feasibility.md)。

这些资料保留其调研日期与证据等级；下载方式、发表状态和外部模型信息需在实际采用时重新核验。方法设想与物理离线诊断不等于新模型成绩。
