# 雾强度分析的历史路线与旧版入口

整理于 2026-11-09。本页保存旧流程的解释与阅读入口；当前主推实现以[项目首页](../../README.md)和[联合校正结果复核](../joint_correction_review_20261102.md)为准。历史文档中“当前”“已完成”等措辞只代表记录当时的状态。

仓库源于“跨模态语义恢复引导的含雾低质遥感影像开放词汇目标检测”大学生创新训练项目（北京师范大学人工智能学院）。项目名称表达整体研究设想，不代表完整跨模态、去雾、超分辨率和检测链路已经实现。

## 三条路线怎样区分

|路线|训练目标|推理时怎样得到结果|状态|
|---|---|---|---|
|旧版教师评分蒸馏|先验规则生成的伪标签 `S_final`|HazeDensityNet 直接从 RGB 输出雾感评分；先验教师不在推理分支|历史实现与旧实验|
|v1.5 / v2 原候选融合|独立透射率目标 `H*=1-t`|训练集固定标定的三候选，经固定或逐像素动态权重融合|当前研究的前序探索|
|受限候选联合校正|独立 `H*=1-t`，包含候选辅助监督|计算三先验、固定标定、分别校正候选，再固定或动态凸融合|当前主推实验实现|

v2 已经使用逐像素三权重图，最新方案的新增研究对象是融合前的候选偏差校正。旧评分、独立 H 目标、不同数据协议的数值不能直接跨表比较。当前使用亮度和纹理内容特征，不能称为已经引入地物语义。

## 旧版流程图：仅解释教师评分蒸馏

> 这是从首页移出的历史流程，不能用于介绍当前三先验校正模型。

```mermaid
flowchart LR
    I["有雾 RGB 图像"] --> P["旧先验教师：暗通道、局部对比度、颜色差异"]
    P --> S["旧归一化、加权、幂变换、引导滤波"]
    S --> T["历史伪标签 S_final"]
    I --> N["旧学生 HazeDensityNet"]
    N --> D["预测旧雾感评分"]
    T --> L["MSE 损失"]
    D --> L
    L -. "仅训练时更新" .-> N
```

旧模型学习逼近教师规则，所以伪标签拟合误差下降不等于独立雾强度更准确。旧独立 Benchmark、训练和续训记录见[阶段 2 科研审查](../stage_2_research_review.md)、[精选实验总索引](../../experiments/README.md)。例如旧版续训后独立排序能力下降的记录仍保留，不随首页整理删除。

## 旧操作指南与研究演变

以下“最简流程”和 notebook 主要服务旧教师学生模型，不能直接当作当前联合校正训练入口。

|用途或阶段|资料|
|---|---|
|旧版入门与详细操作|[入门解释](../guides/haze_density_explained.md)、[操作指南](../guides/haze_density_user_guide.md)|
|旧训练、续训及 notebook|[最简实验流程](../雾密度网络_最简实验流程.md)、[最简 notebook](../雾密度网络_最简实验流程.ipynb)、[notebook 说明](../notebook_update_guide.md)|
|旧模块审查与必要修复|[项目状态](../project_status.md)、[首次审查](../project_review.md)、[阶段 1 修复](../stage_1_bugfix_report.md)|
|独立 Benchmark|[使用说明](../guides/haze_density_benchmark.md)、[独立 notebook](../haze_density_benchmark.ipynb)、[评价方案](../benchmark_plan.md)、[人工盲评协议](../benchmark_human_protocol.md)|
|v1.5 与第一轮 v2|[固定标定审查](../v15归一化审查与实验报告.md)、[v2 第一轮](../v2动态加权验证与v15继续核验报告.md)|
|v2 学生重构与深入探索|[结构关系](../v2模型关系与重构说明.md)、[深入探索](../v2深入探索与学生重构验证报告.md)、[当时研究边界](../v2研究状态与后续验证边界.md)|
|语义与物理诊断|[语义诊断](../语义辅助校正阶段诊断报告.md)、[物理可行性复核](../research/三先验校正与物理约束可行性复核_20261102.md)|
|CPU 标定与受限神经校正初版|[CPU 报告](../三先验内容校正独立实验报告_20261102.md)、[V100 初版报告](../V100受限候选校正与RGB对照报告_20261102.md)|
|冻结候选后学习动态融合|[匹配融合复核](../匹配融合结果复核与下一步_20261102.md)|

旧训练脚本是 `scripts/train/train_haze_density.py`，旧配置是 `configs/haze_density.yaml`。当前联合实验入口是 `scripts/joint_correction/` 和 `configs/joint_correction_20261102.json`，单图推理优先看 `scripts/optimization_20261103/predict.py`。旧权重不能当作当前模型权重加载。

## 历史归档的哈希核验

本次仅整理文档，没有新训练或重算模型成绩，没有修改历史实验文件和哈希清单。

`experiments/candidate_correction_delivery_20261102/manifest.json` 记录了当时发布的根 README 字节。因此更新首页后，直接在新版本运行旧 `scripts/joint_review/verify_delivery.py` 会因 README 哈希变化拒绝通过；这不应通过改写旧哈希解决。复核完整历史发布时，在 `/mnt` 新建对应提交的独立工作树：

```bash
# 在已有仓库根目录执行；目标目录必须尚不存在。
git worktree add --detach /mnt/CrossModal-Defog-OVOD-audit-ed4cc48 ed4cc48c05e1f767e006d9f155af2f65b0f4aed3
cd /mnt/CrossModal-Defog-OVOD-audit-ed4cc48
python scripts/joint_review/verify_delivery.py
```

原工作树、恢复权重和缓存保持原位；需要仓库中已有该历史提交。2026-11-03 优化归档的核验入口仍为 `python scripts/optimization_20261103/verify_delivery.py`，该清单不包含根 README。完整旧首页可在 Git 提交 `812769f` 或 `ed4cc48` 中查看。
