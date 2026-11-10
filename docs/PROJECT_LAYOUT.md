# 项目目录：先看最新入口

## 日常只需关注
|目录|用途|
|---|---|
|README.md|最新路线、成绩、限制和入口|
|notebooks/reproduce_dehazing.ipynb|唯一推荐给新读者的分步复现notebook|
|tools/reproduce_dehazing.py|跨机器路径包装、数据校验、快速档和开发实验|
|src/models/dehazing/|RGB骨干与成品修正模型；内部H实现见scripts/dehazing_inside|
|scripts/dehazing_grouped/、dehazing_refine/、dehazing_inside/|四模式基线、成品修正、内部接入的冻结训练源码|
|configs/rshaze_*_20261110.json|历史预算模板；新入口生成项目外绝对路径配置|
|docs/guides/reproduce_dehazing.md|完整终端步骤与恢复边界|
|experiments/*delivery*/|精选的全部成功/失败数值、日志、协议与哈希|

## 历史文件为何不删除或强行搬家
旧源码、报告和notebook被历史协议引用；移动后会断开引用，重写会改变冻结哈希。它们保留原路径，只在导航上退出最新使用入口。docs下原三份ipynb不是新去雾实验的训练入口；tools下旧路径修补器只用于历史维护，不要为新流程运行全仓库路径替换。

原首页保存于history/README_before_reproduction_20261110.md。INDEX.md提供更早的研究历史；新读者先按README→新notebook→最新结果报告阅读。遮蔽估计的MAE与去雾PSNR是不同任务，不能混合比较。

## 哪些东西不属于Git项目
ZIP、解压图像、cache、best/latest、PNG和完整重复源码快照必须放项目外持久卷。今日唯一主项目/root/gpufree-data/CrossModal-Defog-OVOD，历史实验输出/root/gpufree-data/dehaze-runs；其他人用自己的持久化路径。七个旧工作树已解除注册并封存于experiment-archives，不重新复制项目。详细布局见../WORKSPACE.md。

本次精简的是首页、使用路径和依赖入口；保留必要的完整研究证据，不通过删除失败、压缩指标或改写历史哈希降低体积。
