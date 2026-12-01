# haze-distill 阶段一核验与小批次检查

日期：2026-12-01。工作树：`/root/gpufree-share/worktrees/CrossModal-Defog-OVOD-haze-distill`。HEAD：`d3b057966e5d59a0e6947a3b489c1e1f82c11d5b`。分支：`codex/haze-distill`。原仓库保持 `v1-nocolab`，未修改。所有实验和产物均在 `/root/gpufree-share` 持久卷。

## 数据边界

- RSHaze+ train 6088 对，development 983 对，文件路径核验可读。
- `train_dev_manifest.json` 只含 train/development。历史测试 989 对仅在归档清单中，本轮训练、校准和模型选择均未读取。
- H 按项目协议解释为有效遮蔽提示图 H=1-t，不称为实测雾浓度。

## 实现与结果

### 共享 H 估计器

- 路径 `/root/gpufree-share/experiments/haze-distill-20261130/shared_h_estimator/attempt_02`
- 2000 步，15 窗口、引导滤波半径 15、epsilon 0.01。最佳开发 H-MAE 0.107349，在第 1600 步。portable 权重 SHA256 `a94bd3c8db28358bc4743081fcc6bf4fd7ae263fa1fb68f380c777cce225bd800`。
- 早期开发缓存通道错误和最终收尾导入遗漏均有失败记录。H 模型训练完成后未重跑，直接从保存的 best 检查点完成 portable 归档，见 `failed_attempt_shared_h_estimator.json` 和 `protocol_repair.json`。

### 清晰教师

- 路径 `/root/gpufree-share/experiments/haze-distill-20261130/clean_teacher`
- 基于 CompactDehazer(base=24)，输出头直接预测 RGB，不含 RGB 旁路。仅以训练清晰目标 J 做均匀自重建，4000 步后冻结。
- 初始损失 0.195774，首步编码器梯度 L2 0.284580，首步更新 L2 0.286729。开发自重建 PSNR 37.8073 dB，MAE 0.009529。相对初始化参数变化 L2 11.868839。
- 冻结 checkpoint SHA256 `3441b670738e862348f7c5657fc2cd5b67f3cbb373936fdeabe4b9e61b34495b`。

### 学生烟测

- 路径 `/root/gpufree-share/experiments/haze-distill-20261130/stage1_smoke/attempt_02`
- 学生为 RGB-only CompactDehazer(base=24)。完成 50 步，batch 8，256 裁块，AdamW lr 0.0003，清晰恒等样本观测比例 8.75%。像素损失是均匀 Charbonnier + 0.05 edge loss。H 仅对三层特征模仿损失加权，alpha=1，逐图权重均值归一化。
- 首步学生和投影头梯度 L2 分别为 1.183218 和 0.026283。教师与 H 估计器未得梯度，训练前后状态哈希一致。
- alpha=0、常量 H、清晰恒等输入权重全为精确 1。空间增强对 RGB/清晰目标/H/灰度图逐像素对齐通过。检查点恢复的学生、投影头、优化器与调度器状态精确。
- 导出 RGB-only TorchScript 不含教师、H 估计器或投影头。训练模式与导出 FP32 最大误差 `2.384e-07`，重载后相同。2562、128×320、257×259 输入形状 CPU 复核最大误差均为 0。
- 导出学生参数量 934,275。2562 GPU 延迟均值 1.1016 ms，P95 1.1348 ms，峰值显存约 2015.6 MiB。
- smoke 吞吐 3.2934 step/s，按同吞吐估计 8000 步约 40.48 分钟，正式跑时应按完整评估开销复测。

## 源码、配置和日志

- 新增或修改源码：`scripts/haze_distill/data.py`、`train_shared_h_estimator.py`、`train_clean_teacher.py`、`run_stage_one_smoke.py`、`src/models/dehazing/compact.py`、`clean_teacher.py`、`haze_distill.py`。
- 配置：`scripts/haze_distill/config.json`。烟测配置 SHA256 `0776e0b2f782bf0dc1b1c113bb55f1aaf79c60879ef414b8bcde0d205bedd94a3`，训练/开发清单 SHA256 `2e705fb4d294c0f276eca0c793b293fe2e7d50ddfd93573fbbaa75475db3b00d`。
- 完整训练日志：`/root/gpufree-share/experiments/haze-distill-20261130/shared_h_estimator.log`、`clean_teacher.log`、`stage1_smoke_attempt_02.log`。第一次 smoke 导出失败日志及说明保留在 `stage1_smoke.log` 和 `failed_attempt_stage1_smoke.json`。
