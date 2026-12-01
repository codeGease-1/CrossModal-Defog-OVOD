# H 融合提示蒸馏的 seed42 研究记录

## 数据与问题边界

本系列验证训练阶段由三先验校正与动态融合模块从有雾 RGB 生成停止梯度 H，H 参与空间提示或特权教师蒸馏，最终部署学生只接收 RGB。清晰目标 J 保持全图均匀像素监督。RSHaze+ 沿用内容分组，训练 6088 对、开发 983 对。历史 989 个测试配对已曝光，本系列未读取它们。以下全部是开发集筛查结果。

## 阶段演进与中间证据

| 阶段 | 实验内容 | 结果摘要 | 完整产物路径 |
|---|---|---|---|
| 阶段一烟测 | 数据、H、损失、反向传播、恢复和 RGB-only 导出 | 50 步链路通过，烟测只验证实现 | /root/gpufree-share/experiments/haze-distill-20261130/ |
| A–D 初筛 | 均匀模仿、灰度差加权、H 加权 | 早期 A 为 19.4804 dB，蒸馏组约 17.94 dB，后段出现退化。后续缓存像素校验使基线达到 26.6 dB 以上，两轮绝对值不可横向比较 | initial_abcd/ 和 /root/gpufree-share/experiments/haze-distill-abcd-seed42-20261201/ |
| 特征机制修复 | 去除解码器对齐，归一化特征，调整投影头和梯度权重 | 仍有性能和后段曲线问题，梯度诊断、校准和失败记录保留 | feature_fix/ 和 /root/gpufree-share/experiments/haze-distill-stage1-fix-seed42/ |
| 拓扑修复 | 直接 RGB 学生、清晰教师及特权残差教师 | D_direct 比同拓扑 A_direct 低 0.3445 dB，清晰自编码教师路线停止推进 | topology_attempt03/ 和 /root/gpufree-share/experiments/haze-distill-topology-fix-seed42/attempt_03/ |
| 特权蒸馏消融 | 同拓扑特权教师、无空间加权、瓶颈加输出蒸馏 | A_residual 26.6312 dB；T_priv 26.8034 dB；D_priv 26.5126 dB；D_priv_bottleneck_out 26.6562 dB，较 A 高 0.0250 dB | privileged_ablation/ 和 /root/gpufree-share/experiments/haze-distill-priv-ablation-seed42/ |
| 高容量教师 | 控制教师容量，检查 H 门控教师到 RGB 学生的蒸馏 | D_priv_strong 高于当前缓存下的 A_residual；T_priv_strong 宏 PSNR略低于同容量 T_rgb_strong | strong_teacher/ 和 /root/gpufree-share/experiments/haze-distill-strong-teacher-seed42/ |

## 高容量教师结果

各组 best checkpoint 均为第 8000 步，best 与固定 8000 步结果一致。PSNR/SSIM 按 G/L/S 子集报告。

| 组别 | 宏 PSNR / SSIM | G PSNR / SSIM | L PSNR / SSIM | S PSNR / SSIM | 清晰 MAE | 高 H MSE | 低 H MSE | 训练秒 | 峰值显存 GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_residual | 26.6312 / 0.90877 | 24.5724 / 0.93854 | 26.8747 / 0.84587 | 28.4466 / 0.94189 | 0.01937 | 0.008696 | 0.001623 | 复用 | 已有 |
| T_rgb_strong | 28.1727 / 0.92591 | 26.2085 / 0.95543 | 27.7071 / 0.861553 | 30.6026 / 0.96078 | 0.01271 | 0.005760 | 0.001092 | 912.6 | 1.60 |
| T_priv_strong | 28.0114 / 0.92488 | 26.3811 / 0.95331 | 27.1668 / 0.862274 | 30.4863 / 0.95860 | 0.01372 | 0.006272 | 0.001168 | 1002.2 | 1.69 |
| D_priv_strong | 27.1593 / 0.91319 | 25.2189 / 0.93994 | 27.0227 / 0.852239 | 29.2363 / 0.94722 | 0.01499 | 0.008040 | 0.001375 | 581.4 | 1.50 |

D_priv_strong 相对 A_residual 宏 PSNR +0.5280 dB。G/L/S PSNR 差值依次为 +0.6465、+0.1480、+0.7897 dB。清晰输入 MAE 和高 H 区域 MSE 均低于 A_residual。本轮通过预设数值门槛，宏增益超过 +0.20 dB 且高 H 区域 MSE 低于 0.008696。

这仍是单种子开发集筛查，不支持统计显著性或稳定泛化结论。T_priv_strong 比 T_rgb_strong 低 0.1613 dB，因此当前学生增益不能单独归因于 H 的独特贡献。强 RGB 教师蒸馏对照见下文归因结果。

## 强教师归因对照

四个学生的对比使用像素校验后的同一缓存，评价均为 983 对开发数据。新增两组共享冻结 RGB 教师、初始化、损失系数、增强轨迹和可靠性掩膜规则。H 空间权重是唯一训练变量。

| 学生 | 宏 PSNR / SSIM | G PSNR / SSIM | L PSNR / SSIM | S PSNR / SSIM | 清晰 MAE | 高 H MSE | 低 H MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_residual | 26.6312 / 0.90877 | 24.5724 / 0.93854 | 26.8747 / 0.84587 | 28.4466 / 0.94189 | 0.019374 | 0.008696 | 0.001623 |
| D_rgb_strong | 27.3585 / 0.91276 | 25.2728 / 0.94122 | 27.1691 / 0.84674 | 29.6336 / 0.95032 | 0.014979 | 0.007111 | 0.001295 |
| D_rgb_hweight | 27.3577 / 0.91288 | 25.2780 / 0.94144 | 27.1705 / 0.84691 | 29.6246 / 0.95029 | 0.015102 | 0.007141 | 0.001294 |
| D_priv_strong | 27.1593 / 0.91319 | 25.2189 / 0.93994 | 27.0227 / 0.85239 | 29.2363 / 0.94722 | 0.014989 | 0.008040 | 0.001375 |

- `D_rgb_hweight − D_rgb_strong` 在 best 与固定 8000 步均为 −0.0008 dB。G/L/S 变化为 +0.0052 / +0.0014 / −0.0090 dB，清晰 MAE 增加 0.000123，高 H 区域 MSE 增加 0.000030。
- `D_priv_strong − D_rgb_strong` 为 −0.1992 dB。G 子集为 −0.0540 dB，高 H 区域 MSE 增加 0.000929。保持 H 权重、换用特权教师的对照 `D_priv_strong − D_rgb_hweight` 为 −0.1984 dB。教师端在 G 子集的 +0.1726 dB 未传到学生。
- `D_rgb_strong − A_residual` 为 +0.7273 dB。建议将 `D_rgb_strong` 固定为后续强对照，暂缓当前 H 配置的三种子正式确认。已有归因只覆盖这一套 H 用法及 seed42 开发筛查。[归因归档](strong_attribution/README.md)

## RGB-only 部署

导出目录为 /root/gpufree-share/experiments/haze-distill-strong-teacher-seed42/groups/D_priv_strong/exports/。best 学生参数量 934,275，输入为单个 RGB Tensor，采用 NCHW 连续内存。256×256、batch 1 测得 best 0.8450 ms、last 0.7782 ms，测时使用 50 次 warmup 和 200 次迭代且不含输入传输。Eager 与 TorchScript 最大绝对差为 1.19e-6。

PyTorch torch.jit.freeze 在内部卷积折叠断言时失败，验证通过的 traced 模型按未 freeze 版本保存。权重、H 估计器、缓存、逐步 trace 和检查点哈希见 artifact_manifest.json，文件本体留在持久卷。

## 论文可用中间产物

- 各轮 comparison_report.json 含逐图和内容组评价，供复算宏指标与区域结论。
- 各轮 protocol.json、COMPLETE.json 和失败记录保留方法、预算、选模规则和中断原因。
- topology_attempt03/ 的开发曲线，以及 strong_teacher/ 下每组 evaluation_history.json 可用于展示选择过程和结果走势。
- 大体积逐步 loss trace、权重与缓存留在云端。早期缓存结果和像素校验缓存结果不能混作同一对照。应将当前结论称为 seed42 开发筛查。

## 最新固定信息

基线 HEAD 为 d3b057966e5d59a0e6947a3b489c1e1f82c11d5b，分支 codex/haze-distill。强教师协议指纹为 d4ff4764dd460caa9ec65fb10e8f8e4e862c09189c81a354a5e4ab06f889679b8。配置 SHA256 为 721dc7937f1d34502135e38b44726c6812d71364ba840c65aee68f85d4ca276c。冻结 H portable 权重 SHA256 为 a94bd3c8db28358bc4743081fcc6bf4fd7ae263fa1fb68f380c777cce225bd800。
