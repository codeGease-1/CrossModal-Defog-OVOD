# 强教师归因对照（seed42）

两个学生均为 base=24 纯 RGB 残差模型，使用同一份 base=48 RGB 教师权重、初始化、训练轨迹及损失系数。唯一训练改动是瓶颈特征和输出软标签两处的空间权重。两组均训练 8000 步，最优检查点均在第 8000 步。清晰恒等样本的两项蒸馏损失均置零，像素主损失保持全图均匀。

- 总表、分组指标、成对差值和开发曲线见 [比较表](detailed_comparison.csv)、[差值](attribution_deltas.json)、[每千步曲线](training_curves.csv)和[报告](attribution_summary.md)。
- 逐图、逐内容组、清晰输入及高低 H 区域统计见 [各组评价](groups/)。三个子集先各自按清晰内容组平均，再等权汇总。
- 冻结输入和产物的 SHA256 见 [云端清单](cloud_artifact_manifest.json)。采样步的瓶颈权重分位数和可靠掩膜覆盖率见 [权重统计](weight_statistics.json)。训练细节见 [配置](config.json)、[协议](protocol.json)和[日志](run.log)。 准确运行的入口、配置和汇总脚本另存于 [source/](source/)。第 8000 步 H 权重 q05/q50/q95 为 0.894/0.994/1.113。
- attempt_01 在预检后发现均匀分支引用了缺失的 H 张量尺寸，优化器更新数为零。正式训练记录在 attempt_02。[原预检记录](attempt_01/preflight_note.md) · [成功预检](preflight.json)

## 复现

在已核验持久卷上的工作树运行 `python scripts/haze_distill/run_strong_attribution_seed42.py --config <新配置绝对路径> --mode preflight`，通过后用 `--mode run`。以归档的运行配置为模板，将 `experiment_root` 指向持久卷下一个新的空目录，保留其余输入。归档汇总脚本指向原 attempt_02，重算汇总时应在新目录操作。原始检查点、逐步轨迹和冻结输入保存在 `/root/gpufree-share/experiments/haze-distill-strong-attribution-seed42/` 及清单记录的路径。

## 配置选择

`D_rgb_strong` 为本次内容组宏 PSNR 最高的学生，比 `A_residual` 高 0.7273 dB。相同教师下增加 H 权重使宏 PSNR 变化 −0.0008 dB，宏 SSIM 增加 0.000116，高 H 区域 MSE 增加 0.000030。这个单种子筛查支持将均匀强 RGB 教师蒸馏锁定为后续对照，当前 H 配置暂缓三种子正式确认。纯 RGB 强教师和可靠输出蒸馏的各自贡献仍需单独消融。
