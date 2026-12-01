# Haze-distill A–D seed42 匹配训练报告

本轮是 RSHaze+ 开发集上的单种子筛查结果。历史已曝光的 989 个测试配对未读取、未用于选模，也未作为新的确认集。

## 固定协议

- seed 42，8000 次优化器更新，batch 8，裁块 256×256。
- AdamW，初始学习率 0.0003，CosineAnnealingLR T_max=8000，eta_min=1e-06，梯度裁剪 1.0。
- 像素损失为全图均匀 Charbonnier + 0.05 × edge loss。
- B/C/D 的蒸馏系数为 0.1，层顺序与 {'encoder_half': 1.0, 'bottleneck_quarter': 1.0, 'decoder_half': 1.0}。
- A 为纯 RGB 全图重建，B 为均匀清晰教师特征模仿，C 为归一化匹配的灰度差对照，D 为冻结 H 的归一化空间加权特征模仿。

## A–D 结果

|方法|best步数|best宏PSNR|best宏SSIM|best清晰输入MAE|best高H区域MSE|best低H区域MSE|8000步宏PSNR|8000步宏SSIM|单组耗时(min)|峰值显存(GB)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A RGB uniform reconstruction|7000|19.480365|0.837210|0.020532|0.04873587|0.00739864|19.333266|0.835576|8.62|0.819|
|B uniform clean-teacher feature imitation|3000|17.935539|0.819631|0.030986|0.06844862|0.01011862|17.135387|0.814152|9.45|1.105|
|C normalized matched grayscale-difference control|3000|17.979222|0.820592|0.031681|0.06777701|0.00996181|17.173329|0.814855|7.56|1.108|
|D normalized three-prior H weighting|3000|17.944705|0.819973|0.030844|0.06818380|0.01007226|17.154649|0.814479|8.04|1.111|

## 子集宏 PSNR

|方法|best G|best L|best S|8000步 G|8000步 L|8000步 S|
|---|---:|---:|---:|---:|---:|---:|
|A|23.920569|16.830692|17.689833|23.992109|16.336029|17.671659|
|B|20.804601|14.670634|18.331382|22.154192|13.837066|15.414902|
|C|20.811459|14.740439|18.385767|22.170445|13.819564|15.529977|
|D|20.818574|14.691766|18.323775|22.163938|13.834619|15.465389|

## 成对差值

|口径|B−A|D−B|D−C|
|---|---:|---:|---:|
|best|-1.544826|0.009166|-0.034516|
|8000步|-2.197879|0.019262|-0.018680|

## 方法与成本说明

All four students use the same initialization and pre-generated training trace. B/C/D share teacher, projection initialization, layers, and coefficients.
- D 的 H 只由冻结估计器从有雾 RGB 生成，训练时停止梯度。清晰目标只参与配对像素损失和教师特征提取。部署导出模型只含 RGB 学生主体。
- 高 H/低 H 区域 MSE 在离线开发评价阶段使用同一份冻结 H 和图内 16×16 平均池化后的四分位掩膜。
- 训练样本轨迹 SHA256 为 5bcb7abaaeee677eecba545437b8ac4eabb58ccf8316fdbf25c8daa916ba5694。开发 H 离线缓存 SHA256 为 a9f2b6be9754f037ff16494ae78f1b63772a2d81d3636fb487064eec2c248b1d。
- H 估计器 SHA256 a94bd3c8db28358bc4743081fcc6bf4fd7ae263fa1fb68f380c777cce25bd800，清晰教师 SHA256 3441b670738e862348f7c5657fc2cd5b67f3cbb373936fdeabe4b9e61b34495b。

## 多种子复验判断

If D-B and D-C are positive at best and step 8000, with consistent G/L/S direction and no clear-input damage, continue to multi-seed replication.

## 复现

cd /root/gpufree-share/worktrees/CrossModal-Defog-OVOD-haze-distill
python -u scripts/haze_distill/run_abcd_seed42.py --config scripts/haze_distill/config_abcd_seed42.json --prepare
python -u scripts/haze_distill/run_abcd_seed42.py --config scripts/haze_distill/config_abcd_seed42.json --run
