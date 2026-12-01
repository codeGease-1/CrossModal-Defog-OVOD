# haze-distill 后续实验归档

更新时间为 2026-12-02。本目录集中索引阶段一之后的 seed42 研究轮次、协议、开发集指标、训练曲线和失败记录。各轮原始实验仍保留在 JuiceFS 持久卷 /root/gpufree-share/experiments/，文件没有移动或覆盖。

## 文件导航

- README.md 汇总归档结构。
- seed42_research_summary.md 汇总阶段演进、最新结果和论文可用中间证据。
- artifact_manifest.json 记录纳入 Git 的文件哈希，以及留在云端的关键权重、缓存和训练轨迹路径与哈希。
- initial_abcd/ 保存早期四组筛查的报告、协议、逐图指标和完成状态。
- feature_fix/ 保存特征损失修复试验、梯度校准和失败记录。
- topology_attempt03/ 保存拓扑对照、缓存核验、开发曲线和源码指纹。
- privileged_ablation/ 保存特权蒸馏消融、延迟审计和失败记录。
- strong_teacher/ 保存高容量教师结果、逐图及分组评价、开发曲线、导出摘要和失败日志。

- [strong_attribution/](strong_attribution/README.md) 保存强 RGB 教师的均匀与 H 加权归因对照、逐次评价、训练曲线和预检记录。

## 完整产物保管位置

训练权重、latest 恢复点、数据缓存、逐步 trace、源快照和 RGB-only TorchScript 保留在 /root/gpufree-share。完整路径和关键文件 SHA256 见 artifact_manifest.json。RSHaze+ 使用训练 6088 对和开发 983 对。已曝光的历史测试 989 对没有用于训练、选模或评价。

H=1-t 按项目协议解释为有效遮蔽提示图，不称为实测大气雾浓度。RSHaze+ 是配对构造数据，本轮结果不能单独证明真实大气雾泛化或地理独立。
