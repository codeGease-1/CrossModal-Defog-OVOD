# 当前唯一工作入口

云端日常工作目录：/root/gpufree-data/CrossModal-Defog-OVOD，分支v1-nocolab。
本地同步/提交目录：D:/Desktop/project/CrossModal-Defog-OVOD。

2026-11-10已将整合后的208项暂存改动迁回云端原主项目。七个实验工作树已完整封存并解除注册，Git现在只保留一个工作树。没有提交、推送、改写历史或删除实验数据。

旧工作树封存于/root/gpufree-data/experiment-archives/20261110-worktrees/snapshots/；每个目录仍保留原始文件，只有.git重命名为.git.worktree-pointer以避免被编辑器识别成另一个仓库。逐文件哈希、原始暂存索引、补丁和Git工作树管理信息备份位于归档根目录。历史报告中的旧源码路径可按同名目录映射到snapshots下；历史数值、协议和哈希未重写。

数据、best/latest恢复权重和实验输出仍位于/root/gpufree-data/dehaze-runs，路径未变。需要恢复冻结实验时使用对应输出目录中的source_snapshot及匹配配置，不用主目录新源码绕过哈希检查。

后续在唯一主项目维护源码，新实验用新的配置和输出目录隔离，不再为每轮实验自动增建工作树。冻结源码快照和旧输出保持只读。

进展入口：docs/dehazing_progress_20261110.md。
提交信息：docs/commit_message_dehazing_20261110.txt。用户检查暂存内容后自行执行git commit -F docs/commit_message_dehazing_20261110.txt，代理未提交或推送。
