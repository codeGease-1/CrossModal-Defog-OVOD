# CrossModal-Defog-OVOD

遥感去雾研究项目。当前工作是验证：**暗通道、局部绝对对比度、RGB 颜色差异 → 校正 → 动态加权 → 遮蔽图 H → RGB 去雾网络**。颜色差异不是经典 Color Attenuation Prior；H=1−t 是生成协议下的有效遮蔽，不是实测雾浓度。当前没有显式地物语义输入，亮度和纹理只作为内容特征。

## 先从这里开始

|目的|入口|
|---|---|
|第一次复现：按步骤检查环境、数据、训练、评估和单图推理|[复现 notebook](notebooks/reproduce_dehazing.ipynb)|
|终端执行同一流程|[复现说明](docs/guides/reproduce_dehazing.md)、[统一入口](tools/reproduce_dehazing.py)|
|看最新进展与结果|[2026-11-10 进度](docs/dehazing_progress_20261110.md)、[内部使用 H 实验](docs/rshaze_inside_results_20261110.md)|
|查目录与历史材料|[目录导航](docs/PROJECT_LAYOUT.md)、[历史文档索引](docs/INDEX.md)|
|云端工作位置、提交入口与旧工作树归档|[WORKSPACE.md](WORKSPACE.md)|

## 目前做到哪里

已建立 RGB 去雾骨干，并完成遮蔽图引导、冻结主体后修正、网络内部使用 H 的对照。**H 有空间提示作用，但目前两种新增接入方式都没有带来足够的额外收益。** 默认研究参考仍保留原 RGB 基线，不将先验方案描述为已经胜出。

以下全部是同一内容分组开发集的宏平均 PSNR，不能与历史测试成绩混比：

|方案|开发 PSNR / dB|
|---|---:|
|原 RGB 基线|26.8514|
|同一基线继续训练，照片信息对照|26.9290|
|同一基线继续训练，内部加入 H|26.9307|

H 版相对照片对照仅 +0.0017 dB，未达到预设 +0.10 dB 门槛。两版均为 seed42 的开发结果，不是新的独立确认；清晰输入、子集指标、完整推理成本及失败记录见报告。

原官方存储划分存在清晰像素重叠。本项目重新按解码后的清晰像素内容分组：6088 训练、983 开发、989 历史测试配对；这不是官方原划分，也尚未证明原景或地理独立。989 测试组已经曝光，后续不再用于挑方案。复现 notebook 默认只训练/评估训练和开发组，不自动重跑历史测试。

## 快速开始

在 Linux + NVIDIA CUDA 环境中，从包含本次更新的提交克隆项目；数据和权重不随 Git 下载。测试环境是 Python 3.11.13、PyTorch 2.7.1+cu128、CUDA runtime 12.8、RTX4090。先安装适配设备的 CUDA 版 PyTorch，再安装轻量复现依赖，避免替换为 CPU 版：

~~~bash
git clone https://github.com/codeGease-1/CrossModal-Defog-OVOD.git
cd CrossModal-Defog-OVOD
python -m pip install -r requirements-reproduce.txt
python tools/reproduce_dehazing.py doctor
python tools/reproduce_dehazing.py smoke --work-dir /你的持久卷/全新快速检查目录
~~~

快速检查使用独立合成图片，仅验证流程，不产生论文性能结论。完整复现需要自行下载 [RSHaze+ 官方压缩包](https://zenodo.org/records/13837162)，并按 notebook 配置路径、校验压缩包、生成缓存、重新分组、从零训练四种对照，再运行两个后续实验。全流程需要 GPU、较长训练时间和足够磁盘空间；建议至少预留 40 GB，不会自动购买资源或下载私有权重。

已有权重可直接用单图入口：

~~~bash
python scripts/dehazing_inside_tools/predict.py --weights /你的权重/best.pth --image /你的输入/hazy.png --output /新输出/dehazed.png --device cuda
~~~

上述入口仅用于内部 H / 照片对照权重；原 RGB/四模式模型使用 scripts/dehazing_tools/predict.py，成品小修正模型使用 scripts/dehazing_refine_tools/predict.py。格式和完整示例见复现说明。

## 文件保留与历史

主项目只保留一个 Git 工作入口。源码在 src/、scripts/，配置在 configs/，新读者从 notebooks/ 与 docs/guides/ 开始；experiments/ 保存必要的完整数值和失败证据。数据、best/latest、图片、缓存、完整重复源码快照保存在项目外持久网盘，不入 Git。

冻结源码不为整理目录而移动或改写；旧 notebook、旧配置、旧报告仍按原路径保留用于溯源，**不是本轮复现入口**。原 README 原字节保存在 [历史首页](docs/history/README_before_reproduction_20261110.md)。2026-11-02 的遮蔽估计器结果与今天的去雾网络结果是两个任务，不能混用指标。历史测试和归档哈希按对应冻结版本核验。

研究边界与协作规则见 [AGENTS.md](AGENTS.md)。代码与数据许可分别核对；Git 中没有再分发 RSHaze+ 数据。
