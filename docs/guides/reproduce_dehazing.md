# 从零复现去雾实验

配套交互入口：[分步 notebook](../../notebooks/reproduce_dehazing.ipynb)。运行位置是 Linux CUDA 服务器，Jupyter 内核使用同一个 Python 环境。首次使用先运行 doctor，再运行 smoke；smoke 分数不代表 RSHaze+。

## 1. 环境
实测 Python3.11.13、torch2.7.1+cu128、runtime12.8、NumPy2.2.6、Pillow11.0.0。先安装适配 GPU 的 PyTorch，复现依赖文件只安装数据/Notebook 部分，不自动替换 torch。历史其他任务用 requirements.txt，不必为去雾复现安装所有历史依赖。
~~~bash
python -m pip install -r requirements-reproduce.txt
python tools/reproduce_dehazing.py doctor
python tools/reproduce_dehazing.py smoke --work-dir /持久卷/全新smoke目录
~~~

## 2. 准备真实数据
自行从 https://zenodo.org/records/13837162 获取 RSHaze+.zip，发布 MD5 为82a4d5f5d6eff35989a64bbf233fa65c。prepare 校验完整压缩包并拒绝路径穿越/符号链接，再解压、生成原生512 RGB uint8缓存与逐图哈希。压缩包、解压图像、缓存与权重都放项目外；建议40GB以上空闲。
~~~bash
python tools/reproduce_dehazing.py prepare --archive /持久卷/RSHaze+.zip --work-dir /持久卷/全新复现目录
~~~
复用已有缓存可在 baseline 增加 --native-cache /已有native缓存目录。缓存要求 train_manifest.json、test_manifest.json、archive_identity.json 和cache下四个npy；不能只拷贝权重，也不能把其他划分权重当独立对照。原缓存文件名中的test是原始存储区名，实际训练/开发访问由新内容组索引决定。

## 3. 从零训练基线
~~~bash
python tools/reproduce_dehazing.py baseline --work-dir /持久卷/全新复现目录
~~~
固定split_seed20261110、seed42；两种H估计器各2000更新，RGB、RGB估计H、固定三先验H、动态三先验H四个去雾模型各8000更新。训练集做标定，开发集选best。原始协议被保留，不直接运行会自动测试的历史 grouped/main；新包装入口只做到开发评估。输出grouped/source_snapshot、protocol、split_manifest、best/latest和完整训练记录。

## 4. 两个后续接入实验
~~~bash
python tools/reproduce_dehazing.py refinement --work-dir /持久卷/全新复现目录
python tools/reproduce_dehazing.py inside --work-dir /持久卷/全新复现目录
python tools/reproduce_dehazing.py summary --work-dir /持久卷/全新复现目录
~~~
refinement冻结主体，只训练两个7395参数的成品修正模块；inside让主体继续训练，加入两个568参数的内部调整模块，均有同大小的照片信息对照。H生成步骤不变。inside先检查H对剩余误差的提示；条件不满足就按协议停止，达到试验门槛才训练，seed42达全部采纳门槛才增加seed43/44。不要为了复现最高分跳过失败或强行增加预算。

复核脚本会保存完整参数及耗时、逐图指标、清晰输入和CPU/GPU检查。硬件、内核和依赖可能影响运行时间及小数位；不能把单个小数点后变化视为稳定优势。历史inside实现用原冻结基线26.8513976722作非退步参考；复现数据/分组/预算不得更换而沿用该门槛。新数据研究必须另定协议。

## 5. 单图推理
- grouped/models/rgb/best.pth等原四模式权重：scripts/dehazing_tools/predict.py --weights ... --image ... --output ... --device cuda
- refinement/models/prior/best.pth：scripts/dehazing_refine_tools/predict.py，同名参数。
- inside/models/prior_seed42/best.pth：scripts/dehazing_inside_tools/predict.py，同名参数。

输出路径使用新名称；CPU用--device cpu。三类权重格式不同，请用对应入口。只能加载自己训练或可信来源权重。推理只用有雾RGB和预测H，不用目标清晰图、真实t/A或oracle。

## 6. 阅读与恢复
看grouped/models/*/selected_development_summary.json、refinement/review/development_summary.json、inside/review/results.json及各history、COMPLETE、acceptance。Notebook也能离线读取experiments/中的已发布数值；这是复核记录，不是重新训练。
best是推理/选择权重，latest还含优化器和随机状态。默认新包装入口拒绝复用已有输出，避免覆盖冻结记录；不声称所有阶段都有自动命令行续训。恢复必须按匹配的冻结源码、配置和原恢复入口进行，不能绕过哈希检查。

已曝光989测试组不再用于选方案，默认流程没有测试评分。原景裁块归属不明，内容组独立不等于原景/地理独立；以上是可复现的开发实验，不是新确认。历史和最新入口区分见../PROJECT_LAYOUT.md。
