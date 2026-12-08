# RSIIQA · IQA/VQA 科研 Agent

RSIIQA 面向图像质量评估（IQA）和视频质量评估（VQA）。输入研究问题、可用数据与算力预算，产出可追溯的论文证据、模型结构卡、可执行的对照实验、独立计算的评估指标，以及基于结果的下一轮实验方案。

仓库实现了可运行的论文检索、模型证据提取、实验规划、训练与断点恢复、验证集迭代和独立测试集评估。自带 NumPy 的 IQA/VQA 合成特征演示，以及真实图片和视频的输入适配器。

## 快速运行

在 macOS 或 Linux 上使用 Python 3.9 以上版本。演示只依赖 NumPy。

```bash
python3 -m pip install -e .
python3 -m rsiiqa demo --workdir .runs/demo-image
python3 -m rsiiqa demo --modality video --workdir .runs/demo-video
python3 -m unittest discover -s tests -v
```

演示从 JSON 配置和样本清单开始，训练均值聚合与注意力聚合模型，做两轮验证集搜索，再用三个复验种子生成盲测预测。演示数据使用已知局部质量信号构造，适合检验闭环和数值计算。

在一个新目录试验断点恢复。第一条命令在两轮后有意暂停，退出码为 75。第二条命令读同一检查点，按原种子继续。

```bash
python3 -m rsiiqa demo --workdir .runs/resume --pause-after-epochs 2
python3 -m rsiiqa demo --workdir .runs/resume
python3 -m rsiiqa status --workdir .runs/resume/study
```

## 运行真实数据

安装真实数据依赖 `python3 -m pip install -e '.[media,papers,dino]'`。在 [koniq.json](examples/koniq.json) 中配置训练清单、本地 DINOv2 仓库和 ViT-S/14 权重路径。编码器从干净的本地 Git checkout 加载，权重与源码版本写入记录。

```bash
python3 -m rsiiqa prepare-koniq \
  --metadata /data/metadata/koniq10k_distributions_sets.csv \
  --images /data/KonIQ/1024x768 --out .runs/koniq-data

python3 -m rsiiqa research --config examples/koniq.json --out .runs/koniq-research.json
python3 -m rsiiqa run --config examples/koniq.json --workdir .runs/koniq
python3 -m rsiiqa finalize --workdir .runs/koniq --labels .runs/koniq-data/test_labels.csv
```

视频使用 [video.json](examples/video.json)。输入 CSV 列为 `video,mos,split,group_id`，其中 `video` 是相对视频根目录的文件路径，`split` 取 `train`、`val` 或 `test`。同一源视频的多个版本应使用同一个 `group_id`。适配器固定采样帧和局部块，提取清晰度、亮度等特征及相邻采样帧的变化，再训练视频 MOS 回归头。也可配置 DINOv2 提取局部特征。KoNViD-1k 或 LSVQ 的切分由数据准备阶段指定。

```bash
python3 -m rsiiqa prepare-vqa \
  --metadata /data/vqa-split.csv --videos /data/videos --out .runs/vqa-data
python3 -m rsiiqa run --config examples/video.json --workdir .runs/video
python3 -m rsiiqa finalize --workdir .runs/video --labels .runs/vqa-data/test_labels.csv
```

如果已有冻结编码器输出，可用 `encoder.kind=features`，每个样本对应数值型 `.npy` 矩阵 `[patches, feature_dim]`。输入清单使用 `id,path,split,group_id,mos`，测试样本的 `mos` 留空。测试分数保存在独立的 `id,mos` 文件中，只传给 `finalize`。

### 论文检索和实验规划

- 配置 `research.providers` 为 `arxiv`、`semantic_scholar` 中的一项或两项。空列表使用本地论文目录。在线检索失败会记录失败原因并保留本地证据。Semantic Scholar 可通过 `SEMANTIC_SCHOLAR_API_KEY` 配置认证。
- `research.full_text_limit` 大于零时下载和解析限定篇数的 arXiv PDF。开启 `inspect_github` 后，程序从论文正文或摘要查找 GitHub 仓库，记录提交 SHA，并定位模型源码声明。未能解析的结构字段保留为空。访问源码只进行文本读取。
- `research.planner` 支持按候选顺序运行的 `grid`、按验证结果调整的 `rules`、以及兼容 Chat Completions 的 `llm`。LLM 接收论文摘要、候选集合和验证集汇总。通过 `RSIIQA_LLM_MODEL`、`RSIIQA_LLM_BASE_URL`、`RSIIQA_LLM_API_KEY` 配置模型。程序校验所选候选、引用和假设，再提交训练。
- 当前候选空间包含共享 patch 回归头的均值池化、可学习加权池化及不同门控正则强度。对不同规划器，可用相同数据、候选和预算创建各自工作目录，再用 `python3 -m rsiiqa compare --left STUDY_A --right STUDY_B` 汇总实际试验成本和收益。

| 工作目录产物 | 内容 |
| --- | --- |
| `study.json`、`research.json` | 输入指纹、运行环境、检索状态、论文证据与结构卡 |
| `plans/`、`runs/`、`events.sqlite3` | 假设、实验规格、预测、每轮训练检查点和事件日志 |
| `frozen.json`、`ready.json` | 最终候选、预注册种子、测试预测及校验摘要 |
| `final_report.json` | 复算的 SROCC、PLCC、MAE、RMSE，逐种子配对差及汇总 |

训练使用 NumPy 优化共享回归头和门控权重。配置 DINOv2 后，CUDA 用于冻结编码器的特征提取。每次训练预算以秒为单位，最终复验种子在筛选前确定。使用预计算特征时延迟是回归头耗时，媒体模式报告实测特征提取耗时与回归头耗时之和。

## 开源起点

| 项目 | 可复用的能力 | RSIIQA 的用法 |
| --- | --- | --- |
| AI Scientist-v3（Apache-2.0） | 编排 Codex 等编码 Agent，支持实验迭代、消融和隔离环境中的最终评估。 | 作为主要执行架构参考。借鉴任务定义、实验产物和独立评估。 [代码](https://github.com/SakanaAI/AI-Scientist-v3) · [流程文档](https://github.com/SakanaAI/AI-Scientist-v3/blob/main/docs/pipeline.md) |
| AutoResearchClaw（MIT） | 从真实论文 API 检索，到实验设计、沙箱运行、结果分析与方案调整。 | 作为全流程对照。重点参考文献筛选和结果驱动的继续、微调、换方向决策。 [代码](https://github.com/aiming-lab/AutoResearchClaw) · [论文](https://arxiv.org/abs/2605.20025) |
| Feynman（MIT） | 文献综述、论文与公开代码对照审查、复现计划和有预算的实验迭代。 | 作为文献和结构分析的起点，先复用审查流程及输出字段。 [代码](https://github.com/Companion-Inc/feynman) · [实验循环](https://feynman.is/docs/workflows/autoresearch/) |
| Outerloop（Apache-2.0） | 指定可改路径、计算预算与评估命令，对候选和基线独立重测，记录失败尝试。 | 参考评估器如何与实验修改隔离，以及何时接受一项改动。 [代码](https://github.com/outerloop-science/outerloop) |
| Microsoft R&D-Agent（MIT） | 将假设、实现、运行与反馈组织成机器学习工程循环，有 MLE-bench 评测入口。 | 参考训练任务和评估反馈的接口。 [代码](https://github.com/microsoft/RD-Agent) |
| DeepScientist（Apache-2.0） | 用 Git 仓库和分支保留不同研究路径，支持暂停、接管和跨会话保留实验发现。 | 参考实验状态恢复和失败记录。 [代码](https://github.com/ResearAI/DeepScientist) |
| ARIS（MIT） | 可在 Codex 等环境使用的研究工作流，覆盖选题、文献和实验执行。 | 作为低成本人工监督对照。 [代码](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) |

第一版采用一个 Python 工作流来连接论文证据、训练任务和独立评估。实验接口保持与框架解耦，便于用同一个任务比较 RSIIQA 与外部 Agent。IQA 参考 PyIQA 的模型、训练配置和评分约定，VQA 参考 FAST-VQA 的采样和训练入口。两个领域仓库的现行许可证均含非商业条款，项目记录上游版本和使用条件。 [PyIQA](https://github.com/chaofengc/IQA-PyTorch) · [PyIQA 许可证](https://github.com/chaofengc/IQA-PyTorch/blob/main/LICENSE) · [FAST-VQA](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA) · [FAST-VQA 许可证](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA/blob/dev/LICENSE)

## 工作流与产物

```mermaid
flowchart TD
    A[检索论文与仓库] --> B[核对模型结构]
    B --> C[定义对照实验]
    C --> D[执行训练与保存检查点]
    D --> E[独立计算验证指标]
    E --> F{还有预算且值得继续？}
    F -->|继续| C
    F -->|收敛或预算耗尽| G[冻结候选并完成测试集验收]
```

| 环节 | 首版产物与约定 |
| --- | --- |
| 论文检索 | 用 `image quality assessment`、`video quality assessment` 及任务同义词查询 arXiv 和 Semantic Scholar。以 DOI、arXiv ID 与规范化题名去重，记录检索日期和查询式。VQA 检索按视频质量任务筛选。 |
| 结构分析 | 每个模块记录论文页码或图表、仓库提交、配置、代码符号、输入输出形状与缺失证据。把论文宣称、源码确认和实际运行验证分别标记。 |
| 计划与运行 | 实验规格声明假设、证据、基线、唯一改动、数据切分、随机种子和 GPU 时间上限。训练执行器落盘配置、代码版本、预测、日志和状态。检查点包含训练轮次、模型、优化器和随机状态，恢复时沿用同一运行记录。 |
| 评估与迭代 | 独立评估器用保存的预测和固定标签计算指标，计算过程记录切分与版本。Agent 从验证结果提出继续、停止或换假设，记录理由和失败尝试。测试标签由评估器保管，最终指标在冻结方案后统一生成。 |

### 论文与代码对照样例

FAST-VQA 论文介绍网格内的局部块采样和时序对齐。作者仓库的 KoNViD-1k 微调配置启用 `fragments` 分支，每帧以 7 × 7 个 32 × 32 块组成 224 × 224 输入，并配置每段 32 帧、采样步长 2。`get_spatial_fragments` 负责拼块，`DiViDeAddEvaluator` 将 `swin_tiny_grpb` 映射到视频骨干，再交给 `VQAHead` 产生质量分数图。骨干与裁剪参数来自固定提交中的配置，视频级指标计算还需追踪调用入口。 [论文](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/1225_ECCV_2022_paper.php) · [配置](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA/blob/8db452e2caa5d5d4da507bcf577c19b8114f2ebd/options/finetune/fast-b/konvid.yml#L15-L62) · [采样](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA/blob/8db452e2caa5d5d4da507bcf577c19b8114f2ebd/fastvqa/datasets/fusion_datasets.py#L25) · [模型](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA/blob/8db452e2caa5d5d4da507bcf577c19b8114f2ebd/fastvqa/models/evaluator.py#L46) · [回归头](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA/blob/8db452e2caa5d5d4da507bcf577c19b8114f2ebd/fastvqa/models/head.py#L17-L37)

该配置的训练和验证最初引用同一份标签清单。在启用 `split_seed` 时，训练入口从该清单生成分开的两组样本，并分别写回运行时配置。因此结构卡同时记录配置声明和运行时覆盖。 [切分与训练入口](https://github.com/VQAssessment/FAST-VQA-and-FasterVQA/blob/8db452e2caa5d5d4da507bcf577c19b8114f2ebd/split_train.py#L358-L375)

## 第一项研究任务

**在固定局部视图与计算预算下，可学习的 patch 聚合能否提高真实失真图片的质量排序？**

首个对照借鉴 WaDIQaM 的局部分数与权重联合学习，用来验收从文献证据到实测结果的流程。 [论文](https://arxiv.org/abs/1612.01697)

| 项目 | 实验协议 |
| --- | --- |
| 数据 | KonIQ-10k 的标准训练、验证和测试划分及官方 MOS。固化样本清单与版本哈希。 [数据集](https://database.mmsp-kn.de/koniq-10k-database.html) · [切分清单](https://github.com/subpic/koniq/blob/master/metadata/koniq10k_distributions_sets.csv) |
| 基线 | 每张图在固定网格位置取 4 个 224 × 224 的局部视图，使用冻结的 DINOv2 ViT-S/14 提取特征，经共享回归头得到各 patch 分数，并取均值。 [编码器](https://github.com/facebookresearch/dinov2) |
| 候选 | 保持输入视图、编码器、回归头、损失、训练预算和种子一致。第一轮仅将均匀聚合改为由 patch 特征预测的归一化加权聚合。下一轮由 Agent 根据验证结果提出单变量调整或停止。 |
| 模型指标 | 验证集 SROCC 用于比较候选，PLCC 作为补充。记录单张推理 p95 延迟及运行条件。冻结最终候选后，用三组预先约定的复验种子配对重训基线和候选，然后统一计算测试集指标，保留每组指标和失败原因。 |
| Agent 验收 | 从检索证据生成实验计划，执行基线和至少两轮有依据的候选尝试或说明停止条件。从一次人为中断中恢复训练。由独立脚本根据预测复算指标，最终报告能追溯到证据、运行配置和原始产物。 |

第二阶段复用同一套实验接口，在 KoNViD-1k 或 LSVQ 对 FAST-VQA 的帧间隔或片段数做单变量对照。后续再接入 UGC 流畅度三分类，用流畅度标签和静态字幕、运动背景等场景切片单独验收。

RSIIQA 的 Agent 评估借鉴 PaperBench 的细粒度复现标准，把文献证据、结构核对、训练成功、指标复算和实验迭代分别评分。另用相同候选次数、算力预算和固定切分比较人工预设搜索与 Agent 决策，记录可复跑率、结果可信度与单位算力取得的验证收益。 [PaperBench](https://openai.com/index/paperbench/)
