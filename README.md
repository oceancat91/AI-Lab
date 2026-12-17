# AI-Lab

当代人工智能课程实验仓库。

## 目录结构

每个实验目录都有工作流程、执行规范和运行说明。Lab01–03 的脚本从各自的代码子目录运行。Lab04 按课程归档格式组织，从 `Lab04/` 运行 `code/` 内的脚本。

```
Lab01/                            实验一（文本分类）
├── AGENTS.md · WORKFLOW.md       实验级文档
└── lab1-text-classification/     代码、数据、产物、报告

Lab02/                            实验二（搜索算法）
├── AGENTS.md · WORKFLOW.md       实验级文档
├── 实验二要求_new.pdf
└── lab2-search/                  代码、产物、报告

Lab03/                            作业三（CIFAR-10 图像分类）
├── AGENTS.md · WORKFLOW.md       实验级文档
├── 当代人工智能作业三.pdf
└── lab3-image-classification/    代码、产物、报告

Lab04/                            作业四（Seq2Seq 德译英）
├── AGENTS.md · WORKFLOW.md       实验级文档
├── README.md · environment.yml   运行说明与 conda 环境定义
├── code/ · results/              训练、生成、评分与实测记录
└── report.tex · report.pdf       按课程 LaTeX 模板编译的报告
```

各实验相互独立，均自带环境定义与运行说明。

---

## Lab01 · 文本分类

代码和数据位于 `Lab01/lab1-text-classification/`，**脚本必须在该目录内运行**（内部使用相对路径）。
从该目录运行：

```powershell
Set-Location ./Lab01/lab1-text-classification
conda env create -f environment.yml
conda run --no-capture-output -n project1 python run_final.py
```

此命令使用仓库中已有的验证实验记录选择方案，并在全部有标签数据上重新训练。
需要从头完成数据探索、基线和对照实验时，按[完整运行说明](Lab01/lab1-text-classification/README.md)执行。

### Lab01 文件

- `Lab01/lab1-text-classification/`：12 个核心 Python 脚本、conda 环境定义、课程 CSV 和 `predictions.csv`。
- `Lab01/lab1-text-classification/results/logs/`：支撑模型比较的实验摘要、逐类指标及精简后的验证记录。
- `Lab01/lab1-text-classification/results/figures/`：实验图表。
- [报告内容](Lab01/lab1-text-classification/REPORT.md)和[报告 PDF](Lab01/lab1-text-classification/output/pdf/Lab1_report.pdf)。
- [工作规范](Lab01/WORKFLOW.md)｜[要求原文](Lab01/实验一要求.pdf)。

朴素贝叶斯和线性 SVM 是两个主要模型，逻辑回归和 MLP 作为已有对照保留。
清理移除了自检、文档生成、打包和模板脚本，保留实验从数据加载到训练、选参和预测所需的代码。
原始数据、预测、报告及算法实现保持原样。

当前选定方案为全文 TF-IDF（`sublinear_tf=True`）加 `LinearSVC(C=1)`，验证 accuracy 为 0.945047，
macro-F1 为 0.944995。这些是参与选参的验证结果；无标签测试集的真实成绩未知。

---

## Lab02 · 搜索算法

实验二实现 A* 寻路（迷宫、加权地形）、Minimax 与 Alpha-beta 剪枝（博弈树、宝藏分配综合题），
并完成题面要求的对照实验与稳健性检验。代码和数据位于 `Lab02/lab2-search/`，**脚本必须在该目录内运行**
（内部使用相对路径）。从该目录运行：

```powershell
Set-Location ./Lab02/lab2-search
conda env create -f environment.yml
conda run --no-capture-output -n lab2-search python run_q1.py   # 题目一
```

最小验证流程（四道题的期望输出 + 严谨性自检）：

```powershell
conda run --no-capture-output -n lab2-search python run_cases.py    # 用例指纹核对
conda run --no-capture-output -n lab2-search python run_q1.py       # Q1 最短步数 7
conda run --no-capture-output -n lab2-search python run_q2.py       # Q2 最小代价 7
conda run --no-capture-output -n lab2-search python run_q3.py       # Q3 根值 5
conda run --no-capture-output -n lab2-search python run_q4.py       # Q4 H=2→(T2,−1)、H=4→(T3,3)
conda run --no-capture-output -n lab2-search python check_rigor.py  # 自检：ERROR=0
```

### Lab02 文件

- `Lab02/lab2-search/`：18 个 Python 模块（`astar.py` 与 `game_tree.py` 是算法唯一实现入口）、
  conda 环境定义与锁文件、测试用例、证据与图表。
- `Lab02/lab2-search/cases/`：测试用例（带 sha256 指纹）。`pdf_examples/` 是 PDF 正文用例，
  `official/` 是预留的冗余接入位（当前为空）。
- `Lab02/lab2-search/results/logs/`：四题产物、对照实验与稳健性、创新实验、严谨性自检报告。
- `Lab02/lab2-search/results/figures/`：8 张报告用图（含目视验收记录）。
- [报告内容](Lab02/lab2-search/REPORT.md)｜[运行说明](Lab02/lab2-search/README.md)｜
  [工作规范](Lab02/WORKFLOW.md)｜[要求原文](Lab02/实验二要求_new.pdf)

---

## Lab03 · CIFAR-10 图像分类

实验三自行实现普通 CNN 与残差 CNN，完成数据加载、训练验证、测试评估和误分类分析，
并通过架构 × 数据增强的 2×2 对照比较泛化表现。输入为 32×32 RGB 图像，官方训练数据按类别划分为
45,000 张训练、5,000 张验证，归一化统计量仅在训练子集计算；两种网络共用三阶段卷积结构（通道 16/32/64）、
SGD 优化器和含预热的余弦学习率调度，固定种子 42、批大小 256，各训练 20 轮，增强采用随机裁剪与水平翻转，
配置与轮次由验证集选择、冻结后在官方 10,000 张测试图像上评估。代码和实验记录位于
`Lab03/lab3-image-classification/`，**脚本必须在该目录内运行**（内部则使用相对路径）。
从该目录运行：

```powershell
Set-Location ./Lab03/lab3-image-classification
conda env create -f environment.yml
conda run --no-capture-output -n lab3-image-classification python reproduce.py --mode full
```

此命令在 `Lab03/tmp/reproduction/` 下建立独立副本，依次完成数据下载与校验、实现自检、
四组训练、验证选模、测试评估和五张图的生成；首次运行需下载约 163 MiB 数据，
已有本地数据时可加 `--use-local-data`。新运行的图表经目视分析后可生成对应报告。

最小验证流程（已有结果的复核，环境创建后运行）：

```powershell
conda run --no-capture-output -n lab3-image-classification python -c "from data import download; download()"
conda run --no-capture-output -n lab3-image-classification python reproduce.py --mode audit
conda run --no-capture-output -n lab3-image-classification python check_rigor.py --stage 8
```

`audit` 复算数据划分、训练均值和标准差、逐样本预测指标，并重放四步合成数据训练；
`full` 执行完整 80 轮训练。分阶段命令与依赖锁文件的用法见[完整运行说明](Lab03/lab3-image-classification/README.md)。

### Lab03 文件

- `Lab03/lab3-image-classification/`：12 个 Python 脚本、conda 环境定义与锁文件。`data.py` 负责数据与增强，
  `models.py` 定义两种 CNN，`engine.py` 实现共享训练与评估，`run_pipeline.py` 提供分阶段入口，
  `reproduce.py` 提供完整复现与结果复核。
- `Lab03/lab3-image-classification/results/logs/`：划分与源码指纹、四组运行记录、选模记录、
  总体和逐类测试指标、独立环境复核及图像解码审计结果。
- `Lab03/lab3-image-classification/results/tables/`：`history_A.csv` 至 `history_D.csv` 的全部 80 轮记录、
  `comparison.csv` 四组比较、`per_class.csv` 逐类指标和 `test_predictions.csv` 的 10,000 行预测。
- `Lab03/lab3-image-classification/results/figures/`：五张报告用图，分别展示训练曲线、四组对照、
  混淆矩阵、误分类样本和 Grad-CAM，并有对应目视验收记录。
- [报告内容](Lab03/lab3-image-classification/REPORT.md)｜[报告 PDF](Lab03/lab3-image-classification/output/pdf/Lab3_report.pdf)｜
  [运行说明](Lab03/lab3-image-classification/README.md)｜[工作规范](Lab03/WORKFLOW.md)｜
  [执行规范](Lab03/AGENTS.md)｜[要求原文](Lab03/当代人工智能作业三.pdf)

四组最佳验证准确率分别为 A（普通 CNN，无增强）82.56%、B（普通 CNN，裁剪与翻转）84.84%、
C（残差 CNN，无增强）81.84%、D（残差 CNN，裁剪与翻转）85.72%。
数据增强在普通和残差 CNN 上分别提高 2.28、3.88 个百分点，完整结果见[四组比较记录](Lab03/lab3-image-classification/results/tables/comparison.csv)。

最终选定 D 的第 19 轮检查点，测试准确率为 **84.98%**（8498/10000），macro-F1 为 **0.848740**，
所有样本按官方标签计分，原始指标见[测试记录](Lab03/lab3-image-classification/results/logs/test_metrics.json)。
这些结果来自单次种子与划分；残差网络参数量为 75,786，普通 CNN 为 72,954，比较需同时考虑参数量差异。
下载数据与模型检查点保存在本地忽略目录中。课程提交渠道见[工作流程](Lab03/WORKFLOW.md)。

---

## Lab04 · Seq2Seq 德译英

实验四将 Multi30k 的德语图像描述翻译成英语，比较固定向量 GRU、带注意力的 GRU 和自建 Transformer。
沿用官方划分的 29,000 对训练句、1,014 对验证句和 1,000 对测试句，仅用训练集拟合德英联合 BPE 词表。
基线 GRU 和 Transformer 的[参数量](Lab04/results/invariants.json)分别为 355,392 和 365,568，相差 2.86%。
首轮七组模型固定种子 42、批大小 128，各训练 8 轮，比较注意力、双向编码、层归一化位置和学习率。
第二轮从注意力 GRU 和 Transformer 各自的第 8 轮检查点继续训练，比较标签平滑和束搜索长度惩罚，
另做随机种子与词表规模对照。两轮均按验证集结果选定系统，
再在同一测试集上计算 BLEU-1/2/4、ROUGE-L 和 BERTScore F1。

代码和实验记录位于 `Lab04/`，**脚本必须在该目录内运行**（内部使用相对路径）。
完整复现前，将课程提供的原版 `实验报告模板.tex` 放入 `Lab04/`，供脚本核对模板指纹。
从仓库根目录运行以下命令即可复现两轮实验。

```powershell
Set-Location ./Lab04
conda env create -f environment.yml
conda run --no-capture-output -n lab4-seq2seq python code/run.py --fresh --optimize
```

`--fresh` 在 `Lab04/tmp/lab4-repro-*/` 下建立独立副本，保留仓库中的原始记录。
首次运行会下载 Multi30k 和约 1.63 GB 的 `microsoft/deberta-large-mnli` 评分权重。
完整实验共训练 152 轮（首轮 56 轮，第二轮新增 96 轮），省去 `--optimize` 可单独复现首轮。

最小验证流程可在创建环境后从 `Lab04/` 运行，无需课程模板或重新训练。

```powershell
conda run --no-capture-output -n lab4-seq2seq python code/test_optimization.py
conda run --no-capture-output -n lab4-seq2seq python code/verify_results.py
```

第一条命令检查解码缓存、标签平滑、词表切换和配对评分。第二条命令获取官方参考译文，
复算六组系统的 BLEU、ROUGE-L 和已记录的逐句 BERTScore F1 均值。追加 `--semantic` 可重新计算语义分数。
放入原版模板后，运行 `conda run --no-capture-output -n lab4-seq2seq python code/check_rigor.py --stage 8`
可核对两轮实验记录、报告指标和页数。分阶段运行与断点恢复见[完整运行说明](Lab04/README.md)。

### Lab04 文件

- `Lab04/code/` 包含 21 个 Python 脚本。`models.py` 定义 GRU 和 Transformer，
  `train.py` 与 `experiments.py` 分别负责两轮训练，`generate.py` 和 `cached.py` 实现自回归解码与键值缓存，
  `evaluate.py` 统一评分，`run.py` 提供复现入口。
- `Lab04/results/` 保存首轮七组[训练记录](Lab04/results/runs/)、[验证选模](Lab04/results/selection.json)、
  [测试指标](Lab04/results/test.json)和[逐句预测](Lab04/results/predictions/)。
- `Lab04/results/optimization/` 保存第二轮十组[训练记录](Lab04/results/optimization/runs/)、
  [验证选模](Lab04/results/optimization/selection.json)、[测试指标](Lab04/results/optimization/test.json)、
  [逐句预测](Lab04/results/optimization/predictions/)和[配对分析](Lab04/results/optimization/analysis.json)。
- [首轮四张图](Lab04/results/figures/)展示损失、梯度与解码对照、注意力热图和逐词生成过程。
  [第二轮训练曲线](Lab04/results/optimization/learning.pdf)对比普通续训与标签平滑，另附[报告核对记录](Lab04/results/report_review.json)。
- [报告源码](Lab04/report.tex)｜[报告 PDF](Lab04/report.pdf)｜[运行说明](Lab04/README.md)｜
  [工作规范](Lab04/WORKFLOW.md)｜[执行规范](Lab04/AGENTS.md)｜[环境定义](Lab04/environment.yml)｜[依赖锁文件](Lab04/environment-lock.txt)

首轮采用宽度 4 的束搜索，注意力 GRU（R1）和 Transformer（T0）的测试 BLEU-4 分别为 22.03 和 25.41。
第二轮两者均训练至第 20 轮。R1 采用标签平滑 0.1 和长度惩罚 0.6，测试 BLEU-4 提高至 **28.58**。
T0 沿用普通交叉熵，长度惩罚调至 1.0，测试 BLEU-4 提高至 **28.82**。
T0 比 R1 高 0.24 点，2,000 次配对抽样得到的差值 95% 置信区间为 [−0.66, 1.14]，仅凭 BLEU-4 难以判定优劣。

固定第 8 轮 T0 和相同的束搜索设置，键值缓存将本机整套验证集的平均解码时间从 20.34 秒降至 5.44 秒，
加速 **3.74 倍**，1,014 句译文逐句一致，详见[测速记录](Lab04/results/optimization/speed.json)。
三种子对照仅覆盖 8 轮训练，20 轮结果来自种子 42。数据、分词器和模型权重均保存在本地忽略目录中。
