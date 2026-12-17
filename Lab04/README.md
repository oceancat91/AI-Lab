# Lab04 · Multi30k 德译英

本实验用固定向量 GRU、带注意力的 GRU 和自建 Transformer 翻译德语图像描述。第一轮保留全部七组 8 轮对照。第二轮从相同的第 8 轮状态出发，研究训练时长、标签平滑和解码长度惩罚，另用三种随机种子和两种词表检验结果的敏感性。完整的训练记录、验证选择和逐句预测可在仓库查看。

[实验报告](report.pdf) · [实验仓库](https://github.com/oceancat91/AI-Lab/tree/main/Lab04) · [首轮报告存档](https://github.com/oceancat91/AI-Lab/blob/48c5265c5d136ee254d228432118baf984750fd5/Lab04/report.pdf) · [首轮记录](https://github.com/oceancat91/AI-Lab/tree/main/Lab04/results) · [第二轮记录](https://github.com/oceancat91/AI-Lab/tree/main/Lab04/results/optimization)

## 两轮测试结果

两轮使用同一批 1,000 条测试句。首轮使用 8 轮模型和宽度 4、长度惩罚 0.6 的束搜索。第二轮保留原词表和参数量，按 1,014 句验证集的 BLEU-4 选定以下配置。增益按未舍入的数值计算。

| 模型 | 第二轮设置 | 首轮 BLEU-4 | 第二轮 BLEU-4 | 增益的 95% 配对区间 | 第二轮 ROUGE-L | 第二轮 BERTScore F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 注意力 GRU（R1） | 20 轮，标签平滑 0.1，长度惩罚 0.6 | 22.03 | 28.58 | [5.72, 7.44] | 0.5984 | 0.7632 |
| Transformer（T0） | 20 轮，普通交叉熵，长度惩罚 1.0 | 25.41 | 28.82 | [2.62, 4.19] | 0.6206 | 0.7826 |

第二轮 T0 与 R1 的测试 BLEU-4 相差 0.24 点。2,000 次配对抽样得到的差值区间为 [-0.66, 1.14]，只反映测试句的抽样波动。20 轮实验只用种子 42，三种子对照覆盖 8 轮。固定第 8 轮 T0，键值缓存使本机整套验证集的平均解码时间从 20.34 秒降至 5.44 秒，译文逐句一致。

## 安装

从含有 `code/` 的目录运行所有命令。实测环境为 Windows、Python 3.11、CPU 版 PyTorch 2.5.1（FP32），每个计算进程使用 4 个线程。`requirements.txt` 列出 Python 包版本。以下命令使用这些包在 conda 中的名称。

```shell
conda create -n lab4-seq2seq --override-channels -c pytorch -c conda-forge python=3.11 pytorch::pytorch=2.5.1=py3.11_cpu_0 pytorch::cpuonly numpy=1.26.4 sentencepiece=0.2.3 sacrebleu=2.5.1 transformers=4.46.3 huggingface_hub=0.36.0 bert_score=0.3.13 matplotlib-base=3.11.2 requests=2.34.2 pypdf=7.2.0
conda activate lab4-seq2seq
```

从 GitHub 克隆的版本还可用 `conda env create -f environment.yml` 创建环境。同平台可用 `conda create -n lab4-seq2seq --file environment-lock.txt` 安装锁定的构建。

## 从提交包复现

解压后直接执行以下命令，按顺序完成两轮训练、验证选模、测试和绘图。

```shell
python code/run.py --optimize
```

首次运行会下载固定版本的 [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k) 和约 1.63 GB 的 [DeBERTa 权重](https://huggingface.co/microsoft/deberta-large-mnli)。原始数据、分词器和模型写入 `cache/`，指标和图表写入 `results/`。完整运行包含多次从头训练和语义评分。可先执行以下两条命令，分别做快速检查和继续训练。

```shell
python code/run.py --through 2 --optimize
python code/run.py --start 3 --optimize
```

## 从 GitHub 仓库复现

仓库已保存两轮结果。完整复现需要课程提供的原版 `实验报告模板.tex`，请将它放在 `Lab04/` 下的 `report.tex` 旁，保持文件内容和换行符不变。脚本会核对模板的 SHA256。精简提交包的运行流程无需模板。

在 `Lab04/` 执行 `python code/run.py --fresh --optimize`。终端会打印新建的 `tmp/lab4-repro-*/` 目录，后续恢复和复核命令从该目录运行。省去 `--optimize` 可单独复现首轮。

## 阶段与恢复

- 阶段 0–2 记录软件环境，核对官方原始划分，训练联合 BPE，检查参数量、掩码、因果关系、解码停止和指标计算。官方训练、验证、测试样本数依次为 29,000、1,014、1,000。开启第二轮后另行检查父束缓存、平滑损失和梯度、词表切换及配对评分。可用 `python code/test_optimization.py` 离线运行这四项检查。
- 阶段 3–4 训练 R0，随后训练 R1、R2、R1L、T0、T1、T0L。中断后使用 `python code/run.py --start 3 --optimize` 或 `--start 4`。脚本核对已有检查点、代码和数据指纹，从最近完成的轮次恢复。
- 阶段 5 先按验证 NLL 选轮，再比较七组贪心验证 BLEU-4，分别为两个家族选择解码方式。启用第二轮时，脚本接着训练新增对照并独立冻结验证选择。若已有 `results/selection.json`，使用 `python code/run.py --start 6 --optimize` 恢复第二轮训练、验证和后续评测。
- 阶段 6 依据冻结记录生成测试译文。BLEU-1/2/4 使用 SacreBLEU 的 13a 分词、区分大小写和指数平滑。ROUGE-L 按同一分词计算逐句最长公共子序列 F1 后取平均。BERTScore 调用 `bert_score.score`，指定英文和 `microsoft/deberta-large-mnli`，使用默认第 18 层和默认评分设置，取逐句 F1 均值。
- 阶段 7 生成首轮损失、梯度、解码、注意力与逐词轨迹。第二轮生成延长训练的曲线、配对自助区间、分组结果及相同译例的前后对照。两轮测试已经完成时可用 `python code/run.py --start 7 --optimize` 恢复分析。

## 第二轮对照

`code/experiments.py` 从第 8 轮的权重、Adam 状态和随机状态分别恢复 R1 与 T0。普通续训和标签平滑 0.1 各至多 20 轮，连续 3 轮验证 NLL 未刷新最低值则停止。训练日志中的 `nll` 始终为未平滑损失，平滑分支的实际训练目标另记为 `objective`。三种子实验固定批次顺序，改变初始化和 dropout 随机流。2,048 项 BPE 与主词表使用相同的训练句对与样本分组。额外种子和词表仅作对照。

`code/optimize.py` 对原版、普通续训和平滑续训分别比较宽度 4、长度惩罚系数 0.6 和 1.0，按验证 BLEU-4 为每族选一组。`code/cached.py` 在保留原始全前缀解码的同时实现增量键值缓存。它检查重复与重排父束、验证全部子词和停止状态，再对两种实现预热并交错计时。若新候选出现差异，质量评估采用原解码结果。

第二轮的 R1 与 T0 训练按模型并发，复现入口默认串行运行，耗时会随硬件和同时运行的进程变化。每组的训练量、随机状态与评分标准均可从记录核对。

## 复核结果

从仓库 `Lab04/` 目录运行以下两条命令即可快速复核，无需模板。第一条离线运行四项优化测试。第二条获取官方参考，复算全部词面分数及记录的 BERTScore 均值。追加 `--semantic` 会重新加载指定骨干、逐条复算语义分数。

```shell
python code/test_optimization.py
python code/verify_results.py
```

放入课程原版模板后，可进一步核对两轮训练和评分文件，以及已发布报告的六行指标、页数和版本记录。

```shell
python code/audit_optimization.py --stage 7
python code/check_rigor.py --stage 8
```

- 首轮记录位于 `results/runs/`、`results/selection.json`、`results/test.json`，首轮四张图在 `results/figures/`。
- 第二轮位于 `results/optimization/`，其中 `runs/` 为逐轮记录，`validation/` 为全部候选，`selection.json` 为验证排名，`speed.json` 为缓存测速，`test.json` 与 `predictions/` 为测试汇总及逐句证据，`analysis.json` 与 `learning.pdf` 为配对对照和训练曲线。
- 仓库保留[报告源码](report.tex)和[编译入口](code/compile_report.py)。安装 Tectonic 后运行 `python code/compile_report.py`，输出位于 `tmp/tex/report.pdf`。放入课程原版模板后，可用 `python code/pack.py "tmp/学号_姓名_Seq2Seq.zip"` 生成本地归档。
