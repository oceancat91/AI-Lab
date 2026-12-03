# Lab04 · Multi30k 德译英

在相同预算下比较 GRU 和自建 Transformer。实验使用 Multi30k 官方的 29,000 / 1,014 / 1,000 对训练、验证、测试句子。七个训练配置比较注意力、双向编码、LayerNorm 位置与学习率，两个家族再比较三种解码方案。

[实验报告](report.pdf) · [LaTeX 源文件](report.tex) · [工作流程](WORKFLOW.md) · [实验规范](AGENTS.md)

本次共训练 56 轮。原始测试集上的优选 Transformer 得到 BLEU-4 25.41、ROUGE-L 0.5975、BERTScore F1 0.7604。带注意力的 GRU 分别为 22.03、0.5359 和 0.7203。完整对照和逐句分析见报告第 3–6 页。

## 查看与复核实测结果

所有命令从本目录运行。Windows 上的实验使用 Python 3.11、CPU 版 PyTorch 2.5.1，Python 依赖由 conda 管理。

```powershell
conda env create -f environment.yml
conda activate lab4-seq2seq
python code/check_rigor.py --stage 8
python code/verify_results.py
```

同平台可用 `conda create -n lab4-seq2seq --file environment-lock.txt` 精确安装实测构建。`requirements.txt` 列出相应 Python 包版本。阶段 8 检查可离线核对训练记录、模型选择、预测文件、图表和报告。第二个脚本获取固定修订的官方数据，按原序核对每条英文参考的摘要，重新计算三种 BLEU、ROUGE-L 及已保存的逐句 BERTScore F1 均值。需要重新运行指定语义评分模型时执行：

```powershell
python code/verify_results.py --semantic
```

## 从头训练、选模、测试与作图

```powershell
python code/run.py --fresh --through 7
```

脚本会在 `tmp/lab4-repro-*/` 建立独立实验目录，按阶段 0–7 顺序执行。首次运行需要下载公开数据和约 1.63 GB 的指定评分权重。日志实时输出轮次、损失和耗时。正式训练每组 8 轮，每轮覆盖全部 29,000 对句子。一次完整运行包含 56 轮翻译训练、验证解码、全测试集推理、语义评分和绘图。报告使用原模板，首次编译还需要取得 TeX 资源。

| 阶段 | 主要入口 | 记录 |
| --- | --- | --- |
| 0–2 | `environment.py`、`data.py`、`test_invariants.py` | 运行环境、原始指纹、子词训练来源、掩码与生成检查 |
| 3–4 | `train.py` | 七组逐轮训练与验证损失、时间、裁剪前梯度和参数量 |
| 5 | `generate.py` | 全验证集排名、三种解码设置、冻结的模型及检查点指纹 |
| 6 | `evaluate.py` | 测试集五项指标、每条预测与参考摘要、DeBERTa 配置与版本 |
| 7 | `analyze.py` | 损失、梯度、解码对照、注意力及生成轨迹，分层结果与译例 |

从中断的独立实验目录可执行 `python code/run.py --start N --through 7`，其中 N 为中断阶段。例如，阶段 4 中断使用 `--start 4`。训练脚本校验代码、分词器、已保存的优化器和随机状态，从最近完成的轮次继续。既有测试记录位于仓库的 `results/`，原始数据、分词器、评分骨干和翻译检查点位于忽略的 `cache/`。

## 评分口径和证据

- 基线 R0/T0 使用相同的贪心解码。每个家族的另一项结果来自验证集上确定的模型与解码组合。重复的系统只评一次。[验证选择](results/selection.json) · [测试汇总](results/test.json)
- BLEU 为 SacreBLEU 的区分大小写语料分数，使用 13a 分词、指数平滑和等权的 1、2、4 阶 n-gram。ROUGE-L 用同一分词计算逐句最长公共子序列 F1 并取平均。BERTScore 使用题面指定模型、英文和默认评分设置，报告逐句 F1 的算术平均。[逐句预测](results/predictions/)
- 原始训练记录可用于核对表中参数量、最佳轮次、验证损失和耗时。图表从训练日志、冻结模型和真实译文生成。[训练记录](results/runs/) · [图表](results/figures/) · [实例与分层结果](results/analysis.json)
- 评分环境中发布包的版本是 0.3.13，上游模块内部的版本字符串是 0.3.12。测试记录分别保存已安装版本和库返回的完整签名，默认使用第 18 层。

## 编译与本地归档

使用带 XeTeX 和中文 TeX Live 资源的 Tectonic。在原模板副本上填写正文，模板保留 Fandol 中文字体、TeX Gyre Termes 西文字体、A4 页边距、字号、页眉页脚和七个章节。

```powershell
python code/compile_report.py
```

编译文件位于 `tmp/tex/report.pdf`，本目录的 `report.pdf` 是逐页核对过的本实验报告。新训练完成后，应根据新结果更新图表说明与个案分析。对已核对的仓库版本，可执行 `python code/pack.py "tmp/学号_姓名_Seq2Seq.zip"` 在本地归档。

[课程指定数据](https://huggingface.co/datasets/bentrevett/multi30k) · [评分骨干](https://huggingface.co/microsoft/deberta-large-mnli) · [BERTScore 实现](https://github.com/Tiiiger/bert_score)
