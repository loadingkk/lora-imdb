# 实验指导

## 研究问题

用 IMDb 英文电影评论对 Qwen2.5-1.5B-Instruct 做 LoRA 微调。首先测量微调前后的正负情感分类表现，再比较把 rank 从 4 提高到 16 的收益是否随训练样本数变化。每个配置使用相同的优化器更新次数和有效 batch size。

相关资料见 [IMDb 原论文](https://aclanthology.org/P11-1015/)、[IMDb 数据集](https://huggingface.co/datasets/stanfordnlp/imdb)、[Qwen 模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)和 [LoRA 原论文](https://arxiv.org/abs/2106.09685)。

## 实验矩阵

| 组别 | 训练样本 | Rank | LoRA alpha | 状态 |
| --- | ---: | ---: | ---: | --- |
| 基线 | 0 | — | — | 已评估 |
| A | 500 | 4 | 8 | 已完成 |
| B | 500 | 16 | 32 | 待做 |
| C | 2,000 | 4 | 8 | 待做 |
| D | 2,000 | 16 | 32 | 待做 |

### 数据和评分

- 固定模型、数据版本和随机种子 `42`。把 `<br>` 换成空格、合并空白，并根据标准化后的文本去除完全重复的影评。保留官方训练集和测试集的边界。
- 从官方训练集留出 400 条开发样本，另外抽取 2,000 条训练样本。500 条训练集从这 2,000 条中抽取。再从官方测试集固定抽取 2,000 条用于最终评估。各集合均按正负标签等量抽样。
- 用 Qwen 聊天模板把每条影评转成分类指令，训练时只对 `positive` 或 `negative` 答案计算损失。评估时比较两个标签的模型分数，取分数较高的一类。基线和四个 adapter 使用同样的提示、截断规则和测试行。
- 序列上限包含指令和答案。超长影评保留开头和结尾，中间用 `[...]` 标记。每次运行记录各划分的截断条数。A 组测试集有 313 条影评被截断，占 15.65%。
- 手工复现抽样时，可以用 [A 组划分文件](../results/a/splits.json) 查到 IMDb 官方 Parquet 中的零起始行号。

### 固定训练配置

| 项目 | 四组共用的设置 |
| --- | --- |
| 原模型 | Qwen2.5-1.5B-Instruct，冻结基础模型权重 |
| LoRA 目标 | 注意力投影 `q_proj`、`k_proj`、`v_proj`、`o_proj` |
| LoRA 缩放 | `alpha/r=2`，dropout `0.05`，`bias=none` |
| 更新预算 | 每组 100 次更新，每次送入 1 条影评，累计 20 条再更新 |
| 样本处理量 | 每组共 2,000 次样本呈现。500 条组训练 4 轮，2,000 条组训练 1 轮 |
| 优化器 | Fused AdamW，`betas=(0.9, 0.999)`、`eps=1e-8`、`weight_decay=0.01` |
| 学习率 | 前 5 次更新线性升到 `2e-4`，此后恒定，梯度裁剪上限 `1.0` |
| 序列与精度 | 512 tokens 上限，BF16 基础模型和混合精度计算，LoRA 权重为 FP32 |
| GPU 设置 | CUDA、SDPA，训练时关闭 KV cache，A 组使用的梯度检查点设置为关闭 |
| 评估 batch | 8 条 |

## 本机运行

以下命令从项目根目录用 PowerShell 执行。[训练脚本](train_imdb_lora.py)使用支持 BF16 的 NVIDIA GPU。

### 已准备本地环境

本机已在 `.runtime/` 安装依赖，模型和数据已放在 `.cache/`。使用同一套依赖运行后续实验。

```powershell
$projectRoot = (Get-Location).Path
$env:PYTHONPATH = "$projectRoot\.runtime\cuda;$projectRoot\.runtime\libs;$projectRoot\.runtime\isolated"
$env:HF_HUB_OFFLINE = '1'
python -S experiments/train_imdb_lora.py --train-size 500 --rank 16 --output-dir runs/b
python -S experiments/train_imdb_lora.py --train-size 2000 --rank 4 --output-dir runs/c
python -S experiments/train_imdb_lora.py --train-size 2000 --rank 16 --output-dir runs/d
```

### 在新环境复现

A 组在 Windows、Python 3.13、PyTorch `2.8.0+cu128` 和 RTX 4070 Ti 上运行。先创建独立环境并安装 CUDA 版 PyTorch，再安装其余[固定版本依赖](../requirements.txt)。

```powershell
python -m venv .venv
$experimentPython = '.\.venv\Scripts\python.exe'
& $experimentPython -m pip install 'torch==2.8.0+cu128' --index-url https://download.pytorch.org/whl/cu128
& $experimentPython -m pip install -r requirements.txt
& $experimentPython -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name())"
```

用仓库里的[版本记录](revisions.json)下载模型和 IMDb 官方划分。下载完成后，训练脚本直接从本地缓存读取文件。

```powershell
$revisions = Get-Content -LiteralPath 'experiments/revisions.json' -Raw | ConvertFrom-Json
& $experimentPython -m huggingface_hub.cli.hf download 'Qwen/Qwen2.5-1.5B-Instruct' 'config.json' 'generation_config.json' 'model.safetensors' 'tokenizer.json' 'tokenizer_config.json' 'vocab.json' 'merges.txt' --revision $($revisions.'Qwen/Qwen2.5-1.5B-Instruct') --local-dir '.cache/model'
& $experimentPython -m huggingface_hub.cli.hf download 'stanfordnlp/imdb' 'plain_text/train-00000-of-00001.parquet' 'plain_text/test-00000-of-00001.parquet' --repo-type dataset --revision $($revisions.'stanfordnlp/imdb') --local-dir '.cache/dataset'
Copy-Item -LiteralPath 'experiments/revisions.json' -Destination '.cache/revisions.json'

& $experimentPython experiments/train_imdb_lora.py --train-size 500 --rank 4 --output-dir runs/a_repro
& $experimentPython experiments/train_imdb_lora.py --train-size 500 --rank 16 --output-dir runs/b
& $experimentPython experiments/train_imdb_lora.py --train-size 2000 --rank 4 --output-dir runs/c
& $experimentPython experiments/train_imdb_lora.py --train-size 2000 --rank 16 --output-dir runs/d
```

复跑 A 时使用 `runs/a_repro`，保留已完成的 `runs/a`。脚本遇到已有 `metrics.json` 的输出目录会停止，以保留之前的结果。

## 可行性和结果分析

- A 组实测纯训练 **5 分 31 秒**，含加载和评估约 **7 分钟**。峰值 PyTorch 已分配显存 **4.26 GiB**，峰值保留显存约 **4.53 GiB**。500 条和 2,000 条训练子集的平均输入长度分别约 315 和 307 tokens，两个数据档的训练量适合用相同更新预算做估算。
- 预计剩余三组串行约 **21–28 分钟**，使用已准备好的环境和缓存。启动 B 后先看 `TRAIN` 日志里的峰值显存和每步耗时，再更新估时。`rank=16` 的显存与用时待实测。若需要改变序列长度或梯度检查点设置，统一四组的配置，并用新配置重跑 A。
- 汇总 Accuracy、Macro-F1、可训练参数量、纯训练时间和峰值已分配显存。分别计算 **B − A** 与 **D − C**，看 rank 提升带来的收益在两档数据量下相差多少。若差异很小，先用同一批样本的逐条预测核对，再决定是否对关键组换种子复跑。
- [A 组结果](../results/a/metrics.json)显示测试准确率从 **93.50%** 到 **95.05%**。在同一批 2,000 条测试影评上，37 条从错误变为正确，6 条从正确变为错误。当前结果来自一次固定种子的训练。

## 文件和 TODO

`results/` 保存可提交的指标、预测和样本行号。`.cache/` 保存下载的模型和原始数据，`.runtime/` 或 `.venv/` 保存依赖，`runs/` 保存本地运行输出和 adapter 权重。后面几个本地目录已在 `.gitignore` 中配置。

- [x] 固定模型与数据版本、划分和评分办法。
- [x] 跑完基线和 A，验证保存的 adapter 可以重新加载。
- [x] 将 A 的 `metrics.json`、`predictions.csv` 和 `splits.json` 收入 [results/a](../results/a/)。
- [ ] 完成 B，确认 `rank=16` 的显存和耗时。随后运行 C 和 D。
- [ ] 将 B、C、D 的三份结果文件分别复制到各自的 `results/` 子目录，并更新项目首页的进度。
- [ ] 制作一张汇总表和一张对比图，对照 B − A 与 D − C，写清单次训练的局限。
- [ ] 准备用几条自写影评进行演示，并排展示原模型和 LoRA 模型的预测。
