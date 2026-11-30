# IMDb Sentiment Classification with Qwen and LoRA

Fine-tune Qwen to classify English movie reviews and measure how LoRA rank and training-set size affect classification performance and GPU memory use.

## Group Members

- Zhangfei Yang — GitHub: [zhangfeiy](https://github.com/zhangfeiy)
- Zhihuang Chen — GitHub: [zChen-1](https://github.com/zChen-1)
- Zhentao Fan — GitHub: [loadingkk](https://github.com/loadingkk)


## Project overview

| Component | Details |
| --- | --- |
| **Task** | Predict `positive` or `negative` from a movie review. |
| **Dataset** | We use the IMDb Large Movie Review Dataset for binary sentiment classification.
                - Original source: https://ai.stanford.edu/~amaas/data/sentiment/
                - Hugging Face: https://huggingface.co/datasets/stanfordnlp/imdb    |

| **Base model** | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| **Method** | Train a small adapter while keeping the base model weights frozen. [LoRA paper](https://arxiv.org/abs/2106.09685) |
| **Research question** | Does increasing the LoRA rank from 4 to 16 help more with 500 or 2,000 labeled reviews? |
| **Evaluation** | 100 optimizer updates per training run. Compare all configurations on the same 2,000 held-out reviews. |

## Results and progress

| Experiment | Training reviews | LoRA rank | Accuracy | Macro-F1 | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| Base model | — | — | 93.50% | 93.50% | Evaluated |
| A | 500 | 4 | **95.05%** | **95.05%** | Complete |
| B | 500 | 16 | — | — | Pending |
| C | 2,000 | 4 | — | — | Pending |
| D | 2,000 | 16 | — | — | Pending |

Experiment A gained **1.55 percentage points** in accuracy. Training took **5 min 31 s** on an RTX 4070 Ti and used **4.26 GiB** of peak GPU memory allocated by PyTorch. [Full metrics](results/a/metrics.json) · [Per-review predictions](results/a/predictions.csv)

## Reproduce experiment A

Set up a CUDA-enabled environment and download the pinned model and data versions using the [experiment guide (中文)](experiments/README.md). Run the following command from the repository root using that environment's Python.

```bash
python experiments/train_imdb_lora.py --train-size 500 --rank 4 --output-dir runs/a_repro
```

The guide contains the full experimental design, commands for B–D, and the project TODO. [Training script](experiments/train_imdb_lora.py) · [Dependency versions](requirements.txt) · [Fixed data split](results/a/splits.json)
