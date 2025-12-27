# 神经机器翻译 (NMT) 项目

本项目实现了基于RNN和Transformer的神经机器翻译系统，支持中文到英文的翻译。

## 项目结构

```
.
├── data_process.py          # 数据处理模块（分词、词汇表构建等）
├── models/
│   ├── __init__.py
│   ├── rnn_nmt.py          # RNN-based NMT模型
│   └── transformer_nmt.py  # Transformer-based NMT模型
├── train_rnn.py            # RNN模型训练脚本
├── train_transformer.py    # Transformer模型训练脚本
├── eval.py                 # 模型评估脚本
├── inference.py            # 模型推理脚本（一键推理）
├── utils.py                # 工具函数（BLEU计算、解码等）
└── README.md

```

## 环境配置

```bash
conda create -n nmt python=3.9
conda activate nmt
pip install -r requirements.txt
```

## 数据准备

数据应放在 `data/AP0004_MidtermFinal_translation_dataset_zh_en/` 目录下，包含：
- `train_10k.jsonl` 或 `train_100k.jsonl`：训练集
- `valid.jsonl`：验证集
- `test.jsonl`：测试集

