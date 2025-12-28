# NMT Project

## Checkpoints

The weights can be found in `/wangbei/share/wangbei_ckpts/checkpoints` on the SLAI server.

## Project Structure

```
.
├── data_process.py
├── models/
│   ├── __init__.py
│   ├── rnn_nmt.py 
│   └── transformer_nmt.py
├── train_rnn.py 
├── train_transformer.py
├── eval.py
├── inference.py
├── utils.py
├── ...
└── README.md

```

## Environment

```bash
conda create -n nmt python=3.9
conda activate nmt
pip install -r requirements.txt
```

## data

Data should be put in `data/AP0004_MidtermFinal_translation_dataset_zh_en/`, including：
- `train_10k.jsonl` or `train_100k.jsonl`
- `valid.jsonl`
- `test.jsonl`

## Execution Guide

### 1. Training

You can train models from scratch using the following scripts. Specify the dataset path and hyperparameters as needed.

RNN Model:
```Bash
python train_rnn.py \
    --wandb_key YOUR_WANDB_KEY \
    --train_file train_100k.jsonl \
    --save_name rnn_100k_baseline
```

Transformer Model:
```Bash
python train_transformer.py \
    --train_file train_100k.jsonl \
    --save_name trans_100k_baseline
```

T5:
```Bash
python train_t5.py \
    --train_file train_100k.jsonl \
    --model_name t5-small \
    --save_name t5_100k
```

### 2. Testing and Evaluation

To evaluate a trained model's performance on the test set:

RNN Model:
```bash
python test_model.py \
    --model_type rnn \
    --checkpoint checkpoints/rnn/rnn_100k_baseline/best.pt \
    --output_file checkpoints/rnn/rnn_100k_baseline/eval_results.json
```

Transformer Model:
```Bash
python test_model.py \
    --model_type transformer \
    --checkpoint checkpoints/transformer/trans_100k_baseline/best.pt \
    --output_file checkpoints/transformer/trans_100k_baseline/eval_results.json \
    --use_beam_search --beam_size 5
```

T5 Model:
```Bash
python test_model.py \
    --model_type t5 \
    --checkpoint checkpoints/t5/t5_100k/best \
    --output_file checkpoints/t5/t5_100k/eval_results.json
```
