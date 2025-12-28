"""
使用预训练的T5模型进行微调的脚本
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import T5ForConditionalGeneration, T5Tokenizer
import argparse
import os
import json
from tqdm import tqdm
import wandb
import random
import numpy as np

from data_process import load_data, collate_fn
from utils import calculate_corpus_level_bleu, greedy_decode, beam_search_decode

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"Seed set to: {seed}")


def preprocess_for_t5(src_text, trg_text, tokenizer, max_len=512):
    """为T5准备输入输出"""
    # T5的输入格式：translation from Chinese to English: {src_text}
    input_text = f"translate Chinese to English: {src_text}"
    input_ids = tokenizer.encode(
        input_text, max_length=max_len, padding='max_length', truncation=True, return_tensors='pt'
    ).squeeze(0)
    
    target_ids = tokenizer.encode(
        trg_text, max_length=max_len, padding='max_length', truncation=True, return_tensors='pt'
    ).squeeze(0)
    
    return input_ids, target_ids


class T5Dataset(torch.utils.data.Dataset):
    """T5数据集"""
    def __init__(self, jsonl_file, tokenizer, max_len=512):
        self.pairs = []
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                self.pairs.append((data['zh'], data['en']))
        
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        src_text, trg_text = self.pairs[idx]
        input_ids, target_ids = preprocess_for_t5(src_text, trg_text, self.tokenizer, self.max_len)
        return input_ids, target_ids


def train_epoch(model, dataloader, optimizer, tokenizer):
    model.train()
    total_loss = 0
    num_batches = 0
    
    for input_ids, target_ids in tqdm(dataloader, desc="Training"):
        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(input_ids=input_ids, labels=target_ids)
        loss = outputs.loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0


def evaluate(model, dataloader, tokenizer, max_decode_len=128):
    """评估模型"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    all_references = []
    all_candidates = []
    
    with torch.no_grad():
        for input_ids, target_ids in tqdm(dataloader, desc="Evaluating"):
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            
            # 计算损失
            outputs = model(input_ids=input_ids, labels=target_ids)
            loss = outputs.loss
            total_loss += loss.item()
            num_batches += 1
            
            # 生成翻译
            generated = model.generate(
                input_ids=input_ids,
                max_length=max_decode_len,
                num_beams=5,
                early_stopping=True
            )
            
            # 解码
            for i in range(input_ids.size(0)):
                pred_text = tokenizer.decode(generated[i], skip_special_tokens=True)
                ref_text = tokenizer.decode(target_ids[i], skip_special_tokens=True)
                
                # 转换为token列表用于BLEU计算
                pred_tokens = pred_text.lower().split()
                ref_tokens = ref_text.lower().split()
                
                all_candidates.append(pred_tokens)
                all_references.append(ref_tokens)
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    strict_bleu, smooth_bleu = calculate_corpus_level_bleu(all_references, all_candidates)
    
    return avg_loss, strict_bleu, smooth_bleu


def main():
    parser = argparse.ArgumentParser(description='Fine-tune T5 for NMT')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--data_dir', type=str,
                        default='data/AP0004_MidtermFinal_translation_dataset_zh_en',
                        help='Directory containing the dataset')
    parser.add_argument('--train_file', type=str, default='train_10k.jsonl',
                        help='Training file name')
    parser.add_argument('--valid_file', type=str, default='valid.jsonl',
                        help='Validation file name')
    parser.add_argument('--model_name', type=str, default='t5-small',
                        choices=['t5-small', 't5-base', 't5-large'],
                        help='Pretrained T5 model name')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=4e-5,
                        help='Learning rate')
    parser.add_argument('--max_len', type=int, default=512,
                        help='Maximum sequence length')
    parser.add_argument('--save_dir', type=str, default='checkpoints/t5',
                        help='Directory to save the model')
    parser.add_argument('--save_name', type=str, default='t5_model',
                        help='Model save name')
    # wandb
    parser.add_argument('--report_to_wandb', 
        type=bool, 
        default=False,
        action='store_true',
        help='Report to WandB')
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="NMT-T5",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default="wangbei010118-harbin-institute-of-technology",
    )
    parser.add_argument("--wandb_key", 
        type=str, 
        default=None,
        help="WandB API key for login")
        
    args = parser.parse_args()
    
    set_seed(args.seed)

    # Create save directory
    args.save_dir = os.path.join(args.save_dir, args.save_name)
    os.makedirs(args.save_dir, exist_ok=True)

    if args.report_to_wandb:
        os.environ["WANDB_DIR"] = f"{os.path.abspath(args.save_dir)}"
        if args.wandb_key:
            wandb.login(key=args.wandb_key)
        else:
            pass
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.save_name,
            config=vars(args)
        )
    
    print(f"Loading {args.model_name}...")
    tokenizer = T5Tokenizer.from_pretrained(args.model_name)
    model = T5ForConditionalGeneration.from_pretrained(args.model_name).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    print("Loading data...")
    train_file = os.path.join(args.data_dir, args.train_file)
    valid_file = os.path.join(args.data_dir, args.valid_file)
    
    train_dataset = T5Dataset(train_file, tokenizer, args.max_len)
    valid_dataset = T5Dataset(valid_file, tokenizer, args.max_len)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Valid dataset size: {len(valid_dataset)}")
    
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    config = vars(args)
    with open(os.path.join(args.save_dir, f'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    best_bleu = 0
    best_smooth_bleu = 0
    train_losses = []
    valid_losses = []
    valid_strict_bleus = []
    valid_smooth_bleus = []
    
    print("\nStarting training...")
    for epoch in range(args.num_epochs):
        print(f"\nEpoch {epoch + 1}/{args.num_epochs}")
        
        train_loss = train_epoch(model, train_loader, optimizer, tokenizer)
        train_losses.append(train_loss)
        
        valid_loss, strict_bleu, smooth_bleu = evaluate(model, valid_loader, tokenizer)
        valid_losses.append(valid_loss)
        valid_strict_bleus.append(strict_bleu)
        valid_smooth_bleus.append(smooth_bleu)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Valid Loss: {valid_loss:.4f}")
        print(f"Valid Strict BLEU: {strict_bleu:.4f}")
        print(f"Valid Smooth BLEU: {smooth_bleu:.4f}")

        if args.report_to_wandb:
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "valid_strict_bleu": strict_bleu,
                "valid_smooth_bleu": smooth_bleu,
                "learning_rate": optimizer.param_groups[0]['lr']
            })
        
        if strict_bleu > best_bleu:
            best_bleu = strict_bleu
            best_smooth_bleu = smooth_bleu
            model.save_pretrained(os.path.join(args.save_dir, f'best'))
            tokenizer.save_pretrained(os.path.join(args.save_dir, f'best'))
            print(f"Saved best model with BLEU: {strict_bleu:.4f}")
            if args.report_to_wandb:
                wandb.run.summary["best_bleu"] = strict_bleu

    history = {
        'train_losses': train_losses,
        'valid_losses': valid_losses,
        'valid_strict_bleus': valid_strict_bleus,
        'valid_smooth_bleus': valid_smooth_bleus
    }
    with open(os.path.join(args.save_dir, f'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nTraining completed! Best BLEU: {best_bleu:.4f}, Smooth BLEU: {best_smooth_bleu:.4f}")


if __name__ == '__main__':
    main()

