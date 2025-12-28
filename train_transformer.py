import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
import json
from tqdm import tqdm
import numpy as np
import wandb
import random

from data_process import load_data, collate_fn
from models.transformer_nmt import TransformerNMT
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


def train_epoch(model, dataloader, optimizer, criterion):
    """Train one epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    for src, trg in tqdm(dataloader, desc="Training"):
        src = src.to(device)
        trg = trg.to(device)
        
        # Prepare input and target
        trg_input = trg[:, :-1]
        trg_target = trg[:, 1:]
        
        optimizer.zero_grad()
        
        # Forward pass
        output = model(src, trg_input)
        
        # Compute loss
        output = output.reshape(-1, output.size(-1))
        trg_target = trg_target.reshape(-1)
        
        loss = criterion(output, trg_target)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0


def evaluate(model, dataloader, criterion, trg_vocab, max_decode_len=128, use_beam_search=False, beam_size=5):
    """Evaluate model"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    all_references = []
    all_candidates = []
    
    sos_token = trg_vocab.special_tokens["<sos>"]
    eos_token = trg_vocab.special_tokens["<eos>"]
    
    with torch.no_grad():
        for src, trg in tqdm(dataloader, desc="Evaluating"):
            src = src.to(device)
            trg = trg.to(device)
            
            # Compute loss
            trg_input = trg[:, :-1]
            trg_target = trg[:, 1:]
            output = model(src, trg_input)
            
            output_flat = output.reshape(-1, output.size(-1))
            trg_target_flat = trg_target.reshape(-1)
            loss = criterion(output_flat, trg_target_flat)
            total_loss += loss.item()
            num_batches += 1
            
            # Decode and generate translations
            for i in range(src.size(0)):
                src_single = src[i:i+1]
                
                if use_beam_search:
                    decoded = beam_search_decode(
                        model, src_single, None, max_decode_len,
                        sos_token, eos_token, beam_size, device
                    )
                else:
                    decoded = greedy_decode(
                        model, src_single, None, max_decode_len,
                        sos_token, eos_token, device
                    )
                
                # Convert to token list
                decoded_tokens = trg_vocab.decode(
                    decoded[0].cpu().tolist(), remove_special=True
                )
                target_tokens = trg_vocab.decode(
                    trg[i, 1:].cpu().tolist(), remove_special=True
                )
                
                all_candidates.append(decoded_tokens)
                all_references.append(target_tokens)
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    strict_bleu, smooth_bleu = calculate_corpus_level_bleu(all_references, all_candidates)
    
    return avg_loss, strict_bleu, smooth_bleu


def main():
    parser = argparse.ArgumentParser(description='Train Transformer-based NMT')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--data_dir', type=str,
                       default='data/AP0004_MidtermFinal_translation_dataset_zh_en',
                       help='Data directory')
    parser.add_argument('--train_file', type=str, default='train_10k.jsonl',
                       help='Training file name')
    parser.add_argument('--valid_file', type=str, default='valid.jsonl',
                       help='Validation file name')
    parser.add_argument('--d_model', type=int, default=512,
                       help='Model dimension')
    parser.add_argument('--num_heads', type=int, default=8,
                       help='Number of attention heads')
    parser.add_argument('--num_encoder_layers', type=int, default=6,
                       help='Number of encoder layers')
    parser.add_argument('--num_decoder_layers', type=int, default=6,
                       help='Number of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048,
                       help='Feed-forward network dimension')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=20,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=4e-5,
                       help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    parser.add_argument('--max_len', type=int, default=128,
                       help='Maximum sequence length')
    parser.add_argument('--min_freq', type=int, default=2,
                       help='Minimum token frequency')
    parser.add_argument('--pos_encoding', type=str, default='absolute',
                       choices=['absolute', 'relative'],
                       help='Position encoding type')
    parser.add_argument('--norm_type', type=str, default='layernorm',
                       choices=['layernorm', 'rmsnorm'],
                       help='Normalization type')
    parser.add_argument('--save_dir', type=str, default='checkpoints/transformer',
                       help='Model save directory')
    parser.add_argument('--save_name', type=str, default='transformer_model',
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
        default="NMT-TRANSFORMER",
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
    
    # Load data
    print("Loading data...")
    train_file = os.path.join(args.data_dir, args.train_file)
    valid_file = os.path.join(args.data_dir, args.valid_file)
    
    train_dataset, valid_dataset, _, src_vocab, trg_vocab = load_data(
        train_file, valid_file, max_len=args.max_len, min_freq=args.min_freq
    )
    
    print(f"Source vocab size: {len(src_vocab)}")
    print(f"Target vocab size: {len(trg_vocab)}")
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Valid dataset size: {len(valid_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, pad_idx=0),
        num_workers=4, pin_memory=True
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=lambda batch: collate_fn(batch, pad_idx=0),
        num_workers=4, pin_memory=True
    )
    
    # Create model
    print("Creating model...")
    model = TransformerNMT(
        src_vocab_size=len(src_vocab),
        trg_vocab_size=len(trg_vocab),
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        d_ff=args.d_ff,
        max_len=args.max_len * 2,
        dropout=args.dropout,
        pos_encoding=args.pos_encoding,
        norm_type=args.norm_type
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.98), eps=1e-9)
    
    # Learning rate scheduling (using ReduceLROnPlateau)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    # Save configuration
    config = vars(args)
    config['src_vocab_size'] = len(src_vocab)
    config['trg_vocab_size'] = len(trg_vocab)
    with open(os.path.join(args.save_dir, f'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Training loop
    best_bleu = 0
    best_smooth_bleu = 0
    train_losses = []
    valid_losses = []
    valid_strict_bleus = []
    valid_smooth_bleus = []
    
    print("\nStarting training...")
    for epoch in range(args.num_epochs):
        print(f"\nEpoch {epoch + 1}/{args.num_epochs}")
        
        # Training
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        train_losses.append(train_loss)
        
        # Validation (using greedy decoding)
        valid_loss, strict_bleu, smooth_bleu = evaluate(
            model, valid_loader, criterion, trg_vocab, use_beam_search=False
        )
        valid_losses.append(valid_loss)
        valid_strict_bleus.append(strict_bleu)
        valid_smooth_bleus.append(smooth_bleu)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Valid Loss: {valid_loss:.4f}")
        print(f"Valid Strict BLEU: {strict_bleu:.4f}")
        print(f"Valid Smooth BLEU: {smooth_bleu:.4f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        if args.report_to_wandb:
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "valid_strict_bleu": strict_bleu,
                "valid_smooth_bleu": smooth_bleu,
                "learning_rate": optimizer.param_groups[0]['lr']
            })

        # Update learning rate
        scheduler.step(valid_loss)
        
        # Save best model
        if strict_bleu > best_bleu:
            best_bleu = strict_bleu
            best_smooth_bleu = smooth_bleu
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'strict_bleu': strict_bleu,
                'smooth_bleu': smooth_bleu,
                'src_vocab': src_vocab,
                'trg_vocab': trg_vocab,
            }, os.path.join(args.save_dir, f'best.pt'))
            print(f"Saved best model with BLEU: {strict_bleu:.4f}")
            if args.report_to_wandb:
                wandb.run.summary["best_bleu"] = strict_bleu

        # Periodically save checkpoint
        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'strict_bleu': strict_bleu,
                'smooth_bleu': smooth_bleu,
            }, os.path.join(args.save_dir, f'epoch{epoch+1}.pt'))
    
    # Save training history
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

