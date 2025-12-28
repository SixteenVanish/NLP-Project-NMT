import torch
import argparse
import os
import json
from tqdm import tqdm

import data_process
from data_process import load_data, collate_fn, TranslationDataset
from torch.utils.data import DataLoader
from models.rnn_nmt import RNNSeq2Seq
from models.transformer_nmt import TransformerNMT
from utils import calculate_bleu_corpus, greedy_decode, beam_search_decode

torch.serialization.add_safe_globals([data_process.Vocab])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def evaluate_model(model, dataloader, trg_vocab, model_type='rnn', 
                   max_decode_len=128, use_beam_search=False, beam_size=5):
    model.eval()
    
    all_references = []
    all_candidates = []
    
    sos_token = trg_vocab.special_tokens["<sos>"]
    eos_token = trg_vocab.special_tokens["<eos>"]
    
    with torch.no_grad():
        for src, trg in tqdm(dataloader, desc="Evaluating"):
            src = src.to(device)
            trg = trg.to(device)
            
            for i in range(src.size(0)):
                src_single = src[i:i+1]
                
                if model_type == 'transformer':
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
                else:  # rnn
                    decoded = greedy_decode(
                        model, src_single, None, max_decode_len,
                        sos_token, eos_token, device
                    )
                
                decoded_tokens = trg_vocab.decode(
                    decoded[0].cpu().tolist(), remove_special=True
                )
                target_tokens = trg_vocab.decode(
                    trg[i, 1:].cpu().tolist(), remove_special=True
                )
                
                all_candidates.append(decoded_tokens)
                all_references.append(target_tokens)
    
    strict_bleu, smooth_bleu = calculate_bleu_corpus(all_references, all_candidates)
    
    return strict_bleu, smooth_bleu, all_references, all_candidates


def main():
    parser = argparse.ArgumentParser(description='Evaluate NMT model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Checkpoint path')
    parser.add_argument('--data_dir', type=str,
                       default='data/AP0004_MidtermFinal_translation_dataset_zh_en',
                       help='Data directory')
    parser.add_argument('--test_file', type=str, default='test.jsonl',
                       help='Test file')
    parser.add_argument('--model_type', type=str, default='rnn',
                       choices=['rnn', 'transformer'],
                       help='Model type')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--max_decode_len', type=int, default=128,
                       help='Maximum decoding length')
    parser.add_argument('--use_beam_search', action='store_true',
                       help='Use beam search decoding')
    parser.add_argument('--beam_size', type=int, default=5,
                       help='Beam search size')
    parser.add_argument('--output_file', type=str, default=None,
                       help='Output results file (JSON format)')
    
    args = parser.parse_args()
    
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    src_vocab = checkpoint['src_vocab']
    trg_vocab = checkpoint['trg_vocab']
    
    config_path = args.checkpoint.replace('_best.pt', '_config.json')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        config = {}
    
    print("Creating model...")
    if args.model_type == 'rnn':
        model = RNNSeq2Seq(
            src_vocab_size=len(src_vocab),
            trg_vocab_size=len(trg_vocab),
            embed_size=config.get('embed_size', 256),
            hidden_size=config.get('hidden_size', 512),
            num_layers=config.get('num_layers', 2),
            cell_type=config.get('cell_type', 'gru'),
            attention_type=config.get('attention_type', 'dot'),
            dropout=config.get('dropout', 0.1)
        ).to(device)
    else:  # transformer
        model = TransformerNMT(
            src_vocab_size=len(src_vocab),
            trg_vocab_size=len(trg_vocab),
            d_model=config.get('d_model', 512),
            num_heads=config.get('num_heads', 8),
            num_encoder_layers=config.get('num_encoder_layers', 6),
            num_decoder_layers=config.get('num_decoder_layers', 6),
            d_ff=config.get('d_ff', 2048),
            dropout=config.get('dropout', 0.1),
            pos_encoding=config.get('pos_encoding', 'absolute'),
            norm_type=config.get('norm_type', 'layernorm')
        ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded. BLEU in checkpoint: {checkpoint.get('bleu', 'N/A')}")
    
    print("Loading test data...")
    test_file = os.path.join(args.data_dir, args.test_file)
    test_dataset = TranslationDataset(
        test_file, src_vocab=src_vocab, trg_vocab=trg_vocab, max_len=128
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=lambda batch: collate_fn(batch, pad_idx=0)
    )
    
    print(f"Test dataset size: {len(test_dataset)}")
    
    print("\nEvaluating model...")
    strict_bleu, smooth_bleu, references, candidates = evaluate_model(
        model, test_loader, trg_vocab, args.model_type,
        args.max_decode_len, args.use_beam_search, args.beam_size
    )
    
    print(f"\nStrict BLEU: {strict_bleu:.4f}, Smooth BLEU: {smooth_bleu:.4f}")
    
    if args.output_file:
        results = {
            'strict_bleu': strict_bleu,
            'smooth_bleu': smooth_bleu,
            'references': [ref for ref in references],
            'candidates': [cand for cand in candidates],
            'num_samples': len(references)
        }
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to {args.output_file}")


if __name__ == '__main__':
    main()

