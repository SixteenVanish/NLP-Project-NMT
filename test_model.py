import torch
import argparse
import os
import json
import jieba
from tqdm import tqdm
from torch.utils.data import DataLoader

import data_process
from data_process import load_data, collate_fn, tokenize_cn, tokenize_en
from models.rnn_nmt import RNNSeq2Seq
from models.transformer_nmt import TransformerNMT
from utils import calculate_corpus_level_bleu, greedy_decode, beam_search_decode
from transformers import T5ForConditionalGeneration, T5Tokenizer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if hasattr(torch.serialization, 'add_safe_globals'):
    torch.serialization.add_safe_globals([data_process.Vocab])

def load_rnn_model(checkpoint_path, config_path):
    """加载RNN模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    src_vocab = checkpoint['src_vocab']
    trg_vocab = checkpoint['trg_vocab']
    
    config = {}
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    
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
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, src_vocab, trg_vocab


def load_transformer_model(checkpoint_path, config_path):
    """加载Transformer模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    src_vocab = checkpoint['src_vocab']
    trg_vocab = checkpoint['trg_vocab']
    
    config = {}
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    
    # Get max_len from config, multiply by 2 to match training (as in train_transformer.py)
    max_len = config.get('max_len', 128) * 2
    
    model = TransformerNMT(
        src_vocab_size=len(src_vocab),
        trg_vocab_size=len(trg_vocab),
        d_model=config.get('d_model', 512),
        num_heads=config.get('num_heads', 8),
        num_encoder_layers=config.get('num_encoder_layers', 6),
        num_decoder_layers=config.get('num_decoder_layers', 6),
        d_ff=config.get('d_ff', 2048),
        max_len=max_len,
        dropout=config.get('dropout', 0.1),
        pos_encoding=config.get('pos_encoding', 'absolute'),
        norm_type=config.get('norm_type', 'layernorm')
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, src_vocab, trg_vocab


def load_t5_model(checkpoint_dir, config_path):
    """加载T5模型"""
    model_dir = os.path.join(checkpoint_dir, 'best')
    if not os.path.exists(model_dir):
        model_dir = checkpoint_dir
    
    tokenizer = T5Tokenizer.from_pretrained(model_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_dir).to(device)
    model.eval()
    
    return model, tokenizer


def translate_rnn_transformer(model, src_text, src_vocab, trg_vocab, model_type='rnn',
                              max_len=128, use_beam_search=False, beam_size=5):
    """使用RNN或Transformer模型翻译"""
    # Tokenize and encode
    src_tokens = tokenize_cn(src_text)
    src_ids = [src_vocab.special_tokens["<sos>"]] + \
              src_vocab.encode(src_tokens) + \
              [src_vocab.special_tokens["<eos>"]]
    
    src_tensor = torch.tensor([src_ids], dtype=torch.long).to(device)
    
    sos_token = trg_vocab.special_tokens["<sos>"]
    eos_token = trg_vocab.special_tokens["<eos>"]
    
    # Decode
    with torch.no_grad():
        if model_type == 'transformer':
            if use_beam_search:
                decoded = beam_search_decode(
                    model, src_tensor, None, max_len,
                    sos_token, eos_token, beam_size, device
                )
            else:
                decoded = greedy_decode(
                    model, src_tensor, None, max_len,
                    sos_token, eos_token, device
                )
        else:  # rnn
            decoded = greedy_decode(
                model, src_tensor, None, max_len,
                sos_token, eos_token, device
            )
        
        # Decode to token list
        decoded_tokens = trg_vocab.decode(
            decoded[0].cpu().tolist(), remove_special=True
        )
    
    return decoded_tokens


def translate_t5(model, tokenizer, src_text, max_len=128):
    """使用T5模型翻译"""
    input_text = f"translate Chinese to English: {src_text}"
    input_ids = tokenizer.encode(input_text, return_tensors='pt', max_length=512, 
                                 truncation=True).to(device)
    
    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            max_length=max_len,
            num_beams=5,
            early_stopping=True
        )
    
    translated_text = tokenizer.decode(generated[0], skip_special_tokens=True)
    # Convert to token list for BLEU calculation (use tokenize_en for consistency)
    translated_tokens = tokenize_en(translated_text)
    
    return translated_tokens


def test_model(model_type, checkpoint_path, test_file, output_file=None,
               max_len=128, batch_size=64, use_beam_search=False, beam_size=5):
    """测试模型"""
    print(f"Loading {model_type} model from {checkpoint_path}...")
    
    # Load model based on type
    if model_type == 'rnn':
        config_path = checkpoint_path.replace('best.pt', 'config.json').replace('.pt', '_config.json')
        if not os.path.exists(config_path):
            # Try to find config.json in the same directory
            checkpoint_dir = os.path.dirname(checkpoint_path)
            config_path = os.path.join(checkpoint_dir, 'config.json')
        model, src_vocab, trg_vocab = load_rnn_model(checkpoint_path, config_path)
        vocab = (src_vocab, trg_vocab)
    elif model_type == 'transformer':
        config_path = checkpoint_path.replace('best.pt', 'config.json').replace('.pt', '_config.json')
        if not os.path.exists(config_path):
            checkpoint_dir = os.path.dirname(checkpoint_path)
            config_path = os.path.join(checkpoint_dir, 'config.json')
        model, src_vocab, trg_vocab = load_transformer_model(checkpoint_path, config_path)
        vocab = (src_vocab, trg_vocab)
    elif model_type == 't5':
        # For T5, checkpoint_path should be a directory containing 'best/' subdirectory or model files
        if os.path.isfile(checkpoint_path):
            checkpoint_dir = os.path.dirname(checkpoint_path)
        else:
            checkpoint_dir = checkpoint_path
        model, tokenizer = load_t5_model(checkpoint_dir, None)
        vocab = None
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    print("Model loaded successfully!")
    
    # Load test data
    print(f"Loading test data from {test_file}...")
    test_data = []
    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            test_data.append((data['zh'], data['en']))
    
    print(f"Test dataset size: {len(test_data)}")
    
    # Translate and collect results
    all_references = []
    all_candidates = []
    all_outputs = []
    
    print("Translating...")
    for zh_text, en_text in tqdm(test_data):
        # Get reference tokens (use tokenize_en for consistency)
        ref_tokens = tokenize_en(en_text)
        all_references.append(ref_tokens)
        
        # Translate
        if model_type == 't5':
            pred_tokens = translate_t5(model, tokenizer, zh_text, max_len)
        else:
            pred_tokens = translate_rnn_transformer(
                model, zh_text, vocab[0], vocab[1], model_type,
                max_len, use_beam_search, beam_size
            )
        all_candidates.append(pred_tokens)
        
        # Store output
        if model_type == 't5':
            pred_text = ' '.join(pred_tokens)
        else:
            pred_text = ' '.join(pred_tokens)
        all_outputs.append({
            'zh': zh_text,
            'en': en_text,
            'pred': pred_text
        })
    
    # Calculate BLEU scores
    print("Calculating BLEU scores...")
    strict_bleu, smooth_bleu = calculate_corpus_level_bleu(all_references, all_candidates)
    
    print(f"\n{'='*60}")
    print(f"Test Results:")
    print(f"{'='*60}")
    print(f"Model Type: {model_type}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Test File: {test_file}")
    print(f"Test Size: {len(test_data)}")
    print(f"\nStrict BLEU: {strict_bleu:.4f}")
    print(f"Smooth BLEU: {smooth_bleu:.4f}")
    print(f"{'='*60}\n")
    
    # Save results if output file is specified
    if output_file:
        results = {
            'model_type': model_type,
            'checkpoint': checkpoint_path,
            'test_file': test_file,
            'test_size': len(test_data),
            'strict_bleu': strict_bleu,
            'smooth_bleu': smooth_bleu,
            'translations': all_outputs
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"Results saved to {output_file}")
    
    return strict_bleu, smooth_bleu


def main():
    parser = argparse.ArgumentParser(description='Test trained NMT model on test set')
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['rnn', 'transformer', 't5'],
                       help='Model type')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Checkpoint path (for RNN/Transformer: path to .pt file, for T5: path to directory containing best/ or the model files)')
    parser.add_argument('--test_file', type=str,
                       default='data/AP0004_MidtermFinal_translation_dataset_zh_en/test.jsonl',
                       help='Test file path')
    parser.add_argument('--output_file', type=str, default=None,
                       help='Output file to save results (JSON format)')
    parser.add_argument('--max_len', type=int, default=128,
                       help='Maximum decoding length')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size (not used currently, kept for compatibility)')
    parser.add_argument('--use_beam_search', action='store_true',
                       help='Use beam search decoding (only for Transformer)')
    parser.add_argument('--beam_size', type=int, default=5,
                       help='Beam search size')
    
    args = parser.parse_args()
    
    # Resolve test file path
    if not os.path.isabs(args.test_file):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        test_file = os.path.join(script_dir, args.test_file)
    else:
        test_file = args.test_file
    
    if not os.path.exists(test_file):
        raise FileNotFoundError(f"Test file not found: {test_file}")
    
    # Resolve checkpoint path
    if not os.path.isabs(args.checkpoint):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        checkpoint_path = os.path.join(script_dir, args.checkpoint)
    else:
        checkpoint_path = args.checkpoint
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # For RNN/Transformer, expect a .pt file
    if args.model_type in ['rnn', 'transformer']:
        if not checkpoint_path.endswith('.pt'):
            # Try to find best.pt in the directory
            best_path = os.path.join(checkpoint_path, 'best.pt')
            if os.path.exists(best_path):
                checkpoint_path = best_path
                print(f"Using best checkpoint: {checkpoint_path}")
            else:
                raise FileNotFoundError(f"Checkpoint file (.pt) not found. Expected 'best.pt' in: {checkpoint_path}")
    
    # Run test
    test_model(
        model_type=args.model_type,
        checkpoint_path=checkpoint_path,
        test_file=test_file,
        output_file=args.output_file,
        max_len=args.max_len,
        batch_size=args.batch_size,
        use_beam_search=args.use_beam_search,
        beam_size=args.beam_size
    )


if __name__ == '__main__':
    main()

