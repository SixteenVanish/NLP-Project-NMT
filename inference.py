import torch
import argparse
import os
import json
import jieba

from data_process import tokenize_cn, tokenize_en
from models.rnn_nmt import RNNSeq2Seq
from models.transformer_nmt import TransformerNMT
from utils import greedy_decode, beam_search_decode
import data_process

if hasattr(torch.serialization, 'add_safe_globals'):
    torch.serialization.add_safe_globals([data_process.Vocab])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def translate_sentence(model, sentence, src_vocab, trg_vocab, model_type='rnn',
                       max_len=128, use_beam_search=False, beam_size=5):
    model.eval()
    
    # tokenize and encode
    src_tokens = tokenize_cn(sentence)
    src_ids = [src_vocab.special_tokens["<sos>"]] + \
              src_vocab.encode(src_tokens) + \
              [src_vocab.special_tokens["<eos>"]]
    
    src_tensor = torch.tensor([src_ids], dtype=torch.long).to(device)
    
    sos_token = trg_vocab.special_tokens["<sos>"]
    eos_token = trg_vocab.special_tokens["<eos>"]
    
    # decode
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
        
        # decode to token list
        decoded_tokens = trg_vocab.decode(
            decoded[0].cpu().tolist(), remove_special=True
        )
    
    return decoded_tokens


def main():
    parser = argparse.ArgumentParser(description='Inference script for NMT')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Checkpoint path')
    parser.add_argument('--model_type', type=str, default='rnn',
                       choices=['rnn', 'transformer'],
                       help='Model type')
    parser.add_argument('--input', type=str, default=None,
                       help='Input sentence (Chinese)')
    parser.add_argument('--input_file', type=str, default=None,
                       help='Input file (one sentence per line)')
    parser.add_argument('--output_file', type=str, default=None,
                       help='Output file')
    parser.add_argument('--max_len', type=int, default=128,
                       help='Maximum decoding length')
    parser.add_argument('--use_beam_search', action='store_true',
                       help='Use beam search decoding')
    parser.add_argument('--beam_size', type=int, default=5,
                       help='Beam search size')
    
    args = parser.parse_args()
    
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    src_vocab = checkpoint['src_vocab']
    trg_vocab = checkpoint['trg_vocab']
    
    config_path = args.checkpoint.replace('_best.pt', '_config.json')
    config = {}
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    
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
    print("Model loaded successfully!")
    
    if args.input:
        sentences = [args.input]
    elif args.input_file:
        with open(args.input_file, 'r', encoding='utf-8') as f:
            sentences = [line.strip() for line in f if line.strip()]
    else:
        print("\nEnter interactive mode, input Chinese sentences for translation (enter 'exit' to exit):")
        sentences = []
        while True:
            sentence = input("\nInput: ")
            if sentence.lower() == 'exit':
                break
            if sentence.strip():
                sentences.append(sentence)
    
    results = []
    for sentence in sentences:
        translated_tokens = translate_sentence(
            model, sentence, src_vocab, trg_vocab, args.model_type,
            args.max_len, args.use_beam_search, args.beam_size
        )
        translated = ' '.join(translated_tokens)
        results.append(translated)
        
        print(f"\nOriginal: {sentence}")
        print(f"Translation: {translated}")
    
    if args.output_file:
        with open(args.output_file, 'w', encoding='utf-8') as f:
            for result in results:
                f.write(result + '\n')
        print(f"\nResults saved to {args.output_file}")


if __name__ == '__main__':
    main()

