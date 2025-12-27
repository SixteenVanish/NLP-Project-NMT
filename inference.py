import torch
import argparse
import os
import json
import jieba

from data_process import tokenize_cn, tokenize_en
from models.rnn_nmt import RNNSeq2Seq
from models.transformer_nmt import TransformerNMT
from utils import greedy_decode, beam_search_decode

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def translate_sentence(model, sentence, src_vocab, trg_vocab, model_type='rnn',
                       max_len=128, use_beam_search=False, beam_size=5):
    """
    翻译单个句子
    
    Args:
        model: 模型
        sentence: 源语言句子（中文）
        src_vocab: 源语言词汇表
        trg_vocab: 目标语言词汇表
        model_type: 模型类型
        max_len: 最大解码长度
        use_beam_search: 是否使用beam search
        beam_size: beam大小
    
    Returns:
        translated: 翻译结果（英文token列表）
    """
    model.eval()
    
    # 分词和编码
    src_tokens = tokenize_cn(sentence)
    src_ids = [src_vocab.special_tokens["<sos>"]] + \
              src_vocab.encode(src_tokens) + \
              [src_vocab.special_tokens["<eos>"]]
    
    src_tensor = torch.tensor([src_ids], dtype=torch.long).to(device)
    
    sos_token = trg_vocab.special_tokens["<sos>"]
    eos_token = trg_vocab.special_tokens["<eos>"]
    
    # 解码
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
        
        # 解码为token列表
        decoded_tokens = trg_vocab.decode(
            decoded[0].cpu().tolist(), remove_special=True
        )
    
    return decoded_tokens


def main():
    parser = argparse.ArgumentParser(description='Inference script for NMT')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型checkpoint路径')
    parser.add_argument('--model_type', type=str, default='rnn',
                       choices=['rnn', 'transformer'],
                       help='模型类型')
    parser.add_argument('--input', type=str, default=None,
                       help='输入句子（中文）')
    parser.add_argument('--input_file', type=str, default=None,
                       help='输入文件（每行一个中文句子）')
    parser.add_argument('--output_file', type=str, default=None,
                       help='输出文件')
    parser.add_argument('--max_len', type=int, default=128,
                       help='最大解码长度')
    parser.add_argument('--use_beam_search', action='store_true',
                       help='使用beam search解码')
    parser.add_argument('--beam_size', type=int, default=5,
                       help='Beam search的大小')
    
    args = parser.parse_args()
    
    # 加载checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # 获取词汇表
    src_vocab = checkpoint['src_vocab']
    trg_vocab = checkpoint['trg_vocab']
    
    # 加载配置
    config_path = args.checkpoint.replace('_best.pt', '_config.json')
    config = {}
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    
    # 创建模型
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
    
    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    print("Model loaded successfully!")
    
    # 处理输入
    if args.input:
        # 单个句子
        sentences = [args.input]
    elif args.input_file:
        # 从文件读取
        with open(args.input_file, 'r', encoding='utf-8') as f:
            sentences = [line.strip() for line in f if line.strip()]
    else:
        # 交互模式
        print("\n进入交互模式，输入中文句子进行翻译（输入'exit'退出）:")
        sentences = []
        while True:
            sentence = input("\n输入: ")
            if sentence.lower() == 'exit':
                break
            if sentence.strip():
                sentences.append(sentence)
    
    # 翻译
    results = []
    for sentence in sentences:
        translated_tokens = translate_sentence(
            model, sentence, src_vocab, trg_vocab, args.model_type,
            args.max_len, args.use_beam_search, args.beam_size
        )
        translated = ' '.join(translated_tokens)
        results.append(translated)
        
        print(f"\n原文: {sentence}")
        print(f"翻译: {translated}")
    
    # 保存结果
    if args.output_file:
        with open(args.output_file, 'w', encoding='utf-8') as f:
            for result in results:
                f.write(result + '\n')
        print(f"\n结果已保存到 {args.output_file}")


if __name__ == '__main__':
    main()

