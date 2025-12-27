import json
import torch
import jieba
import re
import argparse
from collections import Counter
from torch.utils.data import Dataset, DataLoader

# Tokenization functions
def tokenize_cn(text):
    """Chinese tokenization using jieba"""
    text = re.sub(r'\s+', ' ', text.strip())
    return list(jieba.cut(text))

def tokenize_en(text):
    """English tokenization (simple space-based, can be extended to BPE etc.)"""
    text = text.lower().strip()
    # Handle punctuation
    text = re.sub(r"([.!?])", r" \1", text)
    text = re.sub(r"[^a-zA-Z.!?]+", r" ", text)
    return text.split()

class Vocab:
    """Vocabulary class"""
    def __init__(self, tokens, min_freq=2, max_size=None):
        self.special_tokens = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}
        self.stoi = self.special_tokens.copy()
        self.itos = {v: k for k, v in self.stoi.items()}
        
        # Count token frequencies
        token_freq = Counter(tokens)
        # Sort by frequency
        sorted_tokens = sorted(token_freq.items(), key=lambda x: x[1], reverse=True)
        
        curr_idx = len(self.special_tokens)
        for token, freq in sorted_tokens:
            if freq >= min_freq:
                if max_size and curr_idx >= max_size:
                    break
                self.stoi[token] = curr_idx
                self.itos[curr_idx] = token
                curr_idx += 1
    
    def __len__(self):
        return len(self.itos)
    
    def encode(self, tokens):
        """Encode token list to ID list"""
        return [self.stoi.get(t, self.special_tokens["<unk>"]) for t in tokens]
    
    def decode(self, ids, remove_special=False):
        """Decode ID list to token list"""
        tokens = [self.itos.get(i, "<unk>") for i in ids]
        if remove_special:
            tokens = [t for t in tokens if t not in ["<pad>", "<sos>", "<eos>", "<unk>"]]
        return tokens

class TranslationDataset(Dataset):
    """Translation dataset"""
    def __init__(self, jsonl_file, src_vocab=None, trg_vocab=None, 
                 max_len=128, build_vocab=False, min_freq=2, max_vocab_size=None):
        # Load data
        self.pairs = []
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                src_text = data['zh']
                trg_text = data['en']
                # Filter out overly long sentences
                if len(src_text) <= max_len * 10 and len(trg_text) <= max_len * 10:
                    self.pairs.append((src_text, trg_text))
        
        # Tokenization
        src_tokens_all = []
        trg_tokens_all = []
        self.tokenized_pairs = []
        
        for src, trg in self.pairs:
            src_tokens = tokenize_cn(src)
            trg_tokens = tokenize_en(trg)
            # Filter out overly long token sequences
            if len(src_tokens) <= max_len and len(trg_tokens) <= max_len:
                self.tokenized_pairs.append((src_tokens, trg_tokens))
                if build_vocab:
                    src_tokens_all.extend(src_tokens)
                    trg_tokens_all.extend(trg_tokens)
        
        # Build vocabulary
        if build_vocab:
            self.src_vocab = Vocab(src_tokens_all, min_freq=min_freq, max_size=max_vocab_size)
            self.trg_vocab = Vocab(trg_tokens_all, min_freq=min_freq, max_size=max_vocab_size)
        else:
            self.src_vocab = src_vocab
            self.trg_vocab = trg_vocab
    
    def __len__(self):
        return len(self.tokenized_pairs)
    
    def __getitem__(self, idx):
        src_tokens, trg_tokens = self.tokenized_pairs[idx]
        # Add special tokens: <sos> and <eos>
        src_ids = [self.src_vocab.special_tokens["<sos>"]] + \
                  self.src_vocab.encode(src_tokens) + \
                  [self.src_vocab.special_tokens["<eos>"]]
        trg_ids = [self.trg_vocab.special_tokens["<sos>"]] + \
                  self.trg_vocab.encode(trg_tokens) + \
                  [self.trg_vocab.special_tokens["<eos>"]]
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(trg_ids, dtype=torch.long)

def collate_fn(batch, pad_idx=0):
    """Batch processing function, handles padding for variable-length sequences"""
    src_list, trg_list = zip(*batch)
    src_padded = torch.nn.utils.rnn.pad_sequence(
        src_list, padding_value=pad_idx, batch_first=True
    )
    trg_padded = torch.nn.utils.rnn.pad_sequence(
        trg_list, padding_value=pad_idx, batch_first=True
    )
    return src_padded, trg_padded

def load_data(train_file, valid_file, test_file=None, 
              max_len=128, min_freq=2, max_vocab_size=None):
    """Load and preprocess data"""
    # Build vocabulary from training set
    train_dataset = TranslationDataset(
        train_file, max_len=max_len, build_vocab=True, 
        min_freq=min_freq, max_vocab_size=max_vocab_size
    )
    src_vocab = train_dataset.src_vocab
    trg_vocab = train_dataset.trg_vocab
    
    # Load validation and test sets using the same vocabulary
    valid_dataset = TranslationDataset(
        valid_file, src_vocab=src_vocab, trg_vocab=trg_vocab, max_len=max_len
    )
    
    test_dataset = None
    if test_file:
        test_dataset = TranslationDataset(
            test_file, src_vocab=src_vocab, trg_vocab=trg_vocab, max_len=max_len
        )
    
    return train_dataset, valid_dataset, test_dataset, src_vocab, trg_vocab

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess translation dataset')
    parser.add_argument('--data_dir', type=str,
                       default='data/AP0004_MidtermFinal_translation_dataset_zh_en',
                       help='Data directory')
    parser.add_argument('--train_file', type=str, default='train_10k.jsonl',
                       help='Training file name')
    parser.add_argument('--valid_file', type=str, default='valid.jsonl',
                       help='Validation file name')
    parser.add_argument('--test_file', type=str, default='test.jsonl',
                       help='Test file name')
    parser.add_argument('--max_len', type=int, default=128,
                       help='Maximum sequence length')
    parser.add_argument('--min_freq', type=int, default=2,
                       help='Minimum token frequency')
    
    args = parser.parse_args()
    
    # Test data loading
    train_file = f"{args.data_dir}/{args.train_file}"
    valid_file = f"{args.data_dir}/{args.valid_file}"
    test_file = f"{args.data_dir}/{args.test_file}"
    
    print("Loading and preprocessing data...")
    train_dataset, valid_dataset, test_dataset, src_vocab, trg_vocab = load_data(
        train_file, valid_file, test_file,
        max_len=args.max_len,
        min_freq=args.min_freq
    )
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Valid dataset size: {len(valid_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    print(f"Source vocabulary size: {len(src_vocab)}")
    print(f"Target vocabulary size: {len(trg_vocab)}")
    
    # Test a sample
    src, trg = train_dataset[0]
    print(f"\nSample source sequence length: {len(src)}")
    print(f"Sample target sequence length: {len(trg)}")
    print(f"Source tokens: {src_vocab.decode(src.tolist())}")
    print(f"Target tokens: {trg_vocab.decode(trg.tolist())}")
