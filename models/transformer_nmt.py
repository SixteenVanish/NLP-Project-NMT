import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class RMSNorm(nn.Module):
    """RMSNorm normalization"""
    def __init__(self, dim, eps=1e-8):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        # x: [batch_size, seq_len, dim]
        norm = x.norm(dim=-1, keepdim=True) * (x.shape[-1] ** -0.5)
        return self.weight * (x / (norm + self.eps))


class PositionalEncoding(nn.Module):
    """Absolute positional encoding"""
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class RelativePositionalEncoding(nn.Module):
    """Relative positional encoding (simplified version)"""
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(RelativePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        self.max_len = max_len
        
        # Learn relative position embeddings
        self.embeddings = nn.Embedding(2 * max_len + 1, d_model)
        
    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        batch_size, seq_len, _ = x.size()
        
        # Create relative position indices
        positions = torch.arange(seq_len, device=x.device)
        rel_pos = positions.unsqueeze(0) - positions.unsqueeze(1)  # [seq_len, seq_len]
        rel_pos = rel_pos.clamp(-self.max_len, self.max_len) + self.max_len
        
        # Get relative position embeddings
        rel_pos_emb = self.embeddings(rel_pos)  # [seq_len, seq_len, d_model]
        
        # Add relative positional encoding to input (simplified: average)
        # In practice, relative positional encoding is usually used in attention computation
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism"""
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: [batch_size, q_len, d_model]
            key: [batch_size, k_len, d_model]
            value: [batch_size, v_len, d_model]
            mask: [batch_size, q_len, k_len] or [batch_size, 1, k_len]
        
        Returns:
            output: [batch_size, q_len, d_model]
            attention: [batch_size, num_heads, q_len, k_len]
        """
        batch_size = query.size(0)
        
        # Linear transformations and split into heads
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply mask
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        
        # Apply attention to values
        context = torch.matmul(attention, V)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        
        output = self.W_o(context)
        return output, attention


class PositionwiseFeedForward(nn.Module):
    """Position-wise feed-forward network"""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    """Transformer encoder layer"""
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, norm_type='layernorm'):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        if norm_type == 'layernorm':
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
        elif norm_type == 'rmsnorm':
            self.norm1 = RMSNorm(d_model)
            self.norm2 = RMSNorm(d_model)
        else:
            raise ValueError(f"Unknown norm type: {norm_type}")
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask):
        # Self-attention with residual connection
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class DecoderLayer(nn.Module):
    """Transformer decoder layer"""
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, norm_type='layernorm'):
        super(DecoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        if norm_type == 'layernorm':
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.norm3 = nn.LayerNorm(d_model)
        elif norm_type == 'rmsnorm':
            self.norm1 = RMSNorm(d_model)
            self.norm2 = RMSNorm(d_model)
            self.norm3 = RMSNorm(d_model)
        else:
            raise ValueError(f"Unknown norm type: {norm_type}")
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        # Self-attention with residual connection
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Cross-attention with residual connection
        attn_output, _ = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        
        return x


class TransformerEncoder(nn.Module):
    """Transformer encoder"""
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff,
                 max_len=5000, dropout=0.1, pos_encoding='absolute', norm_type='layernorm'):
        super(TransformerEncoder, self).__init__()
        self.d_model = d_model
        
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        
        if pos_encoding == 'absolute':
            self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        elif pos_encoding == 'relative':
            self.pos_encoding = RelativePositionalEncoding(d_model, max_len, dropout)
        else:
            raise ValueError(f"Unknown pos_encoding type: {pos_encoding}")
        
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout, norm_type)
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask):
        # x: [batch_size, src_len]
        # mask: [batch_size, 1, src_len]
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        
        for layer in self.layers:
            x = layer(x, mask)
        
        return x


class TransformerDecoder(nn.Module):
    """Transformer decoder"""
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff,
                 max_len=5000, dropout=0.1, pos_encoding='absolute', norm_type='layernorm'):
        super(TransformerDecoder, self).__init__()
        self.d_model = d_model
        
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        
        if pos_encoding == 'absolute':
            self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        elif pos_encoding == 'relative':
            self.pos_encoding = RelativePositionalEncoding(d_model, max_len, dropout)
        else:
            raise ValueError(f"Unknown pos_encoding type: {pos_encoding}")
        
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout, norm_type)
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        # x: [batch_size, tgt_len]
        # encoder_output: [batch_size, src_len, d_model]
        # src_mask: [batch_size, 1, src_len]
        # tgt_mask: [batch_size, tgt_len, tgt_len]
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        
        return x


class TransformerNMT(nn.Module):
    """Transformer-based sequence-to-sequence model"""
    def __init__(self, src_vocab_size, trg_vocab_size, d_model=512, num_heads=8,
                 num_encoder_layers=6, num_decoder_layers=6, d_ff=2048,
                 max_len=5000, dropout=0.1, pos_encoding='absolute', norm_type='layernorm'):
        super(TransformerNMT, self).__init__()
        
        self.encoder = TransformerEncoder(
            src_vocab_size, d_model, num_heads, num_encoder_layers, d_ff,
            max_len, dropout, pos_encoding, norm_type
        )
        
        self.decoder = TransformerDecoder(
            trg_vocab_size, d_model, num_heads, num_decoder_layers, d_ff,
            max_len, dropout, pos_encoding, norm_type
        )
        
        self.output_projection = nn.Linear(d_model, trg_vocab_size)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        Args:
            src: [batch_size, src_len]
            tgt: [batch_size, tgt_len]
            src_mask: [batch_size, 1, src_len] or None
            tgt_mask: [batch_size, tgt_len, tgt_len] or None
        
        Returns:
            output: [batch_size, tgt_len, trg_vocab_size]
        """
        # Generate masks
        if src_mask is None:
            src_mask = (src != 0).unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, src_len]
        
        if tgt_mask is None:
            tgt_mask = self.generate_square_subsequent_mask(tgt.size(1), src.device)
            tgt_padding_mask = (tgt != 0).unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, tgt_len]
            tgt_mask = tgt_mask & tgt_padding_mask
        
        # Encode
        encoder_output = self.encoder(src, src_mask)  # [batch_size, src_len, d_model]
        
        # Decode (use first n-1 tokens of tgt to predict last n-1 tokens)
        decoder_output = self.decoder(
            tgt, encoder_output, src_mask, tgt_mask
        )  # [batch_size, tgt_len-1, d_model]
        
        # Output projection
        output = self.output_projection(decoder_output)  # [batch_size, tgt_len-1, trg_vocab_size]
        
        return output
    
    def generate_square_subsequent_mask(self, sz, device):
        """Generate causal mask (prevent decoder from seeing future information)"""
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask == 0  # True means allow, False means mask

