import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Attention(nn.Module):
    """Attention mechanism base class"""
    def __init__(self, hidden_size, attention_type='dot'):
        super(Attention, self).__init__()
        self.hidden_size = hidden_size
        self.attention_type = attention_type
        
        if attention_type == 'dot':
            # Dot-product attention: score = h_t^T * h_s
            pass  # No additional parameters needed
        elif attention_type == 'multiplicative':
            # Multiplicative attention: score = h_t^T * W * h_s
            self.W = nn.Linear(hidden_size, hidden_size, bias=False)
        elif attention_type == 'additive':
            # Additive attention: score = v^T * tanh(W1*h_t + W2*h_s)
            self.W1 = nn.Linear(hidden_size, hidden_size, bias=False)
            self.W2 = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v = nn.Linear(hidden_size, 1, bias=False)
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")
    
    def forward(self, decoder_hidden, encoder_outputs, encoder_mask=None):
        """
        Args:
            decoder_hidden: [batch_size, hidden_size] Current decoder hidden state
            encoder_outputs: [batch_size, src_len, hidden_size] Encoder outputs
            encoder_mask: [batch_size, src_len] Encoder mask (1 for valid, 0 for padding)
        
        Returns:
            context: [batch_size, hidden_size] Context vector
            attention_weights: [batch_size, src_len] Attention weights
        """
        batch_size, src_len, hidden_size = encoder_outputs.size()
        
        if self.attention_type == 'dot':
            # Dot-product attention
            # decoder_hidden: [batch_size, hidden_size]
            # encoder_outputs: [batch_size, src_len, hidden_size]
            scores = torch.bmm(
                decoder_hidden.unsqueeze(1),  # [batch_size, 1, hidden_size]
                encoder_outputs.transpose(1, 2)  # [batch_size, hidden_size, src_len]
            ).squeeze(1)  # [batch_size, src_len]
        
        elif self.attention_type == 'multiplicative':
            # Multiplicative attention
            # decoder_hidden: [batch_size, hidden_size]
            # W(h_s): [batch_size, src_len, hidden_size]
            transformed = self.W(encoder_outputs)  # [batch_size, src_len, hidden_size]
            scores = torch.bmm(
                decoder_hidden.unsqueeze(1),  # [batch_size, 1, hidden_size]
                transformed.transpose(1, 2)  # [batch_size, hidden_size, src_len]
            ).squeeze(1)  # [batch_size, src_len]
        
        elif self.attention_type == 'additive':
            # Additive attention
            # h_t: [batch_size, hidden_size] -> [batch_size, 1, hidden_size]
            # h_s: [batch_size, src_len, hidden_size]
            decoder_expanded = decoder_hidden.unsqueeze(1).expand(-1, src_len, -1)
            # [batch_size, src_len, hidden_size]
            combined = torch.tanh(self.W1(decoder_expanded) + self.W2(encoder_outputs))
            scores = self.v(combined).squeeze(-1)  # [batch_size, src_len]
        
        # Apply mask
        if encoder_mask is not None:
            scores = scores.masked_fill(encoder_mask == 0, float('-inf'))
        
        # Compute attention weights
        attention_weights = F.softmax(scores, dim=1)  # [batch_size, src_len]
        
        # Compute context vector
        context = torch.bmm(
            attention_weights.unsqueeze(1),  # [batch_size, 1, src_len]
            encoder_outputs  # [batch_size, src_len, hidden_size]
        ).squeeze(1)  # [batch_size, hidden_size]
        
        return context, attention_weights


class Encoder(nn.Module):
    """RNN encoder with 2 unidirectional layers"""
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=2, 
                 cell_type='gru', dropout=0.1):
        super(Encoder, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell_type = cell_type.lower()
        
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        
        if self.cell_type == 'gru':
            self.rnn = nn.GRU(
                embed_size, hidden_size, num_layers=num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0
            )
        elif self.cell_type == 'lstm':
            self.rnn = nn.LSTM(
                embed_size, hidden_size, num_layers=num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0
            )
        else:
            raise ValueError(f"Unknown cell type: {cell_type}")
    
    def forward(self, src, src_lengths=None):
        """
        Args:
            src: [batch_size, src_len]
            src_lengths: [batch_size] Sequence lengths (for pack_padded_sequence)
        
        Returns:
            outputs: [batch_size, src_len, hidden_size]
            hidden: Last layer hidden state
        """
        embedded = self.embedding(src)  # [batch_size, src_len, embed_size]
        
        if src_lengths is not None:
            # Use pack_padded_sequence for efficiency
            embedded = nn.utils.rnn.pack_padded_sequence(
                embedded, src_lengths, batch_first=True, enforce_sorted=False
            )
        
        outputs, hidden = self.rnn(embedded)
        
        if src_lengths is not None:
            outputs, _ = nn.utils.rnn.pad_packed_sequence(
                outputs, batch_first=True
            )
        
        # outputs: [batch_size, src_len, hidden_size]
        # hidden: [num_layers, batch_size, hidden_size] (GRU) or tuple (LSTM)
        return outputs, hidden


class Decoder(nn.Module):
    """RNN decoder with 2 unidirectional layers and attention mechanism"""
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=2,
                 cell_type='gru', attention_type='dot', dropout=0.1):
        super(Decoder, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell_type = cell_type.lower()
        
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        
        # Input is embedding + context, so input dimension is embed_size + hidden_size
        if self.cell_type == 'gru':
            self.rnn = nn.GRU(
                embed_size + hidden_size, hidden_size, num_layers=num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0
            )
        elif self.cell_type == 'lstm':
            self.rnn = nn.LSTM(
                embed_size + hidden_size, hidden_size, num_layers=num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0
            )
        else:
            raise ValueError(f"Unknown cell type: {cell_type}")
        
        self.attention = Attention(hidden_size, attention_type)
        
        # Output layer: hidden -> vocab
        self.out = nn.Linear(hidden_size * 2, vocab_size)  # hidden + context
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, trg, hidden, encoder_outputs, encoder_mask=None):
        """
        Args:
            trg: [batch_size, trg_len] Target sequence
            hidden: Decoder hidden state
            encoder_outputs: [batch_size, src_len, hidden_size]
            encoder_mask: [batch_size, src_len]
        
        Returns:
            output: [batch_size, trg_len, vocab_size]
            hidden: Updated hidden state
        """
        batch_size, trg_len = trg.size()
        embedded = self.embedding(trg)  # [batch_size, trg_len, embed_size]
        embedded = self.dropout(embedded)
        
        outputs = []
        for t in range(trg_len):
            # Current time step input
            input_t = embedded[:, t:t+1, :]  # [batch_size, 1, embed_size]
            
            # Get current hidden state (take last layer)
            if self.cell_type == 'gru':
                hidden_t = hidden[-1]  # [batch_size, hidden_size]
            else:  # LSTM
                hidden_t = hidden[0][-1]  # [batch_size, hidden_size]
            
            # Compute attention
            context, _ = self.attention(hidden_t, encoder_outputs, encoder_mask)
            context = context.unsqueeze(1)  # [batch_size, 1, hidden_size]
            
            # Concatenate embedding and context
            rnn_input = torch.cat([input_t, context], dim=2)  # [batch_size, 1, embed_size + hidden_size]
            
            # RNN forward pass
            output_t, hidden = self.rnn(rnn_input, hidden)
            
            # Compute attention again (using new hidden state)
            if self.cell_type == 'gru':
                hidden_t_new = hidden[-1]  # [batch_size, hidden_size]
            else:  # LSTM
                hidden_t_new = hidden[0][-1]  # [batch_size, hidden_size]
            
            context_new, _ = self.attention(hidden_t_new, encoder_outputs, encoder_mask)
            
            # Concatenate hidden state and context
            output_concat = torch.cat([hidden_t_new, context_new], dim=1)  # [batch_size, hidden_size * 2]
            output_t = self.out(output_concat).unsqueeze(1)  # [batch_size, 1, vocab_size]
            
            outputs.append(output_t)
        
        outputs = torch.cat(outputs, dim=1)  # [batch_size, trg_len, vocab_size]
        return outputs, hidden
    
    def step(self, input_t, hidden, encoder_outputs, encoder_mask=None):
        """
        Single step decoding (for inference)
        Args:
            input_t: [batch_size, 1] Current input token
            hidden: Hidden state
            encoder_outputs: [batch_size, src_len, hidden_size]
            encoder_mask: [batch_size, src_len]
        
        Returns:
            output: [batch_size, vocab_size]
            hidden: Updated hidden state
        """
        embedded = self.embedding(input_t)  # [batch_size, 1, embed_size]
        
        # Get current hidden state
        if self.cell_type == 'gru':
            hidden_t = hidden[-1]  # [batch_size, hidden_size]
        else:  # LSTM
            hidden_t = hidden[0][-1]  # [batch_size, hidden_size]
        
        # Compute attention
        context, _ = self.attention(hidden_t, encoder_outputs, encoder_mask)
        context = context.unsqueeze(1)  # [batch_size, 1, hidden_size]
        
        # Concatenate embedding and context
        rnn_input = torch.cat([embedded, context], dim=2)  # [batch_size, 1, embed_size + hidden_size]
        
        # RNN forward pass
        output_t, hidden = self.rnn(rnn_input, hidden)
        
        # Compute attention again
        if self.cell_type == 'gru':
            hidden_t_new = hidden[-1]  # [batch_size, hidden_size]
        else:  # LSTM
            hidden_t_new = hidden[0][-1]  # [batch_size, hidden_size]
        
        context_new, _ = self.attention(hidden_t_new, encoder_outputs, encoder_mask)
        
        # Output
        output_concat = torch.cat([hidden_t_new, context_new], dim=1)  # [batch_size, hidden_size * 2]
        output = self.out(output_concat)  # [batch_size, vocab_size]
        
        return output, hidden


class RNNSeq2Seq(nn.Module):
    """RNN-based sequence-to-sequence model"""
    def __init__(self, src_vocab_size, trg_vocab_size, embed_size, hidden_size,
                 num_layers=2, cell_type='gru', attention_type='dot', dropout=0.1):
        super(RNNSeq2Seq, self).__init__()
        self.hidden_size = hidden_size
        self.cell_type = cell_type.lower()
        
        self.encoder = Encoder(
            src_vocab_size, embed_size, hidden_size, num_layers, cell_type, dropout
        )
        self.decoder = Decoder(
            trg_vocab_size, embed_size, hidden_size, num_layers, 
            cell_type, attention_type, dropout
        )
    
    def forward(self, src, trg, src_lengths=None, src_mask=None, 
                teacher_forcing_ratio=1.0):
        """
        Args:
            src: [batch_size, src_len]
            trg: [batch_size, trg_len]
            src_lengths: [batch_size]
            src_mask: [batch_size, src_len]
            teacher_forcing_ratio: Teacher Forcing ratio (1.0 for all, 0.0 for Free Running)
        
        Returns:
            output: [batch_size, trg_len, vocab_size]
        """
        # Encode
        encoder_outputs, encoder_hidden = self.encoder(src, src_lengths)
        
        # Initialize decoder hidden state (using encoder's last time step hidden state)
        if self.cell_type == 'lstm':
            # LSTM needs separate handling of h and c
            decoder_hidden = (
                encoder_hidden[0],  # h
                encoder_hidden[1]   # c
            )
        else:  # GRU
            decoder_hidden = encoder_hidden
        
        # Generate src_mask (if not provided)
        if src_mask is None:
            src_mask = (src != 0).long()  # [batch_size, src_len]
        
        batch_size, trg_len = trg.size()
        
        outputs = []
        decoder_input = trg[:, 0:1]  # [batch_size, 1] <sos>
        
        for t in range(trg_len):
            # Use decoder single step decoding
            output_t, decoder_hidden = self.decoder.step(
                decoder_input, decoder_hidden, encoder_outputs, src_mask
            )
            outputs.append(output_t.unsqueeze(1))  # [batch_size, 1, vocab_size]
            
            # Teacher Forcing vs Free Running
            if self.training and torch.rand(1).item() < teacher_forcing_ratio:
                # Teacher Forcing: use ground truth target token
                decoder_input = trg[:, t+1:t+2]  # [batch_size, 1]
            else:
                # Free Running: use model predicted token
                decoder_input = output_t.argmax(dim=1).unsqueeze(1)  # [batch_size, 1]
        
        outputs = torch.cat(outputs, dim=1)  # [batch_size, trg_len-1, vocab_size]
        return outputs
