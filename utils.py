import torch
import torch.nn.functional as F
import math
from collections import Counter

def calculate_bleu(reference, candidate, n=4, smooth=False):
    if len(candidate) == 0:
        return 0.0
    
    precisions = []
    for i in range(1, n + 1):
        ref_ngrams = get_ngrams(reference, i)
        cand_ngrams = get_ngrams(candidate, i)
        
        if len(cand_ngrams) == 0:
            precisions.append(0.0)
            continue
        
        matches = 0
        ref_counter = Counter(ref_ngrams)
        cand_counter = Counter(cand_ngrams)
        
        for ngram, count in cand_counter.items():
            matches += min(count, ref_counter.get(ngram, 0))
        
        if smooth and matches == 0:
            precision = 0.1 / len(cand_ngrams)
        else:
            precision = matches / len(cand_ngrams)
        
        precisions.append(precision)
    
    if not smooth and any(p == 0 for p in precisions):
        return 0.0
    
    log_precision = sum(math.log(p if p > 0 else 1e-9) for p in precisions) / n
    
    # 长度惩罚 (BP)
    if len(candidate) < len(reference):
        bp = math.exp(1 - len(reference) / len(candidate))
    else:
        bp = 1.0
        
    return bp * math.exp(log_precision)


def calculate_bleu_corpus(references, candidates, n=4):
    strict_scores = []
    smooth_scores = []
    
    for ref, cand in zip(references, candidates):
        # 计算严格版
        strict_scores.append(calculate_bleu(ref, cand, n, smooth=False))
        # 计算平滑版
        smooth_scores.append(calculate_bleu(ref, cand, n, smooth=True))
    
    avg_strict = sum(strict_scores) / len(strict_scores) if strict_scores else 0.0
    avg_smooth = sum(smooth_scores) / len(smooth_scores) if smooth_scores else 0.0
    
    return avg_strict, avg_smooth


def get_ngrams(tokens, n):
    """Get n-gram list"""
    ngrams = []
    for i in range(len(tokens) - n + 1):
        ngram = tuple(tokens[i:i+n])
        ngrams.append(ngram)
    return ngrams


def greedy_decode(model, src, src_mask, max_len, start_token, end_token, device):
    """
    Greedy decoding
    
    Args:
        model: Model
        src: [batch_size, src_len] Source sequence
        src_mask: [batch_size, 1, src_len] Source sequence mask
        max_len: Maximum decoding length
        start_token: Start token ID
        end_token: End token ID
        device: Device
    
    Returns:
        decoded: [batch_size, decoded_len] Decoded sequence
    """
    model.eval()
    batch_size = src.size(0)
    
    if src_mask is None:
        src_mask = (src != 0).unsqueeze(1)
    
    # Encode
    encoder_hidden = None
    if hasattr(model, 'decoder') and hasattr(model.decoder, 'pos_encoding'):
        # Transformer model
        encoder_output = model.encoder(src, src_mask)
    else:
        # RNN model
        encoder_output, encoder_hidden = model.encoder(src)
        src_mask = (src != 0).long()
    
    # Initialize decoding
    decoded = torch.full((batch_size, 1), start_token, dtype=torch.long, device=device)
    
    if hasattr(model, 'decoder') and hasattr(model.decoder, 'pos_encoding'):
        # Transformer model
        with torch.no_grad():
            for _ in range(max_len):
                tgt_mask = model.generate_square_subsequent_mask(
                    decoded.size(1), device
                ).unsqueeze(0).expand(batch_size, -1, -1)
                
                decoder_output = model.decoder(
                    decoded, encoder_output, src_mask, tgt_mask
                )
                
                next_token_logits = model.output_projection(decoder_output[:, -1, :])
                next_token = next_token_logits.argmax(dim=1).unsqueeze(1)
                
                decoded = torch.cat([decoded, next_token], dim=1)
                
                # Check if all sequences have ended
                if (next_token == end_token).all():
                    break
    else:
        # RNN model
        decoder_hidden = encoder_hidden
        with torch.no_grad():
            for _ in range(max_len):
                decoder_input = decoded[:, -1:]
                output, decoder_hidden = model.decoder.step(
                    decoder_input, decoder_hidden, encoder_output, src_mask
                )
                next_token = output.argmax(dim=1).unsqueeze(1)
                decoded = torch.cat([decoded, next_token], dim=1)
                
                if (next_token == end_token).all():
                    break
    
    return decoded


def beam_search_decode(model, src, src_mask, max_len, start_token, end_token, 
                       beam_size, device):
    """
    Beam Search decoding (simplified version, only supports Transformer)
    
    Args:
        model: Model (Transformer)
        src: [batch_size, src_len] Source sequence
        src_mask: [batch_size, 1, src_len] Source sequence mask
        max_len: Maximum decoding length
        start_token: Start token ID
        end_token: End token ID
        beam_size: Beam size
        device: Device
    
    Returns:
        best_hypothesis: [batch_size, decoded_len] Best decoded sequence
    """
    model.eval()
    batch_size = src.size(0)
    
    if src_mask is None:
        src_mask = (src != 0).unsqueeze(1)
    
    # Only implement beam search for single sample
    if batch_size > 1:
        # For batch processing, process one by one
        results = []
        for i in range(batch_size):
            src_single = src[i:i+1]
            src_mask_single = src_mask[i:i+1]
            result = beam_search_decode(
                model, src_single, src_mask_single, max_len, 
                start_token, end_token, beam_size, device
            )
            results.append(result)
        return torch.cat(results, dim=0)
    
    # Encode (only once)
    with torch.no_grad():
        encoder_output = model.encoder(src, src_mask)
        
        # Initialize beam
        # Each beam is (sequence, log_prob)
        beams = [([start_token], 0.0)]
        finished = []
        
        for step in range(max_len):
            candidates = []
            
            for sequence, score in beams:
                if sequence[-1] == end_token:
                    finished.append((sequence, score))
                    continue
                
                # Decode
                decoded_tensor = torch.tensor([sequence], dtype=torch.long, device=device)
                tgt_mask = model.generate_square_subsequent_mask(
                    decoded_tensor.size(1), device
                ).unsqueeze(0)
                
                decoder_output = model.decoder(
                    decoded_tensor, encoder_output, src_mask, tgt_mask
                )
                
                next_token_logits = model.output_projection(decoder_output[:, -1, :])
                next_token_probs = F.log_softmax(next_token_logits, dim=-1)
                
                # Get top-k
                top_probs, top_indices = next_token_probs.topk(beam_size, dim=1)
                
                for i in range(beam_size):
                    new_sequence = sequence + [top_indices[0, i].item()]
                    new_score = score + top_probs[0, i].item()
                    candidates.append((new_sequence, new_score))
            
            if not candidates:
                break
            
            # Select top beam_size
            candidates.sort(key=lambda x: x[1], reverse=True)
            beams = candidates[:beam_size]
        
        # Add unfinished sequences
        finished.extend(beams)
        
        # Select highest scoring
        if finished:
            finished.sort(key=lambda x: x[1] / len(x[0]), reverse=True)  # Length normalization
            best_sequence = finished[0][0]
        else:
            best_sequence = [start_token, end_token]
        
        return torch.tensor([best_sequence], dtype=torch.long, device=device)
