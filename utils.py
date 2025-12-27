import torch
import torch.nn.functional as F
import math
from collections import Counter

def calculate_bleu(reference, candidate, n=4):
    """
    Calculate BLEU score (simplified version for basic evaluation)
    
    Args:
        reference: Reference translation (list of tokens)
        candidate: Candidate translation (list of tokens)
        n: Maximum n for n-gram
    
    Returns:
        bleu_score: BLEU score (between 0-1)
    """
    if len(candidate) == 0:
        return 0.0
    
    # Calculate precision for each n-gram
    precisions = []
    
    for i in range(1, n + 1):
        # Get n-grams
        ref_ngrams = get_ngrams(reference, i)
        cand_ngrams = get_ngrams(candidate, i)
        
        if len(cand_ngrams) == 0:
            precisions.append(0.0)
            continue
        
        # Count matched n-grams
        matches = 0
        ref_counter = Counter(ref_ngrams)
        cand_counter = Counter(cand_ngrams)
        
        for ngram, count in cand_counter.items():
            matches += min(count, ref_counter.get(ngram, 0))
        
        precision = matches / len(cand_ngrams)
        precisions.append(precision)
    
    # Calculate geometric mean (if any precision is 0, BLEU is 0)
    if any(p == 0 for p in precisions):
        return 0.0
    
    # Brevity Penalty
    if len(candidate) < len(reference):
        bp = math.exp(1 - len(reference) / len(candidate))
    else:
        bp = 1.0
    
    # Geometric mean
    log_precision = sum(math.log(p) for p in precisions) / n
    bleu = bp * math.exp(log_precision)
    
    return bleu


def get_ngrams(tokens, n):
    """Get n-gram list"""
    ngrams = []
    for i in range(len(tokens) - n + 1):
        ngram = tuple(tokens[i:i+n])
        ngrams.append(ngram)
    return ngrams


def calculate_bleu_corpus(references, candidates, n=4):
    """
    Calculate average BLEU score for entire corpus
    
    Args:
        references: List of reference translations (each element is a list of tokens)
        candidates: List of candidate translations (each element is a list of tokens)
        n: Maximum n for n-gram
    
    Returns:
        avg_bleu: Average BLEU score
    """
    assert len(references) == len(candidates), \
        f"References and candidates must have the same length: {len(references)} vs {len(candidates)}"
    
    bleu_scores = []
    for ref, cand in zip(references, candidates):
        bleu = calculate_bleu(ref, cand, n)
        bleu_scores.append(bleu)
    
    return sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0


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
