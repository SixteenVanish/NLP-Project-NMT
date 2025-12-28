import torch
import torch.nn.functional as F
import math
from collections import Counter

from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction


def calculate_bleu_corpus(references, candidates, n=4):
    """
    Calculate corpus average BLEU using NLTK
    strict: strict mode, no smoothing
    smooth: smooth mode, using SmoothingFunction().method1
    """
    strict_scores = []
    smooth_scores = []
    
    # initialize smoothing method 1
    chencherry = SmoothingFunction() 
    
    # NLTK weight configuration, e.g. (0.25, 0.25, 0.25, 0.25) for n=4
    weights = tuple([1.0 / n] * n)
    
    for ref, cand in zip(references, candidates):
        # NLTK sentence_bleu receives reference list (possibly multiple reference sentences) and candidate sentence
        # Note: ref needs to be wrapped as [ref], because a candidate sentence can correspond to multiple reference sentences
        
        # 1. Calculate strict mode (no smoothing)
        # If the n-gram matching is 0, the result will be 0
        score_strict = sentence_bleu([ref], cand, weights=weights)
        strict_scores.append(score_strict)
        
        # 2. Calculate smooth mode (Method 1)
        # method1 will add a very small epsilon to the n-gram score for 0 matching
        score_smooth = sentence_bleu(
            [ref], 
            cand, 
            weights=weights, 
            smoothing_function=chencherry.method1
        )
        smooth_scores.append(score_smooth)
    
    avg_strict = sum(strict_scores) / len(strict_scores) if strict_scores else 0.0
    avg_smooth = sum(smooth_scores) / len(smooth_scores) if smooth_scores else 0.0
    
    return avg_strict, avg_smooth


def calculate_corpus_level_bleu(references, candidates, n=4):
    # convert references to [[[ref1]], [[ref2]], ...] format
    formatted_refs = [[r] for r in references]
    weights = tuple([1.0 / n] * n)
    chencherry = SmoothingFunction()
    
    # strict mode
    strict = corpus_bleu(formatted_refs, candidates, weights=weights)
    # smooth mode
    smooth = corpus_bleu(formatted_refs, candidates, weights=weights, smoothing_function=chencherry.method1)
    
    return strict, smooth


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
