#!/usr/bin/env python3
"""
Perplexity evaluation on BLLIP-LG test set for TXL+hexatag ADD checkpoint.

Matches DTG / Transformer Grammars / TreeReg reporting:
  - Word-level perplexity (not subword/token PPL)
  - NLL aggregated as: sum all word NLLs across all sentences / total word count
  - First word of each sentence excluded from NLL (no predecessor)
  - EOS token excluded from word count and NLL (matches DTG)
  - BOS prepended (matches training format)

Usage:
  python evaluate_ppl_txl_spm.py \
      --model_name_or_path ckpt_TXL_ADD_T_NT_subword_V6/TXL__HEXA__bllip_lg/checkpoint-110016 \
      --tokenizer_name tokenizer/spm_bllip.model \
      --dataset_name hriaz/bllip-lg-hexatagged \
      --split test
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# SPM tokenizer wrapper (identical to training script)
# ─────────────────────────────────────────────────────────────────────────────

from sipe.data import SPMTokenizer
from sipe.tagging import load_tag_map

DEFAULT_T2ID = load_tag_map("t")
DEFAULT_NT2ID = load_tag_map("nt")


def map_tags(tag_seq, mapping):
    out = []
    for t in tag_seq:
        if isinstance(t, (int, np.integer)):
            out.append(int(t))
        else:
            out.append(mapping[t])
    return out


def ensure_list_of_str(x):
    if isinstance(x, list):
        return [str(v) for v in x]
    if isinstance(x, str):
        return x.strip().split()
    raise TypeError(f"Unsupported type: {type(x)}")


# ─────────────────────────────────────────────────────────────────────────────
# Per-sentence NLL  (word-level, matches eval scripts)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sentence_word_nlls(words, t_tags, nt_tags,
                       tokenizer, model, device, t2id, nt2id, use_tags):
    """
    Returns (word_nll, eos_nll).
    word_nll: list of length len(words), all words scored including first.
    eos_nll:  scalar NLL of EOS token.
    """
    unk = tokenizer.unk_token_id

    piece_ids    = [tokenizer.bos_token_id]
    piece_t_ids  = [-100]
    piece_nt_ids = [-100]
    word_piece_ranges = []

    for wi, word in enumerate(words):
        pieces = tokenizer.sp.EncodeAsIds(word) or [unk]
        start = len(piece_ids)
        for k, pid in enumerate(pieces):
            piece_ids.append(pid)
            if use_tags:
                if k == 0:
                    piece_t_ids.append(map_tags([t_tags[wi]], t2id)[0])
                    piece_nt_ids.append(map_tags([nt_tags[wi]], nt2id)[0])
                else:
                    piece_t_ids.append(-100)
                    piece_nt_ids.append(-100)
        word_piece_ranges.append((start, len(piece_ids) - 1))

    # Append EOS
    piece_ids.append(tokenizer.eos_token_id)
    if use_tags:
        piece_t_ids.append(-100)
        piece_nt_ids.append(-100)

    T = len(piece_ids)
    inp = torch.tensor([piece_ids], dtype=torch.long, device=device)

    kwargs = {"input_ids": inp}
    if use_tags:
        kwargs["terminal_ids"]    = torch.tensor([piece_t_ids],  dtype=torch.long, device=device)
        kwargs["nonterminal_ids"] = torch.tensor([piece_nt_ids], dtype=torch.long, device=device)

    out = model(**kwargs)
    log_probs = F.log_softmax(out.logits[0].float(), dim=-1)  # [T, vocab]

    # piece_nll[t] = NLL of predicting piece_ids[t] from position t-1
    # piece_nll[0] = 0.0 (BOS has no predecessor — BOS itself is not scored)
    piece_nll = [0.0]
    for t in range(T - 1):
        lp = log_probs[t, piece_ids[t + 1]].item()
        piece_nll.append(-lp)

    # Aggregate subword pieces to word level
    # word_piece_ranges start at index 1+ (after BOS), so piece_nll values
    # here are -log P(piece | previous), which is correct for all words
    # including the first (which is conditioned on BOS)
    word_nll = []
    for start, end in word_piece_ranges:
        word_nll.append(sum(piece_nll[start: end + 1]))

    # EOS NLL is the last element of piece_nll
    eos_nll = piece_nll[-1]

    # return word_nll, eos_nll
    
    return word_nll


# @torch.no_grad()
# def sentence_word_nlls(
#     words, t_tags, nt_tags,
#     tokenizer, model, device, t2id, nt2id, use_tags,
# ):
#     """
#     Returns a list of per-word NLLs of length len(words).
#     word_nlls[0] = 0.0  (first word, no predecessor)
#     EOS is NOT included in the returned list.

#     Subword pieces for word i are summed:
#       word_nll[i] = sum_j  -log P(piece_j | all previous pieces)
#     """
#     unk = tokenizer.unk_token_id


#     for wi, word in enumerate(words):
#         pieces = tokenizer.sp.EncodeAsIds(word) or [unk]
#         start = len(piece_ids)
#         for k, pid in enumerate(pieces):
#             piece_ids.append(pid)
#             if use_tags:
#                 if k == 0:
#                     piece_t_ids.append(map_tags([t_tags[wi]], t2id)[0])
#                     piece_nt_ids.append(map_tags([nt_tags[wi]], nt2id)[0])
#                 else:
#                     piece_t_ids.append(-100)
#                     piece_nt_ids.append(-100)
#         word_piece_ranges.append((start, len(piece_ids) - 1))

#     # Append EOS (needed for model forward; not scored)
#     piece_ids.append(tokenizer.eos_token_id)
#     if use_tags:
#         piece_t_ids.append(-100)
#         piece_nt_ids.append(-100)


#     kwargs = {"input_ids": inp}
#     if use_tags:
#         kwargs["terminal_ids"]    = torch.tensor([piece_t_ids],  dtype=torch.long, device=device)
#         kwargs["nonterminal_ids"] = torch.tensor([piece_nt_ids], dtype=torch.long, device=device)



#     # Aggregate to word level
#     word_nll = []
#     for start, end in word_piece_ranges:
#         word_nll.append(sum(piece_nll[start: end + 1]))

#     # Zero out first word (no predecessor, matches DTG convention)
#     if word_nll:
#         word_nll[0] = 0.0

#     return word_nll  # length == len(words)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Word-level PPL on BLLIP-LG test — DTG-style")
    ap.add_argument("--model_name_or_path", required=True)
    ap.add_argument("--tokenizer_name",     required=True,
                    help="Path to SPM .model file")
    ap.add_argument("--dataset_name",       default="hriaz/bllip-lg-hexatagged")
    ap.add_argument("--split",              default="test")
    ap.add_argument("--text_column",        default="text")
    ap.add_argument("--t_column",           default="T")
    ap.add_argument("--nt_column",          default="NT")
    ap.add_argument("--device",             default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output_path",        default=None,
                    help="write the summary to this JSON file")
    ap.add_argument("--score_first_word",   action="store_true",
                    help="score the first word too; off matches the DTG/TreeReg convention")
    ap.add_argument("--score_eos",          action="store_true",
                    help="include the EOS token in the word count")
    ap.add_argument("--max_sentences",      type=int, default=0,
                    help="Cap number of sentences (0 = all). Useful for debugging.")
    args = ap.parse_args()

    from sipe.models.transfo_xl import TransfoXLConfig, TransfoXLLMHeadModel

    device    = torch.device(args.device)
    tokenizer = SPMTokenizer(args.tokenizer_name)

    config = TransfoXLConfig.from_pretrained(args.model_name_or_path)
    # Force inference-only mode — no prior loss
    config.prior_loss_mode = "optimize_just_token_loss"

    use_tags = (
        getattr(config, "num_terminals",    0) > 0 or
        getattr(config, "num_nonterminals", 0) > 0
    )
    t2id  = DEFAULT_T2ID  if use_tags else None
    nt2id = DEFAULT_NT2ID if use_tags else None

    print("=" * 60)
    print(f"Model:      {args.model_name_or_path}")
    print(f"Tokenizer:  {args.tokenizer_name}  (vocab={tokenizer.vocab_size})")
    print(f"use_tags:   {use_tags}")
    print(f"Dataset:    {args.dataset_name}  split={args.split}")
    print(f"Device:     {device}")
    print("=" * 60)

    model = TransfoXLLMHeadModel.from_pretrained(args.model_name_or_path, config=config)
    model.to(device)
    model.eval()

    ds = load_dataset(args.dataset_name, split=args.split)
    if args.max_sentences > 0:
        ds = ds.select(range(min(args.max_sentences, len(ds))))

    total_nll   = 0.0
    # total_words = 0  # excludes first word of each sentence (no predecessor)
    total_words = 0 # excludes first word per sentence and EOS (DTG convention)
    n_sentences = 0

    for ex in tqdm(ds, desc="PPL eval"):
        words   = ensure_list_of_str(ex[args.text_column])
        t_tags  = ensure_list_of_str(ex[args.t_column])  if use_tags else None
        nt_tags = ensure_list_of_str(ex[args.nt_column]) if use_tags else None

        if len(words) == 0:
            continue

        
        word_nll = sentence_word_nlls(
            words=words, t_tags=t_tags, nt_tags=nt_tags,
            tokenizer=tokenizer, model=model,
            device=device, t2id=t2id, nt2id=nt2id, use_tags=use_tags,
        )
                
        # DTG / TreeReg convention: skip the first word, which has no predecessor,
        # and leave EOS out of the count. Both are switchable.
        start = 0 if args.score_first_word else 1
        total_nll   += sum(word_nll[start:])
        total_words += len(words) - start
        if args.score_eos:
            total_words += 1
        
        n_sentences += 1
        
    ppl = np.exp(total_nll / total_words)

    print("\n" + "=" * 60)
    print(f"Sentences evaluated:  {n_sentences:,}")
    print(f"Words scored:         {total_words:,}")
    print(f"Total NLL (nats):     {total_nll:.4f}")
    print(f"Avg NLL per word:     {total_nll / total_words:.4f}")
    print(f"Word-level PPL:       {ppl:.2f}")
    print("=" * 60)

    if args.output_path:
        summary = {
            "model": args.model_name_or_path,
            "dataset": args.dataset_name,
            "split": args.split,
            "use_tags": use_tags,
            "score_first_word": args.score_first_word,
            "score_eos": args.score_eos,
            "n_sentences": n_sentences,
            "n_words": total_words,
            "total_nll": float(total_nll),
            "nll_per_word": float(total_nll / total_words),
            "word_ppl": float(ppl),
        }
        Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"wrote {args.output_path}")


if __name__ == "__main__":
    main()