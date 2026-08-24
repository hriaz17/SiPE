#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BLiMP evaluation for Transformer-XL + Hexa priors (ADD_T_NT) — SUBWORD SPM version.

Evaluation approach: ORIGINAL parse
  good sentence scored with parse_good (oracle tags)
  bad  sentence scored with parse_bad  (oracle tags)

Note: this is the oracle-tag setting. Both good and bad sentences are scored
with their respective gold hexatag sequences from the dataset. Numbers should
be reported / compared accordingly.

Sharding: pass --shard_id N --num_shards K to evaluate only configs
[N, N+K, N+2K, ...] of the BLiMP suite. Useful for parallelizing across GPUs.

Key differences from word-level script:
  1. SPMTokenizer instead of TransfoXLTokenizer
  2. Standard nn.Linear out_proj instead of adaptive softmax:
     out.logits are RAW logits — must apply log_softmax before gathering
  3. Subword alignment: first subword piece of each word gets the tag,
     continuation pieces get -100 (no tag injection)
"""


import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from datasets import load_dataset, get_dataset_config_names

SPIECE_UNDERLINE = "\u2581"  # ▁  — add this near the top with other constants

# ─────────────────────────────────────────────────────────────────────────────
# SPM Tokenizer wrapper
# ─────────────────────────────────────────────────────────────────────────────

from sipe.data import SPMTokenizer
from sipe.tagging import load_tag_map

DEFAULT_T2ID = load_tag_map("t")
DEFAULT_NT2ID = load_tag_map("nt")


def _maybe_map_tags(tag_seq, mapping):
    if len(tag_seq) == 0:
        return []
    out = []
    for t in tag_seq:
        if isinstance(t, (int, np.integer)):
            out.append(int(t))
            continue
        if t not in mapping:
            raise ValueError(f"Unknown tag '{t}'. Known: {sorted(mapping.keys())}")
        out.append(mapping[t])
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Encoding — subword-aware
# ─────────────────────────────────────────────────────────────────────────────


def encode_example(words, t_tags, nt_tags, tokenizer, t2id, nt2id, max_len, append_eos):
    if len(words) != len(t_tags) or len(words) != len(nt_tags):
        raise ValueError(
            f"Length mismatch: words={len(words)}, T={len(t_tags)}, NT={len(nt_tags)}"
        )

    if max_len is not None and max_len > 0:
        trunc   = max_len - 1 if append_eos else max_len
        words   = words[:trunc]
        t_tags  = t_tags[:trunc]
        nt_tags = nt_tags[:trunc]

    ids    = [tokenizer.bos_token_id]
    t_ids  = [-100]
    nt_ids = [-100]

    # ── SPM: encode full sentence at once so interior words get ▁ prefix ──
    sentence   = " ".join(words)
    piece_strs = tokenizer.sp.EncodeAsPieces(sentence)
    piece_ids  = [tokenizer.sp.PieceToId(p) for p in piece_strs]

    if piece_strs:
        # Build piece→word alignment
        piece_to_word = []
        current_word  = 0
        for i, p in enumerate(piece_strs):
            if i == 0:
                piece_to_word.append(0)
            elif p.startswith(SPIECE_UNDERLINE):
                current_word += 1
                piece_to_word.append(current_word)
            else:
                piece_to_word.append(current_word)

        if piece_to_word[-1] + 1 != len(words):
            raise ValueError(
                f"Piece→word alignment mismatch: "
                f"covered {piece_to_word[-1]+1} words but input has {len(words)}.\n"
                f"  Sentence: {sentence!r}\n"
                f"  Pieces:   {piece_strs}\n"
                f"  Words:    {words}"
            )

        t_mapped  = _maybe_map_tags(list(t_tags),  t2id)
        nt_mapped = _maybe_map_tags(list(nt_tags), nt2id)

        prev_word = -1
        for pid, w_idx in zip(piece_ids, piece_to_word):
            ids.append(pid)
            if w_idx != prev_word:
                t_ids.append(t_mapped[w_idx])
                nt_ids.append(nt_mapped[w_idx])
                prev_word = w_idx
            else:
                t_ids.append(-100)
                nt_ids.append(-100)

    if append_eos:
        ids.append(tokenizer.eos_token_id)
        t_ids.append(-100)
        nt_ids.append(-100)

    return {"input_ids": ids, "terminal_ids": t_ids, "nonterminal_ids": nt_ids}

# def encode_example(words, t_tags, nt_tags, tokenizer, t2id, nt2id, max_len, append_eos):
#     """
#     First subword piece of each word carries the syntactic tag.
#     Continuation pieces get -100 (no injection).
#     Truncation at WORD level before expansion.
#     """
#     if len(words) != len(t_tags) or len(words) != len(nt_tags):
#         raise ValueError(
#             f"Length mismatch: words={len(words)}, T={len(t_tags)}, NT={len(nt_tags)}"
#         )



#     for word, t_tag, nt_tag in zip(words, t_tags, nt_tags):
#         pieces = tokenizer.sp.EncodeAsIds(word)
#         if not pieces:
#             pieces = [unk]
#         for i, pid in enumerate(pieces):
#             ids.append(pid)
#             if i == 0:
#                 t_ids.append(_maybe_map_tags([t_tag],  t2id)[0])
#                 nt_ids.append(_maybe_map_tags([nt_tag], nt2id)[0])
#             else:
#                 t_ids.append(-100)
#                 nt_ids.append(-100)

#     if append_eos:
#         ids.append(tokenizer.eos_token_id)
#         t_ids.append(-100)
#         nt_ids.append(-100)

#     return {"input_ids": ids, "terminal_ids": t_ids, "nonterminal_ids": nt_ids}


# ─────────────────────────────────────────────────────────────────────────────
# Collator
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataCollatorSPM:
    tokenizer: Any

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id  = self.tokenizer.pad_token_id

        input_ids_out, labels_out, t_out, nt_out = [], [], [], []
        for f in features:
            ids     = f["input_ids"]
            t       = f["terminal_ids"]
            nt      = f["nonterminal_ids"]
            pad_len = max_len - len(ids)

            ids_pad = ids + [pad_id] * pad_len
            t_pad   = t   + [-100]   * pad_len
            nt_pad  = nt  + [-100]   * pad_len

            lab = []
            for pos, tok in enumerate(ids_pad):
                if pos >= len(ids):
                    lab.append(-100)
                else:
                    lab.append(tok)

            input_ids_out.append(ids_pad)
            labels_out.append(lab)
            t_out.append(t_pad)
            nt_out.append(nt_pad)

        return {
            "input_ids":       torch.tensor(input_ids_out, dtype=torch.long),
            "labels":          torch.tensor(labels_out,    dtype=torch.long),
            "terminal_ids":    torch.tensor(t_out,         dtype=torch.long),
            "nonterminal_ids": torch.tensor(nt_out,        dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Dataset — ORIGINAL parse
# ─────────────────────────────────────────────────────────────────────────────

class BlimpSPMOriginalPairs(Dataset):
    def __init__(self, hf_ds, tokenizer, t2id, nt2id, max_len, append_eos):
        self.ds         = hf_ds
        self.tokenizer  = tokenizer
        self.t2id       = t2id
        self.nt2id      = nt2id
        self.max_len    = max_len
        self.append_eos = append_eos

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        ex = self.ds[idx]
        good = encode_example(
            ex["FORM_good"], ex["T_good"], ex["NT_good"],
            self.tokenizer, self.t2id, self.nt2id, self.max_len, self.append_eos,
        )
        bad = encode_example(
            ex["FORM_bad"], ex["T_bad"], ex["NT_bad"],
            self.tokenizer, self.t2id, self.nt2id, self.max_len, self.append_eos,
        )
        return {"good": good, "bad": bad}


def collate_pair_batch(examples, collator):
    return (
        collator([e["good"] for e in examples]),
        collator([e["bad"]  for e in examples]),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# out.logits = raw logits from nn.Linear out_proj — apply log_softmax first.
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def batch_scores(model, batch, device, pad_id):
    inp    = batch["input_ids"].to(device)        # [B, T]
    t_ids  = batch["terminal_ids"].to(device)
    nt_ids = batch["nonterminal_ids"].to(device)

    out = model(
        input_ids=inp,
        terminal_ids=t_ids,
        nonterminal_ids=nt_ids,
    )

    log_probs = F.log_softmax(out.logits.float(), dim=-1)  # [B, T, vocab]

    # Gather log P(w_t | context) for each position t = 1..T-1
    next_token_ids = inp[:, 1:].unsqueeze(-1)              # [B, T-1, 1]
    log_probs_next = log_probs[:, :-1, :].gather(
        2, next_token_ids
    ).squeeze(-1)                                          # [B, T-1]

    # Mask out PAD positions. BOS at inp[:,0] is not scored (we only gather
    # log p(w_t | ctx) for t >= 1). EOS, if appended, IS scored — both
    # sentences in a pair are appended consistently, so this is symmetric
    # for the BLiMP good vs bad comparison.
    token_mask = (inp[:, 1:] != pad_id)                    # [B, T-1]

    nll_sum = (-log_probs_next).masked_fill(~token_mask, 0.0).sum(dim=1)  # [B]

    return (-nll_sum).detach().cpu()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="BLiMP eval — SPM TXL ADD, original parse (oracle tags)"
    )
    ap.add_argument("--model_name_or_path", type=str, required=True)
    ap.add_argument("--tokenizer_name",     type=str, required=True,
                    help="Path to SPM .model file, e.g. tokenizer/spm_bllip.model")
    ap.add_argument("--output_path",        type=str, default="blimp_spm_original.json")
    ap.add_argument("--split",              type=str, default="train")
    ap.add_argument("--batch_size",         type=int, default=8)
    ap.add_argument("--max_len",            type=int, default=256,
                    help="Word-level truncation (subword seq may be longer)")
    ap.add_argument("--append_eos",         action="store_true")
    ap.add_argument("--no_append_eos",      action="store_true")
    ap.add_argument("--max_examples",       type=int, default=-1)
    ap.add_argument("--shard_id",           type=int, default=-1,
                    help="0-indexed shard for parallel eval across GPUs. -1 disables.")
    ap.add_argument("--num_shards",         type=int, default=1,
                    help="Total number of shards. Required if --shard_id >= 0.")
    ap.add_argument("--device", type=str,
                    default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    append_eos = False
    if args.append_eos and not args.no_append_eos:
        append_eos = True

    from sipe.models.transfo_xl import TransfoXLConfig, TransfoXLLMHeadModel

    device    = torch.device(args.device)
    tokenizer = SPMTokenizer(args.tokenizer_name)
    config    = TransfoXLConfig.from_pretrained(args.model_name_or_path)
    config.prior_loss_mode = "optimize_just_token_loss"

    assert getattr(config, "num_terminals",    0) > 0
    assert getattr(config, "num_nonterminals", 0) > 0

    t2id  = DEFAULT_T2ID
    nt2id = DEFAULT_NT2ID

    model = TransfoXLLMHeadModel.from_pretrained(args.model_name_or_path, config=config)
    model.to(device)
    model.eval()

    # ── Suite enumeration + sharding ────────────────────────────────────────
    configs = get_dataset_config_names("hyungjikim/blimp-with-hexatags")

    if args.shard_id >= 0:
        if not (0 <= args.shard_id < args.num_shards):
            raise ValueError(
                f"shard_id={args.shard_id} out of range for num_shards={args.num_shards}"
            )
        configs = configs[args.shard_id :: args.num_shards]
        shard_label = f"Shard {args.shard_id+1}/{args.num_shards}"
    else:
        shard_label = "no sharding"

    # ── Output path: disambiguate per shard ────────────────────────────────
    out_path = args.output_path
    if args.shard_id >= 0:
        p = Path(out_path)
        out_path = str(
            p.with_name(f"{p.stem}_shard{args.shard_id}-of-{args.num_shards}{p.suffix}")
        )

    print("=" * 55)
    print(f"Model:          {args.model_name_or_path}")
    print(f"Tokenizer:      {args.tokenizer_name}  (vocab={tokenizer.vocab_size})")
    print(f"Parse strategy: ORIGINAL  (good=parse_good, bad=parse_bad, oracle tags)")
    print(f"append_eos:     {append_eos}  |  Device: {device}")
    print(f"Sharding:       {shard_label}  |  configs in this run: {len(configs)}")
    print(f"Output:         {out_path}")
    print("=" * 55)

    results = {
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "overall_accuracy": None,
        "macro_avg_accuracy": None,
        "by_config": {},
    }
    total_correct, total_seen = 0, 0

    for cfg in configs:
        ds = load_dataset("hyungjikim/blimp-with-hexatags", cfg, split=args.split)
        if args.max_examples > 0:
            ds = ds.select(range(min(args.max_examples, len(ds))))

        pair_ds  = BlimpSPMOriginalPairs(
            ds, tokenizer, t2id, nt2id, max_len=args.max_len, append_eos=append_eos
        )
        
        # Quick diagnostic — drop this in temporarily after building pair_ds:
        mismatches = 0
        for i in range(min(100, len(pair_ds))):
            p = pair_ds[i]
            if len(p["good"]["input_ids"]) != len(p["bad"]["input_ids"]):
                mismatches += 1
        print(f"Subword-length mismatches: {mismatches}/100")
        
        collator = DataCollatorSPM(tokenizer=tokenizer)
        loader   = DataLoader(
            pair_ds, batch_size=args.batch_size, shuffle=False,
            collate_fn=lambda exs: collate_pair_batch(exs, collator),
        )

        correct, seen = 0, 0
        pbar = tqdm(loader, desc=f"[{cfg}]")
        for good_batch, bad_batch in pbar:
            good_scores = batch_scores(
                model, good_batch, device, pad_id=tokenizer.pad_token_id,
            )
            bad_scores = batch_scores(
                model, bad_batch,  device, pad_id=tokenizer.pad_token_id,
            )
            preds    = (good_scores > bad_scores).long()
            correct += int(preds.sum().item())
            seen    += int(preds.numel())
            pbar.set_postfix(acc=f"{correct/seen:.4f}")

        acc = correct / max(1, seen)
        results["by_config"][cfg] = {"accuracy": acc, "n": seen}
        print(f"{cfg:45s}  acc={acc:.4f}  ({correct}/{seen})")
        total_correct += correct
        total_seen    += seen

    results["overall_accuracy"]   = total_correct / max(1, total_seen)
    results["macro_avg_accuracy"] = (
        sum(v["accuracy"] for v in results["by_config"].values())
        / len(results["by_config"])
        if results["by_config"] else 0.0
    )

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("=" * 55)
    print(f"Overall accuracy:    {results['overall_accuracy']:.4f}  ({total_correct}/{total_seen})")
    print(f"Macro-avg accuracy:  {results['macro_avg_accuracy']:.4f}")
    print(f"Saved: {out_path}")
    print("=" * 55)


if __name__ == "__main__":
    main()
