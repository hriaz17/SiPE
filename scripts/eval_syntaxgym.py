#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SyntaxGym eval for SPM subword Transformer-XL with optional hexatag priors.

Modes (formula evaluation):
  Default:         SG-correct. = is approximate equality within --equality_tol
                   bits (default 1.0). Handles all operators correctly.
  --murty_compat:  Replicates Murty et al. eval_surprisal.py exactly.
                   Plain eval() with no = rewrite — bare = causes SyntaxError,
                   caught silently, item returns nan → scores as incorrect.
                   Use ONLY for calibrating against Pushdown-Layers numbers.

Scoring modes:
  Default (oracle-tag): feeds gold hexatags from the dataset.
  --no_tags:            tag-free eval, -log p(x_t | x_<t).
  --marginalize:        WSB marginalization over hexatag sequences.

Default dataset: hriaz/syntaxgym-hexatagged (34 suites).
Pass --exclude_lit_excluded for the 31-suite literature-comparable macro avg.
"""

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset, get_dataset_config_names
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Suites excluded from headline 31-suite SG number by Hu et al. 2020
# ─────────────────────────────────────────────────────────────────────────────
LITERATURE_EXCLUDED_SUITES = {"fgd-embed3", "fgd-embed4", "nn-nv-rpl"}


# Tokenizer and tag vocabularies come from the package so evaluation and
# training cannot drift apart.
from sipe.data import SPMTokenizer
from sipe.tagging import load_tag_map

DEFAULT_T2ID = load_tag_map("t")
DEFAULT_NT2ID = load_tag_map("nt")

SPIECE_UNDERLINE = "\u2581"  # ▁


def _maybe_map_tags(tag_seq, mapping):
    if not tag_seq:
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


def ensure_list_of_str(x):
    if isinstance(x, list):
        return [str(v) for v in x]
    if isinstance(x, str):
        return x.strip().split()
    raise TypeError(f"Unsupported type: {type(x)}")


# ─────────────────────────────────────────────────────────────────────────────
# Formula evaluation — DEFAULT (SG-correct, approximate equality)
#
# The SG `=` operator means "approximately equal". Real surprisal differences
# at control regions are typically 0.05–1.0 bits even when the conditions are
# meant to be equivalent. Default tolerance is 1.0 bit (within ~2x in
# probability). Override with --equality_tol.
# ─────────────────────────────────────────────────────────────────────────────
_APPROX_TOL = 1e-5 #3.0 #1.0 #1e-5  # bits; set at runtime from --equality_tol


def _approx_eq(a, b, tol=None):
    if tol is None:
        tol = _APPROX_TOL
    return abs(float(a) - float(b)) <= tol


class _ApproxEqRewriter(ast.NodeTransformer):
    """Rewrite every `==` in a Compare node into a call to _approx_eq()."""

    def visit_Compare(self, node):
        self.generic_visit(node)
        comparators = [node.left] + list(node.comparators)
        parts = []
        for i, opr in enumerate(node.ops):
            left, right = comparators[i], comparators[i + 1]
            if isinstance(opr, ast.Eq):
                parts.append(
                    ast.Call(
                        func=ast.Name(id="_approx_eq", ctx=ast.Load()),
                        args=[left, right],
                        keywords=[],
                    )
                )
            else:
                parts.append(ast.Compare(left=left, ops=[opr], comparators=[right]))
        if len(parts) == 1:
            return parts[0]
        return ast.BoolOp(op=ast.And(), values=parts)


def evaluate_inequality(inequality, surprisals, debug=False):
    """SG-correct formula evaluation with approximate equality."""
    expr = inequality.replace("&", " and ").replace("|", " or ")
    expr = re.sub(r"(?<![<>!=])=(?!=)", "==", expr)
    expr = expr.replace("[", "(").replace("]", ")")

    def replacer(m):
        rnum  = int(m.group(1))
        cname = m.group(2)
        return str(surprisals.get(cname, {}).get(rnum, 0.0))

    sub_expr = re.sub(r"\(\s*(\d+)\s*;\s*%([\w_-]+)%\s*\)", replacer, expr)

    if debug:
        print(f"      [INEQ] Original:    {inequality}")
        print(f"      [INEQ] Substituted: {sub_expr}")

    try:
        tree = ast.parse(sub_expr, mode="eval")
        tree = _ApproxEqRewriter().visit(tree)
        ast.fix_missing_locations(tree)
        code = compile(tree, "<sg_formula>", "eval")
        res = bool(eval(code, {"_approx_eq": _approx_eq}))  # nosec
        if debug:
            print(f"      [INEQ] Result:      {res}")
        return res
    except Exception as e:
        if debug:
            print(f"      [INEQ ERROR] {sub_expr!r} | Error: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Formula evaluation — MURTY COMPAT
#
# Replicates Murty et al. eval_surprisal.py exactly:
#   - No = → == rewrite. Bare = is a Python SyntaxError.
#   - Plain eval() on the substituted string.
#   - SyntaxError caught → returns math.nan.
#   - nan propagates: nan > 0 is False → item counted as incorrect.
#
# Effect: any suite whose predictions contain = (fgd_hierarchy, fgd_object,
# fgd_pp, fgd_subject, cleft, cleft_modifier) scores near 0% because every
# item with a = guard returns nan. This is what Pushdown-Layers actually did.
# ─────────────────────────────────────────────────────────────────────────────
def _substitute_formula(formula, surprisals):
    """Substitute region references with numeric values (Murty-style, no = rewrite)."""
    expr = formula.replace("&", " and ").replace("|", " or ")
    expr = expr.replace("[", "(").replace("]", ")")
    # NO = → == rewrite

    def replacer(m):
        rnum  = int(m.group(1))
        cname = m.group(2)
        return str(surprisals.get(cname, {}).get(rnum, 0.0))

    return re.sub(r"\(\s*(\d+)\s*;\s*%([\w_-]+)%\s*\)", replacer, expr)


def evaluate_item_murty(predictions, condition_surprisals, debug=False):
    """
    Replicate Murty's eval_math_expr behavior.

    Joins all predictions with ' and ', substitutes values, calls plain eval().
    Bare = (not ==) causes SyntaxError → caught → returns math.nan.
    nan > 0 is False, so nan items are counted as incorrect.
    """
    substituted = []
    for p in predictions:
        formula = p.get("formula", str(p)) if isinstance(p, dict) else p
        substituted.append(_substitute_formula(formula, condition_surprisals))

    full_expr = " and ".join(f"({s})" for s in substituted)

    if debug:
        print(f"      [MURTY] Full expr: {full_expr}")

    try:
        result = eval(full_expr)  # nosec — bare = causes SyntaxError → nan
        if debug:
            print(f"      [MURTY] Result: {result}")
        return result  # True, False, or nan
    except Exception as e:
        if debug:
            print(f"      [MURTY ERROR] {full_expr!r}: {e}")
        return math.nan


# ─────────────────────────────────────────────────────────────────────────────
# Shared: SPM encoding + piece→word alignment
# ─────────────────────────────────────────────────────────────────────────────
def _encode_and_align(words, tokenizer):
    """Encode the whole sentence once and return piece strings, inner piece
    ids, and a list mapping each inner piece to its source word index."""
    sentence   = " ".join(words)
    piece_strs = tokenizer.sp.EncodeAsPieces(sentence)
    if not piece_strs:
        raise RuntimeError(f"Empty SPM encoding: {sentence!r}")

    inner_ids = [tokenizer.sp.PieceToId(p) for p in piece_strs]

    piece_to_word = []
    current_word = 0
    for i, p in enumerate(piece_strs):
        if i == 0:
            piece_to_word.append(0)
        elif p.startswith(SPIECE_UNDERLINE):
            current_word += 1
            piece_to_word.append(current_word)
        else:
            piece_to_word.append(current_word)

    if piece_to_word[-1] + 1 != len(words):
        raise RuntimeError(
            f"Piece→word alignment mismatch: covered {piece_to_word[-1]+1} words "
            f"but input has {len(words)}.\n"
            f"  Sentence: {sentence!r}\n"
            f"  Pieces:   {piece_strs}\n"
            f"  Words:    {words}"
        )
    return sentence, piece_strs, inner_ids, piece_to_word


# ─────────────────────────────────────────────────────────────────────────────
# Scoring mode 1/2: oracle-tag or no-tag conditional surprisal
# ─────────────────────────────────────────────────────────────────────────────
# @torch.no_grad()
# def get_per_token_nll(
#     words, t_tags, nt_tags, tokenizer, model, device, t2id, nt2id, debug=False,
# ):
#     """Word-level NLLs in bits via a single conditional forward."""
#     use_tags = (
#         t2id is not None and nt2id is not None
#         and t_tags is not None and nt_tags is not None
#     )

#     # sentence, piece_strs, inner_ids, piece_to_word = _encode_and_align(words, tokenizer)




#     prev_word = -1
#     for w_idx in piece_to_word:
#         if w_idx != prev_word:
#             if use_tags:
#                 piece_t_ids.append(t_mapped[w_idx])
#                 piece_nt_ids.append(nt_mapped[w_idx])
#             else:
#                 piece_t_ids.append(-100)
#                 piece_nt_ids.append(-100)
#             prev_word = w_idx
#         else:
#             piece_t_ids.append(-100)
#             piece_nt_ids.append(-100)

#     piece_t_ids.append(-100)
#     piece_nt_ids.append(-100)


#     kwargs: Dict[str, Any] = {"input_ids": inp}
#     if use_tags:
#         kwargs["terminal_ids"]    = torch.tensor([piece_t_ids],  dtype=torch.long, device=device)
#         kwargs["nonterminal_ids"] = torch.tensor([piece_nt_ids], dtype=torch.long, device=device)





#     return word_nll

@torch.no_grad()
def get_per_token_nll(
    words, t_tags, nt_tags, tokenizer, model, device, t2id, nt2id, debug=False,
):
    """Word-level NLLs in bits via a single conditional forward.

    Encoding matches train_hexa_transfoxl_bllip.py encode_example exactly:
      - BOS prepended, EOS appended
      - Each word encoded in isolation via tokenizer.sp.EncodeAsIds(word)
      - First piece of each word carries the syntactic tag; continuations get -100
    """
    use_tags = (
        t2id is not None and nt2id is not None
        and t_tags is not None and nt_tags is not None
    )

    if use_tags:
        t_mapped  = _maybe_map_tags(list(t_tags),  t2id)
        nt_mapped = _maybe_map_tags(list(nt_tags), nt2id)
        if len(t_mapped) != len(words) or len(nt_mapped) != len(words):
            raise ValueError(
                f"Tag length mismatch: len(words)={len(words)}, "
                f"len(T)={len(t_mapped)}, len(NT)={len(nt_mapped)}"
            )

    unk = tokenizer.unk_token_id

    # ── Build piece sequence, matching encode_example in training script ──
    piece_ids:    List[int] = [tokenizer.bos_token_id]
    piece_t_ids:  List[int] = [-100]
    piece_nt_ids: List[int] = [-100]
    piece_to_word: List[int] = []   # maps each inner piece index → word index

    for word_idx, word in enumerate(words):
        pieces = tokenizer.sp.EncodeAsIds(word)   # word in isolation — matches training
        if not pieces:
            pieces = [unk]
        for i, pid in enumerate(pieces):
            piece_ids.append(pid)
            piece_to_word.append(word_idx)
            if i == 0:
                # First piece carries the syntactic tag
                if use_tags:
                    piece_t_ids.append(t_mapped[word_idx])
                    piece_nt_ids.append(nt_mapped[word_idx])
                else:
                    piece_t_ids.append(-100)
                    piece_nt_ids.append(-100)
            else:
                # Continuation piece: no tag injection
                piece_t_ids.append(-100)
                piece_nt_ids.append(-100)

    # EOS — no tag
    piece_ids.append(tokenizer.eos_token_id)
    piece_t_ids.append(-100)
    piece_nt_ids.append(-100)

    T_sub = len(piece_ids)
    inp   = torch.tensor([piece_ids], dtype=torch.long, device=device)

    kwargs: Dict[str, Any] = {"input_ids": inp}
    if use_tags:
        kwargs["terminal_ids"]    = torch.tensor([piece_t_ids],  dtype=torch.long, device=device)
        kwargs["nonterminal_ids"] = torch.tensor([piece_nt_ids], dtype=torch.long, device=device)

    out = model(**kwargs)
    log_probs = F.log_softmax(out.logits[0].float(), dim=-1)  # [T_sub, vocab]

    # piece_nll[t] = NLL of predicting piece_ids[t] given all previous pieces.
    # Index 0 is BOS — no predecessor, so 0.0 by convention.
    # The inner pieces start at index 1 (piece_to_word[0] maps to piece_ids[1]).
    piece_nll: List[float] = [0.0]
    for t in range(T_sub - 1):
        next_pid = piece_ids[t + 1]
        piece_nll.append(-log_probs[t, next_pid].item() / np.log(2))

    # Aggregate piece NLLs to word level.
    # piece_to_word[i] gives the word index for piece_ids[i + 1] (offset by 1 for BOS).
    word_nll: List[float] = [0.0] * len(words)
    for i, w_idx in enumerate(piece_to_word):
        word_nll[w_idx] += piece_nll[i + 1]

    if debug:
        sentence = " ".join(words)
        piece_strs = [tokenizer.sp.IdToPiece(pid) for pid in piece_ids[1:-1]]
        print(f"    [TOK] sentence:   {sentence!r}")
        print(f"    [TOK] pieces:     {piece_strs}")
        print(f"    [TOK] p→w map:    {piece_to_word}")
        print(f"    [TOK] word NLL:   {[round(x, 3) for x in word_nll]}")

    return word_nll

# ─────────────────────────────────────────────────────────────────────────────
# Scoring mode 3: WSB marginalization over hexatag sequences
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def get_per_word_nll_wsb(
    words, tokenizer, model, device, t2id, nt2id, beam_size=100, debug=False,
):
    """Word-level NLLs in bits via word-synchronous beam search over hexatags."""
    if model.tl_head is None or model.nl_head is None:
        raise RuntimeError(
            "WSB marginalization requires both tl_head and nl_head on the model."
        )

    num_T      = len(t2id)
    num_NT     = len(nt2id)
    num_combos = num_T * num_NT

    if model.tl_head.out_features != num_T:
        raise RuntimeError(f"tl_head has {model.tl_head.out_features} outputs but t2id has {num_T} entries")
    if model.nl_head.out_features != num_NT:
        raise RuntimeError(f"nl_head has {model.nl_head.out_features} outputs but nt2id has {num_NT} entries")

    sentence, piece_strs, inner_ids, piece_to_word = _encode_and_align(words, tokenizer)

    tokens        = [tokenizer.bos_token_id] + inner_ids + [tokenizer.eos_token_id]
    N             = len(tokens)
    piece_word_at = [-1] + piece_to_word + [-1]

    is_wb_at = [False] * N
    prev_w   = -1
    for pos in range(1, N - 1):
        w = piece_word_at[pos]
        if w != prev_w:
            is_wb_at[pos] = True
            prev_w = w

    W      = len(words)
    tag_T  = torch.full((1, W), -100, dtype=torch.long, device=device)
    tag_NT = torch.full((1, W), -100, dtype=torch.long, device=device)
    scores = torch.zeros(1, device=device)
    log_pX = [0.0] * N

    for t in range(1, N):
        cur_B  = tag_T.shape[0]
        prefix = torch.tensor(tokens[:t], dtype=torch.long, device=device)
        prefix = prefix.unsqueeze(0).expand(cur_B, -1).contiguous()

        term_ids = torch.full((cur_B, t), -100, dtype=torch.long, device=device)
        nont_ids = torch.full((cur_B, t), -100, dtype=torch.long, device=device)
        for i in range(1, t):
            if is_wb_at[i]:
                w_idx = piece_word_at[i]
                term_ids[:, i] = tag_T[:, w_idx]
                nont_ids[:, i] = tag_NT[:, w_idx]

        transformer_out = model.transformer(
            input_ids=prefix, terminal_ids=term_ids,
            nonterminal_ids=nont_ids, return_dict=True,
        )
        last_hidden  = transformer_out.last_hidden_state[:, -1, :]
        token_logits = model.out_proj(last_hidden.float())
        token_logp   = F.log_softmax(token_logits, dim=-1)
        x_t          = tokens[t]
        token_score  = token_logp[:, x_t]
        scores       = scores + token_score
        log_pX[t]    = torch.logsumexp(scores, dim=0).item()

        if is_wb_at[t]:
            w_idx     = piece_word_at[t]
            tl_logp   = F.log_softmax(model.tl_head(last_hidden.float()), dim=-1)
            nl_logp   = F.log_softmax(model.nl_head(last_hidden.float()), dim=-1)
            joint     = tl_logp.unsqueeze(-1) + nl_logp.unsqueeze(-2)
            expanded  = scores.unsqueeze(-1).unsqueeze(-1) + joint
            flat      = expanded.reshape(-1)
            k         = min(beam_size, flat.numel())
            top_scores, top_indices = torch.topk(flat, k)
            beam_idx  = top_indices // num_combos
            tag_idx   = top_indices %  num_combos
            t_idx     = tag_idx // num_NT
            nt_idx    = tag_idx %  num_NT
            new_tag_T            = tag_T[beam_idx].clone()
            new_tag_NT           = tag_NT[beam_idx].clone()
            new_tag_T[:,  w_idx] = t_idx
            new_tag_NT[:, w_idx] = nt_idx
            tag_T  = new_tag_T
            tag_NT = new_tag_NT
            scores = top_scores

    piece_starts = [None] * W
    piece_ends   = [None] * W
    for pos in range(1, N - 1):
        w = piece_word_at[pos]
        if is_wb_at[pos]:
            piece_starts[w] = pos
        piece_ends[w] = pos

    word_nll = []
    for w in range(W):
        s_prev = log_pX[piece_starts[w] - 1]
        s_curr = log_pX[piece_ends[w]]
        word_nll.append(-(s_curr - s_prev) / math.log(2))

    if debug:
        print(f"    [WSB] sentence:    {sentence!r}")
        print(f"    [WSB] p→w map:     {piece_to_word}")
        print(f"    [WSB] word NLL:    {[round(x, 3) for x in word_nll]}")

    return word_nll


# ─────────────────────────────────────────────────────────────────────────────
# Region aggregation
# ─────────────────────────────────────────────────────────────────────────────
def compute_region_surprisals(token_nll, words, regions_list, debug=False):
    def extract_rnum(r):
        val = r.get("region_number", 0)
        return int(val[0]) if isinstance(val, (list, tuple)) else int(val)

    region_map: List[int] = []
    word_idx = 0

    for region in sorted(regions_list, key=extract_rnum):
        rnum    = extract_rnum(region)
        content = region.get("content", [])
        rcontent = (content.strip().split() if isinstance(content, str)
                    else [str(x) for x in content])
        for _ in rcontent:
            if word_idx < len(words):
                region_map.append(rnum)
                word_idx += 1

    while len(region_map) < len(words):
        region_map.append(-1)

    n_covered = sum(1 for r in region_map if r != -1)
    if n_covered != len(words):
        print(
            f"  [WARN] region→word mismatch: regions cover {n_covered} words "
            f"but sentence has {len(words)}.",
            file=sys.stderr,
        )

    surprisals: Dict[int, float] = {}
    for i, rnum in enumerate(region_map):
        if rnum != -1:
            surprisals[rnum] = surprisals.get(rnum, 0.0) + token_nll[i]

    if debug:
        print(f"    [REG] region_map: {region_map}")
        print(f"    [REG] surprisals: {surprisals}")

    return surprisals


# ─────────────────────────────────────────────────────────────────────────────
# Suite evaluation
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_suite(
    ds, model, tokenizer, t2id, nt2id, device, use_tags, suite_name,
    marginalize=False, beam_size=100, murty_compat=False,
):
    correct = 0
    total   = 0

    for ex in tqdm(ds, desc=f"  [{suite_name}]", leave=False):
        cond_names  = ex["conditions"]["condition_name"]
        all_regions = ex["conditions"]["regions"]
        predictions = ex["predictions"]

        condition_surprisals: Dict[str, Dict[int, float]] = {}
        is_debug_item = (total == 0)

        for idx, cname in enumerate(cond_names):
            form_key = f"FORM_{cname}"
            if form_key not in ex:
                raise KeyError(
                    f"Missing '{form_key}'. "
                    f"Available: {[k for k in ex.keys() if k.startswith('FORM_')]}"
                )

            words = ensure_list_of_str(ex[form_key])

            if marginalize:
                token_nll = get_per_word_nll_wsb(
                    words=words, tokenizer=tokenizer, model=model,
                    device=device, t2id=t2id, nt2id=nt2id,
                    beam_size=beam_size, debug=is_debug_item,
                )
            else:
                t_tags  = ensure_list_of_str(ex.get(f"T_{cname}",  [])) if use_tags else None
                nt_tags = ensure_list_of_str(ex.get(f"NT_{cname}", [])) if use_tags else None
                token_nll = get_per_token_nll(
                    words=words, t_tags=t_tags, nt_tags=nt_tags,
                    tokenizer=tokenizer, model=model, device=device,
                    t2id=t2id, nt2id=nt2id, debug=is_debug_item,
                )

            c_regions_raw = all_regions[idx]
            if isinstance(c_regions_raw, dict):
                c_regions = [
                    {"region_number": rn, "content": ct}
                    for rn, ct in zip(
                        c_regions_raw.get("region_number", []),
                        c_regions_raw.get("content", []),
                    )
                ]
            elif isinstance(c_regions_raw, list):
                c_regions = c_regions_raw
            else:
                c_regions = []

            condition_surprisals[cname] = compute_region_surprisals(
                token_nll=token_nll, words=words, regions_list=c_regions,
                debug=is_debug_item,
            )

        if is_debug_item:
            print(f"\n--- DEBUG [{suite_name}] item {ex.get('item_number', 1)} ---")
            for cname, surp_dict in condition_surprisals.items():
                print(f"  {cname}: {surp_dict}")
            print(f"  raw predictions: {predictions}")
            pred_cnames = re.findall(r"%(\w[\w_-]*)%", str(predictions))
            missing = set(pred_cnames) - set(condition_surprisals.keys())
            if missing:
                print(f"  *** MISMATCH: {missing}")

        # ── Formula evaluation ──────────────────────────────────────────
        if murty_compat:
            # Murty: plain eval, bare = → SyntaxError → nan → False
            item_result  = evaluate_item_murty(predictions, condition_surprisals,
                                               debug=is_debug_item)
            item_correct = (bool(item_result > 0)
                            if not math.isnan(float(item_result)) else False)
        else:
            # SG-correct: approximate equality with tolerance
            item_correct = True
            for ineq in predictions:
                if isinstance(ineq, dict):
                    ineq = ineq.get("formula", str(ineq))
                if not evaluate_inequality(ineq, condition_surprisals,
                                           debug=is_debug_item):
                    item_correct = False

        if is_debug_item:
            print(f"  Item correct: {item_correct}\n")

        correct += int(item_correct)
        total   += 1

    return {
        "suite_name": suite_name,
        "accuracy":   correct / max(1, total),
        "correct":    correct,
        "total":      total,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="SyntaxGym eval — SPM subword TXL (oracle, no-tag, or WSB-marginalized)"
    )
    ap.add_argument("--model_name_or_path", type=str, required=True)
    ap.add_argument("--tokenizer_name",     type=str, required=True)
    ap.add_argument("--dataset_name",       type=str, default="hriaz/syntaxgym-hexatagged",
                    help="HF dataset with 34 hexatagged SG suites.")
    ap.add_argument("--split",              type=str, default="test")
    ap.add_argument("--suites",             type=str, default=None,
                    help="Comma-separated subset of suite names. Default: all 34.")
    ap.add_argument("--exclude",            type=str, default=None,
                    help="Comma-separated suites to exclude.")
    ap.add_argument("--exclude_lit_excluded", action="store_true",
                    help="Exclude fgd-embed3, fgd-embed4, nn-nv-rpl for the "
                         "31-suite literature-comparable macro avg.")
    ap.add_argument("--output_path",        type=str, default="sg_results_spm_add.json")
    ap.add_argument("--device",             type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")

    # ── Scoring mode ─────────────────────────────────────────────────────
    ap.add_argument("--no_tags",    action="store_true",
                    help="Force tag-free eval. Mutually exclusive with --marginalize.")
    ap.add_argument("--marginalize", action="store_true",
                    help="WSB marginalization over hexatag sequences.")
    ap.add_argument("--beam_size",  type=int, default=300)

    # ── Formula evaluation mode ───────────────────────────────────────────
    ap.add_argument("--equality_tol", type=float, default=1.0,
                    help="Tolerance in bits for the SG '=' operator (default: 1.0). "
                         "Ignored when --murty_compat is set.")
    ap.add_argument("--murty_compat", action="store_true",
                    help="Replicate Murty et al. eval_surprisal.py formula evaluation "
                         "exactly: plain eval(), no = rewrite, bare = causes "
                         "SyntaxError → nan → item counted as incorrect. "
                         "Use ONLY for calibrating against Pushdown-Layers numbers. "
                         "Do NOT use for final reported results.")
    args = ap.parse_args()

    if args.no_tags and args.marginalize:
        ap.error("--no_tags and --marginalize are mutually exclusive.")

    # Apply equality tolerance globally
    global _APPROX_TOL
    _APPROX_TOL = args.equality_tol

    from sipe.models.transfo_xl import TransfoXLConfig, TransfoXLLMHeadModel

    device    = torch.device(args.device)
    tokenizer = SPMTokenizer(args.tokenizer_name)
    config    = TransfoXLConfig.from_pretrained(args.model_name_or_path)
    config.prior_loss_mode = "optimize_just_token_loss"

    has_tag_heads = (
        getattr(config, "num_terminals",    0) > 0
        or getattr(config, "num_nonterminals", 0) > 0
    )
    use_tags = (not args.no_tags) and (not args.marginalize) and has_tag_heads
    t2id  = DEFAULT_T2ID  if has_tag_heads else None
    nt2id = DEFAULT_NT2ID if has_tag_heads else None

    if args.marginalize and not has_tag_heads:
        ap.error("--marginalize requires a checkpoint with tag heads.")

    mode_str = (
        "WSB-marginalized"       if args.marginalize
        else "no-tag"            if args.no_tags
        else "oracle-tag"        if use_tags
        else "no-tag (no heads)"
    )
    formula_mode_str = (
        "murty-compat (plain eval, = → nan)"
        if args.murty_compat
        else f"sg-correct (approx-eq tol={args.equality_tol} bits)"
    )

    print("=" * 60)
    print(f"Dataset:      {args.dataset_name}")
    print(f"Model:        {args.model_name_or_path}")
    print(f"Tokenizer:    {args.tokenizer_name}  (vocab={tokenizer.vocab_size})")
    print(f"Scoring:      {mode_str}")
    print(f"Formula eval: {formula_mode_str}")
    if args.marginalize:
        print(f"Beam size:    {args.beam_size}")
    print(f"Device:       {device}")
    print("=" * 60)

    if args.murty_compat:
        print("\n*** MURTY COMPAT MODE ***")
        print("    Suites with '=' predictions will score near 0%.")
        print("    Use this ONLY to calibrate against Pushdown-Layers numbers.\n")

    model = TransfoXLLMHeadModel.from_pretrained(args.model_name_or_path, config=config)
    model.to(device)
    
    # Re-establish parameter aliasing for shared r_r_bias / r_w_bias and tag_K / tag_V.
    # from_pretrained creates new Parameter objects when loading the state_dict, which
    # breaks the bypass-attribute aliasing set up in __init__ (layer attributes still
    # point at the now-orphaned original Parameters, often left on meta or cpu device).
    if not getattr(config, "untie_r", True):
        for layer in model.transformer.layers:
            object.__setattr__(layer.dec_attn, "r_r_bias", model.transformer.r_r_bias)
            object.__setattr__(layer.dec_attn, "r_w_bias", model.transformer.r_w_bias)

    # ATTN_BIAS shared mode (harmless if PE_BIAS or ADD)
    if (getattr(config, "embedding_type", "ADD").upper() == "ATTN_BIAS"
            and getattr(config, "attn_bias_share_across_layers", True)
            and getattr(model.transformer, "tag_K_proj", None) is not None):
        for layer in model.transformer.layers:
            object.__setattr__(layer.dec_attn, "tag_K", model.transformer.tag_K_proj)
            object.__setattr__(layer.dec_attn, "tag_V", model.transformer.tag_V_proj)

    # Sanity check: parent and all layers must alias the same storage
    if not getattr(config, "untie_r", True):
        parent_ptr_w = model.transformer.r_w_bias.data_ptr()
        parent_ptr_r = model.transformer.r_r_bias.data_ptr()
        for i, layer in enumerate(model.transformer.layers):
            assert layer.dec_attn.r_w_bias.data_ptr() == parent_ptr_w, \
                f"Layer {i} r_w_bias alias broken"
            assert layer.dec_attn.r_r_bias.data_ptr() == parent_ptr_r, \
                f"Layer {i} r_r_bias alias broken"
            assert layer.dec_attn.r_w_bias.device.type == 'cuda', \
                f"Layer {i} r_w_bias on {layer.dec_attn.r_w_bias.device}, expected cuda"
        print(f"✓ All {config.n_layer} layers correctly alias parent r_r_bias/r_w_bias on {model.transformer.r_w_bias.device}")
    
    model.eval()

    # ── Suite enumeration + filtering ────────────────────────────────────
    all_configs     = get_dataset_config_names(args.dataset_name)
    all_suite_names = [c for c in all_configs if c != "all-2020"]

    if args.suites:
        requested     = [s.strip() for s in args.suites.split(",") if s.strip()]
        suite_configs = [s for s in all_suite_names if s in requested]
        missing_req   = [s for s in requested if s not in all_suite_names]
        if missing_req:
            print(f"WARNING: Requested suites not found: {missing_req}")
    else:
        suite_configs = list(all_suite_names)

    excluded: List[str] = []
    if args.exclude_lit_excluded:
        excluded.extend(LITERATURE_EXCLUDED_SUITES)
    if args.exclude:
        excluded.extend(s.strip() for s in args.exclude.split(",") if s.strip())
    excluded_set = set(excluded)
    if excluded_set:
        before = len(suite_configs)
        suite_configs = [s for s in suite_configs if s not in excluded_set]
        print(f"Excluded {before - len(suite_configs)} suites: "
              f"{sorted(excluded_set & set(all_suite_names))}")

    print(f"\nEvaluating {len(suite_configs)} suites\n")

    all_results   = {}
    total_correct = 0
    total_items   = 0

    for suite_name in suite_configs:
        ds = load_dataset(args.dataset_name, suite_name, split=args.split)

        result = evaluate_suite(
            ds=ds, model=model, tokenizer=tokenizer,
            t2id=t2id, nt2id=nt2id,
            device=device, use_tags=use_tags,
            suite_name=suite_name,
            marginalize=args.marginalize,
            beam_size=args.beam_size,
            murty_compat=args.murty_compat,
        )

        all_results[suite_name] = {
            "accuracy": result["accuracy"],
            "correct":  result["correct"],
            "total":    result["total"],
        }
        total_correct += result["correct"]
        total_items   += result["total"]

        print(f"  {suite_name:<35s}  acc={result['accuracy']:.4f}  "
              f"({result['correct']}/{result['total']})")

    overall_accuracy = total_correct / max(1, total_items)
    suite_accs       = [v["accuracy"] for v in all_results.values()]
    macro_avg        = sum(suite_accs) / len(suite_accs) if suite_accs else 0.0

    print("\n" + "=" * 60)
    print(f"Overall SG accuracy (item-level):     {overall_accuracy:.4f}  "
          f"({total_correct}/{total_items})")
    print(f"Macro-avg SG accuracy (suite-level):  {macro_avg:.4f}  "
          f"({len(suite_configs)} suites)")
    if not args.exclude_lit_excluded and not args.exclude:
        print(f"  Note: includes 3 lit-excluded suites. Re-run with "
              f"--exclude_lit_excluded for 31-suite literature-comparable number.")
    print("=" * 60)

    with open(args.output_path, "w") as f:
        json.dump({
            "dataset":            args.dataset_name,
            "model":              args.model_name_or_path,
            "tokenizer":          args.tokenizer_name,
            "embedding_type":     getattr(config, "embedding_type", "N/A"),
            "scoring_mode":       mode_str,
            "formula_eval_mode":  formula_mode_str,
            "equality_tol_bits":  args.equality_tol if not args.murty_compat else None,
            "beam_size":          args.beam_size if args.marginalize else None,
            "n_suites_evaluated": len(suite_configs),
            "excluded_suites":    sorted(excluded_set & set(all_suite_names)),
            "overall_accuracy":   overall_accuracy,
            "macro_avg_accuracy": macro_avg,
            "by_suite":           all_results,
        }, f, indent=2)

    print(f"\nSaved: {args.output_path}")


if __name__ == "__main__":
    main()