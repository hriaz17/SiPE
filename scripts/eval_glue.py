#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Fine-tune a Hexa-RoBERTa checkpoint on the full GLUE benchmark
(with terminal/nonterminal prior tags) and print results.

Usage:
python evaluate-roberta-with-hexatagging.py \
  --checkpoint_dir <path_or_hub_id> \
  --output_dir ~/exp/glue_runs \
  --integration_mode <MODE_NAME> \
  [--vocab_dir ./tag-mappings] \
  [--debug_priors]
"""

import os
# single-GPU run by default
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import json, argparse, re, sys
from pathlib import Path
from collections import OrderedDict
from typing import Dict, Tuple, List
from dataclasses import dataclass

import numpy as np
import torch
import shutil
from torch.utils.data import DataLoader
from datasets import load_dataset
from evaluate import load as load_metric
from transformers import (
    RobertaConfig,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed,
)
from transformers.tokenization_utils_base import PaddingStrategy

# ← your custom Hexa-RoBERTa (must accept prior ids in forward)
from sipe.models.roberta import RobertaForSequenceClassification

# Fine-tuning hyperparameters differ by encoder: RoBERTa uses one setting for
# every task, ModernBERT was tuned per task.
ROBERTA_HPARAMS = {t: dict(lr=1e-5, wd=0.1, epochs=20) for t in
                   ("mnli", "qnli", "qqp", "rte", "cola", "sst2", "mrpc", "stsb")}
MODERNBERT_HPARAMS = {
    "cola": dict(lr=8e-5, wd=1e-6, epochs=20),
    "sst2": dict(lr=8e-5, wd=1e-5, epochs=20),
    "mrpc": dict(lr=5e-5, wd=5e-6, epochs=20),
    "stsb": dict(lr=8e-5, wd=5e-6, epochs=20),
    "qqp":  dict(lr=5e-5, wd=5e-6, epochs=20),
    "mnli": dict(lr=5e-5, wd=5e-6, epochs=20),
    "qnli": dict(lr=8e-5, wd=5e-6, epochs=20),
    "rte":  dict(lr=5e-5, wd=1e-5, epochs=20),
}
ARCH_HPARAMS = {"roberta": ROBERTA_HPARAMS, "modernbert": MODERNBERT_HPARAMS}
DEFAULT_TOKENIZER = {"roberta": "FacebookAI/roberta-base",
                     "modernbert": "answerdotai/ModernBERT-base"}

import evaluate
torch._dynamo.config.suppress_errors = True

# ───────────────────────── constants ──────────────────────────
# adjust as you like
SEEDS: List[int] = [7, 42, 1001] #[7, 42, 1001]
ROUND1 = ["cola", "sst2", "qqp", "qnli", "mnli"]
ROUND2 = ["rte", "stsb", "mrpc"]  # fine-tune from MNLI
ALL_TASKS = ROUND1 + ROUND2

NUM_LABELS = {
    "cola": 2, "sst2": 2, "qqp": 2, "qnli": 2, "mnli": 3,
    "rte": 2, "mrpc": 2, "stsb": 1,
}

SENTENCE_KEYS = {
    "cola": ("sentence", None),
    "sst2": ("sentence", None),
    "qqp": ("question1", "question2"),
    "qnli": ("question", "sentence"),
    "mnli": ("premise",  "hypothesis"),
    "rte":  ("sentence1", "sentence2"),
    "mrpc": ("sentence1", "sentence2"),
    "stsb": ("sentence1", "sentence2"),
}

# --- Dynamic Mode Configuration ---
# Map internal keys (like 't_ids') to the column names in the HF dataset
DATASET_COLUMN_MAP = {
    "t_ids": "T",
    "nt_ids": "NT",
    "dr_ids": "DEPREL",
    "tdr_ids": "T-DEP",
    "dnt_ids": "DNT",
}

# Map integration_mode to the internal keys it requires
MODE_KEYS_MAP = {
    "ADD_DNT": ["dnt_ids"],
    "ADD_DNT_ALPHA": ["dnt_ids"],
    "CONCAT_POS_DNT": ["dnt_ids"],
    "ADD_TDR_NT_ALPHA": ["nt_ids", "tdr_ids"],
    "ADD_TDR_NT": ["nt_ids", "tdr_ids"],
    "CONCAT_POS_NT_TDR": ["nt_ids", "tdr_ids"],
    "ADD_T_NT": ["t_ids", "nt_ids"],
    "ADD_T_NT_ALPHA": ["t_ids", "nt_ids"],
    "CONCAT_POS_NT_T": ["t_ids", "nt_ids"],
    "ADD_T_NT_DR": ["t_ids", "nt_ids", "dr_ids"],
    "CONCAT_POS_NT_T_DR": ["t_ids", "nt_ids", "dr_ids"],
    "ADD_POS_CONCAT_T_NT_DR_ALPHA": ["t_ids", "nt_ids", "dr_ids"],
    "ROBERTA_BASELINE": [],
}

# Map internal keys to the embedding layer names in the model (for debug)
KEY_TO_EMBEDDING_NAME_MAP = {
    "t_ids": "t_embedding",
    "nt_ids": "nt_embedding",
    "dr_ids": "dr_embedding",
    "tdr_ids": "tdr_embedding",
    "dnt_ids": "dnt_embedding",
}

# ─────────────────────── vocab utils ───────────────────────
def load_vocabs_from_dir(vocab_dir: str) -> Tuple[Dict[str, int], Dict[str, Dict]]:
    """Loads all v3 vocabs from a directory."""
    v_path = Path(vocab_dir)
    # Use v3 filenames
    vocab_files = {
        "t_ids": "t2id.json",
        "nt_ids": "nt2id.json",
        "dr_ids": "deprel2id.json",
        "tdr_ids": "tdr2id.json",
        "dnt_ids": "dnt2id.json",
    }
    vocab_sizes = {}
    vocab_maps = {}
    
    print(f"[VocabLoader] Loading vocabs from: {v_path.resolve()}")
    for key, fname in vocab_files.items():
        fpath = v_path / fname
        if fpath.exists():
            try:
                m = json.load(fpath.open())
                vocab_maps[key] = m
                vocab_sizes[key] = len(m)
                print(f"[VocabLoader] ...Loaded {key} ({fname}): {len(m)} entries")
            except Exception as e:
                print(f"Warning: Could not load vocab {fname}: {e}")
                vocab_maps[key] = {}
                vocab_sizes[key] = 0
        else:
            print(f"[VocabLoader] ...Not found: {fname}")
            vocab_maps[key] = {}
            vocab_sizes[key] = 0
            
    return vocab_sizes, vocab_maps

# ─────────────────────── checkpoint utils ──────────────────────
def find_latest_checkpoint(model_dir: str | Path) -> str:
    """
    Return the path to the newest 'checkpoint-<step>' directory that actually contains a config.json.
    If model_dir is already such a directory, return it as-is.
    If model_dir is not a local dir (e.g., a hub id), return it unchanged.
    """
    p = Path(model_dir)
    if not p.exists() or not p.is_dir():
        return str(model_dir)
    if re.fullmatch(r"checkpoint-\d+", p.name) and (p / "config.json").exists():
        return str(p)
    candidates = []
    for sub in p.glob("checkpoint-*"):
        if not sub.is_dir(): continue
        m = re.search(r"checkpoint-(\d+)$", sub.name)
        if m and (sub / "config.json").exists():
            candidates.append((int(m.group(1)), sub))
    if candidates:
        _, newest = max(candidates, key=lambda x: x[0])
        return str(newest)
    return str(p)

# ─────────────────────── data loader (with hexatags) ─────────────────────
def load_and_tokenize(
    task: str, 
    tok: AutoTokenizer, 
    split: str, 
    required_keys: List[str], 
    vocab_maps: Dict[str, Dict]
):
    """
    Loads official GLUE split + hexatag split and aligns all required tags to subwords.
    """
    glue_name = "mnli" if task == "mnli" else task
    official = load_dataset("glue", glue_name, split=split)
    hexa = load_dataset("hyungjikim/glue-with-hexatags_v3", glue_name, split=split)

    s1, s2 = SENTENCE_KEYS[task]
    is_pair = s2 is not None
    
    # Get list of prior keys we need to process (e.g., 'dnt_ids', 't_ids')
    prior_keys_to_process = [k for k in required_keys if k in DATASET_COLUMN_MAP]

    def merge_tokenize_and_align(example, idx):
        sent1 = example[s1]
        sent2 = example[s2] if is_pair else None
        
        h1 = hexa[idx * 2] if is_pair else hexa[idx]
        h2 = hexa[(idx * 2) + 1] if is_pair else None

        tokenized = tok(sent1, sent2, truncation=True, max_length=512)
        word_ids = tokenized.word_ids()
        seq_ids = tokenized.sequence_ids()

        # Process all required prior tags
        for key in prior_keys_to_process:
            col_name = DATASET_COLUMN_MAP[key]  # e.g., 'DNT'
            vocab_map = vocab_maps[key]         # e.g., DNT_MAP

            # Get tags from the hexa dataset
            if is_pair:
                tags1 = [vocab_map.get(t, -100) for t in h1[col_name]]
                tags2 = [vocab_map.get(t, -100) for t in h2[col_name]]
            else:
                tags1 = [vocab_map.get(t, -100) for t in h1[col_name]]
                tags2 = None
            
            # Align tags to subwords
            aligned_tags_for_key = [-100] * len(tokenized["input_ids"])
            prev_w = None
            for ti, wi in enumerate(word_ids):
                if wi is None:
                    prev_w = None
                    continue
                if wi != prev_w:
                    sid = seq_ids[ti]
                    if sid == 0:
                        if wi < len(tags1):
                            aligned_tags_for_key[ti] = tags1[wi]
                    elif sid == 1 and tags2 is not None and wi < len(tags2):
                        aligned_tags_for_key[ti] = tags2[wi]
                prev_w = wi
            
            tokenized[key] = aligned_tags_for_key # e.g., tokenized["dnt_ids"] = [...]

        tokenized["labels"] = example["label"]
        return tokenized

    return official.map(merge_tokenize_and_align, with_indices=True)

# ─────────────────── collator (pads priors safely) ───────────────────
@dataclass
class HexaCollator:
    tokenizer: AutoTokenizer
    required_keys: List[str] # Pass in the keys needed for this mode
    label_pad_token_id: int = -100

    def __post_init__(self):
        # Get just the prior keys (not input_ids, etc.)
        self.prior_keys = [
            k for k in self.required_keys 
            if k not in self.tokenizer.model_input_names and k != 'labels'
        ]

    def __call__(self, features):
        keep_for_pad = set(self.tokenizer.model_input_names) | {"labels"}
        feats_for_pad = []
        priors_batch = {key: [] for key in self.prior_keys}

        for f in features:
            for key in self.prior_keys:
                priors_batch[key].append(f.get(key))
            feats_for_pad.append({k: v for k, v in f.items() if k in keep_for_pad})
        
        batch = self.tokenizer.pad(
            feats_for_pad,
            padding=PaddingStrategy.LONGEST,
            return_tensors="pt",
        )
        max_len = int(batch["input_ids"].size(1))

        def pad_list(lst, pad_val=-100):
            if lst is None:
                return [pad_val] * max_len
            lst = lst[:max_len]
            return lst + [pad_val] * (max_len - len(lst))

        # Dynamically pad and add all required prior keys
        for key in self.prior_keys:
            priors_list = priors_batch[key]
            if any(p is not None for p in priors_list):
                batch[key] = torch.tensor(
                    [pad_list(p, self.label_pad_token_id) for p in priors_list],
                    dtype=torch.long,
                )
        return batch

# ───────────────────── metrics ─────────────────────
def compute_metrics_hf(task: str, preds: np.ndarray, refs: np.ndarray) -> Dict:
    metric = evaluate.load("glue", task)
    y_pred = np.squeeze(preds) if task == "stsb" else np.argmax(preds, 1)
    return metric.compute(predictions=y_pred, references=refs)

def select_scalar_metric(task: str, res: Dict) -> float:
    if "eval_combined_score" in res:
        return float(res["eval_combined_score"])
    if task in {"mrpc", "qqp"} and {"eval_accuracy", "eval_f1"} <= res.keys():
        return float(np.mean([res["eval_accuracy"], res["eval_f1"]]))
    if task == "stsb" and {"eval_pearson", "eval_spearmanr"} <= res.keys():
        return float(np.mean([res["eval_pearson"], res["eval_spearmanr"]]))
    for k in ["matthews_correlation", "accuracy", "f1", "pearson", "spearmanr"]:
        ek = f"eval_{k}"
        if ek in res:
            return float(res[ek])
    return float(next(v for k, v in res.items() if k.startswith("eval_")))

def dump_metrics(path: Path, metrics: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(OrderedDict(sorted(metrics.items())), f, indent=2)
        
def _delete_checkpoints_under(task_dir: Path) -> int:
    """
    Delete all 'checkpoint-*' subdirectories under task_dir.
    Returns the number of removed checkpoint folders.
    """
    removed = 0
    for p in task_dir.glob("checkpoint-*"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed += 1
    return removed

# ───────────────────────── finetune step ──────────────────────
def finetune(
    task: str, 
    base_ckpt: str, 
    work_dir: Path, 
    seed: int, 
    integration_mode: str, 
    vocab_dir: str, 
    debug_priors: bool = False,
    inject_priors_in_residual: bool = False,
    arch: str = "roberta",
    tokenizer_name: str | None = None,
) -> Tuple[float, str]:
    
    out = work_dir / f"{task}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)

    # Load vocabs and determine required keys
    vocab_sizes, vocab_maps = load_vocabs_from_dir(vocab_dir)
    required_keys = MODE_KEYS_MAP.get(integration_mode)
    if required_keys is None:
        raise ValueError(f"Integration mode '{integration_mode}' not defined in MODE_KEYS_MAP.")
    
    print(f"[Finetune] Mode '{integration_mode}' requires keys: {required_keys}")

    hparams = ARCH_HPARAMS[arch][task]

    # config / tokenizer / model
    cfg = RobertaConfig.from_pretrained(base_ckpt, num_labels=NUM_LABELS[task])
    if task == "stsb":
        cfg.problem_type = "regression"
        
    # Set all vocab sizes and mode on the config
    cfg.t_vocab_size = vocab_sizes.get("t_ids", 0)
    cfg.nt_vocab_size = vocab_sizes.get("nt_ids", 0)
    cfg.dr_vocab_size = vocab_sizes.get("dr_ids", 0)
    cfg.tdr_vocab_size = vocab_sizes.get("tdr_ids", 0)
    cfg.dnt_vocab_size = vocab_sizes.get("dnt_ids", 0)
    cfg.integration_mode = integration_mode
    
    cfg.inject_priors_in_residual = bool(inject_priors_in_residual)

    tok = AutoTokenizer.from_pretrained(
        tokenizer_name or DEFAULT_TOKENIZER[arch], use_fast=True, add_prefix_space=True
    )

    if task in {"rte", "stsb", "mrpc"}:
        # Round-2: new head shape; allow mismatch
        model = RobertaForSequenceClassification.from_pretrained(
            base_ckpt, config=cfg, ignore_mismatched_sizes=True
        )
    else:
        model = RobertaForSequenceClassification.from_pretrained(
            base_ckpt, config=cfg
        )

    # Data
    train_data = load_and_tokenize(task, tok, "train", required_keys, vocab_maps)
    val_name   = "validation_matched" if task == "mnli" else "validation"
    eval_data  = load_and_tokenize(task, tok, val_name, required_keys, vocab_maps)
    if task == "mnli":
        eval_data_mm = load_and_tokenize(task, tok, "validation_mismatched", required_keys, vocab_maps)

    metric_key = {
        "cola": "eval_matthews_correlation",
        "sst2": "eval_accuracy",
        "qqp":  "eval_f1",
        "qnli": "eval_accuracy",
        "mnli": "eval_accuracy",
        "rte":  "eval_accuracy",
        "mrpc": "eval_f1",
        "stsb": "eval_pearson",
    }[task]

    args = TrainingArguments(
        output_dir=str(out),
        learning_rate=hparams["lr"],
        weight_decay=hparams["wd"],
        num_train_epochs=hparams["epochs"],
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=metric_key,
        greater_is_better=True,
        logging_steps=500,
        warmup_steps=0,
        warmup_ratio=0.06,
        lr_scheduler_type="linear",
        adam_epsilon=1e-6,
        adam_beta1=0.9,
        adam_beta2=0.999,
        max_grad_norm=1.0,
        seed=seed,
        bf16=True, fp16=False,
        report_to=[],
        remove_unused_columns=False,  # ← keep priors in batches,
        # torch_compile=True,
    )

    collator = HexaCollator(tok, required_keys=required_keys)

    # ───── optional one-batch prior/grad probe ─────
    def debug_one_batch_priors_cls(model, dataset, collator, required_keys: List[str], device="cuda"):
        model.train()
        loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collator)
        batch = next(iter(loader))
        
        prior_keys_in_batch = [k for k in required_keys if k in batch]
        print(f"[DEBUG] Priors present in batch: {prior_keys_in_batch}")

        for key in prior_keys_in_batch:
             print(f"[DEBUG] valid {key} ids:", int((batch[key] != -100).sum()))

        maybe_model = getattr(model, "roberta", None) or getattr(model, "model", None)
        emb = getattr(maybe_model, "embeddings", None) if maybe_model is not None else None
        
        emb_tables = {}
        for key in prior_keys_in_batch:
            emb_name = KEY_TO_EMBEDDING_NAME_MAP.get(key)
            if emb_name:
                emb_tab = getattr(emb, emb_name, None) if emb is not None else None
                emb_tables[key] = emb_tab
                print(f"[DEBUG] {emb_name} table path:", f"roberta.embeddings.{emb_name}" if emb_tab else "NOT FOUND")

        device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        model.to(device)

        with torch.no_grad():
            for key in prior_keys_in_batch:
                emb_tab = emb_tables.get(key)
                if emb_tab is not None:
                    ids = batch[key]
                    mask = (ids != -100).unsqueeze(-1).float()
                    safe_ids = torch.where(ids != -100, ids, torch.zeros_like(ids))
                    vecs = emb_tab(safe_ids) * mask
                    print(f"[DEBUG] mean |{key} prior vec|: {vecs.abs().mean().item():.6f}")

        model.zero_grad(set_to_none=True)
        # Filter batch to only include args accepted by model.forward
        forward_args = model.forward.__code__.co_varnames
        model_batch = {k: v for k, v in batch.items() if k in forward_args}
        
        out = model(**model_batch)
        loss = out.loss if hasattr(out, "loss") and out.loss is not None else out[0]
        print(f"[DEBUG] one-batch loss: {float(loss):.6f}")
        loss.backward()

        def gnorm(embed):
            return float(embed.weight.grad.norm().item()) if (embed is not None and embed.weight.grad is not None) else 0.0

        grads_to_tables = False
        for key in prior_keys_in_batch:
            emb_tab = emb_tables.get(key)
            emb_name = KEY_TO_EMBEDDING_NAME_MAP.get(key, "N/A")
            grad_norm = gnorm(emb_tab)
            print(f"[DEBUG] grad‖{emb_name}‖: {grad_norm:.6e}")
            if grad_norm > 0:
                grads_to_tables = True
                
        print(f"[DEBUG] PRIORS_USED =", prior_keys_in_batch, "| GRADS_TO_TABLES =", grads_to_tables)

    if debug_priors:
        print("\n[DEBUG] Running one-batch prior check before training …")
        debug_one_batch_priors_cls(
            model=model,
            dataset=train_data,
            collator=collator,
            required_keys=required_keys,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        print(f"[DEBUG] inject_priors_in_residual = {cfg.inject_priors_in_residual}")
        print("[DEBUG] Done.\n")
        sys.exit(0)

    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        tokenizer=tok,
        data_collator=collator,
        compute_metrics=lambda p, t=task: compute_metrics_hf(t, p.predictions, p.label_ids),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
    )

    trainer.train()

    # ── evaluation ────────────────────────────────────────────
    if task == "mnli":
        res_m  = trainer.evaluate(eval_dataset=eval_data)
        res_mm = trainer.evaluate(eval_dataset=eval_data_mm)
        dump_metrics(out / "mnli_matched_metrics.json", res_m)
        dump_metrics(out / "mnli_mismatched_metrics.json", res_mm)
        score = float(np.mean([
            select_scalar_metric(task, res_m),
            select_scalar_metric(task, res_mm),
        ]))
    else:
        res = trainer.evaluate()
        dump_metrics(out / f"{task}_metrics.json", res)
        score = select_scalar_metric(task, res)

    best_ckpt = find_latest_checkpoint(out)
    return score, best_ckpt

# ──────────────────────────── main ────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", required=True,
                        help="Path or hub-id of the base checkpoint")

    parser.add_argument("--output_dir", required=True,
                        help="Where to save fine-tuned models & metrics")

    parser.add_argument(
        "--integration_mode",
        type=str.upper,
        required=True,
        choices=MODE_KEYS_MAP.keys(),
        help="Strategy for combining embeddings."
    )
    
    parser.add_argument(
        "--vocab_dir", 
        type=str, 
        default="./tag-mappings", 
        help="Directory containing all vocabulary JSON files (e.g., dnt2id_v3.json)."
    )
    
    parser.add_argument("--arch", default="roberta", choices=("roberta", "modernbert"),
                        help="selects the fine-tuning hyperparameters and default tokenizer")
    parser.add_argument("--tokenizer_name", default=None,
                        help="defaults to the base checkpoint for --arch")
    parser.add_argument("--debug_priors", action="store_true",
                        help="Run a one-batch check that priors exist and gradients reach the prior tables")
    
    
    # ---- mirror training script: residual prior injection toggle ----
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--inject-priors-in-residual",
        dest="inject_priors_in_residual",
        action="store_true",
        help="Inject (t+nt/etc.) priors into the first residual (post self-attention)."
    )
    group.add_argument(
        "--no-inject-priors-in-residual",
        dest="inject_priors_in_residual",
        action="store_false",
        help="Disable prior injection into the residual stream."
    )
    
    parser.set_defaults(inject_priors_in_residual=False)
    
    args = parser.parse_args()

    root = Path(args.output_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    
    # Save config
    run_config_path = root / f"run_config_mode_{args.integration_mode}.json"
    with open(run_config_path, "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Saved run config to {run_config_path}")

    results: Dict[int, Dict[str, float]] = {s:{} for s in SEEDS}

    for seed in SEEDS:
        print(f"\n========= SEED {seed} =========")
        set_seed(seed)
        ckpt = find_latest_checkpoint(args.checkpoint_dir)
        
        # Create a subdir for this specific run config + seed
        run_name = f"mode_{args.integration_mode}_seed{seed}"
        run_dir = root / run_name
        run_dir.mkdir(exist_ok=True)
        
        # --------------------- ROUND 1 ---------------------
        # round-1 --------------------------------------------------------------
        for t in ROUND1:
            print("TASK:", t)
            score, new_ckpt = finetune(
                t, ckpt, run_dir, seed, 
                integration_mode=args.integration_mode,
                vocab_dir=args.vocab_dir,
                debug_priors=args.debug_priors,
                inject_priors_in_residual=args.inject_priors_in_residual,
                arch=args.arch,
                tokenizer_name=args.tokenizer_name,
            )
            results[seed][t] = score
            if t == "mnli":
                ckpt = new_ckpt  # chain Round-2 from MNLI
                # Do NOT delete MNLI here; it is needed by Round-2
            else:
                # Delete all checkpoints for this (non-MNLI) task to save space
                task_dir = run_dir / f"{t}_seed{seed}"
                removed = _delete_checkpoints_under(task_dir)
                print(f"[CLEANUP] {t}: removed {removed} checkpoint folder(s) under {task_dir}")
                
        # --------------------- ROUND 2 ---------------------   
        # round-2 --------------------------------------------------------------
        for t in ROUND2:
            print("TASK:", t)
            resolved = find_latest_checkpoint(ckpt)
            rp = Path(resolved)
            if not (rp.exists() and (rp / "config.json").exists()):
                print(f"Skipping {t}: no valid MNLI checkpoint found under {ckpt}")
                continue
            score, _ = finetune(
                t, resolved, run_dir, seed, 
                integration_mode=args.integration_mode,
                vocab_dir=args.vocab_dir,
                debug_priors=args.debug_priors,
                inject_priors_in_residual=args.inject_priors_in_residual,
                arch=args.arch,
                tokenizer_name=args.tokenizer_name,
            )
            results[seed][t] = score
            # After each Round-2 task finishes, delete its checkpoints as well
            task_dir = run_dir / f"{t}_seed{seed}"
            removed = _delete_checkpoints_under(task_dir)
            print(f"[CLEANUP] {t}: removed {removed} checkpoint folder(s) under {task_dir}")
            
        # After Round-2 is done, MNLI is no longer needed → delete its checkpoints
        mnli_dir = run_dir / f"mnli_seed{seed}"
        removed = _delete_checkpoints_under(mnli_dir)
        print(f"[CLEANUP] MNLI: removed {removed} checkpoint folder(s) under {mnli_dir}")

        # per-seed summary
        print(f"\n—— GLUE summary (seed {seed}, mode {args.integration_mode}) ——")
        for t in ALL_TASKS:
            if t in results[seed]:
                print(f"{t.upper():5s}: {results[seed][t]*100:.2f}")
        if results[seed]:
            print(f"Macro-avg : {np.mean(list(results[seed].values()))*100:.2f}")

    # 3-seed aggregate
    print(f"\n========= 3-SEED AVERAGE (mode {args.integration_mode}) =========")
    all_macro = []
    for t in ALL_TASKS:
        vals = [results[s][t] for s in SEEDS if t in results[s]]
        if vals:
            print(f"{t.upper():5s}: {np.mean(vals)*100:.2f}  (±{np.std(vals)*100:.2f})")
    macro = [np.mean(list(results[s].values())) for s in SEEDS if results[s]]
    if macro:
        print(f"\nMacro-average: {np.mean(macro)*100:.2f}  (±{np.std(macro)*100:.2f})")
    
    # Save final aggregate results
    agg_results_path = root / f"aggregate_results_mode_{args.integration_mode}.json"
    with open(agg_results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved aggregate results to {agg_results_path}")

if __name__ == "__main__":
    main()