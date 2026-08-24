"""Pretrain Transformer-XL with a hexatag prior.

Replaces the twelve per-variant training scripts; the injection site is chosen
with --embedding-type rather than by editing an import.

    python scripts/train_txl.py \
        --dataset-name hriaz/bllip-lg-hexatagged \
        --tokenizer tokenizer/spm_bllip.model \
        --embedding-type PE_BIAS --pe-bias-mode multiplicative \
        --output-dir runs/pp_sipe --bf16
"""

from __future__ import annotations

import argparse
import logging
import os
from functools import partial
from pathlib import Path

from datasets import load_dataset
from transformers import Trainer, TrainingArguments, set_seed

from sipe.data import (
    DataCollatorForTransfoXLCausalLMWithPriors,
    SPMTokenizer,
    encode_example,
    pack_batch,
)
from sipe.models.transfo_xl import TransfoXLConfig, TransfoXLLMHeadModel
from sipe.tagging import load_tag_map
from sipe.training import (
    HexaTrainer,
    MetricsWriterCallback,
    TopKCheckpointCallback,
    average_checkpoints,
    dtg_weights_init,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train_txl")

EMBEDDING_TYPES = ("NONE", "ADD", "PE_BIAS", "ATTN_BIAS", "PE_BIAS+ATTN_BIAS", "ADD_AND_ATTN_BIAS")



def apply_config_file(parser, argv=None):
    """Let --config supply defaults; anything on the command line still wins."""
    import sys

    import yaml

    argv = list(sys.argv[1:] if argv is None else argv)
    if "--config" not in argv:
        return parser.parse_args(argv)
    i = argv.index("--config")
    path = argv[i + 1]
    argv = argv[:i] + argv[i + 2:]
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parser.set_defaults(**{k.replace("-", "_"): v for k, v in cfg.items()})
    return parser.parse_args(argv)


def build_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML file of defaults; command line overrides it")

    d = p.add_argument_group("data")
    d.add_argument("--dataset-name", default="hriaz/bllip-lg-hexatagged")
    d.add_argument("--dataset-config", default=None)
    d.add_argument("--train-split", default="train")
    d.add_argument("--eval-split", default="val")
    d.add_argument("--text-column", default="text")
    d.add_argument("--t-column", default="T")
    d.add_argument("--nt-column", default="NT")
    d.add_argument("--tokenizer", required=True, help="path to an SPM .model file")
    d.add_argument("--max-length", type=int, default=0, help="0 = no truncation")
    d.add_argument("--append-eos", action="store_true")
    d.add_argument("--pack-to-blocks", action="store_true",
                   help="concatenate examples into fixed blocks; not the setting used for the paper")
    d.add_argument("--block-size", type=int, default=256)
    d.add_argument("--token-limit", type=int, default=0, help="0 = use the whole split")
    d.add_argument("--preprocess-num-proc", type=int, default=os.cpu_count())

    m = p.add_argument_group("model")
    m.add_argument("--embedding-type", default="PE_BIAS", choices=EMBEDDING_TYPES)
    m.add_argument("--pe-bias-mode", default="multiplicative",
                   choices=("additive", "multiplicative", "disentangled"))
    m.add_argument("--pe-bias-proj-size", default="d_model", choices=("d_model", "d_head"))
    m.add_argument("--pe-bias-per-layer", action="store_true",
                   help="learn one projection per layer instead of sharing one")
    m.add_argument("--attn-bias-per-layer", action="store_true")
    m.add_argument("--untie-add-attn-tables", action="store_true",
                   help="give the input and attention pathways separate tag tables")
    m.add_argument("--hex-loss-weight", type=float, default=1.0)
    m.add_argument("--prior-loss-mode", default="optimize_all_three_losses",
                   choices=("optimize_all_three_losses", "optimize_just_token_loss"))
    m.add_argument("--loss-reduction", default="token", choices=("token", "sentence"))
    m.add_argument("--n-layer", type=int, default=16)
    m.add_argument("--n-head", type=int, default=8)
    m.add_argument("--d-model", type=int, default=1024)
    m.add_argument("--dropout", type=float, default=0.0)
    m.add_argument("--dropatt", type=float, default=0.0)

    t = p.add_argument_group("optimisation")
    t.add_argument("--output-dir", default="runs/txl")
    t.add_argument("--run-name", default=None)
    t.add_argument("--num-train-epochs", type=int, default=4)
    t.add_argument("--max-steps", type=int, default=-1)
    t.add_argument("--learning-rate", type=float, default=1.5e-4)
    t.add_argument("--lr-scheduler-type", default="cosine_with_min_lr")
    t.add_argument("--eta-min", type=float, default=3e-7)
    t.add_argument("--warmup-steps", type=int, default=8000)
    t.add_argument("--weight-decay", type=float, default=0.0)
    t.add_argument("--adam-beta1", type=float, default=0.9)
    t.add_argument("--adam-beta2", type=float, default=0.999)
    t.add_argument("--adam-epsilon", type=float, default=1e-8)
    t.add_argument("--max-grad-norm", type=float, default=3.0)
    t.add_argument("--per-device-train-batch-size", type=int, default=64)
    t.add_argument("--per-device-eval-batch-size", type=int, default=8)
    t.add_argument("--gradient-accumulation-steps", type=int, default=1)
    t.add_argument("--eval-steps", type=int, default=5000)
    t.add_argument("--save-steps", type=int, default=5000)
    t.add_argument("--logging-steps", type=int, default=20)
    t.add_argument("--save-total-limit", type=int, default=None)
    t.add_argument("--avg-top-k", type=int, default=15,
                   help="average the k best checkpoints by eval loss; 0 disables")
    t.add_argument("--num-workers", type=int, default=4)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--bf16", action="store_true")
    t.add_argument("--fp16", action="store_true")
    return apply_config_file(p)


def build_config(args, vocab_size: int) -> TransfoXLConfig:
    config = TransfoXLConfig()
    # No recurrence: relative positions apply inside the current window only.
    config.mem_len = 0
    config.same_length = False   # with mem_len=0 this would mask out everything
    config.untie_r = False       # r_w_bias / r_r_bias shared across layers
    config.n_layer = args.n_layer
    config.n_head = args.n_head
    config.d_model = args.d_model
    config.d_embed = args.d_model
    config.d_head = args.d_model // args.n_head
    config.dropout = args.dropout
    config.dropatt = args.dropatt
    config.vocab_size = vocab_size
    config.cutoffs = []          # plain softmax over the SPM vocab
    config.div_val = 1

    use_priors = args.embedding_type != "NONE"
    config.num_terminals = len(load_tag_map("t")) if use_priors else 0
    config.num_nonterminals = len(load_tag_map("nt")) if use_priors else 0
    config.embedding_type = "ADD" if not use_priors else args.embedding_type
    config.pe_bias_mode = args.pe_bias_mode
    config.pe_bias_proj_size = args.pe_bias_proj_size
    config.pe_bias_share_across_layers = not args.pe_bias_per_layer
    config.attn_bias_share_across_layers = not args.attn_bias_per_layer
    config.tie_add_attn_tables = not args.untie_add_attn_tables
    config.hex_loss_weight = args.hex_loss_weight
    config.prior_loss_mode = "optimize_just_token_loss" if not use_priors else args.prior_loss_mode
    config.loss_reduction = args.loss_reduction
    return config


def main() -> None:
    args = build_args()
    set_seed(args.seed)

    tokenizer = SPMTokenizer(args.tokenizer)
    t2id, nt2id = load_tag_map("t"), load_tag_map("nt")

    raw = load_dataset(args.dataset_name, args.dataset_config)
    train_raw, eval_raw = raw[args.train_split], raw.get(args.eval_split)

    def preprocess(batch):
        out = {"input_ids": [], "terminal_ids": [], "nonterminal_ids": []}
        for words, t_tags, nt_tags in zip(
            batch[args.text_column], batch[args.t_column], batch[args.nt_column]
        ):
            enc = encode_example(
                list(words), list(t_tags), list(nt_tags), tokenizer, t2id, nt2id,
                max_len=args.max_length,
                # When packing, EOS is kept as the sentence separator.
                append_eos=args.append_eos or args.pack_to_blocks,
            )
            for k in out:
                out[k].append(enc[k])
        return out

    def prepare(ds):
        ds = ds.map(preprocess, batched=True, remove_columns=ds.column_names,
                    num_proc=args.preprocess_num_proc, desc="encoding")
        if args.pack_to_blocks:
            ds = ds.map(partial(pack_batch, block_size=args.block_size), batched=True,
                        num_proc=args.preprocess_num_proc, desc="packing")
        return ds

    train_ds = prepare(train_raw)
    eval_ds = prepare(eval_raw) if eval_raw is not None else None

    if args.token_limit > 0:
        total, keep = 0, len(train_ds)
        for i, row in enumerate(train_ds):
            total += len(row["input_ids"])
            if total >= args.token_limit:
                keep = i + 1
                break
        train_ds = train_ds.select(range(keep))
        logger.info("token limit %d reached after %d examples", args.token_limit, keep)

    config = build_config(args, tokenizer.vocab_size)
    model = TransfoXLLMHeadModel(config)
    model.apply(partial(dtg_weights_init, n_layer=config.n_layer))
    logger.info("parameters: %.1fM", sum(p.numel() for p in model.parameters()) / 1e6)

    output_dir = Path(args.output_dir)
    scheduler_kwargs = {"min_lr": args.eta_min} if "min_lr" in args.lr_scheduler_type else {}
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        run_name=args.run_name or output_dir.name,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        lr_scheduler_kwargs=scheduler_kwargs,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_epsilon=args.adam_epsilon,
        max_grad_norm=args.max_grad_norm,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
        prediction_loss_only=True,
        seed=args.seed,
        bf16=args.bf16,
        fp16=args.fp16,
        report_to=["tensorboard"],
    )

    callbacks = [MetricsWriterCallback(str(output_dir / "metrics"))]
    top_k = None
    if args.avg_top_k > 0 and eval_ds is not None:
        top_k = TopKCheckpointCallback(args.avg_top_k, output_dir)
        callbacks.append(top_k)

    trainer = HexaTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForTransfoXLCausalLMWithPriors(tokenizer=tokenizer),
        callbacks=callbacks,
    )
    trainer.train()
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))

    if top_k is not None and top_k.get_top_k_checkpoints():
        logger.info("\n%s", top_k.summary())
        average_checkpoints(top_k.get_top_k_checkpoints(),
                            output_dir / "best_model_averaged", model, tokenizer)


if __name__ == "__main__":
    main()
