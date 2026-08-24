"""Pretrain a RoBERTa or ModernBERT encoder with a hexatag prior.

    python scripts/train_mlm.py --model roberta-base \
        --integration-mode ADD_T_NT --output-dir runs/roberta_add_t_nt --bf16

Encoder pretraining uses a 50M-token slice of WikiText-103; --token-limit
counts real, non-padding tokens.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer, TrainingArguments, set_seed

from sipe.data import count_real_tokens, pack_batch, strip_padding
from sipe.data.mlm_collator import MODE_KEYS, COLUMN_NAME_MAPPING, HexaMLMCollator
from sipe.tagging import tag_vocab_size
from sipe.training import MetricsWriterCallback

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train_mlm")

# Encoder pretraining budget: a 50M-token slice of WikiText-103.
DEFAULT_TOKEN_LIMIT = 50_000_000

MODELS = {
    "roberta-base": ("FacebookAI/roberta-base", "hyungjikim/wikitext-tags-roberta-v3"),
    "roberta-large": ("FacebookAI/roberta-large", "hyungjikim/wikitext-tags-roberta-v3"),
    "modernbert-base": ("answerdotai/ModernBERT-base", "hyungjikim/wikitext-tags-modernbert-v3"),
    "modernbert-large": ("answerdotai/ModernBERT-large", "hyungjikim/wikitext-tags-modernbert-v3"),
}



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
    p.add_argument("--model", default="roberta-base", choices=sorted(MODELS))
    p.add_argument("--dataset-name", default=None, help="defaults to the dataset for --model")
    p.add_argument("--integration-mode", default="ADD_T_NT", choices=sorted(MODE_KEYS))
    p.add_argument("--inject-priors-in-residual", action="store_true",
                   help="add the prior on the attention skip branch instead of the input")
    p.add_argument("--alpha-init", type=float, default=0.9,
                   help="logit, not a probability: the effective weight is sigmoid(alpha_init)")
    p.add_argument("--beta-init", type=float, default=None, help="defaults to --alpha-init")
    p.add_argument("--mlm-probability", type=float, default=None,
                   help="default 0.15 for RoBERTa, 0.30 for ModernBERT")
    p.add_argument("--loss-mode", default="optimize_all_three_losses",
                   choices=("optimize_all_three_losses", "optimize_just_token_loss"))

    p.add_argument("--pack-sequences", action="store_true")
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--token-limit", type=int, default=DEFAULT_TOKEN_LIMIT,
                   help="cap on real, non-padding tokens; 0 uses the whole split")
    p.add_argument("--preprocess-num-proc", type=int, default=8)

    p.add_argument("--output-dir", default="runs/mlm")
    p.add_argument("--run-name", default=None)
    p.add_argument("--max-steps", type=int, default=500_000)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.999)
    p.add_argument("--adam-epsilon", type=float, default=1e-8)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--per-device-train-batch-size", type=int, default=16)
    p.add_argument("--per-device-eval-batch-size", type=int, default=16)
    p.add_argument("--gradient-accumulation-steps", type=int, default=1)
    p.add_argument("--eval-steps", type=int, default=10_000)
    p.add_argument("--save-steps", type=int, default=10_000)
    p.add_argument("--logging-steps", type=int, default=200)
    p.add_argument("--save-total-limit", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--fp16", action="store_true")
    return apply_config_file(p)


def build_model(args, checkpoint: str):
    is_modernbert = args.model.startswith("modernbert")
    if is_modernbert:
        from transformers import ModernBertConfig

        from sipe.models.modernbert import ModernBertForMaskedLMWithPriors

        config = ModernBertConfig.from_pretrained(checkpoint)
        config._attn_implementation = "eager"
        # Zero-sized tag tables give the no-prior baseline.
        baseline = args.integration_mode == "ROBERTA_BASELINE"
        return ModernBertForMaskedLMWithPriors(
            config,
            num_terminals=0 if baseline else tag_vocab_size("t"),
            num_nonterminals=0 if baseline else tag_vocab_size("nt"),
            mode="optimize_just_token_loss" if baseline else args.loss_mode,
        )

    from transformers import RobertaConfig

    from sipe.models.roberta import RobertaForMaskedLMWithPriors

    config = RobertaConfig.from_pretrained(checkpoint)
    config.integration_mode = args.integration_mode
    config.inject_priors_in_residual = args.inject_priors_in_residual
    config.alpha_init = args.alpha_init
    config.beta_init = args.alpha_init if args.beta_init is None else args.beta_init
    config.t_vocab_size = tag_vocab_size("t")
    config.nt_vocab_size = tag_vocab_size("nt")
    config.dr_vocab_size = tag_vocab_size("deprel")
    config.tdr_vocab_size = tag_vocab_size("tdr")
    config.dnt_vocab_size = tag_vocab_size("dnt")
    return RobertaForMaskedLMWithPriors(config=config, loss_mode=args.loss_mode)


def main() -> None:
    args = build_args()
    set_seed(args.seed)

    checkpoint, default_dataset = MODELS[args.model]
    dataset_name = args.dataset_name or default_dataset
    mlm_probability = args.mlm_probability
    if mlm_probability is None:
        mlm_probability = 0.30 if args.model.startswith("modernbert") else 0.15

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True, add_prefix_space=True)
    raw = load_dataset(dataset_name)
    train_ds, eval_ds = raw["train"], raw.get("validation")

    real, padded = count_real_tokens(train_ds, tokenizer.pad_token_id, limit=2000)
    logger.info("sampled 2000 rows: %d real tokens in %d positions", real, padded)

    tag_columns = [COLUMN_NAME_MAPPING[k] for k in MODE_KEYS[args.integration_mode]]
    columns = ["input_ids", *tag_columns]

    if args.pack_sequences:
        pad_id = tokenizer.pad_token_id
        train_ds = train_ds.map(
            lambda ex: strip_padding(ex, pad_id, columns),
            num_proc=args.preprocess_num_proc, desc="removing padding",
        )
        train_ds = train_ds.map(
            lambda b: pack_batch(b, block_size=args.block_size, columns=columns),
            batched=True, num_proc=args.preprocess_num_proc, desc="packing",
        )
        logger.info("packed into %d rows of %d tokens", len(train_ds), args.block_size)

    if args.token_limit > 0:
        # Counts real tokens, not padded positions.
        total, keep = 0, len(train_ds)
        for i, row in enumerate(train_ds):
            mask = row.get("attention_mask")
            total += sum(mask) if mask is not None else len(row["input_ids"])
            if total >= args.token_limit:
                keep = i + 1
                break
        train_ds = train_ds.select(range(keep))
        logger.info("kept %d examples for %d real tokens", keep, total)

    train_ds = train_ds.shuffle(seed=args.seed)
    model = build_model(args, checkpoint)
    logger.info("parameters: %.1fM", sum(p.numel() for p in model.parameters()) / 1e6)

    output_dir = Path(args.output_dir)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        logging_dir=str(output_dir / "logs"),
        run_name=args.run_name or f"{args.model}__{args.integration_mode}",
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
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
        seed=args.seed,
        bf16=args.bf16,
        fp16=args.fp16,
        report_to=["tensorboard"],
    )

    from transformers import Trainer

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=HexaMLMCollator(tokenizer, args.integration_mode, mlm_probability),
        callbacks=[MetricsWriterCallback(str(output_dir / "metrics"))],
    )
    trainer.train()
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))


if __name__ == "__main__":
    main()
