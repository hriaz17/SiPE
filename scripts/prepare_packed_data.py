"""Pack a hexatagged MLM dataset into full-length blocks.

The datasets on the Hub hold one sentence per row. This concatenates rows and
re-chunks them so each block is a full sequence of real tokens.

    python scripts/prepare_packed_data.py \
        --dataset-name hyungjikim/wikitext-tags-roberta-v3 \
        --tokenizer FacebookAI/roberta-base \
        --output-dir data/wikitext-roberta-packed-512

Useful when you want larger effective batches than one sentence per row.
"""

from __future__ import annotations

import argparse
import logging

from datasets import load_dataset
from transformers import AutoTokenizer

from sipe.data import count_real_tokens, pack_batch, strip_padding

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("prepare_packed_data")

DEFAULT_COLUMNS = [
    "input_ids",
    "terminal_ids",
    "nonterminal_ids",
    "deprel_ids",
    "t_dep_ids",
    "dnt_ids",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--columns", nargs="*", default=None,
                   help="tag columns to carry through; defaults to whatever the dataset has")
    p.add_argument("--num-proc", type=int, default=8)
    p.add_argument("--push-to-hub", default=None, metavar="REPO_ID")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    ds = load_dataset(args.dataset_name, split=args.split)

    columns = args.columns or [c for c in DEFAULT_COLUMNS if c in ds.column_names]
    logger.info("packing columns: %s", columns)

    real, padded = count_real_tokens(ds, tokenizer.pad_token_id, limit=5000)
    logger.info("sampled 5000 rows: %d real tokens in %d positions", real, padded)

    pad_id = tokenizer.pad_token_id
    tagged_before = None
    if "terminal_ids" in columns:
        tagged_before = sum(
            sum(1 for x in row["terminal_ids"] if x != -100) for row in ds.select(range(5000))
        )

    ds = ds.map(lambda ex: strip_padding(ex, pad_id, columns),
                num_proc=args.num_proc, desc="removing padding")
    packed = ds.map(lambda b: pack_batch(b, block_size=args.block_size, columns=columns),
                    batched=True, num_proc=args.num_proc,
                    remove_columns=[c for c in ds.column_names if c not in columns
                                    and c != "attention_mask"],
                    desc="packing")

    logger.info("rows: %d -> %d at block_size %d", len(ds), len(packed), args.block_size)
    for row in packed.select(range(min(50, len(packed)))):
        for col in columns:
            assert len(row[col]) == args.block_size, f"{col} is not block_size long"
    if tagged_before is not None:
        logger.info("tagged positions in the first 5000 source rows: %d", tagged_before)

    packed.save_to_disk(args.output_dir)
    logger.info("written to %s", args.output_dir)
    if args.push_to_hub:
        packed.push_to_hub(args.push_to_hub)


if __name__ == "__main__":
    main()
