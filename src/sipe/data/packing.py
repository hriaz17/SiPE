"""Concatenate short examples into full-length blocks.

The MLM datasets on the Hub store one sentence per row. Packing joins rows so
each block is a full sequence, which gives larger effective batches.

Every tag stream is sliced at the same offsets as input_ids. -100 stays -100,
and the tags are never re-derived from word ids after concatenation, because
word alignment is gone once rows are joined.
"""

from __future__ import annotations

TAG_COLUMNS = (
    "terminal_ids",
    "nonterminal_ids",
    "deprel_ids",
    "t_dep_ids",
    "dnt_ids",
)


def pack_batch(examples: dict, block_size: int, columns=None) -> dict:
    """Concatenate `columns` across rows and re-chunk to block_size.

    Use with datasets.Dataset.map(..., batched=True). The trailing partial block
    is dropped so every row is exactly block_size long.
    """
    columns = list(columns or [c for c in examples if c != "attention_mask"])

    packed, total = {}, None
    for col in columns:
        flat = [x for row in examples[col] for x in row]
        if total is None:
            total = (len(flat) // block_size) * block_size
        packed[col] = [flat[i : i + block_size] for i in range(0, total, block_size)]

    n_blocks = len(next(iter(packed.values()), []))
    if "attention_mask" in examples:
        packed["attention_mask"] = [[1] * block_size for _ in range(n_blocks)]
    return packed


def strip_padding(example: dict, pad_id: int, columns=None) -> dict:
    """Drop padded positions before packing, using attention_mask when present."""
    mask = example.get("attention_mask")
    ids = example["input_ids"]
    keep = [i for i, m in enumerate(mask) if m] if mask is not None \
        else [i for i, t in enumerate(ids) if t != pad_id]

    columns = list(columns or [c for c in example if c != "attention_mask"])
    out = {c: [example[c][i] for i in keep] for c in columns if c in example}
    if mask is not None:
        out["attention_mask"] = [1] * len(keep)
    return out


def count_real_tokens(dataset, pad_id: int, limit: int | None = None) -> tuple[int, int]:
    """Return (real_tokens, padded_positions)."""
    real = padded = 0
    for n, row in enumerate(dataset):
        if limit is not None and n >= limit:
            break
        ids = row["input_ids"]
        mask = row.get("attention_mask")
        real += sum(mask) if mask is not None else sum(1 for t in ids if t != pad_id)
        padded += len(ids)
    return real, padded
