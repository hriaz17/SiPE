"""Collation for the encoder (masked language modelling) runs.

Tag columns are masked in step with the tokens: wherever MLM masks a token, its
tags become labels for the auxiliary heads and are removed from the input, so
the tag heads cannot read the answer off their own input.
"""

from __future__ import annotations

import torch
from transformers import DataCollatorForLanguageModeling

from ..tagging import IGNORE_INDEX

# Internal name -> column name on the Hub datasets.
COLUMN_NAME_MAPPING = {
    "t_ids": "terminal_ids",
    "nt_ids": "nonterminal_ids",
    "dr_ids": "deprel_ids",
    "tdr_ids": "t_dep_ids",
    "dnt_ids": "dnt_ids",
}

# Which tag streams each integration mode needs (paper Table 12).
MODE_KEYS = {
    "ROBERTA_BASELINE": [],
    "ADD_T_NT": ["t_ids", "nt_ids"],
    "ADD_T_NT_ALPHA": ["t_ids", "nt_ids"],
    "CONCAT_POS_NT_T": ["t_ids", "nt_ids"],
    "ADD_T_NT_DR": ["t_ids", "nt_ids", "dr_ids"],
    "CONCAT_POS_NT_T_DR": ["t_ids", "nt_ids", "dr_ids"],
    "ADD_POS_CONCAT_T_NT_DR_ALPHA": ["t_ids", "nt_ids", "dr_ids"],
    "ADD_TDR_NT": ["nt_ids", "tdr_ids"],
    "ADD_TDR_NT_ALPHA": ["nt_ids", "tdr_ids"],
    "CONCAT_POS_NT_TDR": ["nt_ids", "tdr_ids"],
    "ADD_DNT": ["dnt_ids"],
    "ADD_DNT_ALPHA": ["dnt_ids"],
    "CONCAT_POS_DNT": ["dnt_ids"],
}


class HexaMLMCollator:
    """MLM collation that keeps the tag streams aligned with the tokens."""

    def __init__(self, tokenizer, integration_mode: str, mlm_probability: float = 0.15):
        if integration_mode not in MODE_KEYS:
            raise ValueError(f"unknown integration_mode {integration_mode!r}")
        self.keys = MODE_KEYS[integration_mode]
        self.mlm_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer, mlm=True, mlm_probability=mlm_probability
        )

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        batch = {
            "attention_mask": torch.tensor(
                [ex["attention_mask"] for ex in examples], dtype=torch.long
            )
        }

        for key in self.keys:
            column = COLUMN_NAME_MAPPING.get(key, key)
            if column not in examples[0]:
                raise KeyError(f"dataset is missing column {column!r} (needed for {key})")
            batch[key] = torch.tensor([ex[column] for ex in examples], dtype=torch.long)

        mlm_batch = self.mlm_collator([{"input_ids": ex["input_ids"]} for ex in examples])
        batch["input_ids"] = mlm_batch["input_ids"]
        if "labels" in mlm_batch:
            batch["labels"] = mlm_batch["labels"]

            masked = mlm_batch["labels"] != IGNORE_INDEX
            for key in self.keys:
                labels = torch.full_like(batch[key], IGNORE_INDEX)
                labels[masked] = batch[key][masked]
                batch[key.replace("_ids", "_labels")] = labels
                # The embedding layer maps -100 to a zero vector.
                batch[key][masked] = IGNORE_INDEX

        return batch
