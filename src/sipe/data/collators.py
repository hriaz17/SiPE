"""Batch collation for the Transformer-XL pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from ..tagging import IGNORE_INDEX


@dataclass
class DataCollatorForTransfoXLCausalLMWithPriors:
    """Pad a batch of encoded sentences and build LM + tag labels.

    Tag labels are passed unshifted; the model shifts them internally for the
    next-tag objective.
    """

    tokenizer: Any
    pad_to_multiple_of: int | None = None

    def _pad_id(self) -> int:
        for attr in ("pad_token_id", "eos_token_id"):
            value = getattr(self.tokenizer, attr, None)
            if value is not None:
                return value
        return 0

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and self.pad_to_multiple_of > 1:
            max_len = math.ceil(max_len / self.pad_to_multiple_of) * self.pad_to_multiple_of

        pad_id = self._pad_id()
        input_ids, attention_mask, labels = [], [], []
        terminal_ids, nonterminal_ids = [], []

        for f in features:
            ids = list(f["input_ids"])
            n = len(ids)
            pad_len = max_len - n

            input_ids.append(ids + [pad_id] * pad_len)
            # Without this the model attends to padding; only the loss was masked before.
            attention_mask.append([1] * n + [0] * pad_len)
            labels.append(ids + [IGNORE_INDEX] * pad_len)
            terminal_ids.append(list(f["terminal_ids"]) + [IGNORE_INDEX] * pad_len)
            nonterminal_ids.append(list(f["nonterminal_ids"]) + [IGNORE_INDEX] * pad_len)

        as_tensor = lambda x: torch.tensor(x, dtype=torch.long)  # noqa: E731
        return {
            "input_ids": as_tensor(input_ids),
            "attention_mask": as_tensor(attention_mask),
            "labels": as_tensor(labels),
            "terminal_ids": as_tensor(terminal_ids),
            "nonterminal_ids": as_tensor(nonterminal_ids),
            "terminal_labels": as_tensor(terminal_ids),
            "nonterminal_labels": as_tensor(nonterminal_ids),
        }
