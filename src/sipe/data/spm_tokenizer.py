"""SentencePiece wrapper and hexatag-aware encoding for the decoder experiments.

The SPM models under tokenizer/ and tokenizer_wikitext/ follow the DTG vocab
convention: pad=0, bos=1, eos=2, unk=3.
"""

from __future__ import annotations

import os
import shutil
from typing import Any

import sentencepiece as spm

from ..tagging import IGNORE_INDEX

SPIECE_UNDERLINE = "▁"


class SPMTokenizer:
    """Minimal interface over SentencePieceProcessor used by the TXL pipeline."""

    def __init__(self, model_path: str):
        self._model_path = model_path
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(model_path)
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3

    @property
    def vocab_size(self) -> int:
        return self.sp.GetPieceSize()

    def encode(self, text: str) -> list[int]:
        return self.sp.EncodeAsIds(text)

    def convert_tokens_to_ids(self, token: str) -> int:
        idx = self.sp.PieceToId(token)
        return idx if idx != 0 else self.unk_token_id

    def save_pretrained(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        shutil.copy(self._model_path, os.path.join(directory, "spm.model"))

    def __call__(self, text: str) -> list[int]:
        return self.encode(text)


def map_tags(tag_seq, mapping: dict[str, int]) -> list[int]:
    """Tags arrive either already-numeric or as strings to look up."""
    if len(tag_seq) == 0:
        return []
    if isinstance(tag_seq[0], (int,)) or hasattr(tag_seq[0], "__index__"):
        return [int(x) for x in tag_seq]
    out = []
    for t in tag_seq:
        if t not in mapping:
            raise ValueError(f"unknown tag {t!r}; known: {sorted(mapping)}")
        out.append(mapping[t])
    return out


def align_pieces_to_words(piece_strs: list[str], n_words: int) -> list[int]:
    """Map each SPM piece to its word index using the ▁ boundary marker."""
    piece_to_word, current = [], 0
    for i, p in enumerate(piece_strs):
        if i > 0 and p.startswith(SPIECE_UNDERLINE):
            current += 1
        piece_to_word.append(current)
    if piece_strs and piece_to_word[-1] + 1 != n_words:
        raise ValueError(
            f"piece/word alignment mismatch: covered {piece_to_word[-1] + 1} words, "
            f"input has {n_words}"
        )
    return piece_to_word


def encode_example(
    words: list[str],
    t_tags: list[Any],
    nt_tags: list[Any],
    tokenizer,
    t2id: dict[str, int],
    nt2id: dict[str, int],
    max_len: int = 0,
    append_eos: bool = True,
) -> dict[str, list[int]]:
    """Encode one sentence, carrying each word's hexatags on its first subword.

    The whole sentence is encoded in one call so interior words keep their ▁
    prefix; encoding word-by-word yields different ids than the eval scripts.
    """
    if max_len and max_len > 0:
        words, t_tags, nt_tags = words[:max_len], t_tags[:max_len], nt_tags[:max_len]

    ids = [tokenizer.bos_token_id]
    t_ids = [IGNORE_INDEX]
    nt_ids = [IGNORE_INDEX]

    t_mapped = map_tags(list(t_tags), t2id)
    nt_mapped = map_tags(list(nt_tags), nt2id)

    if hasattr(tokenizer, "sp"):
        piece_strs = tokenizer.sp.EncodeAsPieces(" ".join(words))
        piece_to_word = align_pieces_to_words(piece_strs, len(words))
        prev_word = -1
        for piece, w_idx in zip(piece_strs, piece_to_word):
            ids.append(tokenizer.sp.PieceToId(piece))
            if w_idx != prev_word:
                t_ids.append(t_mapped[w_idx])
                nt_ids.append(nt_mapped[w_idx])
                prev_word = w_idx
            else:
                t_ids.append(IGNORE_INDEX)
                nt_ids.append(IGNORE_INDEX)
    else:
        # Word-level tokenizer: append, don't assign, or the BOS slot is lost
        # and every tag shifts one position left.
        unk = tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 3
        t_ids += t_mapped
        nt_ids += nt_mapped
        for w in words:
            wid = tokenizer.convert_tokens_to_ids(w)
            ids.append(int(wid) if wid is not None else unk)

    if append_eos:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer has no eos_token_id; pass append_eos=False")
        ids.append(int(tokenizer.eos_token_id))
        t_ids.append(IGNORE_INDEX)
        nt_ids.append(IGNORE_INDEX)

    assert len(ids) == len(t_ids) == len(nt_ids)
    return {"input_ids": ids, "terminal_ids": t_ids, "nonterminal_ids": nt_ids}
