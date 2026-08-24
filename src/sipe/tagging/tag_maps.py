"""Hexatag vocabularies.

Hexatagging (Amini et al., 2023) linearises a dependency tree into two tags per
word: a terminal tag (attachment direction) and a non-terminal tag read off the
binary head tree. ``deprel`` and the derived ``tdr``/``dnt`` inventories are only
used by the ablations in Appendix E.
"""

import json
from functools import lru_cache
from pathlib import Path

MAPPINGS_DIR = Path(__file__).parent / "mappings"

# Continuation subwords carry no tag; the loss and the injection both skip them.
IGNORE_INDEX = -100

TAG_FILES = {
    "t": "t2id.json",          # 2   terminal: tl, tr
    "nt": "nt2id.json",        # 5   non-terminal: eos + 4 BHT actions
    "deprel": "deprel2id.json",  # 40  UD relations
    "tdr": "tdr2id.json",      # 80  terminal x deprel
    "dnt": "dnt2id.json",      # 400 tdr x non-terminal
}


@lru_cache(maxsize=None)
def load_tag_map(name: str) -> dict[str, int]:
    if name not in TAG_FILES:
        raise KeyError(f"unknown tag map {name!r}; expected one of {sorted(TAG_FILES)}")
    with open(MAPPINGS_DIR / TAG_FILES[name]) as f:
        return json.load(f)


def tag_vocab_size(name: str) -> int:
    return len(load_tag_map(name))
