"""Regenerate the tag vocabularies in mappings/.

The checked-in JSON files are already correct; this only exists to show how they
were derived. deprel2id.json is the input, everything else is a cross-product.

    python -m sipe.tagging.build_mappings
"""

import argparse
import json
from pathlib import Path

from .tag_maps import MAPPINGS_DIR

TERMINALS = ["tl", "tr"]
NONTERMINALS = ["eos", "nl-L", "nl-R", "nr-L", "nr-R"]


def _write(path: Path, items) -> None:
    # Ids follow nested-component order, not sorted() on the joined string:
    # "tl-acl|eos" must precede "tl-acl:relcl|eos" or every id shifts.
    mapping = {k: i for i, k in enumerate(items)}
    with open(path, "w") as f:
        json.dump(mapping, f, indent=2)
        f.write("\n")
    print(f"{path.name}: {len(mapping)} entries")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=MAPPINGS_DIR)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.out_dir / "deprel2id.json") as f:
        deprels = list(json.load(f))

    _write(args.out_dir / "t2id.json", sorted(TERMINALS))
    _write(args.out_dir / "nt2id.json", sorted(NONTERMINALS))
    tdr = [f"{t}-{d}" for t in sorted(TERMINALS) for d in deprels]
    _write(args.out_dir / "tdr2id.json", tdr)
    _write(args.out_dir / "dnt2id.json",
           [f"{x}|{nt}" for x in tdr for nt in sorted(NONTERMINALS)])


if __name__ == "__main__":
    main()
