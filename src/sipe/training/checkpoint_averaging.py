"""Weight averaging over checkpoints (model soup).

Checkpoints are selected either by eval_loss during training (see
TopKCheckpointCallback) or by step range from the command line. Both paths land
here so the averaged weights are always re-tied: untie_r=False makes
r_w_bias/r_r_bias shared tensors, and writing raw tensors without tying
produces a subtly different model.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


def _valid(checkpoint_dirs) -> list[Path]:
    return [Path(d) for d in checkpoint_dirs if (Path(d) / "model.safetensors").exists()]


def select_checkpoints(
    run_dir: str | Path,
    min_step: int = 0,
    max_step: int | None = None,
    step_interval: int = 0,
    last_k: int = 0,
) -> list[Path]:
    """Pick checkpoint-* directories by step, newest last."""
    run_dir = Path(run_dir)
    ckpts = sorted(
        (d for d in run_dir.glob("checkpoint-*") if d.is_dir()),
        key=lambda d: int(d.name.split("-")[-1]),
    )
    steps = [(int(d.name.split("-")[-1]), d) for d in ckpts]
    steps = [(s, d) for s, d in steps if s >= min_step and (max_step is None or s <= max_step)]
    if step_interval > 0:
        steps = [(s, d) for s, d in steps if s % step_interval == 0]
    if last_k > 0:
        steps = steps[-last_k:]
    return [d for _, d in steps]


def average_checkpoints(checkpoint_dirs, averaged_dir, model, tokenizer=None) -> None:
    """Mean the safetensors weights, load them into model, re-tie, and save."""
    from safetensors.torch import load_file

    valid = _valid(checkpoint_dirs)
    if not valid:
        logger.warning("no checkpoints with model.safetensors; skipping averaging")
        return

    averaged_dir = Path(averaged_dir)
    logger.info("averaging %d checkpoints into %s", len(valid), averaged_dir)

    avg = None
    for ckpt in valid:
        sd = load_file(str(ckpt / "model.safetensors"), device="cpu")
        if avg is None:
            avg = {k: v.clone().float() for k, v in sd.items()}
        else:
            for k in avg:
                if k in sd:
                    avg[k].add_(sd[k].float())

    target_dtype = next(model.parameters()).dtype
    for k in avg:
        avg[k] = (avg[k] / len(valid)).to(target_dtype)

    missing, unexpected = model.load_state_dict(avg, strict=False)
    if missing:
        logger.info("missing keys (shared-parameter aliases are expected): %s", missing[:4])
    if unexpected:
        logger.warning("unexpected keys: %s", unexpected[:4])

    model.tie_weights()

    averaged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(averaged_dir), safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(str(averaged_dir))
    for name in ("config.json", "spm.model", "tokenizer_config.json", "special_tokens_map.json"):
        src = valid[0] / name
        if src.exists() and not (averaged_dir / name).exists():
            shutil.copy(src, averaged_dir / name)

    logger.info("averaged model written to %s", averaged_dir)
