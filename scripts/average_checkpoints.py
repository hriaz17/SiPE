"""Average checkpoint weights (model soup).

Training already averages the best-eval_loss checkpoints when --avg-top-k is
set; use this to average a step range after the fact.

    python scripts/average_checkpoints.py --run-dir runs/pp_sipe \
        --last-k 3 --output-dir runs/pp_sipe/best_model_averaged
"""

from __future__ import annotations

import argparse
import logging

from sipe.models.transfo_xl import TransfoXLConfig, TransfoXLLMHeadModel
from sipe.training import average_checkpoints, select_checkpoints

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--min-step", type=int, default=0)
    p.add_argument("--max-step", type=int, default=None)
    p.add_argument("--step-interval", type=int, default=0)
    p.add_argument("--last-k", type=int, default=0)
    args = p.parse_args()

    ckpts = select_checkpoints(args.run_dir, args.min_step, args.max_step,
                               args.step_interval, args.last_k)
    if not ckpts:
        raise SystemExit(f"no checkpoints matched under {args.run_dir}")
    for c in ckpts:
        logging.info("  %s", c)

    config = TransfoXLConfig.from_pretrained(str(ckpts[0]))
    model = TransfoXLLMHeadModel(config)
    average_checkpoints(ckpts, args.output_dir, model)


if __name__ == "__main__":
    main()
