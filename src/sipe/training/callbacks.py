"""Trainer callbacks used by the decoder runs."""

from __future__ import annotations

from pathlib import Path

from transformers import TrainerCallback


class MetricsWriterCallback(TrainerCallback):
    """Append every scalar the trainer logs to a per-metric text file."""

    def __init__(self, metrics_dir: str):
        super().__init__()
        self.metrics_dir = Path(metrics_dir)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step = state.global_step if state else 0
        for key, value in logs.items():
            if isinstance(value, (int, float)):
                name = key.replace("/", "_").replace(":", "_")
                with (self.metrics_dir / f"{name}.txt").open("a") as f:
                    f.write(f"Step {step}: {value}\n")


class TopKCheckpointCallback(TrainerCallback):
    """Track the k lowest-eval_loss checkpoints so they can be averaged later."""

    def __init__(self, k: int, output_dir: Path):
        self.k = k
        self.output_dir = Path(output_dir)
        self.top_k: list[tuple[float, Path]] = []

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or metrics.get("eval_loss") is None:
            return
        eval_loss = metrics["eval_loss"]

        ckpt_path = self.output_dir / f"checkpoint-{state.global_step}"
        if not ckpt_path.exists():
            # Trainer may not have written this step yet; fall back to the latest.
            candidates = sorted(
                (d for d in self.output_dir.glob("checkpoint-*")
                 if d.is_dir() and (d / "model.safetensors").exists()),
                key=lambda x: int(x.name.split("-")[-1]),
            )
            if not candidates:
                return
            ckpt_path = candidates[-1]

        if ckpt_path in [p for _, p in self.top_k]:
            return

        self.top_k.append((eval_loss, ckpt_path))
        self.top_k.sort(key=lambda x: x[0])
        self.top_k = self.top_k[: self.k]

    def get_top_k_checkpoints(self) -> list[Path]:
        return [p for _, p in self.top_k]

    def summary(self) -> str:
        lines = [f"  Top-{self.k} checkpoints by eval_loss:"]
        lines += [f"    loss={loss:.6f}  {path}" for loss, path in self.top_k]
        return "\n".join(lines)
