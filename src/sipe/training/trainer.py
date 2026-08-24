"""Trainer and initialisation for the Transformer-XL decoder runs."""

from __future__ import annotations

import torch
from transformers import Trainer


def dtg_weights_init(module, n_layer: int = 16) -> None:
    """Depth-scaled truncated-normal init, matching the DTG baseline setup.

    Apply with model.apply(partial(dtg_weights_init, n_layer=config.n_layer)).
    """
    name = module.__class__.__name__

    if "Linear" in name:
        if getattr(module, "weight", None) is not None:
            fan_in = torch.nn.init._calculate_correct_fan(module.weight, "fan_in")
            std = ((2.0 / n_layer) / fan_in) ** 0.5
            torch.nn.init.trunc_normal_(module.weight, mean=0.0, std=std)
        if getattr(module, "bias", None) is not None:
            torch.nn.init.constant_(module.bias, 0.0)

    elif "Embedding" in name:
        if getattr(module, "weight", None) is not None:
            bound = (3.0 / module.weight.shape[1]) ** 0.5
            torch.nn.init.uniform_(module.weight, -bound, bound)

    elif "LayerNorm" in name:
        if getattr(module, "weight", None) is not None:
            torch.nn.init.constant_(module.weight, 1.0)
        if getattr(module, "bias", None) is not None:
            torch.nn.init.constant_(module.bias, 0.0)


class HexaTrainer(Trainer):
    """Reports eval_loss as the language-modelling term only.

    Without this, eval_loss would include the auxiliary tag losses, so runs with
    different hex_loss_weight would not be comparable and checkpoint selection
    would follow the wrong quantity.
    """

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        with torch.no_grad():
            outputs = model(**inputs)
        token_loss = getattr(outputs, "token_loss", None)
        if token_loss is None:
            token_loss = outputs.loss
        return (token_loss, None, None)

    def create_optimizer(self):
        # The word embedding table is kept as its own parameter group so its
        # learning rate can be scaled independently, as DTG does. out_proj is
        # tied to it and is deduplicated here by id().
        emb_params = list(self.model.transformer.word_emb.parameters())
        emb_ids = {id(p) for p in emb_params}
        other_params = [p for p in self.model.parameters() if id(p) not in emb_ids]

        lr = self.args.learning_rate
        self.optimizer = torch.optim.AdamW(
            [{"params": other_params, "lr": lr}, {"params": emb_params, "lr": lr}],
            weight_decay=self.args.weight_decay,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
        )
        return self.optimizer
