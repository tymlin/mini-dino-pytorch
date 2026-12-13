import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from mini_dino.loggers import logger


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch with the experiment seed."""
    logger.info(f"Setting seed to {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_optimizer_param_groups(
    model: nn.Module,
    *,
    exclude_bias_and_norm_from_weight_decay: bool,
    lr: float | None = None,
    name: str | None = None,
) -> list[dict[str, Any]]:
    """Build optimizer groups for a model while preserving its learning rate.

    :param model: Model whose parameters the optimizer updates.
    :param exclude_bias_and_norm_from_weight_decay: Set zero decay for biases and one-dimensional parameters.
    :param lr: Learning rate override for all groups of this model.
    :param name: Optional group name used by the learning rate monitor.
    """
    group: dict[str, Any] = {}
    if lr is not None:
        group["lr"] = lr
    if name is not None:
        group["name"] = name

    if not exclude_bias_and_norm_from_weight_decay:
        group["params"] = model.parameters()
        param_groups = [group]
        return param_groups

    regularized = []
    not_regularized = []
    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param_name.endswith(".bias") or param.ndim == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)

    group["params"] = regularized
    no_decay_group = {**group, "params": not_regularized, "weight_decay": 0.0}
    if name is not None:
        no_decay_group["name"] = f"{name}_no_decay"
    param_groups = [group, no_decay_group]
    return param_groups


def get_cosine_value(start_value: float, end_value: float, progress: float) -> float:
    """Interpolate between the start and end values using the fraction of completed optimizer steps."""
    value = start_value + (end_value - start_value) * (1 - math.cos(math.pi * progress)) / 2
    return value


def set_weight_decay(
    optimizer: torch.optim.Optimizer,
    weight_decay: float,
    *,
    exclude_bias_and_norm_from_weight_decay: bool,
) -> None:
    """Update regularized groups, including those whose initial weight decay was zero."""
    groups = optimizer.param_groups
    if exclude_bias_and_norm_from_weight_decay:
        # get_optimizer_param_groups pairs each regularized group with its zero-decay group
        groups = groups[::2]
    for group in groups:
        group["weight_decay"] = weight_decay


def load_ssl_encoder_weights(backbone: nn.Module, checkpoint_path: str | Path) -> None:
    """Load the teacher encoder parameters and buffers from a DINO Lightning checkpoint.

    :param backbone: Classifier backbone matching the pretrained teacher encoder.
    :param checkpoint_path: Path to the DINO checkpoint.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    prefix = "model.teacher_encoder."
    encoder_state = {
        key.removeprefix(prefix): value for key, value in checkpoint["state_dict"].items() if key.startswith(prefix)
    }
    backbone.load_state_dict(encoder_state, strict=True)
    logger.info(f"Loaded DINO teacher encoder weights from '{checkpoint_path}'")
