import random
from pathlib import Path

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
