import random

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
