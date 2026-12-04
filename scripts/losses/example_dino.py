"""Compute DINO loss for two global teacher views and ten student views."""

import torch

from mini_dino.loggers import logger
from mini_dino.losses import DINOLoss
from mini_dino.utils.torch_utils import seed_everything

SEED: int = 42
BATCH_SIZE: int = 32
OUTPUT_DIM: int = 1024
NUM_GLOBAL_CROPS: int = 2
NUM_LOCAL_CROPS: int = 8
DTYPE: torch.dtype = torch.float32

if __name__ == "__main__":
    seed_everything(SEED)
    num_crops = NUM_GLOBAL_CROPS + NUM_LOCAL_CROPS
    student_views = [torch.randn(BATCH_SIZE, OUTPUT_DIM, dtype=DTYPE) for _ in range(num_crops)]
    teacher_views = [torch.randn(BATCH_SIZE, OUTPUT_DIM, dtype=DTYPE) for _ in range(NUM_GLOBAL_CROPS)]

    loss_fn = DINOLoss(
        output_dim=OUTPUT_DIM,
        num_crops=num_crops,
        warmup_teacher_temp=0.04,
        teacher_temp=0.07,
        warmup_teacher_temp_epochs=10,
        num_epochs=200,
    )
    loss = loss_fn(student_views=student_views, teacher_views=teacher_views, epoch=0)

    logger.info(f"Batch size: {BATCH_SIZE}, output dim: {OUTPUT_DIM}, dtype: {DTYPE}")
    logger.info(f"Student views: {len(student_views)}, teacher views: {len(teacher_views)}")
    logger.info(f"DINO loss: {loss.item():.10f}")
