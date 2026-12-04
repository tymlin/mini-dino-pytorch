"""Compare DINO loss, student logit gradients and the teacher logit center with Lightly."""

import torch
from lightly.loss import DINOLoss as LightlyDINOLoss

from mini_dino.loggers import logger
from mini_dino.losses import DINOLoss
from mini_dino.utils.torch_utils import seed_everything

SEED: int = 42
BATCH_SIZE: int = 32
OUTPUT_DIM: int = 1024
NUM_GLOBAL_CROPS: int = 2
NUM_LOCAL_CROPS: int = 8
WARMUP_TEACHER_TEMP: float = 0.04
TEACHER_TEMP: float = 0.07
WARMUP_TEACHER_TEMP_EPOCHS: int = 10
DTYPE: torch.dtype = torch.float32
ATOL: float = 1e-6
RTOL: float = 1e-6

if __name__ == "__main__":
    seed_everything(SEED)
    num_crops = NUM_GLOBAL_CROPS + NUM_LOCAL_CROPS
    loss_fn = DINOLoss(
        output_dim=OUTPUT_DIM,
        num_crops=num_crops,
        warmup_teacher_temp=WARMUP_TEACHER_TEMP,
        teacher_temp=TEACHER_TEMP,
        warmup_teacher_temp_epochs=WARMUP_TEACHER_TEMP_EPOCHS,
        num_epochs=200,
    )
    reference_loss_fn = LightlyDINOLoss(
        output_dim=OUTPUT_DIM,
        warmup_teacher_temp=WARMUP_TEACHER_TEMP,
        teacher_temp=TEACHER_TEMP,
        warmup_teacher_temp_epochs=WARMUP_TEACHER_TEMP_EPOCHS,
    )

    logger.info(f"Batch size: {BATCH_SIZE}, output dim: {OUTPUT_DIM}, student views: {num_crops}, dtype: {DTYPE}")
    for epoch in (0, WARMUP_TEACHER_TEMP_EPOCHS // 2, WARMUP_TEACHER_TEMP_EPOCHS):
        student_views = [torch.randn(BATCH_SIZE, OUTPUT_DIM, dtype=DTYPE, requires_grad=True) for _ in range(num_crops)]
        teacher_views = [torch.randn(BATCH_SIZE, OUTPUT_DIM, dtype=DTYPE) for _ in range(NUM_GLOBAL_CROPS)]

        loss = loss_fn(student_views=student_views, teacher_views=teacher_views, epoch=epoch)
        reference_loss = reference_loss_fn(teacher_out=teacher_views, student_out=student_views, epoch=epoch)
        gradients = torch.stack(torch.autograd.grad(loss, student_views))
        reference_gradients = torch.stack(torch.autograd.grad(reference_loss, student_views))

        logger.info(f"Epoch {epoch} | mini-dino loss: {loss.item():.10f} | Lightly loss: {reference_loss.item():.10f}")
        for name, actual, reference in (
            ("Loss", loss, reference_loss),
            ("Student gradients", gradients, reference_gradients),
            ("Center", loss_fn.center, reference_loss_fn.center.squeeze(0)),
        ):
            max_difference = (actual - reference).abs().max().item()
            logger.info(f"{name} max absolute difference: {max_difference:.3e}")
            torch.testing.assert_close(actual, reference, atol=ATOL, rtol=RTOL)
