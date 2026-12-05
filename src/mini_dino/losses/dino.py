from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mini_dino.loggers import logger


class DINOLoss(nn.Module):
    """Cross-view distillation loss between student and centered teacher logits.

    Adapted from ViewPredLoss in vits-for-small-scale-datasets for single-device training.
    https://github.com/hananshafi/vits-for-small-scale-datasets/blob/43a7493dccfc/train_ssl.py#L468

    :param output_dim: Number of output logits per view.
    :param num_crops: Number of student views, including the global views.
    :param warmup_teacher_temp: Initial teacher temperature during warmup.
    :param teacher_temp: Teacher temperature after warmup.
    :param warmup_teacher_temp_epochs: Number of epochs in the linear teacher temperature warmup.
    :param student_temp: Student temperature.
    :param center_momentum: Moving average coefficient for the teacher logit center.
    :param reduction: Reduction over images after averaging the loss for each image over view pairs.
    """

    def __init__(
        self,
        output_dim: int,
        num_crops: int = 10,
        warmup_teacher_temp: float = 0.04,
        teacher_temp: float = 0.07,
        warmup_teacher_temp_epochs: int = 10,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.num_crops = num_crops
        self.warmup_teacher_temp = warmup_teacher_temp
        self.teacher_temp = teacher_temp
        self.warmup_teacher_temp_epochs = warmup_teacher_temp_epochs
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.reduction = reduction

        if self.reduction not in ["mean", "sum", "none"]:
            msg = f"Invalid reduction '{self.reduction}'. Expected 'mean', 'sum' or 'none'."
            logger.error(msg)
            raise ValueError(msg)

        self.register_buffer("center", torch.zeros(1, self.output_dim))

        self.teacher_temp_schedule = np.linspace(
            start=self.warmup_teacher_temp,
            stop=self.teacher_temp,
            num=self.warmup_teacher_temp_epochs,
        )

    def forward(
        self,
        student_views: list[Tensor],
        teacher_views: list[Tensor],
        epoch: int | None = None,
        update_center: bool = True,
    ) -> Tensor:
        """Average cross-entropy over different view pairs for each image, then apply the batch reduction.

        :param student_views: One tensor of logits (B, output_dim) per view, with global views first.
        :param teacher_views: One tensor of logits (B, output_dim) per global view, in the same view and image order.
        :param epoch: Zero-based training epoch for the warmup schedule. If omitted, use the configured teacher_temp.
        :param update_center: Whether to update the center with this batch after computing the loss.
        :return: A tensor of shape (B,) for 'none', or a scalar for 'mean' and 'sum'.
        """
        if len(student_views) != self.num_crops or self.num_crops < 2 or not 1 <= len(teacher_views) <= self.num_crops:
            msg = "Expected num_crops student views (at least two) and a teacher view for each global crop."
            logger.error(msg)
            raise ValueError(msg)

        view_shape = student_views[0].shape
        if (
            len(view_shape) != 2
            or view_shape[0] == 0
            or view_shape[1] != self.output_dim
            or any(view.shape != view_shape for view in student_views + teacher_views)
        ):
            msg = "Expected all student and teacher views to have the same nonempty shape (B, output_dim)."
            logger.error(msg)
            raise ValueError(msg)

        student_output = torch.stack(student_views, dim=0)  # (num_student_views, B, output_dim)
        teacher_output = torch.stack(teacher_views, dim=0)  # (num_teacher_views, B, output_dim)

        student_logits = student_output / self.student_temp
        student_log_probs = F.log_softmax(student_logits, dim=-1)

        # teacher centering and sharpening
        if epoch is not None and epoch < self.warmup_teacher_temp_epochs:
            teacher_temp = float(self.teacher_temp_schedule[epoch])
        else:
            # validation and test omit the epoch to use the final temperature even during warmup
            teacher_temp = self.teacher_temp
        teacher_logits = (teacher_output.detach() - self.center) / teacher_temp
        teacher_probs = F.softmax(teacher_logits, dim=-1)

        batch_size = student_output.shape[1]
        total_loss = teacher_probs.new_zeros((batch_size,))  # (B,)
        num_pairs = 0

        for teacher_index, target in enumerate(teacher_probs):
            for student_index, log_probs in enumerate(student_log_probs):
                if student_index == teacher_index:
                    continue
                cross_entropy = -(target * log_probs).sum(dim=-1)  # (B,)
                total_loss = total_loss + cross_entropy
                num_pairs += 1

        loss = total_loss / num_pairs  # (B,)

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()

        if update_center:
            self.update_center(teacher_output)
        return loss

    @torch.no_grad()
    def update_center(self, teacher_logits: Tensor) -> None:
        """Update the center from raw teacher logits across global views and images."""
        batch_center = teacher_logits.mean(dim=(0, 1))
        batch_center = batch_center.unsqueeze(0)
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)
