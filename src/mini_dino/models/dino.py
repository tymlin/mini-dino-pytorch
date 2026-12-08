from abc import abstractmethod
from copy import deepcopy

import torch
from torch import Tensor

from mini_dino.models.backbones import ViT0_8MBackbone, ViT2_8MBackbone, ViTBackbone
from mini_dino.models.base import BaseModel
from mini_dino.models.heads import DINOProjectionHead


class DINO(BaseModel):
    student_encoder: ViTBackbone
    teacher_encoder: ViTBackbone
    student_head: DINOProjectionHead
    teacher_head: DINOProjectionHead

    @abstractmethod
    def __init__(self) -> None:
        super().__init__()

    def _initialize_teacher_networks(self) -> None:
        self.teacher_encoder = deepcopy(self.student_encoder)
        self.teacher_head = deepcopy(self.student_head)
        self.teacher_encoder.requires_grad_(False)
        self.teacher_head.requires_grad_(False)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        y = self.student_encoder(images)
        z = self.student_head(y)
        return y, z

    @torch.no_grad()
    def forward_teacher(self, images: Tensor) -> tuple[Tensor, Tensor]:
        y = self.teacher_encoder(images)
        z = self.teacher_head(y)
        return y, z

    @torch.no_grad()
    def update_teacher_momentum(self, momentum: float) -> None:
        """Update teacher parameters with an exponential moving average of student parameters.

        The update is:
            teacher = momentum * teacher + (1 - momentum) * student

        :param momentum: EMA coefficient applied to the previous teacher parameters.
        """
        for student, teacher in ((self.student_encoder, self.teacher_encoder), (self.student_head, self.teacher_head)):
            for student_param, teacher_param in zip(student.parameters(), teacher.parameters()):
                teacher_param.mul_(momentum).add_(student_param, alpha=1 - momentum)


class DINOViT0_8M(DINO):
    def __init__(self) -> None:
        super().__init__()
        self.student_encoder = ViT0_8MBackbone()
        self.student_head = DINOProjectionHead(input_dim=self.student_encoder.out_features)
        self._initialize_teacher_networks()
        self.student_head.freeze_last_layer = 1  # change the parameter after copying heads parameters


class DINOViT2_8M(DINO):
    """DINO with Gani et al.'s ViT backbone for CIFAR."""

    def __init__(self) -> None:
        super().__init__()
        self.student_encoder = ViT2_8MBackbone()
        self.student_head = DINOProjectionHead(input_dim=self.student_encoder.out_features)
        self._initialize_teacher_networks()
        self.student_head.freeze_last_layer = 1
