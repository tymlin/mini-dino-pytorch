from abc import abstractmethod

from torch import Tensor

from mini_dino.models.backbones import ViT0_8MBackbone, ViTBackbone
from mini_dino.models.base import BaseModel
from mini_dino.models.heads import SimpleLinearHead


class ViTCIFAR(BaseModel):
    """Classify CIFAR images from the normalized CLS features of a ViT backbone.

    :param num_classes: Number of output classes.
    """

    backbone: ViTBackbone
    head: SimpleLinearHead

    @abstractmethod
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes

    def forward(self, images: Tensor) -> Tensor:
        features = self.backbone(images)  # (B, C, H, W) -> (B, E)
        logits = self.head(features)  # (B, E) -> (B, num_classes)
        return logits


class ViT0_8MCIFAR(ViTCIFAR):
    """ViT-0.8M classifier for CIFAR images."""

    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.backbone = ViT0_8MBackbone()
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)
