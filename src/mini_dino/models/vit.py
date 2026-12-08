from abc import abstractmethod

from torch import Tensor

from mini_dino.models.backbones import BaseBackbone, ViT0_8MBackbone, ViT0_8MBackboneTorchvision, ViT2_8MBackbone
from mini_dino.models.base import BaseModel
from mini_dino.models.heads import BaseHead, MLPHeadTorchvision, SimpleLinearHead, SimpleLinearHeadTorchvision


class ViTCIFAR(BaseModel):
    """Classify CIFAR images from the normalized CLS features of a ViT backbone.

    :param num_classes: Number of output classes.
    """

    backbone: BaseBackbone
    head: BaseHead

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


class ViT2_8MCIFAR(ViTCIFAR):
    """ViT-2.8M classifier for CIFAR images."""

    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.backbone = ViT2_8MBackbone()
        self.head = SimpleLinearHead(self.backbone.out_features, self.num_classes)


class ViT0_8MCIFARTorchvision(ViTCIFAR):
    """Torchvision ViT-0.8M classifier for CIFAR images.

    :param num_classes: Number of output classes.
    :param hidden_dim: Width of the MLP head's hidden layer. None selects the linear head.
    """

    def __init__(self, num_classes: int, hidden_dim: int | None = None) -> None:
        super().__init__(num_classes)
        self.backbone = ViT0_8MBackboneTorchvision()
        if hidden_dim is None:
            self.head = SimpleLinearHeadTorchvision(self.backbone.out_features, self.num_classes)
        else:
            self.head = MLPHeadTorchvision(self.backbone.out_features, hidden_dim, self.num_classes)
