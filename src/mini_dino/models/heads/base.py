from abc import ABC, abstractmethod

from torch import Tensor, nn


class BaseHead(nn.Module, ABC):
    """Map feature vectors to class logits."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError
