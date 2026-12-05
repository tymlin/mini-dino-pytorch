from abc import ABC, abstractmethod

from torch import Tensor, nn


class BaseHead(nn.Module, ABC):
    """Map feature vectors to class logits."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError
