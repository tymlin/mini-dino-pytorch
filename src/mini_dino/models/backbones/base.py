from abc import abstractmethod

from torch import Tensor

from mini_dino.models.base import BaseModel


class BaseBackbone(BaseModel):
    out_features: int

    @abstractmethod
    def forward(self, images: Tensor) -> Tensor:
        raise NotImplementedError
