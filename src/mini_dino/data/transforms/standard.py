import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import v2

from mini_dino.data.transforms.constants import CIFAR10_MEAN, CIFAR10_STD


class StandardTransform:
    """Apply supervised training augmentations and normalization, using CIFAR-10 statistics by default."""

    def __init__(
        self,
        image_size: tuple[int, int] | None = None,
        crop_size: tuple[int, int] | None = None,
        mean: tuple[float, float, float] = CIFAR10_MEAN,
        std: tuple[float, float, float] = CIFAR10_STD,
    ) -> None:
        steps: list[v2.Transform] = [v2.ToImage()]

        if image_size is not None:
            steps.append(v2.Resize(image_size, antialias=True))
        if crop_size is not None:
            steps.append(v2.RandomCrop(crop_size, padding=4))

        steps.extend(
            [
                v2.RandomHorizontalFlip(p=0.5),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=mean, std=std),
            ]
        )

        self.transform = v2.Compose(steps)

    def __call__(self, image: Image.Image | Tensor) -> Tensor:
        return self.transform(image)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transform={self.transform!r})"
