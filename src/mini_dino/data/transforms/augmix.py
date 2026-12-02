import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import v2

from mini_dino.data.transforms.constants import CIFAR10_MEAN, CIFAR10_STD


class AugMixTransform:
    """Apply a padded random crop, horizontal flip, AugMix and normalization to a training image.

    :param image_size: Resize target. None keeps the input size.
    :param crop_size: Size of the padded random crop. None skips cropping.
    :param mean: Channel means for normalization.
    :param std: Channel standard deviations for normalization.
    """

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
                v2.AugMix(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=mean, std=std),
            ]
        )
        self.transform = v2.Compose(steps)

    def __call__(self, image: Image.Image | Tensor) -> Tensor:
        image = self.transform(image)
        return image

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transform={self.transform!r})"
