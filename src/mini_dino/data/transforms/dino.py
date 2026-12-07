import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import InterpolationMode, v2

from mini_dino.data.transforms.constants import CIFAR10_MEAN, CIFAR10_STD
from mini_dino.data.transforms.multi_view import MultiViewTransform


class DINOViewTransform:
    """Create one DINO view of a CIFAR-10 image.

    :param image_size: Output height and width of the crop.
    :param crop_scale: Minimum and maximum fraction of the source image area to sample.
    :param gaussian_blur_prob: Probability of applying a 13×13 Gaussian blur with sigma sampled from 0.1 to 2.0.
    :param solarization_prob: Probability of solarizing the crop at an 8-bit threshold of 128.
    :param normalize: Apply CIFAR-10 mean and standard deviation after conversion to float32.
    """

    def __init__(
        self,
        image_size: tuple[int, int],
        crop_scale: tuple[float, float],
        gaussian_blur_prob: float,
        solarization_prob: float,
        normalize: bool = True,
    ) -> None:
        color_jitter = v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)
        steps: list[v2.Transform] = [
            v2.ToImage(),
            v2.ToDtype(torch.uint8, scale=True),
            v2.RandomResizedCrop(image_size, scale=crop_scale, interpolation=InterpolationMode.BICUBIC, antialias=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomApply([color_jitter], p=0.8),
            v2.RandomGrayscale(p=0.2),
        ]
        if gaussian_blur_prob > 0:
            blur = v2.GaussianBlur(kernel_size=13, sigma=(0.1, 2.0))
            steps.append(v2.RandomApply([blur], p=gaussian_blur_prob))
        if solarization_prob > 0:
            steps.append(v2.RandomSolarize(threshold=128, p=solarization_prob))

        steps.append(v2.ToDtype(torch.float32, scale=True))
        if normalize:
            steps.append(v2.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD))
        self.transform = v2.Compose(steps)

    def __call__(self, image: Image.Image | Tensor) -> Tensor:
        view = self.transform(image)
        return view

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transform={self.transform!r})"


class DINOTransform(MultiViewTransform):
    """Create two global views followed by eight independent local views for DINO on CIFAR-10.

    :param image_size: Output height and width of each global view. Local views use half of each dimension.
    :param normalize: Apply CIFAR-10 normalization to every view. Disable for visualization.
    """

    def __init__(self, image_size: tuple[int, int] = (32, 32), normalize: bool = True) -> None:
        height, width = image_size
        local_image_size = (height // 2, width // 2)

        global_1 = DINOViewTransform(
            image_size=image_size,
            crop_scale=(0.7, 1.0),
            gaussian_blur_prob=1.0,
            solarization_prob=0.0,
            normalize=normalize,
        )
        global_2 = DINOViewTransform(
            image_size=image_size,
            crop_scale=(0.7, 1.0),
            gaussian_blur_prob=0.1,
            solarization_prob=0.2,
            normalize=normalize,
        )
        local = DINOViewTransform(
            image_size=local_image_size,
            crop_scale=(0.2, 0.5),
            gaussian_blur_prob=0.5,
            solarization_prob=0.0,
            normalize=normalize,
        )
        super().__init__(transforms=[global_1, global_2] + [local] * 8)
