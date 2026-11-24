import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import v2


class BasicTransform:
    """Convert an image to float32, optionally resizing it first."""

    def __init__(self, image_size: tuple[int, int] | None = None) -> None:
        steps: list[v2.Transform] = [v2.ToImage()]

        if image_size is not None:
            steps.append(v2.Resize(image_size, antialias=True))

        steps.append(v2.ToDtype(torch.float32, scale=True))

        self.transform = v2.Compose(steps)

    def __call__(self, image: Image.Image | Tensor) -> Tensor:
        return self.transform(image)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transform={self.transform!r})"
