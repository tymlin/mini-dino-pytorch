from collections.abc import Callable

from PIL import Image
from torch import Tensor


class MultiViewTransform:
    """Apply each transform to the original image and return the views in order."""

    def __init__(self, transforms: list[Callable[[Image.Image | Tensor], Tensor]]) -> None:
        self.transforms = transforms

    def __call__(self, image: Image.Image | Tensor) -> list[Tensor]:
        views = [transform(image) for transform in self.transforms]
        return views

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transforms={self.transforms!r})"
