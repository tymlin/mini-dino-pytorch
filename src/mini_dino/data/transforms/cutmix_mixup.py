from torch import Tensor
from torchvision.transforms import v2


class CutMixMixUpTransform:
    """Apply one enabled mixing augmentation to a collated batch of images and targets.

    When both are enabled, MixUp and CutMix have equal probability.
    When both are disabled, targets retain their original class indices.
    """

    def __init__(self, mixup_enabled: bool, cutmix_enabled: bool, num_classes: int) -> None:
        steps: list[v2.Transform] = []
        if mixup_enabled:
            steps.append(v2.MixUp(num_classes=num_classes, alpha=0.8))
        if cutmix_enabled:
            steps.append(v2.CutMix(num_classes=num_classes, alpha=1.0))

        self.transform = v2.RandomChoice(steps) if steps else None

    def __call__(self, batch: tuple[Tensor, Tensor] | list[Tensor]) -> tuple[Tensor, Tensor] | list[Tensor]:
        if self.transform is not None:
            batch = self.transform(batch)
        return batch

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(transform={self.transform!r})"
