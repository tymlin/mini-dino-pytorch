import textwrap
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from torch import Tensor
from torchvision.datasets import VisionDataset

from mini_dino.consts import DATASETS_DIRPATH
from mini_dino.data.types import DatasetSplit
from mini_dino.loggers import logger
from mini_dino.utils.files import create_directory


class ImageDataset(VisionDataset, ABC):
    name: str
    dataset: VisionDataset
    classes_names: list[str]
    classes_int2str: dict[int, str]
    classes_str2int: dict[str, int]
    num_classes: int
    collate_fn: Callable | None = None

    def __init__(self, transform: Callable | None):
        super().__init__()

        self.transform = transform if transform is not None else torchvision.transforms.ToTensor()
        create_directory(DATASETS_DIRPATH, exist_ok=True)

    @abstractmethod
    def get_raw_image(self, index: int) -> np.ndarray:
        raise NotImplementedError()

    @abstractmethod
    def get_raw_target(self, index: int) -> int:
        raise NotImplementedError()

    @abstractmethod
    def get_class_names(self) -> list[str]:
        raise NotImplementedError()

    @abstractmethod
    def get_dataset_len(self) -> int:
        raise NotImplementedError()

    def __len__(self) -> int:
        return self.get_dataset_len()

    def __getitem__(self, index: int) -> tuple[Tensor | tuple[Tensor, Tensor] | list[Tensor], int]:
        image = self.get_raw_image(index)
        target = self.get_raw_target(index)
        image = Image.fromarray(image)
        image = self.transform(image)
        return image, target

    def get_raw_sample(self, index: int) -> tuple[np.ndarray, int]:
        image = self.get_raw_image(index)
        target = self.get_raw_target(index)
        return image, target

    def initialize_classes_dicts(self) -> None:
        self.classes_names = self.get_class_names()
        self.classes_int2str = {k: v for k, v in enumerate(self.classes_names)}
        self.classes_str2int = {v: k for k, v in enumerate(self.classes_names)}
        self.num_classes = len(self.classes_names)

    def plot_images(
        self,
        indices: list[int],
        after_transforms: bool = False,
        save_filepath: str | Path | None = None,
        show_plot: bool = False,
    ) -> plt.Figure:
        if not indices:
            msg = "`indices` must contain at least one element."
            logger.error(msg)
            raise ValueError(msg)

        n = len(indices)
        fig, axes = plt.subplots(1, n, figsize=(3 * n, 4))

        if n == 1:
            axes = [axes]
        for idx, ax in zip(indices, axes, strict=False):
            if after_transforms:
                image, target = self[idx]
                image = image.detach().cpu().permute(1, 2, 0).numpy()
                vmax = 1.0
            else:
                image, target = self.get_raw_sample(idx)
                vmax = 255
            ax.imshow(image, cmap="gray", vmin=0, vmax=vmax)
            ax_px_width = ax.get_window_extent().width
            char_pixel_ratio = 7
            char_width = int(ax_px_width / char_pixel_ratio)
            title = f"{self.classes_int2str[target]}"
            wrapped_title = "\n".join(textwrap.wrap(title, width=char_width))
            ax.set_title(wrapped_title, fontsize=14)
        plt.tight_layout()

        if save_filepath is not None:
            save_filepath = Path(save_filepath)
            create_directory(save_filepath.parent, parents=True, exist_ok=True)
            fig.savefig(save_filepath, dpi=200, bbox_inches="tight")
            logger.info(f"Saved figure to '{save_filepath}'")
        if show_plot:
            plt.show()
        plt.close(fig)

        return fig


class CIFAR10Dataset(ImageDataset):
    """CIFAR-10 with a reproducible, stratified training holdout.

    Train and validation must use the same ``seed`` and ``holdout_fraction``.
    The validation split exposes the holdout with
    ``int(class_size * holdout_fraction)`` images per class.
    A zero holdout fraction keeps the full training set and leaves the holdout empty.
    The official test set is used in full, in its original order.
    """

    def __init__(
        self,
        split: DatasetSplit,
        transform: Callable | None = None,
        *,
        holdout_fraction: float = 0.0,
        seed: int = 42,
    ) -> None:
        if not 0 <= holdout_fraction < 1:
            msg = f"`holdout_fraction` must be in [0, 1), got {holdout_fraction}."
            logger.error(msg)
            raise ValueError(msg)

        super().__init__(transform=transform)

        self.split = split
        self.holdout_fraction = holdout_fraction
        self.seed = seed

        dataset_dir = DATASETS_DIRPATH / "cifar10"
        create_directory(dataset_dir, exist_ok=True)
        self.dataset: torchvision.datasets.CIFAR10 = torchvision.datasets.CIFAR10(
            root=dataset_dir,
            train=split != DatasetSplit.TEST,
            transform=None,
            download=True,
        )

        if split == DatasetSplit.TEST:
            self.indices = list(range(len(self.dataset.targets)))
        else:
            train_indices, holdout_indices = self._make_train_holdout_indices()
            self.indices = train_indices if split == DatasetSplit.TRAIN else holdout_indices

        self.name = f"{self.dataset.__class__.__name__}-{split}"
        self.initialize_classes_dicts()

        logger.info(
            f"Initialized `{self.name}` dataset with {len(self)} images "
            f"(seed={seed}, holdout_fraction={holdout_fraction})"
        )

    def _make_train_holdout_indices(self) -> tuple[list[int], list[int]]:
        if self.holdout_fraction == 0:
            return list(range(len(self.dataset))), []

        targets = torch.tensor(self.dataset.targets)
        generator = torch.Generator().manual_seed(self.seed)
        train_indices: list[int] = []
        holdout_indices: list[int] = []

        for class_id in targets.unique(sorted=True):
            class_indices = torch.where(targets == class_id)[0]
            num_holdout = int(len(class_indices) * self.holdout_fraction)
            if not 0 < num_holdout < len(class_indices):
                msg = (
                    f"`holdout_fraction={self.holdout_fraction}` must leave at least one image per class "
                    "in both train and holdout."
                )
                logger.error(msg)
                raise ValueError(msg)

            permutation = torch.randperm(len(class_indices), generator=generator)
            shuffled_indices = class_indices[permutation]
            holdout_indices.extend(shuffled_indices[:num_holdout].tolist())
            train_indices.extend(shuffled_indices[num_holdout:].tolist())

        # preserve source order, the training dataloader handles shuffling
        return sorted(train_indices), sorted(holdout_indices)

    def get_raw_image(self, index: int) -> np.ndarray:
        return self.dataset.data[self.indices[index]]

    def get_raw_target(self, index: int) -> int:
        return self.dataset.targets[self.indices[index]]

    def get_class_names(self) -> list[str]:
        return self.dataset.classes

    def get_dataset_len(self) -> int:
        return len(self.indices)
