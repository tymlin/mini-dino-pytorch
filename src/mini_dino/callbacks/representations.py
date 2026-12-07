from pathlib import Path

import lightning as L
import numpy as np
import torch
from lightning.pytorch.trainer.states import TrainerFn
from torch.utils.data import DataLoader

from mini_dino.loggers import logger
from mini_dino.visualization import ProjectionMethod, plot_latents


class RepresentationPlotCallback(L.Callback):
    """Plot teacher CLS representations with UMAP or t-SNE after validation.

    The loader must return single images and labels with deterministic evaluation transforms, a SequentialSampler and
    drop_last=False. A fixed subset is selected before the encoder forward pass. Other images can still be loaded by
    the shared loader, but are not passed through the encoder. Lightning puts the model in eval mode during validation.
    The module must expose its encoder as ``model.teacher_encoder``. This callback supports single-device evaluation.

    :param val_dataloader: Loader providing images for visualization.
    :param class_names: Mapping from class indices to names.
    :param projection_method: Projection algorithm.
    :param every_n_epochs: Number of completed epochs between plots.
    :param num_samples: Maximum number of images selected once using the seed. None uses the entire dataset.
    :param seed: Seed used for sample selection and projection.
    """

    def __init__(
        self,
        val_dataloader: DataLoader,
        class_names: dict[int, str],
        projection_method: ProjectionMethod = ProjectionMethod.UMAP,
        every_n_epochs: int = 1,
        num_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if every_n_epochs < 1:
            msg = "Representation plotting frequency must be at least one epoch."
            logger.error(msg)
            raise ValueError(msg)

        self.val_dataloader = val_dataloader
        self.class_names = class_names
        self.projection_method = projection_method
        self.every_n_epochs = every_n_epochs
        self.seed = seed

        dataset_size = len(val_dataloader.dataset)
        sample_count = min(num_samples, dataset_size) if num_samples is not None else dataset_size
        if sample_count < 4:
            msg = "Representation plots require at least four samples."
            logger.error(msg)
            raise ValueError(msg)

        if sample_count < dataset_size:
            generator = torch.Generator().manual_seed(seed)
            self.sample_indices = sorted(torch.randperm(dataset_size, generator=generator)[:sample_count].tolist())
        else:
            self.sample_indices = list(range(dataset_size))
        self._sample_mask = torch.zeros(dataset_size, dtype=torch.bool)
        self._sample_mask[self.sample_indices] = True

    @torch.no_grad()
    def _collect_features(self, trainer: L.Trainer, pl_module: L.LightningModule) -> tuple[np.ndarray, np.ndarray]:
        features, targets = [], []
        offset = 0

        for images, labels in self.val_dataloader:
            batch_size = images.shape[0]
            mask = self._sample_mask[offset : offset + batch_size]
            offset += batch_size
            if not mask.any():
                continue

            images = images[mask].to(pl_module.device, non_blocking=True)
            images = trainer.precision_plugin.convert_input(images)
            with trainer.precision_plugin.forward_context():
                batch_features = pl_module.model.teacher_encoder(images)

            features.append(batch_features.float().cpu())
            targets.append(labels[mask].cpu())
            if offset > self.sample_indices[-1]:
                break

        features_array = torch.cat(features, dim=0).numpy()
        targets_array = torch.cat(targets, dim=0).numpy()
        return features_array, targets_array

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if trainer.state.fn != TrainerFn.FITTING or trainer.sanity_checking:
            return

        epoch = trainer.current_epoch + 1
        if epoch % self.every_n_epochs != 0:
            return

        features, labels = self._collect_features(trainer, pl_module)
        plots_dirpath = Path(trainer.default_root_dir) / "representation_plots"
        method_name = self.projection_method.value
        plot_latents(
            latents=features,
            labels=labels,
            class_names=self.class_names,
            title=f"Encoder representations - {method_name.upper()} - epoch {epoch}",
            save_filepath=plots_dirpath / f"epoch_{epoch:03d}.png",
            projection_method=self.projection_method,
            random_state=self.seed,
        )
