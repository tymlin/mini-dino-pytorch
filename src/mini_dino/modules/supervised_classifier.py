from __future__ import annotations

from typing import Any, Self

import lightning as L
import torch
from torch import Tensor, nn
from torchmetrics.functional.classification import multiclass_accuracy

from mini_dino.config import OptimizerConfig, SchedulerConfig
from mini_dino.models import ViTCIFAR
from mini_dino.utils.torch_utils import get_cosine_value, get_optimizer_param_groups, set_weight_decay


class SupervisedClassifierLightningModule(L.LightningModule):
    def __init__(
        self,
        model: ViTCIFAR,
        optimizer_config: OptimizerConfig | dict[str, Any],
        scheduler_config: SchedulerConfig | dict[str, Any],
    ) -> None:
        super().__init__()
        self.model = model
        self.optimizer_config = OptimizerConfig.model_validate(optimizer_config)
        self.scheduler_config = SchedulerConfig.model_validate(scheduler_config)

        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

        self.save_hyperparameters(
            {
                "optimizer_config": self.optimizer_config.model_dump(mode="json"),
                "scheduler_config": self.scheduler_config.model_dump(mode="json"),
            }
        )

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def forward(self, x: Tensor) -> Tensor:
        output = self.model(x)
        return output

    def configure_optimizers(self):
        param_groups = get_optimizer_param_groups(
            self.model,
            exclude_bias_and_norm_from_weight_decay=self.optimizer_config.exclude_bias_and_norm_from_weight_decay,
        )
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.optimizer_config.lr,
            weight_decay=self.optimizer_config.weight_decay,
        )
        config: dict[str, Any] = {"optimizer": optimizer}
        if not self.scheduler_config.enabled:
            return config

        total_steps = self.trainer.estimated_stepping_batches
        pct_start = 0.05
        if pct_start * total_steps == 1:
            pct_start = 2 / total_steps

        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.optimizer_config.lr,
            total_steps=total_steps,
            pct_start=pct_start,
            anneal_strategy="cos",
            cycle_momentum=False,
            final_div_factor=2,
        )

        config.update(
            {
                "lr_scheduler": {
                    "scheduler": lr_scheduler,
                    "interval": "step",
                },
            }
        )
        return config

    def get_weight_decay(self) -> float | None:
        end_wd = self.optimizer_config.scheduled_weight_decay_end
        if end_wd is None:
            return None
        start_wd = self.optimizer_config.weight_decay
        progress = self.global_step / self.trainer.estimated_stepping_batches
        weight_decay = get_cosine_value(start_value=start_wd, end_value=end_wd, progress=progress)
        return weight_decay

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None) -> None:
        weight_decay = self.get_weight_decay()
        if weight_decay is not None:
            set_weight_decay(
                optimizer,
                weight_decay,
                exclude_bias_and_norm_from_weight_decay=self.optimizer_config.exclude_bias_and_norm_from_weight_decay,
            )

        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

    def _common_step(self, batch, mode="train"):
        imgs, labels = batch
        preds = self.forward(imgs)
        loss = self.loss_fn(preds, labels)

        metric_labels = labels.argmax(dim=1) if labels.ndim == 2 else labels
        accuracy = multiclass_accuracy(
            preds,
            metric_labels,
            num_classes=self.model.num_classes,
            average="micro",
        )

        self.log(f"{mode}_loss", loss, prog_bar=True, on_epoch=True)
        self.log(f"{mode}_acc", accuracy, prog_bar=True, on_epoch=True)
        output = {
            "loss": loss,
            "accuracy": accuracy,
        }
        return output

    def training_step(self, batch, batch_idx) -> dict[str, Tensor]:
        output = self._common_step(batch, mode="train")
        return output

    def validation_step(self, batch, batch_idx) -> dict[str, Tensor]:
        output = self._common_step(batch, mode="val")
        return output

    def test_step(self, batch, batch_idx) -> dict[str, Tensor]:
        output = self._common_step(batch, mode="test")
        return output


class SupervisedClassifierFineTuningLightningModule(SupervisedClassifierLightningModule):
    """Train a linear head on a frozen ViT backbone or fine-tune the entire classifier.

    :param model: Classifier initialized with the pretrained DINO teacher encoder.
    :param optimizer_config: Optimizer settings for the classifier.
    :param scheduler_config: Scheduler settings for the classifier.
    :param freeze_backbone: Whether to keep the backbone frozen and in evaluation mode.
    :param backbone_lr: Optional backbone learning rate for full fine-tuning.
    """

    def __init__(
        self,
        model: ViTCIFAR,
        optimizer_config: OptimizerConfig | dict[str, Any],
        scheduler_config: SchedulerConfig | dict[str, Any],
        freeze_backbone: bool = True,
        backbone_lr: float | None = None,
    ) -> None:
        super().__init__(model, optimizer_config, scheduler_config)

        self.freeze_backbone = freeze_backbone
        self.backbone_lr = backbone_lr

        # override the supervised loss to disable label smoothing for fine-tuning and linear probing
        self.loss_fn = nn.CrossEntropyLoss()

        self.model.backbone.requires_grad_(not self.freeze_backbone)
        self.train(self.training)

        self.save_hyperparameters({"freeze_backbone": self.freeze_backbone, "backbone_lr": self.backbone_lr})

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        if self.freeze_backbone:
            self.model.backbone.eval()
        return self

    def on_train_start(self) -> None:
        # Restore the backbone mode after model summary callbacks
        self.train()

    def forward(self, x: Tensor) -> Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.model.backbone(x)
        else:
            features = self.model.backbone(x)
        output = self.model.head(features)
        return output

    def _get_finetuning_param_groups(self) -> list[dict[str, Any]]:
        exclude_bias_and_norm = self.optimizer_config.exclude_bias_and_norm_from_weight_decay
        if self.freeze_backbone or self.backbone_lr is None:
            model = self.model.head if self.freeze_backbone else self.model
            param_groups = get_optimizer_param_groups(
                model,
                exclude_bias_and_norm_from_weight_decay=exclude_bias_and_norm,
            )
            return param_groups

        backbone_groups = get_optimizer_param_groups(
            self.model.backbone,
            exclude_bias_and_norm_from_weight_decay=exclude_bias_and_norm,
            lr=self.backbone_lr,
            name="backbone",
        )
        head_groups = get_optimizer_param_groups(
            self.model.head,
            exclude_bias_and_norm_from_weight_decay=exclude_bias_and_norm,
            name="head",
        )
        param_groups = backbone_groups + head_groups
        return param_groups

    def configure_optimizers(self):
        param_groups = self._get_finetuning_param_groups()
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.optimizer_config.lr,
            weight_decay=self.optimizer_config.weight_decay,
        )
        config: dict[str, Any] = {"optimizer": optimizer}
        if not self.scheduler_config.enabled:
            return config

        total_steps = self.trainer.estimated_stepping_batches
        pct_start = 0.05
        if pct_start * total_steps == 1:
            pct_start = 2 / total_steps

        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[group["lr"] for group in optimizer.param_groups],
            total_steps=total_steps,
            pct_start=pct_start,
            anneal_strategy="cos",
            cycle_momentum=False,
            final_div_factor=2,
        )

        config.update(
            {
                "lr_scheduler": {
                    "scheduler": lr_scheduler,
                    "interval": "step",
                },
            }
        )
        return config
