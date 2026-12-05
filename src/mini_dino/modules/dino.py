from __future__ import annotations

import math
from typing import Any

import lightning as L
import torch
from torch import Tensor, nn

from mini_dino.config import OptimizerConfig, SchedulerConfig
from mini_dino.loggers import logger
from mini_dino.losses import DINOLoss
from mini_dino.models import DINO


class DINOLightningModule(L.LightningModule):
    def __init__(
        self,
        model: DINO,
        optimizer_config: OptimizerConfig | dict[str, Any],
        scheduler_config: SchedulerConfig | dict[str, Any],
    ) -> None:
        super().__init__()
        self.model = model
        self.optimizer_config = OptimizerConfig.model_validate(optimizer_config)
        self.scheduler_config = SchedulerConfig.model_validate(scheduler_config)

        self.loss_fn = DINOLoss(
            output_dim=model.student_head.output_dim,
        )

        self.save_hyperparameters(
            {
                "optimizer_config": self.optimizer_config.model_dump(mode="json"),
                "scheduler_config": self.scheduler_config.model_dump(mode="json"),
            }
        )

        self.base_ema_momentum: float = 0.996

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        y, z = self.model(x)
        return y, z

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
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

    def _common_step(self, batch, mode="train") -> dict[str, Tensor]:
        views, labels = batch
        global_views = views[:2]
        teacher_output = [self.model.forward_teacher(view) for view in global_views]
        student_output = [self.forward(view) for view in views]
        teacher_views = [z for _, z in teacher_output]
        student_views = [z for _, z in student_output]

        loss = self.loss_fn(
            student_views=student_views,
            teacher_views=teacher_views,
            epoch=self.current_epoch if mode == "train" else None,
            update_center=(mode == "train"),
        )
        output = {"loss": loss}

        if mode == "train":
            teacher_features = [y for y, _ in teacher_output]
            student_features = [y.detach() for y, _ in student_output]
            output.update(
                {
                    "teacher_features": torch.stack(teacher_features, dim=1),
                    "student_features": torch.stack(student_features, dim=1),
                    "labels": labels,
                }
            )

        self.log(f"{mode}_loss", loss, prog_bar=True, on_epoch=True)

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

    def get_ema_momentum(self, base_momentum: float, max_momentum: float = 1.0) -> float:
        step = self.global_step
        total_steps = self.trainer.estimated_stepping_batches

        momentum = max_momentum - (max_momentum - base_momentum) * (1 + math.cos(math.pi * step / total_steps)) / 2
        return momentum

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None) -> None:
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

        # update teacher networks after optimizer step
        momentum = self.get_ema_momentum(base_momentum=self.base_ema_momentum)
        self.model.update_teacher_momentum(momentum)

    def on_after_backward(self):
        self.model.student_head.cancel_last_layer_gradients(current_epoch=self.current_epoch)
