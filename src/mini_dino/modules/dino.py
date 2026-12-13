from __future__ import annotations

from typing import Any

import lightning as L
import torch
from torch import Tensor

from mini_dino.config import OptimizerConfig, SchedulerConfig
from mini_dino.losses import DINOLoss
from mini_dino.models import DINO
from mini_dino.utils.torch_utils import get_cosine_value, get_optimizer_param_groups, set_weight_decay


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
        progress = self.global_step / self.trainer.estimated_stepping_batches
        momentum = get_cosine_value(start_value=base_momentum, end_value=max_momentum, progress=progress)
        return momentum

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

        # update teacher networks after optimizer step
        momentum = self.get_ema_momentum(base_momentum=self.base_ema_momentum)
        self.model.update_teacher_momentum(momentum)

    def on_after_backward(self):
        self.model.student_head.cancel_last_layer_gradients(current_epoch=self.current_epoch)
