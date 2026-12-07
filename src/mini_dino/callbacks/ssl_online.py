from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.functional.classification import multiclass_accuracy

from mini_dino.models.heads import SimpleLinearHead


class SSLOnlineEvaluator(L.Callback):
    """Train an online linear head on detached encoder representations.

    The training step returns teacher CLS features (B, 2, E) from both global views and one label per image.
    Validation uses single images from a separate loader with evaluation transforms. The head and its Adam optimizer
    belong to the callback and use float32. This callback supports single-device evaluation.

    :param val_dataloader: Loader for measuring classification loss and accuracy.
    :param num_classes: Number of classification classes.
    :param lr: Learning rate for the online head.
    :param weight_decay: Weight decay for the online head.

    References:
        Detached features: https://github.com/lightly-ai/lightly/blob/master/benchmarks/imagenet/resnet50/simclr.py
        Callback and optimizer:
            https://github.com/Lightning-Universe/lightning-bolts/blob/master/src/pl_bolts/callbacks/ssl_online.py

    """

    def __init__(
        self,
        val_dataloader: DataLoader,
        num_classes: int,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__()
        self.val_dataloader = val_dataloader
        self.num_classes = num_classes
        self.lr = lr
        self.weight_decay = weight_decay
        self.head: SimpleLinearHead | None = None
        self.optimizer: torch.optim.Adam | None = None
        self.val_accuracy_metric = MulticlassAccuracy(num_classes=num_classes, average="micro")
        self._recovered_state: dict[str, Any] | None = None

    @torch.inference_mode(False)
    def _initialize_evaluator(self, pl_module: L.LightningModule) -> None:
        # Parameters must remain trainable if initialization happens during standalone validation
        if self.head is None:
            self.head = SimpleLinearHead(
                input_dim=pl_module.model.teacher_encoder.out_features,
                output_dim=self.num_classes,
            ).to(device=pl_module.device, dtype=torch.float32)
            self.optimizer = torch.optim.Adam(
                self.head.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
            )

        if self._recovered_state is not None:
            self.head.load_state_dict(self._recovered_state["head_state_dict"])
            self.optimizer.load_state_dict(self._recovered_state["optimizer_state_dict"])
            self._recovered_state = None

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._initialize_evaluator(pl_module)

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: dict[str, Tensor],
        batch: Any,
        batch_idx: int,
    ) -> None:
        self.head.train()
        teacher_features = outputs["teacher_features"].detach()
        features = teacher_features.flatten(0, 1).float()  # (B, 2, E) -> (2 * B, E)
        labels = outputs["labels"].repeat_interleave(teacher_features.shape[1])  # (B,) -> (2 * B,)

        self.optimizer.zero_grad(set_to_none=True)
        logits = self.head(features)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        self.optimizer.step()

        accuracy = multiclass_accuracy(
            logits.detach(),
            labels,
            num_classes=self.num_classes,
            average="micro",
        )
        pl_module.log(
            "train_online_loss", loss.detach(), on_step=False, on_epoch=True, prog_bar=True, batch_size=labels.shape[0]
        )
        pl_module.log(
            "train_online_acc", accuracy, on_step=False, on_epoch=True, prog_bar=True, batch_size=labels.shape[0]
        )

    @torch.no_grad()
    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if trainer.sanity_checking:
            return

        self._initialize_evaluator(pl_module)
        self.head.eval()
        self.val_accuracy_metric.to(pl_module.device)
        self.val_accuracy_metric.reset()
        total_loss = torch.zeros((), dtype=torch.float32, device=pl_module.device)
        total_samples = 0

        for images, labels in self.val_dataloader:
            images = images.to(pl_module.device, non_blocking=True)
            labels = labels.to(pl_module.device, non_blocking=True)
            images = trainer.precision_plugin.convert_input(images)
            with trainer.precision_plugin.forward_context():
                features = pl_module.model.teacher_encoder(images)

            logits = self.head(features.float())
            total_loss += F.cross_entropy(logits, labels, reduction="sum")
            self.val_accuracy_metric.update(logits, labels)
            total_samples += labels.shape[0]

        accuracy = self.val_accuracy_metric.compute()
        pl_module.log(
            "val_online_loss",
            total_loss / total_samples,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=total_samples,
        )
        pl_module.log(
            "val_online_acc",
            accuracy,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=total_samples,
        )

    def state_dict(self) -> dict[str, Any]:
        if self.head is None:
            return self._recovered_state or {}
        state_dict = {
            "head_state_dict": self.head.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        return state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._recovered_state = state_dict or None
