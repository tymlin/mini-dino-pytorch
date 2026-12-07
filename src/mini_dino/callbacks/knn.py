import lightning as L
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy

from mini_dino.evaluation import knn_predict


class KNNOnlineEvaluator(L.Callback):
    """Evaluate teacher CLS representations with weighted kNN after each validation epoch.

    Both loaders must return single images and labels, using deterministic evaluation transforms. The bank loader should
    cover the SSL training subset, and the query loader should cover the evaluation split, both with drop_last=False.
    The Lightning module must expose its encoder as ``model.teacher_encoder``.

    Lightning puts the model in eval mode during validation. The bank is rebuilt from the current encoder without
    gradients, and features are L2-normalized in float32. This callback supports single-device evaluation.

    References:
        Callback lifecycle:
            https://github.com/Lightning-Universe/lightning-bolts/blob/master/src/pl_bolts/callbacks/knn_online.py
        Bank and query evaluation: https://github.com/leftthomas/SimCLR/blob/master/main.py

    """

    def __init__(
        self,
        bank_dataloader: DataLoader,
        query_dataloader: DataLoader,
        num_classes: int,
        k: int = 200,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.bank_dataloader = bank_dataloader
        self.query_dataloader = query_dataloader
        self.num_classes = num_classes
        self.k = k
        self.temperature = temperature
        self.accuracy_metric = MulticlassAccuracy(num_classes=num_classes, average="micro")

    def _extract_features(self, trainer: L.Trainer, pl_module: L.LightningModule, images: Tensor) -> Tensor:
        images = images.to(pl_module.device, non_blocking=True)
        images = trainer.precision_plugin.convert_input(images)
        with trainer.precision_plugin.forward_context():
            features = pl_module.model.teacher_encoder(images)
        features = F.normalize(features.float(), dim=1)
        return features

    @torch.no_grad()
    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if trainer.sanity_checking:
            return

        self.accuracy_metric.to(pl_module.device)
        self.accuracy_metric.reset()
        feature_bank, bank_labels = [], []
        for images, labels in self.bank_dataloader:
            feature_bank.append(self._extract_features(trainer, pl_module, images))
            # Labels must follow the loader order, including any dataset subset
            bank_labels.append(labels.to(pl_module.device, non_blocking=True))

        feature_bank = torch.cat(feature_bank, dim=0).T.contiguous()  # [D, N]
        bank_labels = torch.cat(bank_labels, dim=0)  # [N]

        for images, labels in self.query_dataloader:
            features = self._extract_features(trainer, pl_module, images)
            labels = labels.to(pl_module.device, non_blocking=True)
            predictions = knn_predict(
                features=features,
                feature_bank=feature_bank,
                bank_labels=bank_labels,
                num_classes=self.num_classes,
                k=self.k,
                temperature=self.temperature,
            )
            self.accuracy_metric.update(predictions[:, 0], labels)

        accuracy = self.accuracy_metric.compute()
        pl_module.log("val_knn_acc", accuracy, on_step=False, on_epoch=True, prog_bar=True)
