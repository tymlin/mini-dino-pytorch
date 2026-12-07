import torch
import torch.nn.functional as F
from torch import Tensor

from mini_dino.loggers import logger


@torch.no_grad()
def knn_predict(
    features: Tensor,
    feature_bank: Tensor,
    bank_labels: Tensor,
    num_classes: int,
    k: int = 200,
    temperature: float = 0.1,
) -> Tensor:
    """Predict class rankings using cosine similarity and weighted k-nearest neighbors.

    Query features must be L2-normalized along their rows, and bank features along their columns. Normalization is
    performed before calling this function so the bank can be reused across query batches. All inputs must be on the
    same device, with matching dtypes for features and feature_bank.

    :param features: Query representations of shape (batch_size, feature_dim).
    :param feature_bank: Bank representations of shape (feature_dim, bank_size).
    :param bank_labels: Class indices of shape (bank_size,), with dtype torch.long and values in [0, num_classes).
    :param num_classes: Number of classes.
    :param k: Number of nearest neighbors used for voting.
    :param temperature: Positive temperature controlling neighbor weights, independent of the SSL loss temperature.
    :return: Class indices of shape (batch_size, num_classes), sorted by descending weighted vote.
        The first column contains the top-1 predictions. These are class indices, not probabilities.

    References:
        Lightly: https://github.com/lightly-ai/lightly/blob/master/lightly/utils/benchmarking/knn.py
        MoCo: https://github.com/facebookresearch/moco/blob/colab-notebook/colab/moco_cifar10_demo.ipynb

    """
    if temperature <= 0:
        msg = "Temperature must be positive."
        logger.error(msg)
        raise ValueError(msg)
    if not 1 <= k <= feature_bank.shape[1]:
        msg = f"k must be between 1 and the number of bank features ({feature_bank.shape[1]}); got {k}."
        logger.error(msg)
        raise ValueError(msg)

    similarities = features @ feature_bank  # [B, N]
    neighbor_similarities, neighbor_indices = similarities.topk(k=k, dim=1)  # [B, K]
    neighbor_labels = bank_labels[neighbor_indices]

    if neighbor_similarities.dtype in (torch.float16, torch.bfloat16):
        neighbor_similarities = neighbor_similarities.float()
    scaled_similarities = neighbor_similarities / temperature
    # Subtracting a per-query constant avoids overflow without changing the class ranking
    weights = (scaled_similarities - scaled_similarities.max(dim=1, keepdim=True).values).exp()

    class_votes = F.one_hot(neighbor_labels, num_classes=num_classes).to(weights.dtype)  # [B, K, C]
    class_scores = (class_votes * weights.unsqueeze(-1)).sum(dim=1)  # [B, C]
    predictions = class_scores.argsort(dim=1, descending=True)
    return predictions
