import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.parametrizations import weight_norm

from mini_dino.models.heads.base import BaseHead


class DINOProjectionHead(BaseHead):
    """Project backbone features to DINO logits for CIFAR-10.

    :param input_dim: Number of features returned by the backbone.
    :param hidden_dim: Width of the two hidden layers.
    :param bottleneck_dim: Number of features normalized to unit length before the output layer.
    :param output_dim: Number of output logits per view.
    :param freeze_last_layer: Number of initial epochs to freeze the output layer. Set to -1 to disable freezing.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        bottleneck_dim: int = 256,
        output_dim: int = 1024,
        freeze_last_layer: int = -1,
    ) -> None:
        super().__init__(input_dim, output_dim)
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.freeze_last_layer = freeze_last_layer

        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=True)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.fc3 = nn.Linear(hidden_dim, bottleneck_dim, bias=True)
        self._init_mlp_weights()

        self.last_layer = nn.Linear(bottleneck_dim, output_dim, bias=False)
        weight_norm(self.last_layer)
        self._init_last_layer_scale()

    def _init_mlp_weights(self) -> None:
        for layer in (self.fc1, self.fc2, self.fc3):
            nn.init.trunc_normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def _init_last_layer_scale(self) -> None:
        weight_g = self.last_layer.parametrizations.weight.original0
        nn.init.ones_(weight_g)
        weight_g.requires_grad_(False)

    def cancel_last_layer_gradients(self, current_epoch: int) -> None:
        """Clear output layer gradients after backward during the initial freeze period.

        :param current_epoch: Zero-based training epoch.
        """
        if current_epoch < self.freeze_last_layer:
            for param in self.last_layer.parameters():
                param.grad = None

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.fc2(x)
        x = self.gelu(x)
        x = self.fc3(x)
        x = F.normalize(x, p=2, dim=-1)
        x = self.last_layer(x)
        return x
