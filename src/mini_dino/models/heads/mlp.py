import math

from torch import Tensor, nn

from mini_dino.models.heads.base import BaseHead


class SimpleLinearHead(BaseHead):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__(input_dim, output_dim)
        self.fc1 = nn.Linear(input_dim, output_dim, bias=True)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)  # (B, input_dim) -> (B, output_dim)
        return x


class SimpleLinearHeadTorchvision(BaseHead):
    """Apply the zero-initialized linear classifier used by torchvision ViT."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__(input_dim, output_dim)
        self.head = nn.Linear(input_dim, output_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.head(x)  # (B, input_dim) -> (B, output_dim)
        return x


class MLPHeadTorchvision(BaseHead):
    """Apply the torchvision ViT classifier with a tanh-activated representation layer."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__(input_dim, output_dim)
        self.hidden_dim = hidden_dim

        self.pre_logits = nn.Linear(input_dim, hidden_dim)
        self.act = nn.Tanh()
        self.head = nn.Linear(hidden_dim, output_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        fan_in = self.pre_logits.in_features
        nn.init.trunc_normal_(self.pre_logits.weight, std=math.sqrt(1 / fan_in))
        nn.init.zeros_(self.pre_logits.bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.pre_logits(x)  # (B, input_dim) -> (B, hidden_dim)
        x = self.act(x)  # (B, hidden_dim)
        x = self.head(x)  # (B, hidden_dim) -> (B, output_dim)
        return x
