from torch import Tensor, nn


class SimpleLinearHead(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, num_classes, bias=True)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)  # (B, input_dim) -> (B, num_classes)
        return x
