# B = batch size
# C = image channels
# H = image height
# W = image width
# P = patch size
# H_p = H // P (number of patches along the image height)
# W_p = W // P (number of patches along the image width)
# N = H_p * W_p (number of patches)
# L = N + 1 tokens including CLS
# E = embedding dimension

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.models.vision_transformer import VisionTransformer

from mini_dino.loggers import logger
from mini_dino.models.backbones.base import BaseBackbone


class PatchEmbedding(nn.Module):
    """Project non-overlapping image patches and prepend CLS with its own learned position."""

    def __init__(self, num_channels: int, embed_dim: int, patch_size: int, num_patches: int, dropout: float) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.projection = nn.Conv2d(num_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.pos_embedding = nn.Parameter(torch.empty(1, num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    @staticmethod
    def _interpolate_pos_encoding(pos_embedding: Tensor, H_p: int, W_p: int) -> Tensor:
        """Resize the learned patch positions to the current grid and preserve the CLS position."""
        base_size = math.isqrt(pos_embedding.shape[1] - 1)
        if (H_p, W_p) == (base_size, base_size):
            return pos_embedding

        cls_pos = pos_embedding[:, :1]  # (1, 1, E)
        patch_pos = pos_embedding[:, 1:]  # (1, base_size ** 2, E)
        _, _, E = patch_pos.shape

        patch_pos = patch_pos.reshape(1, base_size, base_size, E)
        patch_pos = patch_pos.permute(0, 3, 1, 2)  # (1, E, base_size, base_size)
        # DINO adds 0.1 to avoid rounding down the target grid size
        patch_pos = F.interpolate(
            patch_pos,
            scale_factor=((H_p + 0.1) / base_size, (W_p + 0.1) / base_size),
            mode="bicubic",
        )  # (1, E, H_p, W_p)
        patch_pos = patch_pos.flatten(2).transpose(1, 2)  # (1, E, H_p, W_p) -> (1, N, E)

        pos_embedding = torch.cat((cls_pos, patch_pos), dim=1)  # (1, L, E)
        return pos_embedding

    def forward(self, images: Tensor) -> Tensor:
        B, _, H, W = images.shape
        if H % self.patch_size != 0 or W % self.patch_size != 0:
            msg = f"Image dimensions {(H, W)} must be divisible by patch size {self.patch_size}."
            logger.error(msg)
            raise ValueError(msg)

        patches = self.projection(images)  # (B, C, H, W) -> (B, E, H_p, W_p)
        patch_tokens = patches.flatten(2).transpose(1, 2)  # (B, E, H_p, W_p) -> (B, E, N) -> (B, N, E)
        cls = self.cls_token.expand(B, -1, -1)  # (1, 1, E) -> (B, 1, E)
        tokens = torch.cat((cls, patch_tokens), dim=1)  # (B, L, E)
        # _, L, _ = tokens.shape
        # tokens = tokens + self.pos_embedding[:, :L]  # (B, L, E) + (1, L, E) -> (B, L, E)
        _, _, H_p, W_p = patches.shape
        view_pos_embedding = self._interpolate_pos_encoding(self.pos_embedding, H_p, W_p)  # (1, L, E)
        tokens = tokens + view_pos_embedding  # (B, L, E) + (1, L, E) -> (B, L, E)
        tokens = self.dropout(tokens)  # (B, L, E)
        return tokens


class MLPBlock(nn.Module):
    """Apply two feed-forward layers to each token, each followed by GELU and dropout."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.gelu1 = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, input_dim)
        self.gelu2 = nn.GELU()
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = self.fc1(tokens)  # (B, L, E) -> (B, L, hidden_dim)
        tokens = self.gelu1(tokens)  # (B, L, hidden_dim)
        tokens = self.dropout1(tokens)  # (B, L, hidden_dim)
        tokens = self.fc2(tokens)  # (B, L, hidden_dim) -> (B, L, E)
        tokens = self.gelu2(tokens)  # (B, L, E)
        tokens = self.dropout2(tokens)  # (B, L, E)
        return tokens


class EncoderBlock(nn.Module):
    """Apply pre-norm self-attention and a feed-forward network to a batch of token sequences."""

    def __init__(self, embed_dim: int, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLPBlock(input_dim=embed_dim, hidden_dim=hidden_dim, dropout=dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        normalized = self.norm1(tokens)  # (B, L, E)
        attended, _ = self.mha(normalized, normalized, normalized)  # attended (B, L, E), attention weights (B, L, L)
        tokens = tokens + self.dropout1(attended)  # (B, L, E)
        normalized = self.norm2(tokens)  # (B, L, E)
        mlp_output = self.mlp(normalized)  # (B, L, E)
        tokens = tokens + mlp_output  # (B, L, E)
        return tokens


class ViTBackbone(BaseBackbone):
    """Encode images as feature vectors using the final CLS token.

    :param embed_dim: Width of the token embeddings and output feature vectors.
    :param hidden_dim: Width of the hidden feed-forward layer in each block.
    :param num_channels: Number of input image channels.
    :param num_heads: Number of attention heads in each block.
    :param num_layers: Number of transformer blocks.
    :param patch_size: Height and width of each non-overlapping patch in pixels.
    :param num_patches: Number of patches in the square base grid of the learned positional embedding.
    :param dropout: Dropout probability for the embeddings, attention output and feed-forward layers.
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        num_channels: int,
        num_heads: int,
        num_layers: int,
        patch_size: int,
        num_patches: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.out_features = embed_dim
        self.embedding = PatchEmbedding(num_channels, embed_dim, patch_size, num_patches, dropout)
        self.encoder = nn.ModuleDict()
        for i in range(num_layers):
            self.encoder[f"block_{i}"] = EncoderBlock(
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
            )
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d | nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):
                nn.init.trunc_normal_(module.in_proj_weight, std=0.02)
                nn.init.zeros_(module.in_proj_bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, images: Tensor) -> Tensor:
        tokens = self.embedding(images)  # (B, C, H, W) -> (B, L, E)
        for block in self.encoder.values():
            tokens = block(tokens)  # (B, L, E)
        tokens = self.norm(tokens)  # (B, L, E)
        features = tokens[:, 0]  # CLS (B, E)
        return features


class ViT0_8MBackbone(ViTBackbone):
    """ViT-0.8M backbone for 32×32 RGB images with 4×4 patches."""

    def __init__(self) -> None:
        super().__init__(
            embed_dim=128,
            hidden_dim=256,
            num_channels=3,
            num_heads=4,
            num_layers=6,
            patch_size=4,
            num_patches=64,
            dropout=0.1,
        )


class ViT0_8MBackboneTorchvision(VisionTransformer, BaseBackbone):
    """Torchvision ViT-0.8M backbone for 32×32 RGB images with 4×4 patches."""

    def __init__(self) -> None:
        super().__init__(
            image_size=32,
            patch_size=4,
            num_layers=6,
            num_heads=4,
            hidden_dim=128,
            mlp_dim=256,
            dropout=0.1,
            norm_layer=nn.LayerNorm,
        )
        self.heads = nn.Identity()
        self.out_features = self.hidden_dim

    def forward(self, images: Tensor) -> Tensor:
        features = super().forward(images)  # (B, C, H, W) -> (B, E) CLS
        return features
