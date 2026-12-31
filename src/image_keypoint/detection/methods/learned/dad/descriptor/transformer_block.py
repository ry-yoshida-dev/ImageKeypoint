from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class TransformerBlock(nn.Module):
    """Self-attention and a multilayer perceptron, each with a scaled shortcut."""

    def __init__(self, dimension: int, head_count: int) -> None:
        """
        Build the layers.

        Parameters
        ----------
        dimension : int
            Channels of the tokens.
        head_count : int
            Attention heads.
        """
        super().__init__()
        self.head_count = head_count
        self.norm1 = nn.LayerNorm(dimension, eps=1e-6)
        self.attn = nn.ModuleDict(
            {"qkv": nn.Linear(dimension, 3 * dimension), "proj": nn.Linear(dimension, dimension)}
        )
        self.ls1 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(dimension))})
        self.norm2 = nn.LayerNorm(dimension, eps=1e-6)
        self.mlp = nn.ModuleDict(
            {
                "fc1": nn.Linear(dimension, 4 * dimension),
                "fc2": nn.Linear(4 * dimension, dimension),
            }
        )
        self.ls2 = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(dimension))})

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Apply the block.

        Parameters
        ----------
        tokens : torch.Tensor
            Shape ``(B, N, D)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, N, D)``.
        """
        joined: torch.Tensor = self.attn["qkv"](self.norm1(tokens))
        split = joined.reshape(*tokens.shape[:2], 3, self.head_count, -1).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(split[0], split[1], split[2])
        tokens = tokens + self.ls1["gamma"] * self.attn["proj"](attended.transpose(1, 2).flatten(2))
        hidden: torch.Tensor = self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(tokens))))
        updated: torch.Tensor = tokens + self.ls2["gamma"] * hidden
        return updated
