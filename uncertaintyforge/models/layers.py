"""
Custom layers for ProbFM architecture.

Implements adaptive patching, positional encoding, and SwiGLU activation
following state-of-the-art transformer practices.

Author: Yash Sharma (connect@yashsharma.ai)
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class AdaptivePatching(nn.Module):
    """
    Adaptive patching strategy that selects patch size based on data frequency.

    Implements the frequency-based mapping from MOIRAI for handling time series
    across diverse frequencies within a unified architecture.
    """

    FREQUENCY_PATCH_MAP = {
        "yearly": [8],
        "quarterly": [8],
        "monthly": [8, 16, 32],
        "weekly": [16, 32],
        "daily": [16, 32],
        "hourly": [32, 64],
        "minute": [32, 64, 128],
        "second": [64, 128],
        "auto": [16],  # Default fallback
    }

    def __init__(
        self,
        d_model: int,
        patch_size: int | None = None,
        frequency: str = "auto",
        stride: int | None = None,
    ):
        """
        Initialize adaptive patching layer.

        Args:
            d_model: Model dimension for patch embedding
            patch_size: Fixed patch size (overrides frequency-based selection)
            frequency: Data frequency for automatic patch size selection
            stride: Stride for patching (defaults to patch_size for non-overlapping)
        """
        super().__init__()

        if patch_size is not None:
            self.patch_size = patch_size
        else:
            patches = self.FREQUENCY_PATCH_MAP.get(frequency, [16])
            self.patch_size = patches[0]  # Use smallest for efficiency

        self.stride = stride if stride is not None else self.patch_size
        self.d_model = d_model

        # Linear projection for patch embedding
        self.projection = nn.Linear(self.patch_size, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply patching and projection to input sequence.

        Args:
            x: Input tensor of shape (batch, seq_len) or (batch, seq_len, 1)

        Returns:
            Patch embeddings of shape (batch, num_patches, d_model)
        """
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # (batch, seq_len, 1)

        batch_size, seq_len, _ = x.shape

        # Pad if necessary
        pad_len = (self.patch_size - seq_len % self.patch_size) % self.patch_size
        if pad_len > 0:
            x = F.pad(x, (0, 0, 0, pad_len), mode="constant", value=0)

        # Create patches: (batch, num_patches, patch_size)
        x = x.squeeze(-1)
        patches = x.unfold(dimension=1, size=self.patch_size, step=self.stride)

        # Project patches to d_model
        patches = self.projection(patches)
        patches = self.norm(patches)

        return patches

    def get_num_patches(self, seq_len: int) -> int:
        """Calculate number of patches for a given sequence length."""
        pad_len = (self.patch_size - seq_len % self.patch_size) % self.patch_size
        return (seq_len + pad_len - self.patch_size) // self.stride + 1


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding following Vaswani et al. (2017).

    Incorporates temporal information through sin/cos functions at different
    frequencies, enabling the model to attend to relative positions.
    """

    def __init__(
        self,
        d_model: int,
        max_len: int = 5000,
        dropout: float = 0.1,
    ):
        """
        Initialize positional encoding.

        Args:
            d_model: Model dimension
            max_len: Maximum sequence length
            dropout: Dropout probability
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)

        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class SwiGLU(nn.Module):
    """
    SwiGLU activation function from Shazeer (2020).

    Combines Swish activation with gated linear units for improved
    transformer feed-forward performance.
    """

    def __init__(self, in_features: int, hidden_features: int | None = None):
        """
        Initialize SwiGLU layer.

        Args:
            in_features: Input dimension
            hidden_features: Hidden dimension (defaults to 4 * in_features)
        """
        super().__init__()
        hidden_features = hidden_features or 4 * in_features

        # Gate and value projections
        self.w1 = nn.Linear(in_features, hidden_features, bias=False)
        self.w2 = nn.Linear(in_features, hidden_features, bias=False)
        self.w3 = nn.Linear(hidden_features, in_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU activation."""
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class TransformerBlock(nn.Module):
    """
    Standard transformer block with multi-head attention and SwiGLU FFN.

    Follows the pre-norm architecture for improved training stability.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
    ):
        """
        Initialize transformer block.

        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
            d_ff: Feed-forward dimension (defaults to 4 * d_model)
            dropout: Dropout probability
            attention_dropout: Attention dropout probability
        """
        super().__init__()

        d_ff = d_ff or 4 * d_model

        # Pre-norm layers
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Multi-head attention
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=attention_dropout,
            batch_first=True,
        )

        # Feed-forward with SwiGLU
        self.ffn = SwiGLU(d_model, d_ff)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass through transformer block.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            attn_mask: Optional attention mask

        Returns:
            Output tensor of same shape
        """
        # Self-attention with residual
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=attn_mask)
        x = x + self.dropout(attn_out)

        # Feed-forward with residual
        x = x + self.dropout(self.ffn(self.norm2(x)))

        return x
