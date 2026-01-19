"""
ProbFM: Probabilistic Foundation Model for Time Series Forecasting.

A transformer-based architecture integrating Deep Evidential Regression (DER)
for principled uncertainty quantification with explicit epistemic-aleatoric
decomposition.

Author: Yash Sharma (connect@yashsharma.ai)
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from uncertaintyforge.models.layers import (
    AdaptivePatching,
    PositionalEncoding,
    TransformerBlock,
)
from uncertaintyforge.models.der_head import DERHead, NIGOutput


class ProbFM(nn.Module):
    """
    Probabilistic Foundation Model for time series forecasting.

    Combines transformer architecture with Deep Evidential Regression
    for single-pass uncertainty quantification. Key features:

    1. Adaptive patching for multi-frequency time series
    2. Transformer backbone for sequence modeling
    3. DER head for explicit epistemic-aleatoric decomposition
    4. Single forward pass for complete uncertainty quantification

    Architecture Flow:
        Input -> Adaptive Patching -> Positional Encoding ->
        Transformer Blocks -> Pooling -> DER Head ->
        (mu, lambda, alpha, beta) + Derived Uncertainties
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int | None = None,
        patch_size: int | None = None,
        frequency: str = "auto",
        max_seq_len: int = 512,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        pooling: Literal["mean", "last", "first"] = "last",
        bounded_output: bool = True,
        output_bound: float = 3.0,
    ):
        """
        Initialize ProbFM model.

        Args:
            d_model: Model dimension (embedding size)
            n_heads: Number of attention heads
            n_layers: Number of transformer layers
            d_ff: Feed-forward dimension (defaults to 4 * d_model)
            patch_size: Patch size for input processing (None for adaptive)
            frequency: Data frequency for adaptive patching
            max_seq_len: Maximum sequence length for positional encoding
            dropout: Dropout probability
            attention_dropout: Attention dropout probability
            pooling: Pooling strategy for sequence representation
            bounded_output: Whether to bound mean predictions
            output_bound: Bound for mean prediction in standardized units
        """
        super().__init__()

        self.d_model = d_model
        self.pooling = pooling

        # Input processing
        self.patching = AdaptivePatching(
            d_model=d_model,
            patch_size=patch_size,
            frequency=frequency,
        )

        self.pos_encoding = PositionalEncoding(
            d_model=d_model,
            max_len=max_seq_len,
            dropout=dropout,
        )

        # Transformer backbone
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                attention_dropout=attention_dropout,
            )
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        # DER head for uncertainty estimation
        self.der_head = DERHead(
            input_dim=d_model,
            bounded_output=bounded_output,
            output_bound=output_bound,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> NIGOutput:
        """
        Forward pass for probabilistic forecasting.

        Args:
            x: Input tensor of shape (batch, seq_len) or (batch, seq_len, 1)
            return_attention: Whether to return attention weights (not implemented)

        Returns:
            NIGOutput containing:
                - mu: Point prediction (mean)
                - lambda_, alpha, beta: NIG distribution parameters
                - aleatoric: Aleatoric (data) uncertainty
                - epistemic: Epistemic (model) uncertainty
                - total_variance: Total predictive variance
        """
        # Input processing: (batch, seq_len) -> (batch, num_patches, d_model)
        x = self.patching(x)
        x = self.pos_encoding(x)

        # Transformer encoding
        for block in self.transformer_blocks:
            x = block(x)

        x = self.final_norm(x)

        # Pooling to get sequence representation
        if self.pooling == "mean":
            x = x.mean(dim=1)
        elif self.pooling == "last":
            x = x[:, -1, :]
        elif self.pooling == "first":
            x = x[:, 0, :]
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        # DER head for uncertainty estimation
        return self.der_head(x)

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        confidence: float = 0.95,
    ) -> dict:
        """
        Make predictions with full uncertainty quantification.

        Args:
            x: Input tensor
            confidence: Confidence level for prediction intervals

        Returns:
            Dictionary containing:
                - prediction: Point prediction
                - aleatoric_uncertainty: Data uncertainty
                - epistemic_uncertainty: Model uncertainty
                - total_uncertainty: Combined uncertainty
                - ci_lower: Lower confidence bound
                - ci_upper: Upper confidence bound
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            ci_lower, ci_upper = output.get_confidence_interval(confidence)

        return {
            "prediction": output.mu,
            "aleatoric_uncertainty": output.aleatoric,
            "epistemic_uncertainty": output.epistemic,
            "total_uncertainty": torch.sqrt(output.total_variance),
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
        }

    @property
    def num_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ProbFMSmall(ProbFM):
    """Small ProbFM variant for quick experiments."""

    def __init__(self, **kwargs):
        defaults = dict(
            d_model=32,
            n_heads=2,
            n_layers=1,
            dropout=0.1,
        )
        defaults.update(kwargs)
        super().__init__(**defaults)


class ProbFMBase(ProbFM):
    """Base ProbFM variant for standard use cases."""

    def __init__(self, **kwargs):
        defaults = dict(
            d_model=64,
            n_heads=4,
            n_layers=2,
            dropout=0.1,
        )
        defaults.update(kwargs)
        super().__init__(**defaults)


class ProbFMLarge(ProbFM):
    """Large ProbFM variant for complex forecasting tasks."""

    def __init__(self, **kwargs):
        defaults = dict(
            d_model=128,
            n_heads=8,
            n_layers=4,
            dropout=0.1,
        )
        defaults.update(kwargs)
        super().__init__(**defaults)
