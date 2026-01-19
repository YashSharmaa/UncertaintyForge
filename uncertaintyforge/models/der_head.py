"""
Deep Evidential Regression (DER) Head for uncertainty quantification.

Implements Normal-Inverse-Gamma (NIG) parametrization for explicit
epistemic-aleatoric uncertainty decomposition.

Author: Yash Sharma (connect@yashsharma.ai)

References:
- Amini et al. (2020) "Deep Evidential Regression"
- Sensoy et al. (2018) "Evidential Deep Learning to Quantify Classification Uncertainty"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats


@dataclass
class NIGOutput:
    """
    Output container for Normal-Inverse-Gamma parameters and derived quantities.

    Attributes:
        mu: Predicted mean (location parameter)
        lambda_: Precision parameter for mean uncertainty
        alpha: Shape parameter for variance distribution
        beta: Scale parameter for variance distribution
        aleatoric: Aleatoric (data) uncertainty
        epistemic: Epistemic (model) uncertainty
        total_variance: Total predictive variance
    """
    mu: torch.Tensor
    lambda_: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    aleatoric: torch.Tensor
    epistemic: torch.Tensor
    total_variance: torch.Tensor

    def get_confidence_interval(
        self,
        confidence: float = 0.95,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute confidence intervals using Student-t distribution.

        Under the NIG prior, the predictive distribution is Student-t with
        2*alpha degrees of freedom.

        Args:
            confidence: Confidence level (default 0.95 for 95% CI)

        Returns:
            Tuple of (lower_bound, upper_bound) tensors
        """
        # Degrees of freedom for Student-t
        df = 2 * self.alpha

        # Scale factor for prediction interval
        scale = torch.sqrt(self.beta * (self.lambda_ + 1) / (self.alpha * self.lambda_))

        # Critical value from Student-t distribution
        alpha_level = (1 - confidence) / 2
        # Use scipy for accurate critical values, then convert to tensor
        df_numpy = df.detach().cpu().numpy()
        t_crit = torch.tensor(
            stats.t.ppf(1 - alpha_level, df_numpy),
            device=self.mu.device,
            dtype=self.mu.dtype,
        )

        margin = t_crit * scale

        return self.mu - margin, self.mu + margin


class DERHead(nn.Module):
    """
    Deep Evidential Regression head for probabilistic forecasting.

    Maps transformer outputs to Normal-Inverse-Gamma (NIG) distribution
    parameters, enabling explicit epistemic-aleatoric uncertainty decomposition
    in a single forward pass.

    The NIG distribution factorizes as:
        p(mu | sigma^2) = N(mu, sigma^2 / lambda)
        p(sigma^2) = Inverse-Gamma(alpha, beta)

    This enables:
        - Aleatoric uncertainty: E[sigma^2] = beta / (alpha - 1)
        - Epistemic uncertainty: Var[mu] = beta / ((alpha - 1) * lambda)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int | None = None,
        eps: float = 1e-6,
        bounded_output: bool = True,
        output_bound: float = 3.0,
    ):
        """
        Initialize DER head.

        Args:
            input_dim: Dimension of input features
            hidden_dim: Optional hidden layer dimension
            eps: Small constant for numerical stability
            bounded_output: Whether to bound the mean prediction
            output_bound: Bound for mean prediction (in standardized units)
        """
        super().__init__()

        self.eps = eps
        self.bounded_output = bounded_output
        self.output_bound = output_bound

        hidden_dim = hidden_dim or input_dim

        # Optional hidden layer for more expressive mapping
        self.hidden = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        ) if hidden_dim != input_dim else nn.Identity()

        # Separate heads for each NIG parameter
        self.mu_head = nn.Linear(hidden_dim, 1)
        self.lambda_head = nn.Linear(hidden_dim, 1)
        self.alpha_head = nn.Linear(hidden_dim, 1)
        self.beta_head = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with small values for stable training."""
        for module in [self.mu_head, self.lambda_head, self.alpha_head, self.beta_head]:
            nn.init.xavier_uniform_(module.weight, gain=0.1)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> NIGOutput:
        """
        Forward pass computing NIG parameters.

        Args:
            x: Input tensor of shape (batch, input_dim)

        Returns:
            NIGOutput containing all parameters and derived uncertainties
        """
        h = self.hidden(x)

        # Compute raw outputs
        mu_raw = self.mu_head(h).squeeze(-1)
        lambda_raw = self.lambda_head(h).squeeze(-1)
        alpha_raw = self.alpha_head(h).squeeze(-1)
        beta_raw = self.beta_head(h).squeeze(-1)

        # Apply constraints to ensure valid NIG parameters
        # mu: optionally bounded using tanh
        if self.bounded_output:
            mu = self.output_bound * torch.tanh(mu_raw)
        else:
            mu = mu_raw

        # lambda > 0: precision parameter
        lambda_ = F.softplus(lambda_raw) + self.eps

        # alpha > 1: required for valid inverse-gamma
        alpha = F.softplus(alpha_raw) + 1.0 + self.eps

        # beta > 0: scale parameter
        beta = F.softplus(beta_raw) + self.eps

        # Compute derived uncertainties
        # Aleatoric: E[sigma^2] = beta / (alpha - 1)
        aleatoric = beta / (alpha - 1.0)

        # Epistemic: Var[mu] = beta / ((alpha - 1) * lambda)
        epistemic = beta / ((alpha - 1.0) * lambda_)

        # Total variance: Var[y] = beta / (alpha - 1) * (1 + 1/lambda)
        total_variance = aleatoric * (1.0 + 1.0 / lambda_)

        return NIGOutput(
            mu=mu,
            lambda_=lambda_,
            alpha=alpha,
            beta=beta,
            aleatoric=aleatoric,
            epistemic=epistemic,
            total_variance=total_variance,
        )

    def get_evidence(self, nig_output: NIGOutput) -> torch.Tensor:
        """
        Compute total evidence (certainty) from NIG parameters.

        Higher evidence indicates more confident predictions.
        Evidence = 2 * alpha + lambda

        Args:
            nig_output: Output from forward pass

        Returns:
            Evidence tensor
        """
        return 2 * nig_output.alpha + nig_output.lambda_


class LSTMDERHead(nn.Module):
    """
    LSTM-based model with DER head for controlled experiments.

    This architecture is used for fair comparison across different
    uncertainty quantification methods by keeping the base architecture
    consistent.
    """

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.1,
        **der_kwargs,
    ):
        """
        Initialize LSTM + DER model.

        Args:
            input_dim: Input feature dimension
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            **der_kwargs: Additional arguments for DERHead
        """
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )

        self.der_head = DERHead(input_dim=hidden_dim, **der_kwargs)

    def forward(self, x: torch.Tensor) -> NIGOutput:
        """
        Forward pass through LSTM and DER head.

        Args:
            x: Input tensor of shape (batch, seq_len) or (batch, seq_len, input_dim)

        Returns:
            NIGOutput with uncertainty decomposition
        """
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        # LSTM encoding
        lstm_out, (h_n, _) = self.lstm(x)

        # Use final hidden state
        final_hidden = h_n[-1]  # (batch, hidden_dim)

        return self.der_head(final_hidden)
