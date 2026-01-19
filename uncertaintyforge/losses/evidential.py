"""
Evidential loss functions for Deep Evidential Regression.

Implements the NIG-based loss from Amini et al. (2020) with
integrated coverage optimization for prediction interval reliability.

Author: Yash Sharma (connect@yashsharma.ai)

References:
- Amini et al. (2020) "Deep Evidential Regression"
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from uncertaintyforge.models.der_head import NIGOutput


def nig_nll(
    y: torch.Tensor,
    mu: torch.Tensor,
    lambda_: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    reduce: bool = True,
) -> torch.Tensor:
    """
    Compute Negative Log-Likelihood for Normal-Inverse-Gamma distribution.

    The NLL encourages the model to place evidence proportional to
    prediction accuracy.

    L_NLL = 0.5 * log(pi/lambda) - alpha * log(Omega)
            + (alpha + 0.5) * log((y - mu)^2 * lambda + Omega)
            + log(Gamma(alpha) / Gamma(alpha + 0.5))

    where Omega = 2 * beta * (1 + lambda)

    Args:
        y: Ground truth targets
        mu: Predicted mean
        lambda_: Precision parameter
        alpha: Shape parameter
        beta: Scale parameter
        reduce: Whether to reduce to scalar loss

    Returns:
        NIG negative log-likelihood loss
    """
    # Compute Omega term
    omega = 2 * beta * (1 + lambda_)

    # Compute each term of the NLL
    term1 = 0.5 * torch.log(math.pi / lambda_)
    term2 = -alpha * torch.log(omega)

    # Error term
    error_sq = (y - mu) ** 2
    term3 = (alpha + 0.5) * torch.log(error_sq * lambda_ + omega)

    # Gamma ratio term using log-gamma for numerical stability
    term4 = torch.lgamma(alpha) - torch.lgamma(alpha + 0.5)

    nll = term1 + term2 + term3 + term4

    if reduce:
        return nll.mean()
    return nll


def nig_reg(
    y: torch.Tensor,
    mu: torch.Tensor,
    lambda_: torch.Tensor,
    alpha: torch.Tensor,
    reduce: bool = True,
) -> torch.Tensor:
    """
    Compute evidence regularization term.

    Penalizes high evidence (low uncertainty) when predictions are inaccurate,
    encouraging proper uncertainty calibration.

    L_reg = |y - mu| * (2 * alpha + lambda)

    Args:
        y: Ground truth targets
        mu: Predicted mean
        lambda_: Precision parameter
        alpha: Shape parameter
        reduce: Whether to reduce to scalar loss

    Returns:
        Regularization loss
    """
    error = torch.abs(y - mu)
    evidence = 2 * alpha + lambda_

    reg = error * evidence

    if reduce:
        return reg.mean()
    return reg


class EvidentialLoss(nn.Module):
    """
    Deep Evidential Regression loss function.

    Combines NIG negative log-likelihood with evidence regularization
    for balanced uncertainty estimation.

    L_EDL = L_NLL + lambda_evd * L_reg

    Features:
    - Principled NIG-based likelihood
    - Evidence regularization for calibration
    - Optional evidence annealing for stable training
    """

    def __init__(
        self,
        lambda_evd: float = 0.1,
        annealing_start: float = 0.0,
        annealing_end: float = 1.0,
    ):
        """
        Initialize evidential loss.

        Args:
            lambda_evd: Weight for evidence regularization term
            annealing_start: Initial annealing coefficient
            annealing_end: Final annealing coefficient
        """
        super().__init__()
        self.lambda_evd = lambda_evd
        self.annealing_start = annealing_start
        self.annealing_end = annealing_end
        self._annealing_coef = annealing_start

    def set_annealing_coefficient(self, coef: float):
        """Set current annealing coefficient."""
        self._annealing_coef = min(coef, self.annealing_end)

    def forward(
        self,
        nig_output: NIGOutput,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute evidential loss.

        Args:
            nig_output: Output from DER head
            target: Ground truth values

        Returns:
            Tuple of (total_loss, loss_dict) where loss_dict contains
            individual loss components for logging
        """
        # Ensure target shape matches
        if target.dim() > 1:
            target = target.squeeze(-1)

        # NIG NLL
        loss_nll = nig_nll(
            y=target,
            mu=nig_output.mu,
            lambda_=nig_output.lambda_,
            alpha=nig_output.alpha,
            beta=nig_output.beta,
        )

        # Evidence regularization with annealing
        loss_reg = nig_reg(
            y=target,
            mu=nig_output.mu,
            lambda_=nig_output.lambda_,
            alpha=nig_output.alpha,
        )

        # Apply annealing to regularization
        annealed_reg = self._annealing_coef * self.lambda_evd * loss_reg

        total_loss = loss_nll + annealed_reg

        loss_dict = {
            "nll": loss_nll.item(),
            "reg": loss_reg.item(),
            "annealed_reg": annealed_reg.item(),
            "annealing_coef": self._annealing_coef,
        }

        return total_loss, loss_dict


class CoverageLoss(nn.Module):
    """
    Prediction Interval Coverage Loss.

    Ensures prediction intervals contain true values at specified
    confidence levels without requiring post-hoc calibration.

    L_coverage = |PICP_target - PICP_actual|

    where PICP is the Prediction Interval Coverage Probability.
    """

    def __init__(
        self,
        target_coverage: float = 0.95,
        temperature: float = 1.0,
    ):
        """
        Initialize coverage loss.

        Args:
            target_coverage: Desired coverage probability (e.g., 0.95)
            temperature: Temperature for soft coverage computation
        """
        super().__init__()
        self.target_coverage = target_coverage
        self.temperature = temperature

    def forward(
        self,
        nig_output: NIGOutput,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute coverage loss.

        Args:
            nig_output: Output from DER head
            target: Ground truth values

        Returns:
            Tuple of (loss, loss_dict)
        """
        if target.dim() > 1:
            target = target.squeeze(-1)

        # Get confidence intervals
        ci_lower, ci_upper = nig_output.get_confidence_interval(self.target_coverage)

        # Compute soft coverage using sigmoid
        # True if target in [ci_lower, ci_upper]
        above_lower = torch.sigmoid(
            (target - ci_lower) / (self.temperature * (ci_upper - ci_lower + 1e-6))
        )
        below_upper = torch.sigmoid(
            (ci_upper - target) / (self.temperature * (ci_upper - ci_lower + 1e-6))
        )

        # Soft indicator for coverage
        soft_coverage = above_lower * below_upper
        actual_coverage = soft_coverage.mean()

        # Coverage loss
        loss = torch.abs(self.target_coverage - actual_coverage)

        # Also compute hard coverage for monitoring
        hard_coverage = ((target >= ci_lower) & (target <= ci_upper)).float().mean()

        loss_dict = {
            "soft_coverage": actual_coverage.item(),
            "hard_coverage": hard_coverage.item(),
            "ci_width": (ci_upper - ci_lower).mean().item(),
        }

        return loss, loss_dict


class ProbFMLoss(nn.Module):
    """
    Combined training objective for ProbFM.

    L_ProbFM = L_EDL + lambda_coverage * L_coverage + lambda_wd * ||theta||^2

    Balances forecasting accuracy, uncertainty calibration, and generalization.
    """

    def __init__(
        self,
        lambda_evd: float = 0.1,
        lambda_coverage: float = 0.1,
        target_coverage: float = 0.95,
        annealing_steps: int = 1000,
    ):
        """
        Initialize combined loss.

        Args:
            lambda_evd: Weight for evidence regularization
            lambda_coverage: Weight for coverage loss
            target_coverage: Target coverage probability
            annealing_steps: Steps for evidence annealing warmup
        """
        super().__init__()

        self.evidential_loss = EvidentialLoss(lambda_evd=lambda_evd)
        self.coverage_loss = CoverageLoss(target_coverage=target_coverage)

        self.lambda_coverage = lambda_coverage
        self.annealing_steps = annealing_steps
        self._current_step = 0

    def forward(
        self,
        nig_output: NIGOutput,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute combined loss.

        Args:
            nig_output: Output from DER head
            target: Ground truth values

        Returns:
            Tuple of (total_loss, loss_dict)
        """
        # Update annealing coefficient
        annealing_coef = min(1.0, self._current_step / max(1, self.annealing_steps))
        self.evidential_loss.set_annealing_coefficient(annealing_coef)

        # Evidential loss
        evd_loss, evd_dict = self.evidential_loss(nig_output, target)

        # Coverage loss
        cov_loss, cov_dict = self.coverage_loss(nig_output, target)

        # Combined loss
        total_loss = evd_loss + self.lambda_coverage * cov_loss

        # Merge loss dictionaries
        loss_dict = {
            "total": total_loss.item(),
            "evidential": evd_loss.item(),
            "coverage": cov_loss.item(),
            **{f"evd_{k}": v for k, v in evd_dict.items()},
            **{f"cov_{k}": v for k, v in cov_dict.items()},
        }

        return total_loss, loss_dict

    def step(self):
        """Increment training step for annealing."""
        self._current_step += 1

    def reset(self):
        """Reset step counter."""
        self._current_step = 0
