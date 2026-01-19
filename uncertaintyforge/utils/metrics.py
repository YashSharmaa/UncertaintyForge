"""
Evaluation metrics for probabilistic forecasting.

Implements accuracy metrics, probabilistic calibration metrics,
and trading performance metrics.

Author: Yash Sharma (connect@yashsharma.ai)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from scipy import stats


@dataclass
class UncertaintyOutput:
    """Container for uncertainty quantification results."""
    predictions: np.ndarray
    actuals: np.ndarray
    aleatoric: np.ndarray
    epistemic: np.ndarray
    total_std: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return np.mean(np.abs(y_true - y_pred))


def correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation coefficient."""
    if np.std(y_pred) < 1e-8:
        return 0.0
    return np.corrcoef(y_true, y_pred)[0, 1]


def crps_gaussian(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> float:
    """
    Continuous Ranked Probability Score for Gaussian predictions.

    CRPS measures the distance between predicted and actual distributions.
    Lower values indicate better probabilistic forecasts.

    CRPS = sigma * [z * (2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi)]

    where z = (y - mu) / sigma, Phi is CDF, phi is PDF of standard normal.

    Args:
        y_true: Ground truth values
        mu: Predicted means
        sigma: Predicted standard deviations

    Returns:
        Mean CRPS score
    """
    sigma = np.maximum(sigma, 1e-6)
    z = (y_true - mu) / sigma

    # Standard normal CDF and PDF
    phi = stats.norm.pdf(z)
    Phi = stats.norm.cdf(z)

    crps_values = sigma * (z * (2 * Phi - 1) + 2 * phi - 1 / np.sqrt(np.pi))

    return np.mean(crps_values)


def picp(
    y_true: np.ndarray,
    ci_lower: np.ndarray,
    ci_upper: np.ndarray,
) -> float:
    """
    Prediction Interval Coverage Probability.

    Proportion of true values falling within predicted confidence intervals.
    For well-calibrated 95% intervals, PICP should be ~0.95.

    Args:
        y_true: Ground truth values
        ci_lower: Lower confidence bounds
        ci_upper: Upper confidence bounds

    Returns:
        Coverage probability
    """
    covered = (y_true >= ci_lower) & (y_true <= ci_upper)
    return np.mean(covered)


def sharpness(ci_lower: np.ndarray, ci_upper: np.ndarray) -> float:
    """
    Average width of prediction intervals (sharpness).

    Lower values indicate more confident/precise predictions.
    Must be balanced with coverage - narrow intervals are useless if they
    don't cover the true values.

    Args:
        ci_lower: Lower confidence bounds
        ci_upper: Upper confidence bounds

    Returns:
        Mean interval width
    """
    return np.mean(ci_upper - ci_lower)


def uncertainty_error_correlation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray,
) -> float:
    """
    Correlation between predicted uncertainty and actual prediction errors.

    Positive correlation indicates the model appropriately assigns higher
    uncertainty to harder-to-predict samples.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        uncertainty: Predicted uncertainty (std dev)

    Returns:
        Pearson correlation coefficient
    """
    errors = np.abs(y_true - y_pred)

    if np.std(uncertainty) < 1e-8 or np.std(errors) < 1e-8:
        return 0.0

    return np.corrcoef(errors, uncertainty)[0, 1]


def compute_uncertainty_metrics(
    output: UncertaintyOutput,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """
    Compute comprehensive uncertainty metrics.

    Args:
        output: UncertaintyOutput containing predictions and uncertainties
        confidence: Confidence level used for intervals

    Returns:
        Dictionary of metric names to values
    """
    return {
        "rmse": rmse(output.actuals, output.predictions),
        "mae": mae(output.actuals, output.predictions),
        "correlation": correlation(output.actuals, output.predictions),
        "crps": crps_gaussian(output.actuals, output.predictions, output.total_std),
        f"picp_{int(confidence*100)}": picp(
            output.actuals, output.ci_lower, output.ci_upper
        ),
        f"sharpness_{int(confidence*100)}": sharpness(output.ci_lower, output.ci_upper),
        "uncertainty_error_corr": uncertainty_error_correlation(
            output.actuals, output.predictions, output.total_std
        ),
        "mean_aleatoric": np.mean(output.aleatoric),
        "mean_epistemic": np.mean(output.epistemic),
        "aleatoric_epistemic_ratio": np.mean(output.aleatoric) / (
            np.mean(output.epistemic) + 1e-8
        ),
    }


def compute_trading_metrics(
    predictions: np.ndarray,
    actuals: np.ndarray,
    uncertainty: np.ndarray | None = None,
    uncertainty_threshold_percentile: float = 75.0,
    annualization_factor: float = 252.0,
) -> Dict[str, float]:
    """
    Compute trading performance metrics.

    Implements directional trading strategy:
    - Long if predicted return > 0
    - Short if predicted return <= 0

    With optional uncertainty filtering that skips high-uncertainty trades.

    Args:
        predictions: Predicted returns
        actuals: Actual returns
        uncertainty: Predicted uncertainty (optional for filtering)
        uncertainty_threshold_percentile: Percentile for uncertainty filtering
        annualization_factor: Factor for annualizing returns (252 for daily)

    Returns:
        Dictionary of trading metrics
    """
    # Generate trading signals
    signals = np.sign(predictions)
    signals[signals == 0] = 1  # Default to long on zero prediction

    # Compute PnL
    pnl = signals * actuals

    # Apply uncertainty filtering if provided
    if uncertainty is not None:
        threshold = np.percentile(uncertainty, uncertainty_threshold_percentile)
        mask = uncertainty <= threshold
        pnl_filtered = pnl[mask]
    else:
        pnl_filtered = pnl
        mask = np.ones(len(pnl), dtype=bool)

    # Metrics computation
    def safe_sharpe(returns: np.ndarray) -> float:
        if len(returns) == 0 or np.std(returns) < 1e-8:
            return 0.0
        return np.mean(returns) / np.std(returns) * np.sqrt(annualization_factor)

    def safe_sortino(returns: np.ndarray) -> float:
        if len(returns) == 0:
            return 0.0
        downside = returns[returns < 0]
        if len(downside) == 0 or np.std(downside) < 1e-8:
            return 0.0 if np.mean(returns) <= 0 else np.inf
        return np.mean(returns) / np.std(downside) * np.sqrt(annualization_factor)

    def max_drawdown(returns: np.ndarray) -> float:
        if len(returns) == 0:
            return 0.0
        cumulative = np.cumsum(returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = cumulative - running_max
        return np.min(drawdowns)

    def calmar_ratio(returns: np.ndarray) -> float:
        mdd = max_drawdown(returns)
        if np.abs(mdd) < 1e-8:
            return 0.0
        annual_return = np.mean(returns) * annualization_factor
        return annual_return / np.abs(mdd)

    def win_rate(returns: np.ndarray) -> float:
        if len(returns) == 0:
            return 0.0
        return np.mean(returns > 0)

    return {
        "annual_sharpe": safe_sharpe(pnl),
        "annual_sortino": safe_sortino(pnl),
        "max_drawdown_bps": max_drawdown(pnl) * 100,
        "calmar_ratio": calmar_ratio(pnl),
        "win_rate": win_rate(pnl),
        "total_return_bps": np.sum(pnl) * 100,
        "n_trades": len(pnl),
        # Filtered metrics
        "filtered_sharpe": safe_sharpe(pnl_filtered),
        "filtered_sortino": safe_sortino(pnl_filtered),
        "filtered_win_rate": win_rate(pnl_filtered),
        "filtered_n_trades": len(pnl_filtered),
        "filter_ratio": np.mean(mask),
    }
