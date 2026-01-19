"""
UncertaintyForge: Probabilistic Time Series Forecasting with Uncertainty Decomposition.

A framework implementing Deep Evidential Regression (DER) for time series forecasting
with explicit epistemic-aleatoric uncertainty decomposition.

Author: Yash Sharma (connect@yashsharma.ai)
Website: https://yashsharma.ai
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
"""

from uncertaintyforge.models.probfm import ProbFM
from uncertaintyforge.models.der_head import DERHead
from uncertaintyforge.losses.evidential import EvidentialLoss, CoverageLoss, ProbFMLoss
from uncertaintyforge.training.trainer import Trainer
from uncertaintyforge.data.dataset import TimeSeriesDataset
from uncertaintyforge.utils.metrics import (
    compute_uncertainty_metrics,
    compute_trading_metrics,
    UncertaintyOutput,
)

__version__ = "0.1.0"
__author__ = "Yash Sharma"
__email__ = "connect@yashsharma.ai"

__all__ = [
    "ProbFM",
    "DERHead",
    "EvidentialLoss",
    "CoverageLoss",
    "ProbFMLoss",
    "Trainer",
    "TimeSeriesDataset",
    "compute_uncertainty_metrics",
    "compute_trading_metrics",
    "UncertaintyOutput",
]
