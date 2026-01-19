"""Loss functions for UncertaintyForge."""

from uncertaintyforge.losses.evidential import (
    EvidentialLoss,
    CoverageLoss,
    ProbFMLoss,
    nig_nll,
    nig_reg,
)

__all__ = [
    "EvidentialLoss",
    "CoverageLoss",
    "ProbFMLoss",
    "nig_nll",
    "nig_reg",
]
