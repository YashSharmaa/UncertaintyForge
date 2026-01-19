"""
UncertaintyForge Quickstart Example

Demonstrates probabilistic time series forecasting with explicit
epistemic-aleatoric uncertainty decomposition using ProbFM.

Author: Yash Sharma (connect@yashsharma.ai)
Website: https://yashsharma.ai
LinkedIn: https://www.linkedin.com/in/yashsharmaa/

Run: python examples/quickstart.py
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from uncertaintyforge import (
    ProbFM,
    ProbFMLoss,
    TimeSeriesDataset,
    Trainer,
    compute_uncertainty_metrics,
    compute_trading_metrics,
    UncertaintyOutput,
)
from uncertaintyforge.data.preprocessing import generate_synthetic_data, compute_log_returns
from uncertaintyforge.training.trainer import TrainingConfig


def main():
    """Run quickstart demonstration."""
    print("=" * 60)
    print("UncertaintyForge - Probabilistic Time Series Forecasting")
    print("with Epistemic-Aleatoric Uncertainty Decomposition")
    print("=" * 60)
    print()

    # Configuration
    SEED = 42
    LOOKBACK = 50
    BATCH_SIZE = 64
    MAX_EPOCHS = 30
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"Device: {DEVICE}")
    print()

    # Generate synthetic data with controlled properties
    print("Generating synthetic time series data...")
    prices = generate_synthetic_data(
        n_samples=2000,
        noise_level=0.15,  # Aleatoric uncertainty
        trend_strength=0.005,
        seasonality_period=50,
        seed=SEED,
    )

    # Compute returns
    returns = compute_log_returns(prices)

    # Split data
    train_size = int(len(returns) * 0.7)
    val_size = int(len(returns) * 0.15)

    train_data = returns[:train_size]
    val_data = returns[train_size:train_size + val_size]
    test_data = returns[train_size + val_size:]

    print(f"Train samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")
    print(f"Test samples: {len(test_data)}")
    print()

    # Create datasets
    train_dataset = TimeSeriesDataset(
        train_data,
        lookback=LOOKBACK,
        normalize=True,
        scale_target=100.0,
    )
    val_dataset = TimeSeriesDataset(
        val_data,
        lookback=LOOKBACK,
        normalize=True,
        scale_target=100.0,
        norm_stats=train_dataset.norm_stats,
    )
    test_dataset = TimeSeriesDataset(
        test_data,
        lookback=LOOKBACK,
        normalize=True,
        scale_target=100.0,
        norm_stats=train_dataset.norm_stats,
    )

    # Create data loaders
    train_loader = train_dataset.get_dataloader(batch_size=BATCH_SIZE, shuffle=True)
    val_loader = val_dataset.get_dataloader(batch_size=BATCH_SIZE, shuffle=False)
    test_loader = test_dataset.get_dataloader(batch_size=BATCH_SIZE, shuffle=False)

    # Initialize ProbFM model
    print("Initializing ProbFM model...")
    model = ProbFM(
        d_model=32,
        n_heads=2,
        n_layers=2,
        patch_size=8,
        dropout=0.1,
        bounded_output=True,
        output_bound=3.0,
    )
    print(f"Model parameters: {model.num_parameters:,}")
    print()

    # Training configuration
    config = TrainingConfig(
        learning_rate=1e-3,
        weight_decay=1e-3,
        max_epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        gradient_clip_norm=1.0,
        lambda_evd=0.1,
        lambda_coverage=0.1,
        target_coverage=0.95,
        annealing_epochs=5,
        patience=10,
        device=DEVICE,
    )

    # Train model
    print("Training ProbFM model...")
    print("-" * 60)
    trainer = Trainer(model, config)
    history = trainer.fit(train_loader, val_loader)
    print()

    # Evaluate on test set
    print("Evaluating on test set...")
    print("-" * 60)

    model.eval()
    device = torch.device(DEVICE)

    all_predictions = []
    all_actuals = []
    all_aleatoric = []
    all_epistemic = []
    all_total_std = []
    all_ci_lower = []
    all_ci_upper = []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            output = model(x)
            ci_lower, ci_upper = output.get_confidence_interval(0.95)

            all_predictions.append(output.mu.cpu().numpy())
            all_actuals.append(y.cpu().numpy())
            all_aleatoric.append(output.aleatoric.cpu().numpy())
            all_epistemic.append(output.epistemic.cpu().numpy())
            all_total_std.append(torch.sqrt(output.total_variance).cpu().numpy())
            all_ci_lower.append(ci_lower.cpu().numpy())
            all_ci_upper.append(ci_upper.cpu().numpy())

    # Create output container
    test_output = UncertaintyOutput(
        predictions=np.concatenate(all_predictions),
        actuals=np.concatenate(all_actuals),
        aleatoric=np.concatenate(all_aleatoric),
        epistemic=np.concatenate(all_epistemic),
        total_std=np.concatenate(all_total_std),
        ci_lower=np.concatenate(all_ci_lower),
        ci_upper=np.concatenate(all_ci_upper),
    )

    # Compute metrics
    metrics = compute_uncertainty_metrics(test_output)

    print("\nFORECASTING METRICS")
    print(f"  RMSE:        {metrics['rmse']:.4f}")
    print(f"  MAE:         {metrics['mae']:.4f}")
    print(f"  Correlation: {metrics['correlation']:.4f}")
    print()

    print("PROBABILISTIC CALIBRATION")
    print(f"  CRPS:        {metrics['crps']:.4f}")
    print(f"  PICP (95%):  {metrics['picp_95']:.2%}")
    print(f"  Sharpness:   {metrics['sharpness_95']:.4f}")
    print(f"  Unc-Err Corr: {metrics['uncertainty_error_corr']:.4f}")
    print()

    print("UNCERTAINTY DECOMPOSITION")
    print(f"  Mean Aleatoric:  {metrics['mean_aleatoric']:.4f}")
    print(f"  Mean Epistemic:  {metrics['mean_epistemic']:.4f}")
    print(f"  Ratio (A/E):     {metrics['aleatoric_epistemic_ratio']:.2f}")
    print()

    # Trading metrics
    trading = compute_trading_metrics(
        test_output.predictions,
        test_output.actuals,
        test_output.total_std,
        uncertainty_threshold_percentile=75.0,
    )

    print("TRADING PERFORMANCE")
    print(f"  Annual Sharpe:    {trading['annual_sharpe']:.2f}")
    print(f"  Annual Sortino:   {trading['annual_sortino']:.2f}")
    print(f"  Max Drawdown:     {trading['max_drawdown_bps']:.1f} bps")
    print(f"  Win Rate:         {trading['win_rate']:.2%}")
    print()

    print("UNCERTAINTY-FILTERED TRADING (Top 75% Confidence)")
    print(f"  Filtered Sharpe:  {trading['filtered_sharpe']:.2f}")
    print(f"  Filtered Sortino: {trading['filtered_sortino']:.2f}")
    print(f"  Filtered Win Rate: {trading['filtered_win_rate']:.2%}")
    print(f"  Trade Execution:  {trading['filter_ratio']:.2%} of signals")
    print()

    print("=" * 60)
    print("Quickstart complete!")
    print()
    print("Key insight: Epistemic uncertainty can be reduced with more data,")
    print("while aleatoric uncertainty represents irreducible noise in the data.")
    print("=" * 60)


if __name__ == "__main__":
    main()
