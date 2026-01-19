<p align="center">
  <img src="assets/logo.svg" alt="UncertaintyForge Logo" width="100%">
</p>

<h1 align="center">UncertaintyForge</h1>

<p align="center">
  <strong>Probabilistic Time Series Forecasting with Explicit Epistemic-Aleatoric Uncertainty Decomposition</strong>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.9%2B-blue.svg" alt="Python 3.9+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> |
  <a href="#quickstart">Quickstart</a> |
  <a href="#key-concepts">Key Concepts</a> |
  <a href="#industry-applications">Industry Applications</a> |
  <a href="#api-reference">API Reference</a>
</p>

---

## What is UncertaintyForge?

UncertaintyForge implements **Deep Evidential Regression (DER)** for time series forecasting, providing principled uncertainty quantification that separates:

- **Epistemic Uncertainty**: Model uncertainty that can be reduced with more data
- **Aleatoric Uncertainty**: Irreducible noise inherent in the data

This decomposition enables better decision-making by distinguishing between "I don't know because I haven't seen enough data" and "this is inherently unpredictable."

## Why Uncertainty Decomposition Matters

Traditional forecasting models output point predictions or total uncertainty. This conflates two fundamentally different sources of uncertainty:

| Uncertainty Type | Source | Can Be Reduced? | Decision Implication |
|-----------------|--------|-----------------|---------------------|
| **Epistemic** | Limited training data, model capacity | Yes, with more data | Collect more data, be cautious |
| **Aleatoric** | Inherent randomness in the process | No | Accept and manage risk |

Knowing which type dominates helps you decide whether to:
- Collect more data (high epistemic)
- Accept the forecast as-is (high aleatoric)
- Avoid the prediction entirely (both high)

## Installation

```bash
pip install torch numpy pandas scikit-learn tqdm einops

git clone https://github.com/yashsharma/UncertaintyForge.git
cd UncertaintyForge
pip install -e .
```

## Quickstart

```python
import torch
from uncertaintyforge import ProbFM, TimeSeriesDataset, Trainer
from uncertaintyforge.training.trainer import TrainingConfig

# Prepare your data
data = your_time_series_array  # numpy array of returns/values
dataset = TimeSeriesDataset(data, lookback=50, normalize=True)
train_loader = dataset.get_dataloader(batch_size=64)

# Initialize model
model = ProbFM(
    d_model=64,
    n_heads=4,
    n_layers=2,
    patch_size=16,
)

# Train
config = TrainingConfig(max_epochs=50, learning_rate=1e-3)
trainer = Trainer(model, config)
trainer.fit(train_loader)

# Predict with uncertainty
x = torch.randn(1, 50)  # Your input sequence
result = model.predict_with_uncertainty(x, confidence=0.95)

print(f"Prediction: {result['prediction'].item():.4f}")
print(f"Epistemic Uncertainty: {result['epistemic_uncertainty'].item():.4f}")
print(f"Aleatoric Uncertainty: {result['aleatoric_uncertainty'].item():.4f}")
print(f"95% CI: [{result['ci_lower'].item():.4f}, {result['ci_upper'].item():.4f}]")
```

## Key Concepts

### Normal-Inverse-Gamma (NIG) Prior

UncertaintyForge places a NIG prior over the parameters of a Gaussian predictive distribution:

```
p(mu, sigma^2) = NIG(mu, lambda, alpha, beta)
```

This enables closed-form uncertainty decomposition:
- **Aleatoric**: `beta / (alpha - 1)`
- **Epistemic**: `beta / ((alpha - 1) * lambda)`

### Architecture

```
Input Sequence
     |
     v
[Adaptive Patching] -- Handles multiple frequencies
     |
     v
[Positional Encoding]
     |
     v
[Transformer Blocks] -- Self-attention + SwiGLU FFN
     |
     v
[Pooling]
     |
     v
[DER Head] -- Outputs (mu, lambda, alpha, beta)
     |
     v
Prediction + Uncertainty Decomposition
```

### Loss Function

The training objective combines:

1. **Evidential Loss**: NIG negative log-likelihood + evidence regularization
2. **Coverage Loss**: Ensures prediction intervals achieve target coverage
3. **Evidence Annealing**: Prevents overconfidence in early training

```python
L = L_evidential + lambda_cov * L_coverage
```

## Industry Applications

### Healthcare: Patient Outcome Prediction

```python
# Predict ICU readmission risk with uncertainty
patient_vitals = load_patient_vitals()  # Time series of heart rate, BP, etc.
model = ProbFM(d_model=64, n_heads=4, n_layers=3)

result = model.predict_with_uncertainty(patient_vitals)

if result['epistemic_uncertainty'] > threshold:
    # High model uncertainty - need more patient history
    flag_for_manual_review()
elif result['aleatoric_uncertainty'] > threshold:
    # High inherent variability - patient condition unstable
    increase_monitoring_frequency()
```

**Use cases**:
- ICU length-of-stay prediction with confidence intervals
- Sepsis onset forecasting with uncertainty-aware alerts
- Drug response prediction identifying patients needing closer monitoring
- Hospital bed demand forecasting for resource allocation

### Finance & Fintech: Algorithmic Trading

```python
# Uncertainty-aware position sizing
returns = get_price_returns('AAPL')
model = ProbFM(d_model=32, n_heads=2, n_layers=2)

prediction = model.predict_with_uncertainty(returns)
total_uncertainty = prediction['total_uncertainty']

# Scale position inversely with uncertainty
base_position = calculate_base_position(prediction['prediction'])
position_size = base_position / (1 + total_uncertainty)

# Filter high-uncertainty trades
if prediction['epistemic_uncertainty'] < epistemic_threshold:
    execute_trade(position_size)
```

**Use cases**:
- Cryptocurrency volatility forecasting for risk management
- Options pricing with uncertainty bands
- Credit risk modeling with confidence intervals
- Fraud detection flagging uncertain predictions for review

### Banking: Credit Risk Assessment

```python
# Loan default prediction with explainable uncertainty
customer_history = get_transaction_history(customer_id)
model = ProbFM(d_model=64, n_heads=4, n_layers=2)

result = model.predict_with_uncertainty(customer_history)

risk_assessment = {
    'default_probability': result['prediction'],
    'confidence_interval': (result['ci_lower'], result['ci_upper']),
    'data_uncertainty': result['epistemic_uncertainty'],  # Need more history?
    'inherent_risk': result['aleatoric_uncertainty'],  # Customer volatility
}

# Route uncertain cases to human underwriters
if result['epistemic_uncertainty'] > threshold:
    route_to_underwriter(customer_id, reason="insufficient_history")
```

**Use cases**:
- Loan approval with uncertainty-based pricing
- Customer churn prediction identifying at-risk segments
- Anti-money laundering with confidence scores
- Market risk VaR estimation with distribution tails

### Search & Advertising: Bid Optimization

```python
# Ad click-through rate prediction with uncertainty
user_engagement = get_user_engagement_history(user_id)
model = ProbFM(d_model=32, n_heads=2, n_layers=2)

ctr_prediction = model.predict_with_uncertainty(user_engagement)

# Uncertainty-aware bidding
if ctr_prediction['epistemic_uncertainty'] < threshold:
    # Confident prediction - bid aggressively if high CTR
    bid = base_bid * (1 + ctr_prediction['prediction'])
else:
    # Uncertain - use exploration bid
    bid = exploration_bid
```

**Use cases**:
- Real-time bidding with confidence-adjusted bids
- Search ranking with uncertainty-aware relevance scores
- Recommendation systems flagging uncertain suggestions
- A/B test duration estimation based on uncertainty convergence

### Energy & Utilities: Demand Forecasting

```python
# Grid load prediction with uncertainty bands
historical_load = get_grid_load_history()
model = ProbFM(d_model=128, n_heads=8, n_layers=4)

forecast = model.predict_with_uncertainty(historical_load, confidence=0.99)

# Reserve capacity based on uncertainty
base_capacity = forecast['prediction']
reserve_margin = 2 * forecast['total_uncertainty']  # 2-sigma buffer

scheduled_capacity = base_capacity + reserve_margin
```

**Use cases**:
- Renewable energy output forecasting (solar, wind)
- Peak demand prediction for capacity planning
- Equipment failure prediction with maintenance scheduling
- Carbon emissions forecasting for regulatory compliance

### Supply Chain: Inventory Optimization

```python
# Demand forecasting with safety stock calculation
sales_history = get_product_sales(product_id)
model = ProbFM(d_model=64, n_heads=4, n_layers=2)

demand_forecast = model.predict_with_uncertainty(sales_history)

# Safety stock based on aleatoric (demand variability)
safety_stock = z_score * demand_forecast['aleatoric_uncertainty']

# Reorder point considers total uncertainty
reorder_point = demand_forecast['prediction'] * lead_time + safety_stock

if demand_forecast['epistemic_uncertainty'] > threshold:
    # New product or sparse data - order conservatively
    reduce_order_quantity()
```

**Use cases**:
- Multi-echelon inventory optimization
- Supplier lead time prediction
- Logistics route optimization under uncertainty
- Seasonal demand forecasting

## API Reference

### ProbFM

Main model class for probabilistic forecasting.

```python
ProbFM(
    d_model: int = 64,        # Model dimension
    n_heads: int = 4,         # Attention heads
    n_layers: int = 2,        # Transformer layers
    patch_size: int = 16,     # Patch size for input
    dropout: float = 0.1,     # Dropout rate
    bounded_output: bool = True,  # Bound predictions
    output_bound: float = 3.0,    # Prediction bounds
)
```

### TimeSeriesDataset

Dataset class for time series data.

```python
TimeSeriesDataset(
    data: np.ndarray,         # Time series data
    lookback: int = 50,       # Input sequence length
    horizon: int = 1,         # Prediction horizon
    normalize: bool = True,   # Apply normalization
    scale_target: float = 100.0,  # Target scaling
)
```

### Trainer

Training pipeline with evidence annealing.

```python
Trainer(model, config)
trainer.fit(train_loader, val_loader)
```

### Metrics

```python
from uncertaintyforge import compute_uncertainty_metrics, compute_trading_metrics

# Uncertainty metrics
metrics = compute_uncertainty_metrics(output)
# Returns: rmse, mae, crps, picp, sharpness, uncertainty_error_corr

# Trading metrics
trading = compute_trading_metrics(predictions, actuals, uncertainty)
# Returns: sharpe, sortino, max_drawdown, win_rate, filtered variants
```

## Project Structure

```
uncertaintyforge/
├── models/
│   ├── probfm.py       # Main transformer model
│   ├── der_head.py     # Deep Evidential Regression head
│   └── layers.py       # Patching, positional encoding, SwiGLU
├── losses/
│   └── evidential.py   # NIG NLL, regularization, coverage loss
├── data/
│   ├── dataset.py      # PyTorch datasets
│   └── preprocessing.py # Normalization, sequence creation
├── training/
│   └── trainer.py      # Training loop with annealing
└── utils/
    └── metrics.py      # Evaluation metrics
```

## Running Tests

```bash
pytest tests/ -v
```

## Performance Benchmarks

Tested on synthetic data with controlled properties:

| Metric | Value |
|--------|-------|
| Test Samples | 301 |
| PICP (95%) | 100% |
| Uncertainty-Error Correlation | 0.92 |
| Training Time (30 epochs, CPU) | ~8s |

## Contributing

Contributions welcome. Please open an issue to discuss major changes before submitting a PR.

## License

MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  <strong>Built by <a href="https://yashsharma.ai">Yash Sharma</a></strong><br>
  <a href="https://www.linkedin.com/in/yashsharmaa/">LinkedIn</a> |
  <a href="mailto:connect@yashsharma.ai">connect@yashsharma.ai</a>
</p>

---

<p align="center">
  <sub>Topics: time-series forecasting, uncertainty quantification, deep learning, probabilistic machine learning, evidential regression, epistemic uncertainty, aleatoric uncertainty, transformer, pytorch, finance, healthcare, risk management</sub>
</p>
