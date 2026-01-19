# Conditional Flows for Financial Time Series

Conditional normalizing flows for probabilistic financial time series forecasting.

## Overview

This project implements conditional normalizing flows to model the distribution of financial returns given historical context. Unlike point prediction models, normalizing flows provide full probability distributions, enabling:

- **Probabilistic forecasts** with uncertainty quantification
- **Exact likelihood computation** for model comparison
- **Flexible density modeling** without mode collapse

## Installation

This project uses [UV](https://github.com/astral-sh/uv) for dependency management.

```bash
# Clone the repository
git clone https://github.com/yourusername/Conditional-Forecasting.git
cd Conditional-Forecasting

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e .

# Or install with dev dependencies
uv pip install -e ".[dev]"
```

### Alternative: pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Quick Start

### Using the CLI

```bash
# Train a flow on Gold ETF data
train-flow --ticker GLD --epochs 200

# Train on S&P 500 with custom settings
train-flow --ticker SPY --lookback 5 --epochs 300 --lr 0.0005
```

### Using Python

```python
from conditional_flows import (
    ConditionalFinancialFlow,
    Trainer,
    download_financial_data,
    calculate_returns,
    create_sequences,
)
from torch.utils.data import DataLoader, TensorDataset

# Load data
prices, dates = download_financial_data("GLD", period="5y")
returns = calculate_returns(prices)
targets, contexts = create_sequences(returns, lookback=3)

# Create data loaders
dataset = TensorDataset(targets, contexts)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

# Train model
model = ConditionalFinancialFlow(context_features=3)
trainer = Trainer(model, lr=1e-3)
history = trainer.train(loader, epochs=200)

# Sample from conditional distribution
import torch
context = torch.tensor([[0.5, -0.2, 0.1]])  # Past 3 days returns (%)
dist = model(context)
samples = dist.sample((1000,))  # 1000 samples from P(return | context)
```

## Project Structure

```
Conditional-Forecasting/
├── src/conditional_flows/
│   ├── data/           # Data loading and preprocessing
│   ├── models/         # Flow model definitions
│   ├── training/       # Training logic
│   ├── evaluation/     # Metrics and analysis
│   └── visualization/  # Plotting utilities
├── examples/           # Example scripts
├── pyproject.toml      # Project configuration
└── README.md
```

## Model Architecture

The conditional flow uses **Neural Spline Flows (NSF)** from the [zuko](https://github.com/probabilists/zuko) library:

- **Input**: 1D (next day's return)
- **Context**: Past N days of returns
- **Transforms**: 5 stacked spline transformations
- **Hidden layers**: 2 layers of 64 units each

The model learns `P(return_t | return_{t-1}, return_{t-2}, ..., return_{t-k})`.

## Evaluation Metrics

- **Correlation**: Between predicted mean and actual returns
- **Direction Accuracy**: Percentage of correct sign predictions
- **RMSE**: Root mean squared error of predicted means
- **Improvement over baseline**: Comparison to predicting zero

## Supported Assets

Any ticker available on Yahoo Finance:

- `GLD` - Gold ETF
- `SPY` - S&P 500 ETF
- `AAPL` - Apple Inc.
- `BTC-USD` - Bitcoin
- `VIX` - Volatility Index

## Roadmap

- [ ] Flow matching implementation (faster training)
- [ ] News/sentiment conditioning (FinBERT embeddings)
- [ ] Multivariate output (multiple assets)
- [ ] Technical indicator features
- [ ] Backtesting framework

## References

- [Multivariate Probabilistic Time Series Forecasting via Conditioned Normalizing Flows](https://arxiv.org/abs/2002.06103)
- [FM-TS: Flow Matching for Time Series Generation](https://arxiv.org/abs/2310.08151)
- [FTS-Diffusion: Generative Learning for Financial Time Series](https://openreview.net/forum?id=CIJz9yqBh3)

## License

MIT
