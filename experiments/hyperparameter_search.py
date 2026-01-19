#!/usr/bin/env python3
"""
Experiment: Hyperparameter search for conditional flows.

Performs grid search over model architectures and learning rates.

Key insight: With ~1000 training samples, we need SMALL models to avoid overfitting.
A model with 1000+ parameters is likely too complex for this dataset.

Outputs saved to: outputs/{ticker}_search_{timestamp}/
  - config.json: Search configuration
  - search_results.json: All results sorted by val loss
  - best_model.pt: Best model checkpoint
  - metrics.json: Best model metrics
  - figures/: Training curves for best model
"""

import torch

from conditional_flows import (
    ConditionalFinancialFlow,
    Experiment,
    calculate_returns,
    create_sequences,
    download_financial_data,
    grid_search,
)
from conditional_flows.training.trainer import Trainer
from torch.utils.data import DataLoader, TensorDataset


def main():
    # Configuration
    ticker = "GLD"
    period = "5y"
    lookback = 3

    print("=" * 60)
    print("  Hyperparameter Search for Conditional Flows")
    print("=" * 60)

    # Load data
    print(f"\nLoading {ticker} data...")
    prices, _ = download_financial_data(ticker, period)
    returns = calculate_returns(prices)
    targets, contexts = create_sequences(returns, lookback=lookback)

    n_train = int(len(targets) * 0.8)
    print(f"Training samples: {n_train}")
    print(f"Test samples: {len(targets) - n_train}")

    # Define search grid - START SMALL!
    # With ~1000 samples, aim for models with 100-2000 parameters
    param_grid = {
        "hidden_features": [
            [8],           # ~200 params
            [16],          # ~600 params  
            [8, 8],        # ~400 params
            [16, 8],       # ~800 params
            [32],          # ~2000 params
        ],
        "num_transforms": [1, 2, 3],
        "lr": [1e-2, 5e-3, 1e-3],
    }

    print(f"\nSearch grid:")
    for k, v in param_grid.items():
        print(f"  {k}: {v}")

    # Run search (saves results to outputs/)
    print("\n")
    results, exp = grid_search(
        targets=targets,
        contexts=contexts,
        param_grid=param_grid,
        epochs=200,
        early_stopping_patience=20,
        experiment_name=f"{ticker.lower()}_search",
    )

    # Print top 5 results
    print("\n" + "=" * 60)
    print("  Top 5 Configurations")
    print("=" * 60)
    for i, r in enumerate(results[:5]):
        print(f"\n{i+1}. Val Loss: {r.best_val_loss:.4f}")
        print(f"   Config: {r.config}")
        print(f"   Parameters: {r.n_params:,}")
        print(f"   Correlation: {r.metrics['correlation']:.4f}")
        print(f"   Direction Acc: {r.metrics['direction_accuracy']*100:.1f}%")

    # Retrain best model and save it
    print("\n" + "=" * 60)
    print("  Retraining Best Model")
    print("=" * 60)
    
    best = results[0]
    print(f"\nConfig: {best.config}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ConditionalFinancialFlow(
        context_features=lookback,
        hidden_features=best.config["hidden_features"],
        num_transforms=best.config["num_transforms"],
    )
    
    train_loader = DataLoader(
        TensorDataset(targets[:n_train], contexts[:n_train]),
        batch_size=64, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(targets[n_train:], contexts[n_train:]),
        batch_size=64
    )
    
    trainer = Trainer(model, lr=best.config["lr"], device=device)
    history = trainer.train(train_loader, val_loader, epochs=200, early_stopping_patience=20)
    
    # Save best model
    exp.save_model(model, "best_model.pt")
    exp.save_metrics(best.metrics)
    exp.save_history(history)
    
    # Summary
    print(f"\n" + "=" * 60)
    print(f"  All outputs saved to: {exp.dir}")
    print("=" * 60)
    print("  Files:")
    print("    - config.json (search configuration)")
    print("    - search_results.json (all configs sorted by val loss)")
    print("    - best_model.pt (retrained best model)")
    print("    - metrics.json (best model metrics)")
    print("    - history.json (best model training history)")


if __name__ == "__main__":
    main()
