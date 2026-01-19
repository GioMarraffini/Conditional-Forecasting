#!/usr/bin/env python3
"""
Example: Train a conditional flow on financial data.

This script demonstrates how to use the conditional_flows package to:
1. Download financial data
2. Train a conditional normalizing flow
3. Evaluate predictive power
4. Visualize results

All outputs are saved to a timestamped experiment directory.
"""

import torch
from torch.utils.data import DataLoader, TensorDataset

from conditional_flows import (
    ConditionalFinancialFlow,
    Experiment,
    Trainer,
    analyze_predictive_power,
    calculate_returns,
    create_sequences,
    download_financial_data,
    evaluate_predictions,
)
from conditional_flows.visualization import plot_results


def main():
    # Configuration
    # NOTE: With ~1000 training samples, use SMALL models to avoid overfitting
    config = {
        "ticker": "GLD",  # Try: "SPY", "AAPL", "BTC-USD"
        "period": "5y",
        "lookback": 3,
        "epochs": 200,
        "batch_size": 64,
        "lr": 5e-3,
        "hidden_features": [16],  # Small! ~600 params total
        "num_transforms": 2,      # Fewer transforms
        "early_stopping_patience": 20,
    }

    # Create experiment for organized outputs
    exp = Experiment(
        name=f"{config['ticker'].lower()}_flow",
        output_dir="outputs",
        config=config,
    )

    print("=" * 50)
    print("  Conditional Flow Training Example")
    print("=" * 50)
    print(f"  Experiment: {exp.dir}")

    # 1. Load and prepare data
    print(f"\n[1/5] Loading {config['ticker']} data...")
    prices, dates = download_financial_data(config["ticker"], config["period"])
    returns = calculate_returns(prices)
    print(f"      {len(returns)} daily returns loaded")
    print(f"      Mean: {returns.mean():.4f}%, Std: {returns.std():.4f}%")

    # 2. Create sequences
    print(f"\n[2/5] Creating sequences (lookback={config['lookback']})...")
    targets, contexts = create_sequences(returns, lookback=config["lookback"])

    # Train/test split (80/20)
    n_train = int(len(targets) * 0.8)
    train_loader = DataLoader(
        TensorDataset(targets[:n_train], contexts[:n_train]),
        batch_size=config["batch_size"],
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(targets[n_train:], contexts[n_train:]),
        batch_size=config["batch_size"],
    )
    print(f"      Train: {n_train}, Test: {len(targets) - n_train}")

    # 3. Create model
    print("\n[3/5] Creating model...")
    model = ConditionalFinancialFlow(
        context_features=config["lookback"],
        hidden_features=config["hidden_features"],
        num_transforms=config["num_transforms"],
    )
    print(f"      Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 4. Train
    print("\n[4/5] Training...")
    trainer = Trainer(model, lr=config["lr"])
    history = trainer.train(
        train_loader,
        val_loader=test_loader,
        epochs=config["epochs"],
        early_stopping_patience=config["early_stopping_patience"],
    )

    # Save training history
    exp.save_history(history)

    # 5. Evaluate
    print("\n[5/5] Evaluating...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictions = evaluate_predictions(
        model,
        targets[n_train:],
        contexts[n_train:],
        device=device,
    )
    analysis = analyze_predictive_power(predictions)

    # Save metrics
    exp.save_metrics(analysis)

    print(f"\n{'='*50}")
    print("  Results")
    print("=" * 50)
    print(f"  Correlation:          {analysis['correlation']:.4f}")
    print(f"  Direction Accuracy:   {analysis['direction_accuracy']*100:.1f}%")
    print(f"  RMSE:                 {analysis['rmse']:.4f}%")
    print(f"  Baseline RMSE:        {analysis['baseline_rmse']:.4f}%")
    print(f"  Improvement:          {analysis['improvement_over_baseline']:.1f}%")

    # Interpretation
    if abs(analysis["correlation"]) < 0.1:
        print("\n  -> Weak correlation: past returns provide little predictive signal.")
        print("     This is consistent with the Efficient Market Hypothesis.")
    else:
        print("\n  -> Some predictive signal detected in past returns.")

    # Plot results
    print("\nGenerating plots...")
    plot_results(
        returns=returns,
        train_losses=history["train_losses"],
        predictions=predictions,
        analysis=analysis,
        ticker=config["ticker"],
        save_path=str(exp.get_figure_path("results.png")),
    )

    # Save model checkpoint
    exp.save_model(model, "model.pt")

    print(f"\n{'='*50}")
    print(f"  All outputs saved to: {exp.dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
