"""Command-line interface for training flows."""

import argparse

import torch
from torch.utils.data import DataLoader, TensorDataset

from conditional_flows.data import calculate_returns, create_sequences, download_financial_data
from conditional_flows.evaluation import analyze_predictive_power, evaluate_predictions
from conditional_flows.experiment import Experiment
from conditional_flows.models import ConditionalFinancialFlow
from conditional_flows.training import Trainer
from conditional_flows.visualization import plot_results


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train conditional flows for financial time series"
    )
    parser.add_argument(
        "--ticker", type=str, default="GLD", help="Asset ticker (default: GLD)"
    )
    parser.add_argument(
        "--period", type=str, default="5y", help="Data period (default: 5y)"
    )
    parser.add_argument(
        "--lookback", type=int, default=3, help="Context window size (default: 3)"
    )
    parser.add_argument(
        "--epochs", type=int, default=200, help="Training epochs (default: 200)"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Batch size (default: 64)"
    )
    parser.add_argument(
        "--patience", type=int, default=30, help="Early stopping patience (default: 30)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs", help="Output directory (default: outputs)"
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Disable plotting"
    )

    args = parser.parse_args()

    # Build config dict
    # NOTE: Small models to avoid overfitting with limited data
    config = {
        "ticker": args.ticker,
        "period": args.period,
        "lookback": args.lookback,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "early_stopping_patience": args.patience,
        "hidden_features": [16],  # Small model
        "num_transforms": 2,
    }

    # Create experiment
    exp = Experiment(
        name=f"{args.ticker.lower()}_flow",
        output_dir=args.output_dir,
        config=config,
    )

    print("=" * 60)
    print("   Conditional Flow for Financial Time Series")
    print("=" * 60)
    print(f"   Experiment: {exp.dir}")

    # Load data
    print(f"\nLoading {args.ticker} data...")
    prices, dates = download_financial_data(args.ticker, args.period)
    returns = calculate_returns(prices)
    print(f"Loaded {len(prices)} days, {len(returns)} returns")

    # Create sequences
    targets, contexts = create_sequences(returns, lookback=args.lookback)
    print(f"Created {len(targets)} training sequences")

    # Train/test split
    n_train = int(len(targets) * 0.8)
    train_dataset = TensorDataset(targets[:n_train], contexts[:n_train])
    test_dataset = TensorDataset(targets[n_train:], contexts[n_train:])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Create and train model
    model = ConditionalFinancialFlow(context_features=args.lookback)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = Trainer(model, lr=args.lr)
    history = trainer.train(
        train_loader,
        test_loader,
        epochs=args.epochs,
        early_stopping_patience=args.patience,
    )

    # Save history
    exp.save_history(history)

    # Evaluate
    print("\nEvaluating...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictions = evaluate_predictions(
        model, targets[n_train:], contexts[n_train:], device=device
    )
    analysis = analyze_predictive_power(predictions)

    # Save metrics
    exp.save_metrics(analysis)

    print(f"Correlation: {analysis['correlation']:.4f}")
    print(f"Direction accuracy: {analysis['direction_accuracy']*100:.1f}%")
    print(f"Improvement over baseline: {analysis['improvement_over_baseline']:.1f}%")

    # Plot
    if not args.no_plot:
        plot_results(
            returns=returns,
            train_losses=history["train_losses"],
            predictions=predictions,
            analysis=analysis,
            ticker=args.ticker,
            save_path=str(exp.get_figure_path("results.png")),
        )

    # Save model
    exp.save_model(model, "model.pt")

    print(f"\nAll outputs saved to: {exp.dir}")


if __name__ == "__main__":
    main()
