"""Hyperparameter search utilities."""

import itertools
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

from conditional_flows.evaluation import analyze_predictive_power, evaluate_predictions
from conditional_flows.experiment import Experiment
from conditional_flows.models import ConditionalFinancialFlow
from conditional_flows.training.trainer import Trainer


@dataclass
class SearchResult:
    """Result from a single hyperparameter configuration."""

    config: dict[str, Any]
    metrics: dict[str, float]
    history: dict[str, list]
    best_val_loss: float
    n_params: int


def grid_search(
    targets: torch.Tensor,
    contexts: torch.Tensor,
    param_grid: dict[str, list],
    train_split: float = 0.8,
    batch_size: int = 64,
    epochs: int = 200,
    early_stopping_patience: int = 20,
    output_dir: str = "outputs",
    experiment_name: str = "grid_search",
    verbose: bool = True,
) -> tuple[list[SearchResult], Experiment]:
    """
    Perform grid search over hyperparameter configurations.

    Args:
        targets: Target tensor (N, 1)
        contexts: Context tensor (N, lookback)
        param_grid: Dictionary mapping param names to lists of values to try
            Supported params: hidden_features, num_transforms, lr
        train_split: Fraction of data for training
        batch_size: Batch size for training
        epochs: Max epochs per config
        early_stopping_patience: Early stopping patience
        output_dir: Base output directory
        experiment_name: Name for this search experiment
        verbose: Print progress

    Returns:
        Tuple of (results, experiment):
        - results: List of SearchResult sorted by best_val_loss (ascending)
        - experiment: Experiment object for saving additional outputs

    Example:
        param_grid = {
            "hidden_features": [[16], [32], [16, 16]],
            "num_transforms": [2, 3],
            "lr": [1e-3, 5e-4],
        }
        results, exp = grid_search(targets, contexts, param_grid)
    """
    # Create experiment for the search
    exp = Experiment(
        name=experiment_name,
        output_dir=output_dir,
        config={"param_grid": param_grid, "epochs": epochs, "batch_size": batch_size},
    )

    if verbose:
        print(f"Grid Search: {exp.dir}")
        print("=" * 60)

    # Prepare data
    n_train = int(len(targets) * train_split)
    train_loader = DataLoader(
        TensorDataset(targets[:n_train], contexts[:n_train]),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(targets[n_train:], contexts[n_train:]),
        batch_size=batch_size,
    )

    lookback = contexts.shape[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Generate all combinations
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    combinations = list(itertools.product(*param_values))

    if verbose:
        print(f"Testing {len(combinations)} configurations...\n")

    results = []

    for i, combo in enumerate(combinations):
        config = dict(zip(param_names, combo))

        # Extract model params with defaults
        hidden_features = config.get("hidden_features", [32])
        num_transforms = config.get("num_transforms", 2)
        lr = config.get("lr", 1e-3)

        # Create model
        model = ConditionalFinancialFlow(
            context_features=lookback,
            hidden_features=hidden_features,
            num_transforms=num_transforms,
        )
        n_params = sum(p.numel() for p in model.parameters())

        if verbose:
            print(f"[{i+1}/{len(combinations)}] {config}")
            print(f"         Parameters: {n_params:,}")

        # Train
        trainer = Trainer(model, lr=lr, device=device)
        history = trainer.train(
            train_loader,
            val_loader,
            epochs=epochs,
            early_stopping_patience=early_stopping_patience,
            verbose=False,
        )

        # Evaluate
        predictions = evaluate_predictions(
            model, targets[n_train:], contexts[n_train:], device=device
        )
        metrics = analyze_predictive_power(predictions)

        result = SearchResult(
            config=config,
            metrics=metrics,
            history=history,
            best_val_loss=history["best_val_loss"],
            n_params=n_params,
        )
        results.append(result)

        if verbose:
            print(f"         Val Loss: {result.best_val_loss:.4f} (epoch {history['best_epoch']})")
            print(f"         Correlation: {metrics['correlation']:.4f}")
            print()

    # Sort by validation loss
    results.sort(key=lambda r: r.best_val_loss)

    # Save results summary
    summary = {
        "best_config": results[0].config,
        "best_val_loss": results[0].best_val_loss,
        "best_metrics": results[0].metrics,
        "all_results": [
            {
                "config": r.config,
                "val_loss": r.best_val_loss,
                "n_params": r.n_params,
                "correlation": r.metrics["correlation"],
                "direction_accuracy": r.metrics["direction_accuracy"],
            }
            for r in results
        ],
    }
    exp._save_json("search_results.json", summary)

    if verbose:
        print("=" * 60)
        print("Best Configuration:")
        print(f"  Config: {results[0].config}")
        print(f"  Parameters: {results[0].n_params:,}")
        print(f"  Val Loss: {results[0].best_val_loss:.4f}")
        print(f"  Correlation: {results[0].metrics['correlation']:.4f}")
        print(f"\nResults saved to: {exp.dir}")

    return results, exp
