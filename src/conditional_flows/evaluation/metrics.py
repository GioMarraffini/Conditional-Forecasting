"""Evaluation metrics and analysis functions."""

import numpy as np
import torch


def evaluate_predictions(
    model,
    targets: torch.Tensor,
    contexts: torch.Tensor,
    n_samples: int = 500,
    device: str = "cpu",
) -> dict:
    """
    Evaluate model predictions against actual values.

    Args:
        model: Trained conditional flow model
        targets: Actual target values
        contexts: Context tensors
        n_samples: Number of samples per context for estimating conditional mean
        device: Device to run evaluation on

    Returns:
        Dictionary with predictions and uncertainty estimates
    """
    model.eval()
    device = torch.device(device)

    conditional_means = []
    conditional_stds = []

    with torch.no_grad():
        for i in range(len(contexts)):
            ctx = contexts[i : i + 1].expand(n_samples, -1).to(device)
            dist = model(ctx)
            samples = dist.sample().cpu().numpy().flatten()
            conditional_means.append(samples.mean())
            conditional_stds.append(samples.std())

    return {
        "means": np.array(conditional_means),
        "stds": np.array(conditional_stds),
        "actuals": targets.numpy().flatten(),
    }


def analyze_predictive_power(predictions: dict) -> dict:
    """
    Analyze whether conditioning provides predictive power.

    Args:
        predictions: Dictionary from evaluate_predictions

    Returns:
        Dictionary with analysis metrics
    """
    means = predictions["means"]
    actuals = predictions["actuals"]

    # Correlation
    correlation = np.corrcoef(means, actuals)[0, 1]

    # Error metrics
    rmse = np.sqrt(np.mean((means - actuals) ** 2))
    mae = np.mean(np.abs(means - actuals))

    # Direction accuracy
    direction_accuracy = np.mean(np.sign(means) == np.sign(actuals))

    # Baseline comparison (predicting 0 always)
    baseline_rmse = np.sqrt(np.mean(actuals**2))
    improvement = (baseline_rmse - rmse) / baseline_rmse * 100

    return {
        "correlation": correlation,
        "rmse": rmse,
        "mae": mae,
        "direction_accuracy": direction_accuracy,
        "baseline_rmse": baseline_rmse,
        "improvement_over_baseline": improvement,
    }
