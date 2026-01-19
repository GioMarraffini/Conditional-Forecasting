"""Plotting functions for results visualization."""

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def plot_results(
    returns: np.ndarray,
    train_losses: list,
    predictions: dict,
    analysis: dict,
    ticker: str,
    save_path: str | None = None,
) -> None:
    """
    Create comprehensive visualization of flow training and prediction results.

    Args:
        returns: Historical return data
        train_losses: Training loss history
        predictions: Dictionary from evaluate_predictions
        analysis: Dictionary from analyze_predictive_power
        ticker: Asset ticker symbol
        save_path: Optional path to save the figure
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # Plot 1: Historical returns distribution
    axes[0, 0].hist(
        returns, bins=80, density=True, alpha=0.7, color="steelblue", edgecolor="white"
    )
    axes[0, 0].axvline(x=0, color="red", linestyle="--", alpha=0.7, label="Zero")
    axes[0, 0].axvline(
        x=returns.mean(),
        color="green",
        linestyle="--",
        alpha=0.7,
        label=f"Mean: {returns.mean():.3f}%",
    )
    axes[0, 0].set_title(f"{ticker} Daily Returns Distribution")
    axes[0, 0].set_xlabel("Daily Return (%)")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Training loss
    axes[0, 1].plot(train_losses, color="coral", linewidth=1.5)
    axes[0, 1].set_title("Training Loss (Negative Log-Likelihood)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("NLL")
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Predicted vs Actual scatter
    means = predictions["means"]
    actuals = predictions["actuals"]

    axes[0, 2].scatter(actuals, means, alpha=0.3, s=10, c="steelblue")

    min_val = min(actuals.min(), means.min())
    max_val = max(actuals.max(), means.max())
    axes[0, 2].plot(
        [min_val, max_val], [min_val, max_val], "r--", alpha=0.7, label="Perfect"
    )

    slope, intercept, r_value, _, _ = stats.linregress(actuals, means)
    x_line = np.linspace(min_val, max_val, 100)
    axes[0, 2].plot(
        x_line,
        slope * x_line + intercept,
        "g-",
        alpha=0.7,
        label=f"Fit (r={r_value:.3f})",
    )

    axes[0, 2].set_title("Predicted vs Actual Returns")
    axes[0, 2].set_xlabel("Actual Return (%)")
    axes[0, 2].set_ylabel("Predicted Mean (%)")
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # Plot 4: Prediction error distribution
    errors = means - actuals
    axes[1, 0].hist(
        errors, bins=50, density=True, alpha=0.7, color="coral", edgecolor="white"
    )
    axes[1, 0].axvline(x=0, color="black", linestyle="--", alpha=0.7)
    axes[1, 0].axvline(
        x=errors.mean(),
        color="blue",
        linestyle="--",
        alpha=0.7,
        label=f"Mean: {errors.mean():.4f}%",
    )
    axes[1, 0].set_title("Prediction Error Distribution")
    axes[1, 0].set_xlabel("Error (%)")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 5: Uncertainty vs error
    stds = predictions["stds"]
    abs_errors = np.abs(errors)
    axes[1, 1].scatter(stds, abs_errors, alpha=0.3, s=10, c="steelblue")
    axes[1, 1].set_title("Uncertainty vs Absolute Error")
    axes[1, 1].set_xlabel("Predicted Std (%)")
    axes[1, 1].set_ylabel("Absolute Error (%)")
    axes[1, 1].grid(True, alpha=0.3)

    # Plot 6: Summary statistics
    summary_text = (
        f"=== Predictive Analysis ===\n\n"
        f"Correlation: {analysis['correlation']:.4f}\n"
        f"RMSE: {analysis['rmse']:.4f}%\n"
        f"MAE: {analysis['mae']:.4f}%\n"
        f"Direction Accuracy: {analysis['direction_accuracy']*100:.1f}%\n"
        f"\n"
        f"=== Baseline Comparison ===\n\n"
        f"Baseline RMSE: {analysis['baseline_rmse']:.4f}%\n"
        f"Improvement: {analysis['improvement_over_baseline']:.1f}%\n"
    )

    axes[1, 2].text(
        0.1,
        0.9,
        summary_text,
        transform=axes[1, 2].transAxes,
        fontsize=11,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )
    axes[1, 2].axis("off")
    axes[1, 2].set_title("Analysis Summary")

    plt.suptitle(
        f"Conditional Flow Analysis: {ticker} Price Prediction",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Results saved to: {save_path}")

    plt.show()


def plot_distributions(
    model,
    test_contexts: list,
    n_samples: int = 2000,
    device: str = "cpu",
    save_path: str | None = None,
) -> None:
    """
    Compare conditional distributions for different contexts.

    Args:
        model: Trained conditional flow model
        test_contexts: List of context tensors to compare
        n_samples: Number of samples per context
        device: Device to run sampling on
        save_path: Optional path to save the figure
    """
    import torch

    model.eval()
    device = torch.device(device)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(test_contexts)))

    with torch.no_grad():
        for i, ctx in enumerate(test_contexts):
            context = ctx.unsqueeze(0).expand(n_samples, -1).to(device)
            dist = model(context)
            samples = dist.sample().cpu().numpy().flatten()

            ctx_vals = ctx.numpy()
            label = f"[{ctx_vals[0]:.1f}, {ctx_vals[1]:.1f}, {ctx_vals[2]:.1f}]%"
            ax.hist(
                samples,
                bins=50,
                density=True,
                alpha=0.5,
                color=colors[i],
                label=label,
                edgecolor="none",
            )

    ax.set_title("Conditional Distributions for Different Contexts")
    ax.set_xlabel("Predicted Return (%)")
    ax.set_ylabel("Density")
    ax.legend(title="Past 3 days")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()
