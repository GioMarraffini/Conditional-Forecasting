#!/usr/bin/env python3
"""
Experiment: Compare conditional flow vs unconditional flow vs KDE baseline.

This experiment trains both conditional and unconditional flows and compares
their performance against a KDE baseline. The key questions:

1. Does the flow learn the marginal distribution better than KDE?
2. Does conditioning on past returns improve predictions?

Expected behavior:
- Both flows should eventually beat the KDE baseline
- If conditioning helps, conditional flow should beat unconditional
- If EMH holds, conditional ≈ unconditional (past doesn't predict future)
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

from conditional_flows import (
    ConditionalFinancialFlow,
    Experiment,
    calculate_returns,
    create_sequences,
    download_financial_data,
)
from conditional_flows.evaluation import KDEBaseline
from conditional_flows.training.trainer import Trainer


def train_with_baseline_tracking(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    baseline_nll: float,
    epochs: int = 200,
    lr: float = 1e-3,
    early_stopping_patience: int = 30,
    device: str = "cpu",
) -> dict:
    """
    Train model while tracking loss relative to baseline.

    Returns history with train_losses, val_losses, and baseline reference.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    history = {
        "train_losses": [],
        "val_losses": [],
        "baseline_nll": baseline_nll,
    }

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        n_batches = 0
        for x, context in train_loader:
            x, context = x.to(device), context.to(device)
            optimizer.zero_grad()
            loss = -model(context).log_prob(x).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            n_batches += 1
        history["train_losses"].append(train_loss / n_batches)

        # Validate
        model.eval()
        val_loss = 0.0
        n_batches = 0
        with torch.no_grad():
            for x, context in val_loader:
                x, context = x.to(device), context.to(device)
                val_loss -= model(context).log_prob(x).mean().item()
                n_batches += 1
        avg_val = val_loss / n_batches
        history["val_losses"].append(avg_val)
        scheduler.step(avg_val)

        # Early stopping
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= early_stopping_patience:
            break

    # Restore best
    if best_state:
        model.load_state_dict(best_state)
    history["best_val_loss"] = best_val_loss
    history["best_epoch"] = len(history["val_losses"]) - patience_counter

    return history


def plot_loss_comparison(
    conditional_history: dict,
    unconditional_history: dict,
    baseline_nll: float,
    save_path: str | None = None,
) -> None:
    """Plot training curves comparing all three approaches."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs_cond = range(1, len(conditional_history["val_losses"]) + 1)
    epochs_uncond = range(1, len(unconditional_history["val_losses"]) + 1)
    max_epochs = max(len(epochs_cond), len(epochs_uncond))

    # Left plot: Training losses
    ax1.plot(epochs_cond, conditional_history["train_losses"], "b-", label="Conditional (train)", alpha=0.7)
    ax1.plot(epochs_uncond, unconditional_history["train_losses"], "g-", label="Unconditional (train)", alpha=0.7)
    ax1.axhline(y=baseline_nll, color="r", linestyle="--", label=f"KDE Baseline ({baseline_nll:.3f})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Negative Log-Likelihood")
    ax1.set_title("Training Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, max_epochs)

    # Right plot: Validation losses
    ax2.plot(epochs_cond, conditional_history["val_losses"], "b-", label="Conditional (val)", linewidth=2)
    ax2.plot(epochs_uncond, unconditional_history["val_losses"], "g-", label="Unconditional (val)", linewidth=2)
    ax2.axhline(y=baseline_nll, color="r", linestyle="--", label=f"KDE Baseline ({baseline_nll:.3f})", linewidth=2)

    # Mark best epochs
    best_cond = conditional_history["best_epoch"]
    best_uncond = unconditional_history["best_epoch"]
    ax2.axvline(x=best_cond, color="b", linestyle=":", alpha=0.5)
    ax2.axvline(x=best_uncond, color="g", linestyle=":", alpha=0.5)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Negative Log-Likelihood")
    ax2.set_title("Validation Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, max_epochs)

    # Add summary text
    cond_best = conditional_history["best_val_loss"]
    uncond_best = unconditional_history["best_val_loss"]

    summary = (
        f"Best Val NLL:\n"
        f"  KDE Baseline:  {baseline_nll:.4f}\n"
        f"  Unconditional: {uncond_best:.4f} ({(baseline_nll - uncond_best)/baseline_nll*100:+.1f}%)\n"
        f"  Conditional:   {cond_best:.4f} ({(baseline_nll - cond_best)/baseline_nll*100:+.1f}%)\n"
        f"\n"
        f"Cond vs Uncond: {(uncond_best - cond_best)/uncond_best*100:+.1f}%"
    )
    ax2.text(0.98, 0.98, summary, transform=ax2.transAxes, fontsize=9,
             verticalalignment="top", horizontalalignment="right",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
             fontfamily="monospace")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.show()


def main():
    # Config
    config = {
        "ticker": "GLD",
        "period": "5y",
        "lookback": 3,
        "hidden_features": [16],
        "num_transforms": 2,
        "epochs": 200,
        "lr": 5e-3,
        "batch_size": 64,
        "early_stopping_patience": 30,
    }

    exp = Experiment(
        name="baseline_comparison",
        output_dir="outputs",
        config=config,
    )

    print("=" * 60)
    print("  Baseline Comparison Experiment")
    print("=" * 60)
    print(f"  Output: {exp.dir}")

    # Load data
    print(f"\nLoading {config['ticker']} data...")
    prices, _ = download_financial_data(config["ticker"], config["period"])
    returns = calculate_returns(prices)
    targets, contexts = create_sequences(returns, lookback=config["lookback"])

    n_train = int(len(targets) * 0.8)
    train_targets, val_targets = targets[:n_train], targets[n_train:]
    train_contexts, val_contexts = contexts[:n_train], contexts[n_train:]

    print(f"  Train: {n_train}, Val: {len(targets) - n_train}")

    # Data loaders
    train_loader = DataLoader(
        TensorDataset(train_targets, train_contexts),
        batch_size=config["batch_size"], shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(val_targets, val_contexts),
        batch_size=config["batch_size"]
    )

    # Unconditional loader (context is zeros - model learns to ignore it)
    zeros_train = torch.zeros_like(train_contexts)
    zeros_val = torch.zeros_like(val_contexts)
    uncond_train_loader = DataLoader(
        TensorDataset(train_targets, zeros_train),
        batch_size=config["batch_size"], shuffle=True
    )
    uncond_val_loader = DataLoader(
        TensorDataset(val_targets, zeros_val),
        batch_size=config["batch_size"]
    )

    # 1. KDE Baseline
    print("\n[1/3] Fitting KDE baseline...")
    baseline = KDEBaseline()
    baseline_nll = baseline.fit_nll(
        train_targets.numpy().flatten(),
        val_targets.numpy().flatten()
    )
    print(f"       KDE Baseline NLL: {baseline_nll:.4f}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 2. Unconditional Flow
    print("\n[2/3] Training unconditional flow...")
    uncond_model = ConditionalFinancialFlow(
        context_features=config["lookback"],
        hidden_features=config["hidden_features"],
        num_transforms=config["num_transforms"],
    )
    uncond_history = train_with_baseline_tracking(
        uncond_model, uncond_train_loader, uncond_val_loader,
        baseline_nll, config["epochs"], config["lr"],
        config["early_stopping_patience"], device
    )
    print(f"       Best Val NLL: {uncond_history['best_val_loss']:.4f} (epoch {uncond_history['best_epoch']})")

    # 3. Conditional Flow
    print("\n[3/3] Training conditional flow...")
    cond_model = ConditionalFinancialFlow(
        context_features=config["lookback"],
        hidden_features=config["hidden_features"],
        num_transforms=config["num_transforms"],
    )
    cond_history = train_with_baseline_tracking(
        cond_model, train_loader, val_loader,
        baseline_nll, config["epochs"], config["lr"],
        config["early_stopping_patience"], device
    )
    print(f"       Best Val NLL: {cond_history['best_val_loss']:.4f} (epoch {cond_history['best_epoch']})")

    # Summary
    print("\n" + "=" * 60)
    print("  Results Summary")
    print("=" * 60)
    print(f"  KDE Baseline NLL:     {baseline_nll:.4f}")
    print(f"  Unconditional NLL:    {uncond_history['best_val_loss']:.4f}")
    print(f"  Conditional NLL:      {cond_history['best_val_loss']:.4f}")
    print()

    improvement_uncond = (baseline_nll - uncond_history['best_val_loss']) / baseline_nll * 100
    improvement_cond = (baseline_nll - cond_history['best_val_loss']) / baseline_nll * 100
    cond_vs_uncond = (uncond_history['best_val_loss'] - cond_history['best_val_loss']) / uncond_history['best_val_loss'] * 100

    print(f"  Unconditional vs Baseline: {improvement_uncond:+.2f}%")
    print(f"  Conditional vs Baseline:   {improvement_cond:+.2f}%")
    print(f"  Conditional vs Unconditional: {cond_vs_uncond:+.2f}%")

    if abs(cond_vs_uncond) < 1:
        print("\n  -> Conditioning provides minimal benefit.")
        print("     Consistent with Efficient Market Hypothesis.")
    elif cond_vs_uncond > 0:
        print("\n  -> Conditioning improves predictions!")
    else:
        print("\n  -> Conditioning hurts (possible overfitting to context).")

    # Save results
    results = {
        "baseline_nll": baseline_nll,
        "unconditional_best_nll": uncond_history["best_val_loss"],
        "conditional_best_nll": cond_history["best_val_loss"],
        "improvement_uncond_vs_baseline": improvement_uncond,
        "improvement_cond_vs_baseline": improvement_cond,
        "improvement_cond_vs_uncond": cond_vs_uncond,
        "n_train": n_train,
        "n_val": len(targets) - n_train,
        "device": device,
    }
    exp.save_metrics(results)

    exp.save_history({
        "conditional": cond_history,
        "unconditional": uncond_history,
    })

    # Save models
    exp.save_model(cond_model, "conditional_model.pt")
    exp.save_model(uncond_model, "unconditional_model.pt")
    print(f"\n  Models saved to: {exp.dir}")

    # Plot
    print("\nGenerating comparison plot...")
    plot_loss_comparison(
        cond_history,
        uncond_history,
        baseline_nll,
        save_path=str(exp.get_figure_path("loss_comparison.png")),
    )

    # Summary of saved files
    print(f"\n" + "=" * 60)
    print(f"  All outputs saved to: {exp.dir}")
    print("=" * 60)
    print("  Files:")
    print("    - config.json (experiment configuration)")
    print("    - metrics.json (final results)")
    print("    - history.json (training curves)")
    print("    - conditional_model.pt")
    print("    - unconditional_model.pt")
    print("    - figures/loss_comparison.png")


if __name__ == "__main__":
    main()
