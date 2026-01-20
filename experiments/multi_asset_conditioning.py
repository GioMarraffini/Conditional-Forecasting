#!/usr/bin/env python3
"""
Multi-Asset Conditioning Experiment.

Tests whether conditioning a flow on asset class improves predictions
when training on multiple related assets.

Key design decisions:
1. Same train/test day indices across all assets (avoids correlation leakage)
2. Z-score normalization using train statistics only
3. Evaluation on original scale (undo normalization)
4. Compare: individual KDEs, pooled KDE, unconditional flow, conditional flow
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats
import matplotlib.pyplot as plt
from pathlib import Path
from zuko.flows import NSF

from conditional_flows import download_financial_data, calculate_returns
from conditional_flows.experiment import Experiment


# ============================================================================
# Model Definition
# ============================================================================

class AssetConditionedFlow(nn.Module):
    """
    Normalizing flow conditioned on asset class (one-hot).
    
    The context is [past_returns..., asset_one_hot...].
    """
    
    def __init__(
        self,
        n_assets: int,
        lookback: int = 3,
        hidden_features: list[int] = None,
        num_transforms: int = 2,
    ):
        super().__init__()
        
        if hidden_features is None:
            hidden_features = [16]
        
        # Context = lookback returns + one-hot asset encoding
        context_dim = lookback + n_assets
        
        self.flow = NSF(
            features=1,
            context=context_dim,
            hidden_features=hidden_features,
            transforms=num_transforms,
        )
        self.n_assets = n_assets
        self.lookback = lookback
    
    def forward(self, past_returns: torch.Tensor, asset_ids: torch.Tensor):
        """
        Args:
            past_returns: (batch, lookback) normalized past returns
            asset_ids: (batch,) integer asset IDs
        """
        # One-hot encode asset IDs
        one_hot = torch.zeros(asset_ids.size(0), self.n_assets, device=asset_ids.device)
        one_hot.scatter_(1, asset_ids.unsqueeze(1), 1.0)
        
        # Concatenate context
        context = torch.cat([past_returns, one_hot], dim=1)
        
        return self.flow(context)
    
    def forward_unconditioned(self, past_returns: torch.Tensor):
        """Forward pass ignoring asset conditioning (zeros for one-hot)."""
        zeros = torch.zeros(past_returns.size(0), self.n_assets, device=past_returns.device)
        context = torch.cat([past_returns, zeros], dim=1)
        return self.flow(context)


# ============================================================================
# Data Loading and Preprocessing
# ============================================================================

def load_multi_asset_data(
    tickers: list[str],
    period: str = "5y",
    lookback: int = 3,
) -> dict:
    """
    Load data for multiple assets.
    
    Returns dict with returns and sequences per asset.
    """
    data = {}
    min_len = float("inf")
    
    for ticker in tickers:
        try:
            prices, dates = download_financial_data(ticker, period)
            returns = calculate_returns(prices, as_percentage=False)  # Keep as decimals
            
            if len(returns) < lookback + 10:
                print(f"  Skipping {ticker}: insufficient data")
                continue
            
            # Create sequences
            n = len(returns) - lookback
            targets = np.zeros(n)
            contexts = np.zeros((n, lookback))
            
            for i in range(n):
                contexts[i] = returns[i:i + lookback]
                targets[i] = returns[i + lookback]
            
            data[ticker] = {
                "returns": returns,
                "targets": targets,
                "contexts": contexts,
                "dates": dates[lookback:],
            }
            min_len = min(min_len, n)
            print(f"  {ticker}: {n} sequences")
            
        except Exception as e:
            print(f"  Skipping {ticker}: {e}")
    
    # Truncate all to same length (align by most recent dates)
    print(f"\nAligning to {min_len} sequences (most recent)")
    for ticker in data:
        data[ticker]["targets"] = data[ticker]["targets"][-min_len:]
        data[ticker]["contexts"] = data[ticker]["contexts"][-min_len:]
        data[ticker]["dates"] = data[ticker]["dates"][-min_len:]
    
    return data


def create_train_test_split(
    data: dict,
    n_test: int = 250,
    seed: int = 42,
) -> tuple:
    """
    Create train/test split with SAME indices across all assets.
    
    This prevents correlation leakage - if day D is in test for GLD,
    it's also in test for SLV (they might be correlated that day).
    """
    tickers = list(data.keys())
    n_samples = len(data[tickers[0]]["targets"])
    
    # Same shuffle for all assets
    rng = np.random.default_rng(seed)
    all_idx = np.arange(n_samples)
    rng.shuffle(all_idx)
    
    test_idx = np.sort(all_idx[:n_test])
    train_idx = np.sort(all_idx[n_test:])
    
    return train_idx, test_idx


def normalize_data(
    data: dict,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[dict, dict]:
    """
    Z-score normalize using TRAIN statistics only.
    
    Returns normalized data and normalization stats for later denormalization.
    """
    norm_stats = {}
    normalized = {}
    
    for ticker, asset_data in data.items():
        # Compute stats on TRAIN targets only
        train_targets = asset_data["targets"][train_idx]
        mean = train_targets.mean()
        std = train_targets.std()
        
        norm_stats[ticker] = {"mean": mean, "std": std}
        
        # Normalize all targets and contexts
        normalized[ticker] = {
            "targets": (asset_data["targets"] - mean) / std,
            "contexts": (asset_data["contexts"] - mean) / std,  # Same normalization
        }
        
        print(f"  {ticker}: mean={mean*100:.4f}%, std={std*100:.4f}%")
    
    return normalized, norm_stats


def prepare_tensors(
    normalized: dict,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict:
    """Prepare PyTorch tensors for training."""
    tickers = list(normalized.keys())
    n_assets = len(tickers)
    ticker_to_id = {t: i for i, t in enumerate(tickers)}
    
    # Combine all assets
    train_targets, train_contexts, train_asset_ids = [], [], []
    test_targets, test_contexts, test_asset_ids = [], [], []
    
    for ticker, norm_data in normalized.items():
        asset_id = ticker_to_id[ticker]
        
        # Train
        train_targets.append(norm_data["targets"][train_idx])
        train_contexts.append(norm_data["contexts"][train_idx])
        train_asset_ids.append(np.full(len(train_idx), asset_id))
        
        # Test
        test_targets.append(norm_data["targets"][test_idx])
        test_contexts.append(norm_data["contexts"][test_idx])
        test_asset_ids.append(np.full(len(test_idx), asset_id))
    
    return {
        "train_targets": torch.tensor(np.concatenate(train_targets), dtype=torch.float32).unsqueeze(1),
        "train_contexts": torch.tensor(np.concatenate(train_contexts), dtype=torch.float32),
        "train_asset_ids": torch.tensor(np.concatenate(train_asset_ids), dtype=torch.long),
        "test_targets": torch.tensor(np.concatenate(test_targets), dtype=torch.float32).unsqueeze(1),
        "test_contexts": torch.tensor(np.concatenate(test_contexts), dtype=torch.float32),
        "test_asset_ids": torch.tensor(np.concatenate(test_asset_ids), dtype=torch.long),
        "tickers": tickers,
        "ticker_to_id": ticker_to_id,
    }


# ============================================================================
# Baselines
# ============================================================================

def compute_kde_baselines(
    data: dict,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict:
    """
    Compute KDE baselines on ORIGINAL scale (not normalized).
    
    Returns NLLs for:
    - Individual KDE per asset (train on that asset, test on that asset)
    - Pooled KDE (train on all assets, test on all assets)
    """
    tickers = list(data.keys())
    
    # Individual KDEs
    individual_train_nlls = {}
    individual_test_nlls = {}
    
    for ticker, asset_data in data.items():
        train_y = asset_data["targets"][train_idx]
        test_y = asset_data["targets"][test_idx]
        
        kde = stats.gaussian_kde(train_y)
        individual_train_nlls[ticker] = -np.log(kde(train_y) + 1e-10).mean()
        individual_test_nlls[ticker] = -np.log(kde(test_y) + 1e-10).mean()
    
    # Pooled KDE (on original scale - different assets have different scales!)
    # This is intentionally "wrong" to show why we need conditioning
    all_train = np.concatenate([data[t]["targets"][train_idx] for t in tickers])
    all_test = np.concatenate([data[t]["targets"][test_idx] for t in tickers])
    
    pooled_kde = stats.gaussian_kde(all_train)
    pooled_train_nll = -np.log(pooled_kde(all_train) + 1e-10).mean()
    pooled_test_nll = -np.log(pooled_kde(all_test) + 1e-10).mean()
    
    # Average individual NLLs (proper baseline)
    avg_individual_train = np.mean(list(individual_train_nlls.values()))
    avg_individual_test = np.mean(list(individual_test_nlls.values()))
    
    return {
        "individual_train": individual_train_nlls,
        "individual_test": individual_test_nlls,
        "avg_individual_train": avg_individual_train,
        "avg_individual_test": avg_individual_test,
        "pooled_train": pooled_train_nll,
        "pooled_test": pooled_test_nll,
    }


# ============================================================================
# Training
# ============================================================================

def train_flow(
    model: nn.Module,
    train_loader: DataLoader,
    test_tensors: dict,
    epochs: int = 100,
    lr: float = 1e-3,
    use_conditioning: bool = True,
    norm_stats: dict = None,
    data: dict = None,
    test_idx: np.ndarray = None,
) -> dict:
    """
    Train flow and track losses on ORIGINAL scale.
    
    To evaluate on original scale:
    1. Get log_prob on normalized data
    2. Adjust for Jacobian of normalization: log_prob_original = log_prob_normalized + log(std)
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    history = {"train_loss": [], "test_loss": []}
    best_test = float("inf")
    patience_counter = 0
    patience = 15
    
    tickers = list(norm_stats.keys())
    n_assets = len(tickers)
    n_test_per_asset = len(test_idx)
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0
        for targets, contexts, asset_ids in train_loader:
            optimizer.zero_grad()
            
            if use_conditioning:
                dist = model(contexts, asset_ids)
            else:
                dist = model.forward_unconditioned(contexts)
            
            loss = -dist.log_prob(targets).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Evaluate on ORIGINAL scale
        model.eval()
        test_nlls = []
        
        with torch.no_grad():
            for i, ticker in enumerate(tickers):
                # Get this asset's test data
                start = i * n_test_per_asset
                end = (i + 1) * n_test_per_asset
                
                targets = test_tensors["test_targets"][start:end]
                contexts = test_tensors["test_contexts"][start:end]
                asset_ids = test_tensors["test_asset_ids"][start:end]
                
                if use_conditioning:
                    dist = model(contexts, asset_ids)
                else:
                    dist = model.forward_unconditioned(contexts)
                
                # Log prob on normalized scale
                log_prob_norm = dist.log_prob(targets)
                
                # Adjust for Jacobian: if y = (x - mu) / sigma, then
                # log p(x) = log p(y) + log(1/sigma) = log p(y) - log(sigma)
                std = norm_stats[ticker]["std"]
                log_prob_original = log_prob_norm - np.log(std)
                
                test_nlls.append(-log_prob_original.mean().item())
        
        test_loss = np.mean(test_nlls)
        
        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        
        # Early stopping
        if test_loss < best_test:
            best_test = test_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    history["best_test"] = best_test
    history["final_epoch"] = len(history["train_loss"])
    
    return history


# ============================================================================
# Main
# ============================================================================

def main():
    # Configuration
    TICKERS = ["GLD", "SLV", "GDX", "USO", "COPX"]  # Commodities
    PERIOD = "5y"
    LOOKBACK = 3
    N_TEST = 250
    EPOCHS = 150
    LR = 1e-3
    SEED = 42
    HIDDEN = [16]
    TRANSFORMS = 2
    
    # Create experiment
    config = {
        "tickers": TICKERS,
        "period": PERIOD,
        "lookback": LOOKBACK,
        "n_test": N_TEST,
        "epochs": EPOCHS,
        "lr": LR,
        "seed": SEED,
        "hidden_features": HIDDEN,
        "num_transforms": TRANSFORMS,
    }
    exp = Experiment("multi_asset_conditioning", config=config)
    
    print("=" * 70)
    print("  MULTI-ASSET CONDITIONING EXPERIMENT")
    print("=" * 70)
    print(f"Experiment directory: {exp.dir}")
    
    # Load data
    print(f"\n[1] Loading data for {len(TICKERS)} assets...")
    data = load_multi_asset_data(TICKERS, PERIOD, LOOKBACK)
    
    if len(data) < 2:
        print("ERROR: Need at least 2 assets")
        return
    
    tickers = list(data.keys())
    n_assets = len(tickers)
    n_samples = len(data[tickers[0]]["targets"])
    
    print(f"\n    Assets loaded: {tickers}")
    print(f"    Sequences per asset: {n_samples}")
    print(f"    Total sequences: {n_samples * n_assets}")
    
    # Train/test split (SAME indices for all assets)
    print(f"\n[2] Creating train/test split (same days across assets)...")
    train_idx, test_idx = create_train_test_split(data, N_TEST, SEED)
    print(f"    Train: {len(train_idx)} days × {n_assets} assets = {len(train_idx) * n_assets}")
    print(f"    Test:  {len(test_idx)} days × {n_assets} assets = {len(test_idx) * n_assets}")
    
    # Compute KDE baselines (on original scale)
    print(f"\n[3] Computing KDE baselines (original scale)...")
    kde_baselines = compute_kde_baselines(data, train_idx, test_idx)
    
    print(f"\n    Individual KDEs (test NLL):")
    for ticker, nll in kde_baselines["individual_test"].items():
        print(f"      {ticker}: {nll:.4f}")
    print(f"      Average: {kde_baselines['avg_individual_test']:.4f}")
    print(f"\n    Pooled KDE (test NLL): {kde_baselines['pooled_test']:.4f}")
    
    # Normalize data
    print(f"\n[4] Normalizing data (z-score using train stats)...")
    normalized, norm_stats = normalize_data(data, train_idx, test_idx)
    
    # Prepare tensors
    print(f"\n[5] Preparing tensors...")
    tensors = prepare_tensors(normalized, train_idx, test_idx)
    
    train_dataset = TensorDataset(
        tensors["train_targets"],
        tensors["train_contexts"],
        tensors["train_asset_ids"],
    )
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    # Model info
    model = AssetConditionedFlow(n_assets, LOOKBACK, HIDDEN, TRANSFORMS)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n    Model: hidden={HIDDEN}, transforms={TRANSFORMS}")
    print(f"    Parameters: {n_params:,}")
    print(f"    Params/samples ratio: 1:{len(train_idx) * n_assets // n_params}")
    
    # Train UNCONDITIONAL flow
    print(f"\n[6] Training UNCONDITIONAL flow...")
    torch.manual_seed(SEED)
    uncond_model = AssetConditionedFlow(n_assets, LOOKBACK, HIDDEN, TRANSFORMS)
    uncond_history = train_flow(
        uncond_model, train_loader, tensors,
        epochs=EPOCHS, lr=LR, use_conditioning=False,
        norm_stats=norm_stats, data=data, test_idx=test_idx,
    )
    print(f"    Best test NLL: {uncond_history['best_test']:.4f} (epoch {uncond_history['final_epoch']})")
    
    # Train CONDITIONAL flow
    print(f"\n[7] Training CONDITIONAL flow (asset-conditioned)...")
    torch.manual_seed(SEED)
    cond_model = AssetConditionedFlow(n_assets, LOOKBACK, HIDDEN, TRANSFORMS)
    cond_history = train_flow(
        cond_model, train_loader, tensors,
        epochs=EPOCHS, lr=LR, use_conditioning=True,
        norm_stats=norm_stats, data=data, test_idx=test_idx,
    )
    print(f"    Best test NLL: {cond_history['best_test']:.4f} (epoch {cond_history['final_epoch']})")
    
    # Results summary
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY (Test NLL on Original Scale)")
    print("=" * 70)
    
    print(f"\n{'Method':<35} {'Test NLL':>10}")
    print("-" * 47)
    print(f"{'Pooled KDE (naive)':<35} {kde_baselines['pooled_test']:>10.4f}")
    print(f"{'Individual KDEs (averaged)':<35} {kde_baselines['avg_individual_test']:>10.4f}")
    print(f"{'Unconditional Flow':<35} {uncond_history['best_test']:>10.4f}")
    print(f"{'Conditional Flow (asset-aware)':<35} {cond_history['best_test']:>10.4f}")
    
    print("\n" + "-" * 47)
    
    best_kde = kde_baselines['avg_individual_test']
    uncond_vs_kde = "BEATS" if uncond_history['best_test'] < best_kde else "LOSES to"
    cond_vs_uncond = "BEATS" if cond_history['best_test'] < uncond_history['best_test'] else "LOSES to"
    cond_vs_kde = "BEATS" if cond_history['best_test'] < best_kde else "LOSES to"
    
    print(f"Unconditional {uncond_vs_kde} Individual KDEs: {best_kde - uncond_history['best_test']:+.4f}")
    print(f"Conditional {cond_vs_uncond} Unconditional: {uncond_history['best_test'] - cond_history['best_test']:+.4f}")
    print(f"Conditional {cond_vs_kde} Individual KDEs: {best_kde - cond_history['best_test']:+.4f}")
    
    # Plot training curves
    print("\n[8] Generating training curves plot...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs_uncond = range(1, len(uncond_history["test_loss"]) + 1)
    epochs_cond = range(1, len(cond_history["test_loss"]) + 1)
    
    # Baselines (horizontal lines)
    ax.axhline(kde_baselines["pooled_test"], color="gray", linestyle=":", 
               label=f"Pooled KDE: {kde_baselines['pooled_test']:.3f}", alpha=0.7)
    ax.axhline(kde_baselines["avg_individual_test"], color="red", linestyle="--", 
               label=f"Individual KDEs (avg): {kde_baselines['avg_individual_test']:.3f}", linewidth=2)
    
    # Flow training curves (test loss on original scale)
    ax.plot(epochs_uncond, uncond_history["test_loss"], 
            color="blue", label=f"Unconditional Flow: {uncond_history['best_test']:.3f}", alpha=0.8)
    ax.plot(epochs_cond, cond_history["test_loss"], 
            color="green", label=f"Conditional Flow: {cond_history['best_test']:.3f}", alpha=0.8)
    
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Test NLL (Original Scale)", fontsize=12)
    ax.set_title(f"Multi-Asset Conditioning: {', '.join(tickers)}", fontsize=14)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    
    # Set y-axis limits to focus on relevant range
    all_vals = (
        uncond_history["test_loss"] + cond_history["test_loss"] + 
        [kde_baselines["avg_individual_test"], kde_baselines["pooled_test"]]
    )
    y_min, y_max = min(all_vals), max(all_vals)
    margin = (y_max - y_min) * 0.1
    ax.set_ylim(y_min - margin, y_max + margin)
    
    plt.tight_layout()
    
    # Save plot to experiment directory
    plot_path = exp.get_figure_path("training_curves.png")
    fig.savefig(plot_path, dpi=150)
    print(f"    Saved to: {plot_path}")
    
    # Per-asset breakdown
    print("\n" + "=" * 70)
    print("  PER-ASSET BREAKDOWN")
    print("=" * 70)
    print(f"\n{'Asset':<10} {'KDE':>10} {'Uncond':>10} {'Cond':>10} {'Best':>10}")
    print("-" * 52)
    
    n_test_per_asset = len(test_idx)
    
    cond_model.eval()
    uncond_model.eval()
    
    with torch.no_grad():
        for i, ticker in enumerate(tickers):
            start = i * n_test_per_asset
            end = (i + 1) * n_test_per_asset
            
            targets = tensors["test_targets"][start:end]
            contexts = tensors["test_contexts"][start:end]
            asset_ids = tensors["test_asset_ids"][start:end]
            std = norm_stats[ticker]["std"]
            
            # Unconditional
            log_prob_uncond = uncond_model.forward_unconditioned(contexts).log_prob(targets)
            uncond_nll = -(log_prob_uncond - np.log(std)).mean().item()
            
            # Conditional
            log_prob_cond = cond_model(contexts, asset_ids).log_prob(targets)
            cond_nll = -(log_prob_cond - np.log(std)).mean().item()
            
            kde_nll = kde_baselines["individual_test"][ticker]
            best = min(kde_nll, uncond_nll, cond_nll)
            best_method = "KDE" if best == kde_nll else ("Uncond" if best == uncond_nll else "Cond")
            
            print(f"{ticker:<10} {kde_nll:>10.4f} {uncond_nll:>10.4f} {cond_nll:>10.4f} {best_method:>10}")
    
    # Save experiment outputs
    print(f"\n[9] Saving experiment outputs...")
    
    # Save models
    exp.save_model(uncond_model, "unconditional_flow.pt")
    exp.save_model(cond_model, "conditional_flow.pt")
    
    # Save training histories
    exp.save_history({
        "unconditional": uncond_history,
        "conditional": cond_history,
    })
    
    # Save metrics
    metrics = {
        "kde_baselines": {
            "individual_test": kde_baselines["individual_test"],
            "avg_individual_test": kde_baselines["avg_individual_test"],
            "pooled_test": kde_baselines["pooled_test"],
        },
        "flow_results": {
            "unconditional_best_test": uncond_history["best_test"],
            "unconditional_final_epoch": uncond_history["final_epoch"],
            "conditional_best_test": cond_history["best_test"],
            "conditional_final_epoch": cond_history["final_epoch"],
        },
        "n_assets": n_assets,
        "n_train_samples": len(train_idx) * n_assets,
        "n_test_samples": len(test_idx) * n_assets,
        "model_parameters": sum(p.numel() for p in cond_model.parameters()),
    }
    exp.save_metrics(metrics)
    
    # Save normalization stats
    exp._save_json("normalization_stats.json", norm_stats)
    
    print(f"  Models saved to: {exp.dir}")
    print(f"  Metrics and history saved to: {exp.dir}")
    
    plt.show()


if __name__ == "__main__":
    main()
