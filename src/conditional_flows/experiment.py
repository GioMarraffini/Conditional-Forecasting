"""Experiment management with structured output directories and metadata."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any


class Experiment:
    """
    Manages experiment output directory structure and metadata.

    Creates a timestamped directory for each experiment containing:
    - config.json: All hyperparameters and settings
    - metrics.json: Final evaluation metrics
    - history.json: Training history
    - figures/: Plots and visualizations

    Args:
        name: Short experiment name (e.g., "gld_baseline")
        output_dir: Base output directory (default: "outputs")
        config: Dictionary of experiment configuration
    """

    def __init__(
        self,
        name: str,
        output_dir: str = "outputs",
        config: dict[str, Any] | None = None,
    ):
        self.name = name
        self.config = config or {}
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create directory structure: outputs/{name}_{timestamp}/
        self.dir = Path(output_dir) / f"{name}_{self.timestamp}"
        self.figures_dir = self.dir / "figures"

        self.dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(exist_ok=True)

        # Save config immediately
        self._save_config()

    def _save_config(self) -> None:
        """Save experiment configuration."""
        config_with_meta = {
            "experiment_name": self.name,
            "timestamp": self.timestamp,
            "created_at": datetime.now().isoformat(),
            **self.config,
        }
        self._save_json("config.json", config_with_meta)

    def _save_json(self, filename: str, data: dict) -> Path:
        """Save dictionary as JSON file."""
        path = self.dir / filename
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        return path

    def save_metrics(self, metrics: dict[str, Any]) -> Path:
        """Save evaluation metrics."""
        return self._save_json("metrics.json", metrics)

    def save_history(self, history: dict[str, list]) -> Path:
        """Save training history."""
        return self._save_json("history.json", history)

    def get_figure_path(self, name: str) -> Path:
        """Get path for saving a figure."""
        return self.figures_dir / name

    def save_model(self, model, filename: str = "model.pt") -> Path:
        """Save model checkpoint."""
        import torch

        path = self.dir / filename
        torch.save(model.state_dict(), path)
        return path

    def log(self, message: str) -> None:
        """Append message to experiment log."""
        log_path = self.dir / "log.txt"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "a") as f:
            f.write(f"[{timestamp}] {message}\n")

    def __repr__(self) -> str:
        return f"Experiment(name={self.name}, dir={self.dir})"


def load_experiment(path: str | Path) -> dict[str, Any]:
    """
    Load experiment data from a directory.

    Args:
        path: Path to experiment directory

    Returns:
        Dictionary with config, metrics, and history
    """
    path = Path(path)
    result = {}

    for name in ["config", "metrics", "history"]:
        json_path = path / f"{name}.json"
        if json_path.exists():
            with open(json_path) as f:
                result[name] = json.load(f)

    return result
