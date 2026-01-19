"""Baseline models for comparison."""

import numpy as np
from scipy import stats


class KDEBaseline:
    """
    Kernel Density Estimation baseline.
    
    Fits a non-parametric density estimate on the training data.
    This represents the best you can do without using any context/conditioning.
    
    The negative log-likelihood of the KDE serves as a reference:
    - If conditional flow < KDE: the flow learned the marginal distribution
    - If conditional flow < unconditional flow: conditioning helps
    """

    def __init__(self, bandwidth: str = "scott"):
        """
        Args:
            bandwidth: KDE bandwidth selection method ("scott" or "silverman")
        """
        self.bandwidth = bandwidth
        self.kde = None
        self._nll = None

    def fit(self, data: np.ndarray) -> "KDEBaseline":
        """
        Fit KDE to training data.

        Args:
            data: Training data array of shape (N,) or (N, 1)

        Returns:
            self
        """
        data = np.asarray(data).flatten()
        self.kde = stats.gaussian_kde(data, bw_method=self.bandwidth)
        return self

    def log_prob(self, data: np.ndarray) -> np.ndarray:
        """Compute log probability of data under the KDE."""
        data = np.asarray(data).flatten()
        return np.log(self.kde(data) + 1e-10)

    def nll(self, data: np.ndarray) -> float:
        """Compute mean negative log-likelihood."""
        return -self.log_prob(data).mean()

    def fit_nll(self, train_data: np.ndarray, val_data: np.ndarray) -> float:
        """Fit on train data and return NLL on val data."""
        self.fit(train_data)
        self._nll = self.nll(val_data)
        return self._nll

    @property
    def val_nll(self) -> float:
        """Return cached validation NLL after fit_nll()."""
        if self._nll is None:
            raise ValueError("Call fit_nll() first")
        return self._nll


def compute_baseline_nll(train_targets: np.ndarray, val_targets: np.ndarray) -> float:
    """
    Convenience function to compute KDE baseline NLL.

    Args:
        train_targets: Training target values
        val_targets: Validation target values

    Returns:
        Mean negative log-likelihood on validation set
    """
    baseline = KDEBaseline()
    return baseline.fit_nll(train_targets, val_targets)
