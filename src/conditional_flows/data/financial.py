"""Financial data loading and preprocessing."""

import numpy as np
import torch


def download_financial_data(ticker: str = "GLD", period: str = "5y") -> tuple[np.ndarray, list]:
    """
    Download financial data using yfinance.

    Args:
        ticker: Stock/ETF ticker symbol (e.g., "GLD", "SPY", "BTC-USD", "AAPL")
        period: Time period to download ("1y", "2y", "5y", "10y", "max")

    Returns:
        Tuple of (prices array, dates list)

    Raises:
        ImportError: If yfinance is not installed
        ValueError: If no data found for ticker
    """
    import yfinance as yf

    print(f"Downloading {ticker} data for {period}...")
    data = yf.download(ticker, period=period, progress=False)

    if len(data) == 0:
        raise ValueError(f"No data found for {ticker}")

    prices = data["Close"].values.flatten()
    dates = data.index.tolist()

    return prices, dates


def calculate_returns(prices: np.ndarray, as_percentage: bool = True) -> np.ndarray:
    """
    Calculate daily returns from price series.

    Args:
        prices: Array of closing prices
        as_percentage: If True, return percentage changes (default: True)

    Returns:
        Array of daily returns
    """
    returns = np.diff(prices) / prices[:-1]
    if as_percentage:
        returns *= 100
    return returns


def create_sequences(
    returns: np.ndarray, lookback: int = 3
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create dataset of (target, context) pairs for conditional flow training.

    Args:
        returns: Array of daily returns
        lookback: Number of past days to use as context

    Returns:
        Tuple of (targets, contexts) tensors
        - targets: shape (N, 1) - next day's return
        - contexts: shape (N, lookback) - past returns
    """
    n = len(returns) - lookback

    targets = np.zeros((n, 1))
    contexts = np.zeros((n, lookback))

    for i in range(n):
        contexts[i] = returns[i : i + lookback]
        targets[i, 0] = returns[i + lookback]

    return (
        torch.tensor(targets, dtype=torch.float32),
        torch.tensor(contexts, dtype=torch.float32),
    )
