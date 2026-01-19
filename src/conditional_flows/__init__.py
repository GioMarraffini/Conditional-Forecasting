"""Conditional Flows - Normalizing flows for financial time series forecasting."""

from conditional_flows.data import download_financial_data, calculate_returns, create_sequences
from conditional_flows.models import ConditionalFinancialFlow
from conditional_flows.training import Trainer
from conditional_flows.evaluation import evaluate_predictions, analyze_predictive_power, KDEBaseline
from conditional_flows.experiment import Experiment, load_experiment
from conditional_flows.training import grid_search

__version__ = "0.1.0"

__all__ = [
    "download_financial_data",
    "calculate_returns",
    "create_sequences",
    "ConditionalFinancialFlow",
    "Trainer",
    "evaluate_predictions",
    "analyze_predictive_power",
    "Experiment",
    "load_experiment",
    "grid_search",
    "KDEBaseline",
]
