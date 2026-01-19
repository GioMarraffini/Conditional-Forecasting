"""Conditional normalizing flow models."""

import torch.nn as nn
from zuko.flows import NSF


class ConditionalFinancialFlow(nn.Module):
    """
    Conditional normalizing flow for financial time series prediction.

    Uses Neural Spline Flows (NSF) from the zuko library to model the conditional
    distribution P(return_t | return_{t-k}, ..., return_{t-1}).

    Args:
        context_features: Number of past days to condition on
        hidden_features: List of hidden layer sizes for the flow networks
        num_transforms: Number of flow transformations to stack
    """

    def __init__(
        self,
        context_features: int = 3,
        hidden_features: list[int] | None = None,
        num_transforms: int = 5,
    ):
        super().__init__()

        if hidden_features is None:
            hidden_features = [64, 64]

        self.flow = NSF(
            features=1,
            context=context_features,
            hidden_features=hidden_features,
            transforms=num_transforms,
        )

    def forward(self, context):
        """
        Get the conditional distribution given context.

        Args:
            context: Past returns tensor of shape (batch_size, context_features)

        Returns:
            Distribution object that supports .log_prob() and .sample()
        """
        return self.flow(context)

    def log_prob(self, x, context):
        """Compute log probability of x given context."""
        dist = self.forward(context)
        return dist.log_prob(x)

    def sample(self, context, n_samples: int = 1):
        """Sample from the conditional distribution."""
        dist = self.forward(context)
        return dist.sample((n_samples,))
