from typing import Callable

import numpy as np

from procut._logging import logger

from .abstract_attribution import AbstractAttributionEstimationMethod


class RandomAttributionEstimationMethod(AbstractAttributionEstimationMethod):
    """Return a random ranking as a baseline."""

    def run(
        self,
        prompt_mask_scorer_func: Callable[[np.ndarray], np.ndarray],
        num_features: int,
        prompt_components: list[str] | None = None,
    ) -> list[float]:
        """
        Compute feature importance for a given model random strategy.


        Args:
            model_wrapper (Callable[[np.ndarray], np.ndarray]): a function that takes feature mask as input and output performance metric.
            num_features (int): number of features to compute importance for.

        Returns:
            list[float]: feature importances as the contribution of each feature to the model performance.
        """

        # Randomly permute feature indices
        feature_order = np.random.permutation(range(num_features))
        logger.debug(f"Random feature order: {feature_order}")

        importance = [0.0] * num_features
        for i, feature_idx in enumerate(feature_order):
            importance[feature_idx] = -i

        return importance
