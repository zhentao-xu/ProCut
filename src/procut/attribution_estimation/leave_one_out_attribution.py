from typing import Callable

import numpy as np

from procut._logging import logger

from .abstract_attribution import AbstractAttributionEstimationMethod


class LeaveOneOutAttributionEstimationMethod(AbstractAttributionEstimationMethod):
    """Feature importance method using leave-one-out strategy."""

    def run(
        self,
        prompt_mask_scorer_func: Callable[[np.ndarray], np.ndarray],
        num_features: int,
        prompt_components: list[str] | None = None,
    ) -> list[float]:
        """
        Compute feature importance for a given model with leave-one-out strategy.

        Algorithm Complexity: O(n_features)

        Args:
            model_wrapper (Callable[[np.ndarray], np.ndarray]): a function that takes feature mask as input and output performance metric.
            num_features (int): number of features to compute importance for.

        Returns:
            list[float]: feature importances as the contribution of each feature to the model performance.
        """

        if prompt_components is not None:
            logger.warning("Leave-one-out does not use prompt components. Ignoring the prompt components.")

        # Baseline performance with all features
        X_baseline = np.ones((1, num_features))
        baseline_output = prompt_mask_scorer_func(X_baseline)[0]

        feature_importances = np.zeros(num_features)

        for feature_idx in range(num_features):
            X_leave_one_out = X_baseline.copy()
            # Remove the feature by setting it to 0
            X_leave_one_out[:, feature_idx] = 0
            output = prompt_mask_scorer_func(X_leave_one_out)[0]

            # Importance is the decrease in performance
            importance = baseline_output - output
            feature_importances[feature_idx] = importance

        if baseline_output > 0:
            feature_importances = feature_importances / baseline_output

        return feature_importances.tolist()
