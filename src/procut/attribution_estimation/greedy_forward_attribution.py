from typing import Callable

import numpy as np
import tqdm

from procut._logging import logger

from .abstract_attribution import AbstractAttributionEstimationMethod


class GreedyForwardAttributionEstimationMethod(AbstractAttributionEstimationMethod):
    """
    Feature importance method using Greedy Forward Selection.
    """

    def run(self, prompt_mask_scorer_func: Callable[[np.ndarray], np.ndarray], num_features: int) -> list[float]:
        """
        Compute feature importance using Greedy Forward Selection.

        Args:
            prompt_mask_scorer_func:
                A function that takes a boolean array of shape (1, num_features)
                and returns a performance metric (float) for that configuration.
            num_features (int): Number of features (prompt components).

        Returns:
            list[float]: A list of feature importances of length num_features.
        """

        selected_features = []
        remaining_features = list(range(num_features))

        # Baseline performance with no features
        baseline_mask = np.zeros((1, num_features), dtype=int)
        baseline_performance = float(np.asarray(prompt_mask_scorer_func(baseline_mask)).item())
        logger.info(f"Baseline performance (no features): {baseline_performance}")

        for step in tqdm.tqdm(range(num_features), desc="Greedy Forward Selection"):
            best_improvement = -np.inf
            best_feature = None

            for feature in remaining_features:
                candidate_features = selected_features + [feature]
                mask = np.zeros((1, num_features), dtype=int)
                mask[0, candidate_features] = 1
                performance = float(np.asarray(prompt_mask_scorer_func(mask)).item())
                improvement = performance - baseline_performance

                logger.debug(f"Evaluating feature {feature}: improvement = {improvement}")

                if improvement > best_improvement:
                    best_improvement = improvement
                    best_feature = feature

            if best_feature is None:
                logger.warning("No further improvement. Stopping early.")
                break

            # Update selected and remaining features
            selected_features.append(best_feature)
            remaining_features.remove(best_feature)

            # Assign importance based on improvement
            baseline_performance += best_improvement  # Update baseline for next step

            logger.info(f"Step {step + 1}: Selected feature {best_feature} with improvement {best_improvement}")

        # Preserve the rank-based scale: the first selection gets 0, the next -1, and so on.
        importance = [0.0] * num_features
        for i, feature_idx in enumerate(selected_features):
            importance[feature_idx] = -i

        return importance
