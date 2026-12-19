"""
This method is essentially NOT a feature importance method, because it skip the attribution step and directly goto the compression step.

However, we need this step as the baseline for computing the relative accuracy of various other feature compression methods.
"""

from typing import Callable

import numpy as np
from pydantic import BaseModel, Field

from procut._logging import logger


class LLMExperimentMasks(BaseModel):
    """
    The LLM should return:
      - masks: list[list[int]]
    """

    masks: list[list[int]] = Field(...)
    rationale: str | None = None


class BruteForceFeatureCompressionOutput(BaseModel):
    map_mask_size_to_mask: dict[int, list[int]] = Field(default_factory=dict)
    map_mask_size_to_score: dict[int, float] = Field(default_factory=dict)


class LLMExperimentScoreModel(BaseModel):
    """
    The LLM should return:
      - ranking: list[int]
      - rationale: str
    """

    ranking: list[int] = Field(...)
    rationale: str | None = None


class BruteForceFeatureCompression:
    """Find the best nonempty mask for every cardinality by exhaustive search."""

    def run(
        self,
        model_wrapper_func: Callable[[np.ndarray], np.ndarray],
        num_features: int,
        **kwargs,
    ) -> BruteForceFeatureCompressionOutput:
        """
        Compute feature importance using brute force by exhausting all the possible combinations:
        """
        # Step 1: Generate initial experiments
        # ------------------------------------

        # Generate all possible binary combinations for num_features
        all_combinations_masks = np.array(list(np.ndindex(tuple([2] * num_features))))
        logger.info(f"Generated {len(all_combinations_masks)} combinations for {num_features} features")

        res = BruteForceFeatureCompressionOutput()

        # Evaluate masks with cardinality 1 to k
        for curr_k in range(1, num_features + 1):
            # Filter masks that have exactly curr_k ones
            valid_masks = all_combinations_masks[np.sum(all_combinations_masks, axis=1) == curr_k]

            logger.info(f"Found {len(valid_masks)} masks with exactly {curr_k} ones")
            # Compute performance for valid masks
            curr_perf = model_wrapper_func(valid_masks)

            # Track best mask and score for this cardinality
            best_idx = np.argmax(curr_perf)
            res.map_mask_size_to_mask[curr_k] = valid_masks[best_idx].tolist()
            res.map_mask_size_to_score[curr_k] = float(curr_perf[best_idx])
        return res
