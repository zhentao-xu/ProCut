from typing import Callable, override

import numpy as np

from procut._logging import logger

from .abstract_attribution import AbstractAttributionEstimationMethod

DEFAULT_NUM_SAMPLES: int = 100


class SHAPAttributionEstimationMethod(AbstractAttributionEstimationMethod):
    """Feature importance method using SHAP."""

    def __init__(self, num_sample: int | None = None) -> None:
        super().__init__()
        self.num_sample = num_sample if num_sample is not None else DEFAULT_NUM_SAMPLES

    @override
    def run(self, prompt_mask_scorer_func: Callable[[np.ndarray], np.ndarray], num_features: int) -> list[float]:
        """
        Compute feature importance for a given model with SHAP, on a single instance.

        Args:
            model_wrapper (Callable[[np.ndarray], np.ndarray]):
                a function that takes feature mask as input and output performance metric.
            num_features (int): number of features to compute importance for.

        Returns:
            list[float]: feature importances.
        """

        import shap

        # background represents the case when all features are off.
        # why there is only one row? it's because we have wrapped the multiple instances inside the model_wrapper_func.
        background = np.zeros((1, num_features))

        # X represents the case when all features are on.
        # why there is only one row? it's because we have wrapped the multiple instances inside the model_wrapper_func.
        X = np.ones((1, num_features))

        # Estimate Shapley values
        explainer = shap.KernelExplainer(prompt_mask_scorer_func, background, silent=True)
        shap_values = explainer.shap_values(X, nsamples=self.num_sample, silent=True)

        # return the Shapley values for the single instance.
        if shap_values.shape[0] == 1:
            return shap_values[0].tolist()
        else:
            # Handle multiple instances
            logger.error("We haven't yet implemented SHAP for multiple instances.")
            raise NotImplementedError("We haven't yet implemented SHAP for multiple instances.")
