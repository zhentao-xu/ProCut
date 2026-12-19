from typing import Any, Dict

from .abstract_attribution import AbstractAttributionEstimationMethod
from .brute_force_compression import BruteForceFeatureCompression
from .greedy_forward_attribution import GreedyForwardAttributionEstimationMethod
from .lasso_attribution import LASSOAttributionEstimationMethod
from .leave_one_out_attribution import LeaveOneOutAttributionEstimationMethod
from .llm_mask_and_rank_attribution import LLMMaskerAndRankerAttributionEstimationMethod
from .random_attribution import RandomAttributionEstimationMethod
from .shap_attribution import SHAPAttributionEstimationMethod
from .vanilla_llm_attribution import VanillaAttributionEstimationMethod


class AttributionEstimationFactory:
    """
    Factory class to get attribution estimation method instances by type.
    """

    _attribution_map: Dict[str, type] = {
        "lasso": LASSOAttributionEstimationMethod,
        "loo": LeaveOneOutAttributionEstimationMethod,
        "shap": SHAPAttributionEstimationMethod,
        "greedy_forward": GreedyForwardAttributionEstimationMethod,
        "llm_mask_and_rank": LLMMaskerAndRankerAttributionEstimationMethod,
        "random": RandomAttributionEstimationMethod,
        "brute_force": BruteForceFeatureCompression,
        "vanilla_llm": VanillaAttributionEstimationMethod,
    }

    @classmethod
    def get_attribution_method(
        cls, name: str, **kwargs: Any
    ) -> AbstractAttributionEstimationMethod | BruteForceFeatureCompression:
        """
        Get an attribution estimation method instance by type.

        Args:
            name (str): The type of attribution estimation method to instantiate.
            **kwargs: Additional keyword arguments to pass to the method.

        Returns:
            An instance of the requested attribution estimation method.

        Raises:
            ValueError: If the method type is not recognized.
        """
        if not isinstance(name, str):
            raise TypeError(f"Attribution method name must be a string, got {type(name).__name__}")
        if name not in cls._attribution_map:
            raise ValueError(
                f"Unknown attribution estimation method '{name}'. Available types: {list(cls._attribution_map.keys())}"
            )
        method_cls = cls._attribution_map[name]
        try:
            return method_cls(**kwargs)
        except Exception as e:
            raise RuntimeError(f"Failed to instantiate attribution estimation method '{name}': {e}") from e
