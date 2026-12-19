from typing import Any, Dict

from .code_execution_evaluator import CodeExecutionEvaluator
from .llm_as_judge_evaluator import LLMAsJudgeEvaluator
from .text_alignment_evaluator import TextAlignmentEvaluator
from .text_exact_match_evaluator import TextExactMatchEvaluator


class EvaluatorFactory:
    """
    Factory class to get evaluator instances by type.
    """

    _evaluator_map: Dict[str, type] = {
        "llm_as_judge": LLMAsJudgeEvaluator,
        "exact_match": TextExactMatchEvaluator,
        "text_alignment": TextAlignmentEvaluator,
        "code_execution": CodeExecutionEvaluator,
    }

    @classmethod
    def get_evaluator(cls, name: str, **kwargs: Any):
        """
        Get an evaluator instance by type.

        Args:
            name (str): The type of evaluator to instantiate.
            **kwargs: Additional keyword arguments to pass to the evaluator.

        Returns:
            An instance of the requested evaluator.

        Raises:
            ValueError: If the evaluator type is not recognized.
        """
        if not isinstance(name, str):
            raise TypeError(f"Evaluator name must be a string, got {type(name).__name__}")
        if name not in cls._evaluator_map:
            raise ValueError(f"Unknown evaluator type '{name}'. Available types: {list(cls._evaluator_map.keys())}")
        evaluator_cls = cls._evaluator_map[name]
        try:
            return evaluator_cls(**kwargs)
        except Exception as e:
            raise RuntimeError(f"Failed to instantiate evaluator '{name}': {e}") from e
