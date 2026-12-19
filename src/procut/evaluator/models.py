from typing import override

from pydantic import BaseModel


class BaseEvaluationResult(BaseModel):
    pass

    @property
    def true_north_score(self) -> float:
        """
        Returns the main metric for this benchmark result (accuracy).
        """
        raise NotImplementedError("Subclasses must implement true_north_score.")


class CorrectnessEvaluationResult(BaseEvaluationResult):
    is_correct: bool

    @override
    @property
    def true_north_score(self) -> float:
        """
        Returns the main metric for this benchmark result (accuracy).
        """
        return float(self.is_correct)


class TextAlignmentEvaluationResult(BaseEvaluationResult):
    f1_score: float
    precision: float
    recall: float
    bleu: float
    rouge1: float

    @override
    @property
    def true_north_score(self) -> float:
        """
        Returns the main metric for this benchmark result (accuracy).
        """
        return self.f1_score
