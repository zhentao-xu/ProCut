from abc import ABC, abstractmethod
from typing import Any, override

from procut._logging import logger
from procut.evaluator import AbstractEvaluator
from procut.evaluator.constants import (
    KEY_ANSWER_TO_BE_EVALUATED,
    KEY_GOLDEN_ANSWER,
    KEY_QUESTION,
)
from procut.evaluator.models import BaseEvaluationResult


class BaseQAEvaluator[R: BaseEvaluationResult](AbstractEvaluator, ABC):
    """
    Abstract base class for QA evaluators.

    This class defines the interface for evaluators that assess the correctness
    of answers to QA tasks, given a question and an optional golden (reference) answer.
    """

    @override
    def __str__(self) -> str:
        return f"[{self.__class__.__name__}]"

    def evaluate(self, question: str, answer_to_be_evaluated: str, golden_answer: str, **kwargs: Any) -> R:
        """
        Evaluates the correctness of a user-provided answer against a golden answer.
        """
        kwargs = self._update_kwargs_with_qal(
            question=question, answer_to_be_evaluated=answer_to_be_evaluated, golden_answer=golden_answer, **kwargs
        )
        return self._evaluate(**kwargs)

    @abstractmethod
    def _evaluate(self, **kwargs: dict[str, Any]) -> R:
        raise NotImplementedError(f"Subclasses {self.__class__.__name__} must implement the method '_evaluate'.")

    def _update_kwargs_with_qal(
        self,
        question: str,
        answer_to_be_evaluated: str,
        golden_answer: str | None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Ensures that the kwargs dictionary contains the required QA fields:
        question, answer_to_be_evaluated, and golden_answer. If any of these keys
        already exist in kwargs, a warning is logged and the provided value will
        overwrite the existing one.

        Args:
            question (str): The question string.
            answer_to_be_evaluated (str): The answer to be evaluated.
            golden_answer (str | None): The reference (golden) answer.
            **kwargs: Additional keyword arguments.

        Returns:
            dict[str, Any]: Updated kwargs with QA fields set.
        """
        updated_kwargs = dict(kwargs)  # Make a shallow copy to avoid side effects

        if KEY_QUESTION in updated_kwargs:
            logger.warning(
                f"'{KEY_QUESTION}' is already present in kwargs; it will be overwritten with the provided value."
            )
        updated_kwargs[KEY_QUESTION] = question

        if KEY_ANSWER_TO_BE_EVALUATED in updated_kwargs:
            logger.warning(
                f"'{KEY_ANSWER_TO_BE_EVALUATED}' is already present in kwargs; it will be overwritten with the provided value."
            )
        updated_kwargs[KEY_ANSWER_TO_BE_EVALUATED] = answer_to_be_evaluated

        if KEY_GOLDEN_ANSWER in updated_kwargs:
            logger.warning(
                f"'{KEY_GOLDEN_ANSWER}' is already present in kwargs; it will be overwritten with the provided value."
            )
        updated_kwargs[KEY_GOLDEN_ANSWER] = golden_answer

        return updated_kwargs
