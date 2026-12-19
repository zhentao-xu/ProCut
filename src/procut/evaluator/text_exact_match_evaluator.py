"""Evaluator for exact match correctness between user and golden answers."""

from typing import Any, override

from .abstract_qa_evaluator import BaseQAEvaluator
from .constants import KEY_ANSWER_TO_BE_EVALUATED, KEY_GOLDEN_ANSWER
from .models import CorrectnessEvaluationResult
from .utils import (
    DEFAULT_ANSWER_COMPARER,
    DEFAULT_ANSWER_PARSER,
    DEFAULT_GOLDEN_ANSWER_PARSER,
    AnswerComparer,
    AnswerParser,
)


class TextExactMatchEvaluator(BaseQAEvaluator[CorrectnessEvaluationResult]):
    """Evaluator for exact match correctness between user and golden answers. This method report correct iff
    ```
        answer_comparer(answer_parser(answer_to_be_evaluated), answer_parser(golden_answer)) == True
    ```

    This evaluator compares a user-provided answer to a golden (reference) answer
    using configurable parsing and comparison logic.
    """

    def __init__(
        self,
        choices: list[str] | None = None,
        answer_parser: AnswerParser = DEFAULT_ANSWER_PARSER,
        golden_answer_parser: AnswerParser = DEFAULT_GOLDEN_ANSWER_PARSER,
        answer_comparer: AnswerComparer = DEFAULT_ANSWER_COMPARER,
    ) -> None:
        """Initializes the TextExactMatchEvaluator.

        Args:
            choices: Optional list of answer choices (not used in evaluation).
            answer_parser: Parser for the answer to be evaluated.
            golden_answer_parser: Parser for the golden answer.
            answer_comparer: Comparer for parsed answers.
        """
        super().__init__()
        self.choices = choices
        self.answer_parser = answer_parser
        self.golden_answer_parser = golden_answer_parser
        self.answer_comparer = answer_comparer

    @override
    def __str__(self) -> str:
        res = f"{self.__class__.__name__}(\n\tanswer_parser={self.answer_parser};\n\tgolden_answer_parser={self.golden_answer_parser};\n\tanswer_comparer={self.answer_comparer}\n)"
        print(res)
        return res

    @override
    def __repr__(self) -> str:
        return str(self)

    def _evaluate(self, **kwargs: Any) -> CorrectnessEvaluationResult:
        """Compares the user's answer with the golden answer for exact match.

        Args:
            **kwargs: Should contain 'answer_to_be_evaluated' and 'golden_answer'.

        Returns:
            CorrectnessEvaluationResult: The result of the comparison.
        """
        answer_to_be_evaluated = kwargs[KEY_ANSWER_TO_BE_EVALUATED]
        golden_answer = kwargs[KEY_GOLDEN_ANSWER]

        if not answer_to_be_evaluated or answer_to_be_evaluated.strip() == "":
            evaluation_result = CorrectnessEvaluationResult(is_correct=False)
        else:
            # Parse both answers using the provided parsers.
            parsed_answer = self.answer_parser.parse_answer(answer_to_be_evaluated)
            parsed_golden_answer = self.golden_answer_parser.parse_answer(golden_answer)

            # Compare the parsed answers.
            is_correct = self.answer_comparer.compare(parsed_answer, parsed_golden_answer)
            evaluation_result = CorrectnessEvaluationResult(is_correct=is_correct)

        return evaluation_result
