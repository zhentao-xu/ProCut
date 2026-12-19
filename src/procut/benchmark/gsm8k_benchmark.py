"""
Module for GSM8K Benchmarking.

This module implements a benchmarking pipeline to evaluate a large language model's
performance on the GSM8K dataset, utilizing prompts and evaluators for correctness scoring.
"""

from typing import Callable, Literal

from pydantic import Field, model_validator

from procut.benchmark.abstract_qa_benchmark import BaseQABenchmarkResult
from procut.dataset import BaseQADataset, GSM8KDataset
from procut.evaluator.llm_as_judge_evaluator import CorrectnessEvaluationResult
from procut.evaluator.text_exact_match_evaluator import TextExactMatchEvaluator
from procut.evaluator.utils import (
    DEFAULT_ANSWER_COMPARER,
    DEFAULT_ANSWER_PARSER,
    AnswerParser,
)
from procut.models import LLMExecutionResult, OAIMessage
from procut.utils.llm_utils import invoke_llm

from .abstract_benchmark import BaseBenchmarkConfig, LLMStatistics
from .abstract_qa_benchmark import BaseQABenchmark


class GSM8KBenchmarkConfig(BaseBenchmarkConfig):
    """
    Configuration for GSM8K Benchmark.

    Attributes:
        split: Dataset split to use ("train", "validation", "test").
        question_ids: List of question indices to evaluate.
        parallelism: Number of parallel threads for evaluation.
        lm_config_for_evaluator: Configuration for the evaluator LLM.
        lm_config_for_answering: Configuration for the answering LLM.
    """

    split: Literal["train", "validation", "test"]


class GSM8KBenchmarkResult(BaseQABenchmarkResult):
    """
    Result class for GSM8K Benchmarking.

    Attributes:
        config: Configuration used for the benchmark.
        correctness: Mapping of question IDs to correctness values.
        llm_execution_results: Mapping of question IDs to LLM execution results.
        accuracy: Overall accuracy of the benchmark.
    """

    config: GSM8KBenchmarkConfig
    correctness: dict[int, bool] = Field(default_factory=dict)
    accuracy: float = 0.0

    @property
    def true_north_score(self) -> float:
        return self.accuracy

    @model_validator(mode="before")
    @classmethod
    def calculate_accuracy(cls, values: dict) -> dict:
        config = values.get("config")
        correctness = values.get("correctness", {})
        if config and isinstance(correctness, dict):
            question_ids: list[int] = config.question_ids
            correct_count = sum(correctness.get(q_id, False) for q_id in question_ids)
            values["accuracy"] = (correct_count / len(question_ids)) if question_ids else 0.0
        return values


GSM8K_GOLDEN_ANSWER_PARSER = AnswerParser(regex_patterns=[r"####\s*(\S+)"])


class GSM8KBenchmark(BaseQABenchmark[GSM8KBenchmarkConfig, BaseQADataset, GSM8KBenchmarkResult]):
    """
    GSM8K Benchmarking Class.

    Evaluates a language model on the GSM8K dataset using a custom prompt template
    and evaluator for correctness scoring.
    """

    def __init__(
        self,
        config: GSM8KBenchmarkConfig,
        *,
        dataset: BaseQADataset | None = None,
        llm_invoker: Callable[[str], str] | None = None,
    ) -> None:
        """Optionally supply local rows and an answer function for offline evaluation."""
        super().__init__(
            config=config,
            dataset=GSM8KDataset(config.split) if dataset is None else dataset,
            evaluator=TextExactMatchEvaluator(
                answer_parser=DEFAULT_ANSWER_PARSER,
                golden_answer_parser=GSM8K_GOLDEN_ANSWER_PARSER,
                answer_comparer=DEFAULT_ANSWER_COMPARER,
            ),
            llm_invoker=llm_invoker
            or (
                lambda prompt: invoke_llm(
                    messages=[OAIMessage(role="user", content=prompt)],
                    lm_id=config.lm_config_for_answering.lm_id,
                    output_type="string",
                    additional_kwargs=config.lm_config_for_answering.lm_args,
                )
            ),
        )

    def _build_benchmark_result(
        self,
        evaluation_results: dict[int, CorrectnessEvaluationResult],
        llm_execution_results: dict[int, LLMExecutionResult],
        llm_statistics: LLMStatistics,
    ) -> GSM8KBenchmarkResult:
        return GSM8KBenchmarkResult(
            config=self.config,
            correctness={idx: result.is_correct for idx, result in evaluation_results.items()},
            llm_execution_results=llm_execution_results,
            llm_statistics=llm_statistics,
        )

    def get_dataset(self) -> BaseQADataset:
        return self.dataset
