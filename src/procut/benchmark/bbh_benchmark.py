"""
Module for BigBench Benchmarking.

This module implements a benchmarking pipeline to evaluate a large language model's
performance on the BigBench Hard (BBH) dataset, utilizing prompts and evaluators for correctness scoring.
"""

from typing import Literal

from pydantic import Field, model_validator

from procut._logging import logger
from procut.benchmark.abstract_qa_benchmark import (
    BaseQABenchmark,
    BaseQABenchmarkConfig,
    BaseQABenchmarkResult,
)
from procut.dataset.bbh_qa_dataset import BigBenchDataset
from procut.evaluator.models import CorrectnessEvaluationResult
from procut.evaluator.text_exact_match_evaluator import TextExactMatchEvaluator
from procut.evaluator.utils import DEFAULT_ANSWER_COMPARER, DEFAULT_ANSWER_PARSER
from procut.models import LLMExecutionResult, OAIMessage
from procut.utils.llm_utils import invoke_llm

from .models import LLMStatistics


class BigBenchBenchmarkConfig(BaseQABenchmarkConfig):
    """
    Configuration for BigBench Benchmark.

    Attributes:
        task: Name of the BigBench Hard task to evaluate.
        split: Dataset split to use ("train", "validation").
        question_ids: List of question indices to evaluate.
        parallelism: Number of parallel threads for evaluation.
        lm_config_for_evaluator: Configuration for the evaluator LLM.
        lm_config_for_answering: Configuration for the answering LLM.
    """

    task: str
    split: Literal["train", "test", "validation"] = "train"


class BigBenchBenchmarkResult(BaseQABenchmarkResult):
    """
    Result class for BigBench Benchmarking.

    Attributes:
        config: Configuration used for the benchmark.
        correctness: Mapping of question IDs to correctness values.
        llm_execution_results: Mapping of question IDs to LLM execution results.
        accuracy: Overall accuracy of the benchmark.
    """

    config: BigBenchBenchmarkConfig
    correctness: dict[int, bool] = Field(default_factory=dict)
    accuracy: float = 0.0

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

    @property
    def true_north_score(self) -> float:
        return self.accuracy


class BigBenchBenchmark(BaseQABenchmark[BigBenchBenchmarkConfig, BigBenchDataset, BigBenchBenchmarkResult]):
    """
    BigBench Benchmarking Class.

    Evaluates a language model on the BigBench Hard dataset using a custom prompt template
    and evaluator for correctness scoring.
    """

    def __init__(self, config: BigBenchBenchmarkConfig) -> None:
        super().__init__(
            config=config,
            dataset=BigBenchDataset(config.task, config.split),
            evaluator=TextExactMatchEvaluator(
                answer_parser=DEFAULT_ANSWER_PARSER,
                answer_comparer=DEFAULT_ANSWER_COMPARER,
            ),
            llm_invoker=lambda prompt: invoke_llm(
                messages=[OAIMessage(role="user", content=prompt)],
                lm_id=config.lm_config_for_answering.lm_id,
                output_type="string",
                additional_kwargs=config.lm_config_for_answering.lm_args,
            ),
        )
        logger.info(f"[BigBenchBenchmark] Loaded successfully. Dataset size: {len(self.dataset)}")

    def _build_benchmark_result(
        self,
        evaluation_results: dict[int, CorrectnessEvaluationResult],
        llm_execution_results: dict[int, LLMExecutionResult],
        llm_statistics: LLMStatistics,
    ) -> BigBenchBenchmarkResult:
        return BigBenchBenchmarkResult(
            config=self.config,
            correctness={idx: result.is_correct for idx, result in evaluation_results.items()},
            llm_execution_results=llm_execution_results,
            llm_statistics=llm_statistics,
        )
