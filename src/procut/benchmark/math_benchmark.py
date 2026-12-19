"""
Module for MATH Benchmarking.

This module implements a benchmarking pipeline to evaluate a large language model's
performance on the MATH dataset, utilizing prompts and evaluators for correctness scoring.
"""

from typing import Literal

from pydantic import Field, model_validator

from procut.benchmark.abstract_qa_benchmark import BaseQABenchmark
from procut.dataset import MATHDataset
from procut.evaluator import LLMAsJudgeEvaluator
from procut.evaluator.llm_as_judge_evaluator import CorrectnessEvaluationResult
from procut.models import LLMExecutionResult, OAIMessage
from procut.utils.llm_utils import invoke_llm

from .abstract_benchmark import BaseBenchmarkConfig, BaseBenchmarkResult, LLMStatistics


class MATHBenchmarkConfig(BaseBenchmarkConfig):
    """
    Configuration for MATH Benchmark.

    Attributes:
        task: task name
        split: Dataset split to use ("train", "validation", "test").
        question_ids: List of question indices to evaluate.
        parallelism: Number of parallel threads for evaluation.
        lm_config_for_evaluator: Configuration for the evaluator LLM.
        lm_config_for_answering: Configuration for the answering LLM.
    """

    task: str
    split: Literal["train", "test"]


class MATHBenchmarkResult(BaseBenchmarkResult):
    """
    Result class for MATH Benchmarking.

    Attributes:
        config: Configuration used for the benchmark.
        correctness: Mapping of question IDs to correctness values.
        llm_execution_results: Mapping of question IDs to LLM execution results.
        accuracy: Overall accuracy of the benchmark.
    """

    config: MATHBenchmarkConfig
    correctness: dict[int, bool] = Field(default_factory=dict)
    llm_execution_results: dict[int, LLMExecutionResult] = Field(default_factory=dict)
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


class MATHBenchmark(BaseQABenchmark[MATHBenchmarkConfig, MATHDataset, MATHBenchmarkResult]):
    """
    MATH Benchmarking Class.

    Evaluates a language model on the MATH dataset using a custom prompt template
    and evaluator for correctness scoring.
    """

    def __init__(self, config: MATHBenchmarkConfig) -> None:
        super().__init__(
            config=config,
            dataset=MATHDataset(config.task, config.split),
            evaluator=LLMAsJudgeEvaluator(lm_config=config.lm_config_for_evaluator),
            llm_invoker=lambda prompt: invoke_llm(
                messages=[OAIMessage(role="user", content=prompt)],
                lm_id=config.lm_config_for_answering.lm_id,
                output_type="string",
                additional_kwargs=config.lm_config_for_answering.lm_args,
            ),
        )

    def __str__(self) -> str:
        return super().__str__() + f" MATHBenchmark(task: {self.config.task}, split: {self.config.split})"

    def _build_benchmark_result(
        self,
        evaluation_results: dict[int, CorrectnessEvaluationResult],
        llm_execution_results: dict[int, LLMExecutionResult],
        llm_statistics: LLMStatistics,
    ) -> MATHBenchmarkResult:
        return MATHBenchmarkResult(
            config=self.config,
            correctness={idx: result.is_correct for idx, result in evaluation_results.items()},
            llm_execution_results=llm_execution_results,
            llm_statistics=llm_statistics,
        )

    def get_dataset(self) -> MATHDataset:
        return self.dataset
