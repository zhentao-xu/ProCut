from typing import Callable, override

from pydantic import Field, model_validator

from procut.benchmark.abstract_qa_benchmark import BaseQABenchmark, BaseQABenchmarkConfig, BaseQABenchmarkResult
from procut.benchmark.models import LLMStatistics
from procut.dataset.dataframe_qa_dataset import DataframeQADataset
from procut.evaluator.abstract_evaluator import AbstractEvaluator
from procut.evaluator.models import CorrectnessEvaluationResult
from procut.models import LLMExecutionResult


class DataframeQABenchmarkConfig(BaseQABenchmarkConfig):
    """
    Configuration for the Dataframe QA Benchmark.
    """

    pass


class DataframeQABenchmarkResult(BaseQABenchmarkResult):
    """
    Result class for the Dataframe QA Benchmark.
    """

    config: DataframeQABenchmarkConfig
    true_north_scores: dict[int, bool | float | int] = Field(default_factory=dict)
    true_north_score_avg: float = 0.0  # internal average true north score

    @property
    @override
    def true_north_score(self) -> float:
        return self.true_north_score_avg

    @model_validator(mode="before")
    @classmethod
    def calculate_true_north_score_avg(cls, values: dict) -> dict:
        config = values.get("config")
        true_north_scores = values.get("true_north_scores", {})
        if config and isinstance(true_north_scores, dict):
            question_ids: list[int] = config.question_ids
            correct_count = sum(true_north_scores.get(q_id, False) for q_id in question_ids)
            values["true_north_score_avg"] = (correct_count / len(question_ids)) if question_ids else 0.0
        return values


class DataframeQABenchmark(BaseQABenchmark[DataframeQABenchmarkConfig, DataframeQADataset, DataframeQABenchmarkResult]):
    """
    Benchmark class for evaluating QA tasks on DataFrame-based datasets.
    """

    def __init__(
        self,
        config: DataframeQABenchmarkConfig,
        dataset: DataframeQADataset,
        evaluator: AbstractEvaluator,
        llm_invoker: Callable[[str], str],
    ):
        super().__init__(config=config, dataset=dataset, evaluator=evaluator, llm_invoker=llm_invoker)

    def _build_benchmark_result(
        self,
        evaluation_results: dict[int, CorrectnessEvaluationResult],
        llm_execution_results: dict[int, LLMExecutionResult],
        llm_statistics: LLMStatistics,
    ) -> DataframeQABenchmarkResult:
        return DataframeQABenchmarkResult(
            config=self.config,
            true_north_scores={idx: result.true_north_score for idx, result in evaluation_results.items()},
            llm_execution_results=llm_execution_results,
            llm_statistics=llm_statistics,
        )
