"""
Module for Customized Function Benchmarking.

This module implements a benchmarking pipeline that evaluates a large language model's
performance on a customized dataset using a user-supplied function. The function can
accept a prompt template and return a score, allowing for flexible evaluation logic.
"""

from typing import Callable

from langchain_core.prompts import PromptTemplate as LCPromptTemplate

from procut.models import PromptTemplate, PromptTemplateBundle

from .abstract_benchmark import (
    AbstractBenchmark,
    AbstractBenchmarkConfig,
    BaseBenchmarkResult,
    LLMStatistics,
)


class CustomizedFunctionBenchmarkConfig(AbstractBenchmarkConfig):
    """
    Configuration for Customized Function Benchmark.

    This class can be extended to include any configuration parameters required
    by the user-supplied function.
    """


class CustomizedFunctionBenchmarkResult(BaseBenchmarkResult):
    """
    Result class for Customized Function Benchmarking.

    Attributes:
        config: Configuration used for the benchmark.
        score: The score returned by the user-supplied function.
    """

    config: CustomizedFunctionBenchmarkConfig
    score: float = 0.0

    @property
    def true_north_score(self) -> float:
        return self.score


class CustomizedFunctionBenchmark(AbstractBenchmark[CustomizedFunctionBenchmarkConfig]):
    """
    Customized Function Benchmarking Class.

    This class allows users to supply a custom function that takes a prompt template
    (or bundle) and returns a score. This enables flexible evaluation pipelines
    beyond standard QA or code benchmarks.
    """

    def __init__(
        self,
        config: CustomizedFunctionBenchmarkConfig,
        func: Callable[[PromptTemplate | PromptTemplateBundle | LCPromptTemplate], float],
    ) -> None:
        super().__init__(config=config)
        self.func: Callable[[PromptTemplate | PromptTemplateBundle | LCPromptTemplate], float] = func

    def benchmark(
        self,
        prompt_template: PromptTemplate | PromptTemplateBundle | LCPromptTemplate,
        **kwargs,
    ) -> CustomizedFunctionBenchmarkResult:
        """
        Runs the benchmark pipeline using the user-supplied function.

        Args:
            prompt_template: The prompt template or bundle to be passed to the function.
            kwargs: Additional arguments for template formatting (not used here).

        Returns:
            CustomizedFunctionBenchmarkResult: Evaluation results.
        """
        score = self.func(prompt_template)
        # No LLM statistics are collected in this benchmark.
        return CustomizedFunctionBenchmarkResult(
            config=self.config,
            score=score,
            llm_statistics=LLMStatistics(),
        )
