from abc import ABC
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import tqdm
from pydantic import BaseModel, Field

from procut._logging import logger
from procut.benchmark.abstract_benchmark import (
    BaseBenchmark,
    BaseBenchmarkConfig,
    BaseBenchmarkResult,
)
from procut.benchmark.models import LLMStatistics
from procut.dataset.abstract_qa_dataset import BaseQADataset
from procut.dataset.dataframe_qa_dataset import DataframeQADataset
from procut.evaluator import AbstractEvaluator
from procut.evaluator.models import (
    CorrectnessEvaluationResult,
    TextAlignmentEvaluationResult,
)
from procut.models import (
    LLMExecutionResult,
    OAIMessage,
    PromptTemplate,
    PromptTemplateBundle,
)


class BaseQABenchmarkConfig(BaseBenchmarkConfig, ABC):
    """
    Base configuration class for question-answering (QA) benchmarks.

    This class should be extended by specific QA benchmark configurations
    (e.g., MMLUBenchmarkConfig, SQuADBenchmarkConfig) to add any additional
    configuration options required by the child benchmark.

    Attributes:
        question_ids (list[int]): List of question IDs to evaluate.
        parallelism (int): Number of threads to use for parallel execution.
        lm_config_for_evaluator (LMConfig): Configuration for the evaluator LLM (if any).
        lm_config_for_answering (LMConfig): Configuration for the main LLM that generates answers.
    """

    pass


class BaseQABenchmarkResult(BaseBenchmarkResult, ABC):
    """
    Base result class for question-answering (QA) benchmarks.

    This class should be extended by specific QA benchmark result classes
    (e.g., MMLUBenchmarkResult, SQuADBenchmarkResult) to add any additional
    result fields or methods required by the child benchmark.
    """

    llm_execution_results: dict[int, LLMExecutionResult] = Field(default_factory=dict)


class BaseQABenchmark[C: BaseBenchmarkConfig, D: BaseQADataset, R: BaseBenchmarkResult](BaseBenchmark[C], ABC):
    """Render each input, invoke the supplied model and aggregate row-level scores.

    Subclasses specify a dataset and evaluator, then implement
    `_build_benchmark_result` to expose their task metric via `true_north_score`.
    """

    def __init__(
        self,
        config: C,
        dataset: D,
        evaluator: AbstractEvaluator,
        llm_invoker: Callable[[str], str],
    ) -> None:
        super().__init__(config)
        self.dataset: D = dataset
        self.evaluator = evaluator
        self.llm_invoker: Callable[[str], str] = llm_invoker

    def benchmark(
        self,
        prompt_template: PromptTemplate | PromptTemplateBundle,
        question_field_name_in_prompt_template: str = "question",
        *,
        on_answer_scored: Callable[[], object] | None = None,
        **kwargs,
    ) -> R:
        """
        Runs the benchmark pipeline.

        Args:
            prompt_template: Prompt template or bundle to use for formatting inputs.
            question_field_name_in_prompt_template: Placeholder name in the template.
            on_answer_scored: Optional callback run once per successfully scored answer
                on the calling thread. Pass a shared progress bar's update method to
                count answers across several prompt variants.
            kwargs: Additional arguments for template formatting.

        Returns:
            BaseQABenchmarkResult: Evaluation results.
        """
        total_samples = len(self.config.question_ids)
        llm_statistics: LLMStatistics = LLMStatistics()

        if isinstance(prompt_template, PromptTemplateBundle):
            prompt_template = prompt_template.compile()

        def _evaluate_sample(
            idx,
        ) -> tuple[BaseModel, LLMExecutionResult]:
            """Helper function to evaluate a single question."""
            try:
                input_text: str = self.dataset.get_question(idx)
                golden_answer: str | None = self.dataset.get_answer(idx)

                if question_field_name_in_prompt_template in kwargs:
                    logger.warning(
                        f"Question field name in prompt template is already in kwargs: {question_field_name_in_prompt_template}"
                    )
                updated_kwargs: dict[str, Any] = {**kwargs, question_field_name_in_prompt_template: input_text}

                if isinstance(self.dataset, DataframeQADataset):
                    updated_kwargs.update(self.dataset.get_inputs(idx))

                # format the prompt template
                qa_prompt = prompt_template.format(**updated_kwargs)

                generated_answer = self.llm_invoker(qa_prompt)

                if len(generated_answer) > self.config.max_answer_length:
                    logger.warning(f"Truncated long generated answer to {self.config.max_answer_length} characters.")
                    generated_answer = "..." + generated_answer[-self.config.max_answer_length :]

                evaluation_result = self.evaluator.evaluate(
                    question=input_text,
                    answer_to_be_evaluated=generated_answer,
                    golden_answer=golden_answer,
                )
                assert isinstance(
                    evaluation_result, CorrectnessEvaluationResult | TextAlignmentEvaluationResult | BaseModel
                )
                llm_execution_result = LLMExecutionResult(
                    raw_message=[OAIMessage(role="user", content=qa_prompt)],
                    raw_response=OAIMessage(role="assistant", content=generated_answer),
                )
                # update the LLM metrics
                llm_statistics.update_metrics(llm_execution_result)

                return evaluation_result, llm_execution_result

            except Exception as e:
                raise RuntimeError(f"Failed to evaluate question {idx}: {e}") from e

        with ThreadPoolExecutor(max_workers=self.config.parallelism) as executor:
            futures = {executor.submit(_evaluate_sample, idx): idx for idx in self.config.question_ids}
            evaluation_results: dict[int, Any] = {}
            llm_execution_results: dict[int, LLMExecutionResult] = {}
            for future in tqdm.tqdm(
                as_completed(futures),
                total=total_samples,
                desc=f"Benchmarking on the questions {self.config.question_ids}",
                disable=True if on_answer_scored is not None else None,
            ):
                idx = futures[future]
                evaluation_result, llm_execution_result = future.result()
                evaluation_results[idx] = evaluation_result
                llm_execution_results[idx] = llm_execution_result
                if on_answer_scored is not None:
                    on_answer_scored()

        return self._build_benchmark_result(evaluation_results, llm_execution_results, llm_statistics)

    def _build_benchmark_result(
        self,
        evaluation_results: dict[int, Any],
        llm_execution_results: dict[int, LLMExecutionResult],
        llm_statistics: LLMStatistics,
    ) -> R:
        raise NotImplementedError("Subclasses must implement _build_benchmark_result.")

    def get_dataset(self) -> D:
        return self.dataset

    def __str__(self) -> str:
        return super().__str__() + f" {self.__class__.__name__}(config={self.config})"
