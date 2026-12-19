"""
Customized QA Benchmark Module.

This module provides a benchmarking pipeline for evaluating large language models (LLMs)
on custom question-answering datasets. It supports flexible prompt templates and
custom evaluators for correctness scoring.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal

import tqdm
from pydantic import Field, model_validator

from procut._logging import logger
from procut.benchmark.abstract_qa_benchmark import (
    BaseQABenchmark,
    BaseQABenchmarkConfig,
    BaseQABenchmarkResult,
)
from procut.dataset import CustomizedQADataset
from procut.evaluator import LLMAsJudgeEvaluator
from procut.evaluator.llm_as_judge_evaluator import CorrectnessEvaluationResult
from procut.models import (
    LLMExecutionResult,
    OAIMessage,
    PromptTemplate,
    PromptTemplateBundle,
)
from procut.utils.llm_utils import invoke_llm

from .abstract_benchmark import LLMStatistics


class CustomizedQABenchmarkConfig(BaseQABenchmarkConfig):
    """
    Configuration for the Customized QA Benchmark.

    Attributes:
        split: The dataset split to use. One of "train", "validation", or "test".
        question_ids: List of question indices to evaluate.
        parallelism: Number of parallel threads for evaluation.
        lm_config_for_evaluator: LLM configuration for the evaluator (judge).
        lm_config_for_answering: LLM configuration for generating answers.
    """

    split: Literal["train", "validation", "test"]


class CustomizedQABenchmarkResult(BaseQABenchmarkResult):
    """
    Result object for the Customized QA Benchmark.

    Attributes:
        config: The configuration used for the benchmark.
        correctness: Mapping from question ID to boolean correctness.
        llm_execution_results: Mapping from question ID to LLM execution result.
        accuracy: Overall accuracy (fraction of correct answers).
    """

    config: CustomizedQABenchmarkConfig
    correctness: dict[int, bool] = Field(default_factory=dict)
    llm_execution_results: dict[int, LLMExecutionResult] = Field(default_factory=dict)
    accuracy: float = 0.0

    @property
    def true_north_score(self) -> float:
        """Returns the main evaluation metric (accuracy) for this benchmark."""
        return self.accuracy

    @model_validator(mode="before")
    @classmethod
    def calculate_accuracy(cls, values):
        """
        Calculates accuracy based on the correctness mapping and question IDs.

        Args:
            values: Dictionary of field values for model initialization.

        Returns:
            Updated values dictionary with computed accuracy.
        """
        config = values.get("config")
        correctness = values.get("correctness", {})
        if config and isinstance(correctness, dict):
            question_ids = config.question_ids
            correct_count = sum(correctness.get(q_id, False) for q_id in question_ids)
            values["accuracy"] = (correct_count / len(question_ids)) if question_ids else 0.0
        return values


class CustomizedQABenchmark(
    BaseQABenchmark[CustomizedQABenchmarkConfig, CustomizedQADataset, CustomizedQABenchmarkResult]
):
    """
    Benchmark class for evaluating LLMs on customized QA datasets.

    This class evaluates a language model on a user-specified dataset using a custom
    prompt template and an LLM-based evaluator for correctness scoring.

    Args:
        config: Configuration for the benchmark.
        dataset: The dataset to evaluate on.
    """

    def __init__(self, config: CustomizedQABenchmarkConfig, dataset: CustomizedQADataset) -> None:
        super().__init__(
            config=config,
            dataset=dataset,
            evaluator=LLMAsJudgeEvaluator(lm_config=config.lm_config_for_evaluator),
            llm_invoker=lambda prompt: invoke_llm(
                messages=[OAIMessage(role="user", content=prompt)],
                lm_id=config.lm_config_for_answering.lm_id,
                output_type="string",
                additional_kwargs=config.lm_config_for_answering.lm_args,
            ),
        )
        if any(not -len(dataset) <= idx < len(dataset) for idx in config.question_ids):
            raise IndexError("Question ID outside the supplied dataset.")

    def benchmark(
        self,
        prompt_template: PromptTemplate | PromptTemplateBundle,
        question_field_name_in_prompt_template: str = "question",
        **kwargs,
    ) -> CustomizedQABenchmarkResult:
        """
        Runs the customized QA benchmark pipeline.

        Args:
            prompt_template: The prompt template or bundle to use for formatting questions.
            question_field_name_in_prompt_template: The placeholder name for the question in the template.
            **kwargs: Additional arguments for template formatting.

        Returns:
            CustomizedQABenchmarkResult: The evaluation results.
        """
        total_samples = len(self.config.question_ids)
        llm_statistics: LLMStatistics = LLMStatistics()

        # Compile the prompt template if a bundle is provided.
        if isinstance(prompt_template, PromptTemplateBundle):
            prompt_template = prompt_template.compile()

        def _evaluate_sample(idx) -> tuple[bool, LLMExecutionResult]:
            """
            Evaluates a single question in the dataset.

            Args:
                idx: The index of the question to evaluate.

            Returns:
                Tuple of (is_correct, LLMExecutionResult).
            """
            try:
                question = self.dataset.get_question(idx)
                updated_kwargs = {question_field_name_in_prompt_template: question, **kwargs}
                qa_prompt = prompt_template.format(**updated_kwargs)

                generated_answer = self.llm_invoker(qa_prompt)
                golden_answer = self.dataset.get_answer(idx)

                if len(generated_answer) > self.config.max_answer_length:
                    logger.warning(f"Truncated long generated answer to {self.config.max_answer_length} characters.")
                    generated_answer = "..." + generated_answer[-self.config.max_answer_length :]

                evaluation_result = self.evaluator.evaluate(
                    question=question,
                    answer_to_be_evaluated=generated_answer,
                    golden_answer=golden_answer,
                )
                assert isinstance(evaluation_result, CorrectnessEvaluationResult)
                llm_execution_result = LLMExecutionResult(
                    raw_message=[OAIMessage(role="user", content=qa_prompt)],
                    raw_response=OAIMessage(role="assistant", content=generated_answer),
                )
                # Update LLM usage statistics.
                llm_statistics.update_metrics(llm_execution_result)
                return evaluation_result.is_correct, llm_execution_result

            except Exception as e:
                logger.error(f"Error evaluating question {idx}: {e}")
                raise RuntimeError(f"Failed to evaluate question {idx}") from e

        print(
            f"Evaluating Customized Dataset {len(self.config.question_ids)} questions... "
            f"with parallelism = {self.config.parallelism}"
        )
        with ThreadPoolExecutor(max_workers=self.config.parallelism) as executor:
            futures = {executor.submit(_evaluate_sample, idx): idx for idx in self.config.question_ids}
            correctness = {}
            llm_execution_results = {}
            for future in tqdm.tqdm(
                as_completed(futures),
                total=total_samples,
                desc=f"Benchmarking on the questions {self.config.question_ids}",
            ):
                idx = futures[future]
                is_correct, llm_execution_result = future.result()
                correctness[idx] = is_correct
                llm_execution_results[idx] = llm_execution_result

        return CustomizedQABenchmarkResult(
            config=self.config,
            correctness=correctness,
            llm_execution_results=llm_execution_results,
            llm_statistics=llm_statistics,
        )

    def get_dataset(self) -> CustomizedQADataset:
        """
        Returns the dataset associated with this benchmark.

        Returns:
            CustomizedQADataset: The dataset instance.
        """
        return self.dataset

    def __str__(self) -> str:
        """
        Returns a string representation of the benchmark.

        Returns:
            str: String describing the benchmark configuration and dataset.
        """
        return f"CustomizedQABenchmark(dataset={self.dataset}, config={self.config})"
