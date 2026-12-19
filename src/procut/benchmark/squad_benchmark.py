"""
Module for SQuAD Benchmarking.

This module implements a benchmarking pipeline to evaluate a large language model's
performance on the SQuAD dataset, utilizing prompts and evaluators for correctness scoring.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Literal

import tqdm
from pydantic import Field, model_validator

from procut._logging import logger
from procut.benchmark.abstract_qa_benchmark import BaseQABenchmark
from procut.dataset.squad_qa_dataset import SQuADDataset
from procut.evaluator import TextAlignmentEvaluator
from procut.evaluator.models import TextAlignmentEvaluationResult
from procut.models import (
    LLMExecutionResult,
    OAIMessage,
    PromptTemplate,
    PromptTemplateBundle,
)
from procut.utils.llm_utils import invoke_llm

from .abstract_benchmark import BaseBenchmarkConfig, BaseBenchmarkResult, LLMStatistics


class SQuADBenchmarkConfig(BaseBenchmarkConfig):
    """
    Configuration for SQuAD Benchmark.

    Attributes:
        split: Dataset split to use ("train" or "validation").
        question_ids: List of question indices to evaluate.
        parallelism: Number of parallel threads for evaluation.
        lm_config_for_evaluator: Configuration for the evaluator LLM.
        lm_config_for_answering: Configuration for the answering LLM.
    """

    split: Literal["train", "validation"]


class SQuADBenchmarkResult(BaseBenchmarkResult):
    """
    Result class for SQuAD Benchmarking.

    Attributes:
        config: Configuration used for the benchmark.
        correctness: Mapping of question IDs to correctness values.
        llm_execution_results: Mapping of question IDs to LLM execution results.
        accuracy: Overall accuracy of the benchmark.
    """

    config: SQuADBenchmarkConfig
    llm_execution_results: dict[int, LLMExecutionResult] = Field(default_factory=dict)
    text_alignments: dict[int, TextAlignmentEvaluationResult] = Field(default_factory=dict)
    f1_score: float = 0.0  # true north, but you can modify to others via true_north_score
    bleu: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    rouge1: float = 0.0

    @property
    def true_north_score(self) -> float:
        return self.f1_score

    @model_validator(mode="before")
    @classmethod
    def calculate_scores(cls, values: dict) -> dict:
        config = values.get("config")
        text_alignments: dict[int, TextAlignmentEvaluationResult] = values.get("text_alignments", {})
        if config and isinstance(text_alignments, dict):
            question_ids: list[int] = config.question_ids
            sum_f1_score: float | Any | Literal[0] = sum(text_alignments[q_id].f1_score for q_id in question_ids)
            values["f1_score"] = (sum_f1_score / len(question_ids)) if question_ids else 0.0
            sum_bleu_score: float | Any | Literal[0] = sum(text_alignments[q_id].bleu for q_id in question_ids)
            values["bleu"] = (sum_bleu_score / len(question_ids)) if question_ids else 0.0
            sum_precision: float | Any | Literal[0] = sum(text_alignments[q_id].precision for q_id in question_ids)
            values["precision"] = (sum_precision / len(question_ids)) if question_ids else 0.0
            sum_recall: float | Any | Literal[0] = sum(text_alignments[q_id].recall for q_id in question_ids)
            values["recall"] = (sum_recall / len(question_ids)) if question_ids else 0.0
            sum_rouge1_score: float | Any | Literal[0] = sum(text_alignments[q_id].rouge1 for q_id in question_ids)
            values["rouge1"] = (sum_rouge1_score / len(question_ids)) if question_ids else 0.0
        return values


class SQuADBenchmark(BaseQABenchmark[SQuADBenchmarkConfig, SQuADDataset, SQuADBenchmarkResult]):
    """
    SQuAD Benchmarking Class.

    Evaluates a language model on the SQuAD dataset using a custom prompt template
    and evaluator for correctness scoring.
    """

    def __init__(self, config: SQuADBenchmarkConfig) -> None:
        _dataset = SQuADDataset(config.split)
        _evaluator = TextAlignmentEvaluator()
        super().__init__(
            config=config,
            dataset=_dataset,
            evaluator=_evaluator,
            llm_invoker=lambda prompt: invoke_llm(
                messages=[OAIMessage(role="user", content=prompt)],
                lm_id=config.lm_config_for_answering.lm_id,
                output_type="string",
                additional_kwargs=config.lm_config_for_answering.lm_args,
            ),
        )
        self.evaluator = _evaluator

    def benchmark(
        self,
        prompt_template: PromptTemplate | PromptTemplateBundle,
        question_field_name_in_prompt_template: str = "question",
        context_field_name_in_prompt_template: str = "context",
        **kwargs,
    ) -> SQuADBenchmarkResult:
        """
        Runs the benchmark pipeline.

        Args:
            prompt_template: Prompt template or bundle to use for formatting inputs.
            question_field_name_in_prompt_template: Placeholder name in the template.
            kwargs: Additional arguments for template formatting.

        Returns:
            BaseQABenchmarkResult: Evaluation results.
        """
        total_samples = len(self.config.question_ids)
        llm_statistics: LLMStatistics = LLMStatistics()

        if isinstance(prompt_template, PromptTemplateBundle):
            return self.benchmark(
                prompt_template.compile(),
                question_field_name_in_prompt_template,
                context_field_name_in_prompt_template,
                **kwargs,
            )

        def _evaluate_sample(
            idx,
        ) -> tuple[TextAlignmentEvaluationResult, LLMExecutionResult]:
            """Helper function to evaluate a single question."""
            try:
                question: str = self.dataset.get_question(idx)
                context: str = self.dataset.get_context(idx)
                golden_answer: str | None = self.dataset.get_answer(idx)

                if question_field_name_in_prompt_template in kwargs:
                    logger.warning(
                        f"Question field name in prompt template is already in kwargs: {question_field_name_in_prompt_template}"
                    )
                updated_kwargs: dict[str, Any] = {
                    **kwargs,
                    question_field_name_in_prompt_template: question,
                    context_field_name_in_prompt_template: context,
                }

                # format the prompt template
                qa_prompt = prompt_template.format(**updated_kwargs)

                generated_answer = self.llm_invoker(qa_prompt)

                if len(generated_answer) > self.config.max_answer_length:
                    logger.warning(f"Truncated long generated answer to {self.config.max_answer_length} characters.")
                    generated_answer = "..." + generated_answer[-self.config.max_answer_length :]

                evaluation_result = self.evaluator.evaluate(
                    question=question,
                    answer_to_be_evaluated=generated_answer,
                    golden_answer=golden_answer,
                )
                assert isinstance(evaluation_result, TextAlignmentEvaluationResult)
                llm_execution_result = LLMExecutionResult(
                    raw_message=[OAIMessage(role="user", content=qa_prompt)],
                    raw_response=OAIMessage(role="assistant", content=generated_answer),
                )
                # update the LLM metrics
                llm_statistics.update_metrics(llm_execution_result)

                return evaluation_result, llm_execution_result

            except Exception as e:
                logger.error(f"Error evaluating question {idx}: {e}")
                raise RuntimeError(f"Failed to evaluate question {idx}") from e

        with ThreadPoolExecutor(max_workers=self.config.parallelism) as executor:
            futures = {executor.submit(_evaluate_sample, idx): idx for idx in self.config.question_ids}
            evaluation_results: dict[int, TextAlignmentEvaluationResult] = {}
            llm_execution_results: dict[int, LLMExecutionResult] = {}
            for future in tqdm.tqdm(
                as_completed(futures),
                total=total_samples,
                desc=f"Benchmarking on the questions {self.config.question_ids}",
            ):
                idx = futures[future]
                evaluation_result, llm_execution_result = future.result()
                evaluation_results[idx] = evaluation_result
                llm_execution_results[idx] = llm_execution_result

        return self._build_benchmark_result(evaluation_results, llm_execution_results, llm_statistics)

    def _build_benchmark_result(
        self,
        evaluation_results: dict[int, TextAlignmentEvaluationResult],
        llm_execution_results: dict[int, LLMExecutionResult],
        llm_statistics: LLMStatistics,
    ) -> SQuADBenchmarkResult:
        return SQuADBenchmarkResult(
            config=self.config,
            text_alignments=evaluation_results,
            llm_execution_results=llm_execution_results,
            llm_statistics=llm_statistics,
        )
