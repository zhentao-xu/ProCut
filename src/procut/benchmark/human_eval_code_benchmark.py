# ------------------
# HUMAN EVAL BENCHMARK
# ------------------

from typing import Literal

from procut.benchmark.abstract_code_benchmark import (
    BaseCodeBenchmark,
    BaseCodeBenchmarkConfig,
    BaseCodeBenchmarkResult,
)
from procut.dataset.abstract_code_dataset import BaseCodeDataset
from procut.dataset.human_eval_code_dataset import HumanEvalCodeDataset
from procut.models import PromptTemplate, PromptTemplateBundle

TEMPLATE_PLACEHOLDER_NAME_INITIAL_CODE = "initial_code"
RESERVED_TEMPLATE_PLACEHOLDER_NAMES = {
    TEMPLATE_PLACEHOLDER_NAME_INITIAL_CODE,
}


class HumanEvalCodeBenchmarkConfig(BaseCodeBenchmarkConfig):
    """
    Configuration for HumanEvalCodeBenchmark

    Attributes:
        split: For HumanEval, typically "test".
    """

    split: Literal["test"]


class HumanEvalCodeBenchmarkResult(BaseCodeBenchmarkResult):
    """
    Result class for HumanEval Benchmarking.

    Attributes:
        config: HumanEvalCodeBenchmarkConfig
        correctness: Mapping of question IDs to correctness values
        llm_execution_results: Mapping of question IDs to LLMExecutionResult
        accuracy: Overall accuracy of the benchmark
    """


class HumanEvalCodeBenchmark(BaseCodeBenchmark[HumanEvalCodeBenchmarkConfig, HumanEvalCodeDataset]):
    """
    HumanEval Benchmarking Class.

    Evaluates a language model on the HumanEval dataset using a custom prompt template
    and an evaluator for correctness scoring.
    """

    def __init__(self, config: HumanEvalCodeBenchmarkConfig) -> None:
        super().__init__(config=config)

    def _get_dataset(self, config: HumanEvalCodeBenchmarkConfig) -> HumanEvalCodeDataset:
        return HumanEvalCodeDataset(config.split)

    def _build_combined_code(self, idx: int, generated_code: str) -> str:
        """
        Combine the generated solution with the HumanEval test code.
        """
        self.dataset.get_question(idx)
        entry_point = self.dataset.get_entry_point(idx)
        test_code = self.dataset.get_test_cases(idx)
        complete_test_code: str = f"""

# the generated code
{generated_code}

# test code
{test_code}

# run the test code
check({entry_point})
"""
        return complete_test_code

    @classmethod
    def _create_prompt_template_placeholder_values(
        cls, idx: int, dataset: BaseCodeDataset, prompt_template: PromptTemplate, **kwargs
    ) -> dict:
        if isinstance(prompt_template, PromptTemplateBundle):
            prompt_template: PromptTemplate = prompt_template.compile()

        placeholder_values = {}

        if TEMPLATE_PLACEHOLDER_NAME_INITIAL_CODE in prompt_template.variables:
            placeholder_values[TEMPLATE_PLACEHOLDER_NAME_INITIAL_CODE] = dataset.get_question(idx)

        for key, value in kwargs.items():
            if key not in RESERVED_TEMPLATE_PLACEHOLDER_NAMES:
                placeholder_values[key] = value
            else:
                raise ValueError(f"Invalid placeholder name: {key}")

        return placeholder_values
