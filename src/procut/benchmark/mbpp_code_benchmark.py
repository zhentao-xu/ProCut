from typing import Any, Literal

from procut.benchmark.abstract_code_benchmark import (
    BaseCodeBenchmark,
    BaseCodeBenchmarkConfig,
    BaseCodeBenchmarkResult,
)
from procut.dataset.abstract_code_dataset import BaseCodeDataset
from procut.dataset.mbpp_code_dataset import MBPPCodeDataset
from procut.models import PromptTemplate, PromptTemplateBundle

TEMPLATE_PLACEHOLDER_NAME_INITIAL_CODE = "initial_code"
TEMPLATE_PLACEHOLDER_NAME_TEST_CASE = "test_case"
TEMPLATE_PLACEHOLDER_NAME_CHALLENGE_TEST_CASE = "challenge_test_case"

RESERVED_TEMPLATE_PLACEHOLDER_NAMES = {
    TEMPLATE_PLACEHOLDER_NAME_INITIAL_CODE,
    TEMPLATE_PLACEHOLDER_NAME_TEST_CASE,
    TEMPLATE_PLACEHOLDER_NAME_CHALLENGE_TEST_CASE,
}


class MBPPCodeBenchmarkConfig(BaseCodeBenchmarkConfig):
    """
    Configuration for MBPPCodeBenchmark

    Attributes:
        split: For MBPP, can be "train", "validation", "test", or "prompt".
    """

    split: Literal["train", "validation", "test", "prompt"]


class MBPPCodeBenchmarkResult(BaseCodeBenchmarkResult):
    """
    Result class for MBPP Benchmarking.

    Attributes:
        config: MBPPCodeBenchmarkConfig
        correctness: Mapping of question IDs to correctness values
        llm_execution_results: Mapping of question IDs to LLMExecutionResult
        accuracy: Overall accuracy of the benchmark
    """


class MBPPCodeBenchmark(BaseCodeBenchmark[MBPPCodeBenchmarkConfig, MBPPCodeDataset]):
    """
    MBPP Benchmarking Class.

    Evaluates a language model on the MBPP dataset using a custom prompt template
    and an evaluator for correctness scoring.
    """

    def __init__(self, config: MBPPCodeBenchmarkConfig) -> None:
        super().__init__(config=config)

    def _get_dataset(self, config: MBPPCodeBenchmarkConfig) -> MBPPCodeDataset:
        return MBPPCodeDataset(config.split)

    def _build_combined_code(self, idx: int, generated_code: str) -> str:
        """
        Combine the generated solution with the MBPP test code.
        """
        prompt = self.dataset.get_question(idx)
        test_list = self.dataset.get_test_cases(idx)
        addl_info = self.dataset.get_additional_info_for_question(idx, ["test_setup_code", "challenge_test_list"])

        test_setup_code = addl_info.get("test_setup_code", "")
        challenge_tests = addl_info.get("challenge_test_list", [])

        if isinstance(test_setup_code, str):
            test_setup_code = [test_setup_code]  # unify to list

        combined_code = f"""
# Prompt:
#{prompt.replace("\n", "\n#")}

# Generated Solution:
{generated_code}

# Test Setup Code:
"""
        for line in test_setup_code:
            combined_code += line + "\n"

        combined_code += "\n# Basic Test List:\n"
        for line in test_list:
            combined_code += line + "\n"

        combined_code += "\n# Challenge Tests:\n"
        for line in challenge_tests:
            combined_code += line + "\n"

        return combined_code

    @classmethod
    def _create_prompt_template_placeholder_values(
        cls, idx: int, dataset: BaseCodeDataset, prompt_template: PromptTemplate | PromptTemplateBundle, **kwargs
    ) -> dict[str, Any]:
        if isinstance(prompt_template, PromptTemplateBundle):
            prompt_template: PromptTemplate = prompt_template.compile()

        placeholder_values = {}

        if TEMPLATE_PLACEHOLDER_NAME_INITIAL_CODE in prompt_template.variables:
            placeholder_values[TEMPLATE_PLACEHOLDER_NAME_INITIAL_CODE] = dataset.get_question(idx)

        if TEMPLATE_PLACEHOLDER_NAME_TEST_CASE in prompt_template.variables:
            placeholder_values[TEMPLATE_PLACEHOLDER_NAME_TEST_CASE] = str(dataset.get_test_cases(idx))

        if TEMPLATE_PLACEHOLDER_NAME_CHALLENGE_TEST_CASE in prompt_template.variables:
            placeholder_values[TEMPLATE_PLACEHOLDER_NAME_CHALLENGE_TEST_CASE] = str(
                dataset.get_additional_info_for_question(idx, ["challenge_test_list"]).get("challenge_test_list", [])
            )

        for key, value in kwargs.items():
            if key in RESERVED_TEMPLATE_PLACEHOLDER_NAMES:
                raise ValueError(f"Cannot use {key} as a placeholder name as it is reserved for the dataset.")
            placeholder_values[key] = value

        return placeholder_values

    def get_dataset(self) -> Any:
        return self.dataset
