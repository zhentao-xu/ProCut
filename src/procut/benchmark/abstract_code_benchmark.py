import signal
import threading
from typing import Any

import tqdm
from pydantic import Field, model_validator

from procut._logging import logger
from procut.benchmark.abstract_benchmark import (
    BaseBenchmark,
    BaseBenchmarkConfig,
    BaseBenchmarkResult,
)
from procut.benchmark.models import LLMStatistics
from procut.dataset.abstract_code_dataset import BaseCodeDataset
from procut.evaluator.code_execution_evaluator import CodeExecutionEvaluator
from procut.models import (
    LLMExecutionResult,
    LMConfig,
    OAIMessage,
    PromptTemplate,
    PromptTemplateBundle,
)
from procut.utils.llm_utils import invoke_llm


class BaseCodeBenchmarkConfig(BaseBenchmarkConfig):
    """
    Base configuration class for code-based benchmarks.

    Extend this class in concrete implementations such as MBPPCodeBenchmarkConfig
    or HumanEvalCodeBenchmarkConfig to add dataset-specific configuration options.

    Attributes:
        question_ids (list[int]): List of question IDs to evaluate.
        parallelism (int): Number of threads to use for code generation.
        lm_config_for_evaluator (LMConfig): Configuration for the evaluator LLM (if any).
        lm_config_for_answering (LMConfig): Configuration for the main LLM that generates code.
    """

    allow_code_execution: bool = False


class BaseCodeBenchmarkResult(BaseBenchmarkResult):
    """
    Base result class for code-based benchmarks.

    Extend this class in concrete implementations such as MBPPCodeBenchmarkResult
    or HumanEvalCodeBenchmarkResult to add additional result fields or methods.

    Attributes:
        config (BaseCodeBenchmarkConfig): The configuration used for the benchmark.
        correctness (dict[int, bool]): Mapping from question ID to correctness (True/False).
        accuracy (float): The overall accuracy score (computed automatically).
        llm_execution_results (dict[int, LLMExecutionResult]): LLM execution results per question.
    """

    config: BaseCodeBenchmarkConfig
    correctness: dict[int, bool] = Field(default_factory=dict)
    accuracy: float = 0.0
    llm_execution_results: dict[int, LLMExecutionResult] = Field(default_factory=dict)

    @property
    def true_north_score(self) -> float:
        """
        Returns the main metric for this benchmark result (accuracy).
        """
        return self.accuracy

    @model_validator(mode="before")
    @classmethod
    def calculate_accuracy(cls, values: dict) -> dict:
        """
        Automatically calculates the accuracy based on the provided correctness mapping
        and the question IDs in the config. This is called before model initialization.

        Args:
            values (dict): The values passed to the model constructor.

        Returns:
            dict: The updated values with the computed accuracy.
        """
        config = values.get("config")
        correctness = values.get("correctness", {})
        if config and isinstance(correctness, dict):
            q_ids = config.question_ids
            correct_count = sum(correctness.get(q_id, False) for q_id in q_ids)
            values["accuracy"] = (correct_count / len(q_ids)) if q_ids else 0.0
        return values


class BaseCodeBenchmark[C: BaseCodeBenchmarkConfig, D: BaseCodeDataset](BaseBenchmark[C]):
    """
    Abstract base class for code-generation benchmarks.

    This class provides a shared interface and workflow for code-based benchmarks.
    Child classes must implement:
        - self.dataset: The dataset instance containing code problems.
        - self.config: The configuration object for the benchmark.
        - self.evaluator: The evaluator used to score generated code.
        - _build_combined_code(...): Method to assemble the code to be evaluated.
        - A child-specific BenchmarkResult class.
        - A child-specific Config class.

    The base class orchestrates the following workflow:
        1. Generating code in parallel using `_generate_code`.
        2. Evaluating generated code serially for correctness.
    """

    def __init__(self, config: C):
        """
        Initialize the code benchmark with the provided configuration.

        Args:
            config (BaseCodeBenchmarkConfig): The configuration for the benchmark.
        """
        super().__init__(config=config)
        self.config = config
        # Child classes must define self.dataset and may override self.evaluator.
        self.evaluator: CodeExecutionEvaluator = CodeExecutionEvaluator(execution_timeout=100)
        self.dataset: D = self._get_dataset(config)

    def _get_dataset(self, config: C) -> D:
        """
        Return the dataset associated with this benchmark.

        Args:
            config (BaseCodeBenchmarkConfig): The configuration for the benchmark.

        Returns:
            BaseCodeDataset: The dataset instance.

        Raises:
            NotImplementedError: If not implemented in subclass.
        """
        raise NotImplementedError("Child classes must implement _get_dataset")

    @staticmethod
    def _generate_code(
        idx: int,
        prompt_template: PromptTemplate,
        prompt_template_placeholder_values: dict[str, Any],
        lm_config_for_answering: LMConfig,
    ) -> tuple[int, str, LLMExecutionResult]:
        """
        Generate code for a single question (no evaluation).

        This function is designed to be parallelized using ThreadPoolExecutor.

        Args:
            idx (int): The question index.
            prompt_template (PromptTemplate): The prompt template to use.
            prompt_template_placeholder_values (dict[str, Any]): Values to fill in the prompt template.
            lm_config_for_answering (LMConfig): LLM configuration for code generation.

        Returns:
            tuple[int, str, LLMExecutionResult]: A tuple containing the question index,
                the generated code (as a string), and the LLM execution result object (or None on failure).
        """
        try:
            # Build the prompt for the LLM
            code_prompt: str = prompt_template.format(**prompt_template_placeholder_values)

            # Invoke the LLM to generate code
            raw = invoke_llm(
                messages=[OAIMessage(role="user", content=code_prompt)],
                lm_id=lm_config_for_answering.lm_id,
                output_type="string",
                additional_kwargs=lm_config_for_answering.lm_args,
            )

            # Remove Python code fences if present
            if isinstance(raw, str) and "```python" in raw and "```" in raw:
                generated_code = raw.split("```python")[1].split("```")[0].strip()
            else:
                generated_code = raw

            # Package the LLM execution result for tracking
            llm_execution_result = LLMExecutionResult(
                raw_message=[OAIMessage(role="user", content=code_prompt)],
                raw_response=OAIMessage(role="assistant", content=raw),
            )

            return idx, generated_code, llm_execution_result

        except Exception as e:
            logger.error(f"Error generating code for question {idx}: {e}")
            # Return an empty code string and a minimal LLMExecutionResult on failure
            return (
                idx,
                "",
                LLMExecutionResult(
                    raw_message=[OAIMessage(role="user", content=code_prompt if "code_prompt" in locals() else "")],
                    raw_response=None,
                ),
            )

    def _build_combined_code(self, idx: int, generated_code: str) -> str:
        """
        Assemble the code to be evaluated for a given question.

        Child classes should override this method to incorporate any test code,
        stubs, or other necessary scaffolding along with the generated code.

        Args:
            idx (int): The question index.
            generated_code (str): The code generated by the LLM.

        Returns:
            str: The full code to be evaluated.

        Raises:
            NotImplementedError: If not implemented in subclass.
        """
        raise NotImplementedError("Child classes must implement _build_combined_code")

    @classmethod
    def _create_prompt_template_placeholder_values(
        cls,
        idx: int,
        dataset: BaseCodeDataset,
        prompt_template: PromptTemplate,
        **kwargs,
    ) -> dict:
        """
        Create the placeholder values for the prompt template for a given question.

        Child classes may override this method to provide dataset-specific values.

        Args:
            idx (int): The question index.
            dataset (BaseCodeDataset): The dataset instance.
            prompt_template (PromptTemplate): The prompt template.
            **kwargs: Additional keyword arguments.

        Returns:
            dict: The placeholder values for the prompt template.
        """
        return {}

    def benchmark(
        self,
        prompt_template: PromptTemplate | PromptTemplateBundle,
        **kwargs,
    ) -> BaseCodeBenchmarkResult:
        """
        Run the code-generation benchmark using the provided prompt template.

        This method orchestrates the following workflow:
            1. Generate code for each question in parallel.
            2. Evaluate the generated code serially for correctness.

        Args:
            prompt_template (PromptTemplate | PromptTemplateBundle): The prompt(s) to use.
            **kwargs: Additional arguments for prompt template placeholder values.

        Returns:
            BaseCodeBenchmarkResult: The result of the benchmark.
        """
        if not self.config.allow_code_execution:
            raise PermissionError(
                "Generated code runs in this Python process. Use a disposable, isolated environment and set allow_code_execution=True."
            )
        if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Run code benchmarks on the main thread of an isolated Unix environment.")

        from concurrent.futures import ThreadPoolExecutor, as_completed

        # If a PromptTemplateBundle is provided, compile it to a single PromptTemplate
        if isinstance(prompt_template, PromptTemplateBundle):
            prompt_template = prompt_template.compile()

        total_samples = len(self.config.question_ids)
        llm_statistics = LLMStatistics()

        print(
            f"Evaluating {type(self).__name__}: {total_samples} questions... "
            f"with parallelism = {self.config.parallelism}"
        )

        dataset = self.dataset
        question_ids = self.config.question_ids
        parallelism = self.config.parallelism
        lm_config_for_answering = self.config.lm_config_for_answering

        # Step 1: Generate code in parallel
        generated_codes: dict[int, str] = {}
        llm_exec_results: dict[int, LLMExecutionResult] = {}

        with ThreadPoolExecutor(max_workers=parallelism) as executor:
            futures = {}
            for idx in question_ids:
                # Prepare placeholder values for the prompt template
                prompt_template_placeholder_values: dict[str, Any] = type(
                    self
                )._create_prompt_template_placeholder_values(
                    idx=idx,
                    dataset=dataset,
                    prompt_template=prompt_template,
                    **kwargs,
                )

                # Submit code generation task to the executor
                future = executor.submit(
                    self._generate_code,
                    idx,
                    prompt_template,
                    prompt_template_placeholder_values,
                    lm_config_for_answering,
                )
                futures[future] = idx

            # Collect generated code as tasks complete
            for future in tqdm.tqdm(as_completed(futures), total=total_samples, desc="Generating code"):
                idx = futures[future]
                q_idx, raw_code, llm_exec_result = future.result()
                combined_code = self._build_combined_code(q_idx, raw_code)
                generated_codes[idx] = combined_code
                llm_exec_results[idx] = llm_exec_result

        # Step 2: Evaluate generated code serially for correctness
        correctness: dict[int, bool] = {}
        llm_execution_results: dict[int, LLMExecutionResult] = {}

        for idx in tqdm.tqdm(question_ids, desc="Evaluating code"):
            code_to_eval = generated_codes[idx]

            try:
                evaluation_result = self.evaluator.evaluate_run_without_assertion(code=code_to_eval)
                is_correct = evaluation_result.is_correct
            except Exception as e:
                logger.error(f"Error evaluating question {idx}: {e}")
                is_correct = False

            correctness[idx] = is_correct
            llm_execution_results[idx] = llm_exec_results[idx]

            # Update LLM usage statistics if available
            if llm_exec_results[idx] is not None:
                llm_statistics.update_metrics(llm_exec_results[idx])

        # Return the benchmark result object
        return BaseCodeBenchmarkResult(
            config=self.config,
            correctness=correctness,
            llm_execution_results=llm_execution_results,
            llm_statistics=llm_statistics,
        )

    def get_dataset(self) -> BaseCodeDataset:
        return self.dataset
