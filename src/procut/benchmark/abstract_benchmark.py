from abc import ABC, abstractmethod
from typing import override

from pydantic import BaseModel, Field
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from procut.benchmark.models import LLMStatistics
from procut.dataset.abstract_dataset import AbstractDataset
from procut.models import LMConfig, PromptTemplate, PromptTemplateBundle


class AbstractBenchmarkResult(BaseModel):
    """
    Abstract base class for benchmark results.

    Attributes:
        llm_statistics: LLMStatistics object containing statistics about LLM usage.
    """

    llm_statistics: LLMStatistics | None = (
        None  # add this because the single item's result also inherit from this class.
    )

    @property
    def true_north_score(self) -> float:
        """
        The primary score for the benchmark, used for contribution calculation.

        Returns:
            float: The true north score.

        Raises:
            NotImplementedError: If not implemented in subclass.
        """
        raise NotImplementedError("Subclasses must implement true_north_score.")


class BaseBenchmarkResult(AbstractBenchmarkResult, ABC):
    """
    Base class for concrete benchmark results.

    Subclasses should override true_north_score to provide the main metric.
    """

    @property
    @override
    def true_north_score(self) -> float:
        """
        Returns the main metric for this benchmark result.

        Raises:
            NotImplementedError: If not implemented in subclass.
        """
        raise NotImplementedError("Subclasses must implement true_north_score.")


class AbstractBenchmarkConfig(BaseModel, ABC):
    """
    Abstract base class for benchmark configuration.

    Extend this class to define configuration options for specific benchmarks.
    """


class BaseBenchmarkConfig(AbstractBenchmarkConfig, ABC):
    """
    Base configuration for benchmarks.

    Attributes:
        question_ids: list of question IDs to evaluate.
        parallelism: Number of threads to use for parallel execution.
        lm_config_for_evaluator: Configuration for benchmarks using a model judge.
        lm_config_for_answering: Configuration for main LLM.
    """

    question_ids: list[int] = Field(default_factory=list)
    parallelism: int = Field(default=5, ge=1, description="Number of threads for parallel execution.")
    lm_config_for_evaluator: LMConfig = Field(default_factory=LMConfig, description="Config for evaluator LLM.")
    lm_config_for_answering: LMConfig = Field(default_factory=LMConfig, description="Config for main LLM.")
    max_answer_length: int = Field(
        default=4000,
        ge=1,
        description="Maximum length of the generated answer in number of characters, if the generated answer is longer than this value, it will be truncated by keeping the last part of the answer.",
    )


class AbstractBenchmark[C: AbstractBenchmarkConfig](ABC):
    """
    Abstract base class for benchmark evaluators.

    All benchmark classes should inherit from this and implement required methods.
    """

    def __init__(self, config: C) -> None:
        """
        Initialize the benchmark with a configuration.

        Args:
            config (BaseBenchmarkConfig): The configuration for the benchmark.
        """
        self.config: C = config

    @abstractmethod
    def benchmark(
        self,
        prompt_template: PromptTemplate | PromptTemplateBundle,
        **kwargs,
    ) -> BaseBenchmarkResult:
        """
        Run the benchmark using the provided prompt template.

        Args:
            prompt_template (PromptTemplate | PromptTemplateBundle): The prompt(s) to use.
            **kwargs: Additional arguments.

        Returns:
            BaseBenchmarkResult: The result of the benchmark.
        """

    def get_dataset(self) -> AbstractDataset:
        """
        Return the dataset associated with this benchmark.

        Returns:
            AbstractDataset: The dataset.

        Raises:
            NotImplementedError: If not implemented in subclass.
        """
        raise NotImplementedError("Subclasses must implement get_dataset().")


class BaseBenchmark[C: BaseBenchmarkConfig](AbstractBenchmark[C], ABC):
    """
    Base class for concrete benchmark implementations.

    Inherit from this class for standard benchmark behavior.
    """

    def __str__(self) -> str:
        return super().__str__() + f" {self.__class__.__name__}(config={self.config})"

    def pretty_print(self) -> None:
        """Pretty print key fields of the benchmark using rich."""

        console = Console()

        # Gather config fields
        config = getattr(self, "config", None)
        config_items = []
        if config:
            config_items = (
                list(config.model_dump(exclude={"lm_config_for_evaluator", "lm_config_for_answering"}).items())
                if hasattr(config, "model_dump")
                else list(config.__dict__.items())
            )
        else:
            config_items = [("config", "[dim]None[/dim]")]

        # Gather other components
        dataset = getattr(self, "dataset", None)
        dataset_str = str(dataset) if dataset is not None else "[dim]None[/dim]"

        evaluator = getattr(self, "evaluator", None)
        evaluator_str = str(evaluator) if evaluator is not None else "[dim]None[/dim]"

        llm_invoker = getattr(self, "llm_invoker", None)
        llm_invoker_str = repr(llm_invoker) if llm_invoker is not None else "[dim]None[/dim]"

        # Create a single table for all info
        table = Table(
            title=f"[bold cyan]{self.__class__.__name__}[/bold cyan] Benchmark Overview",
            show_header=True,
            header_style="bold magenta",
            box=box.ROUNDED,
            show_lines=True,
        )
        table.add_column("Field", style="bold green")
        table.add_column("Value", style="white")

        # Add config fields
        for k, v in config_items:
            table.add_row(str(k), str(v))

        # Add other components
        table.add_row("Dataset", escape(dataset_str))
        table.add_row("Evaluator", escape(evaluator_str))
        table.add_row("LLM Invoker", escape(llm_invoker_str))

        console.print(table)
