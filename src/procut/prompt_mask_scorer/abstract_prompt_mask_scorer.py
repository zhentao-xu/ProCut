"""Build callable mask scorers for attribution.

Each row is a binary inclusion mask over measured segments. Fixed units always
remain or are excluded according to the column mask. A scorer returns one
benchmark value per row, in order.
"""

import copy
from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np
from tqdm import tqdm

from procut._logging import logger
from procut.benchmark.abstract_benchmark import (
    AbstractBenchmark,
    BaseBenchmarkResult,
    LLMStatistics,
)
from procut.benchmark.utils import display_benchmark_result
from procut.models import (
    PromptMaskScorerFactoryColumnMaskValue,
    PromptTemplate,
    PromptTemplateBundle,
)
from procut.prompt_mask_scorer.models import PromptMaskScorer


class AbstractPromptMaskScorerFactory(ABC):
    @abstractmethod
    def build(self) -> Callable[[np.ndarray], np.ndarray]:
        raise NotImplementedError("AbstractPromptMaskScorerFactory.build is not implemented")


class BasePromptMaskScorerFactory(AbstractPromptMaskScorerFactory):
    def __init__(
        self,
        prompt_template_bundle: PromptTemplateBundle,
        benchmark: AbstractBenchmark,
        column_mask: list[PromptMaskScorerFactoryColumnMaskValue] | None = None,
    ) -> None:
        """Pair segments with their benchmark and optional fixed or measured roles."""

        # fix_mask is of size #prompt_template_unit
        self.num_prompt_template_units = len(prompt_template_bundle)
        self.foreground_prompt_template_bundle = prompt_template_bundle
        self.background_template_bundle = self.get_background_template_bundle()
        self.empty_prompt_template_bundle = PromptTemplateBundle(
            units=[PromptTemplate(template="")] * self.num_prompt_template_units
        )
        if column_mask is None:
            column_mask = [PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION] * len(prompt_template_bundle)
        self.num_prompt_template_units_to_calculate_contribution = sum(
            [1 for mask in column_mask if mask == PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION]
        )
        self.column_mask = column_mask
        self.benchmark = benchmark

        self._sanity_check()

    def _sanity_check(self):
        if len(self.background_template_bundle) != self.num_prompt_template_units:
            raise ValueError("Foreground and background lengths must match.")
        if len(self.column_mask) != self.num_prompt_template_units:
            raise ValueError("Provide one column mask value per template unit.")
        if not self.num_prompt_template_units_to_calculate_contribution:
            raise ValueError("Select at least one segment for attribution.")
        if any(
            mask
            not in (
                PromptMaskScorerFactoryColumnMaskValue.USE,
                PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
                PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
            )
            for mask in self.column_mask
        ):
            raise ValueError("Invalid column mask value.")

    @abstractmethod
    def get_background_template_bundle(self):
        raise NotImplementedError("BasePromptMaskScorerFactory.get_background_template_bundle is not implemented")

    def build(
        self,
        llm_statistics: LLMStatistics | None = None,
        constant_prompt_placeholder_value: dict[str, Any] | None = None,
        show_progress: bool = True,
        **kwargs,
    ) -> PromptMaskScorer:
        """
        if llm_statistics is provided, then this object will be updated after the prompt_mask_scorer is invoked by FI method.
        """

        if not constant_prompt_placeholder_value:
            constant_prompt_placeholder_value = dict()

        def prompt_mask_scorer(X: np.ndarray) -> np.ndarray:
            # X's column size should be equal to the number of CALCULATE_CONTRIBUTION in column_mask

            logger.debug("Start executing prompt_mask_scorer")
            logger.debug(f"Received X: {X}")

            if len(X.shape) != 2:
                raise ValueError("Input X must be a 2D array")
            if X.shape[1] != self.num_prompt_template_units_to_calculate_contribution:
                raise AssertionError(
                    "The number of columns in prompt_mask_scorer should be consistent with the number of prompt units to estimate contribution,"
                    f"which is {self.num_prompt_template_units_to_calculate_contribution}"
                )

            # Convert false to 0 and true to 1 only if it's a boolean array
            if X.dtype == bool:
                X = X.astype(int)
            if not np.all(np.isin(X, [0, 1])):
                raise ValueError("All values in X must be either 0 or 1")

            X_prompt_template: list[PromptTemplateBundle] = []
            for x in X:
                prompt_template_units: list[PromptTemplate] = []
                ctr_in_x = 0

                for idx, mask in enumerate(self.column_mask):
                    if mask == PromptMaskScorerFactoryColumnMaskValue.USE:
                        prompt_template_units.append(self.foreground_prompt_template_bundle[idx])
                    elif mask == PromptMaskScorerFactoryColumnMaskValue.NOT_USE:
                        prompt_template_units.append(self.empty_prompt_template_bundle[idx])
                    elif mask == PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION:
                        if x[ctr_in_x] == 1:
                            prompt_template_units.append(self.foreground_prompt_template_bundle[idx])
                        elif x[ctr_in_x] == 0:
                            prompt_template_units.append(self.background_template_bundle[idx])

                        ctr_in_x += 1

                X_prompt_template.append(PromptTemplateBundle(units=prompt_template_units))

            logger.info(f"We constructed {len(X_prompt_template)} prompt templates to be benchmarked")

            # benchmark
            benchmark_results: list[BaseBenchmarkResult] = []
            for template_bundle in tqdm(X_prompt_template, desc="Benchmarking templates", disable=not show_progress):
                result: BaseBenchmarkResult = self.benchmark.benchmark(
                    template_bundle, **constant_prompt_placeholder_value, **kwargs
                )
                if show_progress:
                    display_benchmark_result(template_bundle.compile(), result)
                benchmark_results.append(result)

            if llm_statistics is not None:
                llm_statistics_cp: LLMStatistics = copy.deepcopy(llm_statistics)
                for result in benchmark_results:
                    if result.llm_statistics is not None:
                        llm_statistics.merge_statistics(other=result.llm_statistics)
                logger.info(f"📏 LLM statistics is updated from {str(llm_statistics_cp)} to {str(llm_statistics)}")

            return np.array([result.true_north_score for result in benchmark_results])

        return PromptMaskScorer(
            prompt_mask_scorer_func=prompt_mask_scorer,
            prompt_template_all_bundle=self.foreground_prompt_template_bundle,
            column_mask=self.column_mask,
        )
