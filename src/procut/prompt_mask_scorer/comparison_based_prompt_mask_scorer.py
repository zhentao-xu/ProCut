from procut.benchmark.abstract_benchmark import AbstractBenchmark
from procut.models import PromptTemplateBundle
from procut.prompt_mask_scorer.abstract_prompt_mask_scorer import (
    BasePromptMaskScorerFactory,
)
from procut.prompt_mask_scorer.models import PromptMaskScorerFactoryColumnMaskValue


class ComparisonBasedPromptMaskScorerFactory(BasePromptMaskScorerFactory):
    def __init__(
        self,
        prompt_template_bundle: PromptTemplateBundle,
        background_template_bundle: PromptTemplateBundle,
        benchmark: AbstractBenchmark,
        column_mask: list[PromptMaskScorerFactoryColumnMaskValue] | None = None,
    ) -> None:
        assert len(prompt_template_bundle.units) == len(background_template_bundle.units), (
            "The number of prompt template units and background template units must be the same."
        )
        self.background_template_bundle = background_template_bundle
        super().__init__(prompt_template_bundle, benchmark, column_mask)

    def get_background_template_bundle(self):
        return self.background_template_bundle
