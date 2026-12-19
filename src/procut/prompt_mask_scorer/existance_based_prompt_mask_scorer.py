from procut.benchmark.abstract_benchmark import AbstractBenchmark
from procut.models import PromptTemplate, PromptTemplateBundle
from procut.prompt_mask_scorer.abstract_prompt_mask_scorer import (
    BasePromptMaskScorerFactory,
)
from procut.prompt_mask_scorer.models import PromptMaskScorerFactoryColumnMaskValue


class ExistanceBasedPromptMaskScorerFactory(BasePromptMaskScorerFactory):
    def __init__(
        self,
        prompt_template_bundle: PromptTemplateBundle,
        benchmark: AbstractBenchmark,
        column_mask: list[PromptMaskScorerFactoryColumnMaskValue] | None = None,
    ) -> None:
        super().__init__(prompt_template_bundle, benchmark, column_mask)

    def get_background_template_bundle(self):
        return PromptTemplateBundle(units=[PromptTemplate(template="")] * self.num_prompt_template_units)
