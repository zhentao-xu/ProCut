from typing import Any, Literal, override

from pydantic import BaseModel, Field

from procut.models import LMConfig, OAIMessage, PromptTemplateBundle
from procut.prompt_pruner.abstract_pruner import AbstractPruner, AbstractPrunerConfig
from procut.utils import invoke_llm


class LLMPrunerConfig(AbstractPrunerConfig):
    kept_component_ratio: float | None = Field(default=None, ge=0, le=1)
    kept_component_count: int | None = Field(default=None, ge=0)
    lm_config: LMConfig = LMConfig()
    compression_mode: Literal["count", "ratio"] = "count"


class LLMPrunerOutputSingle(BaseModel):
    template_template_index: int


class LLMPrunerOutput(BaseModel):
    prompt_template_units: list[LLMPrunerOutputSingle]


class LLMPruner(AbstractPruner):
    def __init__(self, config: LLMPrunerConfig):
        self.config = config

    @override
    def prune(
        self, prompt_template_bundle: PromptTemplateBundle, task_description: str | None = None
    ) -> PromptTemplateBundle:
        if self.config.compression_mode == "ratio":
            if self.config.kept_component_ratio is None:
                raise ValueError("Set kept_component_ratio in ratio mode.")
            num_units_to_keep = round(len(prompt_template_bundle.units) * self.config.kept_component_ratio)
        elif self.config.compression_mode == "count":
            if self.config.kept_component_count is None:
                raise ValueError("Set kept_component_count in count mode.")
            num_units_to_keep = max(0, min(self.config.kept_component_count, len(prompt_template_bundle.units)))

        prompt_template_for_compression: str = (
            """
            Below is a list of prompt components.
        """
            + "\n".join(
                [
                    f"""
        <prompt_template (index {i})>
        """
                    + prompt_template_bundle.units[i].template
                    + f"""
        </prompt_template (index {i})>"""
                    for i in range(len(prompt_template_bundle.units))
                ]
            )
            + (
                f"""
                The task is {task_description}.
                """
                if task_description
                else ""
            )
            + f"""
        Please retain {num_units_to_keep} important components; do not change the order of the prompt components.
        """
            + """
        Please return the result in the following format:
        {"prompt_template_units": [{"template_template_index": 0}]}
        Choose distinct zero-based indices and return only JSON.
        """
        )

        res: dict[str, Any] = invoke_llm(
            lm_id=self.config.lm_config.lm_id,
            messages=[
                OAIMessage(
                    role="system",
                    content="You are a helpful assistant",
                ),
                OAIMessage(
                    role="user",
                    content=prompt_template_for_compression,
                ),
            ],
            output_type="json",
            additional_kwargs=self.config.lm_config.lm_args,
        )

        res_obj = LLMPrunerOutput(**res)

        indices = [item.template_template_index for item in res_obj.prompt_template_units]
        if len(indices) != num_units_to_keep or len(set(indices)) != num_units_to_keep:
            raise ValueError("The model must return the requested number of distinct segment indices.")
        if any(i < 0 or i >= len(prompt_template_bundle) for i in indices):
            raise ValueError("The model returned an out-of-range segment index.")
        return PromptTemplateBundle(units=[prompt_template_bundle.units[i] for i in sorted(indices)])
