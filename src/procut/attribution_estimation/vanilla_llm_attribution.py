from typing import Any, Callable

import numpy as np
from pydantic import BaseModel, Field

from procut._logging import logger
from procut.models import (
    LMConfig,
    OAIMessage,
    PromptMaskScorerFactoryColumnMaskValue,
    PromptTemplate,
    PromptTemplateBundle,
)
from procut.prompt_mask_scorer.models import PromptMaskScorer
from procut.utils.llm_utils import invoke_llm

from .abstract_attribution import AbstractAttributionEstimationMethod

PROMPT_TEMPLATE_INSTRUCTION = PromptTemplate(
    template="""
You are an expert in evaluating the contribution of individual components within a Large Language Model (LLM) prompt using the concept of Shapley values. Your task is to assess the importance of each component in a prompt template based on its contribution to task performance.

The Shapley value is a method used to fairly distribute the contribution of each component by considering its incremental improvement on the model's performance in all possible combinations of components. Please provide contribution values for each prompt component that reflect this principle.

Instructions:
**Contribution Values:** Assign each component a contribution score ranging from -1 to 1:
   - 1 indicates that the component is essential and contributes maximally to achieving the task.
   - 0 indicates that the component is negligible in its contribution.
   - Values between 0 and 1 reflect a positive contribution, while negative values indicate detriment.
 Below is the complete prompt that will be sent to the LLM for addressing questions, without additional information:

{prompt_components}
"""
)


PROMPT_TEMPLATE_EXAMPLES = PromptTemplate(
    template="""Below are the examples of input data to be used for computing prompt template component contributions:
{examples}
"""
)

PROMPT_TEMPLATE_FORMAT_INSTRUCTION = PromptTemplate(
    template="""Please provide the prompt template component contributions in the following format.
    Please ensure the number of elements within the contributions list matches the number of prompt template components I provided above.

    {{
        "contributions": [
            {{
                "prompt_template_component": # please provide the prompt template component 0 here,
                "contribution":  # please provide the contribution 0 value here,
                "rationale":  # please provide the rationale for the contribution 0 value here
            }},
            {{
                "prompt_template_component": # please provide the prompt template 1 component here,
                "contribution":  # please provide the contribution value 1 here,
                "rationale":  # please provide the rationale for the contribution value 1 here
            }}
            ...
        ]
    }}
"""
)


class LLMFeatureImportanceOutputModelSingle(BaseModel):
    prompt_template_component: str = Field(
        ...,
        description="List of prompt template components.",
    )
    contribution: float = Field(
        ...,
        description="Contribution as the impact of each prompt template component on the model performance.",
    )
    rationale: str = Field(
        ...,
        description="Rationale for the contribution value.",
    )


class LLMFeatureImportanceOutputModel(BaseModel):
    contributions: list[LLMFeatureImportanceOutputModelSingle] = Field(
        ...,
        description="Contributions of each prompt template component to the model performance.",
    )


class VanillaAttributionEstimationMethod(AbstractAttributionEstimationMethod):
    """Prompt template component contribution method using LLM strategy."""

    def __init__(
        self,
        lm_config: LMConfig = LMConfig(),
    ) -> None:
        super().__init__()
        self.lm_config = lm_config

    def run(
        self,
        prompt_mask_scorer_func: Callable[[np.ndarray], np.ndarray],
        num_features: int,
        model_wrapper: PromptMaskScorer,
        **kwargs,
    ) -> list[float]:
        """
        Given a list of prompt template components, compute the contributions of each component using the LLM.

        Algorithm Complexity: O(n_features)

        Args:
            model_wrapper (Callable[[np.ndarray], np.ndarray]): A function that takes a feature mask as input and outputs a performance metric.
            num_features (int): Total number of components for which contributions are to be computed.
            prompt_components (list[str] | None): List of prompt template components. Defaults to None.
            **kwargs: Additional keyword arguments. This can optionally contain:
                - examples (str): Examples of input data to be used for computing component contributions. Defaults to None.

        Returns:
            list[float]: Contributions of each prompt template component to the model performance.
        """
        assert model_wrapper is not None, "model_wrapper must be provided for LLMFeatureImportance."

        prompt_template_use_and_compute_contribution: list[str] = [
            unit.template
            for unit, mask in zip(model_wrapper.prompt_template_all_bundle, model_wrapper.column_mask)
            if mask
            in {
                PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
                PromptMaskScorerFactoryColumnMaskValue.USE,
            }
        ]
        prompt_template_use_and_compute_contribution_mask = [
            mask
            for mask in model_wrapper.column_mask
            if mask
            in {
                PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
                PromptMaskScorerFactoryColumnMaskValue.USE,
            }
        ]
        prompt_template_compute_contribution_mask_index: list[int] = [
            i
            for i, mask in enumerate(prompt_template_use_and_compute_contribution_mask)
            if mask == PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION
        ]

        examples = kwargs.get("examples", None)
        logger.info(f"Running LLMFeatureImportance with {num_features} components.")

        contributions_prompt_template: PromptTemplate = PromptTemplateBundle(
            units=[
                PROMPT_TEMPLATE_INSTRUCTION,
                PROMPT_TEMPLATE_EXAMPLES if examples else PromptTemplate(template=""),
                PROMPT_TEMPLATE_FORMAT_INSTRUCTION,
            ]
        ).compile()

        contributions_prompt = contributions_prompt_template.format(
            prompt_components="\n".join(
                [
                    f"\n<prompt_component {i}>\n" + component + f"\n</prompt_component {i}>\n"
                    for i, component in enumerate(prompt_template_use_and_compute_contribution)
                ]
            ),
            examples=examples,
        )

        max_retries: int = 5
        while max_retries > 0:
            try:
                contributions_output_dict: dict[str, Any] = invoke_llm(
                    lm_id=self.lm_config.lm_id,
                    messages=[OAIMessage(role="user", content=contributions_prompt)],
                    output_type="json",
                    max_retries=5,
                    additional_kwargs=self.lm_config.lm_args,
                )

                contributions_output = LLMFeatureImportanceOutputModel(**contributions_output_dict)

                # keep only those contributions that need to be computed
                assert len(contributions_output.contributions) == len(prompt_template_use_and_compute_contribution), (
                    "Contributions must be provided for all prompt components."
                )
                contributions_output.contributions = [
                    contributions_output.contributions[i] for i in prompt_template_compute_contribution_mask_index
                ]
                break
            except (TypeError, ValueError, KeyError, AssertionError):
                logger.debug("Retrying an invalid contribution response.")
                max_retries -= 1
                if not max_retries:
                    raise ValueError("The model did not return valid contributions.") from None
                continue

        assert len(contributions_output.contributions) == len(prompt_template_compute_contribution_mask_index), (
            "Contributions must be provided for all prompt components."
        )

        contribution_values: list[float] = [contrib.contribution for contrib in contributions_output.contributions]

        # Normalize the contributions
        total_contribution = sum(contribution_values)
        normalized_contributions = contribution_values
        if total_contribution > 0:
            normalized_contributions = [contrib / total_contribution for contrib in contribution_values]

        # Log results and return
        logger.info(f"Prompt template component contributions: {normalized_contributions}")
        return normalized_contributions
