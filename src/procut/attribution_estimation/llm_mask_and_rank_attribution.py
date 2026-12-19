from typing import Callable

import numpy as np
from pydantic import BaseModel, Field

from procut._logging import logger
from procut.attribution_estimation.abstract_attribution import (
    AbstractAttributionEstimationMethod,
)
from procut.models import (
    LMConfig,
    OAIMessage,
    PromptMaskScorerFactoryColumnMaskValue,
    PromptTemplate,
    PromptTemplateBundle,
)
from procut.prompt_mask_scorer.models import PromptMaskScorer
from procut.utils.llm_utils import invoke_llm

PROMPT_TEMPLATE_LLM_SEGMENT = PromptTemplate(
    template="""Below is a prompt that has already been split into units: {segmented_prompt_template}"""
)

PROMPT_TEMPLATE_LLM_MASKS = PromptTemplate(
    template="""I would like to select some components and test it on a dataset and then output the ranking of the components according to their importance.
    Please read the segmented prompt, and based on the semantic meaning, choose {num_mask} masks that can help me gather more information in terms of estimating the importance of each component.
    Output Format Instruction:

    Please return only the JSON object of the following format:
    {{
        "rationale": str,
        "masks": [list[list[int]]] # please do not explain each mask here, just output a list of list, no comments.
    }}
    - Field "rationale": a string explaining the rationale behind the selection.
    - Field "masks": selected masks that can help gather more information about estimating the importance of each component.
        Each mask must be of the same length as {num_features}.

    Example:
    masks = [[0,0,1,0,0,1], [1,1,1,0,0,1], [0,0,0,0,0,1], [1,0,1,0,1,1]] represents 4 masks,
    with 1 representing the prompt component is selected and 0 representing the prompt component is not selected.

    If you need to output more, then please put the JSON object within "```json" and "```". Please ensure the json object is valid (e.g. no # comments within the json object).
"""
)

PROMPT_TEMPLATE_EXPERIMENT_RESULTS = PromptTemplate(
    template="""Below are the results with different combinations of prompt components and the corresponding correctness.
    Use these results to determine which prompt components are important.
    {experiments}


    Components that appear in every mask or no mask may still matter. Use their meaning to judge how removing each one might affect task performance.


"""
)

PROMPT_TEMPLATE_SELECT_ACTION_FORMAT_INSTRUCTION_ZERO_SHOT = PromptTemplate(
    template="""
    I would like to use this prompt to feed into LLM and use it for question answering.
    Please read and return the ranking according to the importance of each prompt component.
    The most important prompt component should have the most significant impact on the performance of the test dataset.
   """
)


PROMPT_TEMPLATE_SELECT_ACTION_FORMAT_INSTRUCTION = PromptTemplate(
    template="""
    Output Format Instruction:

    Please return only the JSON object of the following format:
    {{
        "rationale": str,
        "ranking": list[int]
    }}

    Note:
    - Field "rationale": a string explaining the rationale behind the ranking.
    - Field "ranking": a list of integers representing the ranking of each feature according to its importance. The more important component should be ranked in front.

    Example:
    ranking: [3, 4, 0, 2, 5, 1] # index 3 is ranked first and index 4 is ranked second. Start counting from 0.

    If you need to output more, then please put the JSON object within "```json" and "```". Please ensure the json object is valid (e.g. no # comments within the json object).
"""
)


class LLMExperimentMasks(BaseModel):
    """
    The LLM should return:
      - masks: list[list[int]]
    """

    masks: list[list[int]] = Field(...)
    rationale: str | None = None


class LLMExperimentScoreModel(BaseModel):
    """
    The LLM should return:
      - importance: list[float]
      - ranking: list[int]
      - rationale: str
    """

    ranking: list[int] = Field(...)
    rationale: str | None = None


class LLMMaskerAndRankerAttributionEstimationMethod(AbstractAttributionEstimationMethod):
    """Ask a model to rank segments with optional feedback from scored masks."""

    def __init__(self, lm_config: LMConfig = LMConfig(), if_zero_shot: bool = False) -> None:
        """
        Args:
            lm_config (LMConfig): Configuration for LLM calls.
            if_zero_shot (bool): Rank without running the benchmark when true.
        """
        super().__init__()
        self.lm_config = lm_config
        self.if_zero_shot = if_zero_shot

    def run(
        self,
        prompt_mask_scorer_func: Callable[[np.ndarray], np.ndarray],
        num_features: int,
        model_wrapper: PromptMaskScorer,
        num_mask: int | None,
        max_retries: int = 10,
        **kwargs,
    ) -> list[float]:
        """
        Ask a model to propose masks and rank the measured segments using their
        scores. In zero-shot mode, rank directly from the segment text.
        The highest-ranked segment receives 0, the next receives -1, and so on.
        """
        if max_retries < 1:
            raise ValueError("max_retries must be positive.")
        self.num_features = num_features

        if not self.if_zero_shot:
            if num_mask is None:
                num_mask = max(1, num_features // 2)

            feature_masks_llm = self._llm_feature_masks(
                num_features=num_features, num_experiments=num_mask, model_wrapper=model_wrapper
            )
            feature_masks = np.array(feature_masks_llm.masks)

            perf = prompt_mask_scorer_func(feature_masks)
            final_prompt = self._get_final_prompt(all_masks=feature_masks, all_scores=perf, model_wrapper=model_wrapper)

        else:
            final_prompt = self._get_final_prompt(model_wrapper=model_wrapper)

        for attempt in range(max_retries):
            try:
                results = self._ask_llm_for_score(prompt=final_prompt)
                importance = [0.0] * num_features
                for i, feature_idx in enumerate(results.ranking):
                    importance[feature_idx] = -i
                return importance
            except ValueError:
                if attempt == max_retries - 1:
                    raise
        raise ValueError("No valid ranking returned.")

    def _llm_feature_masks(
        self, num_features: int, num_experiments: int, model_wrapper: PromptMaskScorer
    ) -> LLMExperimentMasks:
        """
        Ask for binary masks covering the measured segments.
        """
        prompt_template_compute_contribution = [
            unit.template
            for unit, mask in zip(model_wrapper.prompt_template_all_bundle, model_wrapper.column_mask)
            if mask in {PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION}
        ]
        prompt = PromptTemplateBundle(
            units=[
                PROMPT_TEMPLATE_LLM_SEGMENT,
                PROMPT_TEMPLATE_LLM_MASKS,
            ]
        ).compile()

        prompt = prompt.format(
            num_features=num_features,
            num_mask=num_experiments,
            segmented_prompt_template=prompt_template_compute_contribution,
        )
        max_retries: int = 3
        for _ in range(max_retries):
            try:
                messages = [OAIMessage(role="user", content=prompt)]
                llm_output = invoke_llm(
                    lm_id=self.lm_config.lm_id,
                    messages=messages,
                    output_type="json",
                    max_retries=2,
                    additional_kwargs=self.lm_config.lm_args,
                )
                result = LLMExperimentMasks(**llm_output)
                if len(result.masks) != num_experiments or any(
                    len(mask) != num_features or not set(mask) <= {0, 1} for mask in result.masks
                ):
                    raise ValueError("Incorrect number, width or values of generated masks.")
                return result
            except (TypeError, ValueError, KeyError):
                logger.debug("Retrying an invalid structured model response.")
        raise ValueError("The model did not return valid binary masks after three attempts.")

    def _get_final_prompt(
        self,
        all_masks: np.ndarray | None = None,
        all_scores: np.ndarray | None = None,
        *,
        model_wrapper: PromptMaskScorer,
        **kwargs,
    ) -> str:
        """
        Format the ranking prompt with optional performance feedback.
        """

        prompt_template_compute_contribution = [
            str(i) + ". " + unit.template
            for i, unit in enumerate(model_wrapper.prompt_template_units_to_calculate_contribution)
        ]

        if not self.if_zero_shot:
            if all_masks is None or all_scores is None:
                raise ValueError("Masks and scores are required for feedback.")
            experiments_str = self._format_data_examples_str(
                all_masks, all_scores, prompt_template_compute_contribution
            )
            prompt_template = PromptTemplateBundle(
                units=[
                    PROMPT_TEMPLATE_EXPERIMENT_RESULTS,
                    PROMPT_TEMPLATE_SELECT_ACTION_FORMAT_INSTRUCTION,
                ]
            ).compile()

            prompt_components_str = "\n".join(
                [
                    f"\n<prompt_component {i}>\n" + component + f"\n</prompt_component {i}>\n"
                    for i, component in enumerate(prompt_template_compute_contribution)
                ]
            )

            examples = kwargs.get("examples", None)

            final_prompt = prompt_template.format(
                prompt_components=prompt_components_str,
                experiments=experiments_str,
                examples=examples,
                num_features=len(prompt_template_compute_contribution),
                previous_masks=all_masks,
            )

        else:
            prompt_template = PromptTemplateBundle(
                units=[
                    PROMPT_TEMPLATE_LLM_SEGMENT,
                    PROMPT_TEMPLATE_SELECT_ACTION_FORMAT_INSTRUCTION_ZERO_SHOT,
                    PROMPT_TEMPLATE_SELECT_ACTION_FORMAT_INSTRUCTION,
                ]
            ).compile()

            final_prompt = prompt_template.format(
                segmented_prompt_template=prompt_template_compute_contribution,
                num_features=len(prompt_template_compute_contribution),
            )

        return final_prompt

    def _ask_llm_for_score(self, prompt: str) -> LLMExperimentScoreModel:
        logger.info("Calling LLM to get an estimate of the score and the ranking...")
        max_retries: int = 3
        for _ in range(max_retries):
            try:
                messages = [OAIMessage(role="user", content=prompt)]
                llm_output = invoke_llm(
                    lm_id=self.lm_config.lm_id,
                    messages=messages,
                    output_type="json",
                    max_retries=2,
                    additional_kwargs=self.lm_config.lm_args,
                )
                result = LLMExperimentScoreModel(**llm_output)
                if sorted(result.ranking) != list(range(self.num_features)):
                    raise ValueError("Ranking must be a permutation of all measured indices.")
                return result
            except (TypeError, ValueError, KeyError):
                logger.debug("Retrying an invalid structured model response.")
        raise ValueError("The model did not return a valid ranking after three attempts.")

    def _format_data_examples_str(
        self,
        feature_masks: np.ndarray,
        performance: np.ndarray,
        prompt_template_compute_contribution: list[str],
    ) -> str:
        """Format the experiments string for the prompt."""

        class PromptExistenceAndPerformanceSingle(BaseModel):
            prompt_component_index: int
            prompt_component: str
            prompt_component_existence_status: str

        class PromptExistenceAndPerformance(BaseModel):
            prompt_components_and_performance: list[PromptExistenceAndPerformanceSingle]
            performance: float

        experiments_str = "Prompt Component Existence and Correctness: \n"
        for i, (mask, perf) in enumerate(zip(feature_masks, performance)):
            experiment_prompt_existence_and_performance = PromptExistenceAndPerformance(
                performance=perf,
                prompt_components_and_performance=[
                    PromptExistenceAndPerformanceSingle(
                        prompt_component_index=j,
                        prompt_component=p.strip().replace("\n", " "),
                        prompt_component_existence_status="exist" if m == 1 else "not exist",
                    )
                    for j, (m, p) in enumerate(zip(mask, prompt_template_compute_contribution))
                ],
            )
            experiments_str += "Combination Experiment " + str(i) + ": \n"
            experiments_str += experiment_prompt_existence_and_performance.model_dump_json(indent=4) + "\n"

        return experiments_str

    def _deduplicate_new_masks(self, new_masks: np.ndarray, existing_masks: np.ndarray) -> list[np.ndarray]:
        """
        If the LLM suggests new masks we already have, remove duplicates.
        """
        unique_new_masks = []
        existing_set = {tuple(e) for e in existing_masks.tolist()}
        for nm in new_masks:
            if tuple(nm) not in existing_set:
                unique_new_masks.append(nm)
        logger.info(f"Retaining {len(unique_new_masks)} new masks out of {len(new_masks)} recommended.")
        return unique_new_masks
