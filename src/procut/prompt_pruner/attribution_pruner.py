import copy
from typing import Literal, override

import numpy as np
from pydantic import Field

from procut.models import (
    PromptAttributionEstimationOutput,
    PromptMaskScorerFactoryColumnMaskValue,
    PromptTemplateBundle,
    PromptTemplateUnit,
)
from procut.prompt_pruner.abstract_pruner import AbstractPruner, AbstractPrunerConfig


class AttributionPrunerConfig(AbstractPrunerConfig):
    remove_ratio: float = Field(0.0, ge=0, le=1)  # Fraction of units to remove
    remove_top_k: int = Field(0, ge=0)  # Number of top units to remove
    method: Literal["top_k", "ratio"] = "top_k"
    hard_remove_threshold: float | None = None  # Remove units below this score if set
    hard_remove_threshold_include: bool = True  # Include units equal to the threshold


class AttributionPruner(AbstractPruner):
    def __init__(self, config: AttributionPrunerConfig):
        self.config = config

    @override
    def prune(
        self, feature_importance_output: PromptAttributionEstimationOutput
    ) -> tuple[PromptAttributionEstimationOutput, PromptTemplateBundle]:
        """
        Prune the prompt template bundle based on the feature importance scores.
        """
        output: PromptAttributionEstimationOutput = copy.deepcopy(feature_importance_output)

        if len(output.prompt_template_units_all) != len(output.prompt_template_units_column_masks):
            raise ValueError("Provide one mask per original unit.")

        # Map by position. Equal text can occur more than once, including in fixed units.
        measured_positions = [
            index
            for index, mask in enumerate(output.prompt_template_units_column_masks)
            if mask == PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION
        ]
        if [output.prompt_template_units_all[i] for i in measured_positions] != output.prompt_template_units:
            raise ValueError("Measured units must follow the column mask in template order.")
        score_index = {position: i for i, position in enumerate(measured_positions)}

        # Calculate the number of units to remove
        if self.config.method == "top_k":
            num_units_to_remove: int = min(self.config.remove_top_k, len(output.prompt_template_units))
        elif self.config.method == "ratio":
            num_units_to_remove: int = int(self.config.remove_ratio * len(output.prompt_template_units))
        else:
            raise ValueError(f"Invalid method: {self.config.method}")

        # Sort indices in ascending order of importance
        sorted_indices = np.argsort(output.prompt_template_unit_importances)
        for i in range(num_units_to_remove):
            index = sorted_indices[i]
            output.prompt_template_units_column_masks[measured_positions[index]] = (
                PromptMaskScorerFactoryColumnMaskValue.SUGGEST_REMOVE
            )

        # Handle the hard remove threshold
        if self.config.hard_remove_threshold is not None:
            for i, importance in enumerate(output.prompt_template_unit_importances):
                if (self.config.hard_remove_threshold_include and importance <= self.config.hard_remove_threshold) or (
                    not self.config.hard_remove_threshold_include and importance < self.config.hard_remove_threshold
                ):
                    output.prompt_template_units_column_masks[measured_positions[i]] = (
                        PromptMaskScorerFactoryColumnMaskValue.SUGGEST_REMOVE
                    )

        pruned_prompt_template_units: list[PromptTemplateUnit] = []
        pruned_prompt_template_units_to_compute_contribution: list[PromptTemplateUnit] = []
        prune_prompt_template_importances: list[float] = []
        for i, mask in enumerate(output.prompt_template_units_column_masks):
            if (
                mask == PromptMaskScorerFactoryColumnMaskValue.USE
                or mask == PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION
            ):
                pruned_prompt_template_units.append(output.prompt_template_units_all[i])
            if mask == PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION:
                pruned_prompt_template_units_to_compute_contribution.append(output.prompt_template_units_all[i])
                prune_prompt_template_importances.append(output.prompt_template_unit_importances[score_index[i]])

        # cleaning.
        output.prompt_template_units = pruned_prompt_template_units_to_compute_contribution
        output.prompt_template_unit_importances = prune_prompt_template_importances
        for i, mask in enumerate(output.prompt_template_units_column_masks):
            if mask == PromptMaskScorerFactoryColumnMaskValue.SUGGEST_REMOVE:
                output.prompt_template_units_column_masks[i] = PromptMaskScorerFactoryColumnMaskValue.NOT_USE

        return (output, PromptTemplateBundle(units=pruned_prompt_template_units))
