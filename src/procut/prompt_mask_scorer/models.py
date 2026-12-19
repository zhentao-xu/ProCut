from typing import Callable

import numpy as np
from pydantic import BaseModel, Field, model_validator
from tabulate import tabulate

from procut.models import (
    PromptMaskScorerFactoryColumnMaskValue,
    PromptTemplateBundle,
    PromptTemplateUnit,
)


class PromptMaskScorer(BaseModel):
    prompt_mask_scorer_func: Callable[[np.ndarray], np.ndarray]
    prompt_template_all_bundle: PromptTemplateBundle
    column_mask: list[PromptMaskScorerFactoryColumnMaskValue]
    # you don't need to fill in this field, it will be filled in automatically
    promt_template_units_to_calculate_contribution: list[PromptTemplateUnit] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def calculate_accuracy(cls, values: dict) -> dict:
        column_mask = values.get("column_mask")
        prompt_template_all_bundle = values.get("prompt_template_all_bundle")
        if column_mask and prompt_template_all_bundle:
            promt_template_units_to_calculate_contribution = [
                prompt_template_unit
                for prompt_template_unit, mask in zip(prompt_template_all_bundle.units, column_mask)
                if mask == PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION
            ]
            values["promt_template_units_to_calculate_contribution"] = promt_template_units_to_calculate_contribution
        return values

    @property
    def prompt_template_units_to_calculate_contribution(self) -> list[PromptTemplateUnit]:
        """Measured segments, with the original misspelled field retained for compatibility."""
        return self.promt_template_units_to_calculate_contribution

    def __call__(self, input_array: np.ndarray) -> np.ndarray:
        return self.prompt_mask_scorer_func(input_array)

    def __str__(self):
        # Create a representation of the dataframe with units and roles.
        data = {
            "prompt template unit": [unit for unit in self.prompt_template_all_bundle],
            "mask": [mask for mask in self.column_mask],
        }

        # Convert to string representation using pandas for clarity.
        # third-party imports
        import pandas as pd

        df = pd.DataFrame(data)
        return tabulate(df, headers="keys", tablefmt="grid")

    def __repr__(self) -> str:
        return self.__str__()
