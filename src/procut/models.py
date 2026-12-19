"""Core models for prompt feature importance."""

import json
import os
import re
from enum import Enum
from typing import Any, Iterator, Literal, TypedDict, Union

import pandas as pd
from langchain_core.prompts import PromptTemplate as LCPromptTemplate
from pydantic import BaseModel, ValidationInfo, field_validator, model_validator
from tabulate import tabulate

from procut._logging import logger
from procut.constants import GPT4_1MINI_LANGUAGE_MODEL_ID

# Type aliases for prompt abstractions.
Prompt = str
PromptUnit = Prompt


class PromptTemplate(BaseModel):
    """A template for a prompt, with formatting and variable tracking."""

    template: str
    variables: list[str] = []

    @model_validator(mode="before")
    @classmethod
    def _parse_variables(cls, values):
        """Extracts variables from the template string."""
        template = values.get("template", "")
        matches = re.findall(r"(?<!\\){([a-zA-Z_]\w*)}(?!})", template)
        values["variables"] = matches
        return values

    def format(self, *args, **kwargs) -> Prompt:
        """Formats the template with provided arguments.

        Args:
            *args: Positional arguments for string formatting.
            **kwargs: Keyword arguments for string formatting.

        Returns:
            Prompt: The formatted prompt string.
        """
        for key in kwargs:
            if key not in self.variables:
                logger.debug("Warning: Key '%s' not in template variables.", key)
        return self.template.format(*args, **kwargs)

    def __str__(self) -> str:
        return f"PromptTemplate(template={self.template})"

    def to_lc_prompt_template(self) -> LCPromptTemplate:
        """Converts to a LangChain PromptTemplate."""
        return LCPromptTemplate.from_template(self.template)

    @classmethod
    def from_lc_prompt_template(cls, lc_template: LCPromptTemplate) -> "PromptTemplate":
        """Creates a PromptTemplate from a LangChain PromptTemplate."""
        return cls(template=lc_template.template)

    @classmethod
    def from_any(cls, value: Union[str, LCPromptTemplate, "PromptTemplate"]) -> "PromptTemplate":
        """Converts a string, LangChain PromptTemplate, or PromptTemplate to PromptTemplate."""
        if isinstance(value, str):
            return cls(template=value)
        if isinstance(value, LCPromptTemplate):
            return cls.from_lc_prompt_template(value)
        if isinstance(value, PromptTemplate):
            return value
        raise TypeError(f"Cannot convert {type(value)} to PromptTemplate.")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PromptTemplate):
            return False
        return self.template == other.template

    def __hash__(self) -> int:
        return hash(self.template)


PromptTemplateUnit = PromptTemplate


class PromptBundle(BaseModel):
    """An ordered list of prompt units."""

    units: list[PromptUnit]

    model_config = {"arbitrary_types_allowed": True}

    def __len__(self) -> int:
        return len(self.units)

    def compile(self, delimiter: str = "\n\n") -> Prompt:
        """Concatenates prompt units into a single prompt.

        Args:
            delimiter: Delimiter to join prompt units.

        Returns:
            Prompt: The compiled prompt string.
        """
        return delimiter.join(self.units)

    def __str__(self) -> str:
        return f"PromptBundle(size={len(self)}, units={self.units})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PromptBundle):
            return False
        return self.units == other.units

    # The public API iterates over units, while Pydantic iterates over named fields.
    def __iter__(self) -> Iterator[PromptUnit]:  # ty: ignore[incompatible-method-override]
        return iter(self.units)

    def __getitem__(self, index: int) -> PromptUnit:
        return self.units[index]


class PromptTemplateBundle(BaseModel):
    """An ordered list of prompt template units."""

    units: list[PromptTemplateUnit]

    model_config = {"arbitrary_types_allowed": True}

    def compile(self, delimiter: str = "\n\n") -> PromptTemplate:
        """Compiles prompt template units into a single PromptTemplate.

        Args:
            delimiter: Delimiter to join template units.

        Returns:
            PromptTemplate: The compiled prompt template.
        """
        return PromptTemplate(template=delimiter.join([unit.template for unit in self.units]))

    def format(self, *args, **kwargs) -> PromptBundle:
        """Formats all prompt template units and returns a PromptBundle.

        Args:
            *args: Positional arguments for formatting.
            **kwargs: Keyword arguments for formatting.

        Returns:
            PromptBundle: Bundle of formatted prompt units.
        """
        formatted_units = [
            unit.format(*args, **kwargs) if isinstance(unit, PromptTemplate) else unit for unit in self.units
        ]
        return PromptBundle(units=formatted_units)

    def __len__(self) -> int:
        return len(self.units)

    def __str__(self) -> str:
        units_str = "\n".join([f"  {unit}" for unit in self.units])
        return f"PromptTemplateBundle(size={len(self)}, units=[\n{units_str}])"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PromptTemplateBundle):
            return False
        return self.units == other.units

    # The public API iterates over units, while Pydantic iterates over named fields.
    def __iter__(self) -> Iterator[PromptTemplateUnit]:  # ty: ignore[incompatible-method-override]
        return iter(self.units)

    def __getitem__(self, index: int) -> PromptTemplateUnit:
        return self.units[index]

    def pretty_print(self) -> None:
        """Pretty prints the prompt template bundle using a rich Table with softer, less saturated colors."""
        from rich.box import ROUNDED
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(
            title=f"[bold light_slate_grey]PromptTemplateBundle[/bold light_slate_grey] [dim](size={len(self)})[/dim]",
            show_lines=True,
            box=ROUNDED,
            border_style="grey50",  # softer, less saturated border
            title_style="bold light_slate_grey",
        )
        table.add_column(
            "No.",
            style="bold light_slate_grey",
            header_style="bold light_slate_grey",
            no_wrap=True,
            justify="center",
        )
        table.add_column(
            "Template Segments",
            style="pale_green3",
            header_style="bold pale_green3",
            overflow="fold",
        )

        for i, unit in enumerate(self.units):
            index_cell = f"[bold light_slate_grey]{i}[/bold light_slate_grey]"
            template_str = getattr(unit, "template", str(unit)).strip()
            table.add_row(index_cell, f"[pale_green3]{template_str}[/pale_green3]")

        console.print(table)

    @classmethod
    def from_any(cls, prompt_templates: list[PromptTemplate | LCPromptTemplate | str]) -> "PromptTemplateBundle":
        """Converts a list of various prompt template types to a PromptTemplateBundle.

        Args:
            prompt_templates: List of PromptTemplate, LCPromptTemplate, or str.

        Returns:
            PromptTemplateBundle: The resulting bundle.

        Raises:
            ValueError: If input is not a list.
        """
        if not isinstance(prompt_templates, list):
            raise ValueError("prompt_templates must be a list")
        converted_templates: list[PromptTemplateUnit] = [
            PromptTemplate.from_any(template) for template in prompt_templates
        ]
        return cls(units=converted_templates)


class OAIMessage(TypedDict):
    """A message in the OpenAI API format."""

    role: str
    content: str


class PromptMaskScorerFactoryColumnMaskValue(str, Enum):
    """Enum for column mask values in prompt mask scorer factory."""

    USE = "use"
    NOT_USE = "not_use"
    CALCULATE_CONTRIBUTION = "calculate_contribution"
    SUGGEST_REMOVE = "suggest_remove"  # Only available in optimizer output when suggesting removal.


class PromptAttributionEstimationOutput(BaseModel):
    """Output of prompt feature importance analysis."""

    prompt_template_units: list[PromptTemplateUnit]
    prompt_template_unit_importances: list[float]
    prompt_template_units_all: list[PromptTemplateUnit]
    prompt_template_units_column_masks: list[PromptMaskScorerFactoryColumnMaskValue]

    @field_validator("prompt_template_unit_importances")
    @classmethod
    def _validate_importance_length(cls, v, info: ValidationInfo):
        """Ensures importances and units are the same length."""
        units = info.data.get("prompt_template_units")
        if units is not None and len(v) != len(units):
            raise ValueError("prompt_template_unit_importances and prompt_template_units must be of the same size")
        return v

    # The public API iterates over units, while Pydantic iterates over named fields.
    def __iter__(self) -> Iterator[tuple[PromptTemplateUnit, float]]:  # ty: ignore[incompatible-method-override]
        """Iterates over (prompt unit, importance) pairs."""
        return iter(zip(self.prompt_template_units, self.prompt_template_unit_importances))

    def __len__(self) -> int:
        return len(self.prompt_template_units)

    def __str__(self) -> str:
        """Returns a tabular string representation of the output."""
        df = pd.DataFrame(
            [(str(unit), importance) for unit, importance in self],
            columns=pd.Index(["Prompt Unit", "Importance"]),
        )
        return tabulate(df, headers="keys", tablefmt="grid")

    def pretty_print(self) -> None:
        """Pretty prints the output using a rich table with rounded corners and horizontal lines between rows."""
        from rich.box import ROUNDED
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(
            title="Prompt Attribution Estimation Output",
            box=ROUNDED,
            show_lines=True,  # Ensures horizontal lines between rows
        )
        table.add_column("Prompt Unit", style="cyan", no_wrap=True)
        table.add_column("Attribution", style="magenta", no_wrap=True)
        for unit, importance in zip(self.prompt_template_units, self.prompt_template_unit_importances):
            table.add_row(str(unit), f"{importance:.4f}")
        console.print(table)

    def plot(self, method: Literal["bar", "accumulative"] = "bar", wrap_width: int = 40, max_length: int = 80):
        """
        Plot the feature importance of prompt components.

        Args:
            method: "bar" for horizontal bar chart, "accumulative" for cumulative line plot.
        """
        import textwrap

        import matplotlib.pyplot as plt
        import numpy as np
        import seaborn as sns

        units = self.prompt_template_units
        scores = self.prompt_template_unit_importances

        if not units or not scores or len(units) != len(scores):
            logger.warning("No prompt units or importances to plot.")
            return

        # Helper: Shorten and wrap prompt unit labels for readability
        def format_label(unit):
            label = getattr(unit, "template", str(unit))
            label = str(label)
            if len(label) > max_length:
                label = label[: max_length - 3] + "..."
            return "\n".join(textwrap.wrap(label, width=wrap_width))

        # Sort by importance descending
        sorted_pairs = sorted(zip(units, scores), key=lambda x: x[1], reverse=True)
        sorted_units, sorted_scores = zip(*sorted_pairs)
        labels = [format_label(unit) for unit in sorted_units]

        if method == "bar":
            df = pd.DataFrame({"Prompt Component": labels, "Importance Score": sorted_scores})

            plt.figure(figsize=(10, max(3, len(df) * 0.5)))
            sns.set_theme(style="whitegrid")
            ax = sns.barplot(
                data=df,
                y="Prompt Component",
                x="Importance Score",
                hue="Prompt Component",
                palette="viridis",
                legend=False,
            )
            ax.set_xlabel("Importance Score", fontsize=12)
            ax.set_ylabel("Prompt Component", fontsize=12)
            ax.set_title("Prompt Segment Attribution Estimation", fontsize=14, weight="bold")
            # Improve label font size and wrap
            ax.tick_params(axis="y", labelsize=10)
            plt.tight_layout()
            plt.show()

        elif method == "accumulative":
            cum_scores = np.cumsum(sorted_scores)
            x_labels = labels

            plt.figure(figsize=(max(10, len(x_labels) * 0.7), 5))
            plt.plot(
                range(len(cum_scores)),
                cum_scores,
                marker="o",
                label="Cumulative Contribution",
                color="#1f77b4",
                linewidth=2,
            )

            # Highlight the point with maximum cumulative value
            max_idx = int(np.argmax(cum_scores))
            plt.scatter(
                max_idx,
                cum_scores[max_idx],
                color="red",
                zorder=5,
                label="Max Cumulative",
                s=80,
                edgecolor="black",
            )
            plt.axhline(
                y=cum_scores[max_idx],
                color="red",
                linestyle="--",
                alpha=0.7,
                label="Max Cumulative Value",
            )

            # Annotate each point with its cumulative value (if not too many)
            if len(cum_scores) <= 20:
                for i, y in enumerate(cum_scores):
                    plt.annotate(
                        f"{y:.3f}",
                        (i, y),
                        textcoords="offset points",
                        xytext=(0, 8),
                        ha="center",
                        fontsize=8,
                        color="black",
                    )

            plt.xlabel("Prompt Component (Sorted, Added Left to Right)", fontsize=11)
            plt.ylabel("Cumulative Contribution", fontsize=11)
            plt.title("Cumulative Contribution of Prompt Components", fontsize=13, weight="bold")
            plt.xticks(
                ticks=range(len(x_labels)),
                labels=x_labels,
                rotation=45 if len(x_labels) > 1 else 0,
                ha="right",
                fontsize=9,
            )
            plt.legend()
            plt.tight_layout()
            plt.show()
        else:
            raise ValueError(f"Invalid method: {method}")

    def save(self, json_output_path: str) -> None:
        """Saves the output to a JSON file.

        Args:
            json_output_path: Path to the output JSON file.
        """
        folder_path = os.path.dirname(json_output_path)
        if folder_path and not os.path.exists(folder_path):
            os.makedirs(folder_path, exist_ok=True)
            logger.info("Created folder: %s", folder_path)
        with open(json_output_path, "w", encoding="utf-8") as file:
            json.dump(self.model_dump(), file, ensure_ascii=False, indent=2)
        logger.info("Feature importance scores saved to: %s", json_output_path)

    @classmethod
    def load(cls, json_input_path: str) -> "PromptAttributionEstimationOutput":
        """Loads the output from a JSON file.

        Args:
            json_input_path: Path to the input JSON file.

        Returns:
            PromptFeatureImportanceOutput: The loaded output.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        if not os.path.exists(json_input_path):
            raise FileNotFoundError(f"File does not exist: {json_input_path}")
        with open(json_input_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        logger.info("Feature importance scores loaded from: %s", json_input_path)
        return cls(**data)


class LMConfig(BaseModel):
    """Provider/model or environment alias plus non-secret generation options."""

    model_config = {"hide_input_in_errors": True}

    lm_id: str = GPT4_1MINI_LANGUAGE_MODEL_ID
    lm_args: dict[str, Any] = {"temperature": 0.0, "max_tokens": 2000}

    @field_validator("lm_args")
    @classmethod
    def _check_options(cls, options: dict[str, Any]) -> dict[str, Any]:
        """Keep secrets out of serializable configuration and benchmark results."""
        if any(
            key.lower() in {"api_key", "authorization", "headers", "extra_headers", "token", "password", "access_token"}
            or key.lower().endswith("_api_key")
            for key in options
        ):
            raise ValueError("Set credentials in provider environment variables, outside lm_args.")
        return options


class LLMExecutionResult(BaseModel):
    """Result of an LLM execution."""

    raw_message: list[OAIMessage]
    raw_response: OAIMessage | None
