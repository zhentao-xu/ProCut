"""ProCut prompt compression and public template types."""

from importlib.metadata import PackageNotFoundError, version

from .models import (
    LMConfig,
    Prompt,
    PromptAttributionEstimationOutput,
    PromptBundle,
    PromptMaskScorerFactoryColumnMaskValue,
    PromptTemplate,
    PromptTemplateBundle,
    PromptTemplateUnit,
    PromptUnit,
)
from .procut import ProCUT

try:
    __version__ = version("procut")
except PackageNotFoundError:  # Source tree without package metadata
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "ProCUT",
    "LMConfig",
    "Prompt",
    "PromptUnit",
    "PromptBundle",
    "PromptTemplate",
    "PromptTemplateUnit",
    "PromptTemplateBundle",
    "PromptAttributionEstimationOutput",
    "PromptMaskScorerFactoryColumnMaskValue",
]
