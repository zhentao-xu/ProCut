# This module provides factories for different types of PromptMaskScorer implementations.

from .comparison_based_prompt_mask_scorer import ComparisonBasedPromptMaskScorerFactory
from .dummy_prompt_mask_scorer import DummyPromptMaskScorerFactory
from .existance_based_prompt_mask_scorer import ExistanceBasedPromptMaskScorerFactory
from .models import PromptMaskScorer

ExistenceBasedPromptMaskScorerFactory = ExistanceBasedPromptMaskScorerFactory
PromptMaskScorerFactory = ExistanceBasedPromptMaskScorerFactory

__all__ = [
    "DummyPromptMaskScorerFactory",
    "ExistanceBasedPromptMaskScorerFactory",
    "ExistenceBasedPromptMaskScorerFactory",
    "ComparisonBasedPromptMaskScorerFactory",
    "PromptMaskScorerFactory",
    "PromptMaskScorer",
]
