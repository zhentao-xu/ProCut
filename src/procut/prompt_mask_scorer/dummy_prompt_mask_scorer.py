import numpy as np

from procut.prompt_mask_scorer.abstract_prompt_mask_scorer import (
    AbstractPromptMaskScorerFactory,
)


def dummy_prompt_mask_scorer(X: np.ndarray) -> np.ndarray:
    assert len(X.shape) == 2
    num_sample = X.shape[0]
    # dummy score
    dummy_score = 1.0
    return np.ones((num_sample, 1)) * dummy_score


class DummyPromptMaskScorerFactory(AbstractPromptMaskScorerFactory):
    def build(self):
        return dummy_prompt_mask_scorer
