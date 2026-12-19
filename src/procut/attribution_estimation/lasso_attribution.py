from typing import Callable, override

import numpy as np

from .abstract_attribution import AbstractAttributionEstimationMethod


class LASSOAttributionEstimationMethod(AbstractAttributionEstimationMethod):
    """Feature importance method using a linear mask contribution model."""

    def __init__(self, num_samples: int | None = None) -> None:
        super().__init__()
        self.num_samples = num_samples

    @override
    def run(
        self,
        prompt_mask_scorer_func: Callable[[np.ndarray], np.ndarray],
        num_features: int,
    ) -> list[float]:
        """
        Compute feature importance using a linear mask contribution model.

        Args:
            prompt_mask_scorer_func (Callable[[np.ndarray], np.ndarray]):
                A function that takes a feature mask as input and outputs a performance metric.
            num_features (int):
                Number of features to compute importance for.

        Returns:
            list[float]: Feature importances as linear contributions.
        """

        from sklearn.linear_model import Lasso

        if num_features < 1:
            raise ValueError("Provide at least one feature.")
        total = 2**num_features
        count = total if self.num_samples is None else min(self.num_samples, total)
        # Keep the original one-hot, empty and full masks, in that order.
        # For a single feature the full mask is already a one-hot mask.
        essential = [*np.eye(num_features, dtype=int).tolist(), [0] * num_features]
        if num_features > 1:
            essential.append([1] * num_features)
        if count < len(essential):
            raise ValueError(f"Use at least {len(essential)} samples to include all required masks.")

        remaining = count - len(essential)
        seen = {tuple(row) for row in essential}
        masks = list(essential)
        if remaining and count <= total // 2:
            # Uniform draws without replacement avoid allocating 2**n rows for
            # a small explicit sample budget. Keep NumPy's existing RNG.
            while len(masks) < count:
                row = np.random.randint(0, 2, size=num_features).tolist()
                if tuple(row) not in seen:
                    masks.append(row)
                    seen.add(tuple(row))
        elif remaining:
            candidates = [row for row in np.ndindex((2,) * num_features) if row not in seen]
            indices = np.random.choice(len(candidates), size=remaining, replace=False)
            masks.extend(list(candidates[i]) for i in indices)

        feature_masks = np.asarray(masks, dtype=int)
        performance = prompt_mask_scorer_func(feature_masks)
        # Preserve the original regularization and intercept convention.
        lasso = Lasso(alpha=1e-4)
        lasso.fit(feature_masks, performance)
        return lasso.coef_.tolist()
