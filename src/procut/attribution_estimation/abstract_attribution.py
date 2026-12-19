"""Common contract for estimators with different method-specific arguments."""

from abc import ABC, abstractmethod
from typing import Any


class AbstractAttributionEstimationMethod(ABC):
    """Score prompt segments from a callable that maps binary masks to scores."""

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> list[float]:
        """Return one score in input order per measured segment."""
