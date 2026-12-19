from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class AbstractEvaluator(ABC):
    @abstractmethod
    def evaluate(self, *args: Any, **kwargs: Any) -> BaseModel:
        """Evaluate an answer or code sample and return a structured result."""
