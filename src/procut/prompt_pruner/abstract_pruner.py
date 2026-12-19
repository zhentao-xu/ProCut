from abc import ABC, abstractmethod

from pydantic import BaseModel

from procut.models import PromptTemplateBundle


class AbstractPrunerConfig(BaseModel):
    pass


class AbstractPruner(ABC):
    @abstractmethod
    def prune(self, *args, **kwargs) -> tuple[BaseModel, PromptTemplateBundle] | PromptTemplateBundle:
        """Select units to keep, optionally returning the updated attribution output."""
