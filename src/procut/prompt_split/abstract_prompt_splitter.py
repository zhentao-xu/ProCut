from abc import ABC, abstractmethod

from procut.models import PromptTemplate, PromptTemplateBundle


class AbstractPromptSplitter(ABC):
    """
    Abstract base class for prompt splitters.
    """

    def __init__(self):
        pass

    @abstractmethod
    def split(self, prompt_template: PromptTemplate) -> PromptTemplateBundle:
        """
        Splits the text into prompt units.
        """

    @abstractmethod
    def recover(self, prompt_template_bundle: PromptTemplateBundle) -> PromptTemplate:
        """
        Recovers the original text from a list of prompt units.
        """


class BasePromptSplitter(AbstractPromptSplitter):
    def recover(self, prompt_template_bundle: PromptTemplateBundle) -> PromptTemplate:
        return prompt_template_bundle.compile(delimiter="\n\n")
