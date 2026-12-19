from typing import Any, Dict, Type

from procut.prompt_split.abstract_prompt_splitter import BasePromptSplitter

from .labeled_prompt_splitter import LabeledPromptSplitter
from .llm_prompt_splitter import LLMPromptSplitter
from .paragraph_prompt_splitter import ParagraphPromptSplitter
from .sentence_prompt_splitter import SentencePromptSplitter


class PromptSplitterFactory:
    """
    Factory class to instantiate prompt splitters based on a given name.

    This class provides a robust and extensible interface for retrieving
    prompt splitter instances. It is designed for open source use and
    includes comprehensive error handling and documentation.
    """

    _splitter_map: Dict[str, Type[BasePromptSplitter]] = {
        "llm": LLMPromptSplitter,
        "paragraph": ParagraphPromptSplitter,
        "sentence": SentencePromptSplitter,
        "labeled": LabeledPromptSplitter,
    }

    @staticmethod
    def get_prompt_splitter(name: str, **kwargs: Any) -> BasePromptSplitter:
        """
        Returns an instance of the prompt splitter corresponding to the given name.

        Args:
            name (str): The name of the prompt splitter. One of: "llm", "paragraph", "sentence", "labeled".
            **kwargs: Additional keyword arguments to pass to the splitter constructor.

        Returns:
            BasePromptSplitter: An instance of the selected prompt splitter.

        Raises:
            ValueError: If the provided name does not correspond to a valid splitter.
            TypeError: If the splitter class cannot be instantiated with the provided kwargs.
        """
        if not isinstance(name, str):
            raise TypeError(f"Prompt splitter name must be a string, got {type(name).__name__}.")

        splitter_cls = PromptSplitterFactory._splitter_map.get(name.lower())
        if splitter_cls is None:
            valid_options = ", ".join(sorted(PromptSplitterFactory._splitter_map.keys()))
            raise ValueError(f"Invalid prompt splitter name: '{name}'. Valid options are: {valid_options}.")
        try:
            splitter_instance = splitter_cls(**kwargs)
        except TypeError as e:
            raise TypeError(f"Failed to instantiate splitter '{name}': {e}") from e

        if not isinstance(splitter_instance, BasePromptSplitter):
            raise TypeError(
                f"Splitter '{name}' is not an instance of BasePromptSplitter. "
                f"Got type: {type(splitter_instance).__name__}"
            )
        return splitter_instance
