from procut.prompt_pruner.attribution_pruner import AttributionPruner
from procut.prompt_pruner.llm_pruner import LLMPruner


class PromptPrunerFactory:
    """
    Factory class to instantiate prompt pruners by type.
    """

    _pruner_map = {
        "attribution": AttributionPruner,
        "llm": LLMPruner,
    }

    @classmethod
    def get_pruner(cls, pruner_type: str, *args, **kwargs):
        """
        Get a pruner instance by type.

        Args:
            pruner_type (str): The type of pruner to instantiate ("attribution" or "llm").
            *args: Positional arguments to pass to the pruner constructor.
            **kwargs: Keyword arguments to pass to the pruner constructor.

        Returns:
            An instance of the requested pruner.

        Raises:
            ValueError: If the pruner type is not recognized.
        """
        if pruner_type not in cls._pruner_map:
            raise ValueError(f"Unknown pruner type '{pruner_type}'. Available types: {list(cls._pruner_map.keys())}")
        pruner_cls = cls._pruner_map[pruner_type]
        return pruner_cls(*args, **kwargs)
