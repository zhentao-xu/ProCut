"""
Module for BigBench Hard dataset evaluation.

This module provides a class for evaluating the BigBench Hard dataset. It loads the dataset
for a specified task, extracts inputs and targets, and provides methods for retrieving them
by index, as well as counting the number of samples in the dataset.
"""

from math import isclose
from typing import Any

from procut._logging import logger

from .abstract_qa_dataset import BaseQADataset


class BigBenchDataset(BaseQADataset):
    """Evaluator for the BigBench Hard dataset.

    This class is responsible for loading the BigBench Hard dataset for a specific task,
    extracting inputs and targets, and providing methods for retrieving them by index.
    """

    def __init__(self, task: str, split: str = "train", ratios: tuple[float, float, float] = (0.25, 0.05, 0.7)):
        """Initialize the evaluator by loading the BigBench Hard dataset.

        Args:
            task (str): The name of the task to load from the BigBench Hard dataset.
            split (str, optional): The split of the dataset to load. Defaults to "train".
        """

        from datasets import load_dataset

        if split not in {"train", "validation", "test"}:
            raise ValueError("Choose train, validation or test.")
        if len(ratios) != 3 or any(r < 0 for r in ratios) or not isclose(sum(ratios), 1):
            raise ValueError("Use three nonnegative ratios that sum to one.")

        # This Parquet mirror calls the entire task "test". Preserve ProCut's
        # original contiguous train, validation and test partitions.
        dataset = load_dataset("lukaemon/bbh", task, split="test")
        train_end = round(len(dataset) * ratios[0])
        validation_end = train_end + round(len(dataset) * ratios[1])
        bounds = {
            "train": (0, train_end),
            "validation": (train_end, validation_end),
            "test": (validation_end, len(dataset)),
        }
        start, end = bounds[split]
        self.dataset = dataset[start:end]

        self.inputs = self.dataset["input"]
        self.targets = self.dataset["target"]

        logger.info(f"[BigBenchDataset] Loaded successfully. Dataset size: {len(self)}")

    def get_question(self, idx: int) -> str:
        """Get the input at the given index.

        Args:
            idx (int): The index of the input to retrieve.

        Returns:
            str: The input at the given index.

        Raises:
            IndexError: If the input ID is out of range.
        """
        if -len(self.inputs) <= idx < len(self.inputs):
            return self.inputs[idx]
        raise IndexError("Input ID out of range.")

    def get_answer(self, idx: int) -> str:
        """Get the target at the given index.

        Args:
            idx (int): The index of the target to retrieve.

        Returns:
            str: The target at the given index.

        Raises:
            IndexError: If the target ID is out of range.
        """
        if -len(self.inputs) <= idx < len(self.inputs):
            return self.targets[idx]
        raise IndexError("Target ID out of range.")

    def get_additional_info_for_question(self, idx: int, field_names: list[str]) -> dict[str, Any]:
        return {}

    def __len__(self) -> int:
        """Get the number of samples in the dataset.

        Returns:
            int: The number of samples in the dataset.
        """
        return len(self.inputs)
