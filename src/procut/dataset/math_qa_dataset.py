"""
Module for MATH dataset evaluation.

This module provides a class for evaluating the MATH dataset. It loads the dataset
for a specified task, extracts inputs and targets, and provides methods for retrieving them
by index, as well as counting the number of samples in the dataset.
"""

from typing import Any

from procut._logging import logger

from .abstract_qa_dataset import BaseQADataset


class MATHDataset(BaseQADataset):
    """Evaluator for the MATH dataset.

    This class is responsible for loading the MATH dataset for a specific task,
    extracting inputs and targets, and providing methods for retrieving them by index.
    """

    def __init__(
        self,
        task: str,
        split: str = "train",
        ratio: float = 1,
        cache_dir: str | None = None,
    ):
        """Initialize the evaluator by loading the MATH dataset.

        Args:
            task (str): The name of the task to load from the MATH dataset.
            split (str, optional): The split of the dataset to load. Defaults to "train".
        """
        from datasets import load_dataset
        from datasets.arrow_dataset import Dataset

        logger.info(f"[MATHDataset] Loading MATH dataset (task: {task}, split: {split})...")
        if split not in {"train", "validation", "test"} or not 0 <= ratio <= 1:
            raise ValueError("Select train, validation or test and use a ratio between 0 and 1.")

        if split == "train":
            self.dataset = load_dataset("SevenAIGmbH/MATH-lighteval", task, cache_dir=cache_dir)["train"]
            train_len = round(len(self.dataset) * ratio)
            self.dataset = Dataset.from_dict(self.dataset[:train_len])

        elif split == "validation":
            self.dataset = load_dataset("SevenAIGmbH/MATH-lighteval", task, cache_dir=cache_dir)["train"]
            train_len = round(len(self.dataset) * (1 - ratio))
            self.dataset = Dataset.from_dict(self.dataset[train_len:])

        elif split == "test":
            self.dataset = load_dataset("SevenAIGmbH/MATH-lighteval", task, cache_dir=cache_dir)["test"]

        self.problem = self.dataset["problem"]
        self.solution = self.dataset["solution"]
        self.level = [int(example[6:]) for example in self.dataset["level"]]

        logger.info(f"[MATHDataset] Loaded successfully. Dataset size: {len(self.dataset)}")

    def get_question(self, idx: int) -> str:
        """Get the input at the given index.

        Args:
            idx (int): The index of the input to retrieve.

        Returns:
            str: The input at the given index.

        Raises:
            IndexError: If the input ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.problem[idx]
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
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.solution[idx]
        raise IndexError("Target ID out of range.")

    def get_level(self, idx: int) -> int:
        """Get the level at the given index.

        Args:
            idx (int): The index of the level to retrieve.

        Returns:
            int: the level at that index

        Raises:
            IndexError: If the level ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.level[idx]
        raise IndexError("Level ID out of range.")

    def get_additional_info_for_question(self, idx: int, field_names: list[str]) -> dict[str, Any]:
        return {}

    def __len__(self) -> int:
        """Get the number of samples in the dataset.

        Returns:
            int: The number of samples in the dataset.
        """
        return len(self.dataset)
