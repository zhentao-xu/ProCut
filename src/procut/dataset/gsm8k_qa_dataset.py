"""Module for GSM8K dataset evaluation.

This module provides a class for evaluating the GSM8K dataset. It loads the dataset,
extracts questions and answers, and provides methods for retrieving questions and answers
by index, evaluating user answers, and counting the number of samples in the dataset.
"""

from procut._logging import logger

from .abstract_qa_dataset import BaseQADataset


class GSM8KDataset(BaseQADataset):
    """Evaluator for the GSM8K dataset.

    This class is responsible for loading the GSM8K dataset, extracting questions and
    answers, and providing methods for evaluating user answers against the true answers.
    """

    def __init__(
        self,
        split: str = "train",
        ratio: float = 1,
        cache_dir: str | None = None,
    ):
        """Initialize the evaluator by loading the GSM8K dataset.

        Args:
            split (str, optional): The split of the dataset to load. Defaults to "train".
            ratio (float, optional): The ratio of the dataset to load. Defaults to 1.
            cache_dir (str, optional): The directory to cache the dataset. Defaults to the user's cache directory.
        """
        from datasets import load_dataset
        from datasets.arrow_dataset import Dataset

        logger.info("[GSM8KDataset] Loading GSM8K dataset...")

        if split not in {"train", "validation", "test"} or not 0 <= ratio <= 1:
            raise ValueError("Select train, validation or test and use a ratio between 0 and 1.")

        if split == "train":
            self.dataset = load_dataset("openai/gsm8k", "main", cache_dir=cache_dir, split="train")
            train_len = round(len(self.dataset) * ratio)
            self.dataset = Dataset.from_dict(self.dataset[:train_len])

        elif split == "validation":
            self.dataset = load_dataset("openai/gsm8k", "main", cache_dir=cache_dir, split="train")
            train_len = round(len(self.dataset) * (1 - ratio))
            self.dataset = Dataset.from_dict(self.dataset[train_len:])

        elif split == "test":
            self.dataset = load_dataset("openai/gsm8k", "main", cache_dir=cache_dir, split="test")

        self.answers = [example["answer"] for example in self.dataset]
        self.questions = [example["question"] for example in self.dataset]

        logger.info(f"[GSM8KDataset] Loaded successfully. Dataset size: {len(self.dataset)}")

    def get_question(self, idx: int) -> str:
        """Get the question at the given index.

        Args:
            idx (int): The index of the question to retrieve.

        Returns:
            str: The question at the given index.

        Raises:
            IndexError: If the question ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.questions[idx]
        raise IndexError("Question ID out of range.")

    def get_answer(self, idx: int) -> str:
        """Get the answer at the given index.

        Args:
            idx (int): The index of the answer to retrieve.

        Returns:
            str: The answer at the given index.

        Raises:
            IndexError: If the answer ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.answers[idx]
        raise IndexError("Answer ID out of range.")

    def __len__(self) -> int:
        """Get the number of samples in the dataset.

        Returns:
            int: The number of samples in the dataset.
        """
        return len(self.dataset)

    def get_additional_info_for_question(self, idx: int, field_names: list[str]) -> dict[str, str]:
        return {}
