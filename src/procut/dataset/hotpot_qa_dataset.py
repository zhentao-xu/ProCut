"""
Module for HotpotQA dataset evaluation.

This module provides a class for evaluating the HotpotQA dataset. It loads the dataset,
extracts questions and answers, and provides methods for retrieving questions and answers
by index, evaluating user answers, and counting the number of samples in the dataset.
"""

from procut._logging import logger

from .abstract_qa_dataset import BaseQADataset


class HotpotQADataset(BaseQADataset):
    """Evaluator for the HotpotQA dataset.

    This class is responsible for loading the HotpotQA dataset, extracting questions and
    answers, and providing methods for evaluating user answers against the true answers.
    """

    def __init__(self, split: str = "train"):
        """Initialize the evaluator by loading the HotpotQA dataset.

        Args:
            split (str, optional): The split of the dataset to load. Defaults to "train".
        """
        from datasets import load_dataset

        logger.info(f"[HotpotQADataset] Loading HotpotQA dataset (split: {split})...")
        self.dataset = load_dataset("hotpotqa/hotpot_qa", "fullwiki")[split]
        self.answers = [example["answer"] for example in self.dataset]
        self.questions = [example["question"] for example in self.dataset]
        self.supporting_facts = [example["supporting_facts"] for example in self.dataset]
        self.levels = [example["level"] for example in self.dataset]
        self.types = [example["type"] for example in self.dataset]
        self.contexts = [example["context"] for example in self.dataset]
        logger.info(f"[HotpotQADataset] Loaded successfully. Dataset size: {len(self.dataset)}")

    def get_question(self, idx: int) -> str:
        """Get the question at the given index.

        Args:
            idx (int): The index of the question to retrieve.

        Returns:
            str: The question at the given index.

        Raises:
            IndexError: If the question ID is out of range.
        """
        if 0 <= idx < len(self.dataset):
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

    def get_context(self, idx: int) -> str:
        """Get the context at the given index.

        Args:
            idx (int): The index of the context to retrieve.

        Returns:
            str: The context at the given index.

        Raises:
            IndexError: If the context ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.contexts[idx]
        raise IndexError("Context ID out of range.")

    def get_supporting_facts(self, idx: int) -> str:
        """Get the supporting facts at the given index.

        Args:
            idx (int): The index of the supporting facts to retrieve.

        Returns:
            str: The supporting facts at the given index.

        Raises:
            IndexError: If the supporting facts ID is out of range.
        """
        if 0 <= idx < len(self.dataset):
            return self.supporting_facts[idx]
        raise IndexError("Supporting facts ID out of range.")

    def get_additional_info_for_question(self, idx: int, field_names: list[str]) -> dict:
        return {name: self.dataset[idx][name] for name in field_names}

    def __len__(self) -> int:
        """Get the number of samples in the dataset.

        Returns:
            int: The number of samples in the dataset.
        """
        return len(self.dataset)
