"""
Module for SQuAD dataset evaluation. https://huggingface.co/datasets/rajpurkar/squad

This module provides a class for evaluating the SQuAD dataset. It loads the dataset,
extracts questions and answers, and provides methods for retrieving questions and answers
by index, evaluating user answers, and counting the number of samples in the dataset.
"""

from typing import Any

from .abstract_qa_dataset import BaseQADataset


class SQuADDataset(BaseQADataset):
    """Evaluator for the SQuAD dataset.

    This class is responsible for loading the SQuAD dataset, extracting questions and
    answers, and providing methods for evaluating user answers against the true answers.
    """

    def __init__(self, split: str = "validation"):
        """Initialize the evaluator by loading the SQuAD dataset.

        Args:
            split (str, optional): The split of the dataset to load. Defaults to "validation".
        """
        from datasets import load_dataset

        self.dataset = load_dataset("rajpurkar/squad", split=split)
        self.answers = [example["answers"]["text"][0] for example in self.dataset]
        self.questions = [example["question"] for example in self.dataset]
        self.contexts = [example["context"] for example in self.dataset]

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

    def get_context(self, idx: int) -> str:
        """Get the context at the given index.

        Args:
            idx (int): The index of the context to retrieve.

        Returns:
            str: The context at the given index.

        Raises:
            IndexError: If the context ID is out of range.
        """
        return self.get_additional_info_for_question(idx, field_name="context")

    def get_additional_info_for_question(
        self, idx: int, field_names: list[str] | str = "context", *, field_name: str | None = None
    ) -> Any:
        if isinstance(field_names, list):
            return {key: self.get_additional_info_for_question(idx, key) for key in field_names}
        field_name = field_name or field_names
        if field_name == "context":
            if -len(self.dataset) <= idx < len(self.dataset):
                return self.contexts[idx]
            else:
                raise IndexError(f"Context ID out of range: {idx}, valid range: [0, {len(self.dataset) - 1}]")
        else:
            raise ValueError(f"Invalid field name: {field_name}")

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
        return len(self.dataset)
