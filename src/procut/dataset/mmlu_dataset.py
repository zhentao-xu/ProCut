"""
Module for MMLU dataset evaluation.

This module provides a class for evaluating the MMLU dataset. It loads the dataset,
extracts questions, answer choices, and answers, and provides methods for retrieving
the question (formatted with choices) and answer by index, as well as reporting the
number of samples in the dataset.
"""

import os

from procut._logging import logger

from .abstract_qa_dataset import BaseQADataset


class MMLUDataset(BaseQADataset):
    """Evaluator for the MMLU dataset.

    This class is responsible for loading the MMLU dataset, extracting questions, choices,
    and answers, and providing methods for evaluating user answers against the true answers.
    """

    def __init__(self, subset: str, split: str = "test"):
        """Initialize the evaluator by loading the MMLU dataset.

        Args:
            split (str, optional): The split of the dataset to load. Defaults to "test".
                Allowed splits typically are "dev", "validation", or "test".
        """
        from datasets import load_dataset
        from datasets.arrow_dataset import Dataset

        logger.info(f"[MMLUDataset] Loading MMLU dataset (subset: {subset}, split: {split})...")
        allowed_splits = ["dev", "validation", "test"]
        if split not in allowed_splits:
            raise ValueError(f"Invalid split '{split}'. Allowed splits are: {allowed_splits}")

        # Optionally use a cache directory similar to other dataset modules.
        cache_dir = os.getenv("HF_DATASETS_CACHE")

        # Load the dataset from Hugging Face.
        self.dataset: Dataset = load_dataset("cais/mmlu", name=subset, split=split, cache_dir=cache_dir)

        # Extract questions, choices, and answers.
        self.questions = [example["question"] for example in self.dataset]
        self.choices = [example["choices"] for example in self.dataset]
        self.answers = [example["answer"] for example in self.dataset]
        logger.info(f"[MMLUDataset] Loaded successfully. Dataset size: {len(self.dataset)}")

    def get_question(self, idx: int) -> str:
        """Get the question along with its answer choices at the given index.

        Args:
            idx (int): The index of the question to retrieve.

        Returns:
            str: A formatted string combining the question and its answer choices.

        Raises:
            IndexError: If the question index is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            question = self.questions[idx]
            choices = self.choices[idx]
            # Format each choice with a corresponding letter label (A, B, C, …)
            choices_str = "\n".join(f"{chr(65 + i)}. {choice}" for i, choice in enumerate(choices))
            return f"{question}\n\nChoices:\n{choices_str}"
        raise IndexError("Question ID out of range.")

    def get_answer(self, idx: int) -> str:
        """Get the answer at the given index.

        Args:
            idx (int): The index of the answer to retrieve.

        Returns:
            str: The correct answer text.

        Raises:
            IndexError: If the answer index is out of range.
        """
        MAP_INT_TO_STR = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "F", 6: "G", 7: "H"}
        if -len(self.dataset) <= idx < len(self.dataset):
            return MAP_INT_TO_STR[self.answers[idx]]
        raise IndexError("Answer ID out of range.")

    def get_additional_info_for_question(self, idx: int, field_names: list[str]) -> dict[str, str]:
        """Retrieve additional information for a given question.

        This method can be extended to include more metadata (such as domain or category)
        if present in the dataset.

        Args:
            idx (int): The index of the question.
            field_names (list[str]): List of field names to retrieve additional information for.

        Returns:
            dict[str, str]: A dictionary of the additional information fields.
        """
        info = {}
        # Example: If the dataset contains a "domain" field, it can be returned if requested.
        if "subject" in field_names and "subject" in self.dataset.features:
            info["subject"] = self.dataset[idx]["subject"]
        return info

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns:
            int: The total number of samples.
        """
        return len(self.dataset)
