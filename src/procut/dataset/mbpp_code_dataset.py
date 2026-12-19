"""
Module for MBPP (Mostly Basic Python Problems) code dataset evaluation.

This module provides a class for evaluating the MBPP dataset from Google Research.
It loads the dataset, extracts prompts (questions) and corresponding solutions,
and provides methods for retrieving them by index along with test cases.
"""

from typing import Any, Literal

from procut._logging import logger

from .abstract_code_dataset import BaseCodeDataset


class MBPPCodeDataset(BaseCodeDataset):
    """
    Evaluator for the MBPP (Mostly Basic Python Problems) code dataset.

    This class is responsible for loading the MBPP dataset, extracting prompts
    and canonical solutions, and providing methods for retrieving them by index
    (question/answer style), along with additional information like test cases.
    """

    def __init__(
        self,
        split: Literal["train", "validation", "test", "prompt"] = "train",
        cache_dir: str | None = None,
    ):
        """
        Initialize the evaluator by loading the MBPP dataset.

        Note: MBPP provides "train", "validation", and "test" splits.

        Args:
            split (str, optional): The split of the dataset to load.
                                   One of ["train", "validation", "test"].
                                   Defaults to "test".
        """
        from datasets import load_dataset

        logger.info(f"[MBPPCodeDataset] Loading MBPP dataset (split: {split})...")

        # Load the dataset from Hugging Face
        self.dataset = load_dataset("google-research-datasets/mbpp", split=split, cache_dir=cache_dir)

        # Extract fields from the dataset
        # 'text' is the prompt/problem statement
        # 'code_string' is the reference solution
        # 'test_list' are the test cases for this prompt
        # Additional fields include 'test_setup_code', 'challenge_test_list',
        # 'challenge_test_setup_code', etc.
        self.prompts = [example["text"] for example in self.dataset]
        self.solutions = [example["code"] for example in self.dataset]
        self.tests = [example["test_list"] for example in self.dataset]  # Each element is a list of test strings
        # You may also want to store setup code or challenge tests:
        self.test_setup = [example["test_setup_code"] for example in self.dataset]
        self.challenge_tests = [example["challenge_test_list"] for example in self.dataset]
        logger.info(f"[MBPPCodeDataset] Loaded successfully. Dataset size: {len(self.dataset)}")

    def __len__(self) -> int:
        """
        Get the number of samples in the dataset.

        Returns:
            int: The number of samples in the dataset.
        """
        return len(self.dataset)

    def get_question(self, idx: int) -> str:
        """
        Get the prompt at the given index.

        Args:
            idx (int): The index of the prompt to retrieve.

        Returns:
            str: The prompt (problem statement) at the given index.

        Raises:
            IndexError: If the prompt ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.prompts[idx]
        raise IndexError(f"Prompt ID out of range: {idx}")

    def get_answer(self, idx: int) -> str:
        """
        Get the reference solution at the given index.

        Args:
            idx (int): The index of the solution to retrieve.

        Returns:
            str: The solution code at the given index.

        Raises:
            IndexError: If the solution ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.solutions[idx]
        raise IndexError(f"Solution ID out of range: {idx}")

    def get_test_cases(self, idx: int) -> list[str]:
        """
        Get the test cases at the given index.

        Args:
            idx (int): The index of the test cases to retrieve.

        Returns:
            list[str]: A list of test-case strings for that index.

        Raises:
            IndexError: If the test cases ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.tests[idx]
        raise IndexError(f"Test cases ID out of range: {idx}")

    def get_additional_info_for_question(self, idx: int, field_names: list[str]) -> dict[str, Any]:
        """
        Get additional information for the question at the given index.

        For MBPP, this could include items like 'test_setup_code',
        'challenge_test_list', or 'challenge_test_setup_code'.

        Args:
            idx (int): The index of the question to retrieve.
            field_names (list[str]): A list of field names to retrieve.

        Returns:
            dict[str, Any]: A dictionary of requested fields and their values.

        Raises:
            IndexError: If the given index is out of range.
        """
        if not (-len(self.dataset) <= idx < len(self.dataset)):
            raise IndexError(f"Index {idx} out of range for dataset of length {len(self.dataset)}")

        out: dict[str, Any] = {}
        for field in field_names:
            if field == "test_setup_code":
                out[field] = self.test_setup[idx]
            elif field == "challenge_test_list":
                out[field] = self.challenge_tests[idx]
            # If you want to handle more fields from MBPP, add them here.
            else:
                raise ValueError(f"Field '{field}' not recognized for MBPP dataset.")
        return out
