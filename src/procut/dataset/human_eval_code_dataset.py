"""
Module for HumanEval code dataset evaluation.

This module provides a class for evaluating the HumanEval code dataset from OpenAI.
It loads the dataset, extracts prompts and canonical solutions, and provides methods
for retrieving them by index, as well as any additional info (like test cases and the
entry point) that might be useful for code generation or evaluation tasks.
"""

from procut._logging import logger

from .abstract_code_dataset import BaseCodeDataset


class HumanEvalCodeDataset(BaseCodeDataset):
    """Evaluator for the HumanEval code dataset.

    This class is responsible for loading the HumanEval dataset, extracting prompts
    and canonical solutions, and providing methods for retrieving them by index
    (question/answer style), along with additional information.
    """

    def __init__(
        self,
        split: str = "test",
        cache_dir: str | None = None,
    ):
        """
        Initialize the evaluator by loading the HumanEval dataset.

        Note: The HumanEval dataset only has a single split, typically "test".
        (The dataset on Hugging Face might not provide other splits, but we keep
         this argument for consistency with other dataset classes.)

        Args:
            split (str, optional): The split of the dataset to load.
                                  Defaults to "test".
        """

        from datasets import load_dataset

        logger.info(f"[HumanEvalCodeDataset] Loading HumanEval dataset (split: {split})...")

        # Load the dataset from Hugging Face
        self.dataset = load_dataset("openai/openai_humaneval", split=split, cache_dir=cache_dir)

        # Extract fields from the dataset
        self.prompts = [example["prompt"] for example in self.dataset]
        self.canonical_solutions = [example["canonical_solution"] for example in self.dataset]
        self.tests = [example["test"] for example in self.dataset]
        self.entry_points = [example["entry_point"] for example in self.dataset]

        logger.info(f"[HumanEvalCodeDataset] Loaded successfully. Dataset size: {len(self.dataset)}")

    def __len__(self) -> int:
        """Get the number of samples in the dataset.

        Returns:
            int: The number of samples in the dataset.
        """
        return len(self.dataset)

    def get_question(self, idx: int) -> str:
        """Get the prompt at the given index.

        Args:
            idx (int): The index of the prompt to retrieve.

        Returns:
            str: The prompt at the given index.

        Raises:
            IndexError: If the prompt ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.prompts[idx]
        raise IndexError("Prompt ID out of range.")

    def get_answer(self, idx: int) -> str:
        """Get the canonical solution at the given index.

        Args:
            idx (int): The index of the canonical solution to retrieve.

        Returns:
            str: The canonical solution at the given index.

        Raises:
            IndexError: If the solution ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.canonical_solutions[idx]
        raise IndexError("Solution ID out of range.")

    def get_test_cases(self, idx: int) -> str:
        """Get the test cases at the given index.

        Args:
            idx (int): The index of the test cases to retrieve.

        Returns:
            str: The test cases at the given index.

        Raises:
            IndexError: If the test cases ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.get_additional_info_for_question(idx, ["test"])["test"]
        raise IndexError("Test cases ID out of range.")

    def get_entry_point(self, idx: int) -> str:
        """Get the entry point at the given index.

        Args:
            idx (int): The index of the entry point to retrieve.

        Returns:
            str: The entry point at the given index.

        Raises:
            IndexError: If the entry point ID is out of range.
        """
        if -len(self.dataset) <= idx < len(self.dataset):
            return self.get_additional_info_for_question(idx, ["entry_point"])["entry_point"]
        raise IndexError("Entry point ID out of range.")

    def get_additional_info_for_question(self, idx: int, field_names: list[str]) -> dict[str, str]:
        """
        Get additional information for the prompt at the given index.
        In HumanEval, this could include the 'test' string or the 'entry_point'.

        Args:
            idx (int): The index of the prompt to retrieve additional info for.
            field_names (list[str]): The list of fields to retrieve (e.g. ["test", "entry_point"]).

        Returns:
            dict[str, str]: A dictionary containing the requested fields.

        Raises:
            IndexError: If the index is out of range.
            ValueError: If an invalid field name is provided.
        """
        if not (-len(self.dataset) <= idx < len(self.dataset)):
            raise IndexError("Prompt ID out of range.")

        valid_fields = {
            "test": self.tests[idx],
            "entry_point": self.entry_points[idx],
        }

        result: dict[str, str] = {}
        for field in field_names:
            if field not in valid_fields:
                raise ValueError(f"Invalid field name: {field}. Valid options are: {list(valid_fields.keys())}")
            result[field] = valid_fields[field]

        return result
