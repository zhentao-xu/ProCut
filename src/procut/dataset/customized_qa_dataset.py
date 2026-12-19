"""Build a question-answering dataset from lists of questions and answers."""

from typing import Literal

from ._splits import row_slice
from .abstract_qa_dataset import BaseQADataset


class CustomizedQADataset(BaseQADataset):
    """Access rows from a selected split of user-provided data."""

    def __init__(
        self,
        questions: list[str],
        answers: list[str],
        aux_info: dict[str, list[str]],
        splits: list[Literal["train", "validation", "test"]] = ["train", "test"],
        split_ratio: list[float] = [0.8, 0.2],
        split: Literal["train", "validation", "test"] = "train",
    ) -> None:
        """Select matching rows from the question, answer and auxiliary columns.

        Args:
            questions (list[str]): The list of questions.
            answers (list[str]): The list of answers.
            aux_info (dict[str, list[str]]): The auxiliary information.
            splits (list[Literal["train", "validation", "test"]]): The list of dataset splits.
            split_ratio (list[float]): The ratio for each split.
        """
        if len(questions) != len(answers) or any(len(col) != len(questions) for col in aux_info.values()):
            raise ValueError("Questions, answers and auxiliary fields must have the same length.")
        selected = row_slice(len(questions), splits, split_ratio, split)
        self.questions = questions[selected]
        self.answers = answers[selected]
        self.aux_data = {key: column[selected] for key, column in aux_info.items()}
        self.split = split

    def get_question(self, idx: int) -> str:
        """Get the input at the given index.

        Args:
            idx (int): The index of the input to retrieve.

        Returns:
            str: The input at the given index.

        Raises:
            IndexError: If the input ID is out of range.
        """
        if -len(self.questions) <= idx < len(self.questions):
            return self.questions[idx]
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
        if -len(self.answers) <= idx < len(self.answers):
            return self.answers[idx]
        raise IndexError("Target ID out of range.")

    def get_additional_info_for_question(self, idx: int, field_names: list[str]) -> dict[str, str]:
        return {key: self.aux_data[key][idx] for key in field_names}

    def __len__(self) -> int:
        """Get the number of samples in the dataset.

        Returns:
            int: The number of samples in the dataset.
        """
        assert len(self.questions) == len(self.answers)
        return len(self.questions)

    def __str__(self) -> str:
        return f" CustomizedQADataset(split: {self.split}, size: {len(self)})"
