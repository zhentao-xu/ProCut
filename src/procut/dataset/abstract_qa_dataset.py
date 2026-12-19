from abc import abstractmethod
from typing import Any

from procut.dataset.abstract_dataset import BaseDataset


class BaseQADataset(BaseDataset):
    def __iter__(self):
        """Iterate over the dataset.

        Returns:
            Iterator: An iterator over the dataset.
        """
        for idx in range(len(self)):
            yield self.get_question(idx), self.get_answer(idx)

    def __getitem__(self, idx: int | slice) -> Any:
        """Get the question and answer at the given index.

        Args:
            idx (int): The index of the question and answer to retrieve.

        Returns:
            tuple: A tuple containing the question and answer at the given index.
        """
        if isinstance(idx, int):
            return self.get_question(idx), self.get_answer(idx)
        elif isinstance(idx, slice):
            return [(self.get_question(i), self.get_answer(i)) for i in range(*idx.indices(len(self)))]
        else:
            raise TypeError("Invalid argument type. Must be int or slice.")

    @abstractmethod
    def get_question(self, idx: int) -> str:
        """
        Get the question at the given index.

        Args:
            idx (int): The index of the question to retrieve.

        Returns:
            str: The question at the given index.
        """

    @abstractmethod
    def get_answer(self, idx: int) -> Any:
        """
        Get the answer at the given index.

        Args:
            idx (int): The index of the answer to retrieve.

        Returns:
            Any: The answer at the given index.
        """

    @abstractmethod
    def get_additional_info_for_question(self, idx: int, field_names: list[str]) -> dict[str, Any]:
        """
        Get additional information for the question at the given index.
        For instance, SQuAD questions have associated contexts.

        Args:
            idx (int): The index of the question to retrieve.

        Returns:
            Any: Additional information for the question at the given index.
        """
