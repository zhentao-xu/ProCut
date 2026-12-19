"""Build a question-answering dataset from pandas DataFrame."""

from typing import Any, Literal

import pandas as pd

from ._splits import row_slice
from .abstract_qa_dataset import BaseQADataset


class DataframeQADataset(BaseQADataset):
    """Access rows from a selected split of user-provided data."""

    def __init__(
        self,
        df: pd.DataFrame,
        input_col_names: list[str] | None = None,
        golden_output_col_names: list[str] | None = None,
        aux_col_names: list[str] | None = None,
        splits: list[Literal["train", "validation", "test"]] = ["train", "test"],
        split_ratio: list[float] = [0.8, 0.2],
        split: Literal["train", "validation", "test"] = "train",
    ) -> None:
        """Initialize the dataset and split it into train/validation/test subsets.

        Args:
            df (pd.DataFrame): The DataFrame containing your data.
            input_col_names (list[str] | None): Column names that will serve as model inputs.
            golden_output_col_names (list[str] | None): Column names that serve as ground-truth outputs/labels.
            aux_col_names (list[str] | None): Column names for any auxiliary data.
            splits (list[Literal["train", "validation", "test"]]): The splits to create. Defaults to ["train", "test"].
            split_ratio (list[float]): The proportion of rows for each split. Defaults to [0.8, 0.2].
            split (Literal["train", "validation", "test"]): The target split to use in the current instance.
        """

        selected = row_slice(len(df), splits, split_ratio, split)
        self._df = df.iloc[selected].copy().reset_index(drop=True)

        self.df_inputs: pd.DataFrame | None = self._df[input_col_names].copy() if input_col_names else None
        self.df_outputs: pd.DataFrame | None = (
            self._df[golden_output_col_names].copy() if golden_output_col_names else None
        )
        self.df_aux_data: pd.DataFrame | None = self._df[aux_col_names].copy() if aux_col_names else None

        self.split = split

    def get_inputs(self, idx: int) -> dict[str, Any]:
        """Get the input at the given index.

        Args:
            idx (int): The index of the input to retrieve.

        Returns:
            dict: Input column names and values.

        Raises:
            IndexError: If the input ID is out of range.
        """
        inputs: dict[str, Any] = {}

        if -len(self._df) <= idx < len(self._df):
            if self.df_inputs is not None:
                inputs = self.df_inputs.iloc[idx].to_dict()
            return inputs
        else:
            raise IndexError(f"Index {idx} out of range for dataset of length {len(self._df)}")

    def get_outputs(self, idx: int) -> dict[str, Any]:
        """Get the target at the given index.

        Args:
            idx (int): The index of the target to retrieve.

        Returns:
            dict: Reference column names and values.
        """
        outputs: dict[str, Any] = {}
        if -len(self._df) <= idx < len(self._df):
            if self.df_outputs is not None:
                outputs = self.df_outputs.iloc[idx].to_dict()
            return outputs
        else:
            raise IndexError(f"Index {idx} out of range for dataset of length {len(self._df)}")

    def get_aux_data(self, idx: int) -> dict[str, str]:
        outputs: dict[str, str] = {}
        if -len(self._df) <= idx < len(self._df):
            if self.df_aux_data is not None:
                outputs = self.df_aux_data.iloc[idx].to_dict()
            return outputs
        else:
            raise IndexError(f"Index {idx} out of range for dataset of length {len(self._df)}")

    def __len__(self) -> int:
        """Get the number of samples in the dataset.

        Returns:
            int: The number of samples in the dataset.
        """
        return len(self._df)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, idx: int | slice):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        return self.get_inputs(idx), self.get_outputs(idx), self.get_aux_data(idx)

    def __str__(self) -> str:
        return f"DataframeDataset(input_col_names={self.df_inputs.columns if self.df_inputs is not None else None}, golden_output_col_names={self.df_outputs.columns if self.df_outputs is not None else None}, aux_col_names={self.df_aux_data.columns if self.df_aux_data is not None else None})"

    def __repr__(self) -> str:
        return self.__str__()

    def get_question(self, idx: int) -> str:
        inputs = self.get_inputs(idx)
        return str(next(iter(inputs.values()))) if len(inputs) == 1 else str(inputs)

    def get_answer(self, idx: int) -> str:
        outputs = self.get_outputs(idx)
        return str(next(iter(outputs.values()))) if len(outputs) == 1 else str(outputs)

    def get_additional_info_for_question(self, idx: int, field_names: list[str]) -> dict[str, Any]:
        return self.get_aux_data(idx)
