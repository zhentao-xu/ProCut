from abc import ABC
from typing import Any, override


class AbstractDataset(ABC):
    """
    Abstract base class for benchmark evaluators.
    """

    def __len__(self) -> int:
        """
        Get the number of samples in the dataset.

        Returns:
            int: The number of samples in the dataset.
        """

        raise NotImplementedError

    def __iter__(self):
        """Iterate over the dataset.

        Returns:
            Iterator: An iterator over the dataset.
        """

    def __getitem__(self, idx: int | slice) -> Any | list[Any]:
        """Get the question and answer at the given index.

        Args:
            idx (int): The index of the question and answer to retrieve.

        Returns:
            Any: A tuple containing the question and answer at the given index.
        """


class BaseDataset(AbstractDataset):
    @override
    def __str__(self) -> str:
        return f"[{self.__class__.__name__}](size={len(self)})"

    def pretty_print(self):
        import textwrap

        from rich import box
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(
            title=f"[bold cyan]{self.__class__.__name__}[/bold cyan] Dataset Overview",
            show_header=True,
            header_style=None,
            box=box.ROUNDED,
            show_lines=True,
        )
        table.add_column("Field")
        table.add_column("Value")

        # Add dataset size
        try:
            length = len(self)
        except Exception:
            length = "Unknown"
        table.add_row("Number of samples", str(length))

        # Add all user-defined fields (excluding private, methods, and built-ins)
        attrs = {k: v for k, v in vars(self).items() if not k.startswith("_") and not callable(v)}
        for k, v in attrs.items():
            v_str = str(v)
            if len(v_str) > 100:
                v_str = textwrap.shorten(v_str, width=100, placeholder="...")
            table.add_row(str(k), v_str)

        console.print(table)
