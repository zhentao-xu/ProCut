"""Run both replay paths in fresh kernels before installing development extras."""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

EXAMPLES = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "examples"


def check(method: str, answers: int) -> None:
    book = nbformat.read(EXAMPLES / "example_gsm8k.ipynb", as_version=4)
    nbformat.validate(book)
    code = [cell for cell in book.cells if cell.cell_type == "code"]
    # Force replay even if someone saved a live model choice locally.
    code[0].source = 'MODEL = "replay"'
    for cell in code:
        cell.source = cell.source.replace('METHOD = "loo"', f'METHOD = "{method}"')
        cell.outputs = []
    book.cells.append(
        nbformat.v4.new_code_cell(
            f"""assert model_id == "replay" and METHOD == "{method}"
assert progress.n == progress.total == {answers}
assert comparison.n == comparison.total == 10
assert len(scores) == 3 and size_after < size_before
assert before.accuracy == 0.6 and after.accuracy == 0.8"""
        )
    )
    NotebookClient(book, timeout=180, kernel_name="python3").execute(cwd=str(EXAMPLES))
    plots = sum("image/png" in out.get("data", {}) for cell in code for out in cell.outputs)
    assert plots >= 2, f"Expected both plots, found {plots}"
    print(f"{method} passed with {answers} attribution answers and {plots} plots")


if __name__ == "__main__":
    check("loo", 20)
    check("shap", 40)
