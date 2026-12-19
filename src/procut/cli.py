"""Open an editable copy of the bundled GSM8K tutorial."""

import argparse
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp


def main() -> int:
    parser = argparse.ArgumentParser(prog="procut")
    commands = parser.add_subparsers(required=True)
    demo = commands.add_parser("demo", help="Copy the GSM8K tutorial and open JupyterLab")
    demo.add_argument("--no-launch", action="store_true", help="Only copy the tutorial")
    args = parser.parse_args()
    if not args.no_launch and any(find_spec(name) is None for name in ("jupyterlab", "shap", "seaborn", "ipywidgets")):
        parser.error('Install the demo with python -m pip install "procut[notebook]"')
    source = Path(__file__).parent / "_demo"
    if not source.is_dir():
        source = Path(__file__).resolve().parents[2] / "examples"  # Editable checkout
    root = Path(mkdtemp(prefix="procut-demo-", dir=Path.cwd()))
    target = root / "examples"
    (target / "data").mkdir(parents=True)
    for name in (
        "example_gsm8k.ipynb",
        "gsm8k_demo.py",
        "data/gsm8k_five.json",
        "data/gsm8k_replay.json",
        "data/GSM8K-LICENSE",
        "data/README.md",
    ):
        copyfile(source / name, target / name)
    notebook = Path("examples/example_gsm8k.ipynb")
    print(root / notebook, flush=True)
    if args.no_launch:
        return 0
    return subprocess.call([sys.executable, "-m", "jupyterlab", "--notebook-dir=.", str(notebook)], cwd=root)
