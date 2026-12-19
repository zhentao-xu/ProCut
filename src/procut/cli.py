"""Launch an editable copy of a bundled tutorial."""

import argparse
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

DEMOS = {
    "demo": ("example.ipynb", "Explore prompt compression with replay or a live model"),
    "demo-gsm8k": ("example_gsm8k.ipynb", "Run the offline five-question tutorial"),
}
REPLAY_FILES = (
    "gsm8k_demo.py",
    "data/gsm8k_five.json",
    "data/gsm8k_replay.json",
    "data/GSM8K-LICENSE",
    "data/README.md",
)


def main() -> int:
    parser = argparse.ArgumentParser(prog="procut")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, description) in DEMOS.items():
        demo = commands.add_parser(name, help=description)
        demo.add_argument("--no-launch", action="store_true", help="Only copy the tutorial")
    args = parser.parse_args()
    replay = args.command == "demo-gsm8k"
    required = ["jupyterlab"]
    if replay:
        required.extend(["shap", "seaborn", "ipywidgets"])
    if not args.no_launch and any(find_spec(name) is None for name in required):
        parser.error('Install the demos with python -m pip install "procut[notebook]"')
    source = Path(__file__).parent / "_demo"
    if not source.is_dir():
        source = Path(__file__).resolve().parents[2] / "examples"
    root = Path(mkdtemp(prefix=f"procut-{args.command}-", dir=Path.cwd()))
    filename = DEMOS[args.command][0]
    for name in (filename, *(REPLAY_FILES if replay else ())):
        target = root / "examples" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source / name, target)
    notebook = Path("examples") / filename
    print(root / notebook, flush=True)
    if args.no_launch:
        return 0
    env = os.environ.copy()
    if not replay:
        env["PROCUT_DEMO_DIR"] = str(Path.cwd())
    return subprocess.call([sys.executable, "-m", "jupyterlab", "--notebook-dir=.", str(notebook)], cwd=root, env=env)
