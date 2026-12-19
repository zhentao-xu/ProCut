"""Check both launchers without opening a browser or making model calls."""

import sys
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import pytest

import procut
from procut.cli import main


def test_installed_version():
    assert procut.__version__ == version("procut")


@pytest.mark.parametrize("command, filename", [("demo", "example.ipynb"), ("demo-gsm8k", "example_gsm8k.ipynb")])
def test_demo(command, filename, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=example-only")
    monkeypatch.setattr(sys, "argv", ["procut", command])
    with patch("procut.cli.subprocess.call", return_value=0) as launch:
        assert main() == 0
        args, kwargs = launch.call_args
        notebook = kwargs["cwd"] / args[0][-1]
        assert notebook.name == filename and notebook.is_file()
        assert not list(kwargs["cwd"].rglob(".env"))
        assert (notebook.parent / "data/gsm8k_replay.json").exists() == (command == "demo-gsm8k")
        if command == "demo":
            assert kwargs["env"]["PROCUT_DEMO_DIR"] == str(Path.cwd())
        capsys.readouterr()
        monkeypatch.setattr(sys, "argv", ["procut", command, "--no-launch"])
        assert main() == 0
        copy = Path(capsys.readouterr().out.strip())
        assert copy != notebook and copy.read_bytes() == notebook.read_bytes()
        launch.assert_called_once()
