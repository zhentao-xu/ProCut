"""Check the notebook install, documentation links and offline tutorial."""

import os
import re
import socket
from importlib.metadata import requires
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import matplotlib
import nbformat
import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "examples" / "example_gsm8k.ipynb"


def test_notebook_install_includes_shap():
    # Development installs also select the attribution extra, which can hide a missing dependency.
    requirements = map(Requirement, requires("procut") or [])
    notebook = {r.name for r in requirements if r.marker is None or r.marker.evaluate({"extra": "notebook"})}
    assert "shap" in notebook


def test_notebook_guide_links():
    """JupyterLab can serve just examples/, so links must also work from that root."""
    book = nbformat.read(NOTEBOOK, as_version=4)
    markdown = "\n".join(cell.source for cell in book.cells if cell.cell_type == "markdown")
    for target in re.findall(r"\]\(([^)]+)\)", markdown):
        link = urlsplit(target)
        if not link.scheme and link.path:
            local = (NOTEBOOK.parent / link.path).resolve()
            assert local.is_relative_to(NOTEBOOK.parent) and local.is_file(), target
        if link.netloc == "github.com" and link.path.startswith("/zhentao-xu/ProCut/blob/main/"):
            guide = ROOT / link.path.removeprefix("/zhentao-xu/ProCut/blob/main/")
            assert guide.is_file(), target
            if link.fragment:
                headings = re.findall(r"^#+ (.+)$", guide.read_text(encoding="utf-8"), re.MULTILINE)
                assert link.fragment in {h.lower().replace(" ", "-") for h in headings}, target


@pytest.mark.parametrize("method,expected", [("loo", 20), ("shap", 40)])
def test_offline_tutorial(monkeypatch, method, expected):
    def offline(*args, **kwargs):
        raise AssertionError("The replay tutorial must not access the network.")

    monkeypatch.setattr(socket.socket, "connect", offline)
    matplotlib.use("Agg")
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    monkeypatch.chdir(NOTEBOOK.parent)
    monkeypatch.syspath_prepend(str(NOTEBOOK.parent))
    book = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(book)
    namespace = {}
    for cell in book.cells:
        if cell.cell_type == "code":
            source = cell.source.replace('METHOD = "loo"', f'METHOD = "{method}"')
            exec(compile(source, "example_gsm8k.ipynb", "exec"), namespace)
    assert namespace["progress"].n == namespace["progress"].total == expected
    assert namespace["comparison"].n == namespace["comparison"].total == 10
    assert namespace["before"].accuracy == 0.6
    assert namespace["after"].accuracy == 0.8
    assert namespace["size_after"] < namespace["size_before"]
    assert len(namespace["scores"]) == 3
    assert namespace["compressed_template"].variables == ["examples", "question"]
    try:
        namespace["answer"]("new prompt")
    except ValueError as exc:
        assert "Unrecorded" in str(exc)
    else:
        raise AssertionError("A replay miss must fail explicitly.")


@pytest.fixture
def notebook_setup(tmp_path, monkeypatch):
    """Use the real selector and setup cells in an isolated project with no user credentials."""
    monkeypatch.syspath_prepend(str(NOTEBOOK.parent))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("gsm8k_demo.DATA", tmp_path / "examples" / "data")
    book = nbformat.read(NOTEBOOK, as_version=4)
    selector, setup = [c.source for c in book.cells if c.cell_type == "code"][:2]

    assert "METHOD" not in selector

    def configure(provider):
        (option,) = re.findall(r'^# (MODEL = "' + provider + r'[^"]*")', selector, re.MULTILINE)
        namespace = {}
        exec(selector.replace("# " + option, option), namespace)
        exec(setup, namespace)
        return namespace["model_id"]

    with patch.dict(os.environ, {}, clear=True):
        yield configure


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "ollama", "vllm"])
def test_notebook_model_selector(notebook_setup, provider, capsys):
    with patch("getpass.getpass", return_value="sample-only") as prompt:
        assert notebook_setup(provider + "/").startswith(provider + "/")
        if provider in {"ollama", "vllm"}:
            prompt.assert_not_called()
        else:
            prompt.assert_called_once()
            assert os.environ[provider.upper() + "_API_KEY"] == "sample-only"
    assert "sample-only" not in capsys.readouterr().out


@pytest.mark.parametrize("settings", [".env", ".venv/.env", ".venv"])
def test_notebook_reads_local_credentials(notebook_setup, settings, tmp_path):
    path = tmp_path / settings
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("PROCUT_MODEL=openai/example\nOPENAI_API_KEY=test-only\n", encoding="utf-8")
    with patch("getpass.getpass", side_effect=AssertionError("Unexpected key prompt")):
        assert notebook_setup("env") == "openai/example"
        assert os.environ["OPENAI_API_KEY"] == "test-only"
        os.environ["OPENAI_API_KEY"] = "exported"
        assert notebook_setup("openai/").startswith("openai/")
        assert os.environ["OPENAI_API_KEY"] == "exported"
