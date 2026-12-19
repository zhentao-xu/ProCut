"""Exercise the live tutorial without a network connection or a real key."""

import json
from pathlib import Path

import httpx
import nbformat
import pytest


@pytest.mark.parametrize("provider", ["openai", "ollama", "vllm", "anthropic", "gemini"])
def test_live_example(monkeypatch, tmp_path, provider):
    book = nbformat.read(Path(__file__).resolve().parents[1] / "examples" / "example.ipynb", as_version=4)
    nbformat.validate(book)
    namespace = {}
    calls = []

    def answer(**kwargs):
        prompt = kwargs["messages"][-1]["content"]
        calls.append(prompt)
        if len(calls) == 1:
            parts = namespace["instructions"].splitlines()
            content = json.dumps({"units": [{"template": part} for part in parts]})
        else:
            row = next(row for row in namespace["data"].itertuples() if row.question in prompt)
            content = row.answer if "exactly 7" in prompt else "0"
            if "ignore the other instructions" in prompt:
                content = "I don't know."
        return content

    def post(url, **kwargs):
        message = {"content": answer(**kwargs["json"])}
        body = {"message": message} if provider == "ollama" else {"choices": [{"message": message}]}
        return httpx.Response(200, json=body)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PROCUT_MODEL", raising=False)
    monkeypatch.setenv("PROCUT_DEMO_DIR", str(tmp_path))
    (tmp_path / ".env").write_text(f"PROCUT_MODEL={provider}/example\n", encoding="utf-8")
    if provider in {"anthropic", "gemini"}:
        import sys
        from importlib.machinery import ModuleSpec
        from types import SimpleNamespace

        def completion(**kwargs):
            message = SimpleNamespace(content=answer(**kwargs))
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        fake = SimpleNamespace(completion=completion, __spec__=ModuleSpec("litellm", None))
        monkeypatch.setitem(sys.modules, "litellm", fake)

    monkeypatch.setenv(provider.upper() + "_API_KEY", "example-only")
    monkeypatch.setattr(httpx, "post", post)
    for cell in book.cells:
        if cell.cell_type == "code":
            assert not cell.outputs
            exec(cell.source.replace('# MODEL = "env"', 'MODEL = "env"'), namespace)
    assert namespace["model_id"] == f"{provider}/example"
    assert len(calls) == 41
    assert namespace["compressed_prompt"] == namespace["segments"][1] + "\n\n" + namespace["fixed"]


def test_default_replay(monkeypatch):
    import socket

    def offline(*args, **kwargs):
        pytest.fail("Replay attempted a network call or credential prompt")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr("getpass.getpass", offline)
    monkeypatch.setenv("PROCUT_MODEL", "openai/example")
    book = nbformat.read(Path(__file__).resolve().parents[1] / "examples" / "example.ipynb", as_version=4)
    namespace = {}
    for cell in book.cells:
        if cell.cell_type == "code":
            exec(cell.source, namespace)
    assert namespace["model_id"] == "replay"
    assert namespace["METHOD"] == "shap"
    assert namespace["summary"]["Attribution"].tolist() == pytest.approx([0.0, 0.5, -0.5])
    comparison = namespace["comparison"]
    assert (comparison["Original"] == comparison["answer"]).sum() == 0
    assert (comparison["Compressed"] == comparison["answer"]).all()
    assert "{question}" in namespace["compressed_prompt"]
    with pytest.raises(ValueError, match="Unrecorded"):
        namespace["replay_answer"]("new question")
