"""Exercise the OpenAI tutorial without a network connection or a real key."""

import json
from pathlib import Path

import httpx
import nbformat


def test_live_example(monkeypatch):
    book = nbformat.read(Path(__file__).resolve().parents[1] / "examples" / "example.ipynb", as_version=4)
    nbformat.validate(book)
    namespace = {}
    calls = []

    def answer(url, **kwargs):
        prompt = kwargs["json"]["messages"][-1]["content"]
        calls.append(prompt)
        if len(calls) == 1:
            parts = namespace["instructions"].splitlines()
            content = json.dumps({"units": [{"template": part} for part in parts]})
        else:
            row = next(row for row in namespace["data"].itertuples() if row.question in prompt)
            content = row.answer if "arithmetic silently" in prompt else "0"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    monkeypatch.setenv("OPENAI_API_KEY", "example-only")
    monkeypatch.setattr(httpx, "post", answer)
    for cell in book.cells:
        if cell.cell_type == "code":
            assert not cell.outputs
            exec(cell.source, namespace)
    assert len(calls) == 21
    assert namespace["compressed_prompt"] == namespace["segments"][1] + "\n\n" + namespace["fixed"]
