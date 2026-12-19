"""Request routing, parsing and credential separation, without network access."""

import sys
from types import SimpleNamespace

import httpx
import pytest

from procut.models import OAIMessage
from procut.utils.llm_utils import invoke_llm, resolve_model_name

MESSAGES: list[OAIMessage] = [{"role": "user", "content": "hello"}]


@pytest.mark.parametrize(
    "model,base,path",
    [
        ("openai/test", "https://api.openai.com/v1", "chat/completions"),
        ("ollama/small", "http://127.0.0.1:11434", "api/chat"),
        ("vllm/org/my-model", "http://127.0.0.1:8000/v1", "chat/completions"),
        ("server/org/my-model", "https://inference.example.org/v1", "chat/completions"),
    ],
)
def test_routing(monkeypatch, model, base, path):
    monkeypatch.setenv("MODEL_ALIAS", model)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-only-for-test")
    monkeypatch.setenv("SERVER_API_FORMAT", "openai")
    monkeypatch.setenv("SERVER_API_URL", "https://inference.example.org/v1")
    monkeypatch.setenv("SERVER_API_KEY", "server-only")
    for provider in ("OPENAI", "VLLM", "OLLAMA"):
        for suffix in ("_API_URL", "_BASE_URL", "_API_FORMAT"):
            monkeypatch.delenv(provider + suffix, raising=False)
        if provider != "OPENAI":
            monkeypatch.delenv(provider + "_API_KEY", raising=False)

    def post(url, **kwargs):
        assert url == f"{base}/{path}"
        body = kwargs["json"]
        assert body["model"] == model.split("/", 1)[1]
        assert body["messages"][0]["role"] == "system"
        assert "fake-only-for-test" not in str(body)
        if model.startswith("openai/"):
            assert kwargs["headers"]["Authorization"] == "Bearer fake-only-for-test"
        elif model.startswith("server/"):
            assert kwargs["headers"]["Authorization"] == "Bearer server-only"
        else:
            assert "Authorization" not in kwargs["headers"]
        message = {"content": '```json\n{"score":1}\n```'}
        if path == "api/chat":
            assert body["options"]["num_predict"] == 20
            return httpx.Response(200, json={"message": message})
        return httpx.Response(200, json={"choices": [{"message": message}]})

    monkeypatch.setattr(httpx, "post", post)
    result = invoke_llm(
        "MODEL_ALIAS", MESSAGES, system_prompt="system", output_type="json", additional_kwargs={"max_tokens": 20}
    )
    assert result == {"score": 1}
    assert len(MESSAGES) == 1


@pytest.mark.parametrize("provider", ["anthropic", "gemini", "bedrock", "azure", "groq"])
def test_litellm_provider(monkeypatch, provider):
    def completion(**options):
        assert options["model"] == provider + "/model"
        assert options["api_key"] == "placeholder"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    monkeypatch.setenv(provider.upper() + "_API_KEY", "placeholder")
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    assert invoke_llm(provider + "/model", MESSAGES) == "ok"


def test_redaction_and_unsafe_remote_key(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "sentinel")
    monkeypatch.setenv("VLLM_API_URL", "http://inference.example.org/v1")
    with pytest.raises(ValueError, match="HTTPS"):
        invoke_llm("vllm/model", MESSAGES)
    monkeypatch.setenv("VLLM_API_URL", "https://inference.example.org/v1")
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: httpx.Response(401, text="sentinel"))
    with pytest.raises(RuntimeError, match="401") as err:
        invoke_llm("vllm/model", MESSAGES)
    assert "sentinel" not in str(err.value)
    with pytest.raises(ValueError, match="environment"):
        invoke_llm("vllm/model", MESSAGES, additional_kwargs={"api_key": "sentinel"})
    with pytest.raises(ValueError):
        resolve_model_name("MISSING_MODEL_ALIAS_FOR_TEST")
