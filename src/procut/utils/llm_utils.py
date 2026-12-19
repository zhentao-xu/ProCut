"""Chat model routing shared by splitters, benchmarks, estimators and pruners."""

import json
import os
import re
from typing import Any, Literal, overload
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel

from procut.models import OAIMessage


def resolve_model_name(lm_id: str, default: str | None = None) -> str:
    """Accept provider/model directly, or a legacy environment alias such as GPT4_1MINI."""
    name = lm_id if "/" in lm_id else os.getenv(lm_id) or default
    if not name or not re.fullmatch(r"[A-Za-z0-9_-]+/\S+", name):
        raise ValueError("Use 'provider/model' or set the model alias to a provider/model pair.")
    return name


def resolve_model_config(lm_id: str, default: str | None = None) -> dict[str, Any]:
    """Resolve provider-specific settings. Never print the returned credentials."""
    provider, model = resolve_model_name(lm_id, default).split("/", 1)
    prefix = provider.upper()
    route = os.getenv(f"{prefix}_API_FORMAT") or provider
    base = os.getenv(f"{prefix}_API_URL") or os.getenv(f"{prefix}_BASE_URL")
    return {
        "model_name": f"{route}/{model}",
        "api_base": base,
        "provider_id": provider,
        f"{route}_api_key": os.getenv(f"{prefix}_API_KEY"),
    }


def _chat_request(base: str, path: str, payload: dict[str, Any], key: str | None, timeout: float) -> str:
    address = urlsplit(base)
    if (
        address.scheme not in {"https", "http"}
        or not address.hostname
        or address.username
        or address.password
        or address.query
        or address.fragment
    ):
        raise ValueError("Use an HTTP(S) API base without credentials, query parameters or fragments.")
    if key and address.scheme == "http" and address.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Use HTTPS when sending a key to a remote inference server.")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    # Do not follow redirects with model inputs or authorization headers.
    response = httpx.post(
        f"{base.rstrip('/')}/{path}", json=payload, headers=headers, timeout=timeout, follow_redirects=False
    )
    if not response.is_success:
        raise RuntimeError(
            f"Chat endpoint returned HTTP {response.status_code}. Check the model, API base, key and options."
        )
    body = response.json()
    return body["message"]["content"] if path == "api/chat" else body["choices"][0]["message"]["content"]


def LiteLLMAdapter(
    lm_id: str, messages: list[OAIMessage], additional_kwargs: dict[str, Any] | None = None
) -> OAIMessage:
    """Use native chat endpoints or LiteLLM. Credentials stay outside the request body."""
    config = resolve_model_config(lm_id)
    provider, model = config["model_name"].split("/", 1)
    options = dict(additional_kwargs or {})
    if any(
        k in options for k in ("api_key", "headers", "extra_headers", "authorization", "model", "messages", "stream")
    ):
        raise ValueError("Use provider environment variables for authentication and LMConfig.lm_id for the model.")
    base = options.pop("api_base", None) or options.pop("base_url", None) or config["api_base"]
    key = config[f"{provider}_api_key"]
    timeout = float(options.pop("timeout", 120))
    if provider in {"openai", "vllm", "openai_compatible", "hosted_vllm"}:
        if not base and config["provider_id"] == "openai":
            base = "https://api.openai.com/v1"
            if not key:
                raise ValueError("Set OPENAI_API_KEY before using the OpenAI API.")
        if not base and provider in {"vllm", "hosted_vllm"}:
            base = "http://127.0.0.1:8000/v1"
        if not base:
            raise ValueError("Set the provider's API_URL to the chat API base including /v1.")
        payload = {"model": model, "messages": messages, **options}
        content = _chat_request(base, "chat/completions", payload, key, timeout)
    elif provider in {"ollama", "ollama_chat"}:
        if "max_tokens" in options:
            options["num_predict"] = options.pop("max_tokens")
        payload = {"model": model, "messages": messages, "stream": False, "options": options}
        content = _chat_request(base or "http://127.0.0.1:11434", "api/chat", payload, key, timeout)
    else:
        try:
            from litellm import completion
        except ImportError:
            raise ImportError("Install the 'llm' extra to use LiteLLM providers.") from None
        if key:
            options["api_key"] = key
        if base:
            options["api_base"] = base
        try:
            response = completion(model=config["model_name"], messages=messages, timeout=timeout, **options)
            choices = getattr(response, "choices", None)
            if not choices:
                raise ValueError("Expected a non-streaming response.")
            content = choices[0].message.content
        except Exception as exc:
            raise RuntimeError(
                f"{provider} request failed ({type(exc).__name__}). Check provider settings and model access."
            ) from None
    if not isinstance(content, str):
        raise ValueError("Expected text in the chat response.")
    return OAIMessage(role="assistant", content=content)


@overload
def invoke_llm(
    lm_id: str,
    messages: list[OAIMessage],
    system_prompt: str | None = ...,
    retry: bool = ...,
    max_retries: int = ...,
    output_type: Literal["string"] | None = ...,
    output_schema: type[BaseModel] | None = ...,
    additional_kwargs: dict[str, Any] | None = ...,
) -> str: ...


@overload
def invoke_llm(
    lm_id: str,
    messages: list[OAIMessage],
    system_prompt: str | None = ...,
    retry: bool = ...,
    max_retries: int = ...,
    output_type: Literal["json", "pydantic"] = ...,
    output_schema: type[BaseModel] | None = ...,
    additional_kwargs: dict[str, Any] | None = ...,
) -> Any: ...


def invoke_llm(
    lm_id: str,
    messages: list[OAIMessage],
    system_prompt: str | None = None,
    retry: bool = True,
    max_retries: int = 1,
    output_type: Literal["json", "string", "pydantic"] | None = None,
    output_schema: type[BaseModel] | None = None,
    additional_kwargs: dict[str, Any] | None = None,
) -> str | dict[str, Any] | list[Any] | BaseModel:
    """Return text, decoded JSON or a validated model. Retry at most max_retries total attempts."""
    if output_type not in (None, "string", "json", "pydantic"):
        raise ValueError("Unsupported output type.")
    if output_type == "pydantic" and output_schema is None:
        raise ValueError("Pass output_schema for pydantic output.")
    if system_prompt:
        messages = [OAIMessage(role="system", content=system_prompt), *messages]
    attempts = max(1, max_retries) if retry else 1
    for attempt in range(attempts):
        try:
            raw = LiteLLMAdapter(lm_id, messages, additional_kwargs)["content"]
            if output_type in (None, "string"):
                return raw
            fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.S | re.I)
            value = json.loads(fenced.group(1) if fenced else raw)
            if output_type == "pydantic" and output_schema is not None:
                return output_schema.model_validate(value)
            if not isinstance(value, (list, dict)):
                raise ValueError("Expected a JSON object or array.")
            return value
        except (ValueError, RuntimeError, KeyError, IndexError, httpx.HTTPError) as exc:
            if attempt + 1 == attempts:
                if isinstance(exc, (RuntimeError, ValueError)) and type(exc) in (RuntimeError, ValueError):
                    raise
                raise ValueError(f"Could not obtain a valid model response ({type(exc).__name__}).") from None
    raise RuntimeError("No inference attempts completed.")
