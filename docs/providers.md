# Connect a model to ProCut

[OpenAI](#openai) · [Anthropic](#anthropic) · [Google Gemini](#google-gemini) · [Local Ollama](#local-ollama) · [vLLM](#vllm) · [Test the connection](#test-the-connection)

The [GSM8K notebook](../examples/example_gsm8k.ipynb) runs offline with `MODEL = "replay"`. Switching to a live model sends prompts to that model. The walkthrough makes **30 answer requests with leave-one-out** or **50 with SHAP**. Hosted services may charge for them.

## Choose how to connect

**For a quick notebook run**, follow the [quickstart](../README.md#quickstart). The notebook extra includes the OpenAI, Ollama and vLLM adapters. For Anthropic or Gemini, also run the following in the same Python environment, then restart the kernel.

```sh
python -m pip install -e '.[notebook,llm]'
```

In the first code cell, leave `MODEL = "replay"` in place and uncomment **one** line below it. The selected line overrides replay. Run the next cell and enter your key in the hidden prompt if asked. For a local model, start its server first. Restart the kernel when switching providers.

```python
MODEL = "replay"
# MODEL = "openai/gpt-5.4-mini"
# MODEL = "anthropic/claude-haiku-4-5-20251001"
# MODEL = "gemini/gemini-3.6-flash"
# MODEL = "ollama/qwen2.5:3b"
# MODEL = "vllm/procut-demo"
# MODEL = "env"  # Read PROCUT_MODEL from your environment or .env file
```

**For repeated runs or Python scripts**, save your settings in a local `.env` file beside `pyproject.toml`. From the repository root, copy the [commented template](../.env.example) once. This command leaves an existing file intact.

```sh
cp -n .env.example .env
```

Uncomment one block in `.env`, or copy a block below. Fill in any required key after `=`. For the notebook, select `MODEL = "env"`. For scripts, run Python from the repository root and use `os.environ["PROCUT_MODEL"]` after importing ProCut.

Shell variables take precedence. The notebook also checks `.venv/.env` and a plain `.venv` settings file for missing values. A Python virtual environment typically occupies the `.venv` directory. Keep its contents intact and use the top-level `.env` for new setups.

## OpenAI

Get an [OpenAI API key](https://platform.openai.com/api-keys). For a one-off run, uncomment `MODEL = "openai/gpt-5.4-mini"` and paste the key at the hidden `sk-...` prompt. To reuse the key, put these lines in `.env`.

```dotenv
PROCUT_MODEL=openai/gpt-5.4-mini
OPENAI_API_KEY=
```

ProCut uses [Chat Completions](https://developers.openai.com/api/docs/models/gpt-5.4-mini) directly. Keep `openai/` when switching to another compatible model.

## Anthropic

Install the `llm` extra as shown above. Create an [Anthropic API key](https://console.anthropic.com/settings/keys). Uncomment `MODEL = "anthropic/claude-haiku-4-5-20251001"` for the hidden prompt or save the following in `.env`.

```dotenv
PROCUT_MODEL=anthropic/claude-haiku-4-5-20251001
ANTHROPIC_API_KEY=
```

To use a different Claude model, put its [Anthropic API ID](https://platform.claude.com/docs/en/about-claude/models/overview) after `anthropic/`.

## Google Gemini

Install the `llm` extra as shown above. Get a [Gemini API key in Google AI Studio](https://aistudio.google.com/apikey). Uncomment `MODEL = "gemini/gemini-3.6-flash"` for the hidden prompt or save the following in `.env`.

```dotenv
PROCUT_MODEL=gemini/gemini-3.6-flash
GEMINI_API_KEY=
```

The first `gemini/` selects the provider. The second part is the [model ID](https://ai.google.dev/gemini-api/docs/models).

## Local Ollama

Start the [Ollama app](https://ollama.com/download) or run `ollama serve` in a separate terminal. Download the [example model](https://ollama.com/library/qwen2.5:3b) once.

```sh
ollama pull qwen2.5:3b
```

Uncomment `MODEL = "ollama/qwen2.5:3b"`. The local server needs no key. To use the same model in scripts, save these settings in `.env`.

```dotenv
PROCUT_MODEL=ollama/qwen2.5:3b
OLLAMA_API_URL=http://127.0.0.1:11434
```

Use `ollama list` to find other installed names. The native adapter appends `/api/chat` to the server root. The notebook uses the recording settings for the example Qwen model so you can compare a fresh run with replay.

## vLLM

If you already have a server, use its advertised model name. Otherwise, on a machine with [vLLM installed](https://docs.vllm.ai/en/stable/getting_started/quickstart/), start an [OpenAI-compatible server](https://docs.vllm.ai/en/stable/cli/serve/) in a separate terminal.

```sh
vllm serve Qwen/Qwen2.5-1.5B-Instruct --served-model-name procut-demo --host 127.0.0.1 --port 8000
```

Wait for the server to start. Check its name with `curl http://127.0.0.1:8000/v1/models`. Uncomment `MODEL = "vllm/procut-demo"` for this local example, or use the following `.env` block.

```dotenv
PROCUT_MODEL=vllm/procut-demo
VLLM_API_URL=http://127.0.0.1:8000/v1
```

For a **remote server**, replace the example host and model name below. Set `VLLM_API_KEY` in `.env` if the server requires authentication. Choose `MODEL = "env"` in the notebook. ProCut appends `/chat/completions` to the base URL. Use HTTPS for remote inference.

```dotenv
PROCUT_MODEL=vllm/procut-demo
VLLM_API_URL=https://inference.example.org/v1
VLLM_API_KEY=
```

## Test the connection

After configuring `.env`, try one request before running the full benchmark. Start Python in the repository root. A successful call prints the model's reply, usually `OK`.

```python
import os

from procut.utils import invoke_llm

reply = invoke_llm(
    lm_id=os.environ["PROCUT_MODEL"],
    messages=[{"role": "user", "content": "Reply with only OK."}],
    retry=False,
)
print(reply)
```

Then use [the Python example](../README.md#compress-your-own-prompt) or restart the notebook kernel and run all cells.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| The notebook still says `replay` | Uncomment one model override and run the first cell again. To use `PROCUT_MODEL`, select `MODEL = "env"`. |
| The previous model or key is still active | Restart the kernel after editing `.env`. Remove conflicting shell variables before starting Jupyter. |
| Missing LiteLLM | Install `.[notebook,llm]` in the environment used by your kernel. |
| Authentication failure | Check the key name and the account's model access. Never print or commit the key. |
| Connection refused or HTTP 404 | Check the server, model ID and port. Ollama uses the server root. vLLM uses a base ending in `/v1`. |
| Rejected generation parameters | Pass `LMConfig(lm_id=..., lm_args={})` for provider defaults, then add supported options individually. |

For additional [LiteLLM providers](https://docs.litellm.ai/docs/providers), use their provider prefix and authentication settings. For a separate OpenAI-compatible service, use the `MY_SERVER` block in [`.env.example`](../.env.example). For your own client, pass `llm_invoker` to `ProCUT.run`. It receives a rendered prompt and returns a string. Model-based splitting, attribution and judging can still issue separate requests.

Keep credentials in environment variables, a secret manager or the ignored `.env` file. The hidden prompt stores your key in the running kernel's environment. Restart the kernel to clear a key entered at the prompt. Review saved outputs before sharing notebooks. Model judges can see reference answers.
