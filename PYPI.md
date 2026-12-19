# ProCut

Official implementation of [ProCut: LLM Prompt Compression via Attribution Estimation](https://aclanthology.org/2025.emnlp-industry.20/) (EMNLP 2025 Industry Track).

ProCut scores the contribution of individual prompt segments on examples you choose. Remove low-scoring segments, then evaluate the shorter template on held-out data.

## Run a demo

Use Python 3.12 or newer. Install once, then choose either command.

```sh
python -m pip install "procut[notebook]"
```

| Command | What opens |
| --- | --- |
| `procut demo` | Try a recorded model split and five question–answer pairs, then switch to a live model for custom prompts. |
| `procut demo-gsm8k` | Run the offline replay tutorial with leave-one-out and SHAP. No API key or model download is needed. |

Both demos start in replay mode. For live requests, select `MODEL = "env"` and set `PROCUT_MODEL` and the provider’s key in `.env` in the directory where you run the command, or select a model in the first cell. OpenAI, Ollama and vLLM work with the notebook install. For Anthropic or Gemini install `python -m pip install "procut[notebook,llm]"`. Live requests may incur charges.

Both commands create a fresh editable folder and start JupyterLab. Add `--no-launch` to copy the files only.

For the Python API alone, install `python -m pip install procut`. Add `procut[attribution]` for SHAP and LASSO or `procut[llm]` for additional providers.

[Source and examples](https://github.com/zhentao-xu/ProCut) · [Model setup](https://github.com/zhentao-xu/ProCut/blob/main/docs/providers.md) · [Benchmarks](https://github.com/zhentao-xu/ProCut/blob/main/docs/benchmarks.md)
