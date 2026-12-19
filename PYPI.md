# ProCut

Official implementation of [ProCut: LLM Prompt Compression via Attribution Estimation](https://aclanthology.org/2025.emnlp-industry.20/) (EMNLP 2025 Industry Track).

ProCut scores the contribution of individual prompt segments on examples you choose. Remove low-scoring segments, then evaluate the shorter template on held-out data.

## Run the five-question demo

Use Python 3.12 or newer in a virtual environment.

```sh
python -m pip install "procut[notebook]"
procut demo
```

Choose **Run All Cells** in JupyterLab. The default replay uses bundled Qwen predictions and requires no API key or model download. Switch from leave-one-out to SHAP in step 3. Each launch creates a new editable folder in your current directory. Use `procut demo --no-launch` to copy the files without starting JupyterLab.

For the Python API alone, install `python -m pip install procut`. Add `procut[attribution]` for SHAP and LASSO or `procut[llm]` for additional providers.

[Source and examples](https://github.com/zhentao-xu/ProCut) · [Model setup](https://github.com/zhentao-xu/ProCut/blob/main/docs/providers.md) · [Benchmarks](https://github.com/zhentao-xu/ProCut/blob/main/docs/benchmarks.md)
