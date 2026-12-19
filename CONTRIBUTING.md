# Contributing to ProCut

A useful contribution can be a small failing example, a clearer model setup, a benchmark adapter or a new attribution method. For a larger change, describe the intended behavior and how you will measure it in an [issue](https://github.com/zhentao-xu/ProCut/issues).

## Set up a development environment

Clone the repository and create a Python 3.12 environment as shown in the [quickstart](README.md#quickstart). From the repository root, install the development dependencies and run the checks.

```sh
python -m pip install -e '.[notebook,benchmarks,attribution,llm,semantic,test]'
python -m pytest -q
ruff check .
ruff format --check .
ty check
codespell src tests examples README.md
```

The suite uses local fixtures and mocked API responses. It runs the tutorial with network connections blocked. The execution tests use fixed, trusted programs. No hosted API key is required.

## Prepare a change

- Keep reusable logic in [`src/procut`](src/procut) and examples in [`examples`](examples). The notebook should demonstrate library calls.
- Add a focused regression test. [Pipeline tests](tests/test_pipeline.py) use deterministic scoring functions. [Provider tests](tests/test_providers.py) mock the transport. [Benchmark tests](tests/test_benchmarks.py) build in-memory datasets.
- For a new estimator, document the score scale, expected model-call count and appropriate pruning rule. For a new benchmark, describe the required placeholders, splits, metric and upstream license.
- Run the [offline tutorial](examples/example_gsm8k.ipynb) after changing an interface it uses. If you share plots, generate them from the public replay and inspect every saved cell.
- Remove credentials, private prompts, user data and machine-specific paths from fixes, screenshots and logs. Use synthetic examples when reporting a problem.

In a pull request, explain the user-visible change and list the checks you ran. Include a before-and-after example if a scoring or pruning result changes.
