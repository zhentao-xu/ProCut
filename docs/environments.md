# Running ProCut in other environments

The [quickstart](../README.md#quickstart) uses Python 3.12. [GitHub Actions](https://github.com/zhentao-xu/ProCut/actions/workflows/compatibility.yml) tests fresh installs on Linux, macOS and Windows with Python 3.12 and 3.13. Python 3.14 jobs are experimental and do not block a green badge. Check the individual jobs before choosing a runtime.

## Windows PowerShell

Choose one installation method. These commands use the virtual environment directly, so PowerShell activation is optional.

**Install with pip**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade "procut[notebook]>=0.3.3"
```

**Install from source**

```powershell
git clone https://github.com/zhentao-xu/ProCut.git
cd ProCut
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[notebook]"
```

**Launch a demo** with `.venv\Scripts\procut.exe demo` or `.venv\Scripts\procut.exe demo-gsm8k`. Leave `MODEL = "replay"` selected and run all cells. HumanEval and MBPP code execution requires an [isolated Unix environment](benchmarks.md#running-code-benchmarks).

## Reproduce the locked environment

With [uv](https://docs.astral.sh/uv/) installed, run these commands from the checkout. The lockfile fixes dependency versions for the selected Python and platform.

```sh
uv sync --locked --python 3.12 --extra notebook
uv run --locked --extra notebook python scripts/check_notebook.py
uv run --locked --extra notebook jupyter lab --notebook-dir=. examples/example_gsm8k.ipynb
```

## Docker

Build from a clean checkout. The image includes the tutorial and its data. It starts JupyterLab as an unprivileged user.

```sh
docker build -t procut .
docker run --rm --network none procut python scripts/check_notebook.py
docker run --rm -p 127.0.0.1:8888:8888 procut
```

Open the localhost link printed by Jupyter and keep its token private. Download any edits before stopping the container. The container is disposable and intended for the replay tutorial.

## Google Colab

[Open the ProCut demo in Colab](https://colab.research.google.com/github/zhentao-xu/ProCut/blob/main/examples/example.ipynb). Choose a Python 3.12 CPU runtime, leave `MODEL = "replay"` selected and choose **Runtime → Run all**. The first run installs missing dependencies. No GPU, API key or repository upload is needed. If Colab requests a restart, restart the session and run all cells again.

For the separate math benchmark walkthrough, [open the GSM8K notebook](https://github.com/zhentao-xu/ProCut/blob/main/examples/example_gsm8k.ipynb).

## What CI verifies

Each matrix job installs just the notebook extra and runs both methods in fresh kernels before adding test dependencies. It checks progress totals, both plots, compression and exact match. Provider tests use mocks. No credentials or paid inference are required. A separate job checks tracked files for common key patterns and broken local documentation paths, then runs the locked Docker demo without external networking. The credential check is a limited safeguard. Review changes before publishing.
