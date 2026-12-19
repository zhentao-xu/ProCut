# Running ProCut in other environments

The [quickstart](../README.md#quickstart) uses Python 3.12. [GitHub Actions](https://github.com/zhentao-xu/ProCut/actions/workflows/compatibility.yml) tests fresh installs on Linux, macOS and Windows with Python 3.12 and 3.13. Python 3.14 jobs are experimental and do not block a green badge. Check the individual jobs before choosing a runtime.

## Windows PowerShell

Use a short checkout path. These commands call the environment directly, so PowerShell activation is optional.

```powershell
git clone https://github.com/zhentao-xu/ProCut.git
cd ProCut
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[notebook]"
.venv\Scripts\jupyter.exe lab --notebook-dir=. examples/example_gsm8k.ipynb
```

Leave `MODEL = "replay"` selected and run all cells. In step 3, set `METHOD = "shap"` and rerun from that cell to compare. HumanEval and MBPP code execution requires an [isolated Unix environment](benchmarks.md#running-code-benchmarks).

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

[Open the GSM8K tutorial in Colab](https://colab.research.google.com/github/zhentao-xu/ProCut/blob/main/examples/example_gsm8k.ipynb). Choose a Python 3.12 CPU runtime, leave `MODEL = "replay"` selected and choose **Runtime → Run all**. The setup cell downloads the public repository and installs the demo dependencies. No GPU or model key is needed. If Colab asks for a restart, restart the session and run all cells again.

**Private repositories** require GitHub access to open the notebook. The runtime cannot use your browser’s GitHub login to download the other files. Download **Code → Download ZIP** from GitHub and upload `ProCut-main.zip` in Colab’s Files panel before running. If the direct link cannot open the private notebook, extract the ZIP locally and use **File → Upload notebook** with `examples/example_gsm8k.ipynb`. Only upload code you are authorized to share with Colab.

## What CI verifies

Each matrix job installs just the notebook extra and runs both methods in fresh kernels before adding test dependencies. It checks progress totals, both plots, compression and exact match. Provider tests use mocks. No credentials or paid inference are required. A separate job checks tracked files for common key patterns and broken local documentation paths, then runs the locked Docker demo without external networking. The credential check is a limited safeguard. Review changes before publishing.
