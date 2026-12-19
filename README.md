# ProCut: LLM Prompt Compression via Attribution Estimation

**Official implementation** · [**EMNLP 2025 Industry Track**](https://aclanthology.org/2025.emnlp-industry.20/)

Zhentao Xu, Fengyi Li, Albert C. Chen and Xiaofeng Wang

[**Paper PDF**](docs/ProCut.pdf) · [**Quickstart**](#quickstart) · [**Demo notebook**](examples/example.ipynb) · [**GSM8K notebook**](examples/example_gsm8k.ipynb) · [Model setup](docs/providers.md) · [Benchmarks](docs/benchmarks.md) · [BibTeX](#citation-and-license)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zhentao-xu/ProCut/blob/main/examples/example.ipynb)
[![Compatibility](https://github.com/zhentao-xu/ProCut/actions/workflows/compatibility.yml/badge.svg?branch=main)](https://github.com/zhentao-xu/ProCut/actions/workflows/compatibility.yml)

**Which parts of your prompt actually help?** ProCut measures how each instruction or example affects model accuracy, then removes low-scoring segments to produce a shorter, reusable prompt. No training is required.

[Open in Colab](https://colab.research.google.com/github/zhentao-xu/ProCut/blob/main/examples/example.ipynb) and choose **Runtime → Run all** on a Python 3.12 CPU runtime. The [demo notebook](examples/example.ipynb) uses SHAP to score three instructions and compares the original and compressed prompts on five questions. Replay runs without an API key.

For a second example, try five GSM8K questions in the [offline notebook](examples/example_gsm8k.ipynb). Compare leave-one-out and SHAP, inspect the shortened prompt, and check its accuracy without an API key.

![ProCut splits a math prompt, scores three optional segments and removes the reasoning cue. The question and answer format stay fixed. The template shrinks from 555 to 493 characters.](docs/procut.svg)

## Is ProCut right for you?

ProCut works best when you reuse a prompt across many inputs and have a way to score the answers. You pay the cost of evaluating prompt variants up front, then reuse the selected template.

| If you want to… | Start here |
| --- | --- |
| See which instructions and examples help a model | [Run the five-question demo](#quickstart) offline |
| Shorten a prompt in your application | [Use the Python API](#compress-your-own-prompt) with your model and development data |
| Compare attribution methods or evaluate a new task | [Choose a benchmark and estimator](docs/benchmarks.md) |
| Add a model, metric or compression method | [Explore the code](#how-the-repository-fits-together) and [contribution guide](CONTRIBUTING.md) |

## Quickstart

Use **Python 3.12 or 3.13**. Choose **one** installation method below, then [launch a demo](#launch-a-demo). Both demos run on a CPU without an API key after installation.

| Install with [pip](#option-a-install-with-pip) | Install [from source](#option-b-install-from-source) |
| --- | --- |
| Recommended for running the demos or using the Python API. | Choose this to edit the code or contribute. Requires Git. |

The commands below use macOS or Linux. See [Windows PowerShell](docs/environments.md#windows-powershell), [Google Colab](https://colab.research.google.com/github/zhentao-xu/ProCut/blob/main/examples/example.ipynb), [Docker](docs/environments.md#docker) or [locked dependencies](docs/environments.md#reproduce-the-locked-environment) for other setups.

### Option A. Install with pip

Start in a working directory of your choice. If you already have an active virtual environment, run just the last line.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade "procut[notebook]>=0.3.3"
```

For the Python API alone, use `python -m pip install procut`. [View on PyPI](https://pypi.org/project/procut/)

### Option B. Install from source

Clone the repository and install it in editable mode. Changes to the Python source take effect when you restart the kernel.

```sh
git clone https://github.com/zhentao-xu/ProCut.git
cd ProCut
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[notebook]"
```

### Launch a demo

Run **one** command in the same terminal.

| Command | What you’ll see |
| --- | --- |
| `procut demo` | [General tutorial](examples/example.ipynb) · Use SHAP to identify helpful and harmful instructions, then compare answers before and after compression. |
| `procut demo-gsm8k` | [GSM8K tutorial](examples/example_gsm8k.ipynb) · Build a math prompt and compare leave-one-out with SHAP on five examples. |

In JupyterLab, leave `MODEL = "replay"` selected and choose **Run → Run All Cells**. The progress bar counts scored answers. Replay can finish almost instantly.

Each launch creates a new editable folder. Add `--no-launch` to copy the files only.

<details>
<summary>Installation tips and troubleshooting</summary>

- **Using Python 3.13?** Replace `python3.12` with `python3.13`.
- **Command missing or wrong version?** Activate the environment where you installed ProCut. Run `python -m pip show procut` to check the version and location. Use 0.3.3 or later for the progress option.
- **pip only lists older versions?** Refresh the index with `python -m pip install --upgrade --no-cache-dir --index-url https://pypi.org/simple "procut[notebook]>=0.3.3"`.
- **Missing SHAP?** Repeat the notebook installation command for your chosen method and restart the kernel.
- **Editing the original notebook?** Run `jupyter lab --notebook-dir=. examples/example.ipynb` from the repository root to keep the documentation visible.

</details>

### What to look for in the GSM8K demo

The notebook builds a grade-school math prompt following [Table 6 of the paper](docs/ProCut.pdf). It keeps the question and answer format fixed, then removes each optional segment in turn. A positive **leave-one-out** score means accuracy fell when that segment was removed.

In the replay, removing *“Let's think step-by-step before generating the final answer”* improves exact match from **3/5 to 4/5**. The shorter prompt keeps the role and worked examples. The diagram counts characters with the examples filled in and `{question}` left as a placeholder.

These five GSM8K training questions illustrate the method. They also informed the pruning decision. **Test the final prompt on held-out examples** before relying on the result.

### Connect a live model

In the [notebook](examples/example_gsm8k.ipynb), leave the replay line in place and uncomment **one** model below it. Restart the kernel and run all cells. For a hosted model, enter the key when the hidden prompt appears. Keep real keys out of code cells.

```python
MODEL = "replay"
# MODEL = "openai/gpt-5.4-mini"
# MODEL = "anthropic/claude-haiku-4-5-20251001"
# MODEL = "gemini/gemini-3.6-flash"
# MODEL = "ollama/qwen2.5:3b"
# MODEL = "vllm/procut-demo"
# MODEL = "env"  # Read PROCUT_MODEL from .env
```

- [OpenAI](docs/providers.md#openai) works with the notebook install. For [Anthropic](docs/providers.md#anthropic) or [Gemini](docs/providers.md#google-gemini), install `python -m pip install "procut[notebook,llm]"` from PyPI or `python -m pip install -e ".[notebook,llm]"` from source.
- [Local Ollama](docs/providers.md#local-ollama) needs a running server and `ollama pull qwen2.5:3b`. For [vLLM](docs/providers.md#vllm), replace `procut-demo` with your server's model name.
- To reuse settings, copy [`.env.example`](.env.example) to `.env`, uncomment one provider block and fill in its key if required. Choose `MODEL = "env"` in the notebook.

The live GSM8K walkthrough makes **30 answer requests with leave-one-out** or **50 with SHAP**, including 10 for the before-and-after check. Hosted providers may charge for them. [Test the connection with one request](docs/providers.md#test-the-connection) first.

## Compress your own prompt

[**Open the general example**](examples/example.ipynb) · [Run in Colab](https://colab.research.google.com/github/zhentao-xu/ProCut/blob/main/examples/example.ipynb)

Choose your model, edit the template and five reference answers, and let the LLM split the instructions. The notebook shows each segment’s score and prints a reusable compressed prompt. Live requests may incur charges.

Install the core package with `python -m pip install -e .` if you skipped the notebook. [Configure your model](docs/providers.md) first. Run Python from the repository root so ProCut can read `PROCUT_MODEL` from your `.env` file.

The example below makes six model calls. `<SPLIT>` marks the boundaries between instructions. The first two segments are candidates for removal. `Mask.USE` protects the question and output rule.

```python
import os

import pandas as pd

from procut import LMConfig, ProCUT
from procut import PromptMaskScorerFactoryColumnMaskValue as Mask

data = pd.DataFrame(
    [
        {"question": "What is 6 times 7?", "answer": "42"},
        {"question": "What is 100 minus 19?", "answer": "81"},
    ]
)

template = "<SPLIT>".join(
    [
        "You are a math tutor.",
        "Check your work.",
        "Question: {question}\nReply with the number alone.",
    ]
)

compressed, full, retained = ProCUT(verbose="silent").run(
    template,
    data=data,
    prompt_splitter_name="labeled",
    column_mask=[Mask.CALCULATE_CONTRIBUTION] * 2 + [Mask.USE],
    llm_config_for_answering=LMConfig(lm_id=os.environ["PROCUT_MODEL"], lm_args={}),
    evaluation_method_name="exact_match",
    attribution_estimation_method="loo",
    show_progress=True,
    pruner_hard_remove_threshold=0.0,
)

for segment, score in full:
    print(f"{score:+.2f}  {segment.template}")

print(compressed.compile().format(question="What is 8 times 9?"))
```

`full` contains every measured segment and its score. `retained` contains the original scores of the surviving segments. The last line renders a new prompt locally. To measure the effect of removing several instructions together, [evaluate the compressed template again](docs/benchmarks.md#evaluate-a-template).

For your own data, change the rows and match each input column to a placeholder. Use `data_input_col_names` and `data_golden_col_names` for custom column names. Keep reference answers separate from inputs. Pass shared demonstrations through `constant_prompt_placeholder_value`.

## How the repository fits together

[`ProCUT.run`](src/procut/procut.py) connects the components below. The [notebook](examples/example_gsm8k.ipynb) calls them individually so you can inspect intermediate results or replace one step.

| Component | Responsibility |
| --- | --- |
| [Templates](src/procut/models.py) and [splitters](src/procut/prompt_split) | Represent a prompt and divide it into labeled, sentence, paragraph or model-selected segments. |
| [Mask scorers](src/procut/prompt_mask_scorer) | Build variants by keeping, removing or substituting segments. |
| [Datasets](src/procut/dataset), [benchmarks](src/procut/benchmark) and [evaluators](src/procut/evaluator) | Render examples, call the [model adapter](src/procut/utils/llm_utils.py) and score answers. |
| [Attribution estimators](src/procut/attribution_estimation) | Assign a score or rank to each measured segment using leave-one-out, SHAP, LASSO or other methods. |
| [Pruners](src/procut/prompt_pruner) | Apply a score threshold or removal budget and preserve the order of the remaining text. |

Built-in benchmarks include GSM8K, BIG-Bench Hard, MMLU, SQuAD, MATH, HumanEval and MBPP. You can also supply a DataFrame or an existing scoring function. **Generated code is untrusted.** HumanEval and MBPP execution is disabled by default. Read the [isolation requirements](docs/benchmarks.md#running-code-benchmarks) before enabling it.

## Contributing

Bug reports, documentation improvements and new benchmark adapters are welcome. The [contribution guide](CONTRIBUTING.md) covers installation, [offline tests](tests) and how to submit a focused change. For a bug report, include a minimal example with synthetic data and the behavior you expected.

## Citation and license

If you use ProCut in your research, please cite the [EMNLP 2025 paper](https://aclanthology.org/2025.emnlp-industry.20/). GitHub's **Cite this repository** option uses [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{xu-etal-2025-procut,
  title     = {{ProCut}: {LLM} Prompt Compression via Attribution Estimation},
  author    = {Xu, Zhentao and Li, Fengyi and Chen, Albert C. and Wang, Xiaofeng},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing: Industry Track},
  year      = {2025},
  pages     = {285--309},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2025.emnlp-industry.20},
  url       = {https://aclanthology.org/2025.emnlp-industry.20/}
}
```

- **Code** is available under the [MIT License](LICENSE).
- **[Paper](docs/ProCut.pdf)** © 2025 Association for Computational Linguistics. This is an unmodified copy of the [published PDF](https://aclanthology.org/2025.emnlp-industry.20.pdf), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in accordance with [ACL's copyright policy](https://aclanthology.org/faq/copyright/).
- **GSM8K** has its own [upstream MIT notice](examples/data/GSM8K-LICENSE). External models and datasets retain their respective terms.
