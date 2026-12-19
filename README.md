# ProCut: LLM Prompt Compression via Attribution Estimation

**Official implementation** · EMNLP 2025 Industry Track

Zhentao Xu, Fengyi Li, Albert C. Chen and Xiaofeng Wang

[**Original paper**](docs/ProCut.pdf) · [ACL Anthology](https://aclanthology.org/2025.emnlp-industry.20/) · [PyPI](https://pypi.org/project/procut/) · [BibTeX](#citation-and-license)

ProCut measures how each instruction or example affects accuracy, then removes low-scoring parts to give you a shorter, reusable prompt.

![ProCut splits a math prompt, scores three optional segments and removes the reasoning cue. The question and answer format stay fixed. The template shrinks from 555 to 493 characters.](docs/procut.svg)

## Quickstart

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zhentao-xu/ProCut/blob/main/examples/example.ipynb)

Try the [demo notebook](examples/example.ipynb) in Colab, or install locally with **Python 3.12+**. Both demos start in replay mode. No API key or GPU is required.

### Install with pip

```sh
python -m pip install --upgrade "procut[notebook]>=0.3.3"  # Includes both demos
```

For the Python API alone, run `python -m pip install procut`.

### Install from source

```sh
git clone https://github.com/zhentao-xu/ProCut.git
cd ProCut
python -m pip install -e ".[notebook]"  # Editable install
```

### Run a demo

```sh
procut demo         # Score instructions with SHAP and compress a prompt
procut demo-gsm8k   # Compare SHAP and leave-one-out on five math questions
```

Choose one command, then select **Run → Run All Cells** in JupyterLab. [Windows, Docker and environment setup](docs/environments.md)

## Compress your own prompt

Choose a [live model](docs/providers.md) in the first notebook cell. Replace the prompt and reference answers, then run all cells. Check the shorter prompt on held-out examples before using it.

[Python API](docs/python-api.md) · [Benchmarks](docs/benchmarks.md) · [Contributing](CONTRIBUTING.md)

## Citation and license

<details>
<summary>Cite the original EMNLP 2025 paper</summary>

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

</details>

[Code · MIT](LICENSE) · [Paper · CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) © 2025 Association for Computational Linguistics · [GSM8K license](examples/data/GSM8K-LICENSE)
