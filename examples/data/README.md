# Tutorial data

[`gsm8k_five.json`](gsm8k_five.json) contains rows 0–4 from the [GSM8K main training split](https://huggingface.co/datasets/openai/gsm8k/viewer/main/train). Each row retains the question and the final answer following `####`. Worked solutions are omitted. The two demonstrations in the notebook were written separately. See the [upstream repository](https://github.com/openai/grade-school-math) and [MIT notice](GSM8K-LICENSE).

[`gsm8k_replay.json`](gsm8k_replay.json) stores 40 local model predictions, covering all eight subsets of three optional prompt segments for five questions. Each key is the SHA-256 digest of the rendered prompt after trimming outer whitespace and collapsing runs of blank lines. The prediction is the parsed integer as a string, or an empty string if no integer was parsed. No scores are stored. Model settings appear at the top of the file.

To regenerate the recording, make `qwen2.5:3b` available through a local Ollama server, run the notebook through the dataset cell, and run the following in a temporary cell. This makes 40 model requests and overwrites the recording. Outputs can vary with the model build, runtime and hardware even with a fixed seed.

```python
from gsm8k_demo import record

record(segments, masks, rows, constants)
```

Restart the kernel and run all cells in replay mode to inspect the new results. Keep private data and model outputs out of shared recordings.
