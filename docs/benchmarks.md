# Benchmarks and attribution methods

[Return to the README](../README.md) · [Configure a model](providers.md) · [Browse the benchmarks](../src/procut/benchmark)

## Evaluate a template

Set `PROCUT_MODEL` using the [model guide](providers.md). Run the example from the root of the repository.

Install `python -m pip install -e '.[benchmarks]'` for public dataset loaders and text alignment. The first run downloads data from Hugging Face. Set `question_ids` explicitly and keep `parallelism` low until you know the server's limits. This example makes five live requests to the configured model.

```python
import os

from procut import LMConfig, PromptTemplate
from procut.benchmark import GSM8KBenchmark, GSM8KBenchmarkConfig

benchmark = GSM8KBenchmark(
    GSM8KBenchmarkConfig(
        split="test",
        question_ids=list(range(5)),
        parallelism=1,
        lm_config_for_answering=LMConfig(lm_id=os.environ["PROCUT_MODEL"], lm_args={}),
    )
)
result = benchmark.benchmark(
    PromptTemplate(template="Solve this problem. End with #### followed by the number.\n{question}")
)
print(result.accuracy, result.correctness)
```

Each class in [`procut.benchmark`](../src/procut/benchmark) has a matching `...Config` class. Use distinct rows for development and evaluation.

| Class | Inputs and scoring |
| --- | --- |
| `GSM8KBenchmark` | `{question}` and numeric exact match. Use `train` for development and `test` for evaluation. The optional validation view draws from training data. |
| `BigBenchBenchmark` | `{question}` and exact match. Select a task such as `date_understanding`. ProCut partitions each BBH task in order, using 25%, 5% and the remainder. |
| `MMLUBenchmark` | `{question}` contains the choices. Set `subset`, e.g. `anatomy`. Ask for a single letter. |
| `SQuADBenchmark` | `{context}` and `{question}`. Use `train` or `validation`. The primary metric is token F1. |
| `MATHBenchmark` | `{question}` and a model judge. Set `task`, e.g. `algebra`, `split` and both model configurations. |
| `HumanEvalCodeBenchmark`, `MBPPCodeBenchmark` | `{initial_code}` and executable tests. Read the safety warning below. |
| `DataframeQABenchmark`, `CustomizedQABenchmark`, `CustomizedFunctionBenchmark` | Use tabular rows, a custom QA dataset or your own scalar scoring function. The [dataset package](../src/procut/dataset) also provides a HotpotQA loader. |

## Running code benchmarks

**Generated code is untrusted.** Code execution is disabled by default. HumanEval and MBPP require `allow_code_execution=True` on their benchmark configuration. The evaluator executes Python in the main thread on Unix and provides no security isolation. Enable it only inside a disposable, isolated environment with resource limits, no network, no credentials and no access to host files.

## Select an estimator and pruning rule

| Stage | Choices and behavior |
| --- | --- |
| Split | `labeled` uses `<SPLIT>`. Other choices are `sentence`, `paragraph` and `llm`. The separate `SemanticPromptSplitter` uses OpenAI embeddings and requires `.[semantic]`. |
| Mask | Supply one value per segment. `USE` keeps it fixed, `NOT_USE` excludes it and `CALCULATE_CONTRIBUTION` measures it. The comparison scorer can substitute a background segment instead of removing it. |
| Score | Choose `exact_match`, `text_alignment` or `llm_as_judge`. A benchmark exposes its main metric through `true_north_score`. |
| Attribute | `loo` measures the drop when one segment is omitted, divided by the full score when positive. Other estimators include `shap`, `lasso`, `greedy_forward`, `vanilla_llm` and `llm_mask_and_rank`. The package also includes a random baseline and exhaustive search. |
| Prune | `pruner_top_k=1` removes **one lowest-scoring** segment. For a fraction, set `pruner_method="ratio"` and `pruner_ratio`. A hard threshold also removes ties by default. `LLMPruner` is available separately. |

The high-level defaults use model splitting, LASSO and a model judge. Choose the options explicitly to control cost. The answering model is reused for the judge, model splitter and model-based estimators unless overridden. Use `llm_config_for_evaluator` for a separate judge. Direct benchmark classes accept their own model configurations.

For `m` measured segments and `n` questions, leave-one-out needs `(m + 1) × n` answers before any final evaluation. Exhaustive search and default LASSO can evaluate `2**m` masks. Start with a few segments. To limit LASSO calls, set `attribution_estimation_method_kwargs={"num_samples": 32}`. The sample must include the empty, full and single-segment masks.

The [notebook install](../README.md#quickstart) includes SHAP and LASSO. To try SHAP, set `METHOD = "shap"` in step 3 and rerun from there. For a Python project without Jupyter, install the estimators with `python -m pip install -e '.[attribution]'`.

![Leave-one-out attribution on the recorded GSM8K sample. The role scores +0.33, the reasoning cue −0.33 and worked examples +1.00.](attribution.png)

A score's meaning depends on the estimator. With leave-one-out, a positive value means removing the segment lowered the score. With greedy forward selection and model-based ranking, the highest rank is 0 and later ranks are negative. Use a count or ratio for these ranking methods. An inclusive threshold of zero would discard every measured segment.

## Evaluate fairly

1. Select segments on development rows. Keep essential inputs, safety instructions and output requirements fixed with `Mask.USE`.
2. Freeze the compressed template. Run the full and compressed versions on the same held-out questions with the same model, settings and evaluator.
3. Report the task score and actual token counts from the target tokenizer. The notebook counts characters as a portable illustration. Token savings depend on the model and the values inserted into the template.
4. Inspect cases where only one prompt succeeds. If decoding is stochastic, repeat the comparison across runs and report the variation.

## Connect an existing evaluation

If you already have an evaluation loop, wrap it with [`CustomizedFunctionBenchmark`](../src/procut/benchmark/customized_function_benchmark.py). Its function accepts a prompt template or bundle and returns one numeric score where higher is better. The mask scorer passes one variant at a time. Convert a bundle to a template with `.compile()` before rendering it.

For individual questions, subclass [`BaseQADataset`](../src/procut/dataset/abstract_qa_dataset.py) and implement `__len__`, `get_question`, `get_answer` and `get_additional_info_for_question`. The [GSM8K benchmark](../src/procut/benchmark/gsm8k_benchmark.py) shows how to combine a dataset, model and evaluator and expose an aggregate score.
