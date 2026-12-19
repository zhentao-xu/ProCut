# Compress a prompt in Python

Install ProCut with `python -m pip install --upgrade procut` and [configure a model](providers.md). Run the example from the directory containing your `.env` file, or export `PROCUT_MODEL` and your provider credentials.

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

`full` contains every measured segment and its score. `retained` contains the original scores of the surviving segments. The last line renders a new prompt locally. To measure the effect of removing several instructions together, [evaluate the compressed template again](benchmarks.md#evaluate-a-template).

For your own data, change the rows and match each input column to a placeholder. Use `data_input_col_names` and `data_golden_col_names` for custom column names. Keep reference answers separate from inputs. Pass shared demonstrations through `constant_prompt_placeholder_value`.
