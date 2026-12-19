"""Run the real benchmark classes against in-memory dataset and model fixtures."""

import signal

import datasets
import pytest

from procut import LMConfig, PromptTemplate
from procut import benchmark as b
from procut.dataset import CustomizedQADataset, HotpotQADataset
from procut.evaluator import CorrectnessEvaluationResult


@pytest.fixture(autouse=True)
def small_datasets(monkeypatch, tmp_path):
    def load(path, *args, **kwargs):
        row = {
            "gsm8k": {"question": "2+2?", "answer": "Sum. #### 4"},
            "squad": {"context": "Alps", "question": "Where?", "answers": {"text": ["Alps"]}},
            "mmlu": {"question": "2+2?", "choices": ["4", "5", "6", "7"], "answer": 0},
            "bbh": {"input": "2+2?", "target": "4"},
            "MATH-lighteval": {"problem": "2+2?", "solution": "4", "level": "Level 1"},
            "openai_humaneval": {
                "prompt": "def plus_one(x):",
                "canonical_solution": "return x+1",
                "entry_point": "plus_one",
                "test": "def check(fn):\n    assert fn(1)==2",
            },
            "mbpp": {
                "text": "Write plus_one",
                "code": "def plus_one(x): return x+1",
                "test_list": ["assert plus_one(1)==2"],
                "test_setup_code": "",
                "challenge_test_list": [],
            },
            "hotpot_qa": {
                "question": "Where?",
                "answer": "Alps",
                "context": "Alps",
                "supporting_facts": [],
                "level": "easy",
                "type": "bridge",
            },
        }[path.split("/")[-1]]
        data = datasets.Dataset.from_list([row] * 4)
        return data if "split" in kwargs else {"train": data, "test": data}

    monkeypatch.setattr(datasets, "load_dataset", load)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


@pytest.mark.parametrize(
    "cls,cfg,output,template",
    [
        (b.GSM8KBenchmark, b.GSM8KBenchmarkConfig(split="train", question_ids=[0]), "#### 4", "{question}"),
        (
            b.SQuADBenchmark,
            b.SQuADBenchmarkConfig(split="validation", question_ids=[0]),
            "Alps",
            "{context} {question}",
        ),
        (b.MMLUBenchmark, b.MMLUBenchmarkConfig(subset="anatomy", question_ids=[0]), "A", "{question}"),
        (
            b.BigBenchBenchmark,
            b.BigBenchBenchmarkConfig(task="date_understanding", question_ids=[0]),
            "4",
            "{question}",
        ),
        (b.MATHBenchmark, b.MATHBenchmarkConfig(task="algebra", split="test", question_ids=[0]), "4", "{question}"),
    ],
)
def test_qa(cls, cfg, output, template, monkeypatch):
    benchmark = cls(cfg)
    benchmark.llm_invoker = lambda prompt: output
    if cls == b.MATHBenchmark:
        monkeypatch.setattr(
            benchmark.evaluator, "evaluate", lambda **kwargs: CorrectnessEvaluationResult(is_correct=True)
        )
    result = benchmark.benchmark(PromptTemplate(template=template))
    assert result.true_north_score == 1
    assert result.llm_statistics.metric_num_llm_invocations == 1
    assert len(benchmark.dataset[:1]) == 1


def test_custom_judge_and_extra_fields(monkeypatch):
    data = CustomizedQADataset(["a", "b"], ["c", "d"], {})
    lm = LMConfig(lm_id="test/custom")
    benchmark = b.CustomizedQABenchmark(
        b.CustomizedQABenchmarkConfig(split="train", question_ids=[0], lm_config_for_evaluator=lm), data
    )
    benchmark.llm_invoker = lambda prompt: "c"

    def judge(**kwargs):
        assert kwargs["lm_id"] == "test/custom"
        return {"is_correct": True}

    monkeypatch.setattr("procut.evaluator.llm_as_judge_evaluator.invoke_llm", judge)
    assert benchmark.benchmark(PromptTemplate(template="{question}")).accuracy == 1
    assert HotpotQADataset().get_additional_info_for_question(0, ["level"]) == {"level": "easy"}


@pytest.mark.parametrize(
    "cls,cfg",
    [(b.HumanEvalCodeBenchmark, b.HumanEvalCodeBenchmarkConfig), (b.MBPPCodeBenchmark, b.MBPPCodeBenchmarkConfig)],
)
def test_code_benchmark_is_opt_in(cls, cfg, monkeypatch):
    benchmark = cls(cfg(split="test", question_ids=[0]))
    template = PromptTemplate(template="{initial_code}")
    with pytest.raises(PermissionError):
        benchmark.benchmark(template)
    # Use only this fixed, trusted program in the test.
    benchmark.config.allow_code_execution = True
    if not hasattr(signal, "SIGALRM"):
        with pytest.raises(RuntimeError, match="isolated Unix"):
            benchmark.benchmark(template)
        return
    monkeypatch.setattr(
        "procut.benchmark.abstract_code_benchmark.invoke_llm", lambda **kw: "def plus_one(x): return x+1"
    )
    assert benchmark.benchmark(template).accuracy == 1


def test_bigbench_split_preserves_order(monkeypatch):
    from procut.dataset import BigBenchDataset

    data = datasets.Dataset.from_list([{"input": str(i), "target": "t"} for i in range(20)])

    def loader(source, task, split):
        assert (source, task, split) == ("lukaemon/bbh", "date_understanding", "test")
        return data

    monkeypatch.setattr(datasets, "load_dataset", loader)
    splits = [BigBenchDataset("date_understanding", name) for name in ("train", "validation", "test")]
    assert [len(ds) for ds in splits] == [5, 1, 14]
    assert [ds.get_question(i) for ds in splits for i in range(len(ds))] == [str(i) for i in range(20)]


def test_small_custom_splits_cover_every_row():
    import pandas as pd

    from procut.dataset import DataframeQADataset

    questions = ["one", "two", "three"]
    df = pd.DataFrame({"question": questions})
    observed, tabular = [], []
    for split in ("train", "test"):
        qa = CustomizedQADataset(questions, questions, {"id": questions}, split=split)
        frame = DataframeQADataset(df, input_col_names=["question"], split=split)
        observed.extend(qa.questions)
        tabular.extend(frame.get_question(i) for i in range(len(frame)))
    assert observed == tabular == questions
    with pytest.raises(ValueError, match="same length"):
        CustomizedQADataset(questions, ["one"], {})
    with pytest.raises(ValueError, match="sum to one"):
        DataframeQADataset(df, split_ratio=[1.1, -0.1])
