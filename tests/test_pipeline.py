"""Offline tests for the public pipeline and its extension points."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from procut import ProCUT, PromptAttributionEstimationOutput, PromptTemplateBundle
from procut import PromptMaskScorerFactoryColumnMaskValue as Mask
from procut.attribution_estimation import AttributionEstimationFactory, BruteForceFeatureCompression
from procut.benchmark import CustomizedFunctionBenchmark, CustomizedFunctionBenchmarkConfig
from procut.prompt_mask_scorer import ComparisonBasedPromptMaskScorerFactory, PromptMaskScorerFactory
from procut.prompt_pruner import AttributionPruner, AttributionPrunerConfig
from procut.prompt_split import PromptSplitterFactory

MEASURE = Mask.CALCULATE_CONTRIBUTION


def test_dataframe_pipeline_keeps_input_and_does_not_leak_label(tmp_path):
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        return "correct" if "helpful" in prompt else "wrong"

    compressed, full, retained = ProCUT(verbose="silent", log_level="ERROR").run(
        "helpful<SPLIT>extra<SPLIT>{city} in {country}",
        prompt_splitter_name="labeled",
        column_mask=[MEASURE, MEASURE, Mask.USE],
        data=pd.DataFrame([{"city": "Bern", "country": "Switzerland", "answer": "correct"}]),
        data_input_col_names=["city", "country"],
        llm_invoker=answer,
        evaluation_method_name="exact_match",
        attribution_estimation_method="loo",
        pruner_hard_remove_threshold=0.0,
    )
    assert all("Bern in Switzerland" in p and "correct" not in p for p in prompts)
    assert len(prompts) == 3
    assert full.prompt_template_unit_importances == [1.0, 0.0]
    assert retained.prompt_template_unit_importances == [1.0]
    assert compressed.compile().template == "helpful\n\n{city} in {country}"
    path = str(tmp_path / "scores.json")
    full.save(path)
    assert PromptAttributionEstimationOutput.load(path) == full


@pytest.mark.parametrize("method", ["loo", "greedy_forward", "lasso", "shap", "random"])
def test_estimators(method):
    estimator = AttributionEstimationFactory.get_attribution_method(method)
    scores = estimator.run(lambda x: x @ np.array([0.8, 0.2, 0.0]), 3)
    assert isinstance(scores, list) and len(scores) == 3
    if method != "random":
        assert scores[0] > scores[1] > scores[2]
    if method in {"loo", "shap"}:
        assert scores == pytest.approx([0.8, 0.2, 0.0])


def test_exhaustive_baseline():
    result = BruteForceFeatureCompression().run(lambda x: x @ np.array([0.3, 0.7]), 2)
    assert result.map_mask_size_to_mask == {1: [0, 1], 2: [1, 1]}


@pytest.mark.parametrize(
    "method,text", [("labeled", "One<SPLIT>Two"), ("paragraph", "One\n\nTwo"), ("sentence", "One. Two.")]
)
def test_splitter_factory(method, text):
    splitter = PromptSplitterFactory.get_prompt_splitter(method)
    assert len(splitter.split(text)) == 2


def test_comparison_background_and_invalid_mask():
    bundle = PromptTemplateBundle.from_any(["a", "b", "fixed"])
    background = PromptTemplateBundle.from_any(["alternative", "other", "unused"])
    bench = CustomizedFunctionBenchmark(
        CustomizedFunctionBenchmarkConfig(),
        lambda x: float(isinstance(x, PromptTemplateBundle) and x[0].template == "alternative"),
    )
    scorer = ComparisonBasedPromptMaskScorerFactory(bundle, background, bench, [MEASURE, Mask.NOT_USE, Mask.USE]).build(
        show_progress=False
    )
    assert scorer(np.array([[0], [1]])).tolist() == [1.0, 0.0]
    with pytest.raises(ValueError):
        scorer(np.array([1]))
    with pytest.raises(ValueError):
        scorer(np.array([[2]]))
    with pytest.raises(ValueError):
        PromptMaskScorerFactory(bundle, bench, [MEASURE])


def test_duplicate_units_and_fixed_positions():
    bundle = PromptTemplateBundle.from_any(["x", "x", "x"])
    full = PromptAttributionEstimationOutput(
        prompt_template_units=bundle.units[1:],
        prompt_template_units_all=bundle.units,
        prompt_template_units_column_masks=[Mask.USE, MEASURE, MEASURE],
        prompt_template_unit_importances=[-0.1, 0.3],
    )
    output, result = AttributionPruner(AttributionPrunerConfig(remove_top_k=1)).prune(full)
    assert output.prompt_template_units_column_masks == [Mask.USE, Mask.NOT_USE, MEASURE]
    assert len(result) == 2
    assert full.prompt_template_units_column_masks == [Mask.USE, MEASURE, MEASURE]


def test_llm_mask_and_rank(monkeypatch):
    responses = iter([{"masks": [[1, 0], [0, 1]]}, {"ranking": [1, 0]}])
    monkeypatch.setattr(
        "procut.attribution_estimation.llm_mask_and_rank_attribution.invoke_llm", lambda **kw: next(responses)
    )
    _, full, _ = ProCUT(verbose="silent").run(
        "role<SPLIT>rule<SPLIT>{question}",
        prompt_splitter_name="labeled",
        column_mask=[MEASURE, MEASURE, Mask.USE],
        data=pd.DataFrame([{"question": "2+2", "answer": "4"}]),
        evaluation_method_name="exact_match",
        llm_invoker=lambda p: "4",
        attribution_estimation_method="llm_mask_and_rank",
        num_mask=2,
    )
    assert full.prompt_template_unit_importances == [-1, 0]


def test_zero_contributions_and_failed_model(monkeypatch):
    data = pd.DataFrame([{"question": "q", "answer": "a"}])
    options: dict[str, Any] = dict(
        prompt_splitter_name="labeled",
        data=data,
        evaluation_method_name="exact_match",
        attribution_estimation_method="vanilla_llm",
    )
    target = "procut.attribution_estimation.vanilla_llm_attribution.invoke_llm"
    monkeypatch.setattr(
        target,
        lambda **kw: {
            "contributions": [{"prompt_template_component": "q", "contribution": 0.0, "rationale": "neutral"}]
        },
    )
    _, full, _ = ProCUT(verbose="silent").run("{question}", **options)
    assert full.prompt_template_unit_importances == [0.0]
    monkeypatch.setattr(target, lambda **kw: {})
    with pytest.raises(RuntimeError, match="valid contributions"):
        ProCUT(verbose="silent").run("{question}", **options)


def test_llm_stages_share_model_unless_overridden(monkeypatch):
    from procut import LMConfig

    seen = []

    def split(**options):
        seen.append(options["lm_id"])
        return {"units": [{"template": "role"}, {"template": "{question}"}]}

    def judge(**options):
        seen.append(options["lm_id"])
        return {"is_correct": True}

    monkeypatch.setattr("procut.prompt_split.llm_prompt_splitter.invoke_llm", split)
    monkeypatch.setattr("procut.evaluator.llm_as_judge_evaluator.invoke_llm", judge)
    for override in (None, LMConfig(lm_id="ollama/judge")):
        seen.clear()
        model = LMConfig(lm_id="vllm/org/instruct")
        ProCUT(verbose="silent").run(
            "role {question}",
            column_mask=[MEASURE, Mask.USE],
            data=pd.DataFrame([{"question": "2+2?", "answer": "4"}]),
            llm_invoker=lambda _: "4",
            llm_config_for_answering=model,
            llm_config_for_evaluator=override,
            attribution_estimation_method="loo",
        )
        assert seen == [model.lm_id, (override or model).lm_id, (override or model).lm_id]


def test_llm_pruner_order_and_validation(monkeypatch):
    from procut.prompt_pruner import LLMPruner, LLMPrunerConfig

    bundle = PromptTemplateBundle.from_any(["a", "b", "{question}"])
    pruner = LLMPruner(LLMPrunerConfig(kept_component_count=2))

    def response(**kwargs):
        return {"prompt_template_units": [{"template_template_index": i} for i in indices]}

    monkeypatch.setattr("procut.prompt_pruner.llm_pruner.invoke_llm", response)
    indices = [2, 0]
    assert pruner.prune(bundle).compile().template == "a\n\n{question}"
    for indices in ([0, 0], [0, -1], [1], [0, 3]):
        with pytest.raises(ValueError):
            pruner.prune(bundle)


def test_lasso_budget_and_single_feature():
    from procut.attribution_estimation import LASSOAttributionEstimationMethod

    def score(masks):
        assert masks.shape == (36, 32)
        assert len(np.unique(masks, axis=0)) == 36
        return masks[:, 0].astype(float)

    scores = LASSOAttributionEstimationMethod(num_samples=36).run(score, 32)
    assert scores[0] > 0.95
    assert LASSOAttributionEstimationMethod().run(lambda x: x[:, 0], 1)[0] > 0.99
    with pytest.raises(ValueError, match="at least"):
        LASSOAttributionEstimationMethod(num_samples=3).run(score, 3)


@pytest.mark.parametrize("method,total", [("shap", 40), ("loo", 20)])
def test_run_progress_counts_completed_answers(monkeypatch, method, total):
    from unittest.mock import MagicMock

    bar = MagicMock()
    monkeypatch.setattr("procut.procut.tqdm", bar)
    ProCUT(verbose="silent").run(
        "one<SPLIT>two<SPLIT>three<SPLIT>{question}",
        prompt_splitter_name="labeled",
        column_mask=[MEASURE] * 3 + [Mask.USE],
        data=pd.DataFrame({"question": list("abcde"), "answer": ["yes"] * 5}),
        llm_invoker=lambda prompt: "yes" if "one" in prompt else "no",
        evaluation_method_name="exact_match",
        attribution_estimation_method=method,
        show_progress=True,
    )
    bar.assert_called_once()
    assert bar.call_args.kwargs["total"] == total
    assert bar.return_value.__enter__.return_value.update.call_count == total
    bar.return_value.__exit__.assert_called_once()
