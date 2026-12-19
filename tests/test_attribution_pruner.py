# project imports
from procut.models import (
    PromptAttributionEstimationOutput,
    PromptMaskScorerFactoryColumnMaskValue,
    PromptTemplateBundle,
)
from procut.prompt_pruner.attribution_pruner import (
    AttributionPruner,
    AttributionPrunerConfig,
)


def test_fi_prune_optimizer_run(
    test_prompt_template_bundle: PromptTemplateBundle,
):
    config = AttributionPrunerConfig(remove_ratio=0.5, remove_top_k=3, method="top_k", hard_remove_threshold=0.0)
    optimizer = AttributionPruner(config=config)

    feature_importance_output: PromptAttributionEstimationOutput = PromptAttributionEstimationOutput(
        prompt_template_units=test_prompt_template_bundle.units,
        prompt_template_unit_importances=[0.0, 0.1, 0.2, 0.3, 0.4],
        prompt_template_units_all=test_prompt_template_bundle.units,
        prompt_template_units_column_masks=[PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION] * 5,
    )

    res = optimizer.prune(feature_importance_output=feature_importance_output)

    assert res[0].prompt_template_units_column_masks == [
        PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
        PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
        PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
    ]

    assert res[1] == PromptTemplateBundle(
        units=test_prompt_template_bundle.units[3:],
    )


def test_fi_prune_optimizer_run_v2(
    test_prompt_template_bundle: PromptTemplateBundle,
):
    config = AttributionPrunerConfig(remove_ratio=0.5, remove_top_k=0, method="top_k", hard_remove_threshold=0.0)
    optimizer = AttributionPruner(config=config)

    feature_importance_output: PromptAttributionEstimationOutput = PromptAttributionEstimationOutput(
        prompt_template_units=test_prompt_template_bundle.units,
        prompt_template_unit_importances=[0.0, 0.1, 0.2, 0.3, 0.4],
        prompt_template_units_all=test_prompt_template_bundle.units,
        prompt_template_units_column_masks=[PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION] * 5,
    )

    res = optimizer.prune(feature_importance_output=feature_importance_output)

    assert res[0].prompt_template_units_column_masks == [
        PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
    ]


def test_fi_prune_optimizer_run_v3(
    test_prompt_template_bundle: PromptTemplateBundle,
):
    config = AttributionPrunerConfig(
        remove_ratio=0.5, remove_top_k=0, method="top_k", hard_remove_threshold=0.0, hard_remove_threshold_include=False
    )
    optimizer = AttributionPruner(config=config)

    feature_importance_output: PromptAttributionEstimationOutput = PromptAttributionEstimationOutput(
        prompt_template_units=test_prompt_template_bundle.units,
        prompt_template_unit_importances=[0.0, 0.1, 0.2, 0.3, 0.4],
        prompt_template_units_all=test_prompt_template_bundle.units,
        prompt_template_units_column_masks=[PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION] * 5,
    )

    res = optimizer.prune(feature_importance_output=feature_importance_output)

    assert res[0].prompt_template_units_column_masks == [
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
    ]


def test_fi_prune_optimizer_run_v4(
    test_prompt_template_bundle: PromptTemplateBundle,
):
    config = AttributionPrunerConfig(remove_ratio=0.5, remove_top_k=2, method="top_k", hard_remove_threshold=-0.1)
    optimizer = AttributionPruner(config=config)

    feature_importance_output: PromptAttributionEstimationOutput = PromptAttributionEstimationOutput(
        prompt_template_units=test_prompt_template_bundle.units,
        prompt_template_unit_importances=[0.0, 0.1, 0.2, 0.3, 0.4],
        prompt_template_units_all=test_prompt_template_bundle.units,
        prompt_template_units_column_masks=[PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION] * 5,
    )

    res = optimizer.prune(feature_importance_output=feature_importance_output)

    assert res[0].prompt_template_units_column_masks == [
        PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
        PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
    ]


def test_fi_prune_optimizer_run_v5(
    test_prompt_template_bundle: PromptTemplateBundle,
):
    config = AttributionPrunerConfig(remove_ratio=0.5, remove_top_k=2, method="top_k", hard_remove_threshold=-0.1)
    optimizer = AttributionPruner(config=config)

    feature_importance_output: PromptAttributionEstimationOutput = PromptAttributionEstimationOutput(
        prompt_template_units=test_prompt_template_bundle.units[1:4],
        prompt_template_unit_importances=[0.1, 0.2, 0.3],
        prompt_template_units_all=test_prompt_template_bundle.units[:4],
        prompt_template_units_column_masks=[
            PromptMaskScorerFactoryColumnMaskValue.USE,
            PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
            PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
            PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        ],
    )

    res = optimizer.prune(feature_importance_output=feature_importance_output)

    assert res[0].prompt_template_units_column_masks == [
        PromptMaskScorerFactoryColumnMaskValue.USE,
        PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
        PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
    ]


def test_fi_prune_optimizer_run_v6(
    test_prompt_template_bundle: PromptTemplateBundle,
):
    config = AttributionPrunerConfig(remove_ratio=0.5, remove_top_k=1, method="top_k", hard_remove_threshold=-0.1)
    optimizer = AttributionPruner(config=config)

    feature_importance_output: PromptAttributionEstimationOutput = PromptAttributionEstimationOutput(
        prompt_template_units=test_prompt_template_bundle.units[1:3],
        prompt_template_unit_importances=[0.2, 0.3],
        prompt_template_units_all=test_prompt_template_bundle.units[:4],
        prompt_template_units_column_masks=[
            PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
            PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
            PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
            PromptMaskScorerFactoryColumnMaskValue.USE,
        ],
    )

    res = optimizer.prune(feature_importance_output=feature_importance_output)

    assert res[0].prompt_template_units_column_masks == [
        PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
        PromptMaskScorerFactoryColumnMaskValue.NOT_USE,
        PromptMaskScorerFactoryColumnMaskValue.CALCULATE_CONTRIBUTION,
        PromptMaskScorerFactoryColumnMaskValue.USE,
    ]
