from __future__ import annotations

from contextlib import nullcontext
from textwrap import shorten
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
from langchain_core.prompts import PromptTemplate as LCPromptTemplate
from tqdm.auto import tqdm

from procut._logging import logger
from procut.attribution_estimation import AbstractAttributionEstimationMethod, AttributionEstimationFactory
from procut.benchmark import DataframeQABenchmark, DataframeQABenchmarkConfig, LLMStatistics
from procut.constants import GPT4_1MINI_LANGUAGE_MODEL_ID
from procut.dataset import DataframeQADataset
from procut.evaluator import EvaluatorFactory
from procut.models import (
    LMConfig,
    OAIMessage,
    PromptAttributionEstimationOutput,
    PromptMaskScorerFactoryColumnMaskValue,
    PromptTemplate,
    PromptTemplateBundle,
)
from procut.prompt_mask_scorer import ExistanceBasedPromptMaskScorerFactory, PromptMaskScorer
from procut.prompt_pruner import AttributionPruner, AttributionPrunerConfig
from procut.prompt_split import PromptSplitterFactory
from procut.utils.llm_utils import invoke_llm


class ProCUT:
    """
    Optimize prompts via attribution and pruning.

    Use `verbose` for console summaries and `log_level` for the package logger.
    Set `verbose="silent"` when working with private prompt text.
    """

    def __init__(self, log_level: str | int = "INFO", verbose: Literal["silent", "brief", "verbose"] = "brief"):
        self.log_level = log_level
        self.verbose = verbose

    def run(
        self,
        prompt_template: PromptTemplate | LCPromptTemplate | str,
        *,
        # splitting
        prompt_splitter_name: Literal["llm", "paragraph", "sentence", "labeled"] = "llm",
        prompt_splitter_kwargs: dict[str, Any] | None = None,
        # data
        data: pd.DataFrame | None = None,
        data_input_col_names: list[str] | None = None,
        data_golden_col_names: list[str] | str | None = None,
        data_sample_size: int | None = None,
        # constants / execution
        constant_prompt_placeholder_value: dict[str, Any] | None = None,
        parallelism: int = 1,
        show_progress: bool | None = None,
        llm_invoker: Callable[[str], str] | None = None,
        column_mask: list[PromptMaskScorerFactoryColumnMaskValue] | None = None,
        llm_config_for_evaluator: LMConfig | None = None,
        llm_config_for_answering: LMConfig = LMConfig(lm_id=GPT4_1MINI_LANGUAGE_MODEL_ID),
        # attribution
        attribution_estimation_method: Literal[
            "shap", "lasso", "loo", "greedy_forward", "vanilla_llm", "llm_mask_and_rank"
        ] = "lasso",
        attribution_estimation_method_kwargs: dict[str, Any] | None = None,
        # evaluation
        evaluation_method_name: Literal["llm_as_judge", "exact_match", "text_alignment"] = "llm_as_judge",
        evaluation_method_kwargs: dict[str, Any] | None = None,
        # pruning
        pruner_top_k: int = 0,
        pruner_ratio: float = 0.0,
        pruner_method: Literal["top_k", "ratio"] = "top_k",
        pruner_hard_remove_threshold: float | None = None,
        pruner_hard_remove_threshold_include: bool = True,
        pruner_kwargs: dict[str, Any] | None = None,
        # passthrough for estimator impls
        **kwargs: Any,
    ) -> tuple[PromptTemplateBundle, PromptAttributionEstimationOutput, PromptAttributionEstimationOutput]:
        """
        Run the ProCUT pipeline to optimize and compress a prompt template using
        attribution-based analysis and pruning.

        This method orchestrates the full ProCUT workflow:
        1. Loads and splits the input prompt template into units (e.g., sentences, paragraphs, or LLM-determined segments).
        2. Prepares and samples the dataset for evaluation.
        3. Estimates the attribution (importance) of each prompt unit with respect to the model's performance on the dataset.
        4. Evaluates prompt units using the specified evaluation method (e.g., LLM-as-judge, exact match).
        5. Prunes the prompt by removing or compressing less important units, according to the chosen pruning strategy.
        6. Returns both the attribution results and the compressed prompt bundle.

        Parameters
        ----------
        prompt_template : PromptTemplate | LCPromptTemplate | str
            The prompt template to optimize. Can be a string, a LangChain PromptTemplate,
            or a ProCUT PromptTemplate.
        prompt_splitter_name : {"llm", "paragraph", "sentence", "labeled"}, default="llm"
            The strategy for splitting the prompt into units for attribution.
        prompt_splitter_kwargs : dict, optional
            Additional arguments for the prompt splitter.
        data : pd.DataFrame, optional
            The dataset to use for evaluation. Each row should correspond to an example.
        data_input_col_names : list of str, optional
            Names of columns in `data` to use as input variables for the prompt.
        data_golden_col_names : str or list of str, optional
            Name of the column in `data` containing the reference (golden) answers.
        data_sample_size : int, optional
            If set, randomly sample up to this many rows from the dataset.
        constant_prompt_placeholder_value : dict, optional
            Constant values to fill in prompt template variables.
        show_progress : bool, optional
            True shows one bar for scored answers even in silent mode. False hides
            progress. Leave unset to preserve the usual verbosity settings.
        llm_invoker : callable, optional
            Receives a rendered prompt and returns an answer string.
        column_mask : list, optional
            One mask value per segment. Use USE to protect required input fields.
        parallelism : int, default=1
            Number of parallel workers to use for LLM calls.
        llm_config_for_evaluator : LMConfig, optional
            Judge model. Defaults to the answering model.
        llm_config_for_answering : LMConfig, default=LMConfig(lm_id=GPT4_1MINI_LANGUAGE_MODEL_ID)
            LLM configuration for generating answers.
        attribution_estimation_method : {"shap", "lasso", "loo", "greedy_forward", "vanilla_llm", "llm_mask_and_rank"}, default="lasso"
            The method to use for estimating the importance of each prompt unit.
        attribution_estimation_method_kwargs : dict, optional
            Additional arguments for the attribution estimator.
        evaluation_method_name : {"llm_as_judge", "exact_match", "text_alignment"}, default="llm_as_judge"
            The method to use for evaluating model outputs.
        evaluation_method_kwargs : dict, optional
            Additional arguments for the evaluation method.
        pruner_top_k : int, default=0
            Number of lowest-scoring measured units to remove.
        pruner_ratio : float, default=0.0
            Fraction of lowest-scoring measured units to remove with the ratio method.
        pruner_method : {"top_k", "ratio"}, default="top_k"
            The pruning strategy to use.
        pruner_hard_remove_threshold : float, optional
            If set, remove all prompt units with attribution below this threshold.
        pruner_hard_remove_threshold_include : bool, default=True
            Whether to include units exactly at the threshold.
        pruner_kwargs : dict, optional
            Additional arguments for the pruner.
        **kwargs : Any
            Additional arguments passed through to underlying estimator implementations.

        Returns
        -------
        tuple[PromptTemplateBundle, PromptAttributionEstimationOutput, PromptAttributionEstimationOutput]
            Compressed segments, original attribution and retained attribution, in that order.

        Examples
        --------
        >>> procut = ProCUT()
        >>> bundle_compressed, pae_out, retained = procut.run(
        ...     prompt_template="You are an expert in {role}. Please answer: {question}",
        ...     data=your_dataframe,
        ...     data_input_col_names=["question"],
        ...     data_golden_col_names="answer",
        ...     constant_prompt_placeholder_value={"role": "math"},
        ...     attribution_estimation_method="loo",
        ...     pruner_top_k=2,
        ... )
        >>> print(bundle_compressed.compile().template)
        """
        logger.setLevel(self.log_level.upper() if isinstance(self.log_level, str) else self.log_level)

        # Defensive defaults
        prompt_splitter_kwargs = dict(prompt_splitter_kwargs or {})
        evaluation_method_kwargs = dict(evaluation_method_kwargs or {})
        attribution_estimation_method_kwargs = dict(attribution_estimation_method_kwargs or {})
        llm_config_for_evaluator = llm_config_for_evaluator or llm_config_for_answering
        if prompt_splitter_name.lower() == "llm":
            prompt_splitter_kwargs.setdefault("llm_config", llm_config_for_answering)
        if attribution_estimation_method in {"vanilla_llm", "llm_mask_and_rank"}:
            attribution_estimation_method_kwargs.setdefault("lm_config", llm_config_for_answering)
        pruner_kwargs = pruner_kwargs or {}
        constant_prompt_placeholder_value = dict(constant_prompt_placeholder_value or {})
        if isinstance(data_golden_col_names, str):
            data_golden_col_names = [data_golden_col_names]

        # 1) Prompt template & splitting
        try:
            logger.info("Loading prompt template…")
            template_obj = PromptTemplate.from_any(prompt_template)  # handles str / LC template / our model

            logger.info(f"Constructing prompt splitter: {prompt_splitter_name}")
            splitter = PromptSplitterFactory.get_prompt_splitter(prompt_splitter_name, **prompt_splitter_kwargs)
            bundle: PromptTemplateBundle = splitter.split(template_obj)
            logger.info("Prompt splitting complete.")
        except Exception as e:
            logger.error("Failed while preparing prompt and splitter.")
            raise RuntimeError(f"ProCUT.run: prompt/splitter failed: {e}") from e

        if self.verbose != "silent":
            _print_bundle(bundle, title="Prompt Template Bundle")

        # 2) Dataset
        try:
            if not isinstance(data, pd.DataFrame):
                raise TypeError("Provide data as a pandas DataFrame.")

            df = data.copy()
            if df.empty or (data_sample_size is not None and data_sample_size < 1):
                raise ValueError("At least one sample is required.")
            if data_sample_size is not None and len(df) > 0:
                df = df.sample(n=min(int(data_sample_size), len(df)), random_state=42)

            input_cols = data_input_col_names or ["question"]
            golden_col = (
                data_golden_col_names if data_golden_col_names is not None else (["answer"] if "answer" in df else [])
            )

            if evaluation_method_name != "llm_as_judge" and not golden_col:
                raise ValueError("Provide a reference answer column for this evaluator.")
            dataset = DataframeQADataset(
                df=df,
                input_col_names=input_cols,
                golden_output_col_names=golden_col,
                split_ratio=[1.0, 0.0],
                splits=["train", "test"],
                split="train",
            )
            logger.info(f"Dataset prepared. Rows={len(dataset)} | inputs={input_cols} | golden={golden_col}")
        except Exception as e:
            logger.error("Failed while preparing dataset.")
            raise RuntimeError(f"ProCUT.run: dataset failed: {e}") from e

        # 3) Evaluator & benchmark
        try:
            if evaluation_method_name == "llm_as_judge":
                evaluation_method_kwargs.setdefault("lm_config", llm_config_for_evaluator)
            evaluator = EvaluatorFactory.get_evaluator(evaluation_method_name, **evaluation_method_kwargs)
            bench_cfg = DataframeQABenchmarkConfig(
                question_ids=list(range(len(dataset))),
                lm_config_for_evaluator=llm_config_for_evaluator,
                lm_config_for_answering=llm_config_for_answering,
                parallelism=parallelism,
            )

            def _llm_invoker(prompt: str) -> str:
                return invoke_llm(
                    messages=[OAIMessage(role="user", content=prompt)],
                    lm_id=llm_config_for_answering.lm_id,
                    output_type="string",
                    additional_kwargs=llm_config_for_answering.lm_args,
                )

            benchmark = DataframeQABenchmark(
                config=bench_cfg, dataset=dataset, evaluator=evaluator, llm_invoker=llm_invoker or _llm_invoker
            )
            logger.info("Evaluator and benchmark ready.")
        except Exception as e:
            logger.error("Failed while initializing evaluator/benchmark.")
            raise RuntimeError(f"ProCUT.run: evaluator/benchmark failed: {e}") from e

        # The scorer is reused across all masks, including separate SHAP batches.
        def answer_scored() -> None:
            if progress is not None:
                progress.update()

        # 4) Scorer & LLM statistics
        try:
            llm_stats = LLMStatistics()
            scorer: PromptMaskScorer = ExistanceBasedPromptMaskScorerFactory(
                prompt_template_bundle=bundle,
                benchmark=benchmark,
                column_mask=column_mask,
            ).build(
                llm_statistics=llm_stats,
                show_progress=show_progress is None and self.verbose == "verbose",
                on_answer_scored=answer_scored if show_progress is not None else None,
                constant_prompt_placeholder_value=constant_prompt_placeholder_value,
            )
            logger.info("Prompt mask scorer initialized.")
        except Exception as e:
            logger.error("Failed while creating scorer.")
            raise RuntimeError(f"ProCUT.run: scorer failed: {e}") from e

        if self.verbose == "verbose":
            _print_mask_preview(scorer)

        # 5) Attribution estimation (single path)
        try:
            estimator = AttributionEstimationFactory.get_attribution_method(
                attribution_estimation_method, **attribution_estimation_method_kwargs
            )
            if not isinstance(estimator, AbstractAttributionEstimationMethod):
                raise ValueError("Use BruteForceFeatureCompression.run directly for exhaustive compression.")
            logger.info(f"Using estimator from factory: {type(estimator).__name__}")

            # Most estimators accept prompt_mask_scorer_func & num_features; kwargs let backends extend
            if attribution_estimation_method in {"vanilla_llm", "llm_mask_and_rank"}:
                kwargs.setdefault("model_wrapper", scorer)
            if attribution_estimation_method == "llm_mask_and_rank":
                kwargs.setdefault("num_mask", None)
            n_features = len(scorer.prompt_template_units_to_calculate_contribution)
            variants = None
            if attribution_estimation_method == "loo":
                variants = n_features + 1
            elif attribution_estimation_method == "shap" and 2**n_features <= getattr(estimator, "num_sample", 0) + 2:
                variants = 2**n_features
            bar = (
                tqdm(
                    desc=f"Estimating attribution ({attribution_estimation_method.upper()})",
                    total=variants * len(dataset) if variants is not None else None,
                    unit="answer",
                )
                if show_progress
                else nullcontext()
            )
            with bar as progress:
                importances: list[float] = estimator.run(
                    prompt_mask_scorer_func=scorer.prompt_mask_scorer_func,
                    num_features=n_features,
                    **kwargs,
                )
            if importances is None:
                raise RuntimeError(
                    "Attribution estimator did not produce importances. Ensure `get_importances()` is implemented."
                )
        except Exception as e:
            logger.error("Failed during attribution estimation.")
            raise RuntimeError(f"ProCUT.run: attribution failed: {e}") from e

        # 6) Assemble output
        try:
            pae_out = PromptAttributionEstimationOutput(
                prompt_template_units=scorer.prompt_template_units_to_calculate_contribution,
                prompt_template_unit_importances=list(map(float, importances)),
                prompt_template_units_all=scorer.prompt_template_all_bundle.units,
                prompt_template_units_column_masks=scorer.column_mask,
            )
        except Exception as e:
            logger.error("Failed assembling PromptAttributionEstimationOutput.")
            raise RuntimeError(f"ProCUT.run: assembling output failed: {e}") from e

        if self.verbose != "silent":
            _print_importances(pae_out, title="Unit Importances (top view)")

        # 7) Prune
        try:
            pruner = AttributionPruner(
                config=AttributionPrunerConfig(
                    remove_top_k=pruner_top_k,
                    remove_ratio=pruner_ratio,
                    method=pruner_method,
                    hard_remove_threshold=pruner_hard_remove_threshold,
                    hard_remove_threshold_include=pruner_hard_remove_threshold_include,
                ),
                **pruner_kwargs,
            )
            pae_out_pruned, bundle_compressed = pruner.prune(pae_out)
            logger.info("Pruning complete.")
        except Exception as e:
            logger.error("Failed while pruning.")
            raise RuntimeError(f"ProCUT.run: pruning failed: {e}") from e

        if self.verbose != "silent":
            _print_bundle(bundle_compressed, title="Compressed Prompt Bundle")

        return bundle_compressed, pae_out, pae_out_pruned

    # -------------------------- Visualization (unchanged) -----------------------

    def visualize_importance(
        self,
        feature_importances: PromptAttributionEstimationOutput,
        output_file: str | None = None,
        visualization_method: Literal["shap", "histogram"] = "shap",
        save_figure: bool = False,
    ) -> str:
        """
        Visualizes feature importance using SHAP or histogram.
        """
        if visualization_method == "shap":
            import shap

            prompt_template_strs: list[str] = [u.template.strip() for u in feature_importances.prompt_template_units]
            importance_values = np.array(feature_importances.prompt_template_unit_importances, dtype=float)

            explanation = shap.Explanation(values=importance_values, data=prompt_template_strs, base_values=0)
            shap.initjs()
            html_output = shap.plots.text(explanation, display=False)

            if output_file:
                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(html_output)
                print(f"Visualization saved to {output_file}")
            return html_output

        elif visualization_method == "histogram":
            from matplotlib import pyplot as plt  # local import to keep core deps lean

            template_to_importance = {
                unit.template: float(importance)
                for unit, importance in zip(
                    feature_importances.prompt_template_units,
                    feature_importances.prompt_template_unit_importances,
                )
            }

            all_templates = [unit.template for unit in feature_importances.prompt_template_units_all]
            all_importances: list[float] = []
            colors: list[str] = []

            for i, template in enumerate(all_templates):
                mask_value = feature_importances.prompt_template_units_column_masks[i]
                if template in template_to_importance:
                    all_importances.append(template_to_importance[template])
                    colors.append("blue")
                else:
                    if mask_value == PromptMaskScorerFactoryColumnMaskValue.USE:
                        all_importances.append(1.0)
                    elif mask_value == PromptMaskScorerFactoryColumnMaskValue.NOT_USE:
                        all_importances.append(0.0)
                    else:
                        all_importances.append(template_to_importance.get(template, 0.0))
                    colors.append("grey")

            all_templates_truncated = [shorten(t.replace("\n", " "), width=70) for t in all_templates]
            plt.figure(figsize=(12, 8))
            plt.barh(all_templates_truncated, all_importances, color=colors)
            plt.xlabel("Importance Score")
            plt.ylabel("Prompt Segments")
            plt.title("Prompt Template Segments Attribution Estimation")
            plt.tight_layout()

            if save_figure and output_file:
                plt.savefig(output_file)
                print(f"Visualization saved to {output_file}")
            else:
                plt.show()
            return ""

        else:
            raise ValueError(f"Invalid visualization method: {visualization_method}")


# ------------------------------- Print helpers ---------------------------------


def _print_bundle(bundle: PromptTemplateBundle, title: str = "Prompt Bundle") -> None:
    """Print a bundle overview (plain text)."""
    print(f"\n{title}:")
    for idx, unit in enumerate(bundle.units):
        truncated = shorten(unit.template.replace("\n", " "), 100)
        print(f"  [{idx}] {truncated} (len={len(unit.template)})")
    print()


def _print_mask_preview(scorer: PromptMaskScorer) -> None:
    print("\nColumn Mask Preview:")
    for i, mv in enumerate(scorer.column_mask):
        mv_name = mv.name if hasattr(mv, "name") else str(mv)
        print(f"  [{i}] {mv_name}")
    print()


def _print_importances(pae: PromptAttributionEstimationOutput, title: str = "Importances") -> None:
    # show top 20 by absolute importance
    vals = list(zip(pae.prompt_template_units, pae.prompt_template_unit_importances))
    vals.sort(key=lambda x: abs(float(x[1])), reverse=True)
    top = vals[:20]

    print(f"\n{title}:")
    for i, (unit, imp) in enumerate(top, start=1):
        truncated = shorten(unit.template.replace("\n", " "), 100)
        print(f"  {i:2d}. {truncated}  |  Importance: {float(imp):+.4f}")
    print()
