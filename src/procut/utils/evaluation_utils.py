# evaluation estimate nDCG between two relativen score list.

import numpy as np
from pydantic import BaseModel
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import ndcg_score


class RankingEvaluationResult(BaseModel):
    ndcg_at_k: dict[int, float] = dict()
    spearman_corr: float | None = None
    kendall_corr: float | None = None
    precision_at_k: dict[int, float] = dict()
    recall_at_k: dict[int, float] = dict()


def evaluate_ranking_metrics(
    ground_truth: list[float], method_scores: list[float], k_range: list[int] | None = None
) -> RankingEvaluationResult:
    """
    Calculate ranking metrics: NDCG, NDCG@K, Spearman's rho, Kendall's tau, Precision@K, and Recall@K.

    Args:
        ground_truth (list[float]): Ground truth importance scores.
        method_scores (list[float]): Predicted importance scores by a method.

    Returns:
        RankingEvaluationResult: Object containing NDCG, NDCG@K, Spearman, Kendall Tau, Precision@K, and Recall@K scores.
    """

    assert len(ground_truth) == len(method_scores), "the two score should be consistent"
    k_range = k_range if k_range is not None and k_range else [i + 1 for i in range(len(ground_truth))]

    results = RankingEvaluationResult()

    # Convert inputs to numpy arrays
    ground_truth_np = np.array(ground_truth)
    method_scores_np = np.array(method_scores)

    # Normalize scores for NDCG to ensure non-negative values
    # min_gt = ground_truth_np.min()
    # min_scores = method_scores_np.min()
    # normalized_gt = ground_truth_np - min_gt if min_gt < 0 else ground_truth_np
    # normalized_scores = method_scores_np - min_scores if min_scores < 0 else method_scores_np

    # Reshape for sklearn's ndcg_score
    normalized_gt_2d = ground_truth_np.reshape(1, -1)
    normalized_scores_2d = method_scores_np.reshape(1, -1)

    # Calculate NDCG@K
    for k in k_range:
        # Calculate NDCG@K
        try:
            ndcg_at_k = ndcg_score(normalized_gt_2d[:, :k], normalized_scores_2d[:, :k])
        except ValueError as e:
            print(f"Error calculating NDCG@{k}: {e}")
            ndcg_at_k = np.nan
        results.ndcg_at_k[k] = ndcg_at_k

    # Calculate Spearman's Rank Correlation
    try:
        spearman_corr, _ = spearmanr(ground_truth_np, method_scores_np)
    except Exception as e:
        print(f"Error calculating Spearman's rho: {e}")
        spearman_corr = np.nan
    results.spearman_corr = spearman_corr

    # Calculate Kendall's Tau
    try:
        kendall_corr, _ = kendalltau(ground_truth_np, method_scores_np)
    except Exception as e:
        print(f"Error calculating Kendall's tau: {e}")
        kendall_corr = np.nan
    results.kendall_corr = kendall_corr

    # Precision@K and Recall@K
    k_values = [1, 2, 3, 4, 5]
    # Sort indices of ground truth and method scores
    gt_sorted_indices = np.argsort(-ground_truth_np)  # Descending order
    pred_sorted_indices = np.argsort(-method_scores_np)  # Descending order

    # Loop through each K
    for k in k_values:
        # Top-K indices
        gt_top_k = set(gt_sorted_indices[:k])
        pred_top_k = set(pred_sorted_indices[:k])

        # True Positives
        true_positives = len(gt_top_k & pred_top_k)

        # Precision@K: True Positives / Predicted Positives
        precision_at_k = true_positives / k if k > 0 else np.nan
        results.precision_at_k[k] = precision_at_k

        # Recall@K: True Positives / Actual Positives in Top-K
        recall_at_k = true_positives / min(k, len(gt_top_k)) if len(gt_top_k) > 0 else np.nan
        results.recall_at_k[k] = recall_at_k

    # Debugging: Print results
    print("Evaluation Results:", results)
    return results
