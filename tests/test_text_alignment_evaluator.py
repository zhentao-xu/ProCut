# system imports

# third-party imports
import pytest

# project imports
from procut.evaluator.models import TextAlignmentEvaluationResult
from procut.evaluator.text_alignment_evaluator import (
    TextAlignmentEvaluator,
)
from procut.evaluator.utils import DEFAULT_ANSWER_PARSER


# Test when candidate answer is empty.
def test_empty_candidate_returns_zeros():
    evaluator = TextAlignmentEvaluator()
    question = "What is the answer?"
    candidate = "    "  # Candidate is empty after stripping.
    reference = "Some reference text"

    result: TextAlignmentEvaluationResult = evaluator.evaluate(question, candidate, reference)

    # All metrics should be zero.
    assert result.f1_score == 0.0
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.bleu == 0.0
    assert result.rouge1 == 0.0


# Test when candidate answer is empty.
def test_empty_candidate_returns_zeros_with_parser():
    evaluator = TextAlignmentEvaluator(answer_parser=DEFAULT_ANSWER_PARSER)
    question = "What is the answer?"
    candidate = "### Answer:    "  # Candidate is empty after stripping.
    reference = "Some reference text"

    result: TextAlignmentEvaluationResult = evaluator.evaluate(question, candidate, reference)

    # All metrics should be zero.
    assert result.f1_score == 0.0
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.bleu == 0.0
    assert result.rouge1 == 0.0


# Test for an exact match.
def test_exact_match_produces_perfect_scores():
    evaluator = TextAlignmentEvaluator()
    question = "Text alignment test"
    candidate = "The quick brown fox jumps over the lazy dog."
    reference = "The quick brown fox jumps over the lazy dog."

    result: TextAlignmentEvaluationResult = evaluator.evaluate(question, candidate, reference)

    # For an exact match, expect perfect scores.
    assert result.f1_score == pytest.approx(1.0)
    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(1.0)
    # BLEU and ROUGE-1 should be 1.0 as well.
    assert result.bleu == pytest.approx(1.0)
    assert result.rouge1 == pytest.approx(1.0)


# Test for a case of partial overlap.
def test_partial_overlap_metrics():
    evaluator = TextAlignmentEvaluator()
    question = "Partial overlap test"
    candidate = "the cat sat on the mat"
    reference = "the cat"

    # Expected tokens:
    # candidate_tokens = ["the", "cat", "sat", "on", "the", "mat"]
    # reference_tokens = ["the", "cat"]
    # Common tokens: "the": min(2,1)=1, "cat": 1 → total common = 2.
    # Expected precision = 2 / 6 ≈ 0.33333, recall = 2 / 2 = 1.0, F1 ≈ 0.5.
    expected_precision = 2 / 6.0
    expected_recall = 1.0
    expected_f1 = 2 * expected_precision * expected_recall / (expected_precision + expected_recall)

    result: TextAlignmentEvaluationResult = evaluator.evaluate(question, candidate, reference)

    assert result.precision == pytest.approx(expected_precision, rel=1e-2)
    assert result.recall == pytest.approx(expected_recall, rel=1e-2)
    assert result.f1_score == pytest.approx(expected_f1, rel=1e-2)
    # For non-exact match, BLEU and ROUGE-1 should be less than 1.
    assert result.bleu < 1.0
    assert result.rouge1 < 1.0


# Test that BLEU and ROUGE-1 produce perfect scores for an exact match using different text.
def test_bleu_rouge_exact_match():
    evaluator = TextAlignmentEvaluator()
    question = "Test BLEU and ROUGE-1"
    candidate = "Hello world, how are you doing?"
    reference = "Hello world, how are you doing?"

    result: TextAlignmentEvaluationResult = evaluator.evaluate(question, candidate, reference)

    # For an exact match, both BLEU and ROUGE-1 should be 1.0.
    assert result.bleu == pytest.approx(1.0, rel=1e-2)
    assert result.rouge1 == pytest.approx(1.0, rel=1e-2)


# Test that all metric values are within the range [0, 1] even for non-overlapping texts.
def test_metrics_non_negative_and_within_bounds():
    evaluator = TextAlignmentEvaluator()
    question = "Non-overlap test"
    candidate = "This is a test"
    reference = "Completely different text"

    result: TextAlignmentEvaluationResult = evaluator.evaluate(question, candidate, reference)

    # Check that every metric is between 0 and 1.
    assert 0.0 <= result.f1_score <= 1.0
    assert 0.0 <= result.precision <= 1.0
    assert 0.0 <= result.recall <= 1.0
    assert 0.0 <= result.bleu <= 1.0
    assert 0.0 <= result.rouge1 <= 1.0
