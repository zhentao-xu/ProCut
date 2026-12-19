# system imports

# third-party imports

# project imports
# Imports from your evaluator module.
# Adjust the module paths according to your project structure.
from procut.evaluator import (
    DEFAULT_ANSWER_COMPARER,
    DEFAULT_ANSWER_PARSER,
    AnswerComparer,
    AnswerParser,
    CorrectnessEvaluationResult,
    TextExactMatchEvaluator,
)

#############################
# Tests for TextExactMatchEvaluator
#############################


def test_evaluator_correct_plain_text():
    """
    Test that ExactMatchEvaluator correctly evaluates a plain-text answer (without tags) as correct.
    """
    choices = ["A", "B", "C", "D"]
    evaluator = TextExactMatchEvaluator(
        choices=choices, answer_parser=DEFAULT_ANSWER_PARSER, answer_comparer=DEFAULT_ANSWER_COMPARER
    )
    question = "What is the answer?"
    golden_answer = "B"
    answer_to_be_evaluated = "B"  # Plain text answer directly from the choices.

    result = evaluator.evaluate(question, answer_to_be_evaluated, golden_answer)

    assert isinstance(result, CorrectnessEvaluationResult)
    assert result.is_correct


def test_evaluator_correct_with_tag():
    """
    Test that ExactMatchEvaluator extracts the correct answer from an answer wrapped in <answer> tags.
    """
    choices = ["A", "B", "C", "D"]
    evaluator = TextExactMatchEvaluator(
        choices=choices, answer_parser=DEFAULT_ANSWER_PARSER, answer_comparer=DEFAULT_ANSWER_COMPARER
    )
    question = "What is the answer?"
    golden_answer = "B"
    # The answer contains extra whitespace and is wrapped in <answer> tags.
    answer_to_be_evaluated = "<answer> B </answer>"

    result = evaluator.evaluate(question, answer_to_be_evaluated, golden_answer)

    assert isinstance(result, CorrectnessEvaluationResult)
    assert result.is_correct


def test_evaluator_correct_custom_regex():
    """
    Test that ExactMatchEvaluator correctly extracts the answer using a custom regex pattern.
    """
    choices = ["A", "B", "C", "D"]
    custom_regex = [r"### answer:(.*)"]
    custom_parser = AnswerParser(regex_patterns=custom_regex)
    evaluator = TextExactMatchEvaluator(
        choices=choices, answer_parser=custom_parser, answer_comparer=DEFAULT_ANSWER_COMPARER
    )
    question = "What is the answer?"
    golden_answer = "B"
    answer_to_be_evaluated = "### answer: B"

    result = evaluator.evaluate(question, answer_to_be_evaluated, golden_answer)

    assert isinstance(result, CorrectnessEvaluationResult)
    assert result.is_correct


def test_evaluator_incorrect_answer():
    """
    Test that ExactMatchEvaluator marks an incorrect answer as not correct.
    """
    choices = ["A", "B", "C", "D"]
    evaluator = TextExactMatchEvaluator(
        choices=choices, answer_parser=DEFAULT_ANSWER_PARSER, answer_comparer=DEFAULT_ANSWER_COMPARER
    )
    question = "What is the answer?"
    golden_answer = "B"
    answer_to_be_evaluated = "C"  # Incorrect answer

    result = evaluator.evaluate(question, answer_to_be_evaluated, golden_answer)

    assert isinstance(result, CorrectnessEvaluationResult)
    assert not result.is_correct


def test_evaluator_empty_answer():
    """
    Test that ExactMatchEvaluator returns incorrect when the answer is empty.
    """
    choices = ["A", "B", "C", "D"]
    evaluator = TextExactMatchEvaluator(
        choices=choices, answer_parser=DEFAULT_ANSWER_PARSER, answer_comparer=DEFAULT_ANSWER_COMPARER
    )
    question = "What is the answer?"
    golden_answer = "B"
    answer_to_be_evaluated = ""  # Empty answer should be considered incorrect

    result = evaluator.evaluate(question, answer_to_be_evaluated, golden_answer)

    assert isinstance(result, CorrectnessEvaluationResult)
    assert not result.is_correct


def test_evaluator_case_sensitive():
    """
    Test that ExactMatchEvaluator respects case sensitivity when using a case-sensitive comparer.
    """
    choices = ["A", "B", "C", "D"]
    # Create an answer comparer that is case sensitive.
    comparer_sensitive = AnswerComparer(case_sensitive=True, ignore_parentheses=True)
    evaluator = TextExactMatchEvaluator(
        choices=choices, answer_parser=DEFAULT_ANSWER_PARSER, answer_comparer=comparer_sensitive
    )
    question = "What is the answer?"
    golden_answer = "B"
    answer_to_be_evaluated = "b"  # This should be considered incorrect in case-sensitive mode.

    result = evaluator.evaluate(question, answer_to_be_evaluated, golden_answer)

    assert isinstance(result, CorrectnessEvaluationResult)
    assert not result.is_correct


def test_evaluator_brackets_ignored():
    """
    Test that ExactMatchEvaluator returns correct when square brackets are ignored (default behavior).
    """
    choices = ["A", "B", "C", "D"]
    # Use the default comparer which ignores square brackets.
    evaluator = TextExactMatchEvaluator(
        choices=choices, answer_parser=DEFAULT_ANSWER_PARSER, answer_comparer=DEFAULT_ANSWER_COMPARER
    )
    question = "What is the answer?"
    golden_answer = "B"
    answer_to_be_evaluated = "(B)"  # Parentheses should be ignored.

    result = evaluator.evaluate(question, answer_to_be_evaluated, golden_answer)

    assert isinstance(result, CorrectnessEvaluationResult)
    assert result.is_correct


def test_bbh_causal_judgement():
    evaluator = TextExactMatchEvaluator(
        choices=[], answer_parser=DEFAULT_ANSWER_PARSER, answer_comparer=DEFAULT_ANSWER_COMPARER
    )
    question = "What is the answer?"
    candidate = """
Provided Answer: Q: How would a typical person answer each of the following questions about causation?
During a heavy rainstorm, a tree in the park falls over due to the saturated ground. The tree lands on a parked car, causing significant damage. Did the rainstorm cause the tree to fall on the car?
Options:
- Yes
- No

A: Let's think step by step.
In this scenario, we are told that "a tree in the park falls over due to the saturated ground." A typical person would understand that the heavy rainstorm led to the ground becoming saturated, which in turn caused the tree to fall. Since the tree fell as a direct result of the rainstorm and subsequently landed on the parked car, a typical person would conclude that the rainstorm did indeed cause the tree to fall on the car. So the answer is Yes.
"""
    reference = "No"

    result: CorrectnessEvaluationResult = evaluator.evaluate(question, candidate, reference)

    # All metrics should be zero.
    assert result.is_correct is False
