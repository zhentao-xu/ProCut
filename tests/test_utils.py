# project imports
from procut.benchmark.gsm8k_benchmark import (
    GSM8K_GOLDEN_ANSWER_PARSER,
)
from procut.evaluator import AnswerParser
from procut.evaluator.utils import (
    DEFAULT_ANSWER_PARSER,
    AnswerComparer,
)


def test_answer_parser_default_tag():
    """
    Test that AnswerParser extracts text between <answer> and </answer> using default regex.
    """
    parser = AnswerParser()  # Uses default regex patterns.
    input_str = "<answer>TestAnswer</answer>"
    expected = "TestAnswer"
    result = parser.parse_answer(input_str)
    assert result == expected, f"Expected '{expected}' but got '{result}'"


def test_golden_answer_parser_gsm8k():
    """
    Test that AnswerParser extracts text between <answer> and </answer> using default regex.
    """
    parser = GSM8K_GOLDEN_ANSWER_PARSER  # Uses default regex patterns.
    input_str = " #### 123 "
    result = parser.parse_answer(input_str)
    expected = "123"
    assert result == expected, f"Expected '{expected}' but got '{result}'"


def test_answer_parser_gsm8k():
    """
    Test that AnswerParser extracts text between <answer> and </answer> using default regex.
    """
    parser = DEFAULT_ANSWER_PARSER  # Uses default regex patterns.
    input_str = """
Natalia sold 48/2 = <<48/2=24>>24 clips in May.
Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.
#### 72
"""
    result = parser.parse_answer(input_str)
    expected = "72"
    assert result == expected, f"Expected '{expected}' but got '{result}'"


def test_answer_parser_custom_pattern():
    """
    Test that AnswerParser extracts text using a custom regex pattern.
    """
    custom_regex = [r"### answer:(.*)"]
    parser = AnswerParser(regex_patterns=custom_regex)
    input_str = "### answer: CustomAnswer"
    expected = "CustomAnswer"
    result = parser.parse_answer(input_str)
    assert result == expected, f"Expected '{expected}' but got '{result}'"


def test_answer_parser_no_match():
    """
    Test that when no regex pattern matches, the parser returns the original answer trimmed.
    """
    parser = AnswerParser()  # Default patterns.
    input_str = "   No tags here   "
    expected = "No tags here"
    result = parser.parse_answer(input_str)
    assert result == expected, f"Expected '{expected}' but got '{result}'"


#############################
# Tests for AnswerComparer
#############################


def test_comparer_case_insensitive():
    """
    Test that the comparer performs case-insensitive comparison when set to False.
    """
    comparer = AnswerComparer(case_sensitive=False, ignore_parentheses=False)
    # 'A' and 'a' should be equal in case-insensitive mode.
    assert comparer.compare("A", "a"), "Expected 'A' and 'a' to be equal in case-insensitive comparison"


def test_comparer_case_sensitive():
    """
    Test that the comparer performs case-sensitive comparison when set to True.
    """
    comparer = AnswerComparer(case_sensitive=True, ignore_parentheses=False)
    # 'A' and 'a' should not be equal when case sensitivity is enabled.
    assert not comparer.compare("A", "a"), "Expected 'A' and 'a' to be different in case-sensitive comparison"


def test_comparer_ignore_brackets_true():
    """
    Test that the comparer ignores parentheses when ignore_parentheses is True.
    """
    comparer = AnswerComparer(case_sensitive=False, ignore_parentheses=True)
    # 'A' and '(A)' should be considered equal when ignoring brackets.
    assert comparer.compare("A", "(A)"), "Expected 'A' and '(A)' to be equal when ignoring brackets"


def test_comparer_ignore_brackets_false():
    """
    Test that the comparer does not ignore parentheses when ignore_parentheses is False.
    """
    comparer = AnswerComparer(case_sensitive=False, ignore_parentheses=False)
    # 'A' and '(A)' should not be equal when brackets are considered.
    assert not comparer.compare("A", "(A)"), "Expected 'A' and '(A)' to be different when not ignoring brackets"
