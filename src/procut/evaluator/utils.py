import re
from textwrap import shorten
from typing import override

# Default regex patterns for extracting answers from text.
DEFAULT_REGEX_PATTERNS = [
    r"####\s*(\S+)",  # Matches "#### <answer>"
    r"<answer>(.*?)</answer>",  # Matches "<answer>...</answer>"
    r"### answer:(.*)",  # Matches "### answer:<answer>"
    r"### ANSWER:(.*)",  # Matches "### ANSWER:<answer>"
    r"### Answer:(.*)",  # Matches "### Answer:<answer>"
]


class AnswerParser:
    """
    Parses an answer string using a list of regular expression patterns.

    The parser tries each pattern in order and returns the first match found.
    If no pattern matches, the original answer (stripped) is returned.
    """

    def __init__(self, regex_patterns: list[str] | None = None):
        """
        Initialize the AnswerParser.

        Args:
            regex_patterns (list[str] | None): List of regex patterns to use for parsing.
                If None, uses DEFAULT_REGEX_PATTERNS.
        """
        self.regex_patterns = regex_patterns if regex_patterns is not None else DEFAULT_REGEX_PATTERNS

    @override
    def __str__(self) -> str:
        regex_part = shorten(";".join(self.regex_patterns), width=100, placeholder="...")
        s = f"{self.__class__.__name__}(regex=[{regex_part}])"
        return s

    def parse_answer(self, answer: str) -> str:
        """
        Parse the answer string using the configured regex patterns.

        Args:
            answer (str): The answer string to parse.

        Returns:
            str: The extracted answer if a pattern matches, otherwise the stripped original answer.
        """
        for pattern in self.regex_patterns:
            match = re.search(pattern, answer, re.DOTALL)
            if match:
                # Return the first captured group, stripped of whitespace.
                return match.group(1).strip()
        # No pattern matched; return the original answer, stripped.
        return answer.strip()


class AnswerComparer:
    """
    Compares two answers for equality, with options for case sensitivity and ignoring parentheses.

    This class allows flexible comparison rules for answer evaluation.
    """

    def __init__(self, case_sensitive: bool = False, ignore_parentheses: bool = True):
        """
        Initialize the AnswerComparer.

        Args:
            case_sensitive (bool): If True, comparison is case sensitive. Default is False.
            ignore_parentheses (bool): If True, parentheses are ignored in comparison. Default is True.
        """
        self.case_sensitive = case_sensitive
        self.ignore_parentheses = ignore_parentheses

    def __str__(self) -> str:
        s = f"case_sensitive={self.case_sensitive}, ignore_parentheses={self.ignore_parentheses}"
        return self.__class__.__name__ + "(" + shorten(s, width=100, placeholder="...") + ")"

    def compare(self, answer_to_check: str, answer_ref: str) -> bool:
        """
        Compare two answers according to the configured rules.

        Args:
            answer_to_check (str): The answer to check.
            answer_ref (str): The reference answer.

        Returns:
            bool: True if the answers match according to the rules, False otherwise.
        """
        # Apply case normalization if not case sensitive.
        if not self.case_sensitive:
            answer_to_check = answer_to_check.lower()
            answer_ref = answer_ref.lower()

        # Remove parentheses if configured to ignore them.
        if self.ignore_parentheses:
            answer_to_check = answer_to_check.replace("(", "").replace(")", "")
            answer_ref = answer_ref.replace("(", "").replace(")", "")

        # Compare the processed answers after stripping whitespace.
        return answer_to_check.strip() == answer_ref.strip()


# Default AnswerComparer: case-insensitive, ignores parentheses.
DEFAULT_ANSWER_COMPARER = AnswerComparer(case_sensitive=False, ignore_parentheses=True)

# Default AnswerParser: uses the default regex patterns.
DEFAULT_ANSWER_PARSER = AnswerParser(regex_patterns=DEFAULT_REGEX_PATTERNS)

# Default golden answer parser: retains the entire string as the answer.
DEFAULT_GOLDEN_ANSWER_PARSER = AnswerParser(regex_patterns=[r"^(.*)$"])
