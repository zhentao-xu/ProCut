"""Execute trusted code in-process. This is not a security sandbox."""

import signal
from typing import Any

from pydantic import BaseModel, Field

from procut.evaluator import AbstractEvaluator


class CodeExecutionCorrectnessEvaluationResult(BaseModel):
    """Result model for code execution correctness evaluation.

    Attributes:
        is_correct: Whether the code executed without error or timeout.
        exception: The exception raised during execution, if any.
    """

    is_correct: bool
    exception: Exception | str | None = Field(default=None)

    model_config = {"arbitrary_types_allowed": True}


def _alarm_handler(signum: int, frame: Any) -> None:
    """Signal handler to raise TimeoutError on execution timeout.

    Args:
        signum: The signal number.
        frame: The current stack frame (unused).

    Raises:
        TimeoutError: Always raised to indicate code execution timeout.
    """
    raise TimeoutError("Code execution timed out (possible infinite loop)")


class CodeExecutionEvaluator(AbstractEvaluator):
    """Run trusted code in process with a Unix signal timeout. Imports are unrestricted."""

    def __init__(self, execution_timeout: int = 2) -> None:
        """Initializes the evaluator.

        Args:
            execution_timeout: Timeout in seconds for running the user code.
        """
        self.execution_timeout = execution_timeout

    def _build_restricted_env(self) -> dict[str, Any]:
        """Builds a restricted environment for code execution.

        Returns:
            A dictionary representing the restricted global environment.
        """
        # Allowed built-ins for code execution. Expand as needed.
        allowed_builtins = {
            "True": True,
            "False": False,
            "None": None,
            # Basic types and constructors
            "bool": bool,
            "int": int,
            "float": float,
            "str": str,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
            # Fundamental built-in functions
            "abs": abs,
            "len": len,
            "range": range,
            "print": print,
            "sum": sum,
            "sorted": sorted,
            # Additional common built-ins
            "max": max,
            "min": min,
            "all": all,
            "any": any,
            "enumerate": enumerate,
            "zip": zip,
            "reversed": reversed,
            "round": round,
            "pow": pow,
            "isinstance": isinstance,
            "issubclass": issubclass,
            "type": type,
            "callable": callable,
            "dir": dir,
            # Imports allow arbitrary I/O. The caller must isolate this process.
            "__import__": __import__,
        }

        # Build the restricted global environment.
        restricted_env = {"__builtins__": allowed_builtins}
        return restricted_env

    def evaluate_run_without_assertion(self, code: str) -> CodeExecutionCorrectnessEvaluationResult:
        """Evaluates user-provided code in a restricted environment.

        Catches exceptions and timeouts.

        Args:
            code: The code to execute.

        Returns:
            CodeExecutionCorrectnessEvaluationResult: The result of execution.
        """
        restricted_env = self._build_restricted_env()
        previous_handler = signal.getsignal(signal.SIGALRM)

        try:
            # Install the signal handler for timeouts.
            signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(self.execution_timeout)

            exec(code, restricted_env)

            # Disable the alarm after successful execution.
            signal.alarm(0)
            return CodeExecutionCorrectnessEvaluationResult(is_correct=True)

        except TimeoutError as e:
            # Disable alarm to prevent lingering signals.
            signal.alarm(0)
            return CodeExecutionCorrectnessEvaluationResult(is_correct=False, exception=e)
        except Exception as e:
            # Disable alarm to prevent lingering signals.
            signal.alarm(0)
            return CodeExecutionCorrectnessEvaluationResult(is_correct=False, exception=str(e))
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous_handler)

    def evaluate(self, code: str) -> CodeExecutionCorrectnessEvaluationResult:
        """Evaluates code for correctness in a restricted environment.

        This is a wrapper method that can be overridden or extended.

        Args:
            code: The code to evaluate.

        Returns:
            CodeExecutionCorrectnessEvaluationResult: The result of execution.
        """
        return self.evaluate_run_without_assertion(code=code)
