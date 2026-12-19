from pydantic import BaseModel

from procut.models import LLMExecutionResult


class LLMStatistics(BaseModel):
    """
    Count recorded answer calls. The default text-only adapters do not
    populate token or latency fields. Custom integrations can supply these
    fields when merging statistics.
    """

    metric_num_llm_invocations: int = 0
    metric_total_llm_latency_in_seconds: float = 0.0
    metric_total_input_tokens: int = 0
    metric_total_output_tokens: int = 0

    def update_metrics(self, llm_execution_result: LLMExecutionResult) -> None:
        """
        Updates the metrics based on the result of an LLM execution.

        Args:
            llm_execution_result (LLMExecutionResult): The result of an LLM execution,
                containing information about latency, input tokens, and output tokens.
        """
        self.metric_num_llm_invocations += 1

    def merge_statistics(self, other: "LLMStatistics") -> None:
        """
        Merges the metrics of another LLMStatistics object into this one.

        Args:
            other (LLMStatistics): The other LLMStatistics object to merge.
        """
        if not isinstance(other, LLMStatistics):
            raise ValueError("Cannot merge LLMStatistics with object of different type.")
        self.metric_num_llm_invocations += other.metric_num_llm_invocations
        self.metric_total_llm_latency_in_seconds += other.metric_total_llm_latency_in_seconds
        self.metric_total_input_tokens += other.metric_total_input_tokens
        self.metric_total_output_tokens += other.metric_total_output_tokens
