from typing import Type

from langchain_core.prompts import PromptTemplate as LCPromptTemplate
from pydantic import BaseModel

from procut._logging import logger
from procut.constants import GPT4OMINI_LANGUAGE_MODEL_ID
from procut.evaluator import AbstractEvaluator
from procut.evaluator.models import CorrectnessEvaluationResult
from procut.models import LMConfig, OAIMessage, PromptTemplate, PromptTemplateBundle
from procut.utils.llm_utils import invoke_llm

DEFAULT_LLM_AS_JUDGE_QA_EVALUATION_PROMPT_TEMPLATE_BUNDLE: PromptTemplateBundle = PromptTemplateBundle(
    units=[
        PromptTemplate(
            template="Evaluate the correctness of the user_answer_to_be_evaluated against the golden_answer_for_reference, given the question."
        ),
        PromptTemplate(template="<question>{question}</question>"),
        PromptTemplate(template="<golden_answer_for_reference>{golden_answer}</golden_answer_for_reference>"),
        PromptTemplate(template="<user_answer_to_be_evaluated>{answer_to_be_evaluated}</user_answer_to_be_evaluated>"),
        PromptTemplate(
            template="""
            If the user_answer_to_be_evaluated is empty, please judge it as incorrect (i.e., is_correct = false).
            If the user_answer_to_be_evaluated is not empty, please compare it against the true_answer_for_reference and provide your judgment.
            Grade the answer as you are grading a student's homework. Do not check the answer words by words.
            """
        ),
        PromptTemplate(
            template="""
            FORMAT INSTRUCTION: Please provide your judgment in the following JSON format:
            {{
                "is_correct": true or false
            }}
            """
        ),
    ]
)

DEFAULT_LLM_AS_JUDGE_EVALUATION_PROMPT_TEMPLATE: PromptTemplate = (
    DEFAULT_LLM_AS_JUDGE_QA_EVALUATION_PROMPT_TEMPLATE_BUNDLE.compile()
)


class LLMAsJudgeEvaluator(AbstractEvaluator):
    def __init__(
        self,
        prompt_template: PromptTemplate | LCPromptTemplate | str = DEFAULT_LLM_AS_JUDGE_EVALUATION_PROMPT_TEMPLATE,
        lm_id: str | None = None,
        lm_config: LMConfig | None = None,
        OutputSchema: Type[BaseModel] = CorrectnessEvaluationResult,
    ) -> None:
        super().__init__()
        self.lm_args = lm_config.lm_args if lm_config else {"temperature": 0.0}

        # construct prompt template
        self.prompt_template: PromptTemplate = PromptTemplate.from_any(prompt_template)
        self.lm_id = lm_id or (lm_config.lm_id if lm_config else GPT4OMINI_LANGUAGE_MODEL_ID)
        self.OutputSchema = OutputSchema

    def evaluate(self, **kwargs) -> BaseModel:
        required_keys = set(self.prompt_template.variables)
        received_keys = set(kwargs.keys())

        # validate inputs
        missing_keys = required_keys.difference(received_keys)
        extra_keys = received_keys.difference(required_keys)
        if missing_keys:
            raise ValueError(f"Missing required keys for prompt template: {missing_keys}")
        if extra_keys:
            logger.info(f"Extra keys provided but not used in the template: {extra_keys}")

        try:
            prompt = self.prompt_template.format(**kwargs)
        except KeyError as e:
            raise ValueError(f"Failed to construct prompt due to missing variable: {e}")

        # Call LLM
        response = invoke_llm(
            lm_id=self.lm_id,
            messages=[OAIMessage(role="user", content=prompt)],
            system_prompt="You are an expert in scoring question correctness.",
            max_retries=5,
            output_type="json",
            additional_kwargs=self.lm_args,
        )

        # Parse and validate LLM response
        try:
            evaluation_result = self.OutputSchema(**response)
            return evaluation_result
        except Exception as e:
            raise ValueError(f"Failed to parse LLM response: {e}")
