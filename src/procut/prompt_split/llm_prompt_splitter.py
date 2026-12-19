from procut.models import (
    LMConfig,
    PromptTemplate,
    PromptTemplateBundle,
    PromptTemplateUnit,
)
from procut.prompt_split.abstract_prompt_splitter import BasePromptSplitter
from procut.utils import invoke_llm

PROMPT_SPLIT_PROMPT: str = """
Here is the existing prompt you need to split into!

<prompt_start_below (this is not part of prompt)>
{current_prompt}
<prompt_end_above (this is not part of prompt)>

Instructions:
1. Split the prompt into **AT MOST** {max_units} units.
2. Each unit should ideally represent a complete sentence or paragraph that preserves the original meaning.
3. Try to make each unit of similar length, e.g. don't have one unit be short while another is long, ensuring output size is consistent whenever possible.

Ensure:
1. No overlap between units.
2. No missing information from the original prompt.
3. Units can be concatenated to reconstruct the original prompt exactly.
4. No modifications, including punctuation, to the original content.
5. Placeholders (curly braces) must remain intact and within a single unit.
6. Logically-related content should be grouped together (again, you don't need to split the prompt into maximum number of units {max_units} if it doesn't make sense).

Example 1:
    Original prompt: "Please answer the following question <question>{{question}}</question>."
    Result: {{"units": [{{"template": "Please answer the following question <question>{{question}}</question>."}}]}}

Example 2:
    Original prompt: "Please answer the following question <question>{{question}}</question>.   Please provide your answer in the following format: <format>{{format}}</format>."
    Result: {{"units": [{{"template": "Please answer the following question <question>{{question}}</question>."}}, {{"template": "Please provide your answer in the following format: <format>{{format}}</format>."}}]}}

Please return the result in the following format:
{{
    "rationale": str
    "units": [
        {{
            "template": "unit 1 template"
        }},
        {{
            "template": "unit 2 template"
        }},
        ...
    ]
}}
Make sure this is a valid JSON object. Keep the original placeholders, including their curly braces.
"""


class LLMPromptSplitter(BasePromptSplitter):
    def __init__(self, llm_config: LMConfig = LMConfig(), max_units: int = 5):
        super().__init__()
        self.llm_config = llm_config
        self.max_units = max_units

    def split(self, prompt_template: PromptTemplate) -> PromptTemplateBundle:
        """
        Splits the text into prompt units, with retry logic on failure
        or if too many units are returned.
        """
        max_retries = 10
        for attempt in range(max_retries):
            try:
                result = invoke_llm(
                    lm_id=self.llm_config.lm_id,
                    messages=[
                        {
                            "role": "user",
                            "content": PROMPT_SPLIT_PROMPT.format(
                                current_prompt=prompt_template.template, max_units=self.max_units
                            ),
                        }
                    ],
                    system_prompt="You are good at splitting prompts into semantic units.",
                    output_type="json",
                    additional_kwargs=self.llm_config.lm_args,
                )

                units = result["units"]
                if not units:
                    raise ValueError("Expected at least one prompt unit.")
                if len(units) > self.max_units:
                    raise ValueError(f"Too many units returned: {len(units)} > {self.max_units}")

                bundle = PromptTemplateBundle(units=[PromptTemplateUnit(template=unit["template"]) for unit in units])
                if sorted(bundle.compile().variables) != sorted(prompt_template.variables):
                    raise ValueError("Splitting changed the prompt placeholders.")
                return bundle

            except (ValueError, KeyError, TypeError):
                if attempt == max_retries - 1:
                    raise ValueError("Could not split the prompt without changing its placeholders.") from None

        raise RuntimeError("No segmentation was returned.")
