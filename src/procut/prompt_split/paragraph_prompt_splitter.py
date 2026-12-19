import re
from typing import Union

from langchain_core.prompts import PromptTemplate as LCPromptTemplate

from procut.models import (
    PromptTemplate,
    PromptTemplateBundle,
    PromptTemplateUnit,
)

from .abstract_prompt_splitter import BasePromptSplitter


class ParagraphPromptSplitter(BasePromptSplitter):
    """
    Splits the text into paragraphs based on the presence of '\n\n' separators.
    """

    def split(self, prompt_template: Union[str, LCPromptTemplate, "PromptTemplate"]) -> PromptTemplateBundle:
        """
        Splits the input prompt into a list of PromptUnit objects, each representing a paragraph.

        Args:
            prompt (str): The input text to be split into paragraphs.

        Returns:
            list[PromptUnit]: A list of PromptUnit objects, each containing the content of a paragraph.
        """

        if not isinstance(prompt_template, PromptTemplate):
            return self.split(PromptTemplate.from_any(prompt_template))

        # Regex pattern to match paragraphs including the '\n\n' separators
        paragraph_pattern = re.compile(r".+?(?:\n\n|$)", re.DOTALL)
        prompt_template_str: str = prompt_template.template.strip()
        matches = paragraph_pattern.finditer(prompt_template_str)
        sections: list[PromptTemplateUnit] = []
        for match in matches:
            start_index = match.start()
            end_index = match.end()
            content = prompt_template_str[start_index:end_index]
            section = PromptTemplateUnit(template=content)
            sections.append(section)
        return PromptTemplateBundle(units=sections)
