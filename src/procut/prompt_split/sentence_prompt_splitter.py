import re

from procut.models import PromptTemplate, PromptTemplateBundle, PromptTemplateUnit

from .abstract_prompt_splitter import BasePromptSplitter


class SentencePromptSplitter(BasePromptSplitter):
    """
    Splits the input text into a list of PromptUnit objects, each representing a sentence.

    Attributes:
        None
    """

    def split(self, prompt_template: PromptTemplate) -> PromptTemplateBundle:
        """
        Splits the input text into a list of PromptUnit objects, each containing a sentence.

        Args:
            text (str): The input text to be split into sentences.

        Returns:
            list[PromptUnit]: A list of PromptUnit objects, each containing the content of a sentence.
        """
        if not isinstance(prompt_template, PromptTemplate):
            return self.split(PromptTemplate.from_any(prompt_template))

        sentence_pattern = re.compile(r'.+?(?:(?:[.!?]["\']?)\s+|$)', re.DOTALL)
        prompt_template_str = prompt_template.template.strip()
        matches = sentence_pattern.finditer(prompt_template_str)
        sections: list[PromptTemplateUnit] = []
        for match in matches:
            start_index: int = match.start()
            end_index: int = match.end()
            content: str = prompt_template_str[start_index:end_index]
            section = PromptTemplateUnit(template=content)
            sections.append(section)
        return PromptTemplateBundle(units=sections)

    def recover(self, prompt_template_bundle: PromptTemplateBundle) -> PromptTemplate:
        """
        Recovers the original text from a list of prompt units.

        Args:
            prompt_template_bundle (PromptTemplateBundle): The list of prompt units to be recovered.

        Returns:
            PromptTemplate: The recovered text.
        """
        return prompt_template_bundle.compile(delimiter=" ")
