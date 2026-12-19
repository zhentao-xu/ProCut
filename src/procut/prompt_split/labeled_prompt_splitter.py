from procut.models import PromptTemplate, PromptTemplateBundle, PromptTemplateUnit

from .abstract_prompt_splitter import BasePromptSplitter


class LabeledPromptSplitter(BasePromptSplitter):
    """Split a template at an explicit boundary marker, by default <SPLIT>."""

    def __init__(self, split_label: str = "<SPLIT>", if_strip=True):
        super().__init__()
        self.split_label = split_label
        self.if_strip = if_strip

    def split(self, prompt_template: PromptTemplate) -> PromptTemplateBundle:
        """Return ordered segments, optionally stripping surrounding whitespace."""
        if not isinstance(prompt_template, PromptTemplate):
            return self.split(PromptTemplate.from_any(prompt_template))

        prompt_template_str: str = prompt_template.template.strip()
        prompt_template_units = prompt_template_str.split(self.split_label)

        sections: list[PromptTemplateUnit] = []
        for prompt_template_unit in prompt_template_units:
            if self.if_strip:
                prompt_template_unit = prompt_template_unit.strip()
            section = PromptTemplateUnit(template=prompt_template_unit)
            sections.append(section)
        return PromptTemplateBundle(units=sections)

    def recover(self, prompt_template_bundle: PromptTemplateBundle) -> PromptTemplate:
        return prompt_template_bundle.compile(delimiter="\n\n")
