from procut.models import PromptTemplate, PromptTemplateBundle, PromptTemplateUnit
from procut.prompt_split.abstract_prompt_splitter import BasePromptSplitter


class SemanticPromptSplitter(BasePromptSplitter):
    def __init__(self, number_of_chunks: int = 1):
        from langchain_experimental.text_splitter import SemanticChunker
        from langchain_openai.embeddings import OpenAIEmbeddings

        super().__init__()
        self.lc_text_splitter = SemanticChunker(OpenAIEmbeddings(), number_of_chunks=number_of_chunks)

    def split(self, prompt_template: PromptTemplate) -> PromptTemplateBundle:
        """
        Splits the text into prompt units.
        """

        if not isinstance(prompt_template, PromptTemplate):
            return self.split(PromptTemplate.from_any(prompt_template))

        docs = self.lc_text_splitter.create_documents([prompt_template.template])
        return PromptTemplateBundle(units=[PromptTemplateUnit(template=doc.page_content) for doc in docs])

    def recover(self, prompt_template_bundle: PromptTemplateBundle) -> PromptTemplate:
        """
        Recovers the original text from prompt units.
        """
        return prompt_template_bundle.compile(delimiter="\n")
