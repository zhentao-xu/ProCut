import pytest

from procut import PromptTemplateBundle


@pytest.fixture
def test_prompt_template_bundle():
    return PromptTemplateBundle.from_any(["Role", "Instructions", "Examples", "{question}", "Format"])
