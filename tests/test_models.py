# third-party imports
from langchain_core.prompts import PromptTemplate as LCPromptTemplate

# project imports
from procut import (
    Prompt,
    PromptBundle,
    PromptTemplate,
    PromptTemplateBundle,
)


def test_prompt_template():
    prompt_template = PromptTemplate(template="You are an expert in {role_domain}.")
    prompt = prompt_template.format(role_domain="medicine")
    assert prompt == "You are an expert in medicine."
    assert prompt_template.variables == ["role_domain"]

    lc_prompt_template: LCPromptTemplate = prompt_template.to_lc_prompt_template()
    assert lc_prompt_template.template == "You are an expert in {role_domain}."


def test_prompt_template_bundle():
    prompt_template_cot = PromptTemplate(template="Let's think step by step")
    prompt_template_role_playing = PromptTemplate(template="You are an expert in {role_domain}.")
    prompt_template_question = PromptTemplate(template="Here is the question {question}.")
    prompt_template_format = PromptTemplate(template="Format the text in {format}.")

    prompt_bundle = PromptTemplateBundle(
        units=[prompt_template_cot, prompt_template_role_playing, prompt_template_question, prompt_template_format]
    )
    assert len(prompt_bundle) == 4
    assert prompt_bundle.compile() == PromptTemplate(
        template="Let's think step by step\n\nYou are an expert in {role_domain}.\n\nHere is the question {question}.\n\nFormat the text in {format}."
    )


def test_prompt_bundle():
    prompt_cot = Prompt("Let's think step by step")
    prompt_role_playing = Prompt("You are an expert in medicine.")
    prompt_bundle = PromptBundle(units=[prompt_cot, prompt_role_playing])

    assert len(prompt_bundle) == 2
    assert prompt_bundle.compile() == "Let's think step by step\n\nYou are an expert in medicine."
