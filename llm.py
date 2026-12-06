"""The two LLM callables LoanDesk uses: prompt (str) -> text. Groq by default; tests pass fakes instead.

Counting wrappers record calls, so evals can report cost (LLM calls per application).
"""

import os


def _chat(json_mode: bool, temperature: float):
    from langchain_groq import ChatGroq
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    return ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=temperature,
                    model_kwargs=kwargs, max_retries=3)


def groq_json():
    """Extraction: JSON mode, temperature 0."""
    chat = _chat(True, 0)
    return lambda prompt: chat.invoke(prompt).content


def groq_text():
    """The memo: plain text, low temperature (factual writing, not creative)."""
    chat = _chat(False, 0.2)
    return lambda prompt: chat.invoke(prompt).content


class Counted:
    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def __call__(self, prompt):
        self.calls += 1
        return self.fn(prompt)
