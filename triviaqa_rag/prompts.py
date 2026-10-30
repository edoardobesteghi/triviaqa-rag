from __future__ import annotations

from collections.abc import Callable

from .config import PROMPT_EVIDENCE_HEADER, PROMPT_SYSTEM, GenerationConfig
from .evidence import Chunk


PromptRenderer = Callable[[list[dict]], str]
TokenCounter = Callable[[str], int]


def build_messages(question: str, condition: str, chunks: list[Chunk]) -> list[dict]:
    if condition not in {"closed_book", "rag", "oracle"}:
        raise ValueError(f"unknown condition: {condition}")
    if condition == "closed_book":
        user = f"Question: {question}\n\nAnswer:"
    else:
        blocks = [
            f"[{index}] {chunk.title or chunk.filename}: {chunk.text}"
            for index, chunk in enumerate(chunks, start=1)
        ]
        evidence = "\n\n".join(blocks) if blocks else "(none available)"
        user = (
            f"{PROMPT_EVIDENCE_HEADER}{evidence}\n\n"
            f"Question: {question}\n\nAnswer:"
        )
    return [
        {"role": "system", "content": PROMPT_SYSTEM},
        {"role": "user", "content": user},
    ]


def _default_renderer(messages: list[dict]) -> str:
    return "\n\n".join(message["content"] for message in messages)


def fit_prompt(
    question: str,
    condition: str,
    chunks: list[Chunk],
    renderer: PromptRenderer = _default_renderer,
    token_counter: TokenCounter = len,
    generation: GenerationConfig = GenerationConfig(),
) -> tuple[str, list[Chunk], int]:
    fitted = list(chunks)
    while True:
        messages = build_messages(question, condition, fitted)
        prompt = renderer(messages)
        token_count = token_counter(prompt)
        if token_count <= generation.max_input_tokens:
            return prompt, fitted, token_count
        if fitted:
            fitted.pop()
            continue
        raise ValueError(
            f"question prompt uses {token_count} tokens, above "
            f"the input limit {generation.max_input_tokens}"
        )

