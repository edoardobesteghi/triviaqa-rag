from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType

from .config import (
    CONCISE_PROMPT_SYSTEM,
    CONCISE_PROMPT_VERSION,
    PROMPT_EVIDENCE_HEADER,
    PROMPT_SYSTEM,
    PROMPT_VERSION,
    GenerationConfig,
)
from .evidence import Chunk


PromptRenderer = Callable[[list[dict]], str]
TokenCounter = Callable[[str], int]


@dataclass(frozen=True)
class PromptSpec:
    version: str
    system: str
    evidence_header: str
    status: str

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "system": self.system,
            "evidence_header": self.evidence_header,
            "status": self.status,
        }


LEGACY_PROMPT = PromptSpec(
    version=PROMPT_VERSION,
    system=PROMPT_SYSTEM,
    evidence_header=PROMPT_EVIDENCE_HEADER,
    status="legacy-default",
)
CONCISE_PROMPT = PromptSpec(
    version=CONCISE_PROMPT_VERSION,
    system=CONCISE_PROMPT_SYSTEM,
    evidence_header=PROMPT_EVIDENCE_HEADER,
    status="locked",
)
_PROMPT_SPECS = {
    LEGACY_PROMPT.version: LEGACY_PROMPT,
    CONCISE_PROMPT.version: CONCISE_PROMPT,
}
PROMPT_SPECS = MappingProxyType(_PROMPT_SPECS)


def get_prompt_spec(version: str = PROMPT_VERSION) -> PromptSpec:
    try:
        return PROMPT_SPECS[version]
    except KeyError as exc:
        raise ValueError(f"unknown prompt version: {version}") from exc


def build_messages(
    question: str,
    condition: str,
    chunks: list[Chunk],
    prompt_version: str = PROMPT_VERSION,
) -> list[dict]:
    if condition not in {"closed_book", "rag", "oracle"}:
        raise ValueError(f"unknown condition: {condition}")
    prompt_spec = get_prompt_spec(prompt_version)
    if condition == "closed_book":
        user = f"Question: {question}\n\nAnswer:"
    else:
        blocks = [
            f"[{index}] {chunk.title or chunk.filename}: {chunk.text}"
            for index, chunk in enumerate(chunks, start=1)
        ]
        evidence = "\n\n".join(blocks) if blocks else "(none available)"
        user = (
            f"{prompt_spec.evidence_header}{evidence}\n\n"
            f"Question: {question}\n\nAnswer:"
        )
    return [
        {"role": "system", "content": prompt_spec.system},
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
    prompt_version: str = PROMPT_VERSION,
) -> tuple[str, list[Chunk], int]:
    fitted = list(chunks)
    while True:
        messages = build_messages(
            question,
            condition,
            fitted,
            prompt_version=prompt_version,
        )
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

