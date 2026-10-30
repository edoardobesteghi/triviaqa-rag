from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .config import ChunkConfig


_WORD = re.compile(r"\S+", re.UNICODE)
_TOKEN = re.compile(r"\b[\w'-]+\b", re.UNICODE)


@dataclass(frozen=True)
class Chunk:
    filename: str
    title: str
    doc_source: str
    doc_index: int
    chunk_index: int
    start_char: int
    end_char: int
    start_word: int
    end_word: int
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.filename}#{self.chunk_index}"

    def provenance(self, include_text: bool = True) -> dict:
        value = asdict(self)
        value["chunk_id"] = self.chunk_id
        if not include_text:
            value.pop("text")
        return value


def chunk_document(
    document: dict,
    doc_index: int,
    config: ChunkConfig,
) -> list[Chunk]:
    config.validate()
    text = document["text"].replace("\r\n", "\n").replace("\r", "\n")
    words = list(_WORD.finditer(text))
    if not words:
        return []
    chunks: list[Chunk] = []
    step = config.words - config.overlap
    for start_word in range(0, len(words), step):
        window = words[start_word : start_word + config.words]
        if not window:
            break
        start_char = window[0].start()
        end_char = window[-1].end()
        chunks.append(
            Chunk(
                filename=document["filename"],
                title=document.get("title", ""),
                doc_source=document.get("doc_source", ""),
                doc_index=doc_index,
                chunk_index=len(chunks),
                start_char=start_char,
                end_char=end_char,
                start_word=start_word,
                end_word=start_word + len(window),
                text=text[start_char:end_char],
            )
        )
        if start_word + len(window) >= len(words):
            break
    return chunks


def chunk_documents(documents: list[dict], config: ChunkConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc_index, document in enumerate(documents):
        chunks.extend(chunk_document(document, doc_index, config))
    return chunks


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower().strip("'-") for match in _TOKEN.finditer(text)]

