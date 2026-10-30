from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .evidence import Chunk, tokenize


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.term_frequencies = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self.lengths = [sum(counter.values()) for counter in self.term_frequencies]
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        self.document_frequencies: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            self.document_frequencies.update(frequencies.keys())
        self.document_count = len(chunks)

    def _idf(self, term: str) -> float:
        frequency = self.document_frequencies.get(term, 0)
        return math.log(1 + (self.document_count - frequency + 0.5) / (frequency + 0.5))

    def score(self, query: str) -> list[ScoredChunk]:
        query_terms = tokenize(query)
        if not query_terms or not self.chunks:
            return [ScoredChunk(chunk, 0.0) for chunk in self.chunks]
        scores: list[ScoredChunk] = []
        for chunk, frequencies, length in zip(
            self.chunks, self.term_frequencies, self.lengths, strict=True
        ):
            value = 0.0
            length_ratio = length / self.average_length if self.average_length else 0.0
            for term in query_terms:
                term_frequency = frequencies.get(term, 0)
                numerator = term_frequency * (self.k1 + 1)
                denominator = term_frequency + self.k1 * (
                    1 - self.b + self.b * length_ratio
                )
                if denominator:
                    value += self._idf(term) * numerator / denominator
            scores.append(ScoredChunk(chunk, value))
        return sorted(
            scores,
            key=lambda item: (
                -item.score,
                item.chunk.doc_index,
                item.chunk.chunk_index,
                item.chunk.filename,
            ),
        )

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        return self.score(query)[:k]

