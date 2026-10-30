from __future__ import annotations

import hashlib
from pathlib import Path

from triviaqa_rag.bm25 import BM25Index
from triviaqa_rag.config import ChunkConfig, SCORER_BLOB_SHA
from triviaqa_rag.evidence import chunk_documents
from triviaqa_rag.metrics import (
    chunk_has_answer,
    question_gold,
    retrieval_hits,
    score_prediction,
)


def test_chunking_is_deterministic_and_overlaps() -> None:
    documents = [{"filename": "a.txt", "title": "A", "doc_source": "Wikipedia", "text": "one two three four five six seven"}]
    config = ChunkConfig(words=4, overlap=2)
    first = chunk_documents(documents, config)
    second = chunk_documents(documents, config)
    assert first == second
    assert [chunk.text for chunk in first] == [
        "one two three four",
        "three four five six",
        "five six seven",
    ]
    assert first[0].start_char == 0
    assert first[1].start_word == 2


def test_bm25_ranks_relevant_document_first() -> None:
    documents = [
        {"filename": "a.txt", "title": "", "doc_source": "", "text": "Ada Lovelace wrote engine notes"},
        {"filename": "b.txt", "title": "", "doc_source": "", "text": "Barcelona is in Spain"},
    ]
    chunks = chunk_documents(documents, ChunkConfig(words=50, overlap=0))
    ranked = BM25Index(chunks).search("Who wrote Ada notes?", 2)
    assert ranked[0].chunk.filename == "a.txt"


def test_official_alias_normalization_controls_recall_and_scores(
    fixtures_dir: Path,
) -> None:
    import json

    question = json.loads((fixtures_dir / "tiny_train.json").read_text())["Data"][0]
    documents = [
        {
            "filename": "a.txt",
            "title": "Ada",
            "doc_source": "Wikipedia",
            "text": "Augusta Ada King wrote the notes.",
        }
    ]
    chunks = chunk_documents(documents, ChunkConfig(words=50, overlap=0))
    assert question_gold(question) == ["ada lovelace", "augusta ada king", "ada lovelace"]
    assert chunk_has_answer(chunks[0], question_gold(question))
    assert retrieval_hits(question, chunks) == (True, True, True, [1])
    assert score_prediction(question, "The Ada Lovelace.") == (1.0, 1.0)


def test_vendored_official_scorer_matches_upstream_git_blob() -> None:
    path = (
        Path(__file__).parents[1]
        / "triviaqa_rag/vendor/triviaqa/evaluation/triviaqa_evaluation.py"
    )
    content = path.read_bytes()
    git_blob = hashlib.sha1(
        f"blob {len(content)}\0".encode("ascii") + content
    ).hexdigest()
    assert git_blob == SCORER_BLOB_SHA

