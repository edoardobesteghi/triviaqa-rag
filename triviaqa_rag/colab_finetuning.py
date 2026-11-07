from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tarfile
import tempfile
import zipfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


BUNDLE_SCHEMA_VERSION = 1
PROTOCOL_VERSION = "triviaqa-qwen3-qlora-pilot-v1"
PORTABLE_COLAB_FILES = (
    "scripts/colab_qlora_resume.py",
    "scripts/colab_checkpoint_smoke.py",
)
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
TOKENIZER_REPO = MODEL_ID
TRAIN_SEED = 42
TRAIN_LIMIT = 1_000
VALIDATION_OFFSET = 0
VALIDATION_LIMIT = 100
RAG_K = 5
CHUNK_WORDS = 140
CHUNK_OVERLAP = 40
MAX_CONTEXT_WORDS = 1_100
SEQUENCE_BUDGET = 1_536
MAX_NEW_TOKENS = 24
PROMPT_SYSTEM = (
    "Answer the trivia question with only the shortest answer phrase that "
    "identifies the answer (a name, place, date, number, or title). Do not repeat "
    "the question. Do not write a full sentence, explanation, prefix, or label. "
    "If evidence is provided, use it when it answers the question. Formatting "
    "examples: Q: What is 2 + 2? A: 4; Q: What color is a clear daytime sky? "
    "A: Blue."
)
PROMPT_VERSION = "triviaqa-short-answer-v1"
PROMPT_EVIDENCE_HEADER = (
    "Use the supplied evidence. Evidence may be incomplete.\n\nEvidence:\n"
)
TRAIN_ARMS = ("natural_noisy", "lexical_clean")
TOKENIZER_ALLOWED_FILENAMES = {
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
}

ARCHIVE_SHA256 = (
    "ef94fac6db0541e5bb5b27020d067a8b13b1c1ffc52717e836832e02aaed87b9"
)
ARCHIVE_BYTES = 2_665_779_500
TRAIN_SOURCE_MEMBER = "qa/wikipedia-train.json"
TEST_SOURCE_MEMBER = "qa/verified-wikipedia-dev.json"
VALIDATION_COUNT = 7_900

SCORER_REPO = "https://github.com/mandarjoshi90/triviaqa"
SCORER_REVISION = "51b53595131828a00a1fed09cca9c87f512090e2"
SCORER_FILE = "evaluation/triviaqa_evaluation.py"
SCORER_FILE_SHA256 = (
    "51785a3bc2e02a8f1ebf9db3aa18834c6a5daa5089ee5d435c99e0babf4be682"
)
SCORER_BLOB_SHA1 = "b67ffcda2fc1af0616a427dc3280aa4189aef7db"

PACKAGE_PINS = {
    "transformers": "5.22.1",
    "peft": "0.20.0",
    "accelerate": "1.15.0",
    "bitsandbytes": "0.50.2",
    "safetensors": "0.8.0",
}

_WORD = re.compile(r"\S+", re.UNICODE)
_TOKEN = re.compile(r"\b[\w'-]+\b", re.UNICODE)


class ColabPreparationError(RuntimeError):
    """Raised when source data or a portable bundle violates the contract."""


class CheckpointMismatch(RuntimeError):
    """Raised when a checkpoint belongs to different data or training inputs."""


class SequenceBudgetError(ValueError):
    """Raised when an example exceeds its exact token budget."""


@dataclass(frozen=True)
class Chunk:
    filename: str
    title: str
    doc_source: str
    doc_index: int
    chunk_index: int
    start_word: int
    end_word: int
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.filename}#{self.chunk_index}"

    def as_record(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "filename": self.filename,
            "title": self.title,
            "doc_source": self.doc_source,
            "doc_index": self.doc_index,
            "chunk_index": self.chunk_index,
            "start_word": self.start_word,
            "end_word": self.end_word,
            "text": self.text,
        }


@dataclass(frozen=True)
class RankedChunk:
    chunk: Chunk
    score: float


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
            )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ColabPreparationError(
                    f"{path}: invalid JSON on line {line_number}"
                ) from exc
            if not isinstance(value, dict):
                raise ColabPreparationError(
                    f"{path}: line {line_number} is not an object"
                )
            rows.append(value)
    return rows


def selection_key(question_id: str, seed: int = TRAIN_SEED) -> str:
    return hashlib.sha256(
        f"{seed}\0{question_id}".encode("utf-8")
    ).hexdigest()


def select_training_questions(
    questions: list[dict],
    limit: int = TRAIN_LIMIT,
    seed: int = TRAIN_SEED,
) -> list[dict]:
    if limit <= 0 or limit > len(questions):
        raise ColabPreparationError(
            f"training limit {limit} must be in [1, {len(questions)}]"
        )
    ids = [question.get("QuestionId") for question in questions]
    if any(not isinstance(qid, str) or not qid for qid in ids):
        raise ColabPreparationError("training questions have a missing id")
    if len(ids) != len(set(ids)):
        raise ColabPreparationError("training split contains duplicate ids")
    selected = sorted(
        questions,
        key=lambda question: (
            selection_key(question["QuestionId"], seed),
            question["QuestionId"],
        ),
    )[:limit]
    return selected


def validate_split_selection(
    validation_questions: list[dict],
    training_questions: list[dict],
    validation_offset: int = VALIDATION_OFFSET,
    validation_limit: int = VALIDATION_LIMIT,
) -> tuple[list[dict], list[dict]]:
    if validation_offset < 0 or validation_limit <= 0:
        raise ColabPreparationError("validation slice must have a nonnegative offset and positive limit")
    end = validation_offset + validation_limit
    if end > len(validation_questions):
        raise ColabPreparationError(
            f"validation[{validation_offset}:{end}] exceeds "
            f"{len(validation_questions)} questions"
        )
    development = validation_questions[validation_offset:end]
    validation_ids = [question.get("QuestionId") for question in development]
    training_ids = [question.get("QuestionId") for question in training_questions]
    if None in validation_ids or None in training_ids:
        raise ColabPreparationError("selected questions contain a missing id")
    if len(validation_ids) != len(set(validation_ids)):
        raise ColabPreparationError("validation slice contains duplicate ids")
    overlap = set(validation_ids) & set(training_ids)
    if overlap:
        raise ColabPreparationError(
            f"training and validation overlap: {sorted(overlap)[:5]}"
        )
    return development, training_questions


def chunk_document(
    document: dict,
    doc_index: int,
    words: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    if words <= 0 or overlap < 0 or overlap >= words:
        raise ValueError("chunk size must be positive and overlap in [0, size)")
    text = str(document["text"]).replace("\r\n", "\n").replace("\r", "\n")
    matches = list(_WORD.finditer(text))
    chunks: list[Chunk] = []
    step = words - overlap
    for start_word in range(0, len(matches), step):
        window = matches[start_word : start_word + words]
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
                start_word=start_word,
                end_word=start_word + len(window),
                text=text[start_char:end_char],
            )
        )
        if start_word + len(window) >= len(matches):
            break
    return chunks


def chunk_documents(documents: list[dict]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc_index, document in enumerate(documents):
        chunks.extend(chunk_document(document, doc_index))
    return chunks


def tokenize(text: str) -> list[str]:
    return [
        match.group(0).lower().strip("'-")
        for match in _TOKEN.finditer(text)
    ]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("BM25 requires at least one chunk")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.term_frequencies = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self.lengths = [sum(counter.values()) for counter in self.term_frequencies]
        self.average_length = sum(self.lengths) / len(self.lengths)
        self.document_frequencies: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            self.document_frequencies.update(frequencies.keys())
        self.document_count = len(chunks)

    def _idf(self, term: str) -> float:
        frequency = self.document_frequencies.get(term, 0)
        return math.log(
            1 + (self.document_count - frequency + 0.5) / (frequency + 0.5)
        )

    def search(self, query: str, k: int) -> list[RankedChunk]:
        if k <= 0:
            raise ValueError("retrieval k must be positive")
        query_terms = tokenize(query)
        scored: list[RankedChunk] = []
        for chunk, frequencies, length in zip(
            self.chunks,
            self.term_frequencies,
            self.lengths,
            strict=True,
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
            scored.append(RankedChunk(chunk, value))
        return sorted(
            scored,
            key=lambda item: (
                -item.score,
                item.chunk.doc_index,
                item.chunk.chunk_index,
                item.chunk.filename,
            ),
        )[:k]


def evidence_refs(question: dict) -> list[dict]:
    references: list[dict] = []
    seen: set[str] = set()
    for field in ("EntityPages", "SearchResults"):
        for page in question.get(field, []):
            filename = page.get("Filename")
            if filename and filename not in seen:
                item = dict(page)
                item["source_list"] = field
                references.append(item)
                seen.add(filename)
    return references


def safe_archive_member_name(filename: str) -> str:
    path = PurePosixPath(filename)
    if path.is_absolute() or ".." in path.parts:
        raise ColabPreparationError(f"unsafe evidence filename: {filename}")
    member = path.as_posix()
    return member if member.startswith("evidence/") else f"evidence/wikipedia/{member}"


def load_selected_documents(
    archive_path: Path,
    questions: list[dict],
) -> dict[str, str]:
    wanted: dict[str, str] = {}
    for question in questions:
        for reference in evidence_refs(question):
            filename = reference["Filename"]
            wanted[safe_archive_member_name(filename)] = filename
    found: dict[str, str] = {}
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            filename = wanted.get(member.name)
            if filename is None:
                continue
            if not member.isfile():
                raise ColabPreparationError(
                    f"archive member is not a regular file: {member.name}"
                )
            source = archive.extractfile(member)
            if source is None:
                raise ColabPreparationError(
                    f"cannot read archive member: {member.name}"
                )
            with source:
                found[filename] = source.read().decode("utf-8", errors="replace")
            if len(found) == len(wanted):
                break
    missing = sorted(set(wanted.values()) - set(found))
    if missing:
        raise ColabPreparationError(
            f"archive is missing {len(missing)} referenced evidence files; "
            f"first: {missing[:5]}"
        )
    return found


def documents_for_question(
    question: dict,
    document_text: dict[str, str],
) -> list[dict]:
    documents = []
    for reference in evidence_refs(question):
        filename = reference["Filename"]
        documents.append(
            {
                "filename": filename,
                "title": reference.get("Title", ""),
                "doc_source": reference.get("DocSource", ""),
                "text": document_text[filename],
            }
        )
    return documents


def build_messages(question_text: str, chunks: list[Chunk]) -> list[dict]:
    blocks = [
        f"[{index}] {chunk.title or chunk.filename}: {chunk.text}"
        for index, chunk in enumerate(chunks, start=1)
    ]
    evidence = "\n\n".join(blocks) if blocks else "(none available)"
    user = (
        f"{PROMPT_EVIDENCE_HEADER}{evidence}\n\n"
        f"Question: {question_text}\n\nAnswer:"
    )
    return [
        {"role": "system", "content": PROMPT_SYSTEM},
        {"role": "user", "content": user},
    ]


def fit_chunks_by_words(
    chunks: list[Chunk],
    max_words: int = MAX_CONTEXT_WORDS,
) -> tuple[list[Chunk], list[str]]:
    included: list[Chunk] = []
    used = 0
    for chunk in chunks:
        length = len(_WORD.findall(chunk.text))
        if used + length > max_words:
            return included, [item.chunk_id for item in chunks[len(included) :]]
        included.append(chunk)
        used += length
    return included, []


def answer_aliases(question: dict) -> list[str]:
    aliases = list(question["Answer"]["NormalizedAliases"])
    aliases.extend(question["Answer"].get("HumanAnswers", []))
    return list(dict.fromkeys(aliases))


def normalize_answer_text(value: str) -> str:
    value = value.lower().replace("_", " ")
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def chunk_has_alias(chunk: Chunk, aliases: list[str]) -> bool:
    normalized = normalize_answer_text(chunk.text)
    for alias in aliases:
        alias = normalize_answer_text(alias)
        if alias and re.search(rf"(?:^| ){re.escape(alias)}(?: |$)", normalized):
            return True
    return False


def apply_chat_template_ids(
    tokenizer: Any,
    messages: list[dict],
    *,
    add_generation_prompt: bool,
) -> list[int]:
    tokenized = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    if isinstance(tokenized, Mapping) or hasattr(tokenized, "keys"):
        tokenized = tokenized["input_ids"]
    if (
        isinstance(tokenized, list)
        and tokenized
        and isinstance(tokenized[0], list)
    ):
        tokenized = tokenized[0]
    return [int(token) for token in tokenized]


def prompt_token_count(
    tokenizer: Any,
    messages: list[dict],
) -> int:
    return len(
        apply_chat_template_ids(
            tokenizer,
            messages,
            add_generation_prompt=True,
        )
    )


def build_validation_prompt(
    question: dict,
    source_index: int,
    document_text: dict[str, str],
    tokenizer: Any | None = None,
    max_input_tokens: int = SEQUENCE_BUDGET - MAX_NEW_TOKENS,
) -> tuple[dict, dict]:
    # Retrieval and the prompt record are completed before answer_aliases is
    # used for the diagnostic below; gold labels cannot affect supplied context.
    documents = documents_for_question(question, document_text)
    chunks = chunk_documents(documents)
    ranked = BM25Index(chunks).search(question["QuestionText"], RAG_K)
    candidates = [item.chunk for item in ranked]
    selected, _word_dropped = fit_chunks_by_words(candidates)
    while selected:
        messages = build_messages(question["QuestionText"], selected)
        if tokenizer is None:
            break
        if prompt_token_count(tokenizer, messages) <= max_input_tokens:
            break
        selected.pop()
    dropped = [
        chunk.chunk_id
        for chunk in candidates
        if chunk.chunk_id not in {item.chunk_id for item in selected}
    ]
    messages = build_messages(question["QuestionText"], selected)
    input_tokens = (
        prompt_token_count(tokenizer, messages)
        if tokenizer is not None
        else None
    )
    if input_tokens is not None and input_tokens > max_input_tokens:
        raise ColabPreparationError(
            f"validation prompt {question['QuestionId']} needs {input_tokens} "
            f"tokens with no evidence, above {max_input_tokens}"
        )
    prompt_record = {
        "question_id": question["QuestionId"],
        "source_split": "validation",
        "source_index": source_index,
        "messages": messages,
        "retrieved_chunk_ids": [item.chunk.chunk_id for item in ranked],
        "supplied_chunk_ids": [chunk.chunk_id for chunk in selected],
        "dropped_for_budget": dropped,
        "input_tokens": input_tokens,
        "input_token_limit": max_input_tokens,
        "fitting_method": (
            "exact Qwen chat-template tokens; drop trailing ranked chunks"
            if tokenizer is not None
            else "word budget only; exact token audit unavailable"
        ),
        "prompt_sha256": stable_hash(messages),
    }
    diagnostic = {
        "question_id": question["QuestionId"],
        "retrieved_chunk_ids": [item.chunk.chunk_id for item in ranked],
        "retrieved_chunks": [
            {
                **item.chunk.as_record(),
                "score": item.score,
                "lexical_alias_hit": chunk_has_alias(
                    item.chunk,
                    answer_aliases(question),
                ),
            }
            for item in ranked
        ],
        "lexical_alias_recall_at_1": any(
            chunk_has_alias(item.chunk, answer_aliases(question))
            for item in ranked[:1]
        ),
        "lexical_alias_recall_at_5": any(
            chunk_has_alias(item.chunk, answer_aliases(question))
            for item in ranked[:5]
        ),
        "supplied_chunk_ids": [chunk.chunk_id for chunk in selected],
        "dropped_chunk_ids": dropped,
        "support_status": "weak lexical alias screen; not human-verified",
    }
    return prompt_record, diagnostic


def _fit_training_arm(
    question_text: str,
    target: str,
    ranked_chunks: list[Chunk],
    tokenizer: Any | None,
    max_length: int,
) -> tuple[dict, dict | None, list[str], str]:
    candidates, _word_dropped = fit_chunks_by_words(ranked_chunks)
    selected = list(candidates)
    while True:
        messages = build_messages(question_text, selected)
        if tokenizer is None:
            return messages, None, [
                chunk.chunk_id
                for chunk in ranked_chunks
                if chunk.chunk_id not in {item.chunk_id for item in selected}
            ], "unverified"
        try:
            encoded = build_answer_only_tokenization(
                tokenizer,
                messages,
                target,
                max_length=max_length,
            )
        except SequenceBudgetError:
            if not selected:
                raise
            selected.pop()
            continue
        return messages, encoded, [
            chunk.chunk_id
            for chunk in ranked_chunks
            if chunk.chunk_id not in {item.chunk_id for item in selected}
        ], "exact_fit"


def build_training_example(
    question: dict,
    source_index: int,
    document_text: dict[str, str],
    tokenizer: Any | None = None,
    max_length: int = SEQUENCE_BUDGET,
) -> dict:
    documents = documents_for_question(question, document_text)
    chunks = chunk_documents(documents)
    aliases = answer_aliases(question)
    ranked = BM25Index(chunks).search(question["QuestionText"], len(chunks))
    ranked_noisy = [item.chunk for item in ranked[:RAG_K]]
    ranked_clean = [
        item.chunk
        for item in ranked
        if chunk_has_alias(item.chunk, aliases)
    ][:RAG_K]
    noisy_messages, noisy_encoding, noisy_dropped, noisy_status = (
        _fit_training_arm(
            question["QuestionText"],
            question["Answer"]["Value"],
            ranked_noisy,
            tokenizer,
            max_length,
        )
    )
    clean_messages, clean_encoding, clean_dropped, clean_status = (
        _fit_training_arm(
            question["QuestionText"],
            question["Answer"]["Value"],
            ranked_clean,
            tokenizer,
            max_length,
        )
    )
    supplied_by_id = {
        arm: {
            chunk_id
            for chunk_id in (
                noisy_dropped
                if arm == "noisy"
                else clean_dropped
            )
        }
        for arm in ("noisy", "clean")
    }
    noisy_supplied = [
        chunk
        for chunk in ranked_noisy
        if chunk.chunk_id not in supplied_by_id["noisy"]
    ]
    clean_supplied = [
        chunk
        for chunk in ranked_clean
        if chunk.chunk_id not in supplied_by_id["clean"]
    ]
    return {
        "question_id": question["QuestionId"],
        "source_split": "train",
        "source_index": source_index,
        "question": question["QuestionText"],
        "target": question["Answer"]["Value"],
        "accepted_answers": aliases,
        "noisy_messages": noisy_messages,
        "clean_messages": clean_messages,
        "noisy_contexts": [chunk.as_record() for chunk in noisy_supplied],
        "clean_contexts": [chunk.as_record() for chunk in clean_supplied],
        "noisy_supplied_chunk_ids": [
            chunk.chunk_id for chunk in noisy_supplied
        ],
        "clean_supplied_chunk_ids": [
            chunk.chunk_id for chunk in clean_supplied
        ],
        "noisy_input_tokens": (
            len(noisy_encoding["input_ids"])
            if noisy_encoding is not None
            else None
        ),
        "clean_input_tokens": (
            len(clean_encoding["input_ids"])
            if clean_encoding is not None
            else None
        ),
        "noisy_answer_label_tokens": (
            sum(label != -100 for label in noisy_encoding["labels"])
            if noisy_encoding is not None
            else None
        ),
        "clean_answer_label_tokens": (
            sum(label != -100 for label in clean_encoding["labels"])
            if clean_encoding is not None
            else None
        ),
        "noisy_fit_status": noisy_status,
        "clean_fit_status": clean_status,
        "noisy_lexical_alias_support": any(
            chunk_has_alias(chunk, aliases) for chunk in noisy_supplied
        ),
        "clean_lexical_alias_support": any(
            chunk_has_alias(chunk, aliases) for chunk in clean_supplied
        ),
        "clean_has_context": bool(clean_supplied),
        "noisy_dropped_for_budget": noisy_dropped,
        "clean_dropped_for_budget": clean_dropped,
        "support_status": "weak lexical alias screen; not human-verified",
        "construction_policy": (
            "BM25 over the question's original EntityPages/SearchResults; "
            "natural_noisy uses top-5 query-only chunks, lexical_clean uses "
            "up to five alias-hit chunks for the same question id"
        ),
    }


def build_answer_only_tokenization(
    tokenizer: Any,
    messages: list[dict],
    target: str,
    max_length: int = SEQUENCE_BUDGET,
) -> dict:
    prompt_ids = apply_chat_template_ids(
        tokenizer,
        messages,
        add_generation_prompt=True,
    )
    completed_ids = apply_chat_template_ids(
        tokenizer,
        [*messages, {"role": "assistant", "content": target}],
        add_generation_prompt=False,
    )
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        raise ValueError("tokenizer has no EOS token")
    answer_offsets = [
        index
        for index, token_id in enumerate(
            completed_ids[len(prompt_ids) :],
            start=len(prompt_ids),
        )
        if token_id == eos_token_id
    ]
    if answer_offsets:
        completed_ids = completed_ids[: answer_offsets[0] + 1]
    else:
        completed_ids.append(eos_token_id)
    if len(completed_ids) > max_length:
        raise SequenceBudgetError(
            f"training example uses {len(completed_ids)} tokens, above {max_length}"
        )
    if completed_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template completion does not preserve the prompt prefix")
    labels = [-100] * len(prompt_ids) + completed_ids[len(prompt_ids) :]
    if not any(label != -100 for label in labels):
        raise ValueError("answer-only tokenization produced no supervised tokens")
    if labels[-1] == -100:
        raise ValueError("answer EOS is not supervised")
    return {
        "input_ids": completed_ids,
        "attention_mask": [1] * len(completed_ids),
        "labels": labels,
    }


def make_padded_batch(features: list[dict], pad_token_id: int) -> dict:
    if not features:
        raise ValueError("cannot collate an empty batch")
    width = max(len(feature["input_ids"]) for feature in features)
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    labels: list[list[int]] = []
    for feature in features:
        padding = width - len(feature["input_ids"])
        input_ids.append(feature["input_ids"] + [pad_token_id] * padding)
        attention_mask.append(feature["attention_mask"] + [0] * padding)
        labels.append(feature["labels"] + [-100] * padding)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def checkpoint_fingerprint(value: dict) -> str:
    required = {
        "bundle_sha256",
        "model_id",
        "model_revision",
        "package_versions",
        "arm",
        "seed",
        "train_ids_sha256",
        "protocol_sha256",
        "settings",
    }
    missing = required - value.keys()
    if missing:
        raise ValueError(f"checkpoint fingerprint is missing {sorted(missing)}")
    return stable_hash(value)


def require_checkpoint_compatible(stored: dict, current: dict) -> str:
    expected = checkpoint_fingerprint(current)
    observed = stored.get("fingerprint")
    if observed != expected:
        raise CheckpointMismatch(
            "checkpoint fingerprint does not match the current bundle, model "
            "revision, package pins, arm, seed, selected training ids, protocol "
            "or training settings"
        )
    return expected


def clean_prediction(text: str) -> str:
    text = re.sub(r"<\|[^|]+\|>", "", text).strip()
    text = re.sub(r"^(?:answer|final answer)\s*:\s*", "", text, flags=re.I)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[0] if lines else ""


def safe_extract_zip(
    archive_path: Path,
    destination: Path,
    max_members: int = 5_000,
    max_uncompressed_bytes: int = 100 * 1024 * 1024,
) -> None:
    if destination.exists() and any(destination.iterdir()):
        raise ColabPreparationError(
            f"extraction destination is not empty: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        if not members or len(members) > max_members:
            raise ColabPreparationError("bundle has an invalid member count")
        seen: set[str] = set()
        total = 0
        for member in members:
            name = member.filename
            path = PurePosixPath(name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in name
                or name in seen
            ):
                raise ColabPreparationError(f"unsafe or duplicate zip member: {name}")
            seen.add(name)
            if member.is_dir():
                continue
            mode = member.external_attr >> 16
            if mode & 0o170000 == 0o120000:
                raise ColabPreparationError(f"zip symlink is not allowed: {name}")
            total += member.file_size
            if total > max_uncompressed_bytes:
                raise ColabPreparationError("bundle exceeds uncompressed size limit")
            target = (destination / Path(*path.parts)).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ColabPreparationError(f"zip member escapes destination: {name}")
        archive.extractall(destination)


def verify_manifest_files(bundle_dir: Path, manifest_path: Path | None = None) -> dict:
    path = manifest_path or bundle_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise ColabPreparationError("unsupported bundle schema")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ColabPreparationError("bundle manifest has no file inventory")
    for relative, expected in files.items():
        item = (bundle_dir / relative).resolve()
        if not item.is_relative_to(bundle_dir.resolve()) or not item.is_file():
            raise ColabPreparationError(f"missing or unsafe bundle file: {relative}")
        if sha256_file(item) != expected:
            raise ColabPreparationError(f"bundle file hash mismatch: {relative}")
    return manifest


def _copy_scorer(source_root: Path, destination: Path) -> dict[str, str]:
    vendor_root = source_root / "triviaqa_rag/vendor"
    vendor = vendor_root / "triviaqa"
    files = [
        vendor / "evaluation/__init__.py",
        vendor / "evaluation/triviaqa_evaluation.py",
        vendor / "utils/__init__.py",
        vendor / "utils/dataset_utils.py",
        vendor / "utils/utils.py",
        vendor_root / "LICENSE-APACHE-2.0",
        vendor_root / "TRIVIAQA_NOTICE.md",
    ]
    destinations: dict[str, Path] = {}
    for source in files:
        if not source.is_file():
            raise ColabPreparationError(f"required scorer asset missing: {source}")
        relative = source.relative_to(
            vendor if source.is_relative_to(vendor) else vendor_root
        )
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        destinations[relative.as_posix()] = target
    scorer = destination / SCORER_FILE
    if sha256_file(scorer) != SCORER_FILE_SHA256:
        raise ColabPreparationError("vendored official TriviaQA scorer hash changed")
    return {
        relative: sha256_file(path)
        for relative, path in sorted(destinations.items())
    }


def _copy_tokenizer(
    tokenizer_dir: Path,
    destination: Path,
) -> dict[str, str]:
    if not tokenizer_dir.is_dir():
        raise ColabPreparationError(
            f"tokenizer directory not found: {tokenizer_dir}"
        )
    copied: dict[str, str] = {}
    for source in sorted(tokenizer_dir.rglob("*")):
        if not source.is_file():
            continue
        if source.name not in TOKENIZER_ALLOWED_FILENAMES | {"SOURCE.json"}:
            continue
        if source.is_symlink():
            raise ColabPreparationError(
                f"tokenizer source may not contain symlinks: {source}"
            )
        relative = source.relative_to(tokenizer_dir)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied[relative.as_posix()] = sha256_file(target)
    required = {"tokenizer.json", "tokenizer_config.json"}
    if not required <= copied.keys():
        raise ColabPreparationError(
            f"tokenizer directory lacks {sorted(required - copied.keys())}"
        )
    return copied


def _bundle_files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }


def _write_deterministic_zip(source_dir: Path, output_path: Path) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(
        temporary,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for path in sorted(source_dir.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(source_dir).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())
    os.replace(temporary, output_path)
    return sha256_file(output_path)


def build_bundle(
    *,
    project_root: Path,
    archive_path: Path,
    split_dir: Path,
    output_root: Path,
    train_limit: int = TRAIN_LIMIT,
    seed: int = TRAIN_SEED,
    validation_offset: int = VALIDATION_OFFSET,
    validation_limit: int = VALIDATION_LIMIT,
    tokenizer: Any | None = None,
    tokenizer_dir: Path | None = None,
    tokenizer_metadata: dict | None = None,
    overwrite: bool = False,
) -> dict:
    if tokenizer is None or tokenizer_dir is None:
        raise ColabPreparationError(
            "exact tokenizer and tokenizer directory are required for a "
            "deterministically fitted bundle"
        )
    split_manifest_path = split_dir.parent / "split_manifest.json"
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    if split_manifest.get("archive", {}).get("sha256") != ARCHIVE_SHA256:
        raise ColabPreparationError("split manifest archive checksum is not canonical")
    if archive_path.stat().st_size != ARCHIVE_BYTES:
        raise ColabPreparationError("archive byte count is not canonical")
    if sha256_file(archive_path) != ARCHIVE_SHA256:
        raise ColabPreparationError("archive SHA-256 is not canonical")
    test_metadata = split_manifest.get("split_files", {}).get("test", {})
    if test_metadata.get("count") != 318:
        raise ColabPreparationError("test count contract changed")
    for split, expected in {
        "validation": VALIDATION_COUNT,
        "train": 53_988,
    }.items():
        metadata = split_manifest.get("split_files", {}).get(split, {})
        path = split_dir / f"{split}.jsonl"
        if metadata.get("count") != expected:
            raise ColabPreparationError(f"{split} count contract changed")
        if metadata.get("sha256") != sha256_file(path):
            raise ColabPreparationError(f"{split} file hash contract changed")

    validation = read_jsonl(split_dir / "validation.jsonl")
    training = read_jsonl(split_dir / "train.jsonl")
    sample = select_training_questions(training, train_limit, seed)
    development, sample = validate_split_selection(
        validation,
        sample,
        validation_offset,
        validation_limit,
    )
    source_index_by_id = {
        question["QuestionId"]: index for index, question in enumerate(training)
    }
    selected_train = [
        {
            "question": question,
            "source_index": VALIDATION_COUNT + source_index_by_id[question["QuestionId"]],
        }
        for question in sample
    ]
    validation_selected = [
        {"question": question, "source_index": validation_offset + index}
        for index, question in enumerate(development)
    ]
    all_questions = [
        item["question"] for item in validation_selected
    ] + [item["question"] for item in selected_train]
    document_text = load_selected_documents(archive_path, all_questions)

    validation_rows = []
    diagnostics = []
    for item in validation_selected:
        prompt, diagnostic = build_validation_prompt(
            item["question"],
            item["source_index"],
            document_text,
            tokenizer=tokenizer,
        )
        validation_rows.append(prompt)
        diagnostics.append(diagnostic)
    answer_rows = []
    train_rows = []
    for item in validation_selected:
        question = item["question"]
        answer_rows.append(
            {
                "question_id": question["QuestionId"],
                "source_split": "validation",
                "source_index": item["source_index"],
                "accepted_answers": answer_aliases(question),
                "answer_object": question["Answer"],
            }
        )
    for item in selected_train:
        train_rows.append(
            build_training_example(
                item["question"],
                item["source_index"],
                document_text,
                tokenizer=tokenizer,
            )
        )

    validation_ids = {row["question_id"] for row in validation_rows}
    train_ids = {row["question_id"] for row in train_rows}
    if validation_ids & train_ids:
        raise ColabPreparationError("generated bundle contains split overlap")

    bundle_dir = output_root / "triviaqa_colab_bundle"
    zip_path = output_root / "triviaqa_colab_bundle.zip"
    if bundle_dir.exists() and any(bundle_dir.iterdir()) and not overwrite:
        raise ColabPreparationError(
            f"bundle directory already exists; pass --overwrite: {bundle_dir}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="triviaqa-colab-bundle-", dir=output_root))
    try:
        write_jsonl(staging / "validation_prompts.jsonl", validation_rows)
        write_jsonl(staging / "validation_answers.jsonl", answer_rows)
        write_jsonl(staging / "validation_retrieval.jsonl", diagnostics)
        write_jsonl(staging / "train_examples.jsonl", train_rows)
        shutil.copy2(
            project_root / "triviaqa_rag/colab_finetuning.py",
            staging / "colab_finetuning.py",
        )
        for relative in PORTABLE_COLAB_FILES:
            source = project_root / relative
            if not source.is_file():
                raise ColabPreparationError(
                    f"required portable Colab file missing: {relative}"
                )
            shutil.copy2(source, staging / source.name)
        scorer_files = _copy_scorer(project_root, staging / "scorer")
        tokenizer_files = (
            _copy_tokenizer(tokenizer_dir, staging / "tokenizer")
            if tokenizer_dir is not None
            else {}
        )
        prompt_hashes = {
            row["question_id"]: row["prompt_sha256"] for row in validation_rows
        }
        prompts_fingerprint = stable_hash(prompt_hashes)
        train_ids_fingerprint = stable_hash(
            [row["question_id"] for row in train_rows]
        )
        protocol = {
            "protocol_version": PROTOCOL_VERSION,
            "model_id": MODEL_ID,
            "model_revision": (
                tokenizer_metadata.get("revision")
                if tokenizer_metadata
                else None
            ),
            "model_revision_policy": (
                "pinned at bundle preparation and reused by the notebook"
            ),
            "tokenizer": {
                "repo_id": TOKENIZER_REPO,
                "metadata": tokenizer_metadata or {},
                "files": tokenizer_files,
                "length_fit_status": (
                    "exact" if tokenizer is not None else "unverified"
                ),
            },
            "package_pins": PACKAGE_PINS,
            "seed": seed,
            "sequence_budget": SEQUENCE_BUDGET,
            "max_new_tokens": MAX_NEW_TOKENS,
            "decoding": "greedy",
            "chunk_words": CHUNK_WORDS,
            "chunk_overlap": CHUNK_OVERLAP,
            "rag_k": RAG_K,
            "training_arms": list(TRAIN_ARMS),
            "prompt": {
                "version": PROMPT_VERSION,
                "system": PROMPT_SYSTEM,
                "evidence_header": PROMPT_EVIDENCE_HEADER,
                "sha256": stable_hash(
                    {
                        "version": PROMPT_VERSION,
                        "system": PROMPT_SYSTEM,
                        "evidence_header": PROMPT_EVIDENCE_HEADER,
                    }
                ),
            },
            "data_boundary": {
                "training": "original split train (wikipedia-train.json[7900:])",
                "validation": (
                    f"validation[{validation_offset}:"
                    f"{validation_offset + validation_limit}], already exposed development"
                ),
                "test_accessed": False,
                "confirmation_reserve_accessed": False,
            },
            "support_interpretation": (
                "A lexical alias hit is a weak automatic screen and is not "
                "human-verified evidence sufficiency."
            ),
            "scorer": {
                "repo": SCORER_REPO,
                "revision": SCORER_REVISION,
                "file": SCORER_FILE,
                "sha256": SCORER_FILE_SHA256,
                "git_blob_sha1": SCORER_BLOB_SHA1,
            },
        }
        source_summary = {
            "archive_path_name": archive_path.name,
            "archive_bytes": ARCHIVE_BYTES,
            "archive_sha256": ARCHIVE_SHA256,
            "split_manifest_sha256": sha256_file(split_manifest_path),
            "validation_file_sha256": sha256_file(split_dir / "validation.jsonl"),
            "train_file_sha256": sha256_file(split_dir / "train.jsonl"),
            "source_members": {
                "train": TRAIN_SOURCE_MEMBER,
                "test": TEST_SOURCE_MEMBER,
            },
            "selection": {
                "validation": (
                    f"original validation[{validation_offset}:"
                    f"{validation_offset + validation_limit}]"
                ),
                "training": (
                    "stable SHA-256 sampling without replacement from the original "
                    "train split"
                ),
                "seed": seed,
                "train_limit": train_limit,
                "train_ids_sha256": train_ids_fingerprint,
                "prompt_hashes_sha256": prompts_fingerprint,
            },
        }
        atomic_write_json(staging / "protocol.json", protocol)
        atomic_write_json(staging / "source_summary.json", source_summary)
        atomic_write_json(staging / "scorer/files.json", scorer_files)
        summary = {
            "validation_questions": len(validation_rows),
            "training_questions": len(train_rows),
            "validation_input_tokens_min": min(
                row["input_tokens"] for row in validation_rows
            ),
            "validation_input_tokens_max": max(
                row["input_tokens"] for row in validation_rows
            ),
            "validation_fit_dropped_questions": sum(
                bool(row["dropped_for_budget"]) for row in validation_rows
            ),
            "training_noisy_input_tokens_min": min(
                row["noisy_input_tokens"] for row in train_rows
            ),
            "training_noisy_input_tokens_max": max(
                row["noisy_input_tokens"] for row in train_rows
            ),
            "training_clean_input_tokens_min": min(
                row["clean_input_tokens"] for row in train_rows
            ),
            "training_clean_input_tokens_max": max(
                row["clean_input_tokens"] for row in train_rows
            ),
            "training_token_fit_dropped_questions_noisy": sum(
                bool(row["noisy_dropped_for_budget"]) for row in train_rows
            ),
            "training_token_fit_dropped_questions_clean": sum(
                bool(row["clean_dropped_for_budget"]) for row in train_rows
            ),
            "train_noisy_lexical_alias_support": sum(
                row["noisy_lexical_alias_support"] for row in train_rows
            ),
            "train_clean_has_context": sum(
                row["clean_has_context"] for row in train_rows
            ),
            "validation_lexical_alias_recall_at_1": (
                sum(row["lexical_alias_recall_at_1"] for row in diagnostics)
                / len(diagnostics)
            ),
            "validation_lexical_alias_recall_at_5": (
                sum(row["lexical_alias_recall_at_5"] for row in diagnostics)
                / len(diagnostics)
            ),
            "validation_dropped_for_budget": sum(
                bool(row["dropped_for_budget"]) for row in validation_rows
            ),
            "train_noisy_dropped_for_budget": sum(
                bool(row["noisy_dropped_for_budget"]) for row in train_rows
            ),
            "train_clean_dropped_for_budget": sum(
                bool(row["clean_dropped_for_budget"]) for row in train_rows
            ),
            "split_overlap_count": len(validation_ids & train_ids),
            "lexical_support_status": (
                "weak alias screening only; not human-verified evidence support"
            ),
        }
        atomic_write_json(staging / "data_summary.json", summary)
        manifest_files = _bundle_files(staging)
        manifest = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "created_for": "Google Colab T4 native-Trainer QLoRA resume workflow",
            "files": manifest_files,
            "portable_files": [Path(relative).name for relative in PORTABLE_COLAB_FILES],
            "counts": {
                "validation": len(validation_rows),
                "training": len(train_rows),
            },
            "hashes": {
                "validation_prompts": sha256_file(
                    staging / "validation_prompts.jsonl"
                ),
                "validation_answers": sha256_file(
                    staging / "validation_answers.jsonl"
                ),
                "training_examples": sha256_file(
                    staging / "train_examples.jsonl"
                ),
                "protocol": sha256_file(staging / "protocol.json"),
                "train_ids": train_ids_fingerprint,
                "prompt_set": prompts_fingerprint,
            },
        }
        atomic_write_json(staging / "manifest.json", manifest)
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        os.replace(staging, bundle_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    zip_sha = _write_deterministic_zip(bundle_dir, zip_path)
    preparation = {
        "status": "complete",
        "bundle_directory": str(bundle_dir),
        "bundle_zip": str(zip_path),
        "bundle_zip_sha256": zip_sha,
        "bundle_zip_bytes": zip_path.stat().st_size,
        "portable_files": ["colab_qlora_resume.py", "colab_checkpoint_smoke.py"],
        "checkpoint_format": "Transformers Trainer 5.22.1 native checkpoints",
        **summary,
    }
    atomic_write_json(output_root / "preparation_summary.json", preparation)
    return preparation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the compact, verified TriviaQA Colab QLoRA bundle."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "output/colab",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=(
            Path(__file__).resolve().parent.parent
            / "output/colab/triviaqa_colab_bundle/tokenizer"
        ),
    )
    parser.add_argument("--train-limit", type=int, default=TRAIN_LIMIT)
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    project_root = args.project_root.resolve()
    tokenizer_dir = args.tokenizer_dir.resolve()
    metadata_path = tokenizer_dir / "SOURCE.json"
    if not metadata_path.is_file():
        raise ColabPreparationError(
            f"tokenizer metadata not found: {metadata_path}. "
            "Provide a tokenizer-only directory with SOURCE.json, "
            "tokenizer.json, tokenizer_config.json and the other tokenizer files."
        )
    tokenizer_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if tokenizer_metadata.get("repo_id") != TOKENIZER_REPO:
        raise ColabPreparationError(
            "tokenizer metadata repo_id does not match the selected model"
        )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_dir,
        trust_remote_code=False,
        use_fast=True,
    )
    result = build_bundle(
        project_root=project_root,
        archive_path=(args.archive or project_root / "data/raw/triviaqa-rc.tar.gz").resolve(),
        split_dir=(args.split_dir or project_root / "data/processed/splits").resolve(),
        output_root=args.output.resolve(),
        train_limit=args.train_limit,
        seed=args.seed,
        tokenizer=tokenizer,
        tokenizer_dir=tokenizer_dir,
        tokenizer_metadata=tokenizer_metadata,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
