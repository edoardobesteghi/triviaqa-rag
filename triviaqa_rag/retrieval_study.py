from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .bm25 import BM25Index, ScoredChunk
from .config import (
    DATASET_URL,
    MODEL_REPO,
    MODEL_REVISION,
    OUTPUT_DIR,
    PROCESSED_DIR,
    PROMPT_VERSION,
    SCORER_FILE,
    SCORER_REPO,
    SCORER_REVISION,
    ChunkConfig,
    GenerationConfig,
)
from .data import (
    extract_evidence_for_questions,
    load_evidence,
    load_split,
    read_json,
)
from .evidence import Chunk, chunk_documents, tokenize
from .generator import memory_snapshot
from .metrics import (
    aggregate_official,
    chunk_has_answer,
    retrieval_hits,
    score_prediction,
)
from .prompts import build_messages, fit_prompt, get_prompt_spec
from .provenance import (
    append_jsonl,
    atomic_write_json,
    ensure_run_identity,
    read_jsonl,
    sha256_file,
    stable_hash,
    text_hash,
    tree_hash,
    write_jsonl,
)
from .runner import DataPaths, RunContext


BASELINE_POLICY = "baseline_bm25"
TITLE_POLICY = "title_bm25"
TFIDF_POLICY = "tfidf_cosine"
POLICIES = (BASELINE_POLICY, TITLE_POLICY, TFIDF_POLICY)
CANDIDATE_POLICIES = (TITLE_POLICY, TFIDF_POLICY)
HOLDOUT_POLICIES = (BASELINE_POLICY,)
SELECTION_RULE = {
    "candidate_policies": list(CANDIDATE_POLICIES),
    "metric_order": ["recall_at_5", "recall_at_1", "recall_at_10"],
    "exact_tie_preference": list(CANDIDATE_POLICIES),
}
EXPECTED_DEV_QUESTIONS = 200
EXPECTED_HOLDOUT_QUESTIONS = 200
EXPECTED_LOGICAL_OUTPUTS = 400
RETRIEVAL_STUDY_EVIDENCE_DIR = (
    PROCESSED_DIR / "retrieval-study/evidence/wikipedia"
)
RETRIEVAL_STUDY_EVIDENCE_MANIFEST = (
    PROCESSED_DIR / "retrieval-study/evidence_manifest.json"
)
RETRIEVAL_STUDY_RUN_NAME = (
    "retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit"
)
RETRIEVAL_STUDY_OUTPUT_DIR = OUTPUT_DIR / RETRIEVAL_STUDY_RUN_NAME


class RetrievalStudyGenerator(Protocol):
    load_seconds: float

    def render_messages(self, messages: list[dict]) -> str: ...

    def count_tokens(self, text: str) -> int: ...

    def generate(self, prompt: str) -> str: ...

    def provenance(self) -> dict: ...


@dataclass(frozen=True)
class RetrievalStudyConfig:
    split: str = "validation"
    development_offset: int = 0
    development_limit: int = EXPECTED_DEV_QUESTIONS
    holdout_offset: int = EXPECTED_DEV_QUESTIONS
    holdout_limit: int = EXPECTED_HOLDOUT_QUESTIONS
    retrieval_k: int = 10
    rag_k: int = 5
    chunk: ChunkConfig = ChunkConfig(words=140, overlap=40)
    generation: GenerationConfig = GenerationConfig(
        max_new_tokens=24,
        max_input_tokens=3_072,
    )
    prompt_version: str = PROMPT_VERSION

    def validate(self) -> None:
        if self.split != "validation":
            raise ValueError("retrieval study must use validation")
        if (
            self.development_offset != 0
            or self.development_limit != EXPECTED_DEV_QUESTIONS
            or self.holdout_offset != EXPECTED_DEV_QUESTIONS
            or self.holdout_limit != EXPECTED_HOLDOUT_QUESTIONS
        ):
            raise ValueError(
                "retrieval study slices must be validation[0:200] and [200:400], "
                "ending at 400"
            )
        if self.retrieval_k != 10:
            raise ValueError("retrieval study requires top-10 retrieval")
        if self.rag_k != 5:
            raise ValueError("retrieval study requires top-5 generation context")
        if self.chunk != ChunkConfig(words=140, overlap=40):
            raise ValueError("retrieval study requires 140-word chunks with 40 overlap")
        if self.generation != GenerationConfig(
            max_new_tokens=24,
            max_input_tokens=3_072,
        ):
            raise ValueError(
                "retrieval study requires greedy-compatible 24-token generation "
                "and a 3,072-token input budget"
            )
        if self.prompt_version != PROMPT_VERSION:
            raise ValueError("retrieval study requires the unchanged legacy prompt")
        get_prompt_spec(self.prompt_version)
        self.chunk.validate()
        self.generation.validate()

    def to_dict(self) -> dict:
        value = asdict(self)
        return value

    @property
    def expected_logical_outputs(self) -> int:
        return self.holdout_limit * 2


def title_scoring_text(chunk: Chunk) -> str:
    return f"{chunk.title} {chunk.text}" if chunk.title else chunk.text


class TitleBM25Index:
    """BM25 over title-prefixed scoring text that returns the original chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        scoring_chunks = [
            replace(chunk, text=title_scoring_text(chunk)) for chunk in chunks
        ]
        self._originals = chunks
        self._by_scoring_id = {
            id(scoring): original
            for scoring, original in zip(scoring_chunks, chunks, strict=True)
        }
        self._index = BM25Index(scoring_chunks, k1=k1, b=b)

    def score(self, query: str) -> list[ScoredChunk]:
        return [
            ScoredChunk(self._by_scoring_id[id(item.chunk)], item.score)
            for item in self._index.score(query)
        ]

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        return self.score(query)[:k]


class TFIDFCosineIndex:
    """Per-question TF-IDF cosine ranking with deterministic chunk tie breaks."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.term_frequencies = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self.document_count = len(chunks)
        self.document_frequencies: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            self.document_frequencies.update(frequencies.keys())
        self.vocabulary = set(self.document_frequencies)
        self.idf = {
            term: math.log((self.document_count + 1) / (frequency + 1)) + 1
            for term, frequency in self.document_frequencies.items()
        }
        self.document_weights = [
            Counter(
                {
                    term: (1 + math.log(count)) * self.idf[term]
                    for term, count in frequencies.items()
                }
            )
            for frequencies in self.term_frequencies
        ]
        self.document_norms = [
            math.sqrt(sum(weight * weight for weight in weights.values()))
            for weights in self.document_weights
        ]

    def _query_weights(self, query: str) -> tuple[Counter[str], float]:
        counts = Counter(
            term for term in tokenize(query) if term in self.vocabulary
        )
        weights = Counter(
            {
                term: (1 + math.log(count)) * self.idf[term]
                for term, count in counts.items()
            }
        )
        norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        return weights, norm

    def score(self, query: str) -> list[ScoredChunk]:
        query_weights, query_norm = self._query_weights(query)
        scored: list[ScoredChunk] = []
        for chunk, weights, norm in zip(
            self.chunks,
            self.document_weights,
            self.document_norms,
            strict=True,
        ):
            value = 0.0
            if query_norm and norm:
                dot = sum(
                    query_weight * weights.get(term, 0.0)
                    for term, query_weight in query_weights.items()
                )
                value = dot / (query_norm * norm)
            scored.append(ScoredChunk(chunk, value))
        return sorted(
            scored,
            key=lambda item: (
                -item.score,
                item.chunk.doc_index,
                item.chunk.chunk_index,
                item.chunk.filename,
            ),
        )

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        return self.score(query)[:k]


def rank_chunks(
    policy: str,
    query: str,
    chunks: list[Chunk],
    k: int,
) -> list[ScoredChunk]:
    """Rank from query text and supplied chunks; gold answers are never inputs."""
    if k <= 0:
        raise ValueError("ranking k must be positive")
    if policy == BASELINE_POLICY:
        return BM25Index(chunks).search(query, k)
    if policy == TITLE_POLICY:
        return TitleBM25Index(chunks).search(query, k)
    if policy == TFIDF_POLICY:
        return TFIDFCosineIndex(chunks).search(query, k)
    raise ValueError(f"unknown retrieval policy: {policy}")


def select_validation_slices(
    split_dir: Path,
    config: RetrievalStudyConfig,
) -> tuple[list[dict], list[dict]]:
    config.validate()
    questions = load_split(split_dir, "validation")
    end = config.holdout_offset + config.holdout_limit
    if len(questions) < end:
        raise ValueError(
            f"validation[0:{end}] exceeds {len(questions)} available questions"
        )
    development = questions[
        config.development_offset : config.development_offset
        + config.development_limit
    ]
    holdout = questions[
        config.holdout_offset : config.holdout_offset + config.holdout_limit
    ]
    development_ids = [question["QuestionId"] for question in development]
    holdout_ids = [question["QuestionId"] for question in holdout]
    if len(set(development_ids)) != len(development_ids):
        raise ValueError("duplicate development question id")
    if len(set(holdout_ids)) != len(holdout_ids):
        raise ValueError("duplicate holdout question id")
    overlap = set(development_ids) & set(holdout_ids)
    if overlap:
        raise ValueError(
            f"development and holdout slices overlap: {sorted(overlap)[:3]}"
        )
    return development, holdout


def select_development_slice(
    split_dir: Path,
    config: RetrievalStudyConfig,
) -> list[dict]:
    config.validate()
    questions = load_split(split_dir, "validation")
    end = config.development_offset + config.development_limit
    if len(questions) < end:
        raise ValueError(
            f"validation[0:{end}] exceeds {len(questions)} available questions"
        )
    return questions[config.development_offset:end]


def _retrieval_row(
    question: dict,
    policy: str,
    paths: DataPaths,
    config: RetrievalStudyConfig,
    run_fingerprint: str,
    phase: str,
    validation_index: int,
) -> tuple[dict, list[Chunk]]:
    retrieval_started = time.perf_counter()
    documents, missing = load_evidence(paths.evidence_dir, question)
    chunks = chunk_documents(documents, config.chunk)
    scored = rank_chunks(
        policy,
        question["QuestionText"],
        chunks,
        config.retrieval_k,
    )
    ranked_chunks = [item.chunk for item in scored]
    hit_1, hit_5, hit_10, hit_positions = retrieval_hits(question, ranked_chunks)
    retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
    retrieved = []
    for rank, item in enumerate(scored, start=1):
        provenance = item.chunk.provenance(include_text=True)
        if policy == TITLE_POLICY:
            provenance["scoring_text_sha256"] = text_hash(
                title_scoring_text(item.chunk)
            )
        retrieved.append({**provenance, "score": item.score, "rank": rank})
    row = {
        "schema_version": 1,
        "study": "controlled retrieval comparison",
        "phase": phase,
        "run_fingerprint": run_fingerprint,
        "validation_index": validation_index,
        "question_id": question["QuestionId"],
        "question": question["QuestionText"],
        "policy": policy,
        "retrieval_k": config.retrieval_k,
        "retrieved_chunks": retrieved,
        "recall_at_1": hit_1,
        "recall_at_5": hit_5,
        "recall_at_10": hit_10,
        "first_hit_positions": hit_positions,
        "retrieval_coverage": {
            "referenced_files": len(question.get("EntityPages", []))
            + len(question.get("SearchResults", [])),
            "found_files": len(documents),
            "missing_files": missing,
            "has_evidence": bool(documents),
            "chunk_count": len(chunks),
        },
        "ranking_input": {
            "question_text_sha256": text_hash(question["QuestionText"]),
            "chunk_texts_sha256": stable_hash(
                [
                    {
                        "chunk_id": chunk.chunk_id,
                        "text_sha256": text_hash(chunk.text),
                    }
                    for chunk in chunks
                ]
            ),
        },
        "timing": {"retrieval_ms": retrieval_ms},
    }
    return row, ranked_chunks


def _development_path(run_dir: Path) -> Path:
    return run_dir / "development" / "retrieval.jsonl"


def _load_development_rows(
    path: Path,
    run_fingerprint: str,
    allowed_question_ids: set[str],
) -> dict[tuple[str, str], dict]:
    rows: dict[tuple[str, str], dict] = {}
    for row in read_jsonl(path, repair_tail=True):
        if row.get("run_fingerprint") != run_fingerprint:
            raise ValueError(f"stale development row fingerprint in {path}")
        if row.get("phase") != "development":
            raise ValueError(f"unexpected development phase in {path}")
        qid = row.get("question_id")
        policy = row.get("policy")
        if qid not in allowed_question_ids:
            raise ValueError(f"unexpected development question id: {qid}")
        if policy not in POLICIES:
            raise ValueError(f"unexpected development policy: {policy}")
        key = (qid, policy)
        if key in rows:
            raise ValueError(f"duplicate development row {qid}/{policy}")
        rows[key] = row
    return rows


def _mean(values: list[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def summarize_retrieval(
    rows: list[dict],
    policies: tuple[str, ...] = POLICIES,
) -> dict[str, dict]:
    summaries: dict[str, dict] = {}
    for policy in policies:
        policy_rows = [row for row in rows if row["policy"] == policy]
        summaries[policy] = {
            "policy": policy,
            "questions": len(policy_rows),
            "recall_at_1": _mean([row["recall_at_1"] for row in policy_rows]),
            "recall_at_5": _mean([row["recall_at_5"] for row in policy_rows]),
            "recall_at_10": _mean([row["recall_at_10"] for row in policy_rows]),
            "recall_at_1_count": sum(row["recall_at_1"] for row in policy_rows),
            "recall_at_5_count": sum(row["recall_at_5"] for row in policy_rows),
            "recall_at_10_count": sum(row["recall_at_10"] for row in policy_rows),
            "questions_with_missing_evidence": sum(
                bool(row["retrieval_coverage"]["missing_files"])
                for row in policy_rows
            ),
            "empty_retrieval_count": sum(
                not row["retrieved_chunks"] for row in policy_rows
            ),
            "mean_retrieval_ms": _mean(
                [row["timing"]["retrieval_ms"] for row in policy_rows]
            ),
        }
    return summaries


def select_candidate_policy(summaries: dict[str, dict]) -> str:
    missing = set(CANDIDATE_POLICIES) - summaries.keys()
    if missing:
        raise ValueError(f"missing candidate summaries: {sorted(missing)}")
    preference = {policy: index for index, policy in enumerate(CANDIDATE_POLICIES)}
    return sorted(
        CANDIDATE_POLICIES,
        key=lambda policy: (
            -summaries[policy]["recall_at_5"],
            -summaries[policy]["recall_at_1"],
            -summaries[policy]["recall_at_10"],
            preference[policy],
        ),
    )[0]


def build_frozen_selection(
    config: RetrievalStudyConfig,
    run_fingerprint: str,
    development_question_ids: list[str],
    summaries: dict[str, dict],
    development_rows_sha256: str,
    evidence_manifest_sha256: str,
    split_sha256: str,
) -> dict:
    config.validate()
    if len(development_question_ids) != EXPECTED_DEV_QUESTIONS:
        raise ValueError("frozen selection requires exactly 200 development questions")
    if set(summaries) != set(POLICIES):
        raise ValueError("frozen selection requires all three development policies")
    selected = select_candidate_policy(summaries)
    core = {
        "schema_version": 1,
        "status": "frozen",
        "run_fingerprint": run_fingerprint,
        "settings": config.to_dict(),
        "selection_rule": SELECTION_RULE,
        "selected_policy": selected,
        "development_slice": {
            "split": config.split,
            "offset": config.development_offset,
            "limit": config.development_limit,
            "end_exclusive": config.development_offset
            + config.development_limit,
        },
        "holdout_slice_declared_not_inspected": {
            "split": config.split,
            "offset": config.holdout_offset,
            "limit": config.holdout_limit,
            "end_exclusive": config.holdout_offset + config.holdout_limit,
        },
        "development_question_ids": development_question_ids,
        "development_summaries": summaries,
        "artifact_hashes": {
            "development_rows_sha256": development_rows_sha256,
            "evidence_manifest_sha256": evidence_manifest_sha256,
            "split_sha256": split_sha256,
        },
    }
    return {**core, "selection_fingerprint": stable_hash(core)}


def validate_frozen_selection(
    source: Path | dict,
    *,
    run_fingerprint: str,
    config: RetrievalStudyConfig,
) -> dict:
    payload = (
        json.loads(source.read_text(encoding="utf-8"))
        if isinstance(source, Path)
        else dict(source)
    )
    recorded_hash = payload.get("selection_fingerprint")
    core = {
        key: value
        for key, value in payload.items()
        if key != "selection_fingerprint"
    }
    if recorded_hash != stable_hash(core):
        raise ValueError("frozen selection hash does not match its contents")
    if payload.get("status") != "frozen":
        raise ValueError("retrieval selection is not frozen")
    if payload.get("run_fingerprint") != run_fingerprint:
        raise ValueError("frozen selection run fingerprint does not match")
    if payload.get("settings") != config.to_dict():
        raise ValueError("frozen selection settings do not match")
    if payload.get("selection_rule") != SELECTION_RULE:
        raise ValueError("frozen selection rule does not match the contract")
    if payload.get("selected_policy") not in CANDIDATE_POLICIES:
        raise ValueError("frozen selection policy is not a predeclared candidate")
    if len(payload.get("development_question_ids", [])) != EXPECTED_DEV_QUESTIONS:
        raise ValueError("frozen selection must contain exactly 200 development ids")
    if set(payload.get("development_summaries", {})) != set(POLICIES):
        raise ValueError("frozen selection is missing development metrics")
    declared = payload.get("holdout_slice_declared_not_inspected", {})
    if (
        declared.get("offset") != config.holdout_offset
        or declared.get("limit") != config.holdout_limit
        or declared.get("end_exclusive") != 400
    ):
        raise ValueError("frozen selection has the wrong declared holdout slice")
    return {**core, "selection_fingerprint": recorded_hash}


def write_frozen_selection(path: Path, payload: dict) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("selection_fingerprint") != payload.get(
            "selection_fingerprint"
        ):
            raise ValueError("existing frozen selection differs; refusing to overwrite")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, payload)


def _implementation_hash() -> str:
    package_root = Path(__file__).resolve().parent
    paths = [
        path
        for path in package_root.rglob("*.py")
        if "__pycache__" not in path.parts
    ]
    return tree_hash(paths, root=package_root)


def _model_artifact_paths(model_path: Path) -> list[Path]:
    allowed_suffixes = {".json", ".safetensors", ".txt", ".md"}
    return [
        path
        for path in model_path.rglob("*")
        if path.is_file()
        and ".cache" not in path.parts
        and path.suffix.lower() in allowed_suffixes
    ]


def create_retrieval_study_context(
    config: RetrievalStudyConfig,
    paths: DataPaths,
    model_path: Path,
    output_root: Path,
    run_name: str,
    model_tree_sha256: str | None = None,
) -> RunContext:
    config.validate()
    validation_path = paths.split_dir / f"{config.split}.jsonl"
    if not validation_path.exists():
        raise FileNotFoundError(f"prepared split not found: {validation_path}")
    if not paths.evidence_manifest.exists():
        raise FileNotFoundError(f"evidence manifest not found: {paths.evidence_manifest}")
    if not paths.archive_path.exists():
        raise FileNotFoundError(f"source archive not found: {paths.archive_path}")
    if model_tree_sha256 is None:
        if not model_path.is_dir():
            raise FileNotFoundError(f"local model directory not found: {model_path}")
        model_tree_sha256 = tree_hash(
            _model_artifact_paths(model_path),
            root=model_path,
        )

    split_manifest = read_json(paths.split_dir.parent / "split_manifest.json")
    evidence_manifest = read_json(paths.evidence_manifest)
    if evidence_manifest.get("question_count") != 400:
        raise ValueError("retrieval-study evidence manifest must cover 400 questions")
    evidence_paths = [
        path for path in paths.evidence_dir.rglob("*") if path.is_file()
    ]
    evidence_tree_sha256 = tree_hash(evidence_paths, root=paths.evidence_dir)
    scorer_path = (
        Path(__file__).resolve().parent
        / "vendor/triviaqa/evaluation/triviaqa_evaluation.py"
    )
    scorer_sha256 = sha256_file(scorer_path)
    prompt_spec = get_prompt_spec(config.prompt_version).to_dict()
    fingerprint_inputs = {
        "study": config.to_dict(),
        "predeclared_policies": list(POLICIES),
        "selection_rule": SELECTION_RULE,
        "dataset_url": DATASET_URL,
        "archive_sha256": split_manifest["archive"]["sha256"],
        "split_sha256": sha256_file(validation_path),
        "split_manifest": split_manifest,
        "evidence_manifest": evidence_manifest,
        "evidence_manifest_sha256": sha256_file(paths.evidence_manifest),
        "evidence_tree_sha256": evidence_tree_sha256,
        "model": {
            "repo_id": MODEL_REPO,
            "revision": MODEL_REVISION,
            "tree_sha256": model_tree_sha256,
        },
        "prompt": prompt_spec,
        "prompt_sha256": stable_hash(prompt_spec),
        "scorer_sha256": scorer_sha256,
        "implementation_sha256": _implementation_hash(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "pyproject_sha256": sha256_file(
                Path(__file__).resolve().parent.parent / "pyproject.toml"
            ),
            "lock_sha256": sha256_file(
                Path(__file__).resolve().parent.parent / "uv.lock"
            ),
        },
    }
    fingerprint = stable_hash(fingerprint_inputs)
    manifest = {
        "schema_version": 1,
        "run_name": run_name,
        "benchmark_kind": "controlled retrieval and RAG comparison",
        "fingerprint_inputs": fingerprint_inputs,
        "dataset": {
            "source_url": DATASET_URL,
            "archive_sha256": split_manifest["archive"]["sha256"],
            "split": config.split,
            "split_sha256": fingerprint_inputs["split_sha256"],
            "split_rule": split_manifest["split_rule"],
        },
        "model": {
            "repo_id": MODEL_REPO,
            "revision": MODEL_REVISION,
            "local_path": str(model_path),
            "tree_sha256": model_tree_sha256,
        },
        "prompt": {**prompt_spec, "sha256": fingerprint_inputs["prompt_sha256"]},
        "scorer": {
            "repo": SCORER_REPO,
            "revision": SCORER_REVISION,
            "path": SCORER_FILE,
            "upstream_blob_sha": "b67ffcda2fc1af0616a427dc3280aa4189aef7db",
            "sha256": scorer_sha256,
        },
        "settings": config.to_dict(),
        "selection_rule": SELECTION_RULE,
        "expected_logical_output_count": config.expected_logical_outputs,
        "environment": fingerprint_inputs["environment"],
        "corpus_assumption": (
            "Retrieval uses only each validation question's supplied Wikipedia "
            "EntityPages/SearchResults evidence. This is not global-corpus or "
            "test-set evaluation."
        ),
    }
    run_dir = output_root / run_name
    stored = ensure_run_identity(run_dir, fingerprint, manifest)
    return RunContext(run_dir=run_dir, fingerprint=fingerprint, manifest=stored)


def run_development(
    context: RunContext,
    config: RetrievalStudyConfig,
    paths: DataPaths,
    *,
    resume: bool = True,
) -> dict:
    config.validate()
    if context.manifest["settings"] != config.to_dict():
        raise ValueError("study settings do not match the run identity")
    questions = select_development_slice(paths.split_dir, config)
    allowed = {question["QuestionId"] for question in questions}
    path = _development_path(context.run_dir)
    if not resume and path.exists():
        path.unlink()

    rows_by_key = _load_development_rows(
        path,
        context.fingerprint,
        allowed,
    )
    for index, question in enumerate(questions, start=1):
        for policy in POLICIES:
            key = (question["QuestionId"], policy)
            if key in rows_by_key:
                continue
            row, _ = _retrieval_row(
                question,
                policy,
                paths,
                config,
                context.fingerprint,
                "development",
                index - 1,
            )
            append_jsonl(path, row)
            rows_by_key[key] = row
        if index % 20 == 0 or index == len(questions):
            print(f"retrieval development: {index}/{len(questions)} questions")

    expected = len(questions) * len(POLICIES)
    if len(rows_by_key) != expected:
        raise ValueError(
            f"development retrieval is incomplete: {len(rows_by_key)}/{expected}"
        )
    ordered_rows = [
        rows_by_key[(question["QuestionId"], policy)]
        for question in questions
        for policy in POLICIES
    ]
    write_jsonl(path, ordered_rows)
    summaries = summarize_retrieval(ordered_rows)
    development_ids = [question["QuestionId"] for question in questions]
    frozen = build_frozen_selection(
        config=config,
        run_fingerprint=context.fingerprint,
        development_question_ids=development_ids,
        summaries=summaries,
        development_rows_sha256=sha256_file(path),
        evidence_manifest_sha256=sha256_file(paths.evidence_manifest),
        split_sha256=sha256_file(paths.split_dir / "validation.jsonl"),
    )
    selection_path = context.run_dir / "selection_frozen.json"
    write_frozen_selection(selection_path, frozen)
    selection = validate_frozen_selection(
        selection_path,
        run_fingerprint=context.fingerprint,
        config=config,
    )
    result = {
        "run_fingerprint": context.fingerprint,
        "development_question_count": len(questions),
        "retrieval_row_count": len(ordered_rows),
        "summaries": summaries,
        "selected_policy": selection["selected_policy"],
        "selection_fingerprint": selection["selection_fingerprint"],
    }
    atomic_write_json(context.run_dir / "development_summary.json", result)
    return result


def _policy_path(run_dir: Path, policy: str) -> Path:
    return run_dir / "results" / f"{policy}.jsonl"


def load_policy_rows(
    path: Path,
    *,
    run_fingerprint: str,
    policy: str,
    allowed_question_ids: set[str],
) -> tuple[dict[str, dict], int]:
    final_rows: dict[str, dict] = {}
    failure_count = 0
    for row in read_jsonl(path, repair_tail=True):
        if row.get("run_fingerprint") != run_fingerprint:
            raise ValueError(f"stale holdout row fingerprint in {path}")
        if row.get("policy") != policy:
            raise ValueError(f"policy mismatch in {path}")
        qid = row.get("question_id")
        if qid not in allowed_question_ids:
            raise ValueError(f"unexpected holdout question id: {qid}")
        if row.get("error"):
            failure_count += 1
        final_rows[qid] = row
    return final_rows, failure_count


def _context_alias_recall(question: dict, chunks: list[Chunk]) -> bool:
    return any(chunk_has_answer(chunk, question["Answer"]["NormalizedAliases"]) for chunk in chunks)


def _fit_holdout_candidate(
    question: dict,
    policy: str,
    paths: DataPaths,
    config: RetrievalStudyConfig,
    context: RunContext,
    generator: RetrievalStudyGenerator,
    validation_index: int,
) -> tuple[dict, list[Chunk], str]:
    retrieval, ranked_chunks = _retrieval_row(
        question,
        policy,
        paths,
        config,
        context.fingerprint,
        "holdout",
        validation_index,
    )
    candidates = ranked_chunks[: config.rag_k]
    prompt_started = time.perf_counter()
    prompt = ""
    included: list[Chunk] = []
    token_count = 0
    error = None
    try:
        prompt, included, token_count = fit_prompt(
            question["QuestionText"],
            "rag",
            candidates,
            renderer=generator.render_messages,
            token_counter=generator.count_tokens,
            generation=config.generation,
            prompt_version=config.prompt_version,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    prompt_ms = (time.perf_counter() - prompt_started) * 1000
    spec = get_prompt_spec(config.prompt_version)
    row = {
        **retrieval,
        "prompt_version": config.prompt_version,
        "prompt_spec": spec.to_dict(),
        "prompt": prompt,
        "prompt_sha256": text_hash(prompt) if prompt else "",
        "prompt_tokens": token_count,
        "prompt_ms": prompt_ms,
        "context_chunk_ids": [chunk.chunk_id for chunk in included],
        "context_chunks": [
            chunk.provenance(include_text=True) for chunk in included
        ],
        "context_candidate_chunks": len(candidates),
        "context_included_chunks": len(included),
        "context_dropped_chunks": len(candidates) - len(included),
        "context_truncated": len(included) < len(candidates),
        "top5_alias_available": _context_alias_recall(question, candidates),
        "supplied_context_alias_available": _context_alias_recall(
            question, included
        ),
        "error": error,
        "prediction": "",
        "official": {"exact_match": 0.0, "f1": 0.0},
        "generation": {
            "cache_hit": False,
            "generation_source_question_id": "",
            "generation_source_policy": "",
            "generation_ms": 0.0,
        },
        "provenance": {
            "model": context.manifest["model"],
            "dataset": context.manifest["dataset"],
            "prompt": spec.to_dict(),
            "scorer": context.manifest["scorer"],
            "settings": context.manifest["settings"],
            "evidence_manifest_sha256": context.manifest["fingerprint_inputs"][
                "evidence_manifest_sha256"
            ],
            "implementation_sha256": context.manifest["fingerprint_inputs"][
                "implementation_sha256"
            ],
        },
    }
    return row, included, error or ""


def _history_calls(path: Path) -> int:
    return sum(
        int(entry.get("model_generate_calls", 0))
        for entry in read_jsonl(path)
    )


def _failure_attempts(path: Path) -> int:
    return sum(
        int(entry.get("generation_failures", 0))
        for entry in read_jsonl(path)
    )


def _write_predictions(run_dir: Path, policy: str, rows: list[dict]) -> None:
    predictions = {
        row["question_id"]: row["prediction"]
        for row in rows
        if not row["error"]
    }
    atomic_write_json(
        run_dir / "predictions" / f"{policy}.json",
        predictions,
    )


def _summarize_holdout_policy(
    questions: list[dict],
    rows: list[dict],
    policy: str,
) -> dict:
    predictions = {row["question_id"]: row["prediction"] for row in rows}
    official = aggregate_official(questions, predictions)
    return {
        "policy": policy,
        "questions": len(rows),
        "prediction_count": len(predictions),
        "error_count": sum(bool(row["error"]) for row in rows),
        "empty_prediction_count": sum(not row["prediction"] for row in rows),
        "official_scorer": official,
        "recall_at_1": _mean([row["recall_at_1"] for row in rows]),
        "recall_at_5": _mean([row["recall_at_5"] for row in rows]),
        "recall_at_10": _mean([row["recall_at_10"] for row in rows]),
        "top5_alias_recall": _mean(
            [row["top5_alias_available"] for row in rows]
        ),
        "supplied_context_alias_recall": _mean(
            [row["supplied_context_alias_available"] for row in rows]
        ),
        "context_truncated_questions": sum(
            row["context_truncated"] for row in rows
        ),
        "context_dropped_chunks": sum(
            row["context_dropped_chunks"] for row in rows
        ),
        "mean_context_chunks": _mean(
            [row["context_included_chunks"] for row in rows]
        ),
        "mean_context_tokens": _mean(
            [row["prompt_tokens"] for row in rows]
        ),
        "missing_evidence_questions": sum(
            bool(row["retrieval_coverage"]["missing_files"])
            for row in rows
        ),
        "cache_hit_rows": sum(row["generation"]["cache_hit"] for row in rows),
        "mean_generation_ms": _mean(
            [row["generation"]["generation_ms"] for row in rows]
        ),
    }


def _paired_transitions(baseline: dict[str, dict], selected: dict[str, dict]) -> dict:
    pairs = []
    for qid in sorted(set(baseline) & set(selected)):
        left = baseline[qid]
        right = selected[qid]
        pairs.append(
            {
                "question_id": qid,
                "question": left["question"],
                "baseline_prediction": left["prediction"],
                "selected_prediction": right["prediction"],
                "baseline_em": left["official"]["exact_match"],
                "selected_em": right["official"]["exact_match"],
                "em_delta": (
                    right["official"]["exact_match"]
                    - left["official"]["exact_match"]
                ),
                "baseline_f1": left["official"]["f1"],
                "selected_f1": right["official"]["f1"],
                "f1_delta": right["official"]["f1"] - left["official"]["f1"],
                "context_equal": left["prompt_sha256"] == right["prompt_sha256"],
                "prompt_sha256_equal": (
                    left["prompt_sha256"] == right["prompt_sha256"]
                ),
                "context_chunk_ids_equal": (
                    left["context_chunk_ids"] == right["context_chunk_ids"]
                ),
                "retrieval_chunk_ids_equal": (
                    [chunk["chunk_id"] for chunk in left["retrieved_chunks"]]
                    == [chunk["chunk_id"] for chunk in right["retrieved_chunks"]]
                ),
                "baseline_error": left["error"],
                "selected_error": right["error"],
            }
        )
    em_improved = sum(pair["em_delta"] > 0 for pair in pairs)
    em_worsened = sum(pair["em_delta"] < 0 for pair in pairs)
    f1_improved = sum(pair["f1_delta"] > 1e-12 for pair in pairs)
    f1_worsened = sum(pair["f1_delta"] < -1e-12 for pair in pairs)
    return {
        "pairs": len(pairs),
        "selected_vs_baseline": {
            "exact_match": {
                "baseline_mean": _mean([pair["baseline_em"] for pair in pairs]),
                "selected_mean": _mean([pair["selected_em"] for pair in pairs]),
                "mean_delta": _mean([pair["em_delta"] for pair in pairs]),
                "both_correct": sum(
                    pair["baseline_em"] == 1 and pair["selected_em"] == 1
                    for pair in pairs
                ),
                "baseline_only_correct": em_worsened,
                "selected_only_correct": em_improved,
                "both_incorrect": sum(
                    pair["baseline_em"] == 0 and pair["selected_em"] == 0
                    for pair in pairs
                ),
            },
            "f1": {
                "baseline_mean": _mean([pair["baseline_f1"] for pair in pairs]),
                "selected_mean": _mean([pair["selected_f1"] for pair in pairs]),
                "mean_delta": _mean([pair["f1_delta"] for pair in pairs]),
                "selected_improved": f1_improved,
                "selected_worsened": f1_worsened,
                "unchanged": len(pairs) - f1_improved - f1_worsened,
            },
        },
        "prompt_parity": {
            "identical_prompts": sum(pair["context_equal"] for pair in pairs),
            "different_prompts": sum(not pair["context_equal"] for pair in pairs),
            "identical_top5_chunk_ids": sum(
                pair["context_chunk_ids_equal"] for pair in pairs
            ),
            "identical_top10_chunk_ids": sum(
                pair["retrieval_chunk_ids_equal"] for pair in pairs
            ),
        },
        "rows": pairs,
    }


def _write_run_summary_csv(path: Path, summaries: list[dict]) -> None:
    fields = [
        "policy",
        "questions",
        "prediction_count",
        "error_count",
        "exact_match",
        "f1",
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "top5_alias_recall",
        "supplied_context_alias_recall",
        "context_truncated_questions",
        "cache_hit_rows",
        "mean_context_tokens",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            official = summary["official_scorer"]
            writer.writerow(
                {
                    **{field: summary[field] for field in fields if field in summary},
                    "exact_match": official.get("exact_match"),
                    "f1": official.get("f1"),
                }
            )
    os.replace(temporary, path)


def _summarize_holdout(
    context: RunContext,
    config: RetrievalStudyConfig,
    selection: dict,
    questions: list[dict],
    final_rows: dict[str, dict[str, dict]],
    generation_calls_current_execution: int,
    generation_failures_current_execution: int,
    model_load_seconds: float | None,
    execution_seconds: float,
) -> dict:
    baseline_rows = [
        final_rows[BASELINE_POLICY][question["QuestionId"]]
        for question in questions
        if question["QuestionId"] in final_rows[BASELINE_POLICY]
    ]
    selected_policy = selection["selected_policy"]
    selected_rows = [
        final_rows[selected_policy][question["QuestionId"]]
        for question in questions
        if question["QuestionId"] in final_rows[selected_policy]
    ]
    policy_summaries = [
        _summarize_holdout_policy(questions, baseline_rows, BASELINE_POLICY),
        _summarize_holdout_policy(questions, selected_rows, selected_policy),
    ]
    paired = _paired_transitions(
        final_rows[BASELINE_POLICY],
        final_rows[selected_policy],
    )
    paired_rows = paired.pop("rows")
    completed = {
        BASELINE_POLICY: len(final_rows[BASELINE_POLICY]),
        selected_policy: len(final_rows[selected_policy]),
    }
    successful_count = sum(
        not row["error"]
        for rows in final_rows.values()
        for row in rows.values()
    )
    failure_count = sum(
        bool(row["error"])
        for rows in final_rows.values()
        for row in rows.values()
    )
    history_path = context.run_dir / "execution_history.jsonl"
    selected_dev = selection["development_summaries"][selected_policy]
    baseline_dev = selection["development_summaries"][BASELINE_POLICY]
    selected_dev_lexicographically_better = (
        selected_dev["recall_at_5"],
        selected_dev["recall_at_1"],
        selected_dev["recall_at_10"],
    ) > (
        baseline_dev["recall_at_5"],
        baseline_dev["recall_at_1"],
        baseline_dev["recall_at_10"],
    )
    summary = {
        "schema_version": 1,
        "benchmark_kind": "controlled retrieval and RAG comparison",
        "run_fingerprint": context.fingerprint,
        "warning": (
            "This is a bounded 200-question development and 200-question "
            "holdout validation diagnostic. It is not global-corpus or "
            "test-set evaluation."
        ),
        "complete": all(count == len(questions) for count in completed.values()),
        "successful": (
            all(count == len(questions) for count in completed.values())
            and failure_count == 0
        ),
        "holdout_question_count": len(questions),
        "expected_logical_output_count": config.expected_logical_outputs,
        "completed_logical_output_count": sum(completed.values()),
        "successful_logical_output_count": successful_count,
        "failure_count_final_rows": failure_count,
        "generation_failure_attempts_total": _failure_attempts(history_path),
        "model_generate_calls_total": _history_calls(history_path),
        "model_generate_calls_current_execution": generation_calls_current_execution,
        "generation_failures_current_execution": generation_failures_current_execution,
        "cache_reuse_final_rows": sum(
            row["generation"]["cache_hit"]
            for rows in final_rows.values()
            for row in rows.values()
        ),
        "model_load_seconds_current_execution": model_load_seconds,
        "elapsed_seconds_current_execution": execution_seconds,
        "memory": memory_snapshot(),
        "selected_policy": selected_policy,
        "selection_fingerprint": selection["selection_fingerprint"],
        "selection_rule": selection["selection_rule"],
        "development_summaries": selection["development_summaries"],
        "selected_beats_baseline_on_development": (
            selected_dev_lexicographically_better
        ),
        "adoption": (
            "not adopted; the baseline remains the project default and the "
            "selected alternative remains an experimental condition"
        ),
        "holdout_policy_summaries": policy_summaries,
        "paired_selected_vs_baseline": paired,
        "dataset": context.manifest["dataset"],
        "model": context.manifest["model"],
        "prompt": context.manifest["prompt"],
        "scorer": context.manifest["scorer"],
        "corpus_assumption": context.manifest["corpus_assumption"],
    }
    atomic_write_json(context.run_dir / "summary.json", summary)
    _write_run_summary_csv(context.run_dir / "summary.csv", policy_summaries)
    atomic_write_json(
        context.run_dir / "paired_selected_vs_baseline.json",
        {"summary": paired, "rows": paired_rows},
    )
    return summary


def run_holdout(
    context: RunContext,
    config: RetrievalStudyConfig,
    paths: DataPaths,
    generator_factory,
    *,
    resume: bool = True,
) -> dict:
    config.validate()
    if context.manifest["settings"] != config.to_dict():
        raise ValueError("study settings do not match the run identity")
    selection_path = context.run_dir / "selection_frozen.json"
    if not selection_path.exists():
        raise FileNotFoundError(
            "holdout refused: development selection is not frozen"
        )
    selection = validate_frozen_selection(
        selection_path,
        run_fingerprint=context.fingerprint,
        config=config,
    )

    development_ids = set(selection["development_question_ids"])
    _development, questions = select_validation_slices(paths.split_dir, config)
    holdout_ids = {question["QuestionId"] for question in questions}
    if development_ids & holdout_ids:
        raise ValueError("development and holdout ids overlap")
    selected_policy = selection["selected_policy"]
    active_policies = (BASELINE_POLICY, selected_policy)
    allowed = holdout_ids

    if not resume:
        for policy in active_policies:
            path = _policy_path(context.run_dir, policy)
            if path.exists():
                path.unlink()

    final_rows = {}
    prior_failure_counts = {}
    for policy in active_policies:
        final_rows[policy], prior_failure_counts[policy] = load_policy_rows(
            _policy_path(context.run_dir, policy),
            run_fingerprint=context.fingerprint,
            policy=policy,
            allowed_question_ids=allowed,
        )
    pending_count = sum(
        len(questions) - sum(not row["error"] for row in final_rows[policy].values())
        for policy in active_policies
    )
    if pending_count:
        generator = generator_factory()
        model_load_seconds = generator.load_seconds
    else:
        generator = None
        model_load_seconds = None

    generation_cache: dict[str, dict] = {}
    for policy in active_policies:
        for row in final_rows[policy].values():
            if not row["error"] and row["prompt_sha256"]:
                generation_cache[row["prompt_sha256"]] = {
                    "prediction": row["prediction"],
                    "question_id": row["question_id"],
                    "policy": policy,
                }

    started = time.perf_counter()
    generation_calls = 0
    generation_failures = 0
    for index, question in enumerate(questions, start=1):
        for policy in active_policies:
            existing = final_rows[policy].get(question["QuestionId"])
            if existing is not None and not existing["error"]:
                continue
            assert generator is not None
            row, _included, prompt_error = _fit_holdout_candidate(
                question,
                policy,
                paths,
                config,
                context,
                generator,
                config.holdout_offset + index - 1,
            )
            if not prompt_error:
                prompt_sha = row["prompt_sha256"]
                cached = generation_cache.get(prompt_sha)
                if cached is not None:
                    row["prediction"] = cached["prediction"]
                    row["generation"] = {
                        "cache_hit": True,
                        "generation_source_question_id": cached["question_id"],
                        "generation_source_policy": cached["policy"],
                        "generation_ms": 0.0,
                    }
                else:
                    generation_started = time.perf_counter()
                    generation_calls += 1
                    try:
                        row["prediction"] = generator.generate(row["prompt"])
                    except Exception as exc:
                        row["error"] = f"{type(exc).__name__}: {exc}"
                        row["generation"]["generation_ms"] = (
                            time.perf_counter() - generation_started
                        ) * 1000
                        generation_failures += 1
                    else:
                        row["generation"]["generation_ms"] = (
                            time.perf_counter() - generation_started
                        ) * 1000
                        generation_cache[prompt_sha] = {
                            "prediction": row["prediction"],
                            "question_id": row["question_id"],
                            "policy": policy,
                        }
            exact_match, f1 = score_prediction(
                question,
                row["prediction"],
            )
            row["official"] = {"exact_match": exact_match, "f1": f1}
            append_jsonl(_policy_path(context.run_dir, policy), row)
            final_rows[policy][question["QuestionId"]] = row
        if index % 10 == 0 or index == len(questions):
            print(
                f"retrieval holdout RAG: {index}/{len(questions)} questions; "
                f"{selected_policy} vs {BASELINE_POLICY}"
            )

    execution_seconds = time.perf_counter() - started
    # Reload after retries so final summaries use the latest row for each output.
    for policy in active_policies:
        final_rows[policy], _ = load_policy_rows(
            _policy_path(context.run_dir, policy),
            run_fingerprint=context.fingerprint,
            policy=policy,
            allowed_question_ids=allowed,
        )
        ordered = [
            final_rows[policy][question["QuestionId"]]
            for question in questions
            if question["QuestionId"] in final_rows[policy]
        ]
        _write_predictions(context.run_dir, policy, ordered)
    append_jsonl(
        context.run_dir / "execution_history.jsonl",
        {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "run_fingerprint": context.fingerprint,
            "selected_policy": selected_policy,
            "holdout_offset": config.holdout_offset,
            "holdout_limit": config.holdout_limit,
            "model_generate_calls": generation_calls,
            "generation_failures": generation_failures,
            "prior_generation_failures_seen": sum(prior_failure_counts.values()),
            "elapsed_seconds": execution_seconds,
            "model_load_seconds": model_load_seconds,
            "memory": memory_snapshot(),
        },
    )
    return _summarize_holdout(
        context,
        config,
        selection,
        questions,
        final_rows,
        generation_calls,
        generation_failures,
        model_load_seconds,
        execution_seconds,
    )


def prepare_retrieval_study_evidence(
    archive_path: Path,
    split_dir: Path,
    evidence_dir: Path,
    config: RetrievalStudyConfig,
) -> dict:
    development, holdout = select_validation_slices(split_dir, config)
    return extract_evidence_for_questions(
        archive_path,
        [*development, *holdout],
        evidence_dir,
    )
