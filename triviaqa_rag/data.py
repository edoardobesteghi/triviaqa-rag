from __future__ import annotations

import json
import os
import tarfile
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any

from .config import (
    DATASET_EXPECTED_BYTES,
    DATASET_SHA256,
    DATASET_URL,
    RAW_QA_DIR,
    SPLIT_SIZE,
    TEST_MEMBER,
    TRAIN_MEMBER,
)
from .provenance import (
    atomic_write_json,
    read_jsonl,
    sha256_file,
    write_jsonl,
)


class DataPreparationError(RuntimeError):
    """Raised when the source archive or split contract is invalid."""


def _validate_question(question: dict, split: str) -> None:
    required = {"QuestionId", "Answer", "EntityPages"}
    missing = required - question.keys()
    if missing:
        raise DataPreparationError(
            f"{split} question is missing fields {sorted(missing)}"
        )
    if not question.get("QuestionText") and not question.get("Question"):
        raise DataPreparationError(
            f"{split} question {question['QuestionId']} has no question text"
        )
    answer = question["Answer"]
    answer_fields = {"Value", "Aliases", "NormalizedAliases"}
    missing_answer = answer_fields - answer.keys()
    if missing_answer:
        raise DataPreparationError(
            f"question {question['QuestionId']} answer is missing {sorted(missing_answer)}"
        )


def normalize_question(question: dict, split: str) -> dict:
    normalized = dict(question)
    normalized["QuestionText"] = question.get("QuestionText") or question["Question"]
    normalized["EntityPages"] = list(question.get("EntityPages") or [])
    normalized["SearchResults"] = list(question.get("SearchResults") or [])
    _validate_question(normalized, split)
    return normalized


def load_qa_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("Domain") != "Wikipedia":
        raise DataPreparationError(f"{path} is not a Wikipedia QA file")
    if payload.get("Version") != "1.0" and payload.get("Version") != 1.0:
        raise DataPreparationError(f"{path} does not declare TriviaQA version 1.0")
    if not isinstance(payload.get("Data"), list):
        raise DataPreparationError(f"{path} has no Data list")
    return payload


def make_splits(train_payload: dict, test_payload: dict) -> dict[str, list[dict]]:
    source_train = train_payload["Data"]
    source_test = test_payload["Data"]
    if not source_train:
        raise DataPreparationError("wikipedia-train.json has no questions")
    validation = [
        normalize_question(question, "validation")
        for question in source_train[:SPLIT_SIZE]
    ]
    train = [
        normalize_question(question, "train")
        for question in source_train[SPLIT_SIZE:]
    ]
    test = [normalize_question(question, "test") for question in source_test]
    splits = {"validation": validation, "train": train, "test": test}

    seen: set[str] = set()
    for split, questions in splits.items():
        local: set[str] = set()
        for question in questions:
            qid = question["QuestionId"]
            if qid in local:
                raise DataPreparationError(f"duplicate question id in {split}: {qid}")
            if qid in seen:
                raise DataPreparationError(f"question id occurs across splits: {qid}")
            local.add(qid)
            seen.add(qid)
    return splits


def validate_evidence_limit(limit: int, validation_questions: list[dict]) -> None:
    if limit <= 0:
        raise ValueError("evidence limit must be positive")
    if limit > len(validation_questions):
        raise ValueError(
            f"evidence limit {limit} exceeds {len(validation_questions)} "
            "available validation questions"
        )


def _safe_member_name(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise DataPreparationError(f"unsafe archive member: {name}")
    return path.as_posix()


def _copy_archive_member(archive: tarfile.TarFile, member_name: str, target: Path) -> None:
    member = archive.getmember(_safe_member_name(member_name))
    if not member.isfile():
        raise DataPreparationError(f"archive member is not a regular file: {member_name}")
    source = archive.extractfile(member)
    if source is None:
        raise DataPreparationError(f"cannot read archive member: {member_name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with source, temporary.open("wb") as destination:
        while chunk := source.read(8 * 1024 * 1024):
            destination.write(chunk)
        destination.flush()
        os.fsync(destination.fileno())
    os.replace(temporary, target)


def extract_qa_members(
    archive_path: Path = Path("data/raw/triviaqa-rc.tar.gz"),
    raw_qa_dir: Path = RAW_QA_DIR,
) -> tuple[Path, Path]:
    if not archive_path.exists():
        raise DataPreparationError(f"dataset archive not found: {archive_path}")
    train_path = raw_qa_dir / Path(TRAIN_MEMBER).name
    test_path = raw_qa_dir / Path(TEST_MEMBER).name
    with tarfile.open(archive_path, "r:gz") as archive:
        _copy_archive_member(archive, TRAIN_MEMBER, train_path)
        _copy_archive_member(archive, TEST_MEMBER, test_path)
    return train_path, test_path


def prepare_splits(
    archive_path: Path,
    raw_qa_dir: Path,
    split_dir: Path,
) -> tuple[dict[str, list[dict]], dict]:
    if archive_path.stat().st_size != DATASET_EXPECTED_BYTES:
        raise DataPreparationError(
            f"dataset archive has {archive_path.stat().st_size} bytes; "
            f"expected {DATASET_EXPECTED_BYTES}"
        )
    archive_sha = sha256_file(archive_path)
    if archive_sha != DATASET_SHA256:
        raise DataPreparationError(
            f"dataset archive sha256 {archive_sha} does not match "
            f"official checksum {DATASET_SHA256}"
        )
    train_path, test_path = extract_qa_members(archive_path, raw_qa_dir)
    train_payload = load_qa_json(train_path)
    test_payload = load_qa_json(test_path)
    splits = make_splits(train_payload, test_payload)
    split_dir.mkdir(parents=True, exist_ok=True)
    for split, questions in splits.items():
        write_jsonl(split_dir / f"{split}.jsonl", questions)

    split_files = {
        split: {
            "path": str((split_dir / f"{split}.jsonl").relative_to(split_dir.parent)),
            "sha256": sha256_file(split_dir / f"{split}.jsonl"),
            "count": len(questions),
        }
        for split, questions in splits.items()
    }
    manifest = {
        "dataset_url": DATASET_URL,
        "archive": {
            "path": str(archive_path),
            "bytes": archive_path.stat().st_size,
            "sha256": archive_sha,
        },
        "source_members": {
            "train": TRAIN_MEMBER,
            "test": TEST_MEMBER,
        },
        "split_rule": {
            "validation": f"train[0:{SPLIT_SIZE}]",
            "train": f"train[{SPLIT_SIZE}:]",
            "test": "all verified-wikipedia-dev entries",
        },
        "split_files": split_files,
        "question_ids_disjoint": True,
    }
    atomic_write_json(split_dir.parent / "split_manifest.json", manifest)
    return splits, manifest


def load_split(split_dir: Path, split: str) -> list[dict]:
    return read_jsonl(split_dir / f"{split}.jsonl")


def evidence_refs(question: dict) -> list[dict]:
    refs: list[dict] = []
    seen: set[str] = set()
    for field in ("EntityPages", "SearchResults"):
        for page in question.get(field, []):
            filename = page.get("Filename")
            if filename and filename not in seen:
                ref = dict(page)
                ref["source_list"] = field
                refs.append(ref)
                seen.add(filename)
    return refs


def _evidence_member_name(filename: str) -> str:
    normalized = PurePosixPath(filename).as_posix()
    if normalized.startswith("evidence/"):
        return _safe_member_name(normalized)
    return _safe_member_name(f"evidence/wikipedia/{normalized}")


def _safe_destination(root: Path, filename: str) -> Path:
    relative = PurePosixPath(filename)
    if relative.is_absolute() or ".." in relative.parts:
        raise DataPreparationError(f"unsafe evidence filename: {filename}")
    destination = (root / Path(*relative.parts)).resolve()
    root_resolved = root.resolve()
    if not destination.is_relative_to(root_resolved):
        raise DataPreparationError(f"evidence escapes destination: {filename}")
    return destination


def extract_evidence_for_questions(
    archive_path: Path,
    questions: Iterable[dict],
    evidence_dir: Path,
) -> dict:
    selected = list(questions)
    wanted: dict[str, set[str]] = {}
    all_filenames: set[str] = set()
    for question in selected:
        for ref in evidence_refs(question):
            filename = ref["Filename"]
            all_filenames.add(filename)
            wanted.setdefault(_evidence_member_name(filename), set()).add(filename)

    found: dict[str, Path] = {}
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            if member.name not in wanted:
                continue
            if not member.isfile():
                raise DataPreparationError(
                    f"evidence member is not a regular file: {member.name}"
                )
            for filename in wanted[member.name]:
                target = _safe_destination(evidence_dir, filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    continue
                with source, target.open("wb") as destination:
                    while chunk := source.read(8 * 1024 * 1024):
                        destination.write(chunk)
                found[filename] = target
            if found.keys() == all_filenames:
                break

    missing = sorted(all_filenames - found.keys())
    files = [
        {
            "filename": filename,
            "path": str(path.relative_to(evidence_dir)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for filename, path in sorted(found.items())
    ]
    manifest = {
        "question_count": len(selected),
        "question_ids": [question["QuestionId"] for question in selected],
        "referenced_files": len(all_filenames),
        "extracted_files": len(found),
        "missing_files": missing,
        "files": files,
        "corpus_scope": "question-associated Wikipedia evidence",
    }
    atomic_write_json(evidence_dir.parent.parent / "evidence_manifest.json", manifest)
    return manifest


def load_evidence(
    evidence_dir: Path, question: dict
) -> tuple[list[dict], list[str]]:
    docs: list[dict] = []
    missing: list[str] = []
    root = evidence_dir.resolve()
    for reference in evidence_refs(question):
        filename = reference["Filename"]
        path = _safe_destination(evidence_dir, filename)
        if not path.is_file() or not path.resolve().is_relative_to(root):
            missing.append(filename)
            continue
        docs.append(
            {
                "filename": filename,
                "title": reference.get("Title", ""),
                "doc_source": reference.get("DocSource", ""),
                "text": path.read_text(encoding="utf-8", errors="replace"),
            }
        )
    return docs, missing


def download_dataset_archive(
    destination: Path,
    url: str = DATASET_URL,
    expected_bytes: int = DATASET_EXPECTED_BYTES,
) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size == expected_bytes:
        digest = sha256_file(destination)
        if digest != DATASET_SHA256:
            raise DataPreparationError(
                f"dataset archive sha256 {digest} does not match "
                f"official checksum {DATASET_SHA256}"
            )
        result = {
            "url": url,
            "path": str(destination),
            "bytes": expected_bytes,
            "sha256": digest,
            "resumed": True,
        }
        atomic_write_json(destination.with_suffix(".provenance.json"), result)
        return result

    start = destination.stat().st_size if destination.exists() else 0
    headers = {"User-Agent": "triviaqa-rag-starter/0.1"}
    if start:
        headers["Range"] = f"bytes={start}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.URLError as exc:
        raise DataPreparationError(f"dataset download failed: {exc}") from exc

    mode = "ab" if start and response.status == 206 else "wb"
    if mode == "wb":
        start = 0
    with response, destination.open(mode) as handle:
        while chunk := response.read(8 * 1024 * 1024):
            handle.write(chunk)
            handle.flush()
    actual = destination.stat().st_size
    if actual != expected_bytes:
        raise DataPreparationError(
            f"dataset archive has {actual} bytes; expected {expected_bytes}"
        )
    digest = sha256_file(destination)
    if digest != DATASET_SHA256:
        raise DataPreparationError(
            f"dataset archive sha256 {digest} does not match "
            f"official checksum {DATASET_SHA256}"
        )
    provenance = {
        "url": url,
        "path": str(destination),
        "bytes": actual,
        "sha256": digest,
        "resumed": start > 0,
        "etag": response.headers.get("ETag"),
        "last_modified": response.headers.get("Last-Modified"),
    }
    atomic_write_json(destination.with_suffix(".provenance.json"), provenance)
    return provenance


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))

