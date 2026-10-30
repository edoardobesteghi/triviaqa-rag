from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable


class FingerprintMismatch(RuntimeError):
    """Raised when a run directory was created with different inputs."""


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def tree_hash(paths: Iterable[Path], root: Path | None = None) -> str:
    items = []
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix() if root else path.as_posix()
        items.append([relative, sha256_file(path)])
    return stable_hash(items)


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
            json.dump(row, handle, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _repair_jsonl_tail(path)
    with path.open("a", encoding="utf-8") as handle:
        json.dump(row, handle, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _parse_jsonl_bytes(data: bytes, path: Path) -> list[dict]:
    if not data:
        return []
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnicodeDecodeError(
            exc.encoding,
            exc.object,
            exc.start,
            exc.end,
            f"invalid UTF-8 in {path}: {exc.reason}",
        ) from exc
    rows = []
    for index, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(
                f"{path}: invalid JSONL record at line {index}: {exc.msg}",
                exc.doc,
                exc.pos,
            ) from exc
    return rows


def _repair_jsonl_tail(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return _parse_jsonl_bytes(data, path)

    last_newline = data.rfind(b"\n")
    prefix_end = last_newline + 1 if last_newline >= 0 else 0
    prefix = data[:prefix_end]
    rows = _parse_jsonl_bytes(prefix, path)
    tail = data[prefix_end:]
    if not tail:
        return rows
    try:
        tail_text = tail.decode("utf-8")
        tail_row = json.loads(tail_text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        with path.open("r+b") as handle:
            handle.truncate(prefix_end)
            handle.flush()
            os.fsync(handle.fileno())
        return rows

    with path.open("ab") as handle:
        handle.write(b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    rows.append(tail_row)
    return rows


def read_jsonl(path: Path, repair_tail: bool = False) -> list[dict]:
    if not path.exists():
        return []
    if repair_tail:
        return _repair_jsonl_tail(path)
    return _parse_jsonl_bytes(path.read_bytes(), path)


def ensure_run_identity(run_dir: Path, fingerprint: str, manifest: dict) -> dict:
    path = run_dir / "run_manifest.json"
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        if current.get("fingerprint") != fingerprint:
            raise FingerprintMismatch(
                f"{run_dir} belongs to fingerprint {current.get('fingerprint')}; "
                f"current inputs produce {fingerprint}. Use a different run name."
            )
        return current
    stored = dict(manifest)
    stored["fingerprint"] = fingerprint
    atomic_write_json(path, stored)
    return stored

