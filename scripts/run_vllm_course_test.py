#!/usr/bin/env python3
"""Run the frozen Inkling 2 Mini course-test protocol against a local vLLM server.

This script runs on the rented GPU machine. It needs vLLM and this repository,
nothing else: the client uses only the standard library, and scoring for the
smoke test reuses the repository's cleaner and the official TriviaQA scorer.

Every setting comes from docs/protocols/inkling-2-mini-course-test.json, which
was committed before any course-test prompt was sent.

Subcommands:
  check          record the machine and verify the input bundle
  session        do everything in order and pack the results (resumable)
  serve-command  print the vLLM command the session would run for a model
  pack           pack the work directory for download

Typical use on the GPU machine, from the repository root:

  python3 scripts/run_vllm_course_test.py check
  python3 scripts/run_vllm_course_test.py session

The session starts each vLLM server, checks the prompt rendering, smoke-tests
on 30 training questions, runs the 954 course-test prompts per setting, times
150 prompts per setting one at a time, stops the server, and finally writes a
.tar.gz next to the work directory. Run the same command again to resume after
any interruption: finished rows are kept and only missing rows are sent.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from triviaqa_rag.colab_finetuning import clean_prediction  # noqa: E402
from triviaqa_rag.official_scorer import (  # noqa: E402
    exact_match_score,
    f1_score,
    metric_max_over_ground_truths,
)


SCHEMA_VERSION = 1
DEFAULT_PROTOCOL = PROJECT_ROOT / "docs/protocols/inkling-2-mini-course-test.json"
CONDITION_ORDER = ("closed_book", "rag", "oracle")
# The value Inkling's chat template writes for each named effort level.
EFFORT_TEMPLATE_VALUES = {
    "none": "0",
    "minimal": "0.1",
    "low": "0.2",
    "medium": "0.7",
    "high": "0.9",
    "xhigh": "0.99",
    "max": "0.99",
}
MINIMUM_VLLM = (0, 35)
MAX_ATTEMPTS = 3
MAX_CONSECUTIVE_ERRORS = 5
REQUEST_TIMEOUT_SECONDS = 1800
PROGRESS_SECONDS = 30
EMPTY_ANSWER_ABORT_RATE = 0.5
GPU_FREE_MIB = 2000
DISK_WARN_GB = 60


class RunnerError(RuntimeError):
    """Stops the session with a message the user can act on."""


class PermanentRequestError(RuntimeError):
    """A request the server rejected; retrying it would not help."""


# --------------------------------------------------------------------------
# Small helpers


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RunnerError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl_repairing(path: Path) -> list[dict]:
    """Read a JSONL file, cutting off a last line torn by a crash."""
    if not path.exists():
        return []
    data = path.read_bytes()
    pieces = data.split(b"\n")
    rows = []
    offset = 0
    for index, piece in enumerate(pieces):
        stripped = piece.strip()
        if stripped:
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError:
                if b"".join(pieces[index + 1:]).strip():
                    raise RunnerError(f"{path} has a damaged line in the middle") from None
                with path.open("r+b") as handle:
                    handle.truncate(offset)
                print(f"Repaired a torn last line in {path}", flush=True)
                break
        offset += len(piece) + 1
    return rows


def latest_by_key(rows: list[dict]) -> dict[tuple[str, str], dict]:
    latest = {}
    for row in rows:
        latest[(row["question_id"], row["condition"])] = row
    return latest


class Log:
    """Print to the terminal and to session.log."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.lock = threading.Lock()

    def __call__(self, message: str = "") -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {message}" if message else ""
        with self.lock:
            print(line, flush=True)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


# --------------------------------------------------------------------------
# Protocol and bundle


def load_protocol(path: Path) -> dict:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    require(
        protocol.get("protocol_version") == "inkling-2-mini-course-test-v1",
        f"{path} is not the Inkling course-test protocol",
    )
    for key in protocol["run_order"]:
        require(key in protocol["models"], f"run_order names unknown model {key}")
    for effort in protocol["models"]["inkling"]["reasoning_efforts"]:
        require(effort in EFFORT_TEMPLATE_VALUES, f"unknown reasoning effort {effort}")
    return protocol


class Bundle:
    """The frozen 5k bundle: course-test prompts and training rows for the smoke test."""

    def __init__(self, path: Path, protocol: dict) -> None:
        expected = protocol["input_bundle"]["sha256"]
        require(path.is_file(), f"input bundle not found: {path}")
        actual = sha256_file(path)
        require(
            actual == expected,
            f"input bundle hash mismatch: {path} has {actual}, protocol expects {expected}",
        )
        self.path = path
        self.sha256 = actual
        with zipfile.ZipFile(path) as archive:
            self.members = {}
            for member, member_hash in protocol["input_bundle"]["members"].items():
                data = archive.read(member)
                require(
                    hashlib.sha256(data).hexdigest() == member_hash,
                    f"bundle member {member} does not match the protocol",
                )
                self.members[member] = data
        self._parsed: dict[str, list[dict]] = {}

    def jsonl(self, member: str) -> list[dict]:
        if member not in self._parsed:
            self._parsed[member] = [
                json.loads(line)
                for line in self.members[member].decode("utf-8").split("\n")
                if line.strip()
            ]
        return self._parsed[member]


class Item:
    """One request: a question in one condition, with its frozen messages."""

    def __init__(
        self,
        *,
        question_id: str,
        condition: str,
        source_index: int,
        prompt_sha256: str,
        messages: list[dict],
        accepted_answers: list[str] | None = None,
    ) -> None:
        require(
            [message["role"] for message in messages] == ["system", "user"],
            f"{question_id}/{condition}: expected system and user messages",
        )
        self.question_id = question_id
        self.condition = condition
        self.source_index = source_index
        self.prompt_sha256 = prompt_sha256
        self.messages = [
            {"role": message["role"], "content": message["content"]}
            for message in messages
        ]
        self.accepted_answers = accepted_answers

    @property
    def key(self) -> tuple[str, str]:
        return (self.question_id, self.condition)


def course_test_items(bundle: Bundle, max_questions: int | None = None) -> list[Item]:
    rows = bundle.jsonl("course_test_prompts.jsonl")
    items = [
        Item(
            question_id=row["question_id"],
            condition=row["condition"],
            source_index=row["source_index"],
            prompt_sha256=row["prompt_sha256"],
            messages=row["messages"],
        )
        for row in rows
    ]
    keys = {item.key for item in items}
    require(len(keys) == len(items) == 954, "expected 954 unique course-test prompts")
    order = {condition: index for index, condition in enumerate(CONDITION_ORDER)}
    items.sort(key=lambda item: (item.source_index, order[item.condition]))
    if max_questions is not None:
        kept = set(sorted({item.source_index for item in items})[:max_questions])
        items = [item for item in items if item.source_index in kept]
    return items


def latency_items(protocol: dict, items: list[Item], max_questions: int | None) -> list[Item]:
    wanted = protocol["latency_runs"]["question_ids"]
    if max_questions is not None:
        available = {item.question_id for item in items}
        wanted = [qid for qid in wanted if qid in available] or sorted(available)[:2]
    wanted_set = set(wanted)
    selected = [item for item in items if item.question_id in wanted_set]
    require(
        len(selected) == 3 * len(wanted_set),
        "latency questions are missing from the course-test prompts",
    )
    return selected


def training_items(bundle: Bundle, question_ids: list[str]) -> list[Item]:
    rows = {row["question_id"]: row for row in bundle.jsonl("train_examples.jsonl")}
    missing = [qid for qid in question_ids if qid not in rows]
    require(not missing, f"training rows missing from the bundle: {missing}")
    return [
        Item(
            question_id=qid,
            condition="train",
            source_index=rows[qid]["source_index"],
            prompt_sha256=rows[qid]["prompt_sha256"],
            messages=rows[qid]["messages"],
            accepted_answers=rows[qid]["accepted_answers"],
        )
        for qid in question_ids
    ]


# --------------------------------------------------------------------------
# HTTP client


class Client:
    def __init__(self, host: str, port: int, timeout: float = REQUEST_TIMEOUT_SECONDS) -> None:
        self.base = f"http://{host}:{port}"
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict | None, timeout: float | None) -> bytes:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            message = f"HTTP {error.code} from {path}: {detail}"
            if 400 <= error.code < 500 and error.code not in (408, 429):
                raise PermanentRequestError(message) from None
            raise ConnectionError(message) from None

    def get_json(self, path: str, timeout: float | None = None) -> dict:
        return json.loads(self._request("GET", path, None, timeout))

    def post_json(self, path: str, body: dict, timeout: float | None = None) -> dict:
        return json.loads(self._request("POST", path, body, timeout))

    def healthy(self) -> bool:
        try:
            self._request("GET", "/health", None, 5)
            return True
        except (OSError, PermanentRequestError, ConnectionError):
            return False

    def served_models(self) -> list[str]:
        return [entry["id"] for entry in self.get_json("/v1/models", 30).get("data", [])]


def build_body(served_name: str, item: Item, settings: dict, cache_salt: str | None) -> dict:
    body = {
        "model": served_name,
        "messages": item.messages,
        "max_tokens": settings["max_tokens"],
        "temperature": settings["temperature"],
        "n": 1,
        "stream": False,
    }
    for name in ("top_p", "seed"):
        if settings.get(name) is not None:
            body[name] = settings[name]
    if settings.get("reasoning_effort") is not None:
        body["chat_template_kwargs"] = {"reasoning_effort": settings["reasoning_effort"]}
    if cache_salt is not None:
        body["cache_salt"] = cache_salt
    return body


def parse_completion(data: dict) -> dict:
    choice = data["choices"][0]
    message = choice.get("message") or {}
    reasoning = message.get("reasoning")
    if reasoning is None:
        reasoning = message.get("reasoning_content")
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "content": message.get("content") or "",
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
    }


def execute(
    client: Client,
    served_name: str,
    item: Item,
    settings: dict,
    *,
    unique_cache_salt: bool,
    retry_wait: float = 5.0,
) -> dict:
    """Send one request with retries. Never raises: errors land in the row."""
    error = None
    attempts = 0
    while attempts < MAX_ATTEMPTS:
        attempts += 1
        salt = uuid.uuid4().hex if unique_cache_salt else None
        body = build_body(served_name, item, settings, salt)
        started_at = utc_now()
        started = time.perf_counter()
        try:
            data = client.post_json("/v1/chat/completions", body)
            seconds = time.perf_counter() - started
            parsed = parse_completion(data)
            return {
                **parsed,
                "seconds": seconds,
                "started_at": started_at,
                "attempts": attempts,
                "error": None,
            }
        except PermanentRequestError as failure:
            error = str(failure)
            break
        except Exception as failure:  # network errors, timeouts, server restarts
            error = f"{type(failure).__name__}: {failure}"[:500]
            if attempts < MAX_ATTEMPTS:
                time.sleep(retry_wait * attempts)
    return {
        "content": None,
        "reasoning": None,
        "finish_reason": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "seconds": None,
        "started_at": utc_now(),
        "attempts": attempts,
        "error": error,
    }


# --------------------------------------------------------------------------
# Running a list of requests


def run_items(
    client: Client,
    served_name: str,
    items: list[Item],
    settings: dict,
    out_path: Path,
    *,
    label: str,
    mode: str,
    concurrency: int,
    unique_cache_salt: bool,
    log: Log,
    retry_wait: float = 5.0,
) -> dict:
    """Send every item that has no successful row yet, writing one row per answer.

    Rows are appended with fsync, so an interruption loses at most the
    requests in flight. A later call skips finished rows and retries failed ones.
    """
    done = {
        key for key, row in latest_by_key(read_jsonl_repairing(out_path)).items()
        if row.get("error") is None
    }
    pending = [item for item in items if item.key not in done]
    title = f"{label} {mode}"
    if not pending:
        log(f"{title}: all {len(items)} rows already done")
        return {"sent": 0, "errors": 0}
    log(
        f"{title}: {len(items) - len(pending)} rows done earlier, "
        f"{len(pending)} to send, {concurrency} at a time"
    )

    started = time.monotonic()
    state = {"finished": 0, "errors": 0, "consecutive": 0, "last_print": started}

    def record(item: Item, outcome: dict) -> None:
        row = {
            "schema_version": SCHEMA_VERSION,
            "label": label,
            "mode": mode,
            "question_id": item.question_id,
            "condition": item.condition,
            "source_index": item.source_index,
            "prompt_sha256": item.prompt_sha256,
            "request": {
                name: settings.get(name)
                for name in ("max_tokens", "temperature", "top_p", "seed", "reasoning_effort")
            },
            **outcome,
        }
        append_jsonl(out_path, row)
        state["finished"] += 1
        if outcome["error"] is None:
            state["consecutive"] = 0
        else:
            state["errors"] += 1
            state["consecutive"] += 1
            log(f"{title}: {item.question_id}/{item.condition} failed: {outcome['error']}")
            if state["consecutive"] >= MAX_CONSECUTIVE_ERRORS:
                raise RunnerError(
                    f"{title}: {MAX_CONSECUTIVE_ERRORS} requests in a row failed. "
                    "Check the server log in the work directory's servers/ folder."
                )

    def progress(force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - state["last_print"] < PROGRESS_SECONDS:
            return
        state["last_print"] = now
        elapsed = now - started
        finished = state["finished"]
        remaining = len(pending) - finished
        eta = elapsed / finished * remaining if finished else 0
        log(
            f"{title}: {finished}/{len(pending)} sent, {state['errors']} errors, "
            f"elapsed {format_duration(elapsed)}"
            + (f", about {format_duration(eta)} left" if finished and remaining else "")
        )

    def work(item: Item) -> dict:
        return execute(
            client,
            served_name,
            item,
            settings,
            unique_cache_salt=unique_cache_salt,
            retry_wait=retry_wait,
        )

    if concurrency <= 1:
        for item in pending:
            record(item, work(item))
            progress()
    else:
        tasks: queue.Queue = queue.Queue()
        results: queue.Queue = queue.Queue()
        stop = threading.Event()
        for item in pending:
            tasks.put(item)

        def worker() -> None:
            while not stop.is_set():
                try:
                    item = tasks.get_nowait()
                except queue.Empty:
                    return
                results.put((item, work(item)))

        threads = [
            threading.Thread(target=worker, daemon=True)
            for _ in range(min(concurrency, len(pending)))
        ]
        for thread in threads:
            thread.start()
        try:
            received = 0
            while received < len(pending):
                try:
                    item, outcome = results.get(timeout=PROGRESS_SECONDS)
                except queue.Empty:
                    progress(force=True)
                    continue
                received += 1
                record(item, outcome)
                progress()
        finally:
            stop.set()
    progress(force=True)
    return {"sent": len(pending), "errors": state["errors"]}


def rows_complete(path: Path, items: list[Item]) -> bool:
    latest = latest_by_key(read_jsonl_repairing(path))
    return all(
        item.key in latest and latest[item.key].get("error") is None for item in items
    )


# --------------------------------------------------------------------------
# Environment


def run_text(command: list[str], timeout: float = 120) -> str | None:
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def vllm_version(vllm_bin: str) -> str | None:
    text = run_text([vllm_bin, "--version"], timeout=300)
    if text:
        return text.strip().splitlines()[-1].strip()
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None


def version_tuple(text: str | None) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\.(\d+)", text or "")
    return (int(match.group(1)), int(match.group(2))) if match else None


def gpu_memory_used_mib() -> int | None:
    text = run_text(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], 30
    )
    if not text:
        return None
    try:
        return sum(int(line.strip()) for line in text.splitlines() if line.strip())
    except ValueError:
        return None


def record_environment(
    workdir: Path,
    protocol_path: Path,
    bundle: Bundle,
    vllm_bin: str,
    log: Log,
) -> dict:
    packages = {}
    for name in ("vllm", "torch", "transformers", "flashinfer-python", "triton", "huggingface-hub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu_query = run_text(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        30,
    )
    nvidia_smi = run_text(["nvidia-smi"], 30)
    cuda_match = re.search(r"CUDA Version:\s*([\d.]+)", nvidia_smi or "")
    git_commit = run_text(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], 30)
    git_status = run_text(["git", "-C", str(PROJECT_ROOT), "status", "--porcelain"], 30)
    environment = {
        "schema_version": SCHEMA_VERSION,
        "recorded_at": utc_now(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": git_commit,
        "git_clean": None if git_status is None else git_status == "",
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "bundle_sha256": bundle.sha256,
        "vllm_bin": vllm_bin,
        "vllm_version": vllm_version(vllm_bin),
        "packages": packages,
        "gpus": gpu_query.splitlines() if gpu_query else None,
        "driver_cuda_version": cuda_match.group(1) if cuda_match else None,
        "nvidia_smi": nvidia_smi,
        "disk_free_gb": round(shutil.disk_usage(workdir).free / 1e9, 1),
        "hf_home": os.environ.get("HF_HOME"),
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    atomic_write_json(workdir / "environment" / f"environment-{stamp}.json", environment)
    atomic_write_json(workdir / "environment.json", environment)

    log(f"GPU: {', '.join(environment['gpus'] or ['not found (nvidia-smi missing)'])}")
    log(f"Driver CUDA version: {environment['driver_cuda_version']}")
    log(f"vLLM: {environment['vllm_version']}")
    log(f"Free disk: {environment['disk_free_gb']} GB")
    log(f"Code commit: {git_commit or 'unknown (not a git checkout)'}")
    if environment["gpus"] and not any("H100" in gpu for gpu in environment["gpus"]):
        log("WARNING: the protocol names an H100, and this GPU is different. Timings are only comparable within this machine.")
    found = version_tuple(environment["vllm_version"])
    if found is None or found < MINIMUM_VLLM:
        log(
            "WARNING: Inkling 2 Mini needs vLLM >= 0.35 (nightly). "
            f"Found {environment['vllm_version']}."
        )
    if environment["disk_free_gb"] < DISK_WARN_GB:
        log(f"WARNING: less than {DISK_WARN_GB} GB free; the two models need about 30 GB.")
    return environment


# --------------------------------------------------------------------------
# Server management


def serve_command(protocol: dict, model_key: str, vllm_bin: str, port: int, extra: list[str]) -> list[str]:
    model = protocol["models"][model_key]
    return [
        vllm_bin,
        "serve",
        model["repo_id"],
        *model["serve_args"],
        "--served-model-name",
        model["served_model_name"],
        "--host",
        protocol["server"]["host"],
        "--port",
        str(port),
        *extra,
    ]


def tail_line(path: Path) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - 4096))
        text = handle.read().decode("utf-8", "replace")
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
    lines = [line.strip() for line in re.split(r"[\r\n]+", text) if line.strip()]
    return lines[-1][:160] if lines else ""


def tail_lines(path: Path, count: int = 40) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-count:])


class Server:
    """Start a vLLM server for one model, or reuse a matching one already running."""

    def __init__(
        self,
        protocol: dict,
        model_key: str,
        workdir: Path,
        client: Client,
        log: Log,
        *,
        vllm_bin: str,
        port: int,
        extra_args: list[str],
        external: bool,
    ) -> None:
        self.protocol = protocol
        self.model_key = model_key
        self.served_name = protocol["models"][model_key]["served_model_name"]
        self.workdir = workdir
        self.client = client
        self.log = log
        self.command = serve_command(protocol, model_key, vllm_bin, port, extra_args)
        self.external = external
        self.process: subprocess.Popen | None = None
        self.log_path = workdir / "servers" / f"{model_key}.log"
        self.info: dict = {}

    def __enter__(self) -> "Server":
        if self.client.healthy():
            served = self.client.served_models()
            if self.served_name in served:
                self.log(f"Using the {self.served_name} server that is already running")
                self._record(reused=True, load_seconds=None)
                return self
            raise RunnerError(
                f"Another model ({', '.join(served)}) is being served on this port. "
                "Stop it first, for example with: pkill -f 'vllm serve'"
            )
        if self.external:
            raise RunnerError(
                f"No server is running. Start the {self.served_name} server yourself "
                "(see serve-command), or run the session without --external-server."
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log(f"Starting the {self.served_name} server:")
        self.log("  " + shlex.join(self.command))
        self.log(f"  Its log is {self.log_path}")
        handle = self.log_path.open("ab")
        started = time.monotonic()
        self.process = subprocess.Popen(
            self.command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        handle.close()
        timeout = self.protocol["server"]["health_timeout_seconds"]
        last_print = started
        while True:
            if self.process.poll() is not None:
                raise RunnerError(
                    f"The {self.served_name} server exited with code {self.process.returncode}. "
                    f"Last lines of {self.log_path}:\n{tail_lines(self.log_path)}"
                )
            if self.client.healthy():
                break
            now = time.monotonic()
            if now - started > timeout:
                self.stop()
                raise RunnerError(
                    f"The {self.served_name} server was not ready after {format_duration(timeout)}. "
                    f"Last lines of {self.log_path}:\n{tail_lines(self.log_path)}"
                )
            if now - last_print >= PROGRESS_SECONDS:
                last_print = now
                self.log(
                    f"  still loading ({format_duration(now - started)}): {tail_line(self.log_path)}"
                )
            time.sleep(3)
        load_seconds = time.monotonic() - started
        served = self.client.served_models()
        require(
            self.served_name in served,
            f"server is up but serves {served}, not {self.served_name}",
        )
        self.log(f"The {self.served_name} server is ready after {format_duration(load_seconds)}")
        self._record(reused=False, load_seconds=load_seconds)
        return self

    def _record(self, *, reused: bool, load_seconds: float | None) -> None:
        try:
            version = self.client.get_json("/version", 30)
        except Exception as failure:  # older servers may lack /version
            version = {"error": str(failure)}
        self.info = {
            "model_key": self.model_key,
            "command": self.command,
            "reused_running_server": reused,
            "ready_at": utc_now(),
            "load_seconds": load_seconds,
            "models": self.client.get_json("/v1/models", 30),
            "version": version,
        }
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        atomic_write_json(self.workdir / "servers" / f"{self.model_key}-{stamp}.json", self.info)

    def stop(self) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            return
        self.log(f"Stopping the {self.served_name} server")
        for sig, wait in ((signal.SIGINT, 60), (signal.SIGTERM, 30), (signal.SIGKILL, 30)):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                break
            try:
                process.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                continue
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            used = gpu_memory_used_mib()
            if used is None or used < GPU_FREE_MIB:
                break
            time.sleep(3)

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


# --------------------------------------------------------------------------
# Render check, smoke test and decoding decision


def rendered_prompt(client: Client, served_name: str, item: Item, effort: str) -> tuple[str, str]:
    """The prompt text the server builds for this effort, and where it came from.

    First choice: the prompt token ids of a real one-token chat completion, so
    the check covers the exact path the course-test requests take. Fallback:
    the /tokenize endpoint, which renders the same chat template.
    """
    body = build_body(served_name, item, {"max_tokens": 1, "temperature": 0.0, "reasoning_effort": effort}, None)
    body["return_token_ids"] = True
    try:
        token_ids = client.post_json("/v1/chat/completions", body, 120).get("prompt_token_ids")
    except Exception:
        token_ids = None
    source = "chat_completions"
    if not token_ids:
        source = "tokenize"
        token_ids = client.post_json(
            "/tokenize",
            {
                "model": served_name,
                "messages": item.messages,
                "chat_template_kwargs": {"reasoning_effort": effort},
                "add_generation_prompt": True,
            },
            60,
        )["tokens"]
    text = client.post_json("/detokenize", {"model": served_name, "tokens": token_ids}, 60)["prompt"]
    return source, text


def render_check(client: Client, served_name: str, item: Item, efforts: list[str], workdir: Path, log: Log) -> bool:
    """Read the effort line back from the rendered prompt. Returns True if confirmed for every effort."""
    results = {}
    for effort in efforts:
        expected = EFFORT_TEMPLATE_VALUES[effort]
        try:
            source, text = rendered_prompt(client, served_name, item, effort)
        except Exception as failure:
            results[effort] = {"status": "unavailable", "reason": str(failure)[:300]}
            continue
        path = workdir / "render_check" / f"{served_name}-{effort}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        found = re.findall(r"Thinking effort level:\s*([0-9.]+)", text)
        results[effort] = {
            "status": "ok" if found == [expected] else "mismatch",
            "source": source,
            "expected": expected,
            "found": found,
        }
    atomic_write_json(workdir / "render_check" / f"{served_name}.json", results)
    for effort, result in results.items():
        detail = result.get("found", result.get("reason", ""))
        log(f"Render check, effort {effort}: {result['status']} {detail} (via {result.get('source', 'nothing')})")
    wrong = [
        effort for effort, result in results.items()
        if result["status"] == "mismatch" and result["source"] == "chat_completions"
    ]
    require(
        not wrong,
        f"The prompt the model receives does not carry the requested reasoning effort for {wrong}. "
        "No course-test prompt was sent. See render_check/ in the work directory.",
    )
    verified = all(result["status"] == "ok" for result in results.values())
    if not verified:
        log(
            "WARNING: the server did not let me confirm the reasoning effort from the prompt. "
            "The smoke test will check instead that higher effort makes longer answers."
        )
    return verified


def check_effort_evidence(summaries: dict[str, dict]) -> None:
    """Without a confirmed prompt, require that effort visibly changes generation length."""
    none = summaries.get("none", {}).get("mean_completion_tokens") or 0
    high = summaries.get("high", {}).get("mean_completion_tokens") or 0
    require(
        high > 1.2 * none,
        f"Reasoning effort could not be confirmed: effort high averaged {high:.0f} generated tokens "
        f"and effort none {none:.0f}. Running would risk three identical runs under different "
        "names, so no course-test prompt was sent.",
    )


def smoke_summary(rows: list[dict], items: list[Item]) -> dict:
    by_key = latest_by_key(rows)
    finished = [by_key[item.key] for item in items if item.key in by_key]
    stopped = [row for row in finished if row.get("finish_reason") != "length"]
    empty = [
        row for row in stopped
        if row.get("error") is None and not clean_prediction(row.get("content") or "")
    ]
    exact = []
    f1 = []
    for item in items:
        row = by_key.get(item.key)
        if row is None or row.get("error") is not None:
            continue
        prediction = clean_prediction(row.get("content") or "")
        exact.append(float(metric_max_over_ground_truths(exact_match_score, prediction, item.accepted_answers)))
        f1.append(float(metric_max_over_ground_truths(f1_score, prediction, item.accepted_answers)))
    tokens = [row["completion_tokens"] for row in finished if row.get("completion_tokens") is not None]
    return {
        "rows": len(items),
        "errors": sum(row.get("error") is not None for row in finished),
        "cap_hits": sum(row.get("finish_reason") == "length" for row in finished),
        "empty_answers_among_finished": len(empty),
        "finished_normally": len(stopped),
        "exact_match_percent": 100 * sum(exact) / len(exact) if exact else None,
        "f1_percent": 100 * sum(f1) / len(f1) if f1 else None,
        "mean_completion_tokens": sum(tokens) / len(tokens) if tokens else None,
        "max_completion_tokens": max(tokens) if tokens else None,
    }


def decide_decoding(summaries: dict[str, dict], protocol: dict) -> dict:
    """Apply the protocol's pre-registered fallback rule to the smoke results."""
    decoding = protocol["decoding"]
    threshold = decoding["fallback_threshold"]
    decision = {}
    for effort, summary in summaries.items():
        rate = summary["cap_hits"] / summary["rows"] if summary["rows"] else 0.0
        use_sampling = rate >= threshold
        settings = dict(decoding["sampling_fallback"] if use_sampling else decoding["default"])
        decision[effort] = {
            "cap_hits": summary["cap_hits"],
            "smoke_rows": summary["rows"],
            "cap_hit_rate": rate,
            "decoding": "sampling_fallback" if use_sampling else "greedy",
            "settings": settings,
        }
    return decision


def check_smoke(summaries: dict[str, dict], log: Log) -> None:
    for name, summary in summaries.items():
        em = summary["exact_match_percent"]
        mean_tokens = summary["mean_completion_tokens"]
        log(
            f"Smoke {name}: {summary['rows']} prompts, {summary['errors']} failed, "
            f"{summary['cap_hits']} hit the token limit, "
            f"{summary['empty_answers_among_finished']} empty answers, "
            f"exact match {'n/a' if em is None else f'{em:.0f}%'} "
            "(training questions, a sanity check only)"
        )
        log(
            "  generated tokens per answer: mean "
            f"{'n/a' if mean_tokens is None else f'{mean_tokens:.0f}'}, "
            f"max {summary['max_completion_tokens']}"
        )
    failures = []
    for name, summary in summaries.items():
        if summary["errors"]:
            failures.append(f"{name}: {summary['errors']} requests failed")
        finished = summary["finished_normally"]
        if finished and summary["empty_answers_among_finished"] / finished > EMPTY_ANSWER_ABORT_RATE:
            failures.append(f"{name}: most answers came back empty, so answer parsing is broken")
    require(
        not failures,
        "The smoke test failed, so no course-test prompt was sent:\n  " + "\n  ".join(failures),
    )


# --------------------------------------------------------------------------
# Session


def model_labels(protocol: dict, model_key: str) -> list[tuple[str, str | None]]:
    if model_key == "inkling":
        return [
            (f"inkling-{effort}", effort)
            for effort in protocol["models"]["inkling"]["reasoning_efforts"]
        ]
    return [(model_key, None)]


def run_paths(workdir: Path, label: str) -> dict[str, Path]:
    base = workdir / "runs" / label
    return {
        "dir": base,
        "manifest": base / "manifest.json",
        "accuracy": base / "accuracy.jsonl",
        "latency": base / "latency.jsonl",
        "warmup": base / "warmup.jsonl",
    }


def label_settings(protocol: dict, model_key: str, effort: str | None, decision: dict | None) -> dict:
    model = protocol["models"][model_key]
    settings = {"max_tokens": model["max_tokens"], "reasoning_effort": effort}
    if model_key in protocol["decoding"]["applies_to"]:
        require(decision is not None and effort in decision, "decoding decision is missing")
        settings.update(decision[effort]["settings"])
    else:
        settings.update(protocol["decoding"]["default"])
    return settings


def ensure_manifest(path: Path, manifest: dict) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        for field in ("label", "model_key", "settings", "protocol_sha256", "debug_max_questions"):
            require(
                existing.get(field) == manifest.get(field),
                f"{path} was started with a different {field}. "
                "Use a new --workdir instead of mixing settings in one run.",
            )
        return
    atomic_write_json(path, manifest)


def model_complete(workdir: Path, protocol: dict, model_key: str, test: list[Item], timed: list[Item]) -> bool:
    for label, _ in model_labels(protocol, model_key):
        paths = run_paths(workdir, label)
        if not (rows_complete(paths["accuracy"], test) and rows_complete(paths["latency"], timed)):
            return False
    return True


def run_model(
    *,
    protocol: dict,
    model_key: str,
    workdir: Path,
    client: Client,
    bundle: Bundle,
    test: list[Item],
    timed: list[Item],
    log: Log,
    context: dict,
) -> None:
    model = protocol["models"][model_key]
    served_name = model["served_model_name"]
    smoke_items = training_items(bundle, protocol["smoke"]["question_ids"])
    warmup_items = training_items(bundle, protocol["latency_runs"]["warmup"]["question_ids"])
    labels = model_labels(protocol, model_key)

    decision_path = workdir / "decoding_decision.json"
    decision = None
    if model_key in protocol["decoding"]["applies_to"]:
        efforts = [effort for _, effort in labels]
        effort_confirmed = render_check(client, served_name, smoke_items[0], efforts, workdir, log)
        if decision_path.exists():
            decision = json.loads(decision_path.read_text(encoding="utf-8"))["efforts"]
            log("Reusing the decoding decision made earlier from the smoke test")
        else:
            summaries = {}
            for effort in efforts:
                smoke_settings = {"max_tokens": model["max_tokens"], "reasoning_effort": effort, **protocol["decoding"]["default"]}
                path = workdir / "smoke" / f"{served_name}-{effort}.jsonl"
                run_items(
                    client, served_name, smoke_items, smoke_settings, path,
                    label=f"{served_name}-{effort}", mode="smoke",
                    concurrency=protocol["smoke"]["concurrency"], unique_cache_salt=False, log=log,
                    retry_wait=context["retry_wait"],
                )
                summaries[effort] = smoke_summary(read_jsonl_repairing(path), smoke_items)
            check_smoke({f"{served_name}-{effort}": summary for effort, summary in summaries.items()}, log)
            if not effort_confirmed:
                check_effort_evidence(summaries)
            means = {effort: summaries[effort]["mean_completion_tokens"] or 0 for effort in efforts}
            if "none" in means and "high" in means and means["high"] <= means["none"]:
                log(
                    "WARNING: effort high produced no more tokens than effort none. "
                    "Check render_check/ to confirm the effort reaches the model."
                )
            decision = decide_decoding(summaries, protocol)
            test_started = any(
                run_paths(workdir, label)["accuracy"].exists() for label, _ in labels
            )
            atomic_write_json(
                decision_path,
                {
                    "decided_at": utc_now(),
                    "rule": protocol["decoding"]["fallback_rule"],
                    "threshold": protocol["decoding"]["fallback_threshold"],
                    "course_test_prompts_sent_before_decision": test_started,
                    "effort_confirmed_from_prompt": effort_confirmed,
                    "smoke_summaries": summaries,
                    "efforts": decision,
                },
            )
        for effort, choice in decision.items():
            log(
                f"Decoding for effort {effort}: {choice['decoding']} "
                f"({choice['cap_hits']}/{choice['smoke_rows']} smoke prompts hit the limit)"
            )
    else:
        path = workdir / "smoke" / f"{served_name}.jsonl"
        smoke_settings = {"max_tokens": model["max_tokens"], "reasoning_effort": None, **protocol["decoding"]["default"]}
        run_items(
            client, served_name, smoke_items, smoke_settings, path,
            label=served_name, mode="smoke",
            concurrency=protocol["smoke"]["concurrency"], unique_cache_salt=False, log=log,
            retry_wait=context["retry_wait"],
        )
        check_smoke({served_name: smoke_summary(read_jsonl_repairing(path), smoke_items)}, log)

    for label, effort in labels:
        settings = label_settings(protocol, model_key, effort, decision)
        paths = run_paths(workdir, label)
        ensure_manifest(
            paths["manifest"],
            {
                "schema_version": SCHEMA_VERSION,
                "label": label,
                "model_key": model_key,
                "repo_id": model["repo_id"],
                "revision": model["revision"],
                "served_model_name": served_name,
                "settings": settings,
                "protocol_sha256": context["protocol_sha256"],
                "bundle_sha256": bundle.sha256,
                "runner_sha256": context["runner_sha256"],
                "git_commit": context["git_commit"],
                "debug_max_questions": context["max_questions"],
                "extra_serve_args": context["extra_serve_args"],
                "created_at": utc_now(),
            },
        )
        run_items(
            client, served_name, test, settings, paths["accuracy"],
            label=label, mode="accuracy",
            concurrency=protocol["accuracy_runs"]["concurrency"], unique_cache_salt=False, log=log,
            retry_wait=context["retry_wait"],
        )

    for label, effort in labels:
        settings = label_settings(protocol, model_key, effort, decision)
        paths = run_paths(workdir, label)
        if rows_complete(paths["latency"], timed):
            log(f"{label} latency: all {len(timed)} rows already done")
            continue
        log(f"{label}: {len(warmup_items)} warm-up requests before timing")
        for item in warmup_items:
            outcome = execute(client, served_name, item, settings, unique_cache_salt=True, retry_wait=context["retry_wait"])
            append_jsonl(paths["warmup"], {"label": label, "question_id": item.question_id, **outcome})
        run_items(
            client, served_name, timed, settings, paths["latency"],
            label=label, mode="latency", concurrency=1, unique_cache_salt=True, log=log,
            retry_wait=context["retry_wait"],
        )

    for label, _ in labels:
        paths = run_paths(workdir, label)
        require(
            rows_complete(paths["accuracy"], test) and rows_complete(paths["latency"], timed),
            f"{label} still has failed rows. Run the session again to retry them.",
        )
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        manifest["completed_at"] = utc_now()
        atomic_write_json(paths["manifest"], manifest)


def pack(workdir: Path, log: Log) -> Path:
    archive = workdir.parent / f"{workdir.name}.tar.gz"
    temporary = archive.with_name(archive.name + ".tmp")
    with tarfile.open(temporary, "w:gz") as tar:
        tar.add(workdir, arcname=workdir.name)
    os.replace(temporary, archive)
    digest = sha256_file(archive)
    (archive.parent / (archive.name + ".sha256")).write_text(f"{digest}  {archive.name}\n")
    log(f"Packed {archive} ({archive.stat().st_size / 1e6:.1f} MB), sha256 {digest}")
    return archive


def default_workdir() -> Path:
    workspace = Path("/workspace")
    if workspace.is_dir():
        return workspace / "inkling-run"
    return PROJECT_ROOT / "outputs/runs/inkling-run"


def cmd_check(args: argparse.Namespace) -> int:
    protocol = load_protocol(args.protocol)
    args.workdir.mkdir(parents=True, exist_ok=True)
    log = Log(args.workdir / "session.log")
    bundle = Bundle(args.bundle or PROJECT_ROOT / protocol["input_bundle"]["path"], protocol)
    log(f"Input bundle verified: {bundle.sha256}")
    items = course_test_items(bundle)
    log(f"Course-test prompts: {len(items)} ({len(items) // 3} questions x 3 conditions)")
    record_environment(args.workdir, args.protocol, bundle, args.vllm_bin, log)
    log(f"Work directory: {args.workdir}")
    return 0


def cmd_serve_command(args: argparse.Namespace) -> int:
    protocol = load_protocol(args.protocol)
    print(shlex.join(serve_command(protocol, args.model, args.vllm_bin, args.port or protocol["server"]["port"], args.extra_serve_args)))
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    pack(args.workdir, Log())
    return 0


def cmd_session(args: argparse.Namespace) -> int:
    protocol = load_protocol(args.protocol)
    workdir: Path = args.workdir
    workdir.mkdir(parents=True, exist_ok=True)
    log = Log(workdir / "session.log")
    log(f"Session started in {workdir}")
    bundle = Bundle(args.bundle or PROJECT_ROOT / protocol["input_bundle"]["path"], protocol)
    environment = record_environment(workdir, args.protocol, bundle, args.vllm_bin, log)
    shutil.copyfile(args.protocol, workdir / "protocol.json")
    if args.max_questions is not None:
        log(f"DEBUG: only the first {args.max_questions} questions. These runs cannot be reported.")
    test = course_test_items(bundle, args.max_questions)
    timed = latency_items(protocol, test, args.max_questions)
    port = args.port or protocol["server"]["port"]
    client = Client(protocol["server"]["host"], port)
    context = {
        "protocol_sha256": environment["protocol_sha256"],
        "runner_sha256": environment["runner_sha256"],
        "git_commit": environment["git_commit"],
        "max_questions": args.max_questions,
        "extra_serve_args": args.extra_serve_args,
        "retry_wait": args.retry_wait,
    }
    started = time.monotonic()
    for model_key in protocol["run_order"]:
        if model_complete(workdir, protocol, model_key, test, timed):
            log(f"{model_key}: every run is already complete")
            continue
        served_name = protocol["models"][model_key]["served_model_name"]
        if args.external_server and client.healthy() and served_name not in client.served_models():
            log(f"{model_key}: skipped, because the running server serves another model")
            continue
        with Server(
            protocol, model_key, workdir, client, log,
            vllm_bin=args.vllm_bin, port=port,
            extra_args=args.extra_serve_args, external=args.external_server,
        ):
            run_model(
                protocol=protocol, model_key=model_key, workdir=workdir, client=client,
                bundle=bundle, test=test, timed=timed, log=log, context=context,
            )
    pending = [
        key for key in protocol["run_order"]
        if not model_complete(workdir, protocol, key, test, timed)
    ]
    if pending:
        log(f"Not finished yet: {', '.join(pending)}. Serve that model and run the session again.")
        return 1
    atomic_write_json(
        workdir / "SESSION_COMPLETE.json",
        {"completed_at": utc_now(), "session_seconds": time.monotonic() - started},
    )
    log(f"All runs are complete ({format_duration(time.monotonic() - started)} in this session).")
    archive = pack(workdir, log)
    log("Next, on your laptop, download the archive with:")
    log(f"  scp -P <PORT> root@<IP>:{archive} .")
    log("Then destroy the instance in the vast.ai console so billing stops.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--workdir", type=Path, default=default_workdir())
    parser.add_argument("--bundle", type=Path, default=None, help="defaults to the protocol's bundle path")
    parser.add_argument("--vllm-bin", default="vllm", help="vLLM executable (default: vllm on PATH)")
    subcommands = parser.add_subparsers(dest="command", required=True)

    subcommands.add_parser("check", help="record the machine and verify the input bundle")

    session = subcommands.add_parser("session", help="run the whole protocol (resumable)")
    session.add_argument("--port", type=int, default=None)
    session.add_argument(
        "--extra-serve-args", nargs=argparse.REMAINDER, default=[],
        help="flags appended to every vllm serve command; recorded in each run manifest",
    )
    session.add_argument(
        "--external-server", action="store_true",
        help="do not start servers; use the one already running",
    )
    session.add_argument("--max-questions", type=int, default=None, help=argparse.SUPPRESS)
    session.add_argument("--retry-wait", type=float, default=5.0, help=argparse.SUPPRESS)

    serve = subcommands.add_parser("serve-command", help="print the vllm serve command for a model")
    serve.add_argument("model", choices=["inkling", "qwen3"])
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--extra-serve-args", nargs=argparse.REMAINDER, default=[])

    subcommands.add_parser("pack", help="pack the work directory into a .tar.gz")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {
        "check": cmd_check,
        "session": cmd_session,
        "serve-command": cmd_serve_command,
        "pack": cmd_pack,
    }
    try:
        return handlers[args.command](args)
    except RunnerError as failure:
        print(f"\nSTOPPED: {failure}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again to resume.", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
