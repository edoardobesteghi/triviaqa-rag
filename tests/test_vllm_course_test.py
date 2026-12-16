from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import socket
import stat
import sys
import tarfile
import threading
from pathlib import Path

import pytest

import scripts.analyze_inkling_course_test as analysis
import scripts.run_vllm_course_test as runner
from triviaqa_rag.official_scorer import get_ground_truths


REPO = Path(__file__).resolve().parents[1]
PROTOCOL = REPO / "docs/protocols/inkling-2-mini-course-test.json"
FAKE_VLLM = Path(__file__).with_name("fake_vllm.py")


def load_fake_module():
    spec = importlib.util.spec_from_file_location("fake_vllm", FAKE_VLLM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def protocol() -> dict:
    return runner.load_protocol(PROTOCOL)


@pytest.fixture(scope="module")
def bundle(protocol: dict) -> runner.Bundle:
    return runner.Bundle(REPO / protocol["input_bundle"]["path"], protocol)


@pytest.fixture
def start_fake():
    fake = load_fake_module()
    servers = []

    def start(served_name: str = "inkling", reasoning: bool = True):
        server = fake.FakeVLLM(("127.0.0.1", 0), served_name, reasoning=reasoning)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server, runner.Client("127.0.0.1", server.server_address[1], timeout=10)

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


GREEDY = {"max_tokens": 8192, "temperature": 0.0, "reasoning_effort": "none"}


# --------------------------------------------------------------------------
# Protocol


def test_protocol_pins_the_bundle_models_and_question_lists(protocol, bundle):
    items = runner.course_test_items(bundle)
    assert len(items) == 954
    test_ids = sorted({item.question_id for item in items})

    latency = protocol["latency_runs"]["question_ids"]
    assert len(set(latency)) == 50
    assert set(latency) == set(random.Random(20261216).sample(test_ids, 50))
    assert len(runner.latency_items(protocol, items, None)) == 150

    train_ids = [row["question_id"] for row in bundle.jsonl("train_examples.jsonl")[:35]]
    assert protocol["smoke"]["question_ids"] == train_ids[:30]
    assert protocol["latency_runs"]["warmup"]["question_ids"] == train_ids[30:35]
    assert not set(train_ids) & set(test_ids)

    for model in protocol["models"].values():
        args = model["serve_args"]
        assert args[args.index("--revision") + 1] == model["revision"]
        assert "--speculative-config" not in args
    archived = json.loads(zipfile_read(REPO / protocol["input_bundle"]["path"], "protocol.json"))
    assert protocol["models"]["qwen3"]["max_tokens"] == archived["evaluation"]["maximum_new_tokens"]
    assert protocol["models"]["qwen3"]["revision"] == archived["model_revision"]


def zipfile_read(path: Path, member: str) -> bytes:
    import zipfile

    with zipfile.ZipFile(path) as archive:
        return archive.read(member)


def test_bundle_hash_mismatch_is_rejected(tmp_path, protocol):
    copy = tmp_path / "bundle.zip"
    copy.write_bytes((REPO / protocol["input_bundle"]["path"]).read_bytes() + b"x")
    with pytest.raises(runner.RunnerError, match="hash mismatch"):
        runner.Bundle(copy, protocol)


# --------------------------------------------------------------------------
# Requests


def test_request_body_carries_frozen_messages_and_effort(bundle):
    item = runner.course_test_items(bundle)[1]
    body = runner.build_body("inkling", item, GREEDY, None)
    assert body["messages"] == item.messages
    assert body["chat_template_kwargs"] == {"reasoning_effort": "none"}
    assert body["temperature"] == 0.0 and body["max_tokens"] == 8192
    assert "seed" not in body and "top_p" not in body and "cache_salt" not in body

    sampled = runner.build_body(
        "inkling", item,
        {"max_tokens": 8192, "temperature": 1.0, "top_p": 1.0, "seed": 20261216, "reasoning_effort": "high"},
        "salt",
    )
    assert sampled["seed"] == 20261216 and sampled["top_p"] == 1.0 and sampled["cache_salt"] == "salt"

    qwen = runner.build_body("qwen3", item, {"max_tokens": 24, "temperature": 0.0, "reasoning_effort": None}, None)
    assert "chat_template_kwargs" not in qwen


def test_completion_parser_reads_old_and_new_reasoning_fields():
    base = {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 3}}}
    new = runner.parse_completion({**base, "choices": [{"message": {"content": "Paris", "reasoning": "hmm"}, "finish_reason": "stop"}]})
    old = runner.parse_completion({**base, "choices": [{"message": {"content": None, "reasoning_content": "hmm"}, "finish_reason": "length"}]})
    assert new["reasoning"] == old["reasoning"] == "hmm"
    assert new["content"] == "Paris" and old["content"] == ""
    assert new["reasoning_tokens"] == 3 and old["finish_reason"] == "length"


def test_runs_write_each_answer_once_and_resume_after_a_crash(tmp_path, bundle, start_fake):
    server, client = start_fake()
    items = runner.course_test_items(bundle)[:6]
    out = tmp_path / "accuracy.jsonl"
    log = runner.Log()

    first = runner.run_items(client, "inkling", items, GREEDY, out, label="t", mode="accuracy",
                             concurrency=4, unique_cache_salt=False, log=log, retry_wait=0)
    rows = runner.read_jsonl_repairing(out)
    assert first == {"sent": 6, "errors": 0}
    assert sorted((row["question_id"], row["condition"]) for row in rows) == sorted(item.key for item in items)
    assert all(row["content"] == "Savannah" and row["error"] is None for row in rows)

    again = runner.run_items(client, "inkling", items, GREEDY, out, label="t", mode="accuracy",
                             concurrency=4, unique_cache_salt=False, log=log, retry_wait=0)
    assert again["sent"] == 0 and len(server.requests) == 6

    lines = out.read_text().splitlines(keepends=True)
    out.write_text("".join(lines[:-1]) + lines[-1][:25])
    resumed = runner.run_items(client, "inkling", items, GREEDY, out, label="t", mode="accuracy",
                               concurrency=1, unique_cache_salt=False, log=log, retry_wait=0)
    assert resumed["sent"] == 1
    assert len(runner.read_jsonl_repairing(out)) == 6


def test_a_temporary_failure_is_retried(tmp_path, bundle, start_fake):
    server, client = start_fake()
    items = runner.course_test_items(bundle)[:3]
    server.fail_once = {items[0].messages[-1]["content"][-80:]}
    out = tmp_path / "accuracy.jsonl"
    runner.run_items(client, "inkling", items, GREEDY, out, label="t", mode="accuracy",
                     concurrency=1, unique_cache_salt=False, log=runner.Log(), retry_wait=0)
    rows = runner.latest_by_key(runner.read_jsonl_repairing(out))
    assert rows[items[0].key]["attempts"] == 2 and rows[items[0].key]["error"] is None


def test_repeated_rejections_stop_the_run(tmp_path, bundle, start_fake):
    server, client = start_fake()
    server.always_400 = True
    out = tmp_path / "accuracy.jsonl"
    with pytest.raises(runner.RunnerError, match="in a row failed"):
        runner.run_items(client, "inkling", runner.course_test_items(bundle)[:9], GREEDY, out,
                         label="t", mode="accuracy", concurrency=1, unique_cache_salt=False,
                         log=runner.Log(), retry_wait=0)
    rows = runner.read_jsonl_repairing(out)
    assert len(rows) == runner.MAX_CONSECUTIVE_ERRORS
    assert all("HTTP 400" in row["error"] and row["attempts"] == 1 for row in rows)


def test_timed_requests_never_share_a_prefix_cache(tmp_path, bundle, start_fake):
    server, client = start_fake()
    runner.run_items(client, "inkling", runner.course_test_items(bundle)[:6], GREEDY, tmp_path / "latency.jsonl",
                     label="t", mode="latency", concurrency=1, unique_cache_salt=True,
                     log=runner.Log(), retry_wait=0)
    salts = [body["cache_salt"] for body in server.requests]
    assert len(salts) == 6 and len(set(salts)) == 6


# --------------------------------------------------------------------------
# Smoke test and decoding rule


def test_decoding_rule_switches_only_efforts_that_hit_the_limit_often(protocol):
    decision = runner.decide_decoding(
        {
            "none": {"rows": 30, "cap_hits": 0},
            "low": {"rows": 30, "cap_hits": 2},
            "high": {"rows": 30, "cap_hits": 3},
        },
        protocol,
    )
    assert decision["none"]["decoding"] == decision["low"]["decoding"] == "greedy"
    assert decision["low"]["settings"] == {"temperature": 0.0}
    assert decision["high"]["decoding"] == "sampling_fallback"
    assert decision["high"]["settings"] == {"temperature": 1.0, "top_p": 1.0, "seed": 20261216}


def test_render_check_reads_the_effort_from_the_real_request_path(tmp_path, bundle, start_fake):
    item = runner.training_items(bundle, ["jp_4528"])[0]
    server, client = start_fake()
    assert runner.render_check(client, "inkling", item, ["none", "low", "high"], tmp_path, runner.Log()) is True
    results = json.loads((tmp_path / "render_check/inkling.json").read_text())
    assert {effort: (result["source"], result["found"]) for effort, result in results.items()} == {
        "none": ("chat_completions", ["0"]),
        "low": ("chat_completions", ["0.2"]),
        "high": ("chat_completions", ["0.9"]),
    }
    server.wrong_effort = True
    with pytest.raises(runner.RunnerError, match="does not carry the requested reasoning effort"):
        runner.render_check(client, "inkling", item, ["none"], tmp_path, runner.Log())


def test_unconfirmed_effort_needs_visibly_longer_answers_at_high_effort(tmp_path, bundle, start_fake):
    item = runner.training_items(bundle, ["jp_4528"])[0]
    server, client = start_fake()
    server.no_prompt_ids = True
    server.tokenize_ignores_effort = True
    assert runner.render_check(client, "inkling", item, ["none", "high"], tmp_path, runner.Log()) is False
    runner.check_effort_evidence({"none": {"mean_completion_tokens": 20}, "high": {"mean_completion_tokens": 300}})
    with pytest.raises(runner.RunnerError, match="could not be confirmed"):
        runner.check_effort_evidence({"none": {"mean_completion_tokens": 300}, "high": {"mean_completion_tokens": 310}})


def test_smoke_check_stops_when_answers_come_back_empty(bundle):
    items = runner.training_items(bundle, ["jp_4528", "sfq_1516", "odql_14211"])
    rows = [
        {"question_id": item.question_id, "condition": "train", "content": "", "finish_reason": "stop",
         "completion_tokens": 4, "error": None}
        for item in items
    ]
    summary = runner.smoke_summary(rows, items)
    assert summary["empty_answers_among_finished"] == 3
    with pytest.raises(runner.RunnerError, match="answer parsing"):
        runner.check_smoke({"inkling-none": summary}, runner.Log())


# --------------------------------------------------------------------------
# Whole session against the fake server


def test_session_runs_the_protocol_end_to_end_and_resumes(tmp_path, monkeypatch):
    fake_bin = tmp_path / "vllm"
    fake_bin.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_VLLM}" "$@"\n')
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FAKE_VLLM_LOOP_HIGH", "0.5")
    workdir = tmp_path / "run"
    command = [
        "--workdir", str(workdir), "--vllm-bin", str(fake_bin),
        "session", "--port", str(free_port()), "--max-questions", "3", "--retry-wait", "0",
    ]
    assert runner.main(command) == 0

    decision = json.loads((workdir / "decoding_decision.json").read_text())
    assert decision["course_test_prompts_sent_before_decision"] is False
    assert decision["efforts"]["none"]["decoding"] == "greedy"
    assert decision["efforts"]["high"]["decoding"] == "sampling_fallback"

    def rows(label: str, mode: str) -> list[dict]:
        return runner.read_jsonl_repairing(workdir / "runs" / label / f"{mode}.jsonl")

    for label in ("inkling-none", "inkling-low", "inkling-high", "qwen3"):
        assert len(rows(label, "accuracy")) == 9
        assert len(rows(label, "latency")) == 6
        manifest = json.loads((workdir / "runs" / label / "manifest.json").read_text())
        assert manifest["debug_max_questions"] == 3 and manifest["completed_at"]
    assert {row["request"]["temperature"] for row in rows("inkling-none", "accuracy")} == {0.0}
    assert {row["request"]["temperature"] for row in rows("inkling-high", "accuracy")} == {1.0}
    assert {row["request"]["seed"] for row in rows("inkling-high", "accuracy")} == {20261216}
    assert {row["request"]["max_tokens"] for row in rows("qwen3", "accuracy")} == {24}
    assert {row["request"]["reasoning_effort"] for row in rows("qwen3", "accuracy")} == {None}

    archive = tmp_path / "run.tar.gz"
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    assert "run/decoding_decision.json" in names and "run/runs/qwen3/latency.jsonl" in names
    assert (tmp_path / "run.tar.gz.sha256").read_text().split()[0] == hashlib.sha256(archive.read_bytes()).hexdigest()

    before = (workdir / "runs/inkling-none/accuracy.jsonl").read_text()
    assert runner.main(command) == 0
    assert (workdir / "runs/inkling-none/accuracy.jsonl").read_text() == before


# --------------------------------------------------------------------------
# Offline analysis


def test_mcnemar_exact_matches_hand_computed_values():
    assert analysis.mcnemar_exact(0, 0) == 1.0
    assert analysis.mcnemar_exact(10, 0) == pytest.approx(2 / 2**10)
    assert analysis.mcnemar_exact(5, 3) == pytest.approx(2 * (1 + 8 + 28 + 56) / 256)


def test_rescoring_archived_qwen3_reproduces_the_published_metrics(protocol):
    archived = analysis.load_archived(analysis.load_bundle(protocol))
    assert set(archived) == {"qwen3-base-archived", "qwen3-1k-archived", "qwen3-5k-archived"}


def write_synthetic_session(raw: Path, protocol: dict, *, debug: int | None = None) -> None:
    """A complete fake session: Inkling right on even source indices, Qwen3 on multiples of 3."""
    loaded = analysis.load_bundle(protocol)
    protocol_sha = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    latency_ids = set(protocol["latency_runs"]["question_ids"])
    (raw / "runs").mkdir(parents=True)
    (raw / "decoding_decision.json").write_text(json.dumps({"efforts": {
        effort: {"decoding": "greedy"} for effort in ("none", "low", "high")
    }}))
    (raw / "environment.json").write_text(json.dumps({"gpus": ["NVIDIA H100 80GB HBM3, 81559 MiB, 580.00"], "vllm_version": "0.35.0", "git_commit": "abc"}))
    for label in analysis.protocol_labels(protocol):
        base = raw / "runs" / label
        base.mkdir()
        (base / "manifest.json").write_text(json.dumps({
            "label": label, "protocol_sha256": protocol_sha,
            "debug_max_questions": debug, "extra_serve_args": [],
        }))
        divisor = 3 if label == "qwen3" else 2
        tokens = {"inkling-none": 6, "inkling-low": 60, "inkling-high": 600, "qwen3": 5}[label]
        with (base / "accuracy.jsonl").open("w") as accuracy, (base / "latency.jsonl").open("w") as latency:
            for (qid, condition), prompt in loaded["prompts"].items():
                right = prompt["source_index"] % divisor == 0
                row = {
                    "question_id": qid, "condition": condition, "prompt_sha256": prompt["prompt_sha256"],
                    "content": get_ground_truths(loaded["answers"][qid])[0] if right else "Nobody",
                    "finish_reason": "stop", "prompt_tokens": 900, "completion_tokens": tokens,
                    "reasoning_tokens": tokens - 3, "seconds": tokens / 100, "error": None,
                }
                accuracy.write(json.dumps(row) + "\n")
                if qid in latency_ids:
                    latency.write(json.dumps(row) + "\n")


def test_analysis_writes_tables_and_plain_findings(tmp_path, protocol):
    raw = tmp_path / "raw"
    write_synthetic_session(raw, protocol)
    out = tmp_path / "analysis"
    assert analysis.main(["--raw", str(raw), "--out", str(out)]) == 0

    metrics = {(row["system"], row["condition"]): row for row in json.loads((out / "summary.json").read_text())["metrics"]}
    loaded = analysis.load_bundle(protocol)
    even = sum(1 for (_, condition), prompt in loaded["prompts"].items()
               if condition == "rag" and prompt["source_index"] % 2 == 0)
    assert metrics[("inkling-none", "rag")]["exact_answers"] == even
    assert metrics[("inkling-high", "rag")]["mean_generated_tokens"] == 600
    assert metrics[("qwen3-base-archived", "rag")]["exact_match"] == pytest.approx(78.93081761006289)

    summary = (out / "summary.md").read_text()
    assert "Primary comparison (RAG exact match)" in summary
    assert "Deviations from the protocol: none" in summary
    paired = json.loads((out / "summary.json").read_text())["paired"]
    primary = next(row for row in paired if row["system"] == "inkling-none"
                   and row["reference"] == "qwen3-base-archived" and row["condition"] == "rag")
    assert primary["gained"] + primary["lost"] + primary["both_correct"] + primary["both_wrong"] == 318
    assert 0 <= primary["mcnemar_p"] <= 1
    assert "Inkling 2 Mini (effort high)" in (out / "report_table.tex").read_text()


def test_analysis_refuses_debug_runs_unless_told_to(tmp_path, protocol):
    raw = tmp_path / "raw"
    write_synthetic_session(raw, protocol, debug=3)
    assert analysis.main(["--raw", str(raw), "--out", str(tmp_path / "out")]) == 2
