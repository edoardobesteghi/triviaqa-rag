"""Run/resume the three declared local Kev/top-2 tests, or audit them offline."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.setup_kev_local import runtime_env
from triviaqa_rag.config import MODEL_DIR, SPLIT_DIR
from triviaqa_rag.decision_ablation import audit_ablation, run_ablation
from triviaqa_rag.decision_controller import ControllerError, KevController
from triviaqa_rag.generator import MLXGenerator


@contextmanager
def owned_server(runtime: Path, port: int, log_path: Path):
    if not 1 <= port <= 65535:
        raise ValueError("port must be in [1,65535]")
    with socket.socket() as check:
        check.bind(("127.0.0.1", port))
    model = json.loads((runtime / "model.json").read_text())
    env = runtime_env(runtime)
    env["HF_HUB_OFFLINE"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        process = subprocess.Popen([
            str(runtime / ".venv/bin/python"), "-m", "kev.serve", "--run",
            f"{model['model']}@{model['revision']}", "--host", "127.0.0.1", "--port", str(port),
        ], cwd=runtime / "source", env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            client = KevController(f"http://127.0.0.1:{port}", timeout=2.0)
            deadline = time.monotonic() + 120
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"owned Kev server exited; see {log_path}")
                try:
                    client.metadata()
                    break
                except ControllerError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Kev startup timed out; see {log_path}")
                    time.sleep(0.25)
            yield client.base_url
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/kev-top2-three-tests-2026-11-11")
    parser.add_argument("--original-dir", type=Path, default=ROOT / "results/kev-development-2026-11-11")
    parser.add_argument("--runtime", type=Path, default=ROOT / "output/kev-runtime")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    if not args.audit_only:
        log = ROOT / "docs/agent-work/kev-top2-three-tests-20261111/server.log"
        with owned_server(args.runtime.resolve(), args.port, log) as url:
            summary = run_ablation(
                original_dir=args.original_dir, split_dir=SPLIT_DIR, run_dir=args.run_dir,
                runtime_dir=args.runtime.resolve(), generator_factory=lambda config: MLXGenerator(MODEL_DIR, config),
                kev_url=url,
            )
            print(json.dumps(summary, indent=2), flush=True)
    audit = audit_ablation(args.run_dir, args.original_dir, SPLIT_DIR)
    print(json.dumps({k: audit[k] for k in ("status", "rows", "tests", "fixed_changed_questions", "kev_action_changed_questions", "original_kev_replication_changed_ids")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
