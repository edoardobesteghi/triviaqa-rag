"""Run/resume the three semantic Kev experiments using an owned offline server."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_kev_top2_tests import owned_server
from triviaqa_rag.config import MODEL_DIR, SPLIT_DIR
from triviaqa_rag.decision_evidence_tests import run_study
from triviaqa_rag.decision_evidence_audit import audit_study
from triviaqa_rag.generator import MLXGenerator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/kev-evidence-tests-2026-11-11")
    parser.add_argument("--original-dir", type=Path, default=ROOT / "results/kev-development-2026-11-11")
    parser.add_argument("--runtime", type=Path, default=ROOT / "output/kev-runtime")
    parser.add_argument("--top2-dir", type=Path, default=ROOT / "results/kev-top2-three-tests-2026-11-11")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args()
    log = ROOT / "docs/agent-work/kev-evidence-tests-20261111/server.log"
    if not args.audit_only:
        with owned_server(args.runtime.resolve(), args.port, log) as url:
            summary = run_study(
                original_dir=args.original_dir, split_dir=SPLIT_DIR, run_dir=args.run_dir,
                runtime_dir=args.runtime.resolve(), generator_factory=lambda config: MLXGenerator(MODEL_DIR, config), kev_url=url)
            print(json.dumps(summary, indent=2), flush=True)
    audit = audit_study(args.run_dir, args.original_dir, args.top2_dir, SPLIT_DIR)
    print(json.dumps({k: audit[k] for k in ("status", "qa_rows", "synthetic_diagnostic", "control_replication_changed_ids")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
