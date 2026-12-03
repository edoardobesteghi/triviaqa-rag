from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import (
    DATA_ARCHIVE,
    EVIDENCE_DIR,
    FINAL_EVALUATION_DRAFT_PROTOCOL,
    FINAL_EVALUATION_FROZEN_PROTOCOL,
    FINAL_TEST_EVIDENCE_DIR,
    FINAL_TEST_EVIDENCE_MANIFEST,
    MODEL_DIR,
    MODEL_REPO,
    MODEL_REVISION,
    OUTPUT_DIR,
    PROCESSED_DIR,
    PROMPT_STUDY_EVIDENCE_DIR,
    PROMPT_STUDY_EVIDENCE_MANIFEST,
    RAW_QA_DIR,
    SMOL_MODEL_DIR,
    SMOL_SOURCE_DIR,
    SPLIT_DIR,
    BenchmarkConfig,
    ChunkConfig,
    GenerationConfig,
)
from .data import (
    download_dataset_archive,
    extract_evidence_for_questions,
    load_split,
    prepare_splits,
    validate_evidence_limit,
)
from .final_evaluation import (
    audit_final_evaluation,
    default_output_name,
    expected_questions,
    freeze_protocol,
    load_frozen_protocol,
    prepare_test_evidence,
    run_final_evaluation,
    write_draft_protocol,
)
from .generator import MLXGenerator
from .model_preparation import prepare_smollm2
from .paired_study import (
    PromptStudyConfig,
    create_study_context,
    prepare_study_evidence,
    run_prompt_study,
    write_combined_question_pairs,
)
from .provenance import atomic_write_json
from .retrieval_study import (
    RETRIEVAL_STUDY_EVIDENCE_DIR,
    RETRIEVAL_STUDY_EVIDENCE_MANIFEST,
    RETRIEVAL_STUDY_RUN_NAME,
    RetrievalStudyConfig,
    create_retrieval_study_context,
    prepare_retrieval_study_evidence,
    run_development,
    run_holdout,
)
from .runner import DataPaths, create_run_context, run_benchmark


def _settings(args: argparse.Namespace) -> BenchmarkConfig:
    conditions = tuple(item.strip() for item in args.conditions.split(",") if item.strip())
    return BenchmarkConfig(
        split=args.split,
        limit=args.limit,
        retrieval_k=args.retrieval_k,
        rag_k=args.rag_k,
        conditions=conditions,
        chunk=ChunkConfig(words=args.chunk_words, overlap=args.chunk_overlap),
        generation=GenerationConfig(
            max_new_tokens=args.max_new_tokens,
            max_input_tokens=args.max_input_tokens,
        ),
    )


def _data_paths() -> DataPaths:
    return DataPaths(
        split_dir=SPLIT_DIR,
        evidence_dir=EVIDENCE_DIR,
        evidence_manifest=PROCESSED_DIR / "evidence_manifest.json",
        archive_path=DATA_ARCHIVE,
    )


def command_download_data(args: argparse.Namespace) -> int:
    result = download_dataset_archive(Path(args.destination))
    print(json.dumps(result, indent=2))
    return 0


def command_prepare(args: argparse.Namespace) -> int:
    archive_path = Path(args.archive)
    if not archive_path.exists():
        raise FileNotFoundError(
            f"{archive_path} is missing; run `triviaqa-rag download-data` first"
        )
    splits, manifest = prepare_splits(archive_path, RAW_QA_DIR, SPLIT_DIR)
    validate_evidence_limit(args.evidence_limit, splits["validation"])
    evidence_manifest = extract_evidence_for_questions(
        archive_path,
        splits["validation"][: args.evidence_limit],
        EVIDENCE_DIR,
    )
    print(
        json.dumps(
            {
                "archive_sha256": manifest["archive"]["sha256"],
                "split_counts": {
                    split: len(questions) for split, questions in splits.items()
                },
                "evidence_questions": evidence_manifest["question_count"],
                "evidence_files": evidence_manifest["extracted_files"],
                "missing_evidence_files": len(evidence_manifest["missing_files"]),
            },
            indent=2,
        )
    )
    return 0


def command_download_model(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    model_dir = Path(args.destination)
    model_dir.mkdir(parents=True, exist_ok=True)
    resolved = snapshot_download(
        repo_id=MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=model_dir,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.md",
        ],
    )
    files = [path for path in model_dir.rglob("*") if path.is_file()]
    total_bytes = sum(path.stat().st_size for path in files)
    manifest = {
        "repo_id": MODEL_REPO,
        "revision": MODEL_REVISION,
        "resolved_path": resolved,
        "files": len(files),
        "bytes": total_bytes,
        "license": "Apache-2.0",
    }
    atomic_write_json(model_dir / "download_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0


def command_benchmark(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.validate()
    paths = _data_paths()
    model_path = Path(args.model_path)
    run_name = args.run_name or (
        f"validation-{settings.limit}-qwen2.5-1.5b-instruct-4bit"
    )
    context = create_run_context(
        settings,
        paths,
        model_path,
        Path(args.output_root),
        run_name,
    )

    def factory():
        return MLXGenerator(
            model_path=model_path,
            generation=settings.generation,
        )

    summary = run_benchmark(
        context,
        settings,
        paths,
        factory,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["successful"] else 1


def _study_settings(args: argparse.Namespace) -> PromptStudyConfig:
    return PromptStudyConfig(
        split=args.split,
        offset=args.offset,
        limit=args.limit,
        retrieval_k=args.retrieval_k,
        rag_k=args.rag_k,
        chunk=ChunkConfig(words=args.chunk_words, overlap=args.chunk_overlap),
        generation=GenerationConfig(
            max_new_tokens=args.max_new_tokens,
            max_input_tokens=args.max_input_tokens,
        ),
    )


def command_prepare_prompt_study(args: argparse.Namespace) -> int:
    evidence_dir = Path(args.evidence_dir)
    result = prepare_study_evidence(
        Path(args.archive),
        SPLIT_DIR,
        evidence_dir,
        args.offset,
        args.limit,
    )
    print(json.dumps(result, indent=2))
    return 0


def command_prompt_study(args: argparse.Namespace) -> int:
    settings = _study_settings(args)
    settings.validate()
    evidence_dir = Path(args.evidence_dir)
    evidence_manifest = Path(args.evidence_manifest)
    paths = DataPaths(
        split_dir=SPLIT_DIR,
        evidence_dir=evidence_dir,
        evidence_manifest=evidence_manifest,
        archive_path=Path(args.archive),
    )
    model_path = Path(args.model_path)
    run_name = args.run_name or (
        f"prompt-study-validation-{settings.offset}-"
        f"{settings.offset + settings.limit}-qwen2.5-1.5b-instruct-4bit"
    )
    context = create_study_context(
        settings,
        paths,
        model_path,
        Path(args.output_root),
        run_name,
    )

    def factory():
        return MLXGenerator(
            model_path=model_path,
            generation=settings.generation,
        )

    summary = run_prompt_study(
        context,
        settings,
        paths,
        factory,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["successful"] else 1


def command_prompt_study_report(args: argparse.Namespace) -> int:
    rows = write_combined_question_pairs(
        [Path(item) for item in args.run_dir],
        Path(args.output_csv),
    )
    print(
        json.dumps(
            {
                "run_directories": args.run_dir,
                "output_csv": str(Path(args.output_csv).resolve()),
                "rows": rows,
            },
            indent=2,
        )
    )
    return 0


def _retrieval_study_paths(args: argparse.Namespace) -> DataPaths:
    return DataPaths(
        split_dir=SPLIT_DIR,
        evidence_dir=Path(args.evidence_dir),
        evidence_manifest=Path(args.evidence_manifest),
        archive_path=Path(args.archive),
    )


def _retrieval_study_context(
    args: argparse.Namespace,
    settings: RetrievalStudyConfig,
    paths: DataPaths,
):
    return create_retrieval_study_context(
        settings,
        paths,
        Path(args.model_path),
        Path(args.output_root),
        args.run_name,
    )


def command_prepare_retrieval_study(args: argparse.Namespace) -> int:
    result = prepare_retrieval_study_evidence(
        Path(args.archive),
        SPLIT_DIR,
        Path(args.evidence_dir),
        RetrievalStudyConfig(),
    )
    print(json.dumps(result, indent=2))
    return 0


def command_retrieval_study_development(args: argparse.Namespace) -> int:
    settings = RetrievalStudyConfig()
    paths = _retrieval_study_paths(args)
    context = _retrieval_study_context(args, settings, paths)
    summary = run_development(
        context,
        settings,
        paths,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))
    return 0


def command_retrieval_study_holdout(args: argparse.Namespace) -> int:
    settings = RetrievalStudyConfig()
    paths = _retrieval_study_paths(args)
    context = _retrieval_study_context(args, settings, paths)

    def factory():
        return MLXGenerator(
            model_path=Path(args.model_path),
            generation=settings.generation,
        )

    summary = run_holdout(
        context,
        settings,
        paths,
        factory,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["successful"] else 1


def command_check(args: argparse.Namespace) -> int:
    import jupyterlab
    import nbformat
    from .official_scorer import normalize_answer

    run_path = Path(args.summary)
    summary = json.loads(run_path.read_text(encoding="utf-8"))
    checks = {
        "jupyterlab": jupyterlab.__version__,
        "notebook_format": nbformat.__version__,
        "normalize_answer": normalize_answer("The  U.S.A."),
        "run_complete": summary.get("complete"),
        "run_successful": summary.get("successful"),
        "run_fingerprint": summary.get("run_fingerprint"),
    }
    print(json.dumps(checks, indent=2))
    return 0 if summary.get("successful") else 1


def _final_protocol(args: argparse.Namespace):
    if args.phase == "test":
        return load_frozen_protocol(
            Path(args.frozen),
            _final_paths("test"),
        )
    path = Path(args.draft)
    if path.is_file():
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("freeze_status") != "draft":
            raise ValueError("smoke phase requires a draft protocol")
        from .final_evaluation import FinalEvaluationProtocol

        return FinalEvaluationProtocol.from_dict(document["protocol"])
    from .final_evaluation import canonical_final_evaluation_protocol

    return canonical_final_evaluation_protocol()


def _final_paths(phase: str) -> DataPaths:
    if phase == "smoke":
        return DataPaths(
            split_dir=SPLIT_DIR,
            evidence_dir=EVIDENCE_DIR,
            evidence_manifest=PROCESSED_DIR / "evidence_manifest.json",
            archive_path=DATA_ARCHIVE,
        )
    return DataPaths(
        split_dir=SPLIT_DIR,
        evidence_dir=FINAL_TEST_EVIDENCE_DIR,
        evidence_manifest=FINAL_TEST_EVIDENCE_MANIFEST,
        archive_path=DATA_ARCHIVE,
    )


def command_final_prepare_model(args: argparse.Namespace) -> int:
    result = prepare_smollm2(
        Path(args.source_path),
        Path(args.output_path),
    )
    print(json.dumps(result, indent=2))
    return 0


def command_final_prepare_test_evidence(args: argparse.Namespace) -> int:
    result = prepare_test_evidence(
        Path(args.archive),
        SPLIT_DIR,
        Path(args.evidence_dir),
    )
    print(
        json.dumps(
            {
                "question_count": result["question_count"],
                "referenced_files": result["referenced_files"],
                "extracted_files": result["extracted_files"],
                "missing_files": len(result["missing_files"]),
                "evidence_dir": str(Path(args.evidence_dir).resolve()),
            },
            indent=2,
        )
    )
    return 0


def command_final_write_draft(args: argparse.Namespace) -> int:
    document = write_draft_protocol(Path(args.output))
    print(json.dumps(document, indent=2))
    return 0


def command_final_freeze(args: argparse.Namespace) -> int:
    frozen = freeze_protocol(
        Path(args.draft),
        Path(args.output),
        _final_paths("test"),
    )
    print(json.dumps(frozen, indent=2))
    return 0


def command_final_run(args: argparse.Namespace) -> int:
    protocol = _final_protocol(args)
    paths = _final_paths(args.phase)
    questions = expected_questions(protocol, args.phase, paths)

    def factory(spec):
        return MLXGenerator(
            model_path=spec.local_path,
            generation=protocol.generation,
            repo_id=spec.repo_id,
            revision=spec.revision,
        )

    summary = run_final_evaluation(
        protocol,
        args.phase,
        questions,
        paths,
        Path(args.output_root),
        args.run_name or default_output_name(args.phase),
        tokenizers=None,
        generator_factory=factory,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["successful"] else 1


def command_final_audit(args: argparse.Namespace) -> int:
    protocol = _final_protocol(args)
    paths = _final_paths(args.phase)
    questions = expected_questions(protocol, args.phase, paths)
    report = audit_final_evaluation(
        protocol,
        args.phase,
        questions,
        paths,
        Path(args.run_dir),
    )
    print(json.dumps(report, indent=2))
    return 0


def command_decision_study(args: argparse.Namespace) -> int:
    from .decision_pipeline import DecisionBudget
    from .decision_study import run_development

    generation = GenerationConfig(max_new_tokens=args.max_new_tokens,
                                  max_input_tokens=args.max_input_tokens)
    summary = run_development(
        split_dir=SPLIT_DIR, evidence_dir=Path(args.evidence_dir),
        model_path=Path(args.model_path), runtime_dir=Path(args.kev_runtime),
        run_dir=Path(args.run_dir), limit=args.limit,
        budget=DecisionBudget(args.initial_k, args.max_k, args.increment, args.max_decisions),
        generation=generation, kev_url=args.kev_url, timeout=args.kev_timeout,
        generator_factory=lambda: MLXGenerator(Path(args.model_path), generation),
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "complete" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="triviaqa-rag",
        description="Local educational TriviaQA RAG starter",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser(
        "download-data", help="resume the official TriviaQA RC download"
    )
    download.add_argument("--destination", default=str(DATA_ARCHIVE))
    download.set_defaults(func=command_download_data)

    prepare = subparsers.add_parser(
        "prepare", help="extract/split QA files and question evidence"
    )
    prepare.add_argument("--archive", default=str(DATA_ARCHIVE))
    prepare.add_argument("--evidence-limit", type=int, default=100)
    prepare.set_defaults(func=command_prepare)

    model = subparsers.add_parser(
        "download-model", help="download the pinned MLX Qwen model"
    )
    model.add_argument("--destination", default=str(MODEL_DIR))
    model.set_defaults(func=command_download_model)

    benchmark = subparsers.add_parser(
        "benchmark", help="run resumable closed-book/RAG/oracle conditions"
    )
    benchmark.add_argument("--split", default="validation")
    benchmark.add_argument("--limit", type=int, default=100)
    benchmark.add_argument("--retrieval-k", type=int, default=10)
    benchmark.add_argument("--rag-k", type=int, default=5)
    benchmark.add_argument(
        "--conditions", default="closed_book,rag,oracle"
    )
    benchmark.add_argument("--chunk-words", type=int, default=140)
    benchmark.add_argument("--chunk-overlap", type=int, default=40)
    benchmark.add_argument("--max-new-tokens", type=int, default=24)
    benchmark.add_argument("--max-input-tokens", type=int, default=3072)
    benchmark.add_argument("--model-path", default=str(MODEL_DIR))
    benchmark.add_argument("--output-root", default=str(OUTPUT_DIR))
    benchmark.add_argument("--run-name")
    benchmark.add_argument("--no-resume", action="store_true")
    benchmark.set_defaults(func=command_benchmark)

    prepare_study = subparsers.add_parser(
        "prepare-prompt-study-evidence",
        help="extract bounded validation evidence for the prompt study",
    )
    prepare_study.add_argument("--offset", type=int, default=0)
    prepare_study.add_argument("--limit", type=int, default=200)
    prepare_study.add_argument("--archive", default=str(DATA_ARCHIVE))
    prepare_study.add_argument(
        "--evidence-dir",
        default=str(PROMPT_STUDY_EVIDENCE_DIR),
    )
    prepare_study.set_defaults(func=command_prepare_prompt_study)

    prompt_study = subparsers.add_parser(
        "prompt-study",
        help="run a bounded paired legacy/candidate prompt study",
    )
    prompt_study.add_argument("--split", default="validation")
    prompt_study.add_argument("--offset", type=int, default=0)
    prompt_study.add_argument("--limit", type=int, default=100)
    prompt_study.add_argument("--retrieval-k", type=int, default=10)
    prompt_study.add_argument("--rag-k", type=int, default=5)
    prompt_study.add_argument("--chunk-words", type=int, default=140)
    prompt_study.add_argument("--chunk-overlap", type=int, default=40)
    prompt_study.add_argument("--max-new-tokens", type=int, default=24)
    prompt_study.add_argument("--max-input-tokens", type=int, default=3072)
    prompt_study.add_argument("--model-path", default=str(MODEL_DIR))
    prompt_study.add_argument("--archive", default=str(DATA_ARCHIVE))
    prompt_study.add_argument(
        "--evidence-dir",
        default=str(PROMPT_STUDY_EVIDENCE_DIR),
    )
    prompt_study.add_argument(
        "--evidence-manifest",
        default=str(PROMPT_STUDY_EVIDENCE_MANIFEST),
    )
    prompt_study.add_argument("--output-root", default=str(OUTPUT_DIR))
    prompt_study.add_argument("--run-name")
    prompt_study.add_argument("--no-resume", action="store_true")
    prompt_study.set_defaults(func=command_prompt_study)

    study_report = subparsers.add_parser(
        "prompt-study-report",
        help="combine per-question paired rows from study run directories",
    )
    study_report.add_argument("--run-dir", action="append", required=True)
    study_report.add_argument("--output-csv", required=True)
    study_report.set_defaults(func=command_prompt_study_report)

    retrieval_prepare = subparsers.add_parser(
        "prepare-retrieval-study-evidence",
        help="extract validation[0:400] evidence into a separate study directory",
    )
    retrieval_prepare.add_argument("--archive", default=str(DATA_ARCHIVE))
    retrieval_prepare.add_argument(
        "--evidence-dir",
        default=str(RETRIEVAL_STUDY_EVIDENCE_DIR),
    )
    retrieval_prepare.set_defaults(func=command_prepare_retrieval_study)

    retrieval_development = subparsers.add_parser(
        "retrieval-study-development",
        help="rank validation[0:200] with all predeclared policies and freeze one",
    )
    retrieval_development.add_argument("--model-path", default=str(MODEL_DIR))
    retrieval_development.add_argument("--archive", default=str(DATA_ARCHIVE))
    retrieval_development.add_argument(
        "--evidence-dir",
        default=str(RETRIEVAL_STUDY_EVIDENCE_DIR),
    )
    retrieval_development.add_argument(
        "--evidence-manifest",
        default=str(RETRIEVAL_STUDY_EVIDENCE_MANIFEST),
    )
    retrieval_development.add_argument("--output-root", default=str(OUTPUT_DIR))
    retrieval_development.add_argument(
        "--run-name",
        default=RETRIEVAL_STUDY_RUN_NAME,
    )
    retrieval_development.add_argument("--no-resume", action="store_true")
    retrieval_development.set_defaults(
        func=command_retrieval_study_development
    )

    retrieval_holdout = subparsers.add_parser(
        "retrieval-study-holdout",
        help="run baseline and frozen selected retrieval plus RAG on [200:400]",
    )
    retrieval_holdout.add_argument("--model-path", default=str(MODEL_DIR))
    retrieval_holdout.add_argument("--archive", default=str(DATA_ARCHIVE))
    retrieval_holdout.add_argument(
        "--evidence-dir",
        default=str(RETRIEVAL_STUDY_EVIDENCE_DIR),
    )
    retrieval_holdout.add_argument(
        "--evidence-manifest",
        default=str(RETRIEVAL_STUDY_EVIDENCE_MANIFEST),
    )
    retrieval_holdout.add_argument("--output-root", default=str(OUTPUT_DIR))
    retrieval_holdout.add_argument(
        "--run-name",
        default=RETRIEVAL_STUDY_RUN_NAME,
    )
    retrieval_holdout.add_argument("--no-resume", action="store_true")
    retrieval_holdout.set_defaults(func=command_retrieval_study_holdout)

    final_model = subparsers.add_parser(
        "final-evaluation-prepare-smol",
        help="download the pinned SmolLM2 source and convert it locally to MLX 4-bit",
    )
    final_model.add_argument(
        "--source-path",
        default=str(SMOL_SOURCE_DIR),
    )
    final_model.add_argument(
        "--output-path",
        default=str(SMOL_MODEL_DIR),
    )
    final_model.set_defaults(func=command_final_prepare_model)

    final_evidence = subparsers.add_parser(
        "final-evaluation-prepare-test-evidence",
        help="extract all 318 final test questions' evidence without inference",
    )
    final_evidence.add_argument("--archive", default=str(DATA_ARCHIVE))
    final_evidence.add_argument(
        "--evidence-dir",
        default=str(FINAL_TEST_EVIDENCE_DIR),
    )
    final_evidence.set_defaults(func=command_final_prepare_test_evidence)

    final_draft = subparsers.add_parser(
        "final-evaluation-write-draft",
        help="write the canonical draft protocol after both models are prepared",
    )
    final_draft.add_argument(
        "--output",
        default=FINAL_EVALUATION_DRAFT_PROTOCOL,
    )
    final_draft.set_defaults(func=command_final_write_draft)

    final_freeze = subparsers.add_parser(
        "final-evaluation-freeze",
        help="validate assets and freeze the reviewed draft protocol",
    )
    final_freeze.add_argument(
        "--draft",
        default=FINAL_EVALUATION_DRAFT_PROTOCOL,
    )
    final_freeze.add_argument(
        "--output",
        default=FINAL_EVALUATION_FROZEN_PROTOCOL,
    )
    final_freeze.set_defaults(func=command_final_freeze)

    final_run = subparsers.add_parser(
        "final-evaluation-run",
        help="run the resumable readiness smoke or frozen final test",
    )
    final_run.add_argument("--phase", choices=("smoke", "test"), default="smoke")
    final_run.add_argument(
        "--draft",
        default=FINAL_EVALUATION_DRAFT_PROTOCOL,
    )
    final_run.add_argument(
        "--frozen",
        default=FINAL_EVALUATION_FROZEN_PROTOCOL,
    )
    final_run.add_argument("--output-root", default=str(OUTPUT_DIR))
    final_run.add_argument("--run-name")
    final_run.set_defaults(func=command_final_run)

    final_audit = subparsers.add_parser(
        "final-evaluation-audit",
        help="audit a complete smoke or frozen final run",
    )
    final_audit.add_argument("--phase", choices=("smoke", "test"), default="test")
    final_audit.add_argument(
        "--draft",
        default=FINAL_EVALUATION_DRAFT_PROTOCOL,
    )
    final_audit.add_argument(
        "--frozen",
        default=FINAL_EVALUATION_FROZEN_PROTOCOL,
    )
    final_audit.add_argument("--run-dir", required=True)
    final_audit.set_defaults(func=command_final_audit)

    decision = subparsers.add_parser("decision-study", help="compare fixed/rule/Kev on exposed validation only")
    decision.add_argument("--limit", type=int, default=30)
    decision.add_argument("--initial-k", type=int, default=2)
    decision.add_argument("--max-k", type=int, default=5)
    decision.add_argument("--increment", type=int, default=3)
    decision.add_argument("--max-decisions", type=int, default=2)
    decision.add_argument("--max-new-tokens", type=int, default=24)
    decision.add_argument("--max-input-tokens", type=int, default=3072)
    decision.add_argument("--model-path", default=str(MODEL_DIR))
    decision.add_argument("--evidence-dir", default=str(EVIDENCE_DIR))
    decision.add_argument("--kev-runtime", default="output/kev-runtime")
    decision.add_argument("--kev-url", default="http://127.0.0.1:8009")
    decision.add_argument("--kev-timeout", type=float, default=60.0)
    decision.add_argument("--run-dir", default="results/kev-development-2026-11-11")
    decision.set_defaults(func=command_decision_study)

    check = subparsers.add_parser("check", help="check environment and completed run")
    check.add_argument(
        "--summary",
        default=str(
            OUTPUT_DIR
            / "validation-100-qwen2.5-1.5b-instruct-4bit/summary.json"
        ),
    )
    check.set_defaults(func=command_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

