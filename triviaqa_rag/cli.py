from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import (
    DATA_ARCHIVE,
    EVIDENCE_DIR,
    MODEL_DIR,
    MODEL_REPO,
    MODEL_REVISION,
    OUTPUT_DIR,
    PROCESSED_DIR,
    PROMPT_STUDY_EVIDENCE_DIR,
    PROMPT_STUDY_EVIDENCE_MANIFEST,
    RAW_QA_DIR,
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
from .generator import MLXGenerator
from .paired_study import (
    PromptStudyConfig,
    create_study_context,
    prepare_study_evidence,
    run_prompt_study,
    write_combined_question_pairs,
)
from .provenance import atomic_write_json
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

