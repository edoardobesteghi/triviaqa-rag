#!/usr/bin/env python3
"""Prepare the approved deterministic 5k-row main Colab bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from triviaqa_rag.colab_main_5000 import build_main_5000_bundle  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--archive",
        type=Path,
        default=PROJECT_ROOT / "data/raw/triviaqa-rc.tar.gz",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=PROJECT_ROOT / "data/processed/splits",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "output/colab/triviaqa_colab_bundle/tokenizer"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "output/colab-main-5000",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    result = build_main_5000_bundle(
        project_root=args.project_root.resolve(),
        archive_path=args.archive.resolve(),
        split_dir=args.split_dir.resolve(),
        tokenizer_dir=args.tokenizer_dir.resolve(),
        output_root=args.output.resolve(),
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
