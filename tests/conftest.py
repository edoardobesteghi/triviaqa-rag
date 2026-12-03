from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def published_pilot_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from triviaqa_rag.colab_finetuning import safe_extract_zip, verify_manifest_files

    archive = Path(__file__).resolve().parents[1] / "output/colab/triviaqa_colab_bundle.zip"
    destination = tmp_path_factory.mktemp("pilot-bundle")
    safe_extract_zip(archive, destination)
    verify_manifest_files(destination)
    return destination


@pytest.fixture(scope="session")
def published_main_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from triviaqa_rag.colab_finetuning import safe_extract_zip, verify_manifest_files

    archive = (
        Path(__file__).resolve().parents[1]
        / "output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip"
    )
    destination = tmp_path_factory.mktemp("main-bundle")
    safe_extract_zip(archive, destination)
    verify_manifest_files(destination)
    return destination

