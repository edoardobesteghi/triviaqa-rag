from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import (
    MODEL_FREE_SPACE_RESERVE_BYTES,
    PROJECT_ROOT,
    SMOL_MODEL_DIR,
    SMOL_MODEL_REPO,
    SMOL_MODEL_REVISION,
    SMOL_SOURCE_DIR,
    SMOL_SOURCE_WEIGHT_BYTES,
)
from .provenance import atomic_write_json, sha256_file, stable_hash, tree_hash


SMOL_ALLOW_PATTERNS = (
    "README.md",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
SMOL_REQUIRED_FILES = (
    "README.md",
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    repo_id: str
    revision: str
    local_path: Path
    license: str
    artifact_tree_sha256: str = ""
    source_repo_id: str = ""
    source_revision: str = ""
    source_tree_sha256: str = ""
    quantize: bool = False
    bits: int | None = None
    group_size: int | None = None
    quantization_mode: str = ""

    def validate(self) -> None:
        if not self.model_id or "/" in self.model_id:
            raise ValueError("model_id must be a non-empty path-safe identifier")
        if not self.repo_id or not self.revision:
            raise ValueError(f"{self.model_id}: repo_id and revision are required")
        if not self.license:
            raise ValueError(f"{self.model_id}: license is required")
        if self.quantize and (
            self.bits is None or self.group_size is None or not self.quantization_mode
        ):
            raise ValueError(f"{self.model_id}: quantized models require bits/group/mode")

    def to_dict(self) -> dict:
        value = asdict(self)
        path = self.local_path
        try:
            value["local_path"] = path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            value["local_path"] = path.as_posix()
        return value

    @classmethod
    def from_dict(cls, value: dict) -> ModelSpec:
        data = dict(value)
        path = Path(data["local_path"])
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        data["local_path"] = path
        return cls(**data)


def qwen_model_spec(local_path: Path) -> ModelSpec:
    return ModelSpec(
        model_id="qwen2.5_1.5b_instruct_4bit",
        repo_id="mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        revision="8b403126fc14f14cfc99bb4cfa72ecbc129ea677",
        local_path=local_path,
        license="Apache-2.0",
        source_repo_id="Qwen/Qwen2.5-1.5B-Instruct",
        artifact_tree_sha256=artifact_tree_sha256(local_path)
        if local_path.is_dir()
        else "",
        quantize=True,
        bits=4,
        group_size=64,
        quantization_mode="affine",
    )


def smol_model_spec(
    local_path: Path = SMOL_MODEL_DIR,
    source_path: Path = SMOL_SOURCE_DIR,
) -> ModelSpec:
    conversion_path = local_path / "conversion_manifest.json"
    conversion = (
        json.loads(conversion_path.read_text(encoding="utf-8"))
        if conversion_path.is_file()
        else {}
    )
    return ModelSpec(
        model_id="smollm2_1.7b_instruct_mlx_4bit",
        repo_id=SMOL_MODEL_REPO,
        revision=SMOL_MODEL_REVISION,
        local_path=local_path,
        license="Apache-2.0",
        artifact_tree_sha256=artifact_tree_sha256(local_path)
        if local_path.is_dir()
        else "",
        source_repo_id=SMOL_MODEL_REPO,
        source_revision=SMOL_MODEL_REVISION,
        source_tree_sha256=conversion.get("source", {}).get(
            "source_tree_sha256",
            source_tree_sha256(source_path) if source_path.is_dir() else "",
        ),
        quantize=True,
        bits=4,
        group_size=64,
        quantization_mode="affine",
    )


def artifact_files(model_path: Path) -> list[Path]:
    return [
        path
        for path in model_path.rglob("*")
        if path.is_file() and ".cache" not in path.parts
    ]


def artifact_hashes(model_path: Path) -> dict[str, str]:
    return {
        path.relative_to(model_path).as_posix(): sha256_file(path)
        for path in artifact_files(model_path)
    }


def artifact_tree_sha256(model_path: Path) -> str:
    return tree_hash(artifact_files(model_path), root=model_path)


def source_tree_sha256(source_path: Path) -> str:
    paths = [
        path
        for path in artifact_files(source_path)
        if path.name not in {"download_manifest.json", "conversion_manifest.json"}
    ]
    return tree_hash(paths, root=source_path)


def ensure_free_space(path: Path, required_bytes: int) -> dict:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    remaining = free - required_bytes
    if remaining < MODEL_FREE_SPACE_RESERVE_BYTES:
        raise OSError(
            f"operation needs {required_bytes} bytes and would leave "
            f"{remaining} bytes free, below the "
            f"{MODEL_FREE_SPACE_RESERVE_BYTES}-byte reserve"
        )
    return {
        "available_before": free,
        "required": required_bytes,
        "projected_available_after": remaining,
        "reserve": MODEL_FREE_SPACE_RESERVE_BYTES,
    }


def download_smollm2(destination: Path = SMOL_SOURCE_DIR) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    space = ensure_free_space(destination, SMOL_SOURCE_WEIGHT_BYTES)
    destination.mkdir(parents=True, exist_ok=True)
    resolved = snapshot_download(
        repo_id=SMOL_MODEL_REPO,
        revision=SMOL_MODEL_REVISION,
        local_dir=destination,
        allow_patterns=list(SMOL_ALLOW_PATTERNS),
    )
    metadata = HfApi().model_info(
        SMOL_MODEL_REPO,
        revision=SMOL_MODEL_REVISION,
    )
    if metadata.sha != SMOL_MODEL_REVISION:
        raise ValueError(
            f"resolved SmolLM2 revision {metadata.sha} does not match "
            f"the pinned revision {SMOL_MODEL_REVISION}"
        )
    missing = [name for name in SMOL_REQUIRED_FILES if not (destination / name).is_file()]
    if missing:
        raise FileNotFoundError(f"SmolLM2 download is missing {missing}")
    files = [
        path
        for path in destination.rglob("*")
        if path.is_file() and ".cache" not in path.parts
    ]
    manifest = {
        "schema_version": 1,
        "repo_id": SMOL_MODEL_REPO,
        "revision": SMOL_MODEL_REVISION,
        "license": "Apache-2.0",
        "resolved_path": str(resolved),
        "allow_patterns": list(SMOL_ALLOW_PATTERNS),
        "trust_remote_code": False,
        "download_bytes": sum(path.stat().st_size for path in files),
        "files": artifact_hashes(destination),
        "space": space,
    }
    atomic_write_json(destination / "download_manifest.json", manifest)
    manifest["source_tree_sha256"] = source_tree_sha256(destination)
    return manifest


def convert_smollm2(
    source_path: Path = SMOL_SOURCE_DIR,
    destination: Path = SMOL_MODEL_DIR,
) -> dict:
    from importlib.metadata import version

    missing = [name for name in SMOL_REQUIRED_FILES if not (source_path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"pinned SmolLM2 source is incomplete at {source_path}: {missing}"
        )
    if destination.exists():
        if not (destination / "model.safetensors").is_file():
            raise FileExistsError(
                f"conversion destination exists but is incomplete: {destination}"
            )
    else:
        ensure_free_space(destination, 1_500_000_000)
        from mlx_lm.convert import convert

        convert(
            hf_path=str(source_path),
            mlx_path=str(destination),
            quantize=True,
            q_bits=4,
            q_group_size=64,
            q_mode="affine",
            revision=SMOL_MODEL_REVISION,
            trust_remote_code=False,
        )

    source_manifest_path = source_path / "download_manifest.json"
    source_manifest = (
        json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_manifest_path.is_file()
        else {"repo_id": SMOL_MODEL_REPO, "revision": SMOL_MODEL_REVISION}
    )
    if (
        source_manifest.get("repo_id") != SMOL_MODEL_REPO
        or source_manifest.get("revision") != SMOL_MODEL_REVISION
    ):
        raise ValueError("SmolLM2 source manifest does not match the pinned model")
    converter_version = version("mlx-lm")
    manifest = {
        "schema_version": 1,
        "source": {
            "repo_id": SMOL_MODEL_REPO,
            "revision": SMOL_MODEL_REVISION,
            "local_path": str(source_path),
            "license": "Apache-2.0",
            "source_tree_sha256": source_tree_sha256(source_path),
            "files": artifact_hashes(source_path),
        },
        "converter": {
            "package": "mlx-lm",
            "version": converter_version,
            "function": "mlx_lm.convert.convert",
            "revision": SMOL_MODEL_REVISION,
            "trust_remote_code": False,
            "quantize": True,
            "q_bits": 4,
            "q_group_size": 64,
            "q_mode": "affine",
        },
        "output": {
            "local_path": str(destination),
            "files": {
                name: digest
                for name, digest in artifact_hashes(destination).items()
                if name != "conversion_manifest.json"
            },
        },
    }
    atomic_write_json(destination / "conversion_manifest.json", manifest)
    manifest["output"]["tree_sha256"] = artifact_tree_sha256(destination)
    manifest["provenance_sha256"] = stable_hash(
        {
            "source": manifest["source"],
            "converter": manifest["converter"],
            "output": manifest["output"],
        }
    )
    return manifest


def prepare_smollm2(
    source_path: Path = SMOL_SOURCE_DIR,
    destination: Path = SMOL_MODEL_DIR,
) -> dict:
    if not (source_path / "model.safetensors").is_file():
        download_smollm2(source_path)
    conversion = convert_smollm2(source_path, destination)
    spec = smol_model_spec(destination, source_path)
    return {
        "model": spec.to_dict(),
        "source_path": str(source_path),
        "output_path": str(destination),
        "conversion_manifest": conversion,
        "disk": {
            "after": shutil.disk_usage(destination).free,
            "reserve": MODEL_FREE_SPACE_RESERVE_BYTES,
        },
    }
