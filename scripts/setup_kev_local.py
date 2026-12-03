"""Install the pinned upstream Kev server in an isolated, repository-local runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import ssl
import subprocess
import sys
import tarfile
import urllib.request


SOURCE_COMMIT = "6b719c3c3f367295f6ef336f4f751cf5ff970abc"
MODEL = "jaredpalmer/kev-0.8b"
MODEL_REVISION = "bf75a6a8848ea6960ff2ed108d9ed44c2941174f"
BASE_MODEL = "Qwen/Qwen3.5-0.8B-Base"
BASE_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "output/kev-runtime"


def runtime_env(runtime: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        HF_HOME=str(runtime / "hf-cache"),
        UV_CACHE_DIR=str(runtime / "uv-cache"),
        UV_PROJECT_ENVIRONMENT=str(runtime / ".venv"),
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_XET="1",
        PYTHONUNBUFFERED="1",
        KEV_BACKEND="mlx",
        KEV_PREFIX_CACHE="1",
        KEV_PREFIX_MAX_TOKENS="8192",
        KEV_DATE_FACTS="0",
    )
    return env


def setup(runtime: Path) -> dict:
    runtime.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv is required; install it separately before running this script")
    archive = runtime / "source.tar.gz"
    source = runtime / "source"
    receipt = runtime / "setup.json"
    if not receipt.exists():
        url = f"https://codeload.github.com/jaredpalmer/kev/tar.gz/{SOURCE_COMMIT}"
        digest = hashlib.sha256()
        # Python.org macOS installs may lack a linked system CA bundle.
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, timeout=60, context=context) as response, archive.open("wb") as out:
            size = 0
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > 256 * 1024**2:
                    raise RuntimeError("upstream source archive exceeds 256 MiB")
                out.write(block)
                digest.update(block)
        source.mkdir(exist_ok=True)
        allowed = {"pyproject.toml", "uv.lock", "README.md", "LICENSE", ".python-version"}
        with tarfile.open(archive) as tar:
            for member in tar:
                parts = PurePosixPath(member.name).parts
                rel = PurePosixPath(*parts[1:])
                if not rel.parts or (rel.parts[0] != "kev" and str(rel) not in allowed):
                    continue
                if not member.isfile() or rel.is_absolute() or ".." in rel.parts:
                    if member.isdir():
                        continue
                    raise RuntimeError(f"unsafe upstream member: {member.name}")
                target = source / str(rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise RuntimeError(f"unreadable upstream member: {member.name}")
                with extracted, target.open("wb") as out:
                    shutil.copyfileobj(extracted, out)
        receipt.write_text(json.dumps({"source_commit": SOURCE_COMMIT,
                                      "archive_sha256": digest.hexdigest()}, indent=2) + "\n")
    metadata = json.loads(receipt.read_text())
    if metadata.get("source_commit") != SOURCE_COMMIT:
        raise RuntimeError("existing runtime uses another source revision; use another directory")
    # --frozen uses the release lockfile; --no-dev excludes Modal and training tools.
    subprocess.run([uv, "sync", "--frozen", "--extra", "serve", "--no-dev",
                    "--python", sys.executable], cwd=source, env=runtime_env(runtime), check=True)
    return metadata


def pin_model(runtime: Path) -> dict:
    env = runtime_env(runtime)
    python = runtime / ".venv/bin/python"
    program = '''
import hashlib,json,os,sys
from pathlib import Path
from huggingface_hub import snapshot_download
import torch
pin=Path(sys.argv[1])
prior=json.loads(pin.read_text()) if pin.exists() else None
model,sha,base,base_sha=sys.argv[2:]
if prior and (prior.get("model"), prior.get("revision")) != (model, sha):
 raise RuntimeError("runtime contains a different Kev release; use another directory")
path=Path(snapshot_download(model,revision=sha))
config=json.loads((path/"adapter_config.json").read_text())
raw=torch.load(path/"head.pt",map_location="cpu",weights_only=True)
meta={k:raw[k] for k in ["base","base_revision","lora","head_dim","temperature","weights_dtype"] if k in raw}
if (meta.get("base"), meta.get("base_revision")) != (base, base_sha):
 raise RuntimeError("Kev checkpoint base model differs from the original experiment")
files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir() if p.is_file()}
if prior and (files != prior["files"] or meta != prior["meta"]):
 raise RuntimeError("cached Kev files or metadata differ from the saved pin")
print(json.dumps({"model":model,"revision":sha,"snapshot":str(path),"adapter_config":config,"meta":meta,"files":files}))
'''
    done = subprocess.run(
        [str(python), "-c", program, str(runtime / "model.json"),
         MODEL, MODEL_REVISION, BASE_MODEL, BASE_REVISION],
        env=env, check=True, text=True, stdout=subprocess.PIPE,
    )
    model = json.loads(done.stdout.strip().splitlines()[-1])
    (runtime / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    freeze = subprocess.run([str(python), "-m", "pip", "freeze"], env=env,
                            capture_output=True, text=True)
    if freeze.returncode:
        freeze = subprocess.run([shutil.which("uv"), "pip", "freeze", "--python", str(python)],
                                env=env, capture_output=True, text=True, check=True)
    (runtime / "environment.txt").write_text(freeze.stdout)
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8009)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in [1,65535]")
    runtime = args.runtime.resolve()
    metadata = setup(runtime)
    model = pin_model(runtime)
    print(json.dumps({"source": metadata, "model": model["model"],
                      "revision": model["revision"], "runtime": str(runtime)}, indent=2), flush=True)
    if args.serve:
        subprocess.run([str(runtime / ".venv/bin/python"), "-m", "kev.serve", "--run",
                        f"{MODEL}@{model['revision']}", "--host", "127.0.0.1", "--port", str(args.port)],
                       cwd=runtime / "source", env=runtime_env(runtime), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
