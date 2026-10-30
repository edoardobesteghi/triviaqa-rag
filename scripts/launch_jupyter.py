from __future__ import annotations

import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = Path("notebooks/01_triviaqa_rag_it.ipynb")


def main() -> int:
    token = os.environ.get("JUPYTER_TOKEN") or secrets.token_urlsafe(24)
    env = os.environ.copy()
    env["JUPYTER_TOKEN"] = token
    runtime_root = Path(tempfile.gettempdir()) / f"triviaqa-rag-jupyter-{os.getuid()}"
    env.setdefault("JUPYTER_RUNTIME_DIR", str(runtime_root / "runtime"))
    env.setdefault("IPYTHONDIR", str(runtime_root / "ipython"))
    command = [
        sys.executable,
        "-m",
        "jupyterlab",
        "--ServerApp.ip=127.0.0.1",
        f"--ServerApp.root_dir={PROJECT_ROOT}",
        f"--IdentityProvider.token={token}",
        "--ServerApp.port=8888",
        "--ServerApp.port_retries=10",
        NOTEBOOK.as_posix(),
    ]
    print("Jupyter is bound to localhost and requires the token printed by the server.")
    return subprocess.call(command, cwd=PROJECT_ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())

