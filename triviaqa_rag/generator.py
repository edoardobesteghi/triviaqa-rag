from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import psutil

from .config import (
    GenerationConfig,
    MODEL_CONTEXT_TOKENS,
    MODEL_REPO,
    MODEL_REVISION,
)
from .provenance import tree_hash


class GenerationError(RuntimeError):
    """Raised when local generation cannot start."""


def _peak_rss_bytes() -> int:
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def memory_snapshot() -> dict:
    process = psutil.Process()
    snapshot = {
        "process_rss_bytes": process.memory_info().rss,
        "process_peak_rss_bytes": _peak_rss_bytes(),
        "mlx_gpu_active_bytes": None,
        "mlx_gpu_peak_bytes": None,
    }
    mx = sys.modules.get("mlx.core")
    try:
        if mx is None:
            raise RuntimeError("MLX GPU runtime not loaded")
        snapshot["mlx_gpu_active_bytes"] = int(mx.get_active_memory())
        snapshot["mlx_gpu_peak_bytes"] = int(mx.get_peak_memory())
    except Exception:
        pass
    return snapshot


class MLXGenerator:
    def __init__(
        self,
        model_path: Path,
        generation: GenerationConfig,
        repo_id: str = MODEL_REPO,
        revision: str = MODEL_REVISION,
    ):
        if not model_path.is_dir():
            raise GenerationError(f"local model directory not found: {model_path}")
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        self.model_path = model_path
        self.generation = generation
        self.repo_id = repo_id
        self.revision = revision
        self._generate_fn = generate
        model_config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        model_context_tokens = int(
            model_config.get("max_position_embeddings", MODEL_CONTEXT_TOKENS)
        )
        self.generation.validate(model_context_tokens=model_context_tokens)
        self._sampler = make_sampler(temp=0.0)
        started = time.perf_counter()
        self.model, self.tokenizer = load(str(model_path))
        self.load_seconds = time.perf_counter() - started
        self.model_tree_sha256 = tree_hash(
            (
                path
                for path in model_path.rglob("*")
                if path.is_file() and ".cache" not in path.parts
            ),
            root=model_path,
        )

    def render_messages(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def generate_raw(self, prompt: str) -> str:
        kwargs = {
            "max_tokens": self.generation.max_new_tokens,
            "verbose": False,
            "sampler": self._sampler,
        }
        return self._generate_fn(
            self.model,
            self.tokenizer,
            prompt=prompt,
            **kwargs,
        )

    def generate(self, prompt: str) -> str:
        return clean_prediction(self.generate_raw(prompt))

    def provenance(self) -> dict:
        return {
            "repo_id": self.repo_id,
            "revision": self.revision,
            "local_path": str(self.model_path),
            "model_tree_sha256": self.model_tree_sha256,
            "decoding": "greedy",
            "max_new_tokens": self.generation.max_new_tokens,
            "max_input_tokens": self.generation.max_input_tokens,
        }


def clean_prediction(text: str) -> str:
    text = re.sub(r"<\|[^|]+\|>", "", text).strip()
    text = re.sub(r"^(?:answer|final answer)\s*:\s*", "", text, flags=re.I)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[0] if lines else ""

