from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ARCHIVE = PROJECT_ROOT / "data/raw/triviaqa-rc.tar.gz"
RAW_QA_DIR = PROJECT_ROOT / "data/raw/qa"
PROCESSED_DIR = PROJECT_ROOT / "data/processed"
SPLIT_DIR = PROCESSED_DIR / "splits"
EVIDENCE_DIR = PROCESSED_DIR / "evidence/wikipedia"
MODEL_DIR = PROJECT_ROOT / "models/Qwen2.5-1.5B-Instruct-4bit"
SMOL_MODEL_DIR = (
    PROJECT_ROOT / "models/SmolLM2-1.7B-Instruct-MLX-4bit"
)
SMOL_SOURCE_DIR = (
    PROJECT_ROOT / "models/source/HuggingFaceTB/SmolLM2-1.7B-Instruct"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs/runs"
PROMPT_STUDY_EVIDENCE_DIR = (
    PROCESSED_DIR / "prompt-study/evidence/wikipedia"
)
PROMPT_STUDY_EVIDENCE_MANIFEST = (
    PROCESSED_DIR / "prompt-study/evidence_manifest.json"
)

DATASET_URL = "http://nlp.cs.washington.edu/triviaqa/data/triviaqa-rc.tar.gz"
DATASET_EXPECTED_BYTES = 2_665_779_500
DATASET_SHA256 = "ef94fac6db0541e5bb5b27020d067a8b13b1c1ffc52717e836832e02aaed87b9"
TRAIN_MEMBER = "qa/wikipedia-train.json"
TEST_MEMBER = "qa/verified-wikipedia-dev.json"
SPLIT_SIZE = 7_900

MODEL_REPO = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
MODEL_REVISION = "8b403126fc14f14cfc99bb4cfa72ecbc129ea677"
MODEL_CONTEXT_TOKENS = 32_768
MAX_NEW_TOKENS = 256

SMOL_MODEL_REPO = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
SMOL_MODEL_REVISION = "31b70e2e869a7173562077fd711b654946d38674"
SMOL_SOURCE_WEIGHT_BYTES = 3_422_777_952
MODEL_FREE_SPACE_RESERVE_BYTES = 10 * 1024**3
FINAL_TEST_EVIDENCE_DIR = (
    PROCESSED_DIR / "final-test/evidence/wikipedia"
)
FINAL_TEST_EVIDENCE_MANIFEST = (
    PROCESSED_DIR / "final-test/evidence_manifest.json"
)
FINAL_EVALUATION_DRAFT_PROTOCOL = (
    "docs/agent-work/final-evaluation/protocol.draft.json"
)
FINAL_EVALUATION_FROZEN_PROTOCOL = (
    "docs/agent-work/final-evaluation/protocol.frozen.json"
)

SCORER_REPO = "https://github.com/mandarjoshi90/triviaqa"
SCORER_REVISION = "51b53595131828a00a1fed09cca9c87f512090e2"
SCORER_FILE = "evaluation/triviaqa_evaluation.py"
SCORER_BLOB_SHA = "b67ffcda2fc1af0616a427dc3280aa4189aef7db"

PROMPT_VERSION = "triviaqa-local-v1"
PROMPT_SYSTEM = (
    "Answer the trivia question concisely. Return only the answer, without an "
    "explanation. If evidence is provided, rely on it when it answers the question."
)
CONCISE_PROMPT_VERSION = "triviaqa-short-answer-v1"
CONCISE_PROMPT_SYSTEM = (
    "Answer the trivia question with only the shortest answer phrase that "
    "identifies the answer (a name, place, date, number, or title). Do not repeat "
    "the question. Do not write a full sentence, explanation, prefix, or label. "
    "If evidence is provided, use it when it answers the question. Formatting "
    "examples: Q: What is 2 + 2? A: 4; Q: What color is a clear daytime sky? "
    "A: Blue."
)
PROMPT_EVIDENCE_HEADER = (
    "Use the supplied evidence. Evidence may be incomplete.\n\nEvidence:\n"
)


@dataclass(frozen=True)
class ChunkConfig:
    words: int = 140
    overlap: int = 40

    def validate(self) -> None:
        if self.words <= 0:
            raise ValueError("chunk words must be positive")
        if self.overlap < 0 or self.overlap >= self.words:
            raise ValueError("chunk overlap must be in [0, words)")


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 24
    max_input_tokens: int = 3_072

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, model_context_tokens: int = MODEL_CONTEXT_TOKENS) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if self.max_new_tokens > MAX_NEW_TOKENS:
            raise ValueError(f"max_new_tokens must be at most {MAX_NEW_TOKENS}")
        if self.max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be positive")
        if self.max_input_tokens >= model_context_tokens:
            raise ValueError("max_input_tokens must leave room for a generated token")
        if self.max_input_tokens + self.max_new_tokens > model_context_tokens:
            raise ValueError("input and generation budgets exceed model context")


@dataclass(frozen=True)
class BenchmarkConfig:
    split: str = "validation"
    limit: int = 100
    retrieval_k: int = 10
    rag_k: int = 5
    conditions: tuple[str, ...] = ("closed_book", "rag", "oracle")
    chunk: ChunkConfig = ChunkConfig()
    generation: GenerationConfig = GenerationConfig()

    def validate(self) -> None:
        if self.split != "validation":
            raise ValueError("the starter benchmark must use validation")
        if self.limit <= 0:
            raise ValueError("limit must be positive")
        if self.retrieval_k < 10:
            raise ValueError("retrieval_k must cover Recall@10")
        if self.rag_k <= 0 or self.rag_k > self.retrieval_k:
            raise ValueError("rag_k must be in [1, retrieval_k]")
        valid = {"closed_book", "rag", "oracle"}
        if not self.conditions or not set(self.conditions) <= valid:
            raise ValueError("conditions must be a non-empty subset of closed_book/rag/oracle")
        self.chunk.validate()
        self.generation.validate()

    def to_dict(self) -> dict:
        return {
            "split": self.split,
            "limit": self.limit,
            "retrieval_k": self.retrieval_k,
            "rag_k": self.rag_k,
            "conditions": list(self.conditions),
            "chunk": asdict(self.chunk),
            "generation": asdict(self.generation),
        }

