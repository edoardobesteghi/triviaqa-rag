"""Composable fixed/rule/Kev RAG over a shared, question-associated evidence pool."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time

from .bm25 import ScoredChunk
from .config import CONCISE_PROMPT_VERSION, GenerationConfig
from .decision_controller import Controller, ControllerError, Evidence, Observation, Query
from .generator import memory_snapshot
from .prompts import fit_prompt
from .runner import Generator


@dataclass(frozen=True)
class DecisionBudget:
    initial_k: int = 2
    max_k: int = 5
    increment: int = 3
    max_decisions: int = 2

    def validate(self) -> None:
        for value in asdict(self).values():
            if type(value) is not int or value < 1:
                raise ValueError("all decision budgets must be positive integers")
        if self.initial_k > self.max_k:
            raise ValueError("initial_k cannot exceed max_k")


def unique_pool(ranked: list[ScoredChunk], maximum: int) -> list[ScoredChunk]:
    found = set()
    result = []
    for item in ranked:
        key = item.chunk.chunk_id
        if key in found:
            continue
        found.add(key)
        result.append(item)
        if len(result) == maximum:
            break
    return result


def run_policy(query: Query, ranked: list[ScoredChunk], generator: Generator,
               generation: GenerationConfig, budget: DecisionBudget,
               controller: Controller | None = None) -> dict:
    """None selects fixed top-max_k; other controllers see fitted evidence only."""
    budget.validate()
    pool = unique_pool(ranked, budget.max_k)
    selected = len(pool) if controller is None else min(budget.initial_k, len(pool))
    history: list[str] = []
    traces = []
    expansions = 0
    start = time.perf_counter()
    action = "answer"
    for step in range(budget.max_decisions if controller is not None else 1):
        prompt, fitted, input_tokens = fit_prompt(
            query.question, "rag", [v.chunk for v in pool[:selected]],
            generator.render_messages, generator.count_tokens, generation,
            prompt_version=CONCISE_PROMPT_VERSION,
        )
        fitted_ids = {c.chunk_id for c in fitted}
        observation = Observation(
            query, tuple(Evidence(v.chunk.chunk_id, v.chunk.title, v.chunk.text, v.score)
                         for v in pool[:selected] if v.chunk.chunk_id in fitted_ids),
            tuple(history), len(pool) - selected, budget.max_decisions - step,
        )
        if controller is None:
            traces.append({"step": step + 1, "action": "answer", "applied_action": "answer",
                           "reason": "fixed top-max_k baseline", "selected_ids": [c.chunk_id for c in fitted]})
        else:
            decision = controller.decide(observation)
            if decision.action not in observation.legal_actions:
                raise ControllerError(f"controller chose illegal action: {decision.action}")
            action = decision.action
            traces.append({"step": step + 1, **asdict(decision), "applied_action": action,
                           "state": observation.to_state(), "legal_actions": list(observation.legal_actions),
                           "selected_ids": [c.chunk_id for c in fitted]})
        history.append(action)
        if action != "retrieve_more":
            break
        selected = min(len(pool), selected + budget.increment)
        expansions += 1
    if action == "retrieve_more":
        raise ControllerError("controller did not terminate within the decision budget")
    generation_start = time.perf_counter()
    prediction = generator.generate(prompt) if action == "answer" else ""
    generation_seconds = time.perf_counter() - generation_start if action == "answer" else 0.0
    return {
        "prediction": prediction, "status": "abstained" if action == "abstain" else "ok",
        "terminal_reason": action, "traces": traces, "expansions": expansions,
        "chunks_inspected": selected, "chunks_used": len(fitted) if action == "answer" else 0,
        "evidence_ids": [c.chunk_id for c in fitted], "prompt": prompt if action == "answer" else None,
        "generator_input_tokens": input_tokens if action == "answer" else 0,
        "generator_output_tokens": generator.count_tokens(prediction) if action == "answer" else 0,
        "output_token_note": "re-tokenized cleaned answer; raw generation token count unavailable",
        "controller_input_tokens": sum(t.get("input_tokens") or 0 for t in traces),
        "controller_seconds": sum(t.get("seconds", 0.0) for t in traces),
        "generation_seconds": generation_seconds, "seconds": time.perf_counter() - start,
        "memory": memory_snapshot(),
    }
