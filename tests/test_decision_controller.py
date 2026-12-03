from dataclasses import replace
import json
import urllib.error

import pytest

from triviaqa_rag.decision_controller import (
    ControllerError, Decision, Evidence, KevController, Observation, Query, RuleController,
)
from triviaqa_rag.decision_pipeline import DecisionBudget, run_policy
from triviaqa_rag.bm25 import ScoredChunk
from triviaqa_rag.config import GenerationConfig
from triviaqa_rag.evidence import Chunk
from triviaqa_rag.prompts import fit_prompt
from triviaqa_rag.config import CONCISE_PROMPT_VERSION


class Generator:
    def __init__(self):
        self.calls = []

    def render_messages(self, messages):
        return "\n".join(m["content"] for m in messages)

    def count_tokens(self, text):
        return len(text.split())

    def generate(self, prompt):
        self.calls.append(prompt)
        return "York"


def pool():
    return [ScoredChunk(Chunk(f"doc{i}.txt", "Title", "wiki", i, 0, 0, 40, 0, 8,
                              f"Judi Dench was born in York. Passage {i}."), 5.0 - i) for i in range(5)]


def observation():
    return Observation(Query("q", "Where was Judi Dench born?"),
                       (Evidence("doc#0", "Judi", "Judi Dench was born in York.", 5.0),), (), 3, 2)


def response():
    # Envelope and four-decimal serialization from pinned kev/api.py + serve.py.
    return {"model": "kev-latest", "answers": {"action": {
        "type": "choice", "choice": "answer", "confidence": 0.7,
        "probabilities": {"answer": 0.8, "retrieve_more": 0.15, "abstain": 0.05}}},
        "usage": {"input_tokens": 90, "output_tokens": 34}, "latency_ms": 23.0}


def test_payload_has_inference_fields_and_fixed_legal_option_order():
    payload = KevController.payload(observation())
    assert list(payload["questions"]["action"]["criteria"]) == ["answer", "retrieve_more", "abstain"]
    assert set(payload["state"]) == {"question", "evidence", "action_history", "remaining_chunks", "remaining_decisions"}
    assert "Answer" not in payload["state"] and "Aliases" not in json.dumps(payload)
    exhausted = replace(observation(), remaining_chunks=0)
    assert list(KevController.payload(exhausted)["questions"]["action"]["criteria"]) == ["answer", "abstain"]


def test_official_response_and_rounding_tolerance(monkeypatch):
    client = KevController()
    data = response()
    data["answers"]["action"]["probabilities"] = {"answer": 0.3334, "retrieve_more": 0.3334, "abstain": 0.3333}
    monkeypatch.setattr(client, "_request", lambda *args: data)
    result = client.decide(observation())
    assert result.action == "answer" and result.input_tokens == 90


@pytest.mark.parametrize("bad", ["nan", "negative", "sum", "key", "argmax", "type", "truncated", "tokens"])
def test_invalid_response_never_falls_back_to_rule(monkeypatch, bad):
    client = KevController()
    data = response()
    ans = data["answers"]["action"]
    if bad == "nan": ans["probabilities"]["answer"] = float("nan")
    if bad == "negative": ans["probabilities"]["answer"] = -0.1
    if bad == "sum": ans["probabilities"]["answer"] = 0.4
    if bad == "key": ans["probabilities"]["unknown"] = ans["probabilities"].pop("answer")
    if bad == "argmax": ans["choice"] = "abstain"
    if bad == "type": ans["type"] = "score"
    if bad == "truncated": data["truncated"] = True
    if bad == "tokens": data["usage"]["input_tokens"] = True
    monkeypatch.setattr(client, "_request", lambda *args: data)
    with pytest.raises(ControllerError): client.decide(observation())


def test_http_failure_is_explicit(monkeypatch):
    client = KevController()
    def fail(*args, **kwargs):
        raise urllib.error.URLError("offline")
    monkeypatch.setattr(client._opener, "open", fail)
    with pytest.raises(ControllerError, match="offline"):
        client.decide(observation())


@pytest.mark.parametrize("url", ["https://remote.example", "http://localhost:8009/path", "http://user@127.0.0.1:8009", "http://127.0.0.1:8009?x=1"])
def test_only_local_base_urls(url):
    with pytest.raises(ValueError): KevController(url)


def test_state_overflow_is_explicit():
    obs = replace(observation(), query=Query("q", "x" * 16_001))
    with pytest.raises(ControllerError, match="limit"):
        KevController.payload(obs)


def test_fixed_rag_preserves_same_common_prompt():
    gen = Generator()
    result = run_policy(observation().query, pool(), gen, GenerationConfig(), DecisionBudget())
    expected, fitted, _ = fit_prompt(observation().query.question, "rag", [p.chunk for p in pool()],
                                     gen.render_messages, gen.count_tokens, GenerationConfig(), CONCISE_PROMPT_VERSION)
    assert gen.calls == [expected]
    assert result["chunks_used"] == len(fitted) == 5 and result["expansions"] == 0


def test_expansion_budget_terminates_and_deduplicates():
    class ExpandThenAnswer:
        def __init__(self): self.seen = []
        def decide(self, obs):
            self.seen.append(obs)
            return Decision("retrieve_more" if "retrieve_more" in obs.legal_actions else "answer")
    ctl = ExpandThenAnswer()
    gen = Generator()
    ranked = [pool()[0], *pool()]
    result = run_policy(observation().query, ranked, gen, GenerationConfig(), DecisionBudget(), ctl)
    assert [len(s.evidence) for s in ctl.seen] == [2, 5]
    assert len(gen.calls) == 1 and result["expansions"] == 1
    assert len(set(result["evidence_ids"])) == 5


def test_illegal_repeat_retrieval_cannot_bypass_cap():
    class AlwaysRetrieve:
        def decide(self, obs): return Decision("retrieve_more")
    gen = Generator()
    with pytest.raises(ControllerError, match="illegal"):
        run_policy(observation().query, pool(), gen, GenerationConfig(), DecisionBudget(), AlwaysRetrieve())
    assert gen.calls == []


def test_abstention_never_generates():
    class Abstain:
        def decide(self, obs): return Decision("abstain")
    gen = Generator()
    result = run_policy(observation().query, pool(), gen, GenerationConfig(), DecisionBudget(), Abstain())
    assert result["prediction"] == "" and result["status"] == "abstained" and gen.calls == []
    assert result["generator_input_tokens"] == 0


def test_rule_is_untuned_lexical_and_abstains_without_evidence():
    assert RuleController().decide(observation()).action == "answer"
    assert RuleController().decide(replace(observation(), evidence=())).action == "abstain"


@pytest.mark.parametrize("budget", [DecisionBudget(0), DecisionBudget(3, 2), DecisionBudget(max_decisions=0)])
def test_invalid_budgets(budget):
    with pytest.raises(ValueError): budget.validate()
