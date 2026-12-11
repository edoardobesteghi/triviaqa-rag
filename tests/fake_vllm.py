#!/usr/bin/env python3
"""A stand-in for `vllm serve`, used to test scripts/run_vllm_course_test.py.

It speaks just enough of vLLM's OpenAI-compatible API: /health, /v1/models,
/version, /v1/chat/completions, /tokenize and /detokenize. Run as a script it
accepts a `vllm serve ...` command line, so the session test can launch it as
the server process.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


EFFORT_VALUES = {"none": "0", "low": "0.2", "medium": "0.7", "high": "0.9"}
REASONING_WORDS = {"none": 0, "low": 20, "high": 80}


class FakeVLLM(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], served_name: str, *, reasoning: bool) -> None:
        super().__init__(address, Handler)
        self.served_name = served_name
        self.reasoning = reasoning
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.fail_once: set[str] = set()
        self.failed: set[str] = set()
        self.always_400 = False
        self.wrong_effort = False
        self.no_prompt_ids = False
        self.tokenize_ignores_effort = False
        self.loop_rate: dict[str, float] = {}
        self.answer = "Savannah"

    def render(self, messages: list[dict], effort: str | None) -> str:
        value = EFFORT_VALUES.get(effort or "high", "0.9")
        if self.wrong_effort:
            value = "0" if value != "0" else "0.9"
        parts = [
            f"<|message_system|><|content_text|>{message['content']}<|end_message|>"
            for message in messages if message["role"] == "system"
        ]
        if self.reasoning:
            parts.append(f"<|message_system|><|content_text|>Thinking effort level: {value}<|end_message|>")
        parts += [
            f"<|message_user|><|content_text|>{message['content']}<|end_message|>"
            for message in messages if message["role"] != "system"
        ]
        return "".join(parts)


class Handler(BaseHTTPRequestHandler):
    server: FakeVLLM

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, code: int, payload: object = None) -> None:
        body = b"" if payload is None else json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200)
        elif self.path == "/v1/models":
            self._send(200, {"object": "list", "data": [{"id": self.server.served_name, "object": "model"}]})
        elif self.path == "/version":
            self._send(200, {"version": "0.35.0.dev0+fake"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/v1/chat/completions":
            self._chat(body)
        elif self.path == "/tokenize":
            effort = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
            if self.server.tokenize_ignores_effort:
                effort = None
            tokens = [ord(char) for char in self.server.render(body.get("messages") or [], effort)]
            self._send(200, {"count": len(tokens), "max_model_len": 32768, "tokens": tokens})
        elif self.path == "/detokenize":
            self._send(200, {"prompt": "".join(chr(token) for token in body["tokens"])})
        else:
            self._send(404, {"error": "not found"})

    def _chat(self, body: dict) -> None:
        server = self.server
        with server.lock:
            server.requests.append(body)
        if body.get("model") != server.served_name:
            self._send(404, {"error": f"model {body.get('model')} not found"})
            return
        if server.always_400:
            self._send(400, {"error": "bad request"})
            return
        user = body["messages"][-1]["content"]
        with server.lock:
            for marker in server.fail_once:
                if marker in user and marker not in server.failed:
                    server.failed.add(marker)
                    self._send(500, {"error": "temporary failure"})
                    return
        effort = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
        words = REASONING_WORDS.get(effort, 0) if server.reasoning else 0
        rate = server.loop_rate.get(effort or "", 0.0)
        loops = body.get("temperature") == 0 and rate and zlib.crc32(user.encode()) % 100 < rate * 100
        if loops or words + 3 > body["max_tokens"]:
            completion, content, finish = body["max_tokens"], None, "length"
            reasoning = "again " * min(words or 1, 50)
        else:
            completion, content, finish = words + 3, server.answer, "stop"
            reasoning = ("think " * words).strip() or None
        usage = {"prompt_tokens": len(user) // 4, "completion_tokens": completion, "total_tokens": len(user) // 4 + completion}
        if server.reasoning:
            usage["completion_tokens_details"] = {"reasoning_tokens": completion - (3 if content else 0)}
        extra = {}
        if body.get("return_token_ids") and not server.no_prompt_ids:
            extra["prompt_token_ids"] = [ord(char) for char in server.render(body["messages"], effort)]
        self._send(200, {
            **extra,
            "id": "fake",
            "object": "chat.completion",
            "model": server.served_name,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content, "reasoning": reasoning},
                "finish_reason": finish,
            }],
            "usage": usage,
        })


def option(argv: list[str], name: str, default: str | None = None) -> str | None:
    return argv[argv.index(name) + 1] if name in argv else default


def main(argv: list[str]) -> int:
    if argv[:1] == ["--version"]:
        print("0.35.0.dev0+fake")
        return 0
    if argv[:1] != ["serve"]:
        print("usage: fake_vllm.py serve MODEL --served-model-name NAME --port PORT", file=sys.stderr)
        return 2
    server = FakeVLLM(
        (option(argv, "--host", "127.0.0.1"), int(option(argv, "--port"))),
        option(argv, "--served-model-name"),
        reasoning="--reasoning-parser" in argv,
    )
    loop_high = os.environ.get("FAKE_VLLM_LOOP_HIGH")
    if loop_high:
        server.loop_rate = {"high": float(loop_high)}
    print("fake vLLM server ready", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
