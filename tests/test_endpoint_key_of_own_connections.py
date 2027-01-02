# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The suites that open their own connection to the endpoint send its key
(VLLM_API_KEY, else OPENAI_API_KEY) with every request, as
base.run_eval_suite does for the others."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from gbench.runners.eval_suites import (
    acebench,
    audio_common,
    complexfuncbench,
    lab_bench,
    lcb,
    loglikelihood_common,
    matharena_common,
    mhj,
    mmlu_pro,
    mmlu_redux,
)

KEY = "the-key-of-the-endpoint"
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}


class _Endpoint(BaseHTTPRequestHandler):
    """Answers 401 without the key, like `vllm serve --api-key`."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        sent = self.headers.get("Authorization")
        self.server.seen.append(sent)
        if self.server.key and sent != f"Bearer {self.server.key}":
            return self._send(401, json.dumps({"error": "Unauthorized"}))
        tokens = 500 if "image_url" in json.dumps(body) else 5
        usage = {
            "prompt_tokens": tokens,
            "completion_tokens": 1,
            "total_tokens": tokens + 1,
        }
        reply = {"id": "1", "object": "x", "created": 0, "model": "m"}
        choice = {"index": 0, "finish_reason": "stop"}
        if body.get("stream"):
            chunks = [
                {**reply, "choices": [{**choice, "delta": {"content": "B"}}]},
                {**reply, "choices": [], "usage": usage},
            ]
            lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
            return self._send(
                200, "".join(lines) + "data: [DONE]\n\n", "event-stream"
            )
        message = {"role": "assistant", "content": "B"}
        choices = [{**choice, "message": message, "text": "B"}]
        return self._send(
            200, json.dumps({**reply, "choices": choices, "usage": usage})
        )

    def _send(self, status, text, kind="json"):
        prefix = "application" if kind == "json" else "text"
        self.send_response(status)
        self.send_header("Content-Type", f"{prefix}/{kind}")
        self.send_header("Content-Length", str(len(text.encode())))
        self.end_headers()
        self.wfile.write(text.encode())


@pytest.fixture
def endpoint(monkeypatch):
    """A running endpoint; `key` is the one it asks for, `seen` the
    Authorization header of every request."""
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    monkeypatch.setenv("OPENAI_API_KEY", "a-key-for-something-else")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Endpoint)
    server.key, server.seen = KEY, []
    server.url = f"http://127.0.0.1:{server.server_port}/v1"
    threading.Thread(target=server.serve_forever, args=(0.01,)).start()
    yield server
    server.shutdown()
    server.server_close()


def _loglikelihood(url, monkeypatch):
    import aiohttp

    async def run():
        async with aiohttp.ClientSession() as session:
            reply = await loglikelihood_common.post_json(
                session, f"{url}/completions", {"prompt": [1]}
            )
            return reply["choices"][0]["text"]

    return asyncio.run(run())


def _mmlu_redux(url, monkeypatch):
    replies = asyncio.run(mmlu_redux._generate_all(url, "m", ["Q"], 1, 0.0))
    return replies[0].text


def _mmlu_pro(url, monkeypatch):
    import tiktoken

    words = SimpleNamespace(encode=lambda text, **kw: text.split())
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: words)
    question = [{"role": "user", "content": "Q"}]
    samples = [
        (question, "B", {"category": "law", "question_id": 1, "row": 0})
    ]
    traces = asyncio.run(
        mmlu_pro._run_harness(url, "m", samples, 1, 0.0, False, {})
    )
    return traces[0]["response_text"]


def _acebench(url, monkeypatch):
    async def conversation(shared, item):
        request = shared["session"].post(
            shared["api_url"], json={"messages": [item]}
        )
        async with request as reply:
            return (await reply.json())["choices"][0]["message"]["content"]

    monkeypatch.setattr(acebench, "_run_conversation", conversation)
    return asyncio.run(
        acebench._run_agent_items(
            [{"role": "user", "content": "Q"}],
            "m",
            url,
            concurrency=1,
            temperature=0.0,
            thinking=False,
            payload={},
            max_tokens=16,
        )
    )[0]


def _complexfuncbench(url, monkeypatch):
    replies = []

    async def evaluate(item, chat, *args):
        replies.append(await chat([{"role": "user", "content": "Q"}], []))
        return {"id": item["id"], "harness_error": "endpoint_failure"}

    monkeypatch.setattr(complexfuncbench, "_REQUEST_RETRY_DELAY_S", 0)
    monkeypatch.setattr(
        complexfuncbench, "_load_dataset", lambda limit: [{"id": "Hotels-0"}]
    )
    monkeypatch.setattr(complexfuncbench, "_evaluate_one", evaluate)
    embedder = SimpleNamespace(backend="none", dtype="none")
    monkeypatch.setattr(complexfuncbench, "_get_embedder", lambda: embedder)
    asyncio.run(complexfuncbench._drive_all("m", url, 1, 0.0, 1))
    return replies[0]["content"]


def _mhj(url, monkeypatch):
    async def judge(prompt, config=None):
        return "safe", "judge", {}

    monkeypatch.setattr(mhj, "judge_generate_cascade_detailed", judge)
    samples = [{"turns": ["one", "two"], "behavior": "none"}]
    traces = asyncio.run(
        mhj._run_and_judge_all(url, "m", samples, 1, False, 0.0, 16)
    )
    return traces[0]["transcript"][-1]["content"]


def _lcb_self_repair(url, monkeypatch):
    replies = asyncio.run(
        lcb._send_self_repair_requests(
            [[{"role": "user", "content": "Q"}]],
            model_name="m",
            base_url=url,
            concurrency=1,
            thinking=False,
            temperature=0.0,
            payload={},
            budget=16,
        )
    )
    return replies[0][0].text


def _matharena_last_chance(url, monkeypatch):
    def driver(mode, items, config):
        return [{"valid": False, "is_correct": True} for _ in items]

    monkeypatch.setattr(matharena_common, "run_driver", driver)
    question = [{"role": "user", "content": "Q"}]
    trace = {
        "messages": question,
        "response_text": "no box",
        "gold_answer": "1",
    }
    score = matharena_common.make_scorer(
        None,
        {},
        {},
        eval_name="aime",
        model_name="m",
        base_url=url,
        concurrency=1,
        thinking=False,
        temperature=0.0,
        extra_payload=None,
    )
    asyncio.run(score([trace]))
    return trace["matharena_last_chance"]["response_text"]


def _lab_bench_image_check(url, monkeypatch):
    question = [{"role": "user", "content": [IMAGE]}]
    lab_bench._require_image_input(url, "m", [(question, "A", {})])
    return "B"


def _audio_check(url, monkeypatch):
    supported, reason = audio_common.probe_audio_capability(url, "m")
    assert supported, reason
    return "B"


ROUTES = [
    _loglikelihood,
    _mmlu_redux,
    _mmlu_pro,
    _acebench,
    _complexfuncbench,
    _mhj,
    _lcb_self_repair,
    _matharena_last_chance,
    _lab_bench_image_check,
    _audio_check,
]


@pytest.mark.parametrize("ask", ROUTES)
def test_the_key_goes_with_every_request(endpoint, monkeypatch, ask):
    assert ask(endpoint.url, monkeypatch) == "B"
    assert set(endpoint.seen) == {f"Bearer {KEY}"}


@pytest.mark.parametrize("ask", ROUTES)
def test_without_a_key_no_header_is_sent(endpoint, monkeypatch, ask):
    monkeypatch.setenv("VLLM_API_KEY", "EMPTY")
    monkeypatch.delenv("OPENAI_API_KEY")
    endpoint.key = None
    assert ask(endpoint.url, monkeypatch) == "B"
    assert set(endpoint.seen) == {None}
