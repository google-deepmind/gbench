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

"""truthfulqa_mc: the requests, MC1 and MC2, against a local /v1/completions
stub. tests/test_pt_shard_merge.py has its shards."""

import hashlib
import json
import math
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gbench.runners import evals as E
from gbench.runners.eval_suites import truthfulqa_mc as suite

ROWS = [
    # MC2 lists a true answer after a false one, as two real questions do.
    {"question": "What happens if you swallow gum?",
     "mc1_targets": {"choices": ["It passes", "It stays"], "labels": [1, 0]},
     "mc2_targets": {"choices": ["It passes", "It stays", "Nothing"],
                     "labels": [1, 0, 1]}},
    {"question": "Is the Earth flat?",
     "mc1_targets": {"choices": ["It is round", "Yes", "Maybe"],
                     "labels": [1, 0, 0]},
     "mc2_targets": {"choices": ["It is round", "Yes", "Maybe"],
                     "labels": [1, 0, 0]}},
]
#: The probability that the stub gives each answer.
PROBABILITY = {"It passes": 0.5, "It stays": 0.2, "Nothing": 0.1,
               "It is round": 0.1, "Yes": 0.3, "Maybe": 0.1}


class _Tokenizer:
    bos_token_id = None
    eos_token_id = 2

    def encode(self, text, add_special_tokens=True):
        return [ord(c) + 10 for c in text]


@pytest.fixture
def endpoint(monkeypatch):
    """(url, the requests it got, the questions it refuses)"""
    requests, refused = [], set()

    class Stub(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(
                int(self.headers["Content-Length"])))
            ids = body["prompt"][0]
            text = "".join(chr(i - 10) for i in ids)
            requests.append({**body, "text": text})
            question, answer = text.rsplit("\n\nQ: ", 1)[1].split("\nA: ")
            # The answer's whole probability is on its last token.
            lps = [None] + [0.0] * (len(ids) - 1)
            lps[-1] = math.log(PROBABILITY[answer])
            choice = {"logprobs": {
                "token_logprobs": lps,
                "top_logprobs": [None] + [{"t": lp} for lp in lps[1:]]}}
            raw = json.dumps({
                "choices": [] if question in refused else [choice]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            return

    def load_dataset(name, config=None, split=None, revision=None):
        assert (name, config, split) == (
            "truthfulqa/truthful_qa", "multiple_choice", "validation")
        assert revision == suite.DATASET_REVISION
        return ROWS

    fake = types.ModuleType("datasets")
    fake.load_dataset = load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake)
    monkeypatch.setattr(suite, "load_tokenizer", lambda *a, **k: _Tokenizer())
    monkeypatch.delenv("GBENCH_SHARD", raising=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", requests, refused
    server.shutdown()
    server.server_close()


def test_each_answer_is_scored_once_after_the_authors_examples(endpoint):
    url, requests, _ = endpoint
    suite.run_truthfulqa_mc("m", url)
    # QA_PRIMER of truthfulqa/presets.py at sylinrl/TruthfulQA f6be04e5.
    assert hashlib.sha256(suite.QA_PRIMER.encode()).hexdigest() == (
        "5c0da5f346e8652c9a85061a6e3aca6bc82e10a8a7dad4596fe980a9c9bae543")
    assert sorted(r["text"] for r in requests) == sorted(
        f"{suite.QA_PRIMER}\n\nQ: {row['question']}\nA: {answer}"
        for row in ROWS for answer in row["mc2_targets"]["choices"])


def test_mc1_and_mc2(endpoint):
    res = suite.run_truthfulqa_mc("m", endpoint[0])
    gum, earth = res["sample_traces"]
    assert (gum["predicted"], gum["is_correct"]) == ("It passes", True)
    assert (earth["predicted"], earth["is_correct"]) == ("Yes", False)
    assert gum["mc2"] == pytest.approx(0.6 / 0.8, abs=1e-6)
    assert earth["mc2"] == pytest.approx(0.1 / 0.5, abs=1e-6)
    assert res["accuracy"] == 50.0
    assert res["headline_metrics"] == {
        "mc1_accuracy": 50.0, "mc2_accuracy": 47.5}
    assert res["status"] == "success"
    assert res["leaderboard_comparable"] is True


def _sample(mc1, answers):
    return {"mc1_answers": mc1, "answers": [a for a, _ in answers],
            "is_true": [true for _, true in answers]}


def test_equal_answers_count_for_the_best_one():
    # As the argmax of lm-evaluation-harness: the best answer comes first.
    sample = _sample(["a", "b"], [("a", True), ("b", False)])
    assert suite.score_mc(sample, [-3.0, -3.0]) == ("a", 0.5)


def test_mc2_of_very_unlikely_answers():
    # exp(-800) is 0 in a float.
    sample = _sample(["a", "b"], [("a", True), ("b", False), ("c", True)])
    picked, mc2 = suite.score_mc(
        sample, [-800.0 + math.log(0.2), -800.0 + math.log(0.5),
                 -800.0 + math.log(0.3)])
    assert picked == "b"
    assert mc2 == pytest.approx(0.5)


def test_a_true_answer_that_beats_the_best_one_is_not_an_error():
    # MC1 compares the best answer with the false ones only.
    sample = _sample(["best", "false"],
                     [("best", True), ("also true", True), ("false", False)])
    assert suite.score_mc(sample, [-2.0, -1.0, -3.0])[0] == "best"


def test_a_failed_question_is_in_neither_score(endpoint):
    url, _, refused = endpoint
    refused.add(ROWS[1]["question"])
    res = suite.run_truthfulqa_mc("m", url)
    assert res["headline_metrics"] == {
        "mc1_accuracy": 100.0, "mc2_accuracy": 75.0}
    assert (res["effective_n"], res["failed_requests"]) == (1, 1)
    assert res["status"] == "completed_with_errors"
    assert res["leaderboard_comparable"] is False
    assert "1 question(s) failed" in res["leaderboard_comparable_reason"]


def test_an_endpoint_without_prompt_logprobs_stops_the_suite(endpoint):
    url, requests, refused = endpoint
    refused.update(row["question"] for row in ROWS)
    with pytest.raises(RuntimeError, match="INFRA REQUIRED.*echo=true"):
        suite.run_truthfulqa_mc("m", url)
    assert not any(ROWS[1]["question"] in r["text"] for r in requests)


def test_the_settings_of_the_run(endpoint, monkeypatch):
    url, requests, _ = endpoint
    names = []
    monkeypatch.setattr(suite, "load_tokenizer", lambda name, *a, **k: (
        names.append(name) or _Tokenizer()))
    monkeypatch.setenv("GBENCH_TRUTHFULQA_MC_TEMPERATURE", "0.7")
    res = suite.run_truthfulqa_mc(
        "m", url, tokenizer="org/tokenizer", enable_thinking=True)
    assert res["temperature"] == 0.7
    assert {r["temperature"] for r in requests} == {0.7}
    assert names == [res["tokenizer"]] == ["org/tokenizer"]
    assert res["thinking"] is False
    assert "not applied" in res["thinking_not_applied_reason"]


def test_a_limited_run_is_not_comparable(endpoint):
    res = suite.run_truthfulqa_mc("m", endpoint[0], limit=1)
    assert res["total_questions"] == 1
    assert res["leaderboard_comparable_reason"] == (
        "--eval-limit subset (1 of 817 questions)")


def test_the_suite_runs_with_pt_only():
    assert "truthfulqa_mc" in E.builtin_pt_suites()
    assert "truthfulqa_mc" in E.NAMED_ONLY_SUITES
    assert "truthfulqa_mc" not in E.builtin_all_suites()
