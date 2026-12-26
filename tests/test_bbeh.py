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

"""bbeh: the prompt, the authors' scorer, and the scores of a run and of
merged shards."""

import json

import pytest

from gbench.runners.eval_suites import base
from gbench.runners.eval_suites import bbeh as B

#: The dataset in small.
_ROWS = [
    {"task": task, "input": f"{task}, question {i}?", "target": target,
     "mini": mini, "canary": "canary"}
    for task, i, target, mini in [
        ("boardgame qa", 0, "disproved", 1), ("boardgame qa", 1, "proved", 0),
        ("word sorting", 0, "7", 0), ("word sorting", 1, "9", 1),
        ("time arithmetic", 0, "[]", 1)]]

#: The endpoint's reply to each question.
_REPLIES = {
    "boardgame qa, question 0?": "The answer is: disproved",
    "boardgame qa, question 1?": "The answer is: unknown",
    "word sorting, question 0?":
        "<think>The answer is: 3</think>Step 7 is wrong. The answer is: 7.",
    "word sorting, question 1?": "The answer is: 8",
    "time arithmetic, question 0?": "The answer is: []"}


@pytest.fixture(name="dataset", autouse=True)
def _dataset(monkeypatch):
    import datasets

    def load_dataset(name, split, revision):
        assert (name, split, revision) == (
            B.DATASET_ID, "train", B.DATASET_REVISION)
        return _ROWS

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)


def test_a_question_and_the_papers_instruction():
    samples = B._load_bbeh_samples()
    assert samples[1] == (
        [{"role": "user", "content": (
            "boardgame qa, question 1?\n\n"
            "Think step by step, and when you provide the final answer, "
            'please use the prefix "The answer is:" without any modification, '
            "and provide the answer directly, with no formatting, no bolding, "
            'and no markup. For instance: "The answer is: 42" or "The answer '
            'is: yes". If the question is multiple choice with a single '
            "correct answer, the final answer must only be the letter "
            'corresponding to the correct answer. For example, "The answer '
            'is: (a)".')}],
        {"target": "proved", "mini": False},
        {"category": "boardgame_qa", "sample_id": "boardgame_qa/1"})
    assert [s[2]["sample_id"] for s in samples] == [
        "boardgame_qa/0", "boardgame_qa/1", "word_sorting/0",
        "word_sorting/1", "time_arithmetic/0"]


@pytest.mark.parametrize("reply, target, right", [
    # The examples at the end of the authors' evaluate.py.
    ("Ok The final answer is: \\boxed{4}.", "4", True),
    ("[Reasoning] The final answer is: \\boxed{4}.", "3", False),
    ("Alright! The final answer is: 2, 3, 4", "2,3,4", True),
    ("blah blah The final answer is: 2, 3, 4", "2,3,5", False),
    ("Ok The answer is: (A)", "a", True),
    ("Ok The answer is: (A)", "b", False),
    ("Ok The answer is: **25**\nHere's why.", "25.0", True),
    ("Ok The answer is: **25**\nHere's why.", "26.0", False),
    # What docs/evals/bbeh.md says about formatting.
    ("The answer is: 2,3", "2, 3", True),
    ("The answer is: 'Unknown'.", "unknown", True),
    ("The answer is: [unknown]", "unknown", True),
    ('The answer is: "unknown"', "unknown", False),
    ("**The answer is:** unknown", "unknown", False),
    ("The answer is: 25. Is it? The answer is: 26", "25", False),
    # What gbench adds: an empty reply is wrong.
    ("The answer is: []", "[]", True), ("", "[]", False), (None, "[]", False),
])
def test_score(reply, target, right):
    assert B.score_bbeh(reply, {"target": target, "mini": False}) is right


#: Gemini 2.0 Flash in Table 2 of the paper: accuracy per task in percent.
_GEMINI_2_FLASH = [
    42.5, 27.0, 3.5, 52.0, 48.3, 14.0, 35.0, 4.5, 15.5, 59.5, 9.5, 11.0,
    11.0, 1.5, 37.5, 9.0, 18.5, 23.0, 0.5, 48.0, 18.5, 26.0, 44.5]


def test_the_papers_averages_from_its_accuracies_per_task():
    traces = []
    for i, accuracy in enumerate(_GEMINI_2_FLASH):
        questions = 120 if i == 4 else 200   # disambiguation_qa has 120
        right = round(accuracy * questions / 100)
        traces += [{"category": f"task_{i}", "is_correct": n < right,
                    "gold_answer": {"mini": n % 10 == 0}}
                   for n in range(questions)]
    assert len(traces) == B._FULL_SIZE
    accuracy = 100 * sum(t["is_correct"] for t in traces) / len(traces)
    means = B._headline_metrics(
        {"accuracy": accuracy, "sample_traces": traces})
    # Tables 2 and 4 of the paper: 9.8 and 23.9.
    assert round(means["harmonic_mean"], 1) == 9.8
    assert round(means["micro_accuracy"], 1) == 23.9


def _run(monkeypatch, shard=None, sent=None, finish_reason="stop", **kwargs):
    """The suite's result for _REPLIES, with a stub for the endpoint."""
    async def send(**request):
        if sent is not None:
            sent.append(request)
        question = request["messages"][0]["content"].split("\n\n")[0]
        reply = _REPLIES[question]
        if isinstance(reply, base.Reply):
            return reply
        return base.Reply(text=reply, tool_calls=None,
                          finish_reason=finish_reason, completion_tokens=5)

    if shard:
        monkeypatch.setenv("GBENCH_SHARD", shard)
    else:
        monkeypatch.delenv("GBENCH_SHARD", raising=False)
    monkeypatch.setattr(base, "_send_single_request", send)
    return B.run_bbeh("m", "http://x/v1", 2, **kwargs)


def test_the_scores_of_a_run(monkeypatch):
    sent = []
    result = _run(monkeypatch, sent=sent, extra_payload={"top_k": 1})
    assert result["accuracy"] == 60.0
    # 50, 50 and 100% by task; the paper adds 1 to each.
    assert result["headline_metrics"] == {
        "micro_accuracy": 60.0, "mini_accuracy": 66.67,
        "harmonic_mean": round(3 / (1 / 51 + 1 / 51 + 1 / 101), 2)}
    assert result["leaderboard_comparable"] is True
    assert result["leaderboard_comparable_reason"] is None
    # Nothing about a question goes to the endpoint but its text.
    assert all(r["extra_payload"] == {"top_k": 1} for r in sent)


def test_the_papers_limit_is_not_a_cut_off(monkeypatch):
    result = _run(monkeypatch, finish_reason="length", max_output_tokens=99)
    assert result["official_max_tokens_sent"] == [8192]
    assert result["replies_cut_off_by_budget"] == 0
    assert result["leaderboard_comparable"] is True


def test_what_makes_a_run_not_comparable(monkeypatch):
    monkeypatch.setitem(base._RUN_KNOBS, "attempt_count", 2)
    monkeypatch.setenv("GBENCH_REPETITION_PENALTY", "1.3")
    result = _run(monkeypatch, limit=3, enable_thinking=True,
                  finish_reason="length")
    reason = result["leaderboard_comparable_reason"]
    assert "--eval-limit subset (3 of 4,520 questions)" in reason
    assert "temperature 1.0 (the authors' runs are greedy)" in reason
    assert "decoding penalties {'repetition_penalty': 1.3}" in reason
    assert "cut off" in reason


def test_a_thinking_run_is_comparable_if_it_is_greedy(monkeypatch):
    assert not _run(monkeypatch, enable_thinking=True)[
        "leaderboard_comparable"]
    monkeypatch.setenv("GBENCH_BBEH_TEMPERATURE", "0")
    assert _run(monkeypatch, enable_thinking=True)["leaderboard_comparable"]


def test_a_limit_above_the_number_of_questions_is_no_limit(monkeypatch):
    monkeypatch.setattr(B, "_FULL_SIZE", 5)
    assert _run(monkeypatch, limit=6)["leaderboard_comparable"]


@pytest.mark.parametrize("reply, accuracy, harmonic_mean", [
    # No reply, and a reply that the server deleted: not scored.
    (base.Reply(text=None, tool_calls=None, error="HTTP 500"), 75.0, 76.12),
    (base.Reply(text="", tool_calls=None, finish_reason="stop",
                parser_event=base.SERVER_PARSER_TEXT_LOST), 75.0, 76.12),
    # An empty reply: wrong.
    (base.Reply(text="", tool_calls=None, finish_reason="stop",
                completion_tokens=1), 60.0, 61.08)])
def test_a_question_without_an_answer(
        monkeypatch, reply, accuracy, harmonic_mean):
    monkeypatch.setitem(_REPLIES, "word sorting, question 1?", reply)
    result = _run(monkeypatch)
    assert result["accuracy"] == accuracy
    assert result["headline_metrics"]["harmonic_mean"] == harmonic_mean
    assert result["leaderboard_comparable"] is False
    assert result["leaderboard_comparable_reason"] == (
        "1 request(s) failed or came back empty")


def test_a_run_without_any_reply_has_no_score(monkeypatch):
    for question in _REPLIES:
        monkeypatch.setitem(_REPLIES, question, base.Reply(
            text=None, tool_calls=None, error="HTTP 500"))
    result = _run(monkeypatch)
    assert result["status"] == "failed" and result["accuracy"] is None
    assert result["headline_metrics"] == {}
    assert result["leaderboard_comparable"] is False


@pytest.mark.parametrize("nodes, finish_reason, options", [
    (2, "stop", {}),
    # There are 5 questions, so the last node has none.
    (6, "stop", {}),
    (2, "length", {"enable_thinking": True, "limit": 2})])
def test_merged_shards_equal_the_whole_run(
        monkeypatch, nodes, finish_reason, options):
    from gbench.merge import merge_suite

    shards = [_run(monkeypatch, shard=f"{i + 1}/{nodes}",
                   finish_reason=finish_reason, **options)
              for i in range(nodes)]
    assert not any(s["leaderboard_comparable"] for s in shards)
    if options:
        # Each shard draws its own 2 questions, which makes 4.
        options = {**options, "limit": 4}
    whole = _run(monkeypatch, finish_reason=finish_reason, **options)
    merged = merge_suite("bbeh", json.loads(json.dumps(shards)))
    if not options:
        for field in ("accuracy", "headline_metrics", "category_accuracy"):
            assert merged[field] == whole[field], field
    for field in ("leaderboard_comparable", "leaderboard_comparable_reason"):
        assert merged[field] == whole[field], field
    assert "merge_unreconciled_fields" not in merged


@pytest.mark.parametrize("thinking", [False, True])
def test_a_thinking_run_asks_for_thinking(monkeypatch, thinking):
    sent = []
    _run(monkeypatch, sent=sent, enable_thinking=thinking)
    assert {r["thinking"] for r in sent} == {thinking}
