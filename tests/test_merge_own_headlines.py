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

"""gbench --merge of the suites whose score is no count of right replies.

An F1, a mean ANLS, a mean over tasks, the better of two prompts: such a suite
turns base's result into its own in a last step, `_finish`, and its shards are
merged by the same step over all their replies (merge.merge_and_finish). So N
nodes must report what one node would, field by field.

Each suite runs here on a few made-up rows, through its own loader and run
function, once whole and once per shard, against the same replies: right, partly
right, wrong, empty, or no reply at all. No test contacts a network, a model
server or Docker.
"""

import hashlib
import importlib
import io
import json
import os
from collections import Counter

import pytest
from PIL import Image

from gbench import merge
from gbench.runners.eval_suites import SUITES, base
from gbench.runners.evals import MIXED_REPLIES_REASON


def _picture():
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": None}


class _Rows(list):
    """Rows whose columns can be read by name, as a datasets.Dataset."""

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self]
        return super().__getitem__(key)


# --------------------------------------------------------------------------- #
# The suites: made-up rows, and (right, partly right, wrong) replies to a gold
# --------------------------------------------------------------------------- #
def _hub(monkeypatch, rows):
    """`datasets.load_dataset` gives `rows`, a list or a function of the config."""
    import datasets
    monkeypatch.setattr(datasets, "load_dataset", lambda _name, config=None, **_kw: _Rows(
        rows(config) if callable(rows) else rows))


def _arc(monkeypatch, module):
    # one to three test pairs a task, so tasks and pairs give different means
    tasks = [{"id": f"task{i}", "train": [{"input": [[1]], "output": [[2]]}],
              "test": [{"input": [[i // 10, i % 10, k]], "output": [[i % 10, k]]}
                       for k in range(1 + i % 3)]} for i in range(14)]
    monkeypatch.setattr(module, f"_load_{module.__name__.rpartition('.')[2]}_tasks",
                        lambda: tasks)
    return lambda gold: (json.dumps(gold), "[[0]]", "no grid")


def _causalbench(monkeypatch, module):
    samples = [([{"role": "user", "content": f"premise {i}"}],
                "entailment" if i % 4 == 0 else "contradiction",
                {"category": f"{2 + i % 3}_vars", "num_variables": 2 + i % 3, "relation": "t"})
               for i in range(40)]
    monkeypatch.setattr(module, "_load_causalbench_samples", lambda **_kw: samples)
    monkeypatch.setattr(module, "_require_nltk", lambda: None)
    monkeypatch.setattr(module, "predicted_relation", lambda text: text or "contradiction")
    return lambda gold: (gold, "contradiction", "entailment")


def _cruxeval(monkeypatch, module):
    _hub(monkeypatch, [{"id": f"s{i}", "code": f"def f(x):\n    return x + {i}", "input": "1",
                        "output": str(1 + i)} for i in range(9)])
    monkeypatch.setattr(module, "sandbox_skip_reason", lambda: None)
    monkeypatch.setattr(module, "_grader_self_check", lambda: None)
    monkeypatch.setattr(module, "_check", lambda text, _gold: text or "failed")
    return lambda gold: ("passed", "excluded", "failed")


def _document(monkeypatch, module):
    kinds = ("table/list", "form", "figure")
    rows = [{"questionId": i, "question": f"What is in cell {i}?", "image": _picture(),
             "answers": [f"answer number {i}"], "question_types": [kinds[i % 3]],
             "answer_type": [kinds[i % 3]]} for i in range(30)]
    monkeypatch.setattr(module, "load_hub_parquet", lambda *_a, **_kw: rows)
    return lambda gold: (gold[0], gold[0].replace("number", "numbre"), "nothing")


def _textvqa(monkeypatch, module):
    rows = [{"question_id": i, "question": f"what does sign {i} say?", "image": _picture(),
             "answers": [f"word{i}"] * 6 + [f"part{i}"] * 2 + ["else"] * 2} for i in range(30)]
    monkeypatch.setattr(module, "load_hub_parquet", lambda *_a, **_kw: rows)
    return lambda gold: (gold[0], gold[6], "nothing")


def _graphwalks(monkeypatch, module):
    _hub(monkeypatch, [{"prompt": f"graph {i}", "answer_nodes": [f"n{i}", f"m{i}", f"k{i}"],
                        "problem_type": "parents" if i % 3 else "bfs", "prompt_chars": 7}
                       for i in range(30)])
    return lambda gold: (f"Final Answer: [{', '.join(gold)}]", f"Final Answer: [{gold[0]}, zz]",
                         "Final Answer: []")


def _i18n_translate(monkeypatch, module):
    # directions of unequal size, so a mean over the shards is not the corpus BLEU
    sizes = dict(zip(module.DIRECTIONS, (9, 4, 12)))

    class _Wmt:
        langpairs = sizes

        def source(self, direction):
            return [f"{direction} sentence {i}" for i in range(sizes[direction])]

        def references(self, direction):
            return [(f"the {direction} house number {i} stands on a small green hill",)
                    for i in range(sizes[direction])]

    monkeypatch.setattr(module, "DIRECTIONS", sizes)
    monkeypatch.setattr(module, "_wmt19_dataset", _Wmt)
    return lambda gold: (gold, gold.replace("small green", "tall"), "I do not know.")


def _lab_bench(monkeypatch, module):
    monkeypatch.setattr(module, "_require_image_input", lambda *_a: None)
    monkeypatch.setattr(module, "_load_category", lambda category: [
        {"id": f"{category}{i}", "question": f"{category} {i}: which gene?", "ideal": f"gene{i}",
         "distractors": ["x1", "x2"], "subtask": f"{category}-{i % 2}", "figure": _picture(),
         "tables": [_picture()], "protocol": "Step 1."} for i in range(3 + len(category) % 4)])
    return lambda gold: (f"[ANSWER]{gold['letter']}[/ANSWER]",
                         f"[ANSWER]{gold['refuse']}[/ANSWER]", "no letter here")


def _mmmu_pro(monkeypatch, module):
    _hub(monkeypatch, lambda _config: [
        {"id": f"q{i}", "question": f"Which one is {i}? <image 1>", "answer": "A",
         "options": "['red', 'blue', 'green', 'white']", "subject": f"s{i % 3}",
         "image_1": _picture(),
         "image": {"bytes": _picture()["bytes"] + bytes([i]), "path": None}} for i in range(13)])
    return lambda gold: ("Answer: A", "Answer: B", "Answer: C")


def _mrcr(monkeypatch, module):
    _hub(monkeypatch, [{"prompt": f"write poem {i}", "answer": f"key{i} roses are red {i}",
                        "random_string_to_prepend": f"key{i}", "n_chars": 12,
                        "total_messages": 1, "n_needles": 2 if i % 3 else 8} for i in range(30)])
    monkeypatch.setattr(module, "_o200k_encoder", lambda: None)
    monkeypatch.setenv("GBENCH_MRCR_WINDOW", "131072")
    return lambda gold: (gold["answer"], gold["answer"][:-7], "roses are red")


def _nexusraven_api_eval(monkeypatch, module):
    samples = [([{"role": "user", "content": f"{task} query {i}"}],
                json.dumps({"task": task, "key": i}), {"category": task})
               for n, task in enumerate(module.TASKS) for i in range(4 + 2 * n)]
    monkeypatch.setattr(module, "_load_nexusraven_api_eval_samples", lambda **_kw: samples)
    # (right, rejected by the parser: asked again)
    monkeypatch.setattr(module, "score", lambda _task, _key, text: (
        text.startswith("right"), text.startswith("broken")))
    return lambda gold: (f"right {gold}", f"broken {gold}", f"wrong {gold}")


def _seal_tools(monkeypatch, module):
    def call(i, **parameters):
        return repr([{"api": f"api{i}", "parameters": parameters, "responses": ["API_call_0"]}])
    _hub(monkeypatch, [{"id": i, "domain": "out-domain" if i % 3 else "in-domain",
                        "conversations": [{"value": f"call tool {i}"},
                                          {"value": call(i, city=f"c{i}", day=i, hour=2)}]}
                       for i in range(30)])
    return lambda gold: (gold, gold.replace("'hour': 2", "'hour': 3"), "no call")


OWN = {"arc_agi": _arc, "arc_agi_2": _arc, "causalbench": _causalbench, "cruxeval": _cruxeval,
       "docvqa": _document, "graphwalks": _graphwalks, "i18n_translate": _i18n_translate,
       "infographicvqa": _document, "lab_bench": _lab_bench, "mmmu_pro": _mmmu_pro,
       "mrcr": _mrcr, "nexusraven_api_eval": _nexusraven_api_eval, "seal_tools": _seal_tools,
       "textvqa": _textvqa}


# --------------------------------------------------------------------------- #
# One run, whole or one shard
# --------------------------------------------------------------------------- #
class _Runs:
    """Runs of one suite in which a request gets the same reply on every node: a right, partly
    right, wrong, empty or no reply below the shares in `upto`; the share `cut` of the replies
    stops at the token budget."""

    def __init__(self, monkeypatch, suite, upto=(0.4, 0.6, 0.8, 0.9), cut=0):
        self.suite, self.monkeypatch, self.upto, self.cut = suite, monkeypatch, upto, cut
        self.golds, self.asked, self.lost = {}, Counter(), 0
        module = importlib.import_module(f"gbench.runners.eval_suites.{suite}")
        self.replies = OWN[suite](monkeypatch, module)
        run = module.run_eval_suite

        def noted(**kw):
            for messages, gold, _meta in filter(None, kw["samples"]):
                self.golds[json.dumps(messages)] = gold
            return run(**kw)
        monkeypatch.setattr(module, "run_eval_suite", noted)
        monkeypatch.setattr(base, "_send_single_request", self._answer)

    async def _answer(self, **kw):
        asked = json.dumps(kw["messages"])
        self.asked[asked] += 1             # another attempt gets another reply
        draw, end = (x / 256 for x in hashlib.sha256(
            f"{asked} {self.asked[asked]}".encode()).digest()[:2])
        for text, share in zip((*self.replies(self.golds[asked]), ""), self.upto):
            if draw < share:
                return base.Reply(text=text, tool_calls=None, completion_tokens=len(text),
                                  finish_reason="length" if end < self.cut else "stop")
        self.lost += 1
        return base.Reply(text=None, tool_calls=None, error="HTTP 503")

    def __call__(self, shard=None, **kw):
        self.asked.clear()
        if shard:
            self.monkeypatch.setenv("GBENCH_SHARD", shard)
        else:
            self.monkeypatch.delenv("GBENCH_SHARD", raising=False)
        result = SUITES[self.suite](model_name="m", base_url="http://x/v1", concurrency=4,
                                    max_output_tokens=1024, **kw)
        self.monkeypatch.delenv("GBENCH_SHARD", raising=False)
        return json.loads(json.dumps(result, default=str))

    def shards(self, n, **kw):
        return [self(f"{i}/{n}", **kw) for i in range(1, n + 1)]

    def merged(self, n, **kw):
        return self.merge(self.shards(n, **kw))

    def merge(self, shards):
        return json.loads(json.dumps(merge.merge_suite(self.suite, shards), default=str))


def _figures(result):
    """`result` without the clock, and without two texts that a merge words in its own way: a
    cause of the status names its shard."""
    out = {k: v for k, v in result.items() if k not in merge.SHARD_FIELDS and k not in (
        "sample_traces", "status_reason", "duration_s", "duration_s_by_shard", "attempts",
        "run_shape", "started_at", "finished_at")}
    out["attempts"] = {k: v for k, v in (result.get("attempts") or {}).items()
                       if k != "fewer_scored_attempts_note"}
    if "pass_at_5_run" in out:
        out["pass_at_5_run"] = _figures(out["pass_at_5_run"])
    return out


#: attempts, shares of the replies, and the share cut off: requests lost, a few or many replies
#: cut off, and all of it with three attempts
RUNS = [(1, (0.4, 0.6, 0.8, 0.9), 0), (1, (0.4, 0.6, 1), 0.08), (1, (0.4, 0.6, 1), 0.3),
        (3, (0.4, 0.6, 0.8, 0.9), 0.3)]


@pytest.mark.parametrize("attempts, upto, cut", RUNS)
@pytest.mark.parametrize("suite", sorted(OWN))
def test_n_nodes_report_what_one_node_does(monkeypatch, suite, attempts, upto, cut):
    monkeypatch.setitem(base._RUN_KNOBS, "attempt_count", attempts)
    run = _Runs(monkeypatch, suite, upto, cut)
    whole = run(attempt_count=attempts)
    assert whole["accuracy"] and bool(run.lost) == (upto[-1] < 1)
    for n in (2, 3, 4):
        shards = run.shards(n, attempt_count=attempts)
        # a shard has another score than the whole run
        assert {s["accuracy"] for s in shards} != {whole["accuracy"]}
        merged = run.merge(shards)
        assert _figures(merged) == _figures(whole), n
        assert len(merged["sample_traces"]) == len(whole["sample_traces"])


@pytest.mark.parametrize("suite", sorted(OWN))
def test_a_figure_the_shards_agree_on_is_made_again(monkeypatch, suite):
    """With right replies only, two shards of one size have the same rates and the same counts,
    and such a count is not the whole run's."""
    run = _Runs(monkeypatch, suite, upto=(1,))
    assert _figures(run.merged(2)) == _figures(run())


@pytest.mark.parametrize("suite", ["arc_agi", "arc_agi_2"])
def test_arc_judges_its_status_over_the_union(monkeypatch, suite):
    """At most one attempt in ten may be cut off: a shard above that says nothing of the run."""
    run = _Runs(monkeypatch, suite, upto=(0.4, 0.6, 1), cut=0.08)
    shards = run.shards(3)
    assert {s["status"] for s in shards} == {"success", "completed_with_errors"}
    merged, whole = run.merge(shards), run()
    assert merged["status"] == whole["status"] == "success"
    assert merged["status_reason"] is whole["status_reason"] is None
    run.cut = 0.3
    assert run.merged(3)["status_reason"] == run()["status_reason"]


def test_the_causes_of_cruxevals_second_run_are_named_once(monkeypatch):
    merged = _Runs(monkeypatch, "cruxeval").merged(2)
    assert merged["status"] == merged["pass_at_5_run"]["status"] == "completed_with_errors"
    assert merged["status_reason"].count("pass@5 run: ") == 1
    first, _, second = merged["status_reason"].partition("; pass@5 run: ")
    for causes in (first, second):
        assert causes.startswith("shard 1/2: ") and "; shard 2/2: " in causes


def test_the_replies_causalbench_asked_again_are_added_up(monkeypatch):
    run = _Runs(monkeypatch, "causalbench")
    shards = run.shards(2)
    for n, shard in enumerate(shards, 1):
        shard["upstream_reask"]["reasks_exhausted"] = n
    merged = run.merge(shards)
    assert merged["upstream_reask"]["reasks_exhausted"] == 3
    assert "3 request(s) still came back with null content" in merged[
        "leaderboard_comparable_reason"]


def test_a_shard_its_traces_do_not_score_is_refused(monkeypatch):
    run = _Runs(monkeypatch, "docvqa")
    shards = run.shards(2)
    shards[1]["accuracy"] += 1
    with pytest.raises(merge.MergeError, match="docvqa: the traces of shard 2/2 give the score"):
        run.merge(shards)


@pytest.mark.parametrize("suite", ["arc_agi", "arc_agi_2"])
def test_arc_shards_of_an_older_version_are_refused(monkeypatch, suite):
    """An attempt asked again had its place in the second batch there, not its own, so the two
    attempts at a pair could count as two pairs. Such files merge if nothing was asked again."""
    run = _Runs(monkeypatch, suite)
    shards = run.shards(2)
    for trace in shards[1]["sample_traces"]:
        if trace.get("earlier_try"):
            del trace["earlier_try"]["scoring_excluded"]
    with pytest.raises(merge.MergeError, match="an older gbench version"):
        run.merge(shards)


@pytest.mark.parametrize("suite", ["docvqa", "infographicvqa", "textvqa"])
def test_the_shards_of_a_comparable_run_merge_to_one(monkeypatch, suite):
    run = _Runs(monkeypatch, suite, upto=(0.5, 0.7, 1))
    assert run()["leaderboard_comparable"] is True
    assert {s["leaderboard_comparable"] for s in run.shards(3)} == {False}
    merged = run.merged(3)
    assert merged["leaderboard_comparable"] is True
    assert merged["leaderboard_comparable_reason"] is None


@pytest.mark.parametrize("suite", ["arc_agi", "graphwalks", "textvqa"])
def test_the_merge_does_not_read_this_nodes_shard(monkeypatch, suite):
    run = _Runs(monkeypatch, suite)
    whole, shards = run(), run.shards(2)
    monkeypatch.setenv("GBENCH_SHARD", "2/2")
    assert _figures(merge.merge_suite(suite, shards)) == _figures(whole)
    assert os.environ["GBENCH_SHARD"] == "2/2"


def test_the_eval_runners_reason_stays(monkeypatch):
    """The runner adds it after the suite's last step, which does not know it."""
    shards = _Runs(monkeypatch, "docvqa", upto=(0.5, 0.7, 1)).shards(2)
    base.add_comparability_reason(shards[1], MIXED_REPLIES_REASON)
    merged = merge.merge_suite("docvqa", shards)
    assert merged["leaderboard_comparable"] is False
    assert merged["leaderboard_comparable_reason"] == MIXED_REPLIES_REASON


def test_a_limited_run_keeps_its_plan_and_its_reason(monkeypatch):
    run = _Runs(monkeypatch, "graphwalks")
    merged = run.merged(3, limit=4)
    assert merged["eval_limit_plan"]["samples"] == len(merged["sample_traces"]) == 12
    assert "--eval-limit" in merged["leaderboard_comparable_reason"]


def test_a_withheld_score_is_not_re_counted(monkeypatch):
    """A shard that scored replies and still has no score is of a suite that makes it in another
    way: the share of right replies must not take its place."""
    run = _Runs(monkeypatch, "mmmu_pro")
    shards = run.shards(4)             # each holds one setting, asked in one prompt mode
    assert {s["accuracy"] for s in shards} == {None}
    assert merge.merge_suite("mmmu_pro", shards)["accuracy"] == run()["accuracy"]
    with pytest.raises(merge.MergeError, match="own merge_shards: MMMU-Pro"):
        merge.merge_suite("gsm8k", shards)
