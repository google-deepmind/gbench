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

"""Statistical parity, privacy and file boundaries of compare_eval_runs."""

import json
import os

import pytest

from gbench.compare import compare_runs
from gbench.mcp_server import paired
from gbench.mcp_server.results import Results

NAME = "eval_gsm8k_model_hf.json"


def _result(suite="gsm8k", wrong=(), excluded=(), **fields):
    traces = [
        {
            "sample_key": f"private-question-{i}",
            "is_correct": i not in wrong,
            "scoring_excluded": i in excluded,
            "prompt": "private prompt",
        }
        for i in range(40)
    ]
    return {
        "benchmark_type": "eval",
        "eval_name": suite,
        "model_name": "org/model",
        "model_short": "model",
        "format": "hf",
        "status": "success",
        "scaffold_id": "s",
        "run_shape": {},
        "total_questions": len(traces),
        "sample_traces": traces,
        "accuracy": 100 - 2.5 * len(wrong),
        **fields,
    }


def _save(directory, result):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"eval_{result['eval_name']}_model_hf.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    return path


@pytest.fixture
def runs(tmp_path):
    if not paired._supported():
        pytest.skip("requires descriptor-relative reads")
    _save(tmp_path / "a", _result(wrong=range(10)))
    _save(tmp_path / "b", _result())
    return Results(tmp_path)


def _parity(runs):
    root = runs.results_dir
    cli = compare_runs(root / "a", root / "b")
    report = runs.compare_eval_runs("a", "b")
    assert report["alpha"] == cli["alpha"]
    assert report["p_adjustment"] == cli["p_adjustment"]
    for actual, expected in zip(report["suites"], cli["suites"], strict=True):
        for field, value in expected.items():
            if field not in {
                "file_a",
                "file_b",
                "only_in_a",
                "only_in_b",
                "reason",
                "notes",
            }:
                assert actual[field] == value
    payload = json.dumps(report, allow_nan=False)
    for forbidden in (
        "file_a",
        "file_b",
        "only_in_a",
        "only_in_b",
        "sample_traces",
        "private-question",
        "private prompt",
        str(root),
    ):
        assert forbidden not in payload
    return report["suites"]


def test_binary_parity(runs):
    [row] = _parity(runs)
    assert row["test"] == "mcnemar_exact"
    assert row["difference"] == 25 and row["verdict"] == "B higher"
    _save(runs.results_dir / "a", _result())
    assert _parity(runs)[0]["verdict"] == "no clear difference"


def test_graded_and_video_parity(runs):
    for name, score in [("a", 0.25), ("b", 0.75)]:
        graded = _result("spoken_squad", accuracy=score * 100)
        video = _result(
            "perception_test", wrong=range(10) if name == "a" else ()
        )
        for i, trace in enumerate(graded["sample_traces"]):
            trace["token_f1"] = score
            video["sample_traces"][i]["sample_key"] = (
                f"sample_id:v{i // 2}/{i}"
            )
        for result in (graded, video):
            _save(runs.results_dir / name, result)
    _, video_row, graded_row = _parity(runs)
    assert video_row["test"] == "video_bounded_betting"
    assert video_row["videos"] == 20
    assert graded_row["test"] == "bounded_betting"


@pytest.mark.parametrize("dead_b", [(), range(10, 40)])
def test_other_suite_changes_the_fully_scored_verdict(runs, dead_b):
    _save(runs.results_dir / "a", _result(wrong=range(6)))
    for side, excluded in [("a", range(10)), ("b", dead_b)]:
        _save(runs.results_dir / side, _result("other", excluded=excluded))
    full, other = _parity(runs)
    assert full["p_holm"] == 0.03125
    assert full["verdict"] == "no clear difference"
    assert "Holm" in full["notes"][0]
    assert other["unscored_a"] == 10
    assert (other["scored_only"] is None) == bool(dead_b)


def test_missing_attempt_and_unscored_counts(runs):
    a = _result(excluded=[1])
    a["sample_traces"].pop()
    _save(runs.results_dir / "a", a)
    [row] = _parity(runs)
    assert row["missing_a"] == row["unscored_a"] == 1
    assert row["scored_only"]["questions"] == 38
    assert row["score_is_headline"] and row["headline_a"] == 100
    assert row["score_a"] == 95
    assert row["notes"]


@pytest.mark.parametrize("value", [-1, 2, "1", float("nan"), float("inf")])
def test_invalid_scored_trace_cannot_make_a_winner(runs, value):
    a = _result()
    for trace in a["sample_traces"]:
        trace["is_correct"] = value
    _save(runs.results_dir / "a", a)
    with pytest.raises(ValueError, match="Invalid scored eval trace"):
        runs.compare_eval_runs("a", "b")


def test_unscored_and_fractional_traces_keep_cli_semantics(runs):
    a = _result(excluded=[0])
    traces = a["sample_traces"]
    traces[0]["is_correct"] = 2
    traces[1].update(is_correct=-1, judge_grade="JUDGE_OUTAGE")
    traces[2]["is_correct"] = None
    traces[3]["is_correct"] = 0.5
    _save(runs.results_dir / "a", a)
    [row] = _parity(runs)
    assert row["unscored_a"] == 2 and row["score_a"] == 91.25


@pytest.mark.parametrize("key, value, scored_only", [
    ("score_a", 101, False), ("score_b", -1, True),
    ("difference", float("inf"), False), ("ci95", [-101, 0], True),
    ("ci95", [1, -1], False), ("p_value", float("nan"), True),
    ("p_holm", 1.01, False),
])
def test_bad_statistic(runs, monkeypatch, key, value, scored_only):
    _save(runs.results_dir / "a", _result(excluded=[0]))
    compare = paired.compare_entries

    def invalid(a, b):
        report = compare(a, b)
        row = report["suites"][0]
        target = row["scored_only"] if scored_only else row
        target[key] = value
        return report

    monkeypatch.setattr(paired, "compare_entries", invalid)
    with pytest.raises(ValueError, match="Invalid paired statistic"):
        runs.compare_eval_runs("a", "b")


@pytest.mark.parametrize("instance_ids", [None, 40, 41])
def test_shared_loss_and_repeated_instance_rows(runs, instance_ids):
    for side in ("a", "b"):
        _save(
            runs.results_dir / side,
            _result(total_questions=41, total_instance_ids=instance_ids),
        )
    [row] = _parity(runs)
    assert row["comparable"] == (instance_ids == 40)
    if not row["comparable"]:
        assert "neither run" in row["reason"]


def test_question_labels_and_scaffold_details_stay_private(runs):
    a = _result()
    a["sample_traces"][0]["sample_key"] = "raw question text"
    _save(runs.results_dir / "a", a)
    [row] = _parity(runs)
    assert not row["comparable"] and "question sets" in row["reason"]
    assert "raw question text" not in json.dumps(row)
    _save(runs.results_dir / "a", _result(scaffold_id="sk-private-1234567890"))
    [row] = _parity(runs)
    assert not row["comparable"] and "scaffold" in row["reason"]
    assert "sk-private" not in json.dumps(row)


def _pool(root, path):
    files = [str(path.relative_to(root))]
    (root / "pool.json").write_text(json.dumps({
        "suites": {"gsm8k": {"result_files": files}},
    }))


@pytest.mark.parametrize("hardlink", [True, False])
def test_pool_keeps_the_child_condition(runs, hardlink):
    for side in ("a", "b"):
        root = runs.results_dir / side
        child = root / "gsm8k" / "01-01-120000"
        (root / NAME).unlink()
        path = _save(child, _result(scaffold_id=side))
        _pool(root, path)
        (root / "summary.json").write_text("{}")
        (child / "summary.json").write_text("{}")
        if hardlink:
            (root / NAME).hardlink_to(path)
        condition = {
            "pillar": "evals",
            "scaffold": {
                "scaffold_id": side,
                "pinned": {"same": True},
            },
        }
        (child / "metadata.json").write_text(
            json.dumps({"conditions": [condition]})
        )
    [row] = _parity(runs)
    assert row["comparable"] and row["questions"] == 40


@pytest.mark.parametrize("own_eval", [True, False])
def test_nested_independent_run_is_never_inherited(runs, own_eval):
    root = runs.results_dir / "a"
    (root / "summary.json").write_text("{}")
    other = root / "01-01-120000"
    _save(other, _result())
    (other / "summary.json").write_text("{}")
    if own_eval:
        [row] = runs.compare_eval_runs("a", "b")["suites"]
        assert row["verdict"] == "B higher" and row["score_a"] == 75
    else:
        (root / NAME).unlink()
        with pytest.raises(ValueError, match="eval result files"):
            runs.compare_eval_runs("a", "b")


@pytest.mark.parametrize("folder", ["gsm8k/missing", "gsm8k/../../b", "wrong"])
def test_missing_or_ambiguous_pool_member_fails_closed(runs, folder):
    root = runs.results_dir / "a"
    _pool(root, root / folder / NAME)
    with pytest.raises(ValueError, match="pool result"):
        runs.compare_eval_runs("a", "b")


def test_symlinked_posix_pool_is_rejected(runs):
    root = runs.results_dir / "a"
    child = _save(root / "gsm8k" / "01-01-120000", _result())
    _pool(root, child)
    (root / NAME).unlink()
    _link(root / NAME, child.relative_to(root))
    with pytest.raises(ValueError, match="Symbolic links"):
        runs.compare_eval_runs("a", "b")


def test_unrelated_pool_root_file_is_not_a_hardlink(runs):
    root = runs.results_dir / "a"
    child = _save(root / "gsm8k" / "01-01-120000", _result())
    _pool(root, child)
    with pytest.raises(ValueError, match="Unlisted pool result"):
        runs.compare_eval_runs("a", "b")


def test_root_run_does_not_absorb_sibling_runs(runs):
    root = runs.results_dir
    _save(root, _result(wrong=range(10)))
    [row] = runs.compare_eval_runs(root.name, "b")["suites"]
    assert row["verdict"] == "B higher"


def test_opaque_alias_and_private_labels(runs):
    root = runs.results_dir
    secret = "sk-never-return-this-value"
    (root / "a").rename(root / secret)
    alias = next(
        r["run_id"] for r in runs.list_runs()["runs"] if r["run_id"] != "b"
    )
    _save(
        root / secret, _result(model_name=str(root / secret), accuracy=secret)
    )
    _save(root / alias, _result(wrong=range(20)))
    report = runs.compare_eval_runs(alias, "b")
    assert report["run_a"] == alias
    assert report["suites"][0]["difference"] == 0
    assert report["suites"][0]["notes"]
    assert secret not in json.dumps(report) and str(root) not in json.dumps(
        report
    )
    with pytest.raises(ValueError) as exc:
        runs.compare_eval_runs(secret, "b")
    assert secret not in str(exc.value)


def test_tagged_and_private_configurations_stay_distinct(runs):
    labels = [
        "foo:latest", "org/model:tag", "weights/model.ckpt",
        "/home/user/model", "org/../private", "modelsk-private-1234567890",
    ]
    for side in ("a", "b"):
        root = runs.results_dir / side
        (root / NAME).unlink()
        for i, name in enumerate(labels):
            result = _result(model_name=name, model_short=name)
            (root / f"eval_gsm8k_m{i}_hf.json").write_text(json.dumps(result))
    report = runs.compare_eval_runs("a", "b")
    assert report == runs.compare_eval_runs("a", "b")
    rows = report["suites"]
    assert all(r["model_a"] == r["model_b"] == r["model_short"] for r in rows)
    assert {r["model_a"] for r in rows} == {
        *labels[:2], *(f"[REDACTED:{i}]" for i in range(1, 5))
    }
    assert all(name not in json.dumps(report) for name in labels[2:])


def test_unmatched_label_cannot_forge_shared_loss(runs):
    label = "run A counts 123456789 additional sample(s) that neither run"
    _save(runs.results_dir / "a", _result("other", model_short=label))
    _, row = runs.compare_eval_runs("a", "b")["suites"]
    assert not row["comparable"] and "No unique" in row["reason"]
    assert "123456789" not in json.dumps(row)


@pytest.mark.parametrize("name", ["missing", "../escape", "a"])
def test_unknown_unsafe_or_duplicate_id(runs, name):
    with pytest.raises(ValueError) as exc:
        runs.compare_eval_runs("a", name)
    assert "../" not in str(exc.value)


def test_same_directory_identity(runs, monkeypatch):
    monkeypatch.setattr(paired, "_identity", lambda fd: (1, 2))
    with pytest.raises(ValueError, match="different runs"):
        runs.compare_eval_runs("a", "b")


def test_summary_only(runs):
    directory = runs.results_dir / "a"
    (directory / NAME).unlink()
    (directory / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="eval result files"):
        runs.compare_eval_runs("a", "b")


@pytest.mark.parametrize("name", ["eval_broken.json", "metadata.json"])
@pytest.mark.parametrize("content", ["{", "[]", "null"])
def test_broken_artifact_cannot_shrink_the_family(runs, name, content):
    (runs.results_dir / "a" / name).write_text(content)
    with pytest.raises(ValueError) as exc:
        runs.compare_eval_runs("a", "b")
    assert name not in str(exc.value) and str(runs.results_dir) not in str(
        exc.value
    )


@pytest.mark.parametrize("name", ["eval_other_model_hf.json", "metadata.json"])
def test_directory_cannot_remove_a_holm_test(runs, name):
    root = runs.results_dir / "a"
    _save(root, _result(wrong=range(6)))
    for side in ("a", "b"):
        _save(runs.results_dir / side, _result("other"))
    first, _ = _parity(runs)
    assert first["p_holm"] == 0.0625
    assert first["verdict"] == "no clear difference"
    path = root / name
    path.unlink(missing_ok=True)
    path.mkdir()
    with pytest.raises(ValueError, match="regular eval artifact"):
        runs.compare_eval_runs("a", "b")


@pytest.mark.parametrize(
    "limit, expected",
    [
        ("_MAX_BYTES", "total read"),
        ("_MAX_FILE", "per-file"),
        ("_MAX_ENTRIES", "directory entries"),
        ("_MAX_RESULTS", "eval files"),
    ],
)
def test_limits(runs, monkeypatch, limit, expected):
    size = max(
        (runs.results_dir / side / NAME).stat().st_size for side in ("a", "b")
    )
    monkeypatch.setattr(paired, limit, size if limit == "_MAX_BYTES" else 1)
    with pytest.raises(ValueError, match=expected):
        runs.compare_eval_runs("a", "b")


def test_unavailable_no_follow_support(tmp_path, monkeypatch):
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    with pytest.raises(ValueError, match="descriptor-relative"):
        Results(tmp_path).compare_eval_runs("a", "b")


def _link(link, target):
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("symlink creation requires elevated privilege")
        raise


@pytest.mark.parametrize("name", ["eval_alias.json", "metadata.json", "child"])
def test_reject_symlinks(runs, name):
    target = runs.results_dir / "b"
    if name != "child":
        target = target / NAME
    _link(runs.results_dir / "a" / name, target)
    with pytest.raises(ValueError, match="Symbolic links"):
        runs.compare_eval_runs("a", "b")


def test_external_symlink_instead_of_a_run(runs):
    root = runs.results_dir / "isolated"
    _save(root / "a", _result())
    _link(root / "b", runs.results_dir / "b")
    with pytest.raises(ValueError, match="Unknown run"):
        Results(root).compare_eval_runs("a", "b")
    _save(root / "c", _result())
    _link(root / "a" / "eval_external.json", runs.results_dir / "b" / NAME)
    with pytest.raises(ValueError, match="Symbolic links"):
        Results(root).compare_eval_runs("a", "c")


def test_read_failure_hides_the_path(runs, monkeypatch):
    def unreadable(*args):
        raise PermissionError(f"denied: {runs.results_dir}/private-eval.json")

    monkeypatch.setattr(paired, "_regular", unreadable)
    with pytest.raises(ValueError, match="Cannot read") as exc:
        runs.compare_eval_runs("a", "b")
    assert "private-eval" not in str(exc.value)
    assert str(runs.results_dir) not in str(exc.value)


def test_replacement_after_enumeration_is_not_followed(runs, monkeypatch):
    original = paired._regular
    path = runs.results_dir / "a" / NAME

    def replace(stack, parent, name, items):
        path.unlink()
        _link(path, runs.results_dir / "b" / NAME)
        return original(stack, parent, name, items)

    monkeypatch.setattr(paired, "_regular", replace)
    with pytest.raises(ValueError, match="Cannot read") as exc:
        runs.compare_eval_runs("a", "b")
    assert str(path) not in str(exc.value)


@pytest.mark.parametrize("name", ["a", NAME, "metadata.json"])
def test_replaced_directory_or_regular_file(runs, monkeypatch, name):
    root = runs.results_dir
    (root / "a" / "metadata.json").write_text("{}")
    path = root / name if name == "a" else root / "a" / name
    original = paired._Reader.scan

    def scan(reader, fd):
        items = original(reader, fd)
        if name in items:
            info = path.stat()
            old = path.rename(path.with_suffix(".old"))
            if old.is_dir():
                _save(path, _result())
                (path / "metadata.json").write_text("{}")
            else:
                path.write_bytes(old.read_bytes())
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        return items

    monkeypatch.setattr(paired._Reader, "scan", scan)
    with pytest.raises(ValueError, match="changed during comparison") as exc:
        runs.compare_eval_runs("a", "b")
    assert str(root) not in str(exc.value)


def test_same_size_modification_during_read(runs, monkeypatch):
    path = runs.results_dir / "a" / NAME

    def change_after_stat(*args, **kwargs):
        stream = open(*args, **kwargs)
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 2_000_000_000))
        return stream

    monkeypatch.setattr(paired, "open", change_after_stat, raising=False)
    with pytest.raises(ValueError, match="changed during comparison"):
        runs.compare_eval_runs("a", "b")
