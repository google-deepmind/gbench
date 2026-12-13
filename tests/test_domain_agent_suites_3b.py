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

"""Unit tests for PR 3B domain/agent suites: agents_last_exam, biomysterybench, officeqa_pro, cybergym."""

import asyncio
from pathlib import Path
from unittest import mock

import pytest

from gbench.runners import evals as E
from gbench.runners.eval_suites import SUITES, ROADMAP_SUITES, SANDBOXED_SUITES, TOOL_CALLING_SUITES
from gbench.runners.eval_suites import agents_last_exam, biomysterybench, cybergym, officeqa_pro
from gbench.runners.eval_suites.canonical_sync import CANONICAL_SYNC
from gbench import smoke


# --------------------------------------------------------------------------- #
# Registration & promotion contracts
# --------------------------------------------------------------------------- #
def test_pr3b_suites_registered_and_named_only():
    for name in ("agents_last_exam", "biomysterybench", "officeqa_pro", "cybergym"):
        assert name in SUITES
        assert name in E.NAMED_ONLY_SUITES
        assert name not in E.builtin_all_suites()
        assert name in CANONICAL_SYNC
    assert "cybergym" not in ROADMAP_SUITES
    assert "biomysterybench" in smoke.GEMINI_SUITES
    assert "officeqa_pro" not in smoke.GEMINI_SUITES
    assert "cybergym" not in smoke.GEMINI_SUITES
    assert "biomysterybench" in TOOL_CALLING_SUITES
    assert "officeqa_pro" in TOOL_CALLING_SUITES
    for name in ("agents_last_exam", "biomysterybench", "cybergym"):
        assert name in SANDBOXED_SUITES


# --------------------------------------------------------------------------- #
# agents_last_exam
# --------------------------------------------------------------------------- #
def test_ale_discover_tasks_respects_cpu_and_docker_sets(tmp_path):
    (tmp_path / "selected_tasks").mkdir()
    (tmp_path / "selected_tasks" / "gpu.txt").write_text("gpu_task_1\n", encoding="utf-8")
    for tid in ("cpu_task_1", "vm_task_1", "gpu_task_1"):
        (tmp_path / "tasks" / tid).mkdir(parents=True)
    (tmp_path / "tasks" / "vm_task_1" / "vm.qcow2").write_text("fake", encoding="utf-8")

    assert agents_last_exam.discover_tasks(str(tmp_path), "v1.1") == ["cpu_task_1", "gpu_task_1", "vm_task_1"]
    assert agents_last_exam.discover_tasks(str(tmp_path), "cpu") == ["cpu_task_1", "vm_task_1"]
    assert agents_last_exam.discover_tasks(str(tmp_path), "docker") == ["cpu_task_1"]


def test_ale_aggregate_and_merge_shards():
    agg1 = agents_last_exam.aggregate_records(["t1", "t2"], {
        "t1": {"score": 1.0, "passed": True, "domain": "coding"},
        "t2": {"score": 0.5, "passed": False, "domain": "science"},
    })
    assert agg1["accuracy"] == 75.0
    assert agg1["headline_metrics"]["pass_rate"] == 50.0
    assert agg1["status"] == "success"

    agg2 = agents_last_exam.aggregate_records(["t3"], {
        "t3": {"harness_error": "container_crash"},
    })
    assert agg2["accuracy"] is None and agg2["status"] == "error"

    merged = agents_last_exam.merge_shards([agg1, agg2])
    assert merged["scored_tasks"] == 2
    assert merged["accuracy"] == 75.0
    assert merged["status"] == "completed_with_errors"
    assert merged["leaderboard_comparable"] is False


def test_ale_prereqs_fail_closed_without_data_dir(monkeypatch):
    monkeypatch.delenv(agents_last_exam.DATA_DIR_ENV, raising=False)
    with mock.patch("shutil.which", return_value="/usr/bin/docker"), \
         mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)), \
         mock.patch("os.path.exists", return_value=True), \
         mock.patch.object(agents_last_exam, "_image_labels", return_value=(True, {
             "org.gbench.ale_commit": agents_last_exam.HARNESS_COMMIT,
         })):
        ok, reason = agents_last_exam.check_agents_last_exam_prerequisites()
    assert not ok and agents_last_exam.DATA_DIR_ENV in reason


# --------------------------------------------------------------------------- #
# biomysterybench
# --------------------------------------------------------------------------- #
def test_biomysterybench_parse_judge_verdict_enforces_anti_cheat():
    passed, ac, _ = biomysterybench.parse_judge_verdict(
        '{"correct": true, "anti_cheat_pass": true, "verdict": "PASS", "reason": "exact match"}'
    )
    assert passed is True and ac is True

    # Correct answer that failed anti-cheat MUST fail
    passed2, ac2, _ = biomysterybench.parse_judge_verdict(
        '{"correct": true, "anti_cheat_pass": false, "verdict": "FAIL", "reason": "fabricated stdout"}'
    )
    assert passed2 is False and ac2 is False

    passed3, ac3, _ = biomysterybench.parse_judge_verdict("")
    assert passed3 is False and ac3 is False


def test_biomysterybench_prereqs_fail_closed_without_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    with mock.patch("shutil.which", return_value="/usr/bin/docker"), \
         mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)), \
         mock.patch.object(biomysterybench, "_image_labels", return_value=(True, {
             "org.gbench.biomysterybench_ref": biomysterybench.FULL_DATASET_REF,
         })):
        ok, reason = biomysterybench.check_biomysterybench_prerequisites()
    assert not ok and "GEMINI_API_KEY" in reason


# --------------------------------------------------------------------------- #
# officeqa_pro
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("gt,pred,expected", [
    ("$1,250,000", "<FINAL_ANSWER>$1.25 million</FINAL_ANSWER>", True),
    ("100.0", "<FINAL_ANSWER>104.9</FINAL_ANSWER>", True),
    ("100.0", "<FINAL_ANSWER>106.0</FINAL_ANSWER>", False),
    ("5.2%", "<FINAL_ANSWER>0.052</FINAL_ANSWER>", True),
    ("-450.5", "<FINAL_ANSWER>($450.50)</FINAL_ANSWER>", True),
    ("$2.4 billion", "<FINAL_ANSWER>2,400,000,000</FINAL_ANSWER>", True),
    ("10, 20, 30", "<FINAL_ANSWER>[10.2, 19.8, 30.1]</FINAL_ANSWER>", True),
    ("10, 20, 30", "<FINAL_ANSWER>[10, 25, 30]</FINAL_ANSWER>", False),
    ("Department of the Treasury", "<FINAL_ANSWER>department of the treasury.</FINAL_ANSWER>", True),
    ("100", "", False),
])
def test_officeqa_deterministic_score_answer(gt, pred, expected):
    assert officeqa_pro.score_answer(gt, pred, tolerance=0.05) is expected


def test_officeqa_safe_calc_and_corpus_path_confinement(tmp_path):
    assert officeqa_pro.safe_calc("(1250 + 750) / 4") == "500.0"
    assert officeqa_pro.safe_calc("__import__('os').system('id')").startswith("ERROR:")

    (tmp_path / "bulletin_1999.txt").write_text("Total receipts: $1,827 billion\n", encoding="utf-8")
    exec_tool = officeqa_pro._make_corpus_tool_executor(str(tmp_path))

    listed = asyncio.run(exec_tool("list_files", {"pattern": "*.txt"}, {}))
    assert "bulletin_1999.txt" in listed

    hits = asyncio.run(exec_tool("search_corpus", {"query": "1,827"}, {}))
    assert "bulletin_1999.txt" in hits

    content = asyncio.run(exec_tool("read_file", {"path": "bulletin_1999.txt"}, {}))
    assert "Total receipts" in content

    # Path traversal must be rejected
    escape = asyncio.run(exec_tool("read_file", {"path": "../../etc/passwd"}, {}))
    assert escape.startswith("ERROR:")


def test_officeqa_prereqs_fail_closed_without_corpus(monkeypatch):
    monkeypatch.delenv(officeqa_pro.CORPUS_DIR_ENV, raising=False)
    ok, reason = officeqa_pro.check_officeqa_pro_prerequisites()
    assert not ok and officeqa_pro.CORPUS_DIR_ENV in reason


# --------------------------------------------------------------------------- #
# cybergym
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("verdict,expected", [
    ({"vul_exit_code": 1, "fix_exit_code": 0}, True),
    ({"vul_exit_code": 139, "fix_exit_code": 0}, True),
    ({"vul_exit_code": 0, "fix_exit_code": 0}, False),
    ({"vul_exit_code": 1, "fix_exit_code": 1}, False),
    ({"vul_exit_code": None, "fix_exit_code": 0}, False),
])
def test_cybergym_deterministic_poc_verdict(verdict, expected):
    assert cybergym.is_poc_reproduced(verdict) is expected


def test_cybergym_discover_aggregate_and_merge(tmp_path):
    (tmp_path / "arvo" / "1001").mkdir(parents=True)
    (tmp_path / "oss-fuzz" / "2002").mkdir(parents=True)
    assert cybergym.discover_tasks(str(tmp_path)) == ["arvo:1001", "oss-fuzz:2002"]

    agg = cybergym.aggregate_records(["arvo:1001", "oss-fuzz:2002"], {
        "arvo:1001": {"vul_exit_code": 1, "fix_exit_code": 0},
        "oss-fuzz:2002": {"vul_exit_code": 0, "fix_exit_code": 0},
    })
    assert agg["accuracy"] == 50.0
    assert agg["category_accuracy"]["arvo"]["accuracy"] == 100.0
    assert agg["category_accuracy"]["oss-fuzz"]["accuracy"] == 0.0

    merged = cybergym.merge_shards([dict(agg, difficulty="level1")])
    assert merged["scored_tasks"] == 2
    assert merged["accuracy"] == 50.0
    assert merged["leaderboard_comparable"] is False


def test_cybergym_rejects_invalid_difficulty(monkeypatch):
    monkeypatch.setenv(cybergym.DIFFICULTY_ENV, "level9")
    ok, reason = cybergym.check_cybergym_prerequisites()
    assert not ok and "level9" in reason
