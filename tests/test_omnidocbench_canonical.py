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

"""Canonical OmniDocBench: gbench generates markdown; scoring is delegated to OmniDocBench's own
evaluator image (per-modality CDM/TEDS/edit-distance composite)."""
import json
import types
import warnings

warnings.filterwarnings("ignore")

import pytest
import gbench.runners.eval_suites.omnidocbench as O


def test_omnidocbench_hard_errors_without_docker(monkeypatch):
    monkeypatch.setattr(O.shutil, "which", lambda _x: None)
    with pytest.raises(RuntimeError, match="docs/evals/omnidocbench.md"):
        O._check_prereqs(O._SCORER_IMAGE_DEFAULT)


def test_omnidocbench_hard_errors_without_image(monkeypatch):
    monkeypatch.setattr(O.shutil, "which", lambda _x: "/usr/bin/docker")

    def fake_run(cmd, **_kw):
        rc = 0 if cmd[:2] == ["docker", "info"] else 1     # daemon ok, image inspect fails
        return types.SimpleNamespace(returncode=rc, stdout=b"", stderr=b"")

    monkeypatch.setattr(O.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="not found"):
        O._check_prereqs(O._SCORER_IMAGE_DEFAULT)


def test_build_command_mounts_gt_preds_out_and_runs_the_evaluator():
    cmd = O._build_command("img", "/w/gt.json", "/w/predictions", "/w/result", 4)
    joined = " ".join(cmd)
    assert cmd[0] == "docker" and "--rm" in cmd
    assert "/w/gt.json:/workspace/gt/gt.json:ro" in joined
    assert "/w/predictions:/workspace/data_md/predictions:ro" in joined
    assert "/w/result:/workspace/result" in joined
    assert "pdf_validation.py --config configs/gbench_end2end.yaml" in joined
    # the canonical per-modality metric set is requested
    assert "CDM" in joined and "TEDS" in joined and "Edit_dist" in joined
    assert "match_method: quick_match" in joined


def test_parse_summary_reads_the_composite(tmp_path):
    out = tmp_path
    (out / "predictions_quick_match_run_summary.json").write_text(json.dumps({
        "notebook_metric_summary": {
            "overall_notebook": 42.5,
            "metrics": {
                "text_block_Edit_dist": {"raw": 0.30, "notebook_value": 0.30},
                "display_formula_CDM": {"raw": 0.55, "notebook_value": 55.0},
                "table_TEDS": {"raw": 0.62, "notebook_value": 62.0},
                "reading_order_Edit_dist": {"raw": 0.12, "notebook_value": 0.12},
            }}}))
    s = O._parse_summary(str(out))
    assert s["overall_notebook"] == 42.5
    assert O._nb_value(s["metrics"], "display_formula_CDM") == 55.0
    assert O._nb_value(s["metrics"], "table_TEDS") == 62.0
    assert O._raw_value(s["metrics"], "text_block_Edit_dist") == 0.30


def test_gold_carries_page_name_for_prediction_filenames():
    """Each sample's gold must carry the image basename so the runner names the .md the evaluator
    matches (GT image_path `x.jpg` -> prediction `x.md`)."""
    import inspect
    src = inspect.getsource(O._load_omnidocbench_samples)
    assert '"page_name"' in src


def test_run_omnidocbench_delegates_and_reports_composite(monkeypatch, tmp_path):
    """End-to-end shape with docker + generation mocked: composite becomes the headline accuracy,
    per-modality values are surfaced, and a --eval-limit run is not leaderboard-comparable."""
    monkeypatch.setattr(O, "_check_prereqs", lambda image: None)
    monkeypatch.setattr(O, "hf_hub_download", lambda **k: str(_write_gt(tmp_path)))
    monkeypatch.setattr(O, "_load_omnidocbench_samples", lambda limit=None: [("m", "g", {})])

    def fake_run_eval_suite(**kw):
        return {"eval_name": "omnidocbench", "accuracy": 0.0, "sample_traces": [
            {"response_text": "# hello", "gold_answer": json.dumps({"page_name": "p1.jpg"})}]}
    monkeypatch.setattr(O, "run_eval_suite", fake_run_eval_suite)

    def fake_docker(cmd, **kw):
        # find the mounted result dir and drop a summary there (simulate the evaluator)
        out = [c.split(":")[0] for c in cmd if isinstance(c, str) and c.endswith(":/workspace/result")][0]
        with open(f"{out}/predictions_quick_match_run_summary.json", "w") as f:
            json.dump({"notebook_metric_summary": {"overall_notebook": 50.0, "metrics": {
                "text_block_Edit_dist": {"raw": 0.2, "notebook_value": 0.2},
                "display_formula_CDM": {"raw": 0.5, "notebook_value": 50.0},
                "table_TEDS": {"raw": 0.6, "notebook_value": 60.0}}}}, f)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(O.subprocess, "run", fake_docker)

    r = O.run_omnidocbench("m", "http://x", limit=1)
    assert r["accuracy"] == 50.0 and r["omnidocbench_overall"] == 50.0
    assert r["formula_cdm"] == 50.0 and r["table_teds"] == 60.0
    assert r["pages_scored"] == 1
    assert r["leaderboard_comparable"] is False           # --eval-limit subset


def _write_gt(tmp_path):
    p = tmp_path / "OmniDocBench.json"
    p.write_text(json.dumps([{"page_info": {"image_path": "images/p1.jpg"}, "layout_dets": []}]))
    return p


def test_build_command_sets_container_limits_name_and_safe_join_guard(tmp_path):
    import os
    import subprocess
    import sys

    cmd = O._build_command("img", "/w/gt.json", "/w/predictions", "/w/result", 4,
                           container_name="gbench-omnidocbench-test1")
    image_at = cmd.index("img")
    head = cmd[:image_at]
    assert head[:3] == ["docker", "run", "--rm"]
    assert head[head.index("--name") + 1] == "gbench-omnidocbench-test1"
    assert "--init" in head
    assert head[head.index("--ulimit") + 1] == "nofile=65536:65536"
    assert head[head.index("--shm-size") + 1] == "2g"
    assert head[head.index("--network") + 1] == "none"

    # Default generated container name follows pool.py's gbench-omnidocbench-* attribution prefix.
    cmd_default = O._build_command("img", "/w/gt.json", "/w/predictions", "/w/result", 4)
    assert cmd_default[cmd_default.index("--name") + 1].startswith("gbench-omnidocbench-")

    # Verify the injected sitecustomize guard makes unstarted join() a no-op while preserving
    # normal join() on started processes.
    inner = cmd[-1]
    assert "/tmp/gbench_site/sitecustomize.py" in inner and "PYTHONPATH" in inner
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(O._SAFE_JOIN_SITECUSTOMIZE, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(site_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import multiprocessing\n"
        "p = multiprocessing.Process(target=int)\n"
        "p.join(timeout=1)\n"
        "assert not p.is_alive()\n"
        "p2 = multiprocessing.Process(target=int)\n"
        "p2.start()\n"
        "p2.join(timeout=5)\n"
        "assert p2.exitcode == 0\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                          timeout=30)
    assert proc.returncode == 0, proc.stderr


def test_default_workers_respects_upstream_13_worker_ceiling():
    assert O._default_workers(96) == 13
    assert O._default_workers(48) == 13
    assert O._default_workers(39) == 13
    assert O._default_workers(24) == 8
    assert O._default_workers(8) == 2
    assert O._default_workers(2) == 1


def test_score_pages_failure_includes_both_stderr_and_stdout_tails(monkeypatch, tmp_path):
    def fake_docker(cmd, **kw):
        return types.SimpleNamespace(
            returncode=1,
            stderr="Matching pages: 38%|####| 625/1651",
            stdout="Traceback: AssertionError: root cause on stdout",
        )
    monkeypatch.setattr(O.subprocess, "run", fake_docker)
    result = {"sample_traces": [
        {"response_text": "# hello", "gold_answer": json.dumps({"page_name": "p1.jpg"})}]}
    anno = {"p1.jpg": {"page_info": {"image_path": "images/p1.jpg"}, "layout_dets": []}}
    with pytest.raises(RuntimeError) as ei:
        O._score_pages_in(result, str(tmp_path), image="img", anno_by_name=anno, limit=1,
                          enable_thinking=False)
    msg = str(ei.value)
    assert "exit 1" in msg
    assert "625/1651" in msg
    assert "root cause on stdout" in msg
