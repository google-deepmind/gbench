#!/usr/bin/env python3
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

"""Container entrypoint driving mini-swe-agent + `programbench eval` inside gbench-programbench."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


def _run_cmd(cmd: List[str], env: Dict[str, str], log_path: Path) -> int:
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
    return proc.returncode


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ProgramBench rollouts and evaluation.")
    parser.add_argument("--spec", required=True, help="Path to JSON run specification.")
    args = parser.parse_args(argv)

    spec_path = Path(args.spec)
    spec: Dict[str, Any] = json.loads(spec_path.read_text(encoding="utf-8"))
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    rollout_dir = out_dir / "rollouts"
    eval_dir = out_dir / "eval"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    instance_ids: List[str] = list(spec.get("instance_ids") or [])
    model_name: str = spec["model_name"]
    relay_url: str = spec["relay_url"]
    workers: int = max(1, int(spec.get("workers", 1)))
    step_limit: int = int(spec.get("step_limit", 250))
    cost_limit: float = float(spec.get("cost_limit", 0.0))
    tests_dataset: str = spec.get("tests_dataset", "programbench/ProgramBench-Tests")
    tests_ref: str = spec.get("tests_ref", "")
    eval_timeout: int = int(spec.get("eval_timeout", 1800))

    env = dict(os.environ)
    env["OPENAI_API_KEY"] = "EMPTY"
    env["OPENAI_BASE_URL"] = relay_url
    env["MSWEA_SILENT_STARTUP"] = "1"
    env["MSWEA_DOCKER_NETWORK"] = str(spec.get("task_network", "none"))

    filter_regex = "^(" + "|".join(instance_ids) + ")$" if instance_ids else ""
    agent_cmd = [
        "/opt/programbench/.venv/bin/mini-extra",
        "programbench",
        "--model", f"openai/{model_name}",
        "--workers", str(workers),
        "--output", str(rollout_dir),
        "--step-limit", str(step_limit),
        "--cost-limit", str(cost_limit),
    ]
    if filter_regex:
        agent_cmd.extend(["--filter", filter_regex])

    agent_rc = _run_cmd(agent_cmd, env, out_dir / "agent.log")

    preds_path = rollout_dir / "preds.json"
    eval_cmd = [
        "/opt/programbench/.venv/bin/programbench",
        "eval",
        "--predictions", str(preds_path),
        "--output-dir", str(eval_dir),
        "--dataset", tests_dataset,
        "--workers", str(workers),
        "--timeout", str(eval_timeout),
    ]
    if tests_ref:
        eval_cmd.extend(["--revision", tests_ref])

    eval_rc = _run_cmd(eval_cmd, env, out_dir / "eval.log") if preds_path.exists() else 1

    records: Dict[str, Any] = {}
    for eval_file in sorted(eval_dir.glob("*.eval.json")):
        try:
            data = json.loads(eval_file.read_text(encoding="utf-8"))
        except ValueError:
            continue
        inst_id = data.get("instance_id") or eval_file.name.removesuffix(".eval.json")
        records[str(inst_id)] = data

    summary = {
        "agent_returncode": agent_rc,
        "eval_returncode": eval_rc,
        "predictions_file": str(preds_path) if preds_path.exists() else None,
        "eval_dir": str(eval_dir),
        "records": records,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if (agent_rc == 0 and eval_rc == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
