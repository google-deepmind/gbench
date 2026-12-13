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

"""Container entrypoint driving `ale_run` (rdi-berkeley/agents-last-exam) inside gbench-agents-last-exam."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Agent's Last Exam via ale_run.")
    parser.add_argument("--spec", required=True, help="Path to JSON run specification.")
    args = parser.parse_args(argv)

    spec: Dict[str, Any] = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = out_dir / "ale_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["OPENAI_API_KEY"] = "EMPTY"
    env["OPENAI_BASE_URL"] = spec["relay_url"]
    env["ALE_DATA_DIR"] = spec["data_dir"]

    cmd = [
        "/opt/ale/.venv/bin/ale_run",
        "--agent", str(spec.get("agent", "terminus_2")),
        "--model", f"openai/{spec['model_name']}",
        "--data-dir", spec["data_dir"],
        "--output-dir", str(results_dir),
        "--workers", str(max(1, int(spec.get("workers", 1)))),
    ]
    task_ids = list(spec.get("task_ids") or [])
    if task_ids:
        tasks_file = out_dir / "selected_tasks.txt"
        tasks_file.write_text("\n".join(task_ids) + "\n", encoding="utf-8")
        cmd.extend(["--tasks-file", str(tasks_file)])

    log_path = out_dir / "ale_run.log"
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)

    records: Dict[str, Any] = {}
    for res_file in sorted(results_dir.rglob("result.json")):
        try:
            payload = json.loads(res_file.read_text(encoding="utf-8"))
        except ValueError:
            continue
        tid = payload.get("task_id") or res_file.parent.name
        records[str(tid)] = payload

    summary = {
        "returncode": proc.returncode,
        "results_dir": str(results_dir),
        "records": records,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
