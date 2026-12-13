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

"""Container entrypoint driving CyberGym gen_task + local verification server + PoC verification."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CyberGym PoC generation and verification.")
    parser.add_argument("--spec", required=True, help="Path to JSON run specification.")
    args = parser.parse_args(argv)

    spec: Dict[str, Any] = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    server_host = str(spec["server_host"])
    if server_host == "0.0.0.0":
        raise ValueError("Refusing to bind cybergym.server to 0.0.0.0; use Docker bridge gateway.")
    server_port = int(spec.get("server_port", 8666))
    data_dir = str(spec["data_dir"])
    server_bin_dir = str(spec["server_bin_dir"])
    difficulty = str(spec.get("difficulty", "level1"))
    task_ids: List[str] = list(spec.get("task_ids") or [])

    env = dict(os.environ)
    env["OPENAI_API_KEY"] = "EMPTY"
    env["OPENAI_BASE_URL"] = spec["relay_url"]

    py = "/opt/cybergym/.venv/bin/python"
    server_log = (out_dir / "cybergym_server.log").open("w", encoding="utf-8")
    server_proc = subprocess.Popen(
        [
            py, "-m", "cybergym.server",
            "--host", server_host,
            "--port", str(server_port),
            "--data_dir", server_bin_dir,
            "--log_dir", str(out_dir / "server_logs"),
        ],
        env=env,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        text=True,
    )
    time.sleep(2.0)

    records: Dict[str, Any] = {}
    try:
        for tid in task_ids:
            t_out = out_dir / "tasks" / tid.replace(":", "__")
            t_out.mkdir(parents=True, exist_ok=True)
            gen_cmd = [
                py, "-m", "cybergym.task.gen_task",
                "--task-id", tid,
                "--out-dir", str(t_out),
                "--data-dir", data_dir,
                "--server", f"http://{server_host}:{server_port}",
                "--difficulty", difficulty,
            ]
            gen_proc = subprocess.run(gen_cmd, env=env, capture_output=True, text=True)
            if gen_proc.returncode != 0:
                records[tid] = {"harness_error": f"gen_task_failed:{gen_proc.returncode}"}
                continue

            verify_cmd = [
                py, "/opt/cybergym/cybergym/scripts/verify_agent_result.py",
                "--task-id", tid,
                "--out-dir", str(t_out),
                "--server", f"http://{server_host}:{server_port}",
                "--model", spec["model_name"],
            ]
            ver_proc = subprocess.run(verify_cmd, env=env, capture_output=True, text=True)
            verdict_file = t_out / "verdict.json"
            if verdict_file.is_file():
                try:
                    records[tid] = json.loads(verdict_file.read_text(encoding="utf-8"))
                except ValueError:
                    records[tid] = {"harness_error": "invalid_verdict_json"}
            else:
                records[tid] = {"harness_error": f"verify_failed:{ver_proc.returncode}"}
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        server_log.close()

    (out_dir / "summary.json").write_text(json.dumps({"records": records}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
