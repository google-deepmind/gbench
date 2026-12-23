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

"""Measure local gbench-mcp startup and results read latency."""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List

from gbench.mcp_server.results import Results


def _measure(operation: Callable[[], object]) -> Dict[str, float]:
    for _ in range(3):
        operation()
    samples: List[float] = []
    for _ in range(20):
        start = time.perf_counter()
        operation()
        samples.append((time.perf_counter() - start) * 1000)
    ordered = sorted(samples)
    return {
        "median_ms": round(statistics.median(samples), 3),
        "p95_ms": round(ordered[18], 3),
    }


def main() -> None:
    output: Dict[int, Dict[str, Dict[str, float]]] = {}
    for count in (10, 100, 1000):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for idx in range(count):
                run_id = f"run-{idx:04}"
                run = root / run_id
                run.mkdir()
                (run / "metadata.json").write_text(
                    json.dumps({"timestamp": run_id, "models": ["m"]}),
                    encoding="utf-8",
                )
                (run / "summary.json").write_text(
                    json.dumps(
                        {
                            "models": [
                                {
                                    "benchmark_type": "eval",
                                    "eval_name": "suite",
                                    "model_name": "m",
                                    "accuracy": 0.5,
                                    "status": "success",
                                    "scaffold_id": "s1",
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
            run_ids = [f"run-{count - 1:04}", f"run-{count - 2:04}"]
            results = Results(root)
            output[count] = {
                "results_init": _measure(lambda: Results(root)),
                "listing": _measure(lambda: Results(root).list_runs()),
                "summary": _measure(
                    lambda: Results(root).get_run_summary(run_ids[0])
                ),
                "comparison": _measure(
                    lambda: results.compare_runs(run_ids)
                ),
            }
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
