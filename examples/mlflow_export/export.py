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

"""Export completed gBench serving configurations to MLflow Tracking."""

import math
import re
from typing import Any

from gbench.mcp_server.metrics import record_metrics

Record = dict[str, Any]


def eligible(record: Record) -> bool:
    """A failed request count is distinct from a failed configuration."""
    return (
        record.get("benchmark_type") in ("serving", "serving_multimodal")
        and record.get("status", "completed")
        in ("completed", "completed_with_errors", "success", "ok")
        and record.get("failed") is not True
        and record.get("completed_requests", record.get("completed")) != 0
    )


def label(value: Any) -> bool:
    """Accept short identifiers, excluding paths, URLs and free text."""
    return (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,249}", value)
        is not None
        and not value.lower().startswith(("sk-", "hf_", "ghp_", "aiza"))
        and not re.fullmatch(r"\d+(?:\.\d+){3}", value)
    )


def parameters(record: Record) -> Record:
    params = {
        key: record[key]
        for key in ("model", "format", "benchmark_type", "campaign")
        if label(record.get(key))
    }
    for key in ("batch_size", "input_length", "output_length"):
        if type(record.get(key)) is int:
            params[key] = record[key]

    server = record.get("server")
    if isinstance(server, dict):
        gpus = server.get("gpus")
        if isinstance(gpus, list) and gpus:
            params["gpu_count"] = len(gpus)
        for key in ("tensor_parallel_size", "data_parallel_size"):
            if type(server.get(key)) is int:
                params[key] = server[key]
        accelerator = server.get("accelerator")
        if isinstance(accelerator, dict):
            if label(accelerator.get("accelerator_type")):
                params["accelerator_type"] = accelerator["accelerator_type"]
            if type(accelerator.get("chips")) is int:
                params["chips"] = accelerator["chips"]
    return params


def tags(record: Record) -> dict[str, str]:
    return {
        key: record[key]
        for key in ("scaffold_id", "subject_id", "methodology_version")
        if label(record.get(key))
    }


def metrics(record: Record) -> dict[str, float]:
    """Keep the MCP field names and units, including mean-only fallbacks."""
    values = {
        item["name"]: item["value"]
        for item in record_metrics(record)
        if type(item["value"]) in (int, float) and math.isfinite(item["value"])
    }
    for key in ("completed", "failed"):
        name = f"{key}_requests"
        count = record.get(name, record.get(key))
        if type(count) is int and count >= 0:
            values[name] = count
    return values
