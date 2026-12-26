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
"""Shared pytest fixtures for `tests/tui`."""

from __future__ import annotations

import pytest


@pytest.fixture()
def fake_catalog():
    return {
        "pillars": [
            {
                "id": "pillar_1",
                "title": "1. MATHEMATICS & PROOFS",
                "label": "MATHEMATICS & PROOFS",
                "suites": ["gsm8k", "aime"],
            }
        ],
        "suites": [
            {
                "name": "gsm8k",
                "pillar": "MATHEMATICS & PROOFS",
                "named_only": False,
                "tool_calling": False,
                "requires_image": False,
                "sandboxed": False,
                "per_task_network": False,
                "categories": [],
                "license_id": "mit",
                "license_tier": "permissive",
                "gated": False,
            },
            {
                "name": "aime",
                "pillar": "MATHEMATICS & PROOFS",
                "named_only": False,
                "tool_calling": False,
                "requires_image": True,
                "sandboxed": True,
                "per_task_network": False,
                "categories": [],
                "license_id": "apache-2.0",
                "license_tier": "permissive",
                "gated": False,
            },
        ],
        "total_suites_count": 2,
        "pt_suites": ["gsm8k"],
        "safety_suites": [],
        "audio_suites": ["aime"],
        "golden_tasks": [{"id": "t1", "title": "Task 1"}],
        "campaigns": {},
        "presets": ["quick", "default"],
        "datasets": ["random", "custom", "hf"],
    }


@pytest.fixture()
def fake_hardware():
    return {
        "gpus": 1,
        "gpu_model": "NVIDIA H100",
        "cpu_cores": 16,
        "ram_total_gb": 128.0,
        "docker": True,
    }
