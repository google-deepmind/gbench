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
"""Headless Textual pilot tests for the canonical New Run builder."""

from __future__ import annotations

import pytest

pytest.importorskip("textual")

from textual.containers import Horizontal  # noqa: E402
from textual.widgets import (  # noqa: E402
    Button,
    Input,
    Select,
    SelectionList,
    Static,
    Switch,
)

from gbench.tui.app import GbenchTuiApp  # noqa: E402
from gbench.tui.views.run_builder import RunBuilderPane  # noqa: E402


@pytest.mark.asyncio
async def test_run_builder_suite_picker_live_cli_and_validation(
    tmp_path, fake_catalog, fake_hardware
):
    app = GbenchTuiApp(
        results_dir=tmp_path / "results",
        config_dir=tmp_path / "cfg",
        catalog=fake_catalog,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(134, 42)) as pilot:
        await pilot.press("2")
        await pilot.pause()

        pane = app.query_one("#run-builder-pane", RunBuilderPane)
        slist = app.query_one("#rb-suite-list", SelectionList)
        assert slist.option_count == 2
        assert pane.selected_evals() == ["gsm8k"]

        # Toggle second suite via the interactive SelectionList
        slist.select("aime")
        await pilot.pause()
        assert pane.selected_evals() == ["gsm8k", "aime"]

        # Filter picker without losing selected suites
        app.query_one("#rb-suite-filter", Input).value = "gsm"
        await pilot.pause()
        assert slist.option_count == 1
        assert pane.selected_evals() == ["gsm8k", "aime"]

        # Filtering by pillar makes the All button select all visible suites
        app.query_one("#rb-suite-filter", Input).value = ""
        pane.set_selected_evals([])
        app.query_one("#rb-suite-pillar", Select).value = (
            "MATHEMATICS & PROOFS"
        )
        await pilot.pause()
        app.query_one("#btn-rb-meta-all").press()
        await pilot.pause()
        assert set(pane.selected_evals()) == {"gsm8k", "aime"}
        # Clicking again toggles them off
        app.query_one("#btn-rb-meta-all").press()
        await pilot.pause()
        assert pane.selected_evals() == []
        # Clicking meta-target `audio` checks its member suites visually
        app.query_one("#rb-suite-pillar", Select).value = "__all__"
        pane.set_selected_evals([])
        await pilot.pause()
        app.query_one("#btn-rb-meta-audio").press()
        await pilot.pause()
        assert pane.selected_evals() == ["audio"]
        assert "aime" in slist.selected
        # Unchecking a member expands cleanly
        slist.deselect("aime")
        await pilot.pause()
        assert pane.selected_evals() == []
        # Restore both for the CLI preview assertions below
        pane.set_selected_evals(["gsm8k", "aime"])
        await pilot.pause()

        # Fill canonical fields (remote endpoint requires tokenizer)
        app.query_one("#rb-models", Input).value = "google/gemma-3-27b-it"
        app.query_one("#rb-endpoint", Input).value = "http://127.0.0.1:8000/v1"
        app.query_one("#rb-limit", Input).value = "10"
        await pilot.pause()

        spec, errors = pane.build_spec()
        assert spec is None
        assert any("tokenizer" in err for err in errors)

        app.query_one("#rb-tokenizer", Input).value = "google/gemma-3-27b-it"
        await pilot.pause()

        spec, errors = pane.build_spec()
        assert spec is not None
        assert errors == []

        preview = str(app.query_one("#rb-cli-preview", Static).render())
        assert "gbench" in preview
        assert "--evals" in preview
        assert "gsm8k" in preview
        assert "aime" in preview
        assert "--eval-limit=10" in preview
        assert "--remote-endpoint" in preview

        copied: list[str] = []
        app.copy_to_clipboard = copied.append  # type: ignore[method-assign]
        app.query_one("#btn-rb-copy").press()
        await pilot.pause()
        assert len(copied) == 1
        assert copied[0].startswith("gbench ")
        assert "--eval-limit=10" in copied[0]


@pytest.mark.asyncio
async def test_picking_suite_from_explorer_populates_run_builder(
    tmp_path, fake_catalog, fake_hardware
):
    app = GbenchTuiApp(
        results_dir=tmp_path / "results",
        config_dir=tmp_path / "cfg",
        catalog=fake_catalog,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(134, 42)) as pilot:
        pane = app.query_one("#run-builder-pane", RunBuilderPane)
        pane.set_selected_evals([])
        await pilot.press("5")
        await pilot.pause()
        await pilot.click("#btn-use-suite")
        await pilot.pause(0.3)

        assert "gsm8k" in pane.selected_evals()


@pytest.mark.asyncio
async def test_run_builder_performance_and_specdec_modes(
    tmp_path, fake_catalog, fake_hardware
):
    app = GbenchTuiApp(
        results_dir=tmp_path / "results",
        config_dir=tmp_path / "cfg",
        catalog=fake_catalog,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(134, 42)) as pilot:
        await pilot.press("2")
        await pilot.pause()
        app.query_one("#rb-models", Input).value = "LiquidAI/LFM3-1.7B"
        app.query_one("#rb-endpoint", Input).value = "http://127.0.0.1:8082/v1"
        app.query_one("#rb-tokenizer", Input).value = "LiquidAI/LFM3-1.7B"

        pane = app.query_one("#run-builder-pane", RunBuilderPane)
        app.query_one("#rb-mode", Select).value = "performance"
        await pilot.pause()
        spec, errors = pane.build_spec()
        assert spec is not None and errors == []
        preview = str(app.query_one("#rb-cli-preview", Static).render())
        assert "--serving-only" in preview
        assert "--dataset=random" in preview

        app.query_one("#rb-mode", Select).value = "specdec"
        await pilot.pause()
        spec, errors = pane.build_spec()
        assert any("draft-model" in err for err in errors)

        app.query_one("#rb-draft-model", Input).value = (
            "LiquidAI/LFM3-1.7B-DFlash2"
        )
        await pilot.pause()
        spec, errors = pane.build_spec()
        assert spec is not None and errors == []
        preview = str(app.query_one("#rb-cli-preview", Static).render())
        assert "--specdec-algorithm=dflash" in preview
        assert "--draft-model=LiquidAI/LFM3-1.7B-DFlash2" in preview


@pytest.mark.asyncio
async def test_run_builder_all_local_and_remote_modes_matrix(
    tmp_path, fake_catalog, fake_hardware
):
    app = GbenchTuiApp(
        results_dir=tmp_path / "results",
        config_dir=tmp_path / "cfg",
        catalog=fake_catalog,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(134, 42)) as pilot:
        await pilot.press("2")
        await pilot.pause()
        pane = app.query_one("#run-builder-pane", RunBuilderPane)

        # --- LOCAL RUNS (no Remote URL) ---
        app.query_one("#rb-models", Input).value = "google/gemma-3-27b-it"
        app.query_one("#rb-num-gpus", Input).value = "2"
        app.query_one("#rb-tp", Input).value = "2"
        await pilot.pause()

        # 1. Local evals (standard)
        spec, errors = pane.build_spec()
        assert spec is not None and errors == []
        preview = str(app.query_one("#rb-cli-preview", Static).render())
        assert "--num-gpus=2" in preview

        # 2. Local evals + thinking requires reasoning_parser
        app.query_one("#rb-thinking", Switch).value = True
        await pilot.pause()
        _, errors = pane.build_spec()
        assert any("reasoning-parser" in e for e in errors)
        app.query_one("#rb-reasoning-parser", Input).value = "none"
        await pilot.pause()
        spec, errors = pane.build_spec()
        assert spec is not None and errors == []

        # 3. Local golden requires tool_call_parser
        app.query_one("#rb-thinking", Switch).value = False
        app.query_one("#rb-mode", Select).value = "golden"
        await pilot.pause()
        _, errors = pane.build_spec()
        assert any("tool-call-parser" in e for e in errors)
        app.query_one("#rb-tool-parser", Input).value = "hermes"
        await pilot.pause()
        spec, errors = pane.build_spec()
        assert spec is not None and errors == []

        # 4. Local quality
        app.query_one("#rb-mode", Select).value = "quality"
        await pilot.pause()
        spec, errors = pane.build_spec()
        assert spec is not None and errors == []

        # 5. Local performance
        app.query_one("#rb-mode", Select).value = "performance"
        await pilot.pause()
        spec, errors = pane.build_spec()
        assert spec is not None and errors == []

        # 6. Local specdec
        app.query_one("#rb-mode", Select).value = "specdec"
        app.query_one("#rb-draft-model", Input).value = (
            "LiquidAI/LFM3-1.7B-DFlash2"
        )
        await pilot.pause()
        spec, errors = pane.build_spec()
        assert spec is not None and errors == []

        # --- REMOTE RUNS: switching to remote hides & omits local-only ---
        app.query_one("#rb-endpoint", Input).value = "http://127.0.0.1:8082/v1"
        app.query_one("#rb-tokenizer", Input).value = "LiquidAI/LFM3-1.7B"
        for mode in ("evals", "golden", "performance", "quality", "specdec"):
            app.query_one("#rb-mode", Select).value = mode
            await pilot.pause()
            spec, errors = pane.build_spec()
            assert spec is not None and errors == [], (mode, errors)
            assert spec.tool_call_parser is None
            assert spec.reasoning_parser is None
            assert spec.num_gpus is None


@pytest.mark.asyncio
async def test_run_builder_preflight_guidance_and_build_button(
    monkeypatch: pytest.MonkeyPatch,
    fake_catalog: dict,
    fake_hardware: dict,
    tmp_path,
) -> None:
    """Preflight renders guidance and can execute canonical docker builds."""
    import gbench.tui.views.probe_panel as probe_mod

    # Create dummy Dockerfiles under a temp repo root
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "bigcodebench.Dockerfile").write_text(
        "FROM scratch"
    )
    monkeypatch.setattr(probe_mod, "default_repo_root", lambda: tmp_path)

    # Add a docker suite to the sample catalog
    cat = dict(fake_catalog)
    cat["suites"] = [
        *fake_catalog["suites"],
        {
            "name": "bigcodebench",
            "pillar": "CODING & ALGORITHMIC DESIGN",
            "requires_image": True,
            "requires_sandbox": True,
        },
    ]

    preflight_calls = 0

    async def fake_preflight(_spec, results_dir_override=None):
        nonlocal preflight_calls
        preflight_calls += 1
        if preflight_calls == 1:
            return {
                "ok": False,
                "exit_code": 2,
                "output": (
                    "PREFLIGHT: 2 PASS, 1 FAIL "
                    "(1 suites, 2 global checks, 0 s)\n"
                    "  disk free     PASS  302 GB free\n"
                    "  bigcodebench  FAIL  Build LOCALLY: "
                    "docker build -t gbench-bigcodebench:09dd993f "
                    "-f docker/bigcodebench.Dockerfile docker\n"
                ),
            }
        return {
            "ok": True,
            "exit_code": 0,
            "output": (
                "PREFLIGHT: 3 PASS, 0 FAIL "
                "(1 suites, 2 global checks, 0 s)\n"
                "  disk free     PASS  302 GB free\n"
                "  bigcodebench  PASS\n"
            ),
        }

    built_argvs: list[tuple[str, ...]] = []

    class _FakeStream:
        def __init__(self, lines: list[bytes]) -> None:
            self._lines = list(lines)

        async def readline(self) -> bytes:
            return self._lines.pop(0) if self._lines else b""

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = _FakeStream(
                [b"Step 1/1 : FROM scratch\n", b"Successfully tagged\n"]
            )
            self.returncode: int | None = None

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    async def fake_exec(*argv, **_kwargs):
        built_argvs.append(tuple(argv))
        return _FakeProc()

    monkeypatch.setattr(probe_mod, "run_preflight", fake_preflight)
    monkeypatch.setattr(probe_mod.asyncio, "create_subprocess_exec", fake_exec)

    app = GbenchTuiApp(
        results_dir=tmp_path / "results",
        config_dir=tmp_path / "cfg",
        catalog=cat,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(150, 44)) as pilot:
        await pilot.press("2")
        await pilot.pause()

        pane = app.query_one("#run-builder-pane", RunBuilderPane)
        pane.set_selected_evals(["bigcodebench"])
        app.query_one("#rb-models", Input).value = "unsloth/Qwen4-35B"
        app.query_one("#rb-endpoint", Input).value = "http://127.0.0.1:8000/v1"
        app.query_one("#rb-tokenizer", Input).value = "Qwen/Qwen4-35B-A3B"
        await pilot.pause()

        summary_txt = str(
            app.query_one("#rb-selected-summary", Static).render()
        )
        assert "[docker]" in summary_txt

        # Trigger Preflight
        app.query_one("#btn-rb-preflight", Button).press()
        await pilot.pause(0.2)

        actions_bar = app.query_one("#rb-probe-actions", Horizontal)
        assert actions_bar.display is True
        build_btn = app.query_one("#btn-rb-build-images", Button)
        assert build_btn.display is True
        assert "Build Missing Image (1)" in str(build_btn.label)

        probe_txt = str(app.query_one("#rb-probe-output", Static).render())
        assert "gbench-bigcodebench:09dd993f" in probe_txt
        assert "never auto-pulls" in probe_txt

        # Click Build Missing Image -> runs docker build & re-runs preflight
        build_btn.press()
        await pilot.pause(0.3)

        assert built_argvs == [
            (
                "docker",
                "build",
                "-t",
                "gbench-bigcodebench:09dd993f",
                "-f",
                "docker/bigcodebench.Dockerfile",
                "docker",
            )
        ]
        assert preflight_calls == 2
        assert actions_bar.display is False
        probe_after = str(app.query_one("#rb-probe-output", Static).render())
        assert "All preflight checks passed" in probe_after

        # Saved Endpoint selector (with tokenizer) & load_from_spec
        from gbench.tui.data import EndpointEntry

        pane.set_endpoints(
            [
                EndpointEntry(
                    name="local-qwen",
                    url="http://127.0.0.1:8088/v1",
                    default_model="Qwen/Qwen4-35B",
                    default_tokenizer="Qwen/Qwen4-35B-A3B",
                )
            ]
        )
        app.query_one("#rb-saved-endpoint", Select).value = "local-qwen"
        await pilot.pause()
        assert app.query_one("#rb-endpoint", Input).value == (
            "http://127.0.0.1:8088/v1"
        )
        assert app.query_one("#rb-models", Input).value == "Qwen/Qwen4-35B"
        assert app.query_one("#rb-tokenizer", Input).value == (
            "Qwen/Qwen4-35B-A3B"
        )

        # Save named Config + Save Endpoint quick buttons
        app.save_run_config("my-qwen", pane.export_form_state())
        await pilot.pause()
        assert app.query_one("#rb-saved-config", Select).value == "my-qwen"
        assert app.query_one("#btn-rb-del-config", Button).disabled is False

        app.save_endpoint_quick(
            EndpointEntry(
                name="quick-ep",
                url="http://127.0.0.1:8090/v1",
                default_model="m1",
                default_tokenizer="tok1",
            )
        )
        await pilot.pause()
        assert any(
            ep.name == "quick-ep" and ep.default_tokenizer == "tok1"
            for ep in app.endpoint_store.load()
        )

        pane.load_from_spec(
            {
                "mode": "evals",
                "models": ["LiquidAI/LFM3-1.7B"],
                "remote_endpoint": "http://127.0.0.1:8081/v1",
                "tokenizer": "LiquidAI/LFM3-1.7B",
                "evals": ["gsm8k"],
                "eval_limit": 25,
                "eval_thinking": True,
            }
        )
        await pilot.pause()
        assert app.query_one("#rb-models", Input).value == (
            "LiquidAI/LFM3-1.7B"
        )
        assert app.query_one("#rb-limit", Input).value == "25"
        assert app.query_one("#rb-thinking", Switch).value is True
        assert pane.selected_evals() == ["gsm8k"]

        # Reloading saved config restores previous values
        pane.apply_saved_config("my-qwen")
        await pilot.pause()
        assert app.query_one("#rb-models", Input).value == "Qwen/Qwen4-35B"
        app.delete_run_config("my-qwen")
        await pilot.pause()
        assert app.config_store.load() == []


@pytest.mark.asyncio
async def test_typing_hostname_skips_dns_during_live_preview(
    tmp_path, monkeypatch, fake_catalog, fake_hardware
):
    import socket

    dns_calls: list[tuple[object, ...]] = []

    def fail_dns(*args, **kwargs):
        dns_calls.append(args)
        raise AssertionError("socket.getaddrinfo must not run during preview")

    monkeypatch.setattr(socket, "getaddrinfo", fail_dns)

    app = GbenchTuiApp(
        results_dir=tmp_path / "results",
        config_dir=tmp_path / "cfg",
        catalog=fake_catalog,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.press("2")
        await pilot.pause()
        app.query_one("#rb-models", Input).value = "google/gemma-3-27b-it"
        app.query_one("#rb-tokenizer", Input).value = "google/gemma-3-27b-it"
        app.query_one("#rb-endpoint", Input).value = (
            "https://model-server.example.com/v1"
        )
        await pilot.pause()

        assert dns_calls == []
        preview = str(app.query_one("#rb-cli-preview", Static).render())
        assert "https://model-server.example.com/v1" in preview
        val_txt = str(app.query_one("#rb-validation", Static).render())
        assert "Valid canonical gbench command" in val_txt


@pytest.mark.asyncio
async def test_catalog_tools_net_counts_and_passthrough_jobspec_fields(
    tmp_path, fake_hardware
):
    cat = {
        "pillars": [
            {
                "key": "agentic",
                "label": "TOOL USE & AGENTIC WORKFLOWS",
                "suites": ["terminal_bench"],
            }
        ],
        "suites": [
            {
                "name": "terminal_bench",
                "pillar": "TOOL USE & AGENTIC WORKFLOWS",
                "requires_image": True,
                "tool_calling": True,
                "per_task_network": True,
                "gated": False,
                "named_only": False,
            }
        ],
        "pt_suites": [],
        "safety_suites": [],
        "audio_suites": [],
        "golden_tasks": [],
        "total_suites_count": 1,
    }
    app = GbenchTuiApp(
        results_dir=tmp_path / "results",
        config_dir=tmp_path / "cfg",
        catalog=cat,
        hardware=fake_hardware,
    )
    async with app.run_test(size=(150, 44)) as pilot:
        await pilot.press("2")
        await pilot.pause()
        pane = app.query_one("#run-builder-pane", RunBuilderPane)
        pane.set_selected_evals(["terminal_bench"])
        await pilot.pause()

        summary_txt = str(
            app.query_one("#rb-selected-summary", Static).render()
        )
        assert "1x [tools]" in summary_txt
        assert "1x [net]" in summary_txt

        # Edit in New Run preserves unmodeled JobSpec passthrough fields
        pane.load_from_spec(
            {
                "mode": "evals",
                "models": ["google/gemma-3-27b-it"],
                "evals": ["terminal_bench"],
                "num_gpus": 2,
                "gpus": ["0", "1"],
                "max_model_len": 32768,
                "vllm_serve_args": "--enforce-eager",
                "shard": "1/2",
            }
        )
        await pilot.pause()

        spec, errors = pane.build_spec(resolve_dns=False)
        assert errors == []
        assert spec is not None
        assert spec.gpus == ["0", "1"]
        assert spec.max_model_len == 32768
        assert spec.vllm_serve_args == "--enforce-eager"
        assert spec.shard == "1/2"

        exported = pane.export_form_state()
        assert exported["gpus"] == ["0", "1"]
        assert exported["max_model_len"] == 32768

        preview = str(app.query_one("#rb-cli-preview", Static).render())
        assert "32768" in preview
        assert "1/2" in preview
        val_txt = str(app.query_one("#rb-validation", Static).render())
        assert "preserving:" in val_txt
        assert "gpus" in val_txt


