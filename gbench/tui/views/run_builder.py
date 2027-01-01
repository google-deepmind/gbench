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
"""Canonical New Run builder with interactive suite picker & live CLI."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from pydantic import ValidationError
from rich.style import Style
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import (
    Button,
    Collapsible,
    Input,
    Select,
    SelectionList,
    Static,
    Switch,
)
from textual.widgets.selection_list import Selection

from gbench.tui.data import (
    EndpointEntry,
    SavedConfig,
    short_pillar,
)
from gbench.tui.fx import highlight_cli, requirement_chips
from gbench.tui.theme import PALETTE_SPECS, PaletteSpec
from gbench.tui.views.probe_panel import ProbePanel
from gbench.tui.widgets import PromptModal
from gbench.web.cli_contract import build_argv, validate_job_spec
from gbench.web.schemas import JobSpec
from gbench.web.security import validate_remote_endpoint

MODE_OPTIONS = [
    ("Evals (--evals)", "evals"),
    ("Golden Set (--golden-only)", "golden"),
    ("Performance (serving + throughput)", "performance"),
    ("Quality (--quality-only)", "quality"),
    ("Speculative Decoding (--specdec)", "specdec"),
]

PRESET_OPTIONS = [("Default", "default"), ("Quick", "quick")]
GOLDEN_TRACK_OPTIONS = [
    ("All tracks", "all"),
    ("Capability", "capability"),
    ("API Contract", "api_contract"),
]
DATASET_OPTIONS = [
    ("Auto", "__auto__"),
    ("Random (synthetic)", "random"),
    ("Custom", "custom"),
    ("HuggingFace", "hf"),
]
SPECDEC_ALGO_OPTIONS = [
    ("Auto", "__auto__"),
    ("DFlash", "dflash"),
    ("DSpark", "dspark"),
    ("Eagle3", "eagle3"),
    ("Eagle", "eagle"),
    ("MTP", "mtp"),
    ("N-gram", "ngram"),
    ("Draft Model", "draft_model"),
]

META_TARGETS = ("all", "pt", "safety", "audio")

_MODELED_SPEC_FIELDS: frozenset[str] = frozenset(
    {
        "mode",
        "models",
        "remote_endpoint",
        "tokenizer",
        "eval_thinking",
        "skip_existing",
        "eval_limit",
        "eval_concurrency",
        "sandboxes",
        "max_output_tokens",
        "temperature",
        "num_gpus",
        "tensor_parallel",
        "tool_call_parser",
        "reasoning_parser",
        "evals",
        "evals_only",
        "golden_only",
        "golden_track",
        "quality_only",
        "preset",
        "dataset",
        "serving_only",
        "text_only",
        "no_stress_test",
        "specdec_algorithm",
        "draft_model",
    }
)


def _split_csv(raw: str) -> List[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _opt_int(raw: str) -> Optional[int]:
    text = raw.strip()
    if not text:
        return None
    return int(text)


def _opt_float(raw: str) -> Optional[float]:
    text = raw.strip()
    if not text:
        return None
    return float(text)


class RunBuilderPane(Widget):
    """Interactive canonical `gbench` job builder with suite checklist."""

    def __init__(
        self,
        *,
        results_dir: Path,
        catalog: Dict[str, Any],
        on_submit: Optional[Callable[[JobSpec], None]] = None,
        id: str | None = None,  # noqa: A002
    ) -> None:
        super().__init__(id=id)
        self._results_dir = results_dir
        self._catalog = catalog
        self._on_submit = on_submit
        self._last_spec: Optional[JobSpec] = None
        self._palette: PaletteSpec = PALETTE_SPECS[0]
        self._suites: List[Dict[str, Any]] = list(catalog.get("suites") or [])
        self._suite_by_name: Dict[str, Dict[str, Any]] = {
            str(s["name"]): s for s in self._suites if s.get("name")
        }
        self._meta_members: Dict[str, Set[str]] = {
            "all": {
                str(s["name"])
                for s in self._suites
                if not s.get("named_only")
            },
            "pt": {str(n) for n in (catalog.get("pt_suites") or [])},
            "safety": {str(n) for n in (catalog.get("safety_suites") or [])},
            "audio": {str(n) for n in (catalog.get("audio_suites") or [])},
        }
        self._selected_evals: Set[str] = {"gsm8k"}
        self._rebuilding_picker: bool = False
        self._saved_endpoints: Dict[str, EndpointEntry] = {}
        self._saved_configs: Dict[str, SavedConfig] = {}
        self._syncing_endpoints: bool = False
        self._syncing_configs: bool = False
        self._passthrough_fields: Dict[str, Any] = {}
        self._last_summary_key: Optional[Tuple[str, ...]] = None
        self._read_only: bool = False
        self._read_only_reason: str = ""

    def compose(self) -> ComposeResult:
        pillar_opts = [("All Pillars", "__all__")]
        for pillar in self._catalog.get("pillars") or []:
            label = str(pillar.get("label") or pillar.get("title") or "")
            if label:
                pillar_opts.append((short_pillar(label), label))

        with Horizontal(classes="split-horizontal"):
            with VerticalScroll(id="rb-config-card", classes="card pane-left"):
                with Horizontal(id="rb-saved-cfg-row", classes="form-row"):
                    yield Static("Saved Config", classes="form-label")
                    yield Select(
                        [("(unsaved draft)", "__none__")],
                        value="__none__",
                        allow_blank=False,
                        id="rb-saved-config",
                        classes="form-field",
                    )
                    yield Button(
                        "Save",
                        id="btn-rb-save-config",
                        classes="inline-btn",
                    )
                    yield Button(
                        "Del",
                        id="btn-rb-del-config",
                        variant="error",
                        disabled=True,
                        classes="inline-btn",
                    )
                with Horizontal(classes="form-row"):
                    yield Static("Mode", classes="form-label")
                    yield Select(
                        MODE_OPTIONS,
                        value="evals",
                        allow_blank=False,
                        id="rb-mode",
                        classes="form-field",
                    )
                with Horizontal(classes="form-row"):
                    yield Static("Model(s)", classes="form-label")
                    yield Input(
                        placeholder="google/gemma-3-27b-it",
                        id="rb-models",
                        classes="form-field",
                    )
                with Horizontal(id="rb-saved-ep-row", classes="form-row"):
                    yield Static("Saved Endpoint", classes="form-label")
                    yield Select(
                        [("Manual / Local vLLM", "__manual__")],
                        value="__manual__",
                        allow_blank=False,
                        id="rb-saved-endpoint",
                        classes="form-field",
                    )
                    yield Button(
                        "Save EP",
                        id="btn-rb-save-ep",
                        classes="inline-btn",
                    )
                with Horizontal(classes="form-row"):
                    yield Static("Remote URL", classes="form-label")
                    yield Input(
                        placeholder="http://127.0.0.1:8000/v1 (optional)",
                        id="rb-endpoint",
                        classes="form-field",
                    )
                with Horizontal(classes="form-row"):
                    yield Static("Tokenizer", classes="form-label")
                    yield Input(
                        placeholder="HF repo/path (required w/ remote URL)",
                        id="rb-tokenizer",
                        classes="form-field",
                    )

                with Vertical(id="rb-local-box"):
                    with Horizontal(classes="form-row"):
                        yield Static("Num GPUs", classes="form-label")
                        yield Input(
                            value="1",
                            placeholder="required for local vLLM (e.g. 1)",
                            id="rb-num-gpus",
                            classes="form-field",
                        )
                    with Horizontal(classes="form-row"):
                        yield Static("Tensor Parallel", classes="form-label")
                        yield Input(
                            placeholder="optional (defaults to Num GPUs)",
                            id="rb-tp",
                            classes="form-field",
                        )
                    with Horizontal(classes="form-row"):
                        yield Static("Tool Parser", classes="form-label")
                        yield Input(
                            placeholder="e.g. hermes / gemma4 (tool suites)",
                            id="rb-tool-parser",
                            classes="form-field",
                        )
                    with Horizontal(classes="form-row"):
                        yield Static("Reason Parser", classes="form-label")
                        yield Input(
                            placeholder="e.g. none / qwen3 (local thinking)",
                            id="rb-reasoning-parser",
                            classes="form-field",
                        )

                with Vertical(id="rb-golden-box"):
                    with Horizontal(classes="form-row"):
                        yield Static("Golden Track", classes="form-label")
                        yield Select(
                            GOLDEN_TRACK_OPTIONS,
                            value="all",
                            allow_blank=False,
                            id="rb-golden-track",
                            classes="form-field",
                        )

                with Vertical(id="rb-suite-picker-box"):
                    yield Static("", id="rb-selected-summary")
                    with Horizontal(classes="toolbar"):
                        yield Input(
                            placeholder="Search suites (e.g. gsm8k, mmlu)...",
                            id="rb-suite-filter",
                        )
                        yield Select(
                            pillar_opts,
                            value="__all__",
                            allow_blank=False,
                            id="rb-suite-pillar",
                        )
                    with Horizontal(classes="action-row"):
                        yield Button("all", id="btn-rb-meta-all")
                        yield Button("Base (pt)", id="btn-rb-meta-pt")
                        yield Button("Safety", id="btn-rb-meta-safety")
                        yield Button("Audio", id="btn-rb-meta-audio")
                        yield Button("Clear", id="btn-rb-meta-clear")
                    yield SelectionList[str](id="rb-suite-list")

                with Vertical(id="rb-perf-box"):
                    with Horizontal(classes="form-row"):
                        yield Static("Preset", classes="form-label")
                        yield Select(
                            PRESET_OPTIONS,
                            value="quick",
                            allow_blank=False,
                            id="rb-preset",
                            classes="form-field",
                        )
                    with Horizontal(classes="form-row"):
                        yield Static("Dataset", classes="form-label")
                        yield Select(
                            DATASET_OPTIONS,
                            value="random",
                            allow_blank=False,
                            id="rb-dataset",
                            classes="form-field",
                        )
                    with Horizontal(classes="form-row"):
                        yield Static("Serving Only", classes="form-label")
                        yield Switch(value=True, id="rb-serving-only")
                        yield Static("  Text Only  ", classes="muted")
                        yield Switch(value=True, id="rb-text-only")
                        yield Static("  No Stress  ", classes="muted")
                        yield Switch(value=True, id="rb-no-stress")

                with Vertical(id="rb-specdec-box"):
                    with Horizontal(classes="form-row"):
                        yield Static("Algorithm", classes="form-label")
                        yield Select(
                            SPECDEC_ALGO_OPTIONS,
                            value="dflash",
                            allow_blank=False,
                            id="rb-specdec-algo",
                            classes="form-field",
                        )
                    with Horizontal(classes="form-row"):
                        yield Static("Draft Model", classes="form-label")
                        yield Input(
                            placeholder="HF repo or local path (optional)",
                            id="rb-draft-model",
                            classes="form-field",
                        )

                with Collapsible(
                    title=(
                        "Advanced options "
                        "(limit, tokens, thinking, sandboxes)"
                    ),
                    collapsed=True,
                    id="rb-advanced",
                ):
                    with Horizontal(classes="form-row"):
                        yield Static("Eval Limit", classes="form-label")
                        yield Input(
                            placeholder="e.g. 50 (optional)",
                            id="rb-limit",
                            classes="form-field",
                        )
                    with Horizontal(classes="form-row"):
                        yield Static("Concurrency", classes="form-label")
                        yield Input(
                            placeholder="e.g. 16 (optional)",
                            id="rb-concurrency",
                            classes="form-field",
                        )
                    with Horizontal(classes="form-row"):
                        yield Static("Sandboxes", classes="form-label")
                        yield Input(
                            placeholder="e.g. 4 (only for [sandbox] suites)",
                            id="rb-sandboxes",
                            classes="form-field",
                        )
                    with Horizontal(classes="form-row"):
                        yield Static("Max Tokens", classes="form-label")
                        yield Input(
                            placeholder="optional",
                            id="rb-max-tokens",
                            classes="form-field",
                        )
                    with Horizontal(classes="form-row"):
                        yield Static("Temperature", classes="form-label")
                        yield Input(
                            placeholder="optional (default: suite official)",
                            id="rb-temp",
                            classes="form-field",
                        )
                    with Horizontal(classes="form-row"):
                        yield Static("Thinking", classes="form-label")
                        yield Switch(value=False, id="rb-thinking")
                        yield Static("  Skip Existing  ", classes="muted")
                        yield Switch(value=False, id="rb-skip-existing")

            with Vertical(classes="pane-right"):
                with Vertical(id="rb-preview-card", classes="card"):
                    yield Static(
                        "", id="rb-cli-preview", classes="cli-preview"
                    )
                    yield Static(
                        "", id="rb-validation", classes="muted", markup=False
                    )
                    with Horizontal(classes="action-row"):
                        yield Button(
                            "Queue Run",
                            id="btn-rb-submit",
                            variant="primary",
                        )
                        yield Button("Preflight", id="btn-rb-preflight")
                        yield Button("Dry Run", id="btn-rb-dryrun")
                        yield Button("Copy CLI", id="btn-rb-copy")

                yield ProbePanel(
                    results_dir=self._results_dir,
                    on_building_change=self._on_building_change,
                    id="rb-probe-card",
                    classes="card",
                )

    def on_mount(self) -> None:
        self.query_one("#rb-config-card", VerticalScroll).border_title = (
            "Configure Canonical Run"
        )
        self.query_one("#rb-local-box", Vertical).border_title = (
            "Local Serving (vLLM)"
        )
        self.query_one("#rb-suite-picker-box", Vertical).border_title = (
            "Eval Suites (Space / Click to toggle)"
        )
        self.query_one("#rb-preview-card", Vertical).border_title = (
            "Canonical CLI Preview"
        )
        self._rebuild_suite_list()
        self.refresh_preview()

    def _on_building_change(self, building: bool) -> None:
        if not self.is_mounted:
            return
        self.query_one("#btn-rb-preflight", Button).disabled = building
        self.query_one("#btn-rb-dryrun", Button).disabled = building

    def _is_filtered(self) -> bool:
        query = self.query_one("#rb-suite-filter", Input).value.strip()
        pillar_val = str(
            self.query_one("#rb-suite-pillar", Select).value or "__all__"
        )
        return bool(query) or pillar_val != "__all__"

    def _update_all_button_label(self) -> None:
        btn = self.query_one("#btn-rb-meta-all", Button)
        query = self.query_one("#rb-suite-filter", Input).value.strip()
        pillar_val = str(
            self.query_one("#rb-suite-pillar", Select).value or "__all__"
        )
        if query:
            btn.label = "All Shown"
        elif pillar_val != "__all__":
            btn.label = f"All {short_pillar(pillar_val)}"
        else:
            btn.label = "all"

    def set_palette(self, palette: PaletteSpec) -> None:
        self._palette = palette
        if self.is_mounted:
            self.query_one("#rb-probe-card", ProbePanel).set_palette(palette)
            self._rebuild_suite_list()
            self.refresh_preview()

    def set_read_only(self, read_only: bool, reason: str = "") -> None:
        """Disable queue submission when another process owns the queue."""
        self._read_only = read_only
        self._read_only_reason = reason
        if self.is_mounted:
            submit_btn = self.query_one("#btn-rb-submit", Button)
            submit_btn.disabled = read_only
            submit_btn.label = (
                "Queue Run (Read-Only)" if read_only else "Queue Run"
            )
            self.refresh_preview()

    def selected_evals(self) -> List[str]:
        """Return currently selected eval suites in stable order."""
        meta = [m for m in META_TARGETS if m in self._selected_evals]
        known = [
            str(s["name"])
            for s in self._suites
            if str(s["name"]) in self._selected_evals
        ]
        extras = sorted(self._selected_evals - set(meta) - set(known))
        return [*meta, *known, *extras]

    def set_selected_evals(self, names: List[str]) -> None:
        """Replace the selected eval suites and refresh the picker + CLI."""
        self._selected_evals = {n.strip() for n in names if n.strip()}
        if self.is_mounted:
            self._rebuild_suite_list()
            self.refresh_preview()

    def add_suite(self, suite_name: str) -> None:
        """Select a suite picked from the Suites Explorer."""
        self.query_one("#rb-mode", Select).value = "evals"
        self._selected_evals.add(suite_name)
        self._rebuild_suite_list()
        self.refresh_preview()

    def set_endpoints(self, endpoints: Sequence[EndpointEntry]) -> None:
        """Populate the Saved Endpoint dropdown from EndpointStore."""
        self._saved_endpoints = {ep.name: ep for ep in endpoints}
        if not self.is_mounted:
            return
        sel = self.query_one("#rb-saved-endpoint", Select)
        opts: List[Tuple[str, str]] = [("Manual / Local vLLM", "__manual__")]
        for ep in endpoints:
            label = f"{ep.name} ({ep.url})"
            if ep.default_model:
                label = f"{ep.name} · {ep.default_model}"
            opts.append((label[:56], ep.name))
        self._syncing_endpoints = True
        try:
            sel.set_options(opts)
            sel.value = "__manual__"
        finally:
            self._syncing_endpoints = False

    def set_configs(
        self,
        configs: Sequence[SavedConfig],
        *,
        selected_name: Optional[str] = None,
    ) -> None:
        """Populate the Saved Config dropdown from ConfigStore."""
        self._saved_configs = {cfg.name: cfg for cfg in configs}
        if not self.is_mounted:
            return
        sel = self.query_one("#rb-saved-config", Select)
        opts: List[Tuple[str, str]] = [("(unsaved draft)", "__none__")]
        for cfg in configs:
            mode = str(cfg.spec.get("mode") or "evals")
            opts.append((f"{cfg.name} ({mode})"[:48], cfg.name))
        target = (
            selected_name
            if selected_name and selected_name in self._saved_configs
            else "__none__"
        )
        self._syncing_configs = True
        try:
            sel.set_options(opts)
            sel.value = target
        finally:
            self._syncing_configs = False
        self.query_one("#btn-rb-del-config", Button).disabled = (
            target == "__none__"
        )

    def apply_saved_config(self, name: str) -> None:
        """Load a named SavedConfig into the form."""
        cfg = self._saved_configs.get(name)
        if cfg is None:
            return
        self.load_from_spec(cfg.spec)
        self._syncing_configs = True
        try:
            self.query_one("#rb-saved-config", Select).value = name
        finally:
            self._syncing_configs = False
        self.query_one("#btn-rb-del-config", Button).disabled = False

    def export_form_state(self) -> Dict[str, Any]:
        """Serialize current form fields into a reusable dict (even drafts)."""
        mode = str(self.query_one("#rb-mode", Select).value or "evals")
        models = _split_csv(self.query_one("#rb-models", Input).value)
        endpoint = (
            self.query_one("#rb-endpoint", Input).value.strip() or None
        )
        tokenizer = (
            self.query_one("#rb-tokenizer", Input).value.strip() or None
        )
        data: Dict[str, Any] = dict(self._passthrough_fields)
        data.update(
            {
                "mode": mode,
                "models": models,
                "remote_endpoint": endpoint,
                "tokenizer": tokenizer,
                "evals": self.selected_evals(),
                "eval_thinking": bool(
                    self.query_one("#rb-thinking", Switch).value
                ),
                "skip_existing": bool(
                    self.query_one("#rb-skip-existing", Switch).value
                ),
                "golden_track": str(
                    self.query_one("#rb-golden-track", Select).value or "all"
                ),
                "preset": str(
                    self.query_one("#rb-preset", Select).value or "quick"
                ),
                "serving_only": bool(
                    self.query_one("#rb-serving-only", Switch).value
                ),
                "text_only": bool(
                    self.query_one("#rb-text-only", Switch).value
                ),
                "no_stress_test": bool(
                    self.query_one("#rb-no-stress", Switch).value
                ),
            }
        )
        ds = str(self.query_one("#rb-dataset", Select).value or "__auto__")
        if ds != "__auto__":
            data["dataset"] = ds
        algo = str(
            self.query_one("#rb-specdec-algo", Select).value or "__auto__"
        )
        if algo != "__auto__":
            data["specdec_algorithm"] = algo
        for key, wid in (
            ("num_gpus", "#rb-num-gpus"),
            ("tensor_parallel", "#rb-tp"),
            ("tool_call_parser", "#rb-tool-parser"),
            ("reasoning_parser", "#rb-reasoning-parser"),
            ("eval_limit", "#rb-limit"),
            ("eval_concurrency", "#rb-concurrency"),
            ("sandboxes", "#rb-sandboxes"),
            ("max_output_tokens", "#rb-max-tokens"),
            ("temperature", "#rb-temp"),
            ("draft_model", "#rb-draft-model"),
        ):
            raw = self.query_one(wid, Input).value.strip()
            if raw:
                data[key] = raw
        return data

    def _notify_probe_only_key(self, endpoint: EndpointEntry) -> None:
        if endpoint.api_key_env:
            self.app.notify(
                f"Note: '{endpoint.api_key_env}' is probe-only; "
                "gbench runs read standard env vars (e.g. OPENAI_API_KEY).",
                severity="information",
                timeout=4.0,
            )

    def apply_endpoint(self, endpoint: EndpointEntry) -> None:
        """Populate remote endpoint, model, and tokenizer from saved entry."""
        self.query_one("#rb-endpoint", Input).value = endpoint.url
        if endpoint.default_model:
            models_inp = self.query_one("#rb-models", Input)
            if not models_inp.value.strip():
                models_inp.value = endpoint.default_model
        if endpoint.default_tokenizer:
            tok_inp = self.query_one("#rb-tokenizer", Input)
            if not tok_inp.value.strip():
                tok_inp.value = endpoint.default_tokenizer
        self._notify_probe_only_key(endpoint)
        self.refresh_preview()

    def load_from_spec(self, spec_data: Dict[str, Any]) -> None:
        """Populate all form fields from a JobSpec dict or run metadata."""
        known_fields = set(JobSpec.model_fields)
        self._passthrough_fields = {
            k: v
            for k, v in spec_data.items()
            if k in known_fields
            and k not in _MODELED_SPEC_FIELDS
            and v not in (None, False, "", [], {})
        }
        mode = str(spec_data.get("mode") or "evals")
        valid_modes = {v for _, v in MODE_OPTIONS}
        if mode not in valid_modes:
            mode = "evals"
        self.query_one("#rb-mode", Select).value = mode

        models = spec_data.get("models") or []
        if isinstance(models, list):
            models_str = ", ".join(str(m) for m in models if str(m).strip())
        else:
            models_str = str(models or "")
        self.query_one("#rb-models", Input).value = models_str
        self.query_one("#rb-endpoint", Input).value = str(
            spec_data.get("remote_endpoint") or ""
        )
        self.query_one("#rb-tokenizer", Input).value = str(
            spec_data.get("tokenizer") or ""
        )

        def _set_opt(widget_id: str, key: str, default: str = "") -> None:
            val = spec_data.get(key)
            self.query_one(widget_id, Input).value = (
                default if val is None else str(val)
            )

        _set_opt("#rb-num-gpus", "num_gpus", "1")
        _set_opt("#rb-tp", "tensor_parallel")
        _set_opt("#rb-tool-parser", "tool_call_parser")
        _set_opt("#rb-reasoning-parser", "reasoning_parser")
        _set_opt("#rb-limit", "eval_limit")
        _set_opt("#rb-concurrency", "eval_concurrency")
        _set_opt("#rb-sandboxes", "sandboxes")
        _set_opt("#rb-max-tokens", "max_output_tokens")
        _set_opt("#rb-temp", "temperature")
        _set_opt("#rb-draft-model", "draft_model")

        self.query_one("#rb-thinking", Switch).value = bool(
            spec_data.get("eval_thinking", False)
        )
        self.query_one("#rb-skip-existing", Switch).value = bool(
            spec_data.get("skip_existing", False)
        )

        gtrack = str(spec_data.get("golden_track") or "all")
        if gtrack in {v for _, v in GOLDEN_TRACK_OPTIONS}:
            self.query_one("#rb-golden-track", Select).value = gtrack

        preset = str(spec_data.get("preset") or "quick")
        if preset in {v for _, v in PRESET_OPTIONS}:
            self.query_one("#rb-preset", Select).value = preset

        dataset = str(spec_data.get("dataset") or "__auto__")
        if dataset in {v for _, v in DATASET_OPTIONS}:
            self.query_one("#rb-dataset", Select).value = dataset

        self.query_one("#rb-serving-only", Switch).value = bool(
            spec_data.get("serving_only", False)
        )
        self.query_one("#rb-text-only", Switch).value = bool(
            spec_data.get("text_only", False)
        )
        self.query_one("#rb-no-stress", Switch).value = bool(
            spec_data.get("no_stress_test", False)
        )

        algo = str(spec_data.get("specdec_algorithm") or "__auto__")
        if algo in {v for _, v in SPECDEC_ALGO_OPTIONS}:
            self.query_one("#rb-specdec-algo", Select).value = algo

        evals = spec_data.get("evals")
        if isinstance(evals, list) and evals:
            self._selected_evals = {
                str(e).strip() for e in evals if str(e).strip()
            }
            self._rebuild_suite_list()
        has_adv = any(
            spec_data.get(k) not in (None, "", False)
            for k in (
                "eval_limit",
                "eval_concurrency",
                "sandboxes",
                "max_output_tokens",
                "temperature",
                "eval_thinking",
                "skip_existing",
            )
        )
        self.query_one("#rb-advanced", Collapsible).collapsed = not has_adv
        self.refresh_preview()

    def _suite_option_prompt(self, suite: Dict[str, Any]) -> Text:
        t = self._palette.theme
        name = str(suite.get("name") or "")[:20]
        pillar = short_pillar(str(suite.get("pillar") or ""))[:8]
        out = Text()
        out.append(f"{name:<20}", style=Style(color=t.foreground, bold=True))
        out.append(
            f" {pillar:<8} ", style=Style(color=t.secondary or t.primary)
        )
        out.append_text(
            requirement_chips(
                suite,
                docker_col=t.primary,
                sandbox_col=t.secondary or t.primary,
                tools_col=t.warning or "#fbbf24",
                gated_col=t.error or "#f87171",
                net_col=t.accent or t.primary,
                ok_col=t.success or "#34d399",
            )
        )
        return out

    def _update_selected_summary(self) -> None:
        t = self._palette.theme
        chosen = self.selected_evals()
        summary_key = (self._palette.key, *chosen)
        if summary_key == self._last_summary_key:
            return
        self._last_summary_key = summary_key
        box = self.query_one("#rb-selected-summary", Static)
        text = Text()
        if not chosen:
            text.append(
                "Selected (0): none (pick suites below or use a preset)",
                style=Style(color=t.warning or "#fbbf24"),
            )
        else:
            shown = ", ".join(chosen[:6])
            more = f" (+{len(chosen) - 6} more)" if len(chosen) > 6 else ""
            text.append(
                f"Selected ({len(chosen)}): ",
                style=Style(color=t.accent or t.primary, bold=True),
            )
            text.append(
                f"{shown}{more}",
                style=Style(color=t.success or "#34d399", bold=True),
            )
            selected_dicts = self._selected_suite_dicts()
            docker_n = sum(
                1 for s in selected_dicts if s.get("requires_image")
            )
            gated_n = sum(1 for s in selected_dicts if s.get("gated"))
            tools_n = sum(
                1
                for s in selected_dicts
                if s.get("tool_calling") or s.get("requires_tools")
            )
            net_n = sum(
                1
                for s in selected_dicts
                if s.get("per_task_network") or s.get("requires_network")
            )
            text.append("\n")
            reqs: List[Tuple[str, str]] = []
            if docker_n:
                reqs.append(
                    (
                        f"{docker_n}x [docker] (local build)",
                        t.primary,
                    )
                )
            if gated_n:
                reqs.append(
                    (f"{gated_n}x [gated] (HF_TOKEN)", t.error or "#f87171")
                )
            if tools_n:
                reqs.append(
                    (f"{tools_n}x [tools]", t.warning or "#fbbf24")
                )
            if net_n:
                reqs.append(
                    (f"{net_n}x [net]", t.accent or t.primary)
                )
            if reqs:
                text.append("Requires: ", style=Style(dim=True))
                for idx, (label, col) in enumerate(reqs):
                    if idx:
                        text.append(" · ", style=Style(dim=True))
                    text.append(label, style=Style(color=col, bold=True))
                if docker_n:
                    text.append(
                        " · run Preflight to check/build",
                        style=Style(dim=True),
                    )
            else:
                text.append(
                    "Requires: standard HTTP only (no Docker image needed)",
                    style=Style(color=t.success or "#34d399", dim=True),
                )
        box.update(text)

    def _selected_suite_dicts(self) -> List[Dict[str, Any]]:
        """Return catalog suite dicts for all currently selected suites."""
        return [
            self._suite_by_name[name]
            for name in sorted(self._effective_checked_suites())
            if name in self._suite_by_name
        ]

    def _effective_checked_suites(self) -> Set[str]:
        """Expand active meta-targets into visually checked suite names."""
        checked: Set[str] = set()
        for tok in self._selected_evals:
            if tok in self._meta_members:
                checked |= self._meta_members[tok]
            else:
                checked.add(tok)
        return checked

    def _rebuild_suite_list(self) -> None:
        query = (
            self.query_one("#rb-suite-filter", Input).value.strip().lower()
        )
        pillar_val = str(
            self.query_one("#rb-suite-pillar", Select).value or "__all__"
        )
        checked = self._effective_checked_suites()
        slist = self.query_one("#rb-suite-list", SelectionList)
        self._rebuilding_picker = True
        try:
            slist.clear_options()
            options: List[Selection[str]] = []
            for s in self._suites:
                name = str(s.get("name") or "")
                pillar = str(s.get("pillar") or "")
                if pillar_val != "__all__" and pillar != pillar_val:
                    continue
                if (
                    query
                    and query not in name.lower()
                    and query not in pillar.lower()
                ):
                    continue
                options.append(
                    Selection(
                        self._suite_option_prompt(s),
                        name,
                        initial_state=name in checked,
                    )
                )
            slist.add_options(options)
        finally:
            self._rebuilding_picker = False
        self._update_all_button_label()
        self._update_selected_summary()

    def build_spec(
        self, *, resolve_dns: bool = True
    ) -> Tuple[Optional[JobSpec], List[str]]:
        """Construct and validate a canonical `JobSpec` from form fields."""
        mode = str(self.query_one("#rb-mode", Select).value or "evals")
        models = _split_csv(self.query_one("#rb-models", Input).value)
        endpoint = (
            self.query_one("#rb-endpoint", Input).value.strip() or None
        )
        evals = self.selected_evals()
        tokenizer = (
            self.query_one("#rb-tokenizer", Input).value.strip() or None
        )
        thinking = bool(self.query_one("#rb-thinking", Switch).value)
        skip_existing = bool(
            self.query_one("#rb-skip-existing", Switch).value
        )

        parse_errors: List[str] = []
        num_gpus: Optional[int] = None
        tensor_parallel: Optional[int] = None
        eval_limit: Optional[int] = None
        eval_concurrency: Optional[int] = None
        sandboxes: Optional[int] = None
        max_output_tokens: Optional[int] = None
        temperature: Optional[float] = None
        if not endpoint:
            try:
                num_gpus = _opt_int(
                    self.query_one("#rb-num-gpus", Input).value
                )
            except ValueError:
                parse_errors.append("Num GPUs must be an integer.")
            try:
                tensor_parallel = _opt_int(
                    self.query_one("#rb-tp", Input).value
                )
            except ValueError:
                parse_errors.append("Tensor Parallel must be an integer.")
        try:
            eval_limit = _opt_int(self.query_one("#rb-limit", Input).value)
        except ValueError:
            parse_errors.append("Eval Limit must be an integer.")
        try:
            eval_concurrency = _opt_int(
                self.query_one("#rb-concurrency", Input).value
            )
        except ValueError:
            parse_errors.append("Concurrency must be an integer.")
        try:
            sandboxes = _opt_int(
                self.query_one("#rb-sandboxes", Input).value
            )
        except ValueError:
            parse_errors.append("Sandboxes must be an integer.")
        try:
            max_output_tokens = _opt_int(
                self.query_one("#rb-max-tokens", Input).value
            )
        except ValueError:
            parse_errors.append("Max Tokens must be an integer.")
        try:
            temperature = _opt_float(self.query_one("#rb-temp", Input).value)
        except ValueError:
            parse_errors.append("Temperature must be a number.")

        if parse_errors:
            return None, parse_errors

        payload: Dict[str, Any] = dict(self._passthrough_fields)
        payload.update(
            {
                "mode": mode,
                "models": models,
                "remote_endpoint": endpoint,
                "tokenizer": tokenizer,
                "eval_thinking": thinking,
                "skip_existing": skip_existing,
                "eval_limit": eval_limit,
                "eval_concurrency": eval_concurrency,
                "sandboxes": sandboxes,
                "max_output_tokens": max_output_tokens,
                "temperature": temperature,
            }
        )
        if not endpoint:
            payload["num_gpus"] = num_gpus
            payload["tensor_parallel"] = tensor_parallel
            tool_parser = (
                self.query_one("#rb-tool-parser", Input).value.strip() or None
            )
            reason_parser = (
                self.query_one("#rb-reasoning-parser", Input).value.strip()
                or None
            )
            if tool_parser:
                payload["tool_call_parser"] = tool_parser
            if reason_parser:
                payload["reasoning_parser"] = reason_parser

        if mode == "evals":
            payload["evals"] = evals
            payload["evals_only"] = True
        elif mode == "golden":
            payload["golden_only"] = True
            payload["golden_track"] = str(
                self.query_one("#rb-golden-track", Select).value or "all"
            )
        elif mode == "quality":
            payload["quality_only"] = True
        elif mode == "performance":
            payload["preset"] = str(
                self.query_one("#rb-preset", Select).value or "quick"
            )
            ds = str(self.query_one("#rb-dataset", Select).value or "__auto__")
            if ds != "__auto__":
                payload["dataset"] = ds
            payload["serving_only"] = bool(
                self.query_one("#rb-serving-only", Switch).value
            )
            payload["text_only"] = bool(
                self.query_one("#rb-text-only", Switch).value
            )
            payload["no_stress_test"] = bool(
                self.query_one("#rb-no-stress", Switch).value
            )
        elif mode == "specdec":
            algo = str(
                self.query_one("#rb-specdec-algo", Select).value or "__auto__"
            )
            if algo != "__auto__":
                payload["specdec_algorithm"] = algo
            draft = (
                self.query_one("#rb-draft-model", Input).value.strip() or None
            )
            if draft:
                payload["draft_model"] = draft

        clean_endpoint: Optional[str] = None
        if endpoint and not resolve_dns:
            try:
                clean_endpoint = validate_remote_endpoint(
                    endpoint, resolve_dns=False
                )
            except ValueError as exc:
                return None, [f"remote_endpoint: {exc}"]
            payload["remote_endpoint"] = "http://127.0.0.1:8000/v1"

        try:
            spec = JobSpec(**payload)
        except ValidationError as exc:
            msgs = [
                f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}"
                for e in exc.errors()
            ]
            return None, msgs

        if clean_endpoint is not None:
            spec = spec.model_copy(
                update={"remote_endpoint": clean_endpoint}
            )

        errors = validate_job_spec(spec)
        return spec, errors

    def refresh_preview(self) -> None:
        mode = str(self.query_one("#rb-mode", Select).value or "evals")
        is_remote = bool(
            self.query_one("#rb-endpoint", Input).value.strip()
        )
        self.query_one("#rb-local-box", Vertical).display = not is_remote
        self.query_one("#rb-golden-box", Vertical).display = mode == "golden"
        self.query_one("#rb-suite-picker-box", Vertical).display = (
            mode == "evals"
        )
        self.query_one("#rb-perf-box", Vertical).display = (
            mode == "performance"
        )
        self.query_one("#rb-specdec-box", Vertical).display = (
            mode == "specdec"
        )
        self._update_selected_summary()
        spec, errors = self.build_spec(resolve_dns=False)
        self._last_spec = spec if not errors else None
        preview = self.query_one("#rb-cli-preview", Static)
        val_box = self.query_one("#rb-validation", Static)

        if spec is not None:
            argv = build_argv(
                spec, results_dir_override=str(self._results_dir)
            )
            t = self._palette.theme
            preview.update(
                highlight_cli(
                    argv,
                    primary=t.primary,
                    accent=t.accent or t.primary,
                    good=t.success or "#34d399",
                    foreground=t.foreground or "#ffffff",
                )
            )
        else:
            preview.update("$ gbench <complete required fields to preview>")

        if errors:
            if not val_box.has_class("badge-err"):
                val_box.set_classes("badge-err")
            val_box.update("✗ " + "\n✗ ".join(errors[:5]))
        elif self._read_only:
            if not val_box.has_class("badge-warn"):
                val_box.set_classes("badge-warn")
            val_box.update(
                "! Read-only inspect mode: another instance owns this queue "
                "(Queue Run disabled; Preflight/Dry Run/Copy CLI still work)"
            )
        else:
            if not val_box.has_class("badge-ok"):
                val_box.set_classes("badge-ok")
            if self._passthrough_fields:
                extra_keys = ", ".join(sorted(self._passthrough_fields)[:6])
                if len(self._passthrough_fields) > 6:
                    extra_keys += ", ..."
                val_box.update(
                    "✓ Valid canonical gbench command "
                    f"(preserving: {extra_keys})"
                )
            else:
                val_box.update("✓ Valid canonical gbench command")

    def on_selection_list_selected_changed(
        self, event: SelectionList.SelectedChanged[str]
    ) -> None:
        if (
            self._rebuilding_picker
            or event.selection_list.id != "rb-suite-list"
        ):
            return
        visible_values = {
            str(getattr(opt, "value", ""))
            for opt in event.selection_list.options
        }
        chosen_visible = set(event.selection_list.selected)
        unchecked_visible = visible_values - chosen_visible

        # If a meta-target covers an unchecked suite, expand it cleanly
        updated = set(self._selected_evals)
        for meta in list(META_TARGETS):
            if meta in updated and (
                self._meta_members[meta] & unchecked_visible
            ):
                updated.remove(meta)
                updated |= self._meta_members[meta]

        updated = (updated - visible_values) | chosen_visible
        # Collapse back to any active meta-target's subset cleanly
        for meta in META_TARGETS:
            if meta in updated:
                updated -= self._meta_members[meta]
        self._selected_evals = updated
        self.refresh_preview()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "rb-suite-filter":
            self._rebuild_suite_list()
            return
        self.refresh_preview()

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "rb-suite-pillar":
            self._rebuild_suite_list()
            return
        if event.select.id == "rb-saved-config":
            if self._syncing_configs:
                return
            val = str(event.value or "__none__")
            self.query_one("#btn-rb-del-config", Button).disabled = (
                val == "__none__"
            )
            cfg = self._saved_configs.get(val)
            if cfg is not None:
                self.load_from_spec(cfg.spec)
                self.app.notify(f"Loaded config '{cfg.name}'", timeout=1.8)
            return
        if event.select.id == "rb-saved-endpoint":
            if self._syncing_endpoints:
                return
            val = str(event.value or "__manual__")
            entry = self._saved_endpoints.get(val)
            if entry is not None:
                self.query_one("#rb-endpoint", Input).value = entry.url
                if entry.default_model:
                    self.query_one("#rb-models", Input).value = (
                        entry.default_model
                    )
                if entry.default_tokenizer:
                    self.query_one("#rb-tokenizer", Input).value = (
                        entry.default_tokenizer
                    )
                self._notify_probe_only_key(entry)
                self.refresh_preview()
            return
        self.refresh_preview()

    def on_switch_changed(self, _event: Switch.Changed) -> None:
        self.refresh_preview()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid.startswith("btn-rb-meta-"):
            target = bid.removeprefix("btn-rb-meta-")
            if target == "clear":
                self._selected_evals.clear()
            elif target == "all" and self._is_filtered():
                slist = self.query_one("#rb-suite-list", SelectionList)
                visible = {
                    str(getattr(opt, "value", "")) for opt in slist.options
                }
                effective = self._effective_checked_suites()
                if visible and visible.issubset(effective):
                    for meta in list(META_TARGETS):
                        if meta in self._selected_evals and (
                            self._meta_members[meta] & visible
                        ):
                            self._selected_evals.remove(meta)
                            self._selected_evals |= self._meta_members[meta]
                    self._selected_evals -= visible
                else:
                    self._selected_evals |= visible
            elif target in self._selected_evals:
                self._selected_evals.remove(target)
                self._selected_evals -= self._meta_members.get(target, set())
            else:
                self._selected_evals -= self._meta_members.get(target, set())
                self._selected_evals.add(target)
            self._rebuild_suite_list()
            self.refresh_preview()
            return

        if bid == "btn-rb-save-config":
            cur = str(
                self.query_one("#rb-saved-config", Select).value or "__none__"
            )
            models = _split_csv(self.query_one("#rb-models", Input).value)
            mode = str(self.query_one("#rb-mode", Select).value or "evals")
            suggestion = (
                cur
                if cur != "__none__"
                else (
                    f"{models[0].split('/')[-1][:18]}-{mode}"
                    if models
                    else f"preset-{mode}"
                )
            )
            draft = self.export_form_state()
            self.app.push_screen(
                PromptModal(
                    title="Save Run Configuration",
                    placeholder="e.g. qwen4-coding-quick",
                    initial=suggestion,
                    confirm_label="Save Config",
                ),
                callback=lambda name: self._finish_save_config(name, draft),
            )
            return

        if bid == "btn-rb-del-config":
            cur = str(
                self.query_one("#rb-saved-config", Select).value or "__none__"
            )
            if cur != "__none__" and hasattr(self.app, "delete_run_config"):
                self.app.delete_run_config(cur)  # type: ignore[attr-defined]
            return

        if bid == "btn-rb-save-ep":
            url = self.query_one("#rb-endpoint", Input).value.strip()
            if not url:
                self.app.notify(
                    "Enter a Remote URL first to save as an endpoint.",
                    severity="warning",
                )
                return
            try:
                clean_url = validate_remote_endpoint(url, resolve_dns=False)
            except ValueError as exc:
                self.app.notify(
                    f"Invalid endpoint URL: {exc}",
                    severity="error",
                )
                return
            models = _split_csv(self.query_one("#rb-models", Input).value)
            model = models[0] if models else None
            tok = (
                self.query_one("#rb-tokenizer", Input).value.strip() or None
            )
            suggestion = (
                model.split("/")[-1][:18].lower() if model else "local-server"
            )
            self.app.push_screen(
                PromptModal(
                    title="Save Remote Endpoint",
                    placeholder="e.g. qwen4-local",
                    initial=suggestion,
                    confirm_label="Save Endpoint",
                ),
                callback=lambda name: self._finish_save_ep(
                    name, clean_url, model, tok
                ),
            )
            return

        if bid == "btn-rb-copy":
            spec, _ = self.build_spec(resolve_dns=False)
            if spec is None:
                self.app.notify(
                    "Complete required fields to copy the CLI command.",
                    severity="warning",
                )
                return
            argv = build_argv(
                spec, results_dir_override=str(self._results_dir)
            )
            cmd = shlex.join(["gbench", *argv])
            self.app.copy_to_clipboard(cmd)
            self.app.notify("Copied canonical gbench command", timeout=2.0)
            return

        if bid not in ("btn-rb-submit", "btn-rb-preflight", "btn-rb-dryrun"):
            return
        if bid == "btn-rb-submit" and self._read_only:
            self.app.notify(
                "Read-only inspect mode: another instance owns this queue.",
                severity="warning",
            )
            return
        spec, errors = self.build_spec(resolve_dns=False)
        if spec is None or errors:
            self.app.notify(
                "Fix validation errors before running.",
                severity="warning",
            )
            return
        draft = self.export_form_state()
        if spec.remote_endpoint:
            self._validate_dns_and_dispatch(bid, spec, draft)
            return
        self._dispatch_validated_action(bid, spec, draft)

    @work(thread=True, exclusive=True, group="rb-dns-validate")
    def _validate_dns_and_dispatch(
        self, bid: str, spec: JobSpec, draft: Dict[str, Any]
    ) -> None:
        assert spec.remote_endpoint is not None
        try:
            clean_url = validate_remote_endpoint(
                spec.remote_endpoint, resolve_dns=True
            )
        except ValueError as exc:
            self.app.call_from_thread(
                self._notify_dns_error, str(exc)
            )
            return
        resolved_spec = spec.model_copy(
            update={"remote_endpoint": clean_url}
        )
        self.app.call_from_thread(
            self._dispatch_validated_action, bid, resolved_spec, draft
        )

    def _notify_dns_error(self, message: str) -> None:
        if not self.is_mounted:
            return
        val_box = self.query_one("#rb-validation", Static)
        val_box.set_classes("badge-err")
        val_box.update(f"✗ remote_endpoint: {message}")
        self.app.notify(
            f"Endpoint validation failed: {message}",
            severity="error",
        )

    def _dispatch_validated_action(
        self, bid: str, spec: JobSpec, draft: Dict[str, Any]
    ) -> None:
        if not self.is_mounted:
            return
        if hasattr(self.app, "remember_draft"):
            self.app.remember_draft(draft)  # type: ignore[attr-defined]
        if bid == "btn-rb-submit":
            if self._read_only:
                self.app.notify(
                    "Read-only inspect mode: another instance owns this queue.",
                    severity="warning",
                )
                return
            if self._on_submit is not None:
                self._on_submit(spec)
        elif bid == "btn-rb-preflight":
            self.query_one("#rb-probe-card", ProbePanel).start_probe(
                spec,
                kind="preflight",
                selected_suites=self._selected_suite_dicts(),
            )
        elif bid == "btn-rb-dryrun":
            self.query_one("#rb-probe-card", ProbePanel).start_probe(
                spec,
                kind="dry_run",
                selected_suites=self._selected_suite_dicts(),
            )

    def _finish_save_config(
        self, name: Optional[str], draft: Dict[str, Any]
    ) -> None:
        if not name:
            return
        if hasattr(self.app, "save_run_config"):
            self.app.save_run_config(name, draft)  # type: ignore[attr-defined]

    def _finish_save_ep(
        self,
        name: Optional[str],
        url: str,
        model: Optional[str],
        tokenizer: Optional[str],
    ) -> None:
        if not name:
            return
        entry = EndpointEntry(
            name=name,
            url=url,
            default_model=model,
            default_tokenizer=tokenizer,
        )
        if hasattr(self.app, "save_endpoint_quick"):
            self.app.save_endpoint_quick(entry)  # type: ignore[attr-defined]
