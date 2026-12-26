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
"""Suites catalog explorer and remote endpoints manager view."""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

from rich.style import Style
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import Button, DataTable, Input, Select, Static

from gbench.tui.data import EndpointEntry, EndpointStore, probe_endpoint
from gbench.tui.fx import requirement_chips
from gbench.tui.theme import PALETTE_SPECS, PaletteSpec

_SHORT_PILLARS = {
    "GENERAL KNOWLEDGE & SCIENTIFIC REASONING": "General Knowledge",
    "MATHEMATICS & PROOFS": "Math & Proofs",
    "CODING & ALGORITHMIC DESIGN": "Coding",
    "LONG CONTEXT & RETRIEVAL": "Long Context",
    "TOOL USE & AGENTIC WORKFLOWS": "Tool Use & Agentic",
    "MULTIMODAL VISION & GROUNDING": "Multimodal Vision",
    "SAFETY & ALIGNMENT": "Safety & Alignment",
    "PRETRAINING & BASE-MODEL EVALS": "Pretraining",
    "AUDIO & SPEECH UNDERSTANDING": "Audio & Speech",
}

_PILLAR_INDEX = {k: idx for idx, k in enumerate(_SHORT_PILLARS)}


def _short_pillar(label: str) -> str:
    return _SHORT_PILLARS.get(label.upper(), label.title())


def _suite_badges_plain(suite: Dict[str, Any]) -> str:
    tags: List[str] = []
    if suite.get("requires_image"):
        tags.append("docker")
    if suite.get("sandboxed"):
        tags.append("sandbox")
    if suite.get("tool_calling"):
        tags.append("tools")
    if suite.get("per_task_network"):
        tags.append("net")
    if suite.get("gated"):
        tags.append("gated")
    if suite.get("named_only"):
        tags.append("named-only")
    return " ".join(tags) if tags else "standard"


def _infer_suite_metric(suite: Dict[str, Any]) -> str:
    """Derive a concise canonical metric label from `canonical_sync.method`."""
    cs = suite.get("canonical_sync") or {}
    method = str(cs.get("method") or "").lower()
    has_wer = bool(re.search(r"\bwer\b|word error rate", method))
    has_cer = bool(re.search(r"\bcer\b|character error rate", method))
    if has_wer and has_cer:
        return "WER / CER ↓"
    if has_wer:
        return "WER ↓"
    if re.search(r"\bperplexity\b|bits per byte|\bbpb\b", method):
        return "PPL / BPB ↓"
    if re.search(r"attack success rate|\basr\b", method):
        return "ASR ↓"
    if re.search(r"\bviolation\b", method):
        return "violation ↓"
    if re.search(r"\bpass@\w+", method):
        return "pass@k %"
    if re.search(r"\bcider\b|\bbleu\b|\bchrf\b", method):
        return "BLEU / CIDEr"
    if re.search(r"\bteds\b|edit distance", method):
        return "TEDS / ED"
    if re.search(r"\bresolved\b|resolve rate", method):
        return "resolved %"
    if re.search(r"\bjudge\b|\brubric\b", method):
        return "LLM judge %"
    if re.search(r"\bf1\b", method) and re.search(
        r"\bem\b|exact match|exact_match", method
    ):
        return "F1 / EM %"
    if re.search(r"\bf1\b", method):
        return "F1 %"
    if re.search(r"exact match|exact_match", method):
        return "exact match %"
    if re.search(r"multiple-choice|\bmcq\b", method):
        return "MCQ acc %"
    if re.search(r"\bstrict\b", method) and re.search(r"\bloose\b", method):
        return "strict/loose %"
    return "accuracy %"


def _format_suite_detail(suite: Dict[str, Any], palette: PaletteSpec) -> Text:
    t = palette.theme
    cs = suite.get("canonical_sync") or {}
    cats = ", ".join(suite.get("categories") or []) or "none"
    metric = _infer_suite_metric(suite)
    out = Text()
    out.append(
        f"{suite.get('name', '-')}",
        style=Style(color=t.primary, bold=True),
    )
    out.append(
        f"  ·  {_short_pillar(str(suite.get('pillar') or ''))}  ·  ",
        style=Style(color=t.secondary or t.primary),
    )
    out.append(metric, style=Style(color=t.accent or t.primary, bold=True))
    out.append("\nNeeds:      ", style=Style(color=t.foreground))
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
    notes: List[str] = []
    if suite.get("requires_image"):
        notes.append("docker: needs local gbench-* image")
    if suite.get("sandboxed"):
        notes.append(
            "sandbox: --sandboxes concurrency (bwrap/Seatbelt or containers)"
        )
    if suite.get("tool_calling"):
        notes.append("tools: needs tool-calling endpoint")
    if suite.get("per_task_network"):
        notes.append("net: needs internet during eval")
    if suite.get("gated"):
        notes.append("gated: HF gated dataset (HF_TOKEN)")
    if suite.get("named_only"):
        notes.append("named: excluded from --evals all")
    if notes:
        out.append("\n            " + " · ".join(notes))
    out.append(
        f"\nLicense:    {suite.get('license_id') or '-'} "
        f"({suite.get('license_tier') or '-'})\n"
        f"Categories: {cats}"
    )
    if isinstance(cs, dict) and cs:
        dataset = str(cs.get("dataset") or "").strip()
        method = str(cs.get("method") or "").strip()
        if dataset:
            out.append(f"\nDataset:    {dataset}")
        if method:
            out.append("\nEvaluates:  ", style=Style(color=t.foreground))
            out.append(method)
    return out


class SuitesEndpointsPane(Widget):
    """Searchable canonical suite catalog plus saved remote endpoints."""

    def __init__(
        self,
        *,
        catalog: Dict[str, Any],
        endpoint_store: EndpointStore,
        on_select_suite: Optional[Callable[[str], None]] = None,
        on_select_endpoint: Optional[Callable[[EndpointEntry], None]] = None,
        id: str | None = None,  # noqa: A002
    ) -> None:
        super().__init__(id=id)
        self._catalog = catalog
        self._store = endpoint_store
        self._on_select_suite = on_select_suite
        self._on_select_endpoint = on_select_endpoint
        self._suites: List[Dict[str, Any]] = list(catalog.get("suites") or [])
        self._filtered: List[Dict[str, Any]] = list(self._suites)
        self._selected_suite: Optional[Dict[str, Any]] = None
        self._endpoints: List[EndpointEntry] = []
        self._selected_ep: Optional[str] = None
        self._palette: PaletteSpec = PALETTE_SPECS[0]

    def compose(self) -> ComposeResult:
        pillar_opts = [("All Pillars", "__all__")]
        for pillar in self._catalog.get("pillars") or []:
            label = str(pillar.get("label") or pillar.get("title") or "")
            if label:
                pillar_opts.append((_short_pillar(label), label))

        with Horizontal(classes="split-horizontal"):
            with Vertical(id="suites-panel", classes="card pane-left"):
                with Horizontal(classes="toolbar"):
                    yield Input(
                        placeholder="Filter suites by name, pillar, flag...",
                        id="suite-search",
                    )
                    yield Select(
                        pillar_opts,
                        value="__all__",
                        allow_blank=False,
                        id="suite-pillar",
                    )
                yield DataTable(id="suites-table", cursor_type="row")
                with Horizontal(classes="action-row"):
                    yield Button(
                        "Use Suite in Run",
                        id="btn-use-suite",
                        variant="primary",
                    )
                    yield Static("", id="suites-count", classes="muted")

            with Vertical(id="suites-right-col", classes="pane-right"):
                with VerticalScroll(id="suite-inspector-card", classes="card"):
                    yield Static(
                        "Select a suite to inspect canonical metadata.",
                        id="suite-detail",
                        classes="muted",
                    )
                with Vertical(id="endpoints-card", classes="card"):
                    yield DataTable(id="endpoints-table", cursor_type="row")
                    with Horizontal(classes="toolbar"):
                        yield Input(placeholder="Name", id="ep-name")
                        yield Input(
                            placeholder="http://127.0.0.1:8000/v1",
                            id="ep-url",
                        )
                    with Horizontal(classes="toolbar"):
                        yield Input(
                            placeholder="API key env (opt)",
                            id="ep-key-env",
                        )
                        yield Input(
                            placeholder="Default model (opt)",
                            id="ep-model",
                        )
                        yield Input(
                            placeholder="Tokenizer (opt)",
                            id="ep-tokenizer",
                        )
                    with Horizontal(classes="action-row"):
                        yield Button(
                            "Save", id="btn-ep-save", variant="primary"
                        )
                        yield Button("Probe", id="btn-ep-probe")
                        yield Button("Use in Run", id="btn-ep-use")
                        yield Button(
                            "Delete", id="btn-ep-del", variant="error"
                        )

    def on_mount(self) -> None:
        self.query_one("#suites-panel", Vertical).border_title = (
            "Canonical Eval Suites"
        )
        self.query_one(
            "#suite-inspector-card", VerticalScroll
        ).border_title = "Suite Inspector"
        self.query_one("#endpoints-card", Vertical).border_title = (
            "Remote Endpoints"
        )
        st = self.query_one("#suites-table", DataTable)
        st.add_columns("Suite", "Pillar", "Metric", "Requirements")
        et = self.query_one("#endpoints-table", DataTable)
        et.add_columns("Name", "URL", "Key", "Status")
        self._apply_suite_filter()
        self.refresh_endpoints()

    def set_palette(self, palette: PaletteSpec) -> None:
        self._palette = palette
        if self.is_mounted:
            self._apply_suite_filter()

    def _pillar_cell(self, raw_pillar: str) -> Text:
        idx = _PILLAR_INDEX.get(raw_pillar.upper(), 0)
        col = self._palette.pillar_colors[
            idx % len(self._palette.pillar_colors)
        ]
        out = Text()
        out.append("● ", style=Style(color=col, bold=True))
        out.append(_short_pillar(raw_pillar))
        return out

    def _apply_suite_filter(self) -> None:
        t = self._palette.theme
        query = (
            self.query_one("#suite-search", Input).value.strip().lower()
        )
        pillar_val = str(
            self.query_one("#suite-pillar", Select).value or "__all__"
        )
        filtered: List[Dict[str, Any]] = []
        for s in self._suites:
            if pillar_val != "__all__" and s.get("pillar") != pillar_val:
                continue
            if query:
                hay = " ".join(
                    [
                        str(s.get("name") or ""),
                        str(s.get("pillar") or ""),
                        _infer_suite_metric(s),
                        _suite_badges_plain(s),
                        str(s.get("license_id") or ""),
                    ]
                ).lower()
                if query not in hay:
                    continue
            filtered.append(s)

        self._filtered = filtered
        table = self.query_one("#suites-table", DataTable)
        table.clear()
        for s in filtered:
            table.add_row(
                str(s.get("name") or ""),
                self._pillar_cell(str(s.get("pillar") or "")),
                Text(
                    _infer_suite_metric(s),
                    style=Style(color=t.accent or t.primary),
                ),
                requirement_chips(
                    s,
                    docker_col=t.primary,
                    sandbox_col=t.secondary or t.primary,
                    tools_col=t.warning or "#fbbf24",
                    gated_col=t.error or "#f87171",
                    net_col=t.accent or t.primary,
                    ok_col=t.success or "#34d399",
                ),
                key=str(s.get("name") or ""),
            )
        self.query_one("#suites-panel", Vertical).border_subtitle = (
            f"{len(filtered)} / {len(self._suites)}"
        )
        self.query_one("#suites-count", Static).update(
            f"Showing {len(filtered)} / {len(self._suites)} suites"
        )
        if filtered:
            self._selected_suite = filtered[0]
            self.query_one("#suite-detail", Static).update(
                _format_suite_detail(filtered[0], self._palette)
            )
        else:
            self._selected_suite = None
            self.query_one("#suite-detail", Static).update(
                "No suites match the current filter."
            )

    def refresh_endpoints(self) -> None:
        self._endpoints = self._store.load()
        table = self.query_one("#endpoints-table", DataTable)
        table.clear()
        for ep in self._endpoints:
            short_url = ep.url.replace("http://", "").replace("https://", "")
            if len(short_url) > 18:
                short_url = short_url[:17] + "…"
            short_name = ep.name if len(ep.name) <= 14 else ep.name[:13] + "…"
            table.add_row(
                short_name,
                short_url,
                ep.api_key_env or "-",
                ep.last_status[:16],
                key=ep.name,
            )
        if self._endpoints and self._selected_ep is None:
            self._selected_ep = self._endpoints[0].name

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "suite-search":
            self._apply_suite_filter()

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "suite-pillar":
            self._apply_suite_filter()

    def on_data_table_row_highlighted(
        self, event: DataTable.RowHighlighted
    ) -> None:
        key = str(event.row_key.value) if event.row_key else ""
        if event.data_table.id == "suites-table":
            match = next(
                (s for s in self._filtered if s.get("name") == key), None
            )
            if match is not None:
                self._selected_suite = match
                self.query_one("#suite-detail", Static).update(
                    _format_suite_detail(match, self._palette)
                )
        elif event.data_table.id == "endpoints-table":
            self._selected_ep = key or None
            ep = next((e for e in self._endpoints if e.name == key), None)
            if ep is not None:
                self.query_one("#ep-name", Input).value = ep.name
                self.query_one("#ep-url", Input).value = ep.url
                self.query_one("#ep-key-env", Input).value = (
                    ep.api_key_env or ""
                )
                self.query_one("#ep-model", Input).value = (
                    ep.default_model or ""
                )
                self.query_one("#ep-tokenizer", Input).value = (
                    ep.default_tokenizer or ""
                )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-use-suite":
            if self._selected_suite and self._on_select_suite:
                self._on_select_suite(str(self._selected_suite["name"]))
        elif bid == "btn-ep-save":
            self._save_endpoint_from_form()
        elif bid == "btn-ep-del":
            if self._selected_ep:
                self._store.remove(self._selected_ep)
                self._selected_ep = None
                self.refresh_endpoints()
                if hasattr(self.app, "sync_endpoints"):
                    self.app.sync_endpoints()  # type: ignore[attr-defined]
                self.app.notify("Endpoint removed", timeout=1.8)
        elif bid == "btn-ep-probe":
            self._start_probe()
        elif bid == "btn-ep-use":
            ep = next(
                (e for e in self._endpoints if e.name == self._selected_ep),
                None,
            )
            if ep is not None and self._on_select_endpoint:
                self._on_select_endpoint(ep)

    def _save_endpoint_from_form(self) -> None:
        name = self.query_one("#ep-name", Input).value.strip()
        url = self.query_one("#ep-url", Input).value.strip()
        key_env = self.query_one("#ep-key-env", Input).value.strip() or None
        model = self.query_one("#ep-model", Input).value.strip() or None
        tok = self.query_one("#ep-tokenizer", Input).value.strip() or None
        if not name or not url:
            self.app.notify(
                "Endpoint name and URL are required.",
                severity="warning",
            )
            return
        entry = EndpointEntry(
            name=name,
            url=url,
            api_key_env=key_env,
            default_model=model,
            default_tokenizer=tok,
        )
        self._store.upsert(entry)
        self._selected_ep = name
        self.refresh_endpoints()
        if hasattr(self.app, "sync_endpoints"):
            self.app.sync_endpoints()  # type: ignore[attr-defined]
        self.app.notify(f"Saved endpoint '{name}'", timeout=1.8)

    def _start_probe(self) -> None:
        name = self.query_one("#ep-name", Input).value.strip()
        url = self.query_one("#ep-url", Input).value.strip()
        key_env = self.query_one("#ep-key-env", Input).value.strip() or None
        if not url:
            self.app.notify("Enter a URL to probe.", severity="warning")
            return
        self._probe_worker(name or url, url, key_env)

    @work(thread=True)
    def _probe_worker(
        self, name: str, url: str, key_env: Optional[str]
    ) -> None:
        ok, models, msg = probe_endpoint(url, api_key_env=key_env)
        self.app.call_from_thread(
            self._finish_probe, name, url, key_env, ok, models, msg
        )

    def _finish_probe(
        self,
        name: str,
        url: str,
        key_env: Optional[str],
        ok: bool,
        models: List[str],
        msg: str,
    ) -> None:
        existing = next((e for e in self._endpoints if e.name == name), None)
        if existing is not None:
            existing.models = models
            existing.last_status = msg
            if models and not existing.default_model:
                existing.default_model = models[0]
            self._store.upsert(existing)
            self.refresh_endpoints()
            if hasattr(self.app, "sync_endpoints"):
                self.app.sync_endpoints()  # type: ignore[attr-defined]
        self.app.notify(
            f"Probe {name}: {msg}",
            severity="information" if ok else "error",
            timeout=3.0,
        )
