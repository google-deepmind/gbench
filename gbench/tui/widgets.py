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
"""Bespoke instrument-style widgets for `gbench-tui`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Button, Input, OptionList, Static
from textual.widgets.option_list import Option

from gbench.tui import _package_version
from gbench.tui.fx import (
    gradient_bar,
    gradient_text,
    mix_hex,
)
from gbench.tui.theme import PaletteSpec


def format_results_label(path: Any) -> str:
    """Shorten a results path so the TopBar stays on a single line."""
    text = str(path)
    if len(text) <= 22:
        return f"results: {text}"
    parts = text.rstrip("/").split("/")
    short = "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
    if len(short) > 22:
        short = short[-21:]
    return f"results: …/{short}"


def format_hardware_summary(hw: Dict[str, Any]) -> str:
    """Render a compact one-line hardware summary for the top bar."""
    gpus = int(hw.get("gpus") or 0)
    gpu_model = hw.get("gpu_model")
    if gpus > 0 and gpu_model:
        gpu_part = f"{gpus}x {gpu_model}"
    elif gpus > 0:
        gpu_part = f"{gpus} GPU"
    else:
        gpu_part = "CPU-only"
    cores = hw.get("cpu_cores") or "?"
    ram = hw.get("ram_total_gb")
    ram_part = f"{ram:.0f} GB RAM" if isinstance(ram, (int, float)) else ""
    docker_part = "● Docker" if hw.get("docker") else "○ No Docker"
    parts = [gpu_part, f"{cores} cores", ram_part, docker_part]
    return "  ·  ".join(p for p in parts if p)


def _ram_usage_fraction(hw: Dict[str, Any]) -> float:
    total = hw.get("ram_total_gb")
    avail = hw.get("ram_available_gb")
    if (
        isinstance(total, (int, float))
        and isinstance(avail, (int, float))
        and total > 0
    ):
        return max(0.0, min(1.0, (total - avail) / total))
    return 0.0


class TopBar(Widget):
    """Instrument header with gradient brand, telemetry, and glowing rule."""

    def __init__(
        self,
        *,
        hardware_text: str,
        results_label: str,
        palette: PaletteSpec,
        read_only: bool = False,
    ) -> None:
        super().__init__()
        self._hardware_text = hardware_text
        self._results_label = results_label
        self._palette = palette
        self._read_only = read_only

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar-row"):
            yield Static(id="topbar-brand")
            yield Static(self._hardware_text, id="topbar-meta")
            yield Static(id="topbar-right")

    def on_mount(self) -> None:
        self._render_all()

    def _render_all(self) -> None:
        p = self._palette
        brand = Text()
        brand.append("◆ ", style=Style(color=p.theme.primary, bold=True))
        brand.append_text(
            gradient_text("gBench", p.brand_grad, bold=True)
        )
        brand.append(
            f" v{_package_version()}",
            style=Style(color=p.theme.secondary or p.theme.primary),
        )
        self.query_one("#topbar-brand", Static).update(brand)
        meta = Text()
        hw_str = self._hardware_text
        if "● Docker" in hw_str:
            head, tail = hw_str.split("● Docker", 1)
            meta.append(head)
            meta.append(
                "● Docker",
                style=Style(color=p.theme.success or "#3FB950", bold=True),
            )
            meta.append(tail)
        elif "○ No Docker" in hw_str:
            head, tail = hw_str.split("○ No Docker", 1)
            meta.append(head)
            meta.append(
                "○ No Docker",
                style=Style(color=p.theme.warning or "#D29922"),
            )
            meta.append(tail)
        else:
            meta.append(hw_str)
        self.query_one("#topbar-meta", Static).update(meta)

        right = Text()
        if self._read_only:
            right.append(
                "READ-ONLY",
                style=Style(
                    color=p.theme.warning or "#D29922",
                    bold=True,
                ),
            )
            right.append(" │ ", style=Style(color=p.rule_dim))
        right.append(
            self._results_label,
            style=Style(color=p.theme.secondary or p.theme.primary),
        )
        right.append(" │ ", style=Style(color=p.rule_dim))
        right.append(
            f"{p.label.upper()}",
            style=Style(color=p.theme.primary, bold=True),
        )
        self.query_one("#topbar-right", Static).update(right)

    def update_status(
        self,
        *,
        hardware_text: str | None = None,
        results_label: str | None = None,
        palette: PaletteSpec | None = None,
        read_only: bool | None = None,
    ) -> None:
        if hardware_text is not None:
            self._hardware_text = hardware_text
        if results_label is not None:
            self._results_label = results_label
        if palette is not None:
            self._palette = palette
        if read_only is not None:
            self._read_only = read_only
        if self.is_mounted:
            self._render_all()


class KeycapFooter(Widget):
    """Raised keycap shortcuts on the left, live RAM gradient bar on right."""

    SHORTCUTS: Tuple[Tuple[str, str], ...] = (
        ("1-5", "views"),
        ("/", "search"),
        ("f", "zoom"),
        ("^K", "palette"),
        ("t", "theme"),
        ("r", "refresh"),
        ("?", "help"),
        ("q", "quit"),
    )

    def __init__(
        self,
        *,
        hardware: Dict[str, Any],
        palette: PaletteSpec,
    ) -> None:
        super().__init__()
        self._hardware = hardware
        self._palette = palette

    def compose(self) -> ComposeResult:
        with Horizontal(id="footer-row"):
            yield Static(id="footer-keys")
            yield Static(id="footer-telemetry")

    def on_mount(self) -> None:
        self.refresh_footer()

    def set_palette(self, palette: PaletteSpec) -> None:
        self._palette = palette
        if self.is_mounted:
            self.refresh_footer()

    def set_hardware(self, hardware: Dict[str, Any]) -> None:
        self._hardware = hardware
        if self.is_mounted:
            self.refresh_footer()

    def refresh_footer(self) -> None:
        p = self._palette
        t = p.theme
        keys = Text()
        for idx, (cap, label) in enumerate(self.SHORTCUTS):
            if idx:
                keys.append("  ")
            keys.append(
                f" {cap} ",
                style=Style(
                    color=t.foreground,
                    bgcolor=p.keycap_bg,
                    bold=True,
                ),
            )
            label_col = mix_hex(
                t.foreground or "#ffffff", t.background or "#000000", 0.42
            )
            keys.append(f" {label}", style=Style(color=label_col))
        self.query_one("#footer-keys", Static).update(keys)

        mem = _ram_usage_fraction(self._hardware)
        telem = Text()
        telem.append(
            f"gbench {_package_version()}",
            style=Style(color=t.secondary or t.primary),
        )
        telem.append("  ·  ", style=Style(color=p.rule_dim))
        telem.append(
            f"RAM {round(mem * 100):2d}% ",
            style=Style(color=t.foreground, bold=True),
        )
        telem.append_text(gradient_bar(mem, 10, p.bar_grad, p.rule_dim))
        self.query_one("#footer-telemetry", Static).update(telem)


class HelpModal(ModalScreen[None]):
    """Keyboard shortcut and palette reference overlay."""

    BINDINGS = [
        ("escape", "dismiss_modal", "Close"),
        ("?", "dismiss_modal", "Close"),
        ("q", "dismiss_modal", "Close"),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="help-dialog"):
            yield Static("◆ gBench TUI: Keyboard Reference", id="help-title")
            yield Static(
                "1  Dashboard        Live master-detail runs & host strip\n"
                "2  New Run          Canonical CLI builder & preflight\n"
                "3  Live Queue       Progress, causes & redacted logs\n"
                "4  Results          Score bars, compare & Markdown export\n"
                "5  Suites           Canonical eval suites & endpoints\n\n"
                "/  Search           Focus filter in the active view\n"
                "f  Zoom             Maximize active detail/log panel\n"
                "^K / :  Palette     Quick-jump to suites, runs & actions\n"
                "c / x / d           Compare / clear / delete in Results\n"
                "t  Toggle theme     Switch dark/light (persisted)\n"
                "r  Refresh          Rescan runs, queue & host/Docker\n"
                "?  Help             Toggle this overlay\n"
                "q  Quit             Exit gbench-tui cleanly",
                classes="muted",
            )
            yield Button("Close (Esc)", id="help-close", variant="primary")

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "help-close":
            self.dismiss(None)


class ConfirmModal(ModalScreen[bool]):
    """Reusable confirmation dialog for destructive actions."""

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
        ("n", "cancel", "Cancel"),
        ("y", "confirm", "Confirm"),
    ]

    def __init__(
        self,
        *,
        title: str,
        message: str,
        confirm_label: str = "Delete",
    ) -> None:
        super().__init__()
        self._title = title
        self._message = message
        self._confirm_label = confirm_label

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-dialog"):
            yield Static(self._title, id="confirm-title")
            yield Static(self._message, classes="muted", markup=False)
            with Horizontal(classes="action-row"):
                yield Button(
                    self._confirm_label,
                    id="confirm-yes",
                    variant="error",
                )
                yield Button("Cancel (Esc)", id="confirm-no")

    def action_cancel(self) -> None:
        self.dismiss(False)

    def action_confirm(self) -> None:
        self.dismiss(True)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "confirm-yes":
            self.dismiss(True)
        elif event.button.id == "confirm-no":
            self.dismiss(False)


class TraceModal(ModalScreen[None]):
    """Scrollable inspector for a suite's error details and sample traces."""

    BINDINGS = [
        ("escape", "dismiss_modal", "Close"),
        ("q", "dismiss_modal", "Close"),
    ]

    def __init__(
        self,
        *,
        title: str,
        summary: str,
        traces: Sequence[Dict[str, Any]],
    ) -> None:
        super().__init__()
        self._title = title
        self._summary = summary
        self._traces = list(traces)

    def compose(self) -> ComposeResult:
        lines: list[str] = [self._summary]
        if self._traces:
            lines.append(
                f"\nSample traces (showing {len(self._traces)}):"
            )
            for idx, tr in enumerate(self._traces, start=1):
                ok = tr.get("is_correct")
                mark = (
                    "✓" if ok is True else ("✗" if ok is False else "•")
                )
                cat = tr.get("category") or ""
                status = tr.get("status") or ""
                gold = tr.get("gold_answer")
                pred = tr.get("predicted") or tr.get("strict_match")
                head = f"\n[{idx}] {mark} {status}"
                if cat:
                    head += f" · {cat}"
                lines.append(head)
                if gold is not None or pred is not None:
                    lines.append(f"  gold={gold!r}  pred={pred!r}")
                if tr.get("error"):
                    lines.append(f"  error: {tr['error']}")
                resp = str(tr.get("response_text") or "").strip()
                if resp:
                    lines.append(f"  reply: {resp[:240]}")
                reas = str(tr.get("reasoning") or "").strip()
                if reas:
                    lines.append(f"  think: {reas[:200]}")
        else:
            lines.append("\nNo sample_traces saved for this entry.")

        with Vertical(id="trace-dialog"):
            yield Static(self._title, id="trace-title")
            with VerticalScroll(id="trace-scroll"):
                yield Static(
                    "\n".join(lines),
                    id="trace-body",
                    markup=False,
                )
            yield Button("Close (Esc)", id="trace-close", variant="primary")

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "trace-close":
            self.dismiss(None)


class CommandPaletteModal(ModalScreen[Optional[Tuple[str, str]]]):
    """Quick keyboard palette (`Ctrl+K` / `:`) for suites, runs, actions."""

    BINDINGS = [
        ("escape", "dismiss_modal", "Close"),
    ]

    def __init__(
        self,
        items: Sequence[Tuple[str, str, str]],
    ) -> None:
        """Initialize with `(kind, value, display_label)` entries."""
        super().__init__()
        self._items: List[Tuple[str, str, str]] = list(items)
        self._filtered: List[Tuple[str, str, str]] = list(items)

    def compose(self) -> ComposeResult:
        with Vertical(id="cmd-palette-dialog"):
            yield Static("◆ Command Palette", id="cmd-palette-title")
            yield Input(
                placeholder="Type suite, run ID, endpoint, or action...",
                id="cmd-palette-input",
            )
            yield OptionList(id="cmd-palette-list")

    def on_mount(self) -> None:
        self._rebuild("")
        self.query_one("#cmd-palette-input", Input).focus()

    def _rebuild(self, query: str) -> None:
        q = query.strip().lower()
        olist = self.query_one("#cmd-palette-list", OptionList)
        olist.clear_options()
        matched: List[Tuple[str, str, str]] = []
        for kind, val, label in self._items:
            hay = f"{kind} {val} {label}".lower()
            if not q or all(tok in hay for tok in q.split()):
                matched.append((kind, val, label))
                if len(matched) >= 40:
                    break
        self._filtered = matched
        if not matched:
            olist.add_option(Option("No matching commands", disabled=True))
            return
        for idx, (kind, _val, label) in enumerate(matched):
            row = Text()
            row.append(
                f"{kind:<8} ",
                style=Style(bold=True, dim=(kind == "suite")),
            )
            row.append(label)
            olist.add_option(Option(row, id=str(idx)))
        olist.highlighted = 0

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "cmd-palette-input":
            self._rebuild(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "cmd-palette-input":
            return
        olist = self.query_one("#cmd-palette-list", OptionList)
        idx = olist.highlighted
        if idx is not None and 0 <= idx < len(self._filtered):
            kind, val, _ = self._filtered[idx]
            self.dismiss((kind, val))
        else:
            self.dismiss(None)

    def on_key(self, event: Any) -> None:
        if event.key in ("down", "up"):
            olist = self.query_one("#cmd-palette-list", OptionList)
            if event.key == "down":
                olist.action_cursor_down()
            else:
                olist.action_cursor_up()
            event.stop()

    def on_option_list_option_selected(
        self, event: OptionList.OptionSelected
    ) -> None:
        if event.option_list.id != "cmd-palette-list":
            return
        if event.option.id is not None:
            idx = int(event.option.id)
            if 0 <= idx < len(self._filtered):
                kind, val, _ = self._filtered[idx]
                self.dismiss((kind, val))

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)


class PromptModal(ModalScreen[Optional[str]]):
    """Single-field text prompt modal for naming saved configs/endpoints."""

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
    ]

    def __init__(
        self,
        *,
        title: str,
        placeholder: str = "",
        initial: str = "",
        confirm_label: str = "Save",
    ) -> None:
        super().__init__()
        self._title = title
        self._placeholder = placeholder
        self._initial = initial
        self._confirm_label = confirm_label

    def compose(self) -> ComposeResult:
        with Vertical(id="prompt-dialog"):
            yield Static(self._title, id="prompt-title")
            yield Input(
                value=self._initial,
                placeholder=self._placeholder,
                id="prompt-input",
            )
            with Horizontal(classes="action-row"):
                yield Button(
                    self._confirm_label,
                    id="prompt-ok",
                    variant="primary",
                )
                yield Button("Cancel (Esc)", id="prompt-cancel")

    def on_mount(self) -> None:
        self.query_one("#prompt-input", Input).focus()

    def _submit(self) -> None:
        val = self.query_one("#prompt-input", Input).value.strip()
        self.dismiss(val or None)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "prompt-input":
            self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "prompt-ok":
            self._submit()
        elif event.button.id == "prompt-cancel":
            self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)
