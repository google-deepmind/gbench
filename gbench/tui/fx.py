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
"""Truecolor gradients, micro-bars, badges, and CLI syntax highlighting."""

from __future__ import annotations

import shlex
from typing import Optional, Sequence, Tuple

from rich.style import Style
from rich.text import Text

COMPACT_WORDMARK_LINES: Tuple[str, ...] = (
    " ██████╗ ██████╗ ███████╗███╗   ██╗ ██████╗██╗  ██╗",
    "██╔════╝ ██╔══██╗██╔════╝████╗  ██║██╔════╝██║  ██║",
    "██║  ███╗██████╔╝█████╗  ██╔██╗ ██║██║     ███████║",
    "██║   ██║██╔══██╗██╔══╝  ██║╚██╗██║██║     ██╔══██║",
    "╚██████╔╝██████╔╝███████╗██║ ╚████║╚██████╗██║  ██║",
    " ╚═════╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝ ╚═════╝╚═╝  ╚═╝",
)

_BLOCKS = (" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█")


def hex_to_rgb(color: str) -> Tuple[int, int, int]:
    """Parse `#rrggbb` into `(r, g, b)`."""
    raw = color.lstrip("#")
    return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """Format `(r, g, b)` as `#rrggbb`."""
    r, g, b = (max(0, min(255, int(c))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def mix_hex(a: str, b: str, t: float) -> str:
    """Linearly interpolate two hex colors (`t` in `[0, 1]`)."""
    s = max(0.0, min(1.0, t))
    ra, ga, ba = hex_to_rgb(a)
    rb, gb, bb = hex_to_rgb(b)
    return rgb_to_hex(
        (
            round(ra + (rb - ra) * s),
            round(ga + (gb - ga) * s),
            round(ba + (bb - ba) * s),
        )
    )


def sample_gradient(stops: Sequence[str], t: float) -> str:
    """Sample a multi-stop color gradient at `t` in `[0, 1]`."""
    if not stops:
        return "#ffffff"
    if len(stops) == 1:
        return stops[0]
    u = max(0.0, min(1.0, t)) * (len(stops) - 1)
    idx = min(len(stops) - 2, int(u))
    return mix_hex(stops[idx], stops[idx + 1], u - idx)


def gradient_text(
    text: str,
    stops: Sequence[str],
    *,
    bold: bool = False,
) -> Text:
    """Render a string with a smooth horizontal truecolor gradient."""
    out = Text()
    if not text:
        return out
    span = max(1, len(text) - 1)
    for i, ch in enumerate(text):
        color = sample_gradient(stops, i / span)
        out.append(ch, style=Style(color=color, bold=bold))
    return out


def render_compact_wordmark(stops: Sequence[str]) -> Text:
    """Render the 6-line box-art GBENCH wordmark with diagonal gradient."""
    out = Text()
    width = max(len(line) for line in COMPACT_WORDMARK_LINES)
    span = max(1.0, width + len(COMPACT_WORDMARK_LINES) * 1.5)
    for row_idx, line in enumerate(COMPACT_WORDMARK_LINES):
        if row_idx:
            out.append("\n")
        for col_idx, ch in enumerate(line):
            if ch == " ":
                out.append(" ")
            else:
                u = (col_idx + row_idx * 1.5) / span
                color = sample_gradient(stops, u)
                out.append(ch, style=Style(color=color, bold=True))
    return out


def gradient_bar(
    fraction: float,
    width: int,
    stops: Sequence[str],
    track_color: str,
) -> Text:
    """Render a sub-character resolution horizontal bar with gradient fill."""
    frac = max(0.0, min(1.0, fraction))
    total_eighths = round(frac * width * 8)
    full = total_eighths // 8
    rem = total_eighths % 8
    out = Text()
    span = max(1, width - 1)
    for i in range(width):
        if i < full:
            out.append(
                "█", style=Style(color=sample_gradient(stops, i / span))
            )
        elif i == full and rem > 0:
            out.append(
                _BLOCKS[rem],
                style=Style(color=sample_gradient(stops, i / span)),
            )
        else:
            out.append("░", style=Style(color=track_color))
    return out


def score_color(
    value: float,
    good: str,
    warn: str,
    bad: str,
    *,
    lower_is_better: bool = False,
) -> str:
    """Interpolate score color smoothly: bad (<50) -> warn (70) -> good."""
    eff = 100.0 - value if lower_is_better else value
    if eff <= 45.0:
        return bad
    if eff < 72.0:
        return mix_hex(bad, warn, (eff - 45.0) / 27.0)
    if eff < 90.0:
        return mix_hex(warn, good, (eff - 72.0) / 18.0)
    return good


def score_bar_cell(
    value: Optional[float],
    *,
    good: str,
    warn: str,
    bad: str,
    track: str,
    muted: str,
    bar_width: int = 8,
    lower_is_better: bool = False,
) -> Text:
    """Render a formatted percentage with an inline color-coded micro-bar."""
    out = Text()
    if value is None:
        out.append("   -", style=Style(color=muted))
        return out
    col = score_color(
        value, good, warn, bad, lower_is_better=lower_is_better
    )
    out.append(f"{value:5.1f}% ", style=Style(color=col, bold=True))
    frac = max(0.0, min(1.0, value / 100.0))
    out.append_text(gradient_bar(frac, bar_width, [col, col], track))
    return out


def metric_cell(
    value: Optional[float],
    metric_label: str,
    *,
    good: str,
    warn: str,
    bad: str,
    accent: str,
    track: str,
    muted: str,
    bar_width: int = 8,
    scale_max: Optional[float] = None,
    lower_is_better: bool = False,
) -> Text:
    """Format a score cell according to its unit (`%`, `tok/s`, `ms`, etc.)."""
    if "%" in metric_label:
        return score_bar_cell(
            value,
            good=good,
            warn=warn,
            bad=bad,
            track=track,
            muted=muted,
            bar_width=bar_width,
            lower_is_better=lower_is_better,
        )
    out = Text()
    if value is None:
        out.append("   -", style=Style(color=muted))
        return out
    if metric_label == "tok/s":
        out.append(f"{value:6.1f}", style=Style(color=good, bold=True))
        out.append(" tok/s", style=Style(color=muted))
        bar_col = good
    elif metric_label == "ms":
        out.append(f"{value:6.1f}", style=Style(color=accent, bold=True))
        out.append(" ms", style=Style(color=muted))
        bar_col = accent
    elif (
        lower_is_better
        and 0.0 <= value <= 100.0
        and any(
            tok in metric_label.upper()
            for tok in ("WER", "CER", "ASR", "VIOLATION")
        )
    ):
        col = score_color(value, good, warn, bad, lower_is_better=True)
        out.append(f"{value:5.1f}", style=Style(color=col, bold=True))
        out.append(f" {metric_label}", style=Style(color=muted))
        bar_col = col
    else:
        out.append(f"{value:6.2f}", style=Style(color=accent, bold=True))
        if metric_label:
            out.append(f" {metric_label}", style=Style(color=muted))
        bar_col = accent
    if scale_max and scale_max > 0:
        out.append(" ")
        frac = max(0.0, min(1.0, value / scale_max))
        out.append_text(
            gradient_bar(frac, bar_width, [bar_col, bar_col], track)
        )
    return out


def delta_cell(
    delta: Optional[float],
    *,
    good: str,
    bad: str,
    muted: str,
    lower_is_better: bool = False,
) -> Text:
    """Render a directional colored delta badge (`▲ +3.70` / `▼ -1.20`)."""
    out = Text()
    if delta is None:
        out.append("-", style=Style(color=muted))
        return out
    if delta > 0.005:
        col = bad if lower_is_better else good
        out.append(f"▲ +{delta:.2f}", style=Style(color=col, bold=True))
    elif delta < -0.005:
        col = good if lower_is_better else bad
        out.append(f"▼ {delta:.2f}", style=Style(color=col, bold=True))
    else:
        out.append("• 0.00", style=Style(color=muted))
    return out


def status_badge(
    status: str,
    *,
    good: str,
    warn: str,
    bad: str,
    info: str,
    muted: str,
) -> Text:
    """Render a semantic dot + status label."""
    low = (status or "unknown").lower()
    if low in ("success", "succeeded", "completed", "passed", "ok"):
        return Text(f"● {low}", style=Style(color=good, bold=True))
    if low in ("running", "active"):
        return Text(f"◉ {low}", style=Style(color=info, bold=True))
    if low in ("partial", "completed_with_errors", "queued", "paused"):
        label = "partial" if low == "completed_with_errors" else low
        return Text(f"▲ {label}", style=Style(color=warn, bold=True))
    if low in (
        "error",
        "failed",
        "fail",
        "harness_error",
        "verdict_failed",
        "infra_required",
        "cancelled",
        "canceled",
    ):
        return Text(f"✗ {low}", style=Style(color=bad, bold=True))
    return Text(f"◌ {low}", style=Style(color=muted))


def requirement_chips(
    suite: dict,
    *,
    docker_col: str,
    sandbox_col: str,
    tools_col: str,
    gated_col: str,
    net_col: str,
    ok_col: str,
) -> Text:
    """Render compact color-coded requirement chips for a suite."""
    chips: list[Tuple[str, str]] = []
    if suite.get("requires_image"):
        chips.append(("docker", docker_col))
    if suite.get("sandboxed"):
        chips.append(("sandbox", sandbox_col))
    if suite.get("tool_calling"):
        chips.append(("tools", tools_col))
    if suite.get("per_task_network"):
        chips.append(("net", net_col))
    if suite.get("gated"):
        chips.append(("gated", gated_col))
    if suite.get("named_only"):
        chips.append(("named", tools_col))
    if not chips:
        return Text("● standard", style=Style(color=ok_col))

    out = Text()
    for idx, (label, col) in enumerate(chips):
        if idx:
            out.append(" ")
        out.append(f"[{label}]", style=Style(color=col, bold=True))
    return out


def highlight_cli(
    argv: Sequence[str],
    *,
    primary: str,
    accent: str,
    good: str,
    foreground: str,
) -> Text:
    """Syntax-highlight a canonical `gbench ...` command preview."""
    out = Text()
    out.append("$ ", style=Style(color=accent, bold=True))
    out.append("gbench", style=Style(color=primary, bold=True))
    prev_flag = ""
    for raw in argv:
        out.append(" ")
        quoted = shlex.quote(raw)
        if raw.startswith("--") and "=" in raw:
            flag, val = raw.split("=", 1)
            out.append(flag, style=Style(color=accent, bold=True))
            out.append("=", style=Style(color=foreground))
            out.append(shlex.quote(val), style=Style(color=foreground))
            prev_flag = flag
        elif raw.startswith("-"):
            out.append(quoted, style=Style(color=accent, bold=True))
            prev_flag = raw
        elif prev_flag in ("--evals", "--models"):
            out.append(quoted, style=Style(color=good, bold=True))
        else:
            out.append(quoted, style=Style(color=foreground))
    return out
