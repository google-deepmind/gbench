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
"""Curated dark (GDM) and light (Paper) palettes for `gbench-tui`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from textual.theme import Theme


@dataclass(frozen=True)
class PaletteSpec:
    """Textual theme paired with gradient stops and semantic colors."""

    key: str
    label: str
    theme: Theme
    brand_grad: Tuple[str, ...]
    bar_grad: Tuple[str, ...]
    pillar_colors: Tuple[str, ...]
    rule_dim: str
    keycap_bg: str


PALETTE_SPECS: Tuple[PaletteSpec, ...] = (
    PaletteSpec(
        key="gdm",
        label="Dark",
        theme=Theme(
            name="gbench-gdm",
            primary="#38BDF8",
            secondary="#7D8FA8",
            accent="#60A5FA",
            foreground="#E6EDF3",
            background="#090B0E",
            surface="#10141B",
            panel="#161C26",
            boost="#232D3F",
            success="#3FB950",
            warning="#D29922",
            error="#F85149",
            dark=True,
        ),
        brand_grad=("#0284C7", "#38BDF8", "#7DD3FC", "#BAE6FD"),
        bar_grad=("#38BDF8", "#60A5FA", "#3FB950"),
        pillar_colors=(
            "#38BDF8",
            "#60A5FA",
            "#7DD3FC",
            "#818CF8",
            "#94A3B8",
            "#67E8F9",
            "#93C5FD",
            "#A5B4FC",
            "#64748B",
        ),
        rule_dim="#232D3F",
        keycap_bg="#1B2332",
    ),
    PaletteSpec(
        key="paper",
        label="Light",
        theme=Theme(
            name="gbench-paper",
            primary="#0969DA",
            secondary="#57606A",
            accent="#0E7490",
            foreground="#1F2328",
            background="#F6F8FA",
            surface="#FFFFFF",
            panel="#EDF1F7",
            boost="#D0D7DE",
            success="#1A7F37",
            warning="#9A6700",
            error="#CF222E",
            dark=False,
        ),
        brand_grad=("#0550AE", "#0969DA", "#0E7490"),
        bar_grad=("#0969DA", "#0E7490", "#1A7F37"),
        pillar_colors=(
            "#0969DA",
            "#0E7490",
            "#2563EB",
            "#4F46E5",
            "#475569",
            "#0284C7",
            "#3B82F6",
            "#6366F1",
            "#64748B",
        ),
        rule_dim="#D0D7DE",
        keycap_bg="#E2E8F0",
    ),
)

GBENCH_DARK = PALETTE_SPECS[0].theme
GBENCH_LIGHT = PALETTE_SPECS[1].theme

ALL_THEMES: Tuple[Theme, ...] = tuple(spec.theme for spec in PALETTE_SPECS)

_BY_NAME: Dict[str, PaletteSpec] = {
    spec.theme.name: spec for spec in PALETTE_SPECS
}

THEME_ALIASES: Dict[str, str] = {
    "dark": GBENCH_DARK.name,
    "light": GBENCH_LIGHT.name,
    "gdm": GBENCH_DARK.name,
    "paper": GBENCH_LIGHT.name,
    GBENCH_DARK.name: GBENCH_DARK.name,
    GBENCH_LIGHT.name: GBENCH_LIGHT.name,
}


def resolve_theme_name(name: str) -> str:
    """Map CLI theme alias (`dark`/`light`) to a registered theme name."""
    return THEME_ALIASES.get(name, GBENCH_DARK.name)


def palette_for(theme_name: str) -> PaletteSpec:
    """Return the `PaletteSpec` matching a registered theme name or alias."""
    resolved = resolve_theme_name(theme_name)
    return _BY_NAME.get(resolved, PALETTE_SPECS[0])


def cycle_theme(current_name: str, step: int = 1) -> PaletteSpec:
    """Toggle between dark and light palettes."""
    names = [spec.theme.name for spec in PALETTE_SPECS]
    try:
        idx = names.index(current_name)
    except ValueError:
        idx = 0
    return PALETTE_SPECS[(idx + step) % len(PALETTE_SPECS)]
