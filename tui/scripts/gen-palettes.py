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

# Usage: python3 -I scripts/gen-palettes.py <path to gbench-tui checkout> > src/ui/theme/palettes.ts
import importlib.util
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "../gbench-tui"
spec = importlib.util.spec_from_file_location("theme", os.path.join(root, "src/gbtui/theme.py"))
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
hx = lambda c: "#%02x%02x%02x" % t.xterm_rgb(c)
SLOTS = ["NAVY","DEEP","BLUE","CYAN","SKY","VIOLET","PURPLE","ICE","PINK","PALE","CORAL","MIST","GREEN","GREEN_BRIGHT","YELLOW","GOLD","RED","RED_SOFT","INK","BAR","BAR_ALT","SEL","RULE","RULE_DIM","DIM","MUTED","SOFT","LIGHT"]
LISTS = ["GRADIENT","BRAND_GRAD","WAVE_GRAD","MENU_COLORS","PILLAR_COLORS"]
out = {}
for name in t.THEME_ORDER:
    th = t.THEMES[name]
    out[name] = {"label": th["label"], "desc": th["desc"], "slots": {s.lower(): hx(th[s]) for s in SLOTS}, **{l.lower(): [hx(c) for c in th[l]] for l in LISTS}, "web": {k: v.lower() for k, v in th["HEX"].items()}}
print("// Generated from gbench-tui's 17 palettes (xterm-256 slots converted to truecolor).")
print("// Regenerate with scripts/gen-palettes.py; edit the hex values freely.\n")
print("export interface PaletteData {\n  label: string\n  desc: string\n  slots: Record<string, string>\n  gradient: string[]\n  brand_grad: string[]\n  wave_grad: string[]\n  menu_colors: string[]\n  pillar_colors: string[]\n  web: Record<string, string>\n}\n")
print("export const THEME_ORDER = " + json.dumps(list(t.THEME_ORDER)) + " as const\n")
print("export type ThemeName = (typeof THEME_ORDER)[number]\n")
print("export const PALETTES: Record<ThemeName, PaletteData> = " + json.dumps(out, indent=2))
print("\nexport const WORDMARK = " + json.dumps(t.WORDMARK, ensure_ascii=False, indent=2))
