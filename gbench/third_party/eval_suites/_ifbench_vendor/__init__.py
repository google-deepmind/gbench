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
# Vendored from allenai/IFBench at commit 36e538d6c7fd293a810c662db36f2e359f87855d
# (Apache-2.0): evaluation_lib.py, and instructions.py, instructions_util.py and
# instructions_registry.py of its package `ifbench`. Do NOT edit the checkers. What differs:
# - Imports are relative, and nothing is downloaded or written at import: upstream makes a
#   folder for NLTK's data beside the package and fills it (the ifbench suite checks for the
#   data instead).
# - instructions_util.py takes WORD_LIST from _ifeval_vendor, which has the same list, and has
#   no LANGUAGE_CODES, which only IFEval's checkers use.
# - instructions_registry.py lists the 58 constraints of IFBench without the 25 of IFEval.
# IFBench: Pyatkin et al., 2025 (arXiv:2507.02833).
