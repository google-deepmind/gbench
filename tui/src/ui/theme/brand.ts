// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Who makes gBench, as the TUI shows it: header, home, intro.
//
// The logo is a SLOT: LOGO_MARK stays empty until gBench's maintainers provide the approved
// Google DeepMind asset; set it here and LOGO_PLACEHOLDER to false. Nothing else draws a logo.

/** The product, as gBench's README writes it (the command stays `gbench`). */
export const PRODUCT = "gBench"
/** The organisation behind it. */
export const ORG = "Google DeepMind"

/**
 * One-cell mark beside the product name in the header: empty until gBench's maintainers
 * provide the approved asset (the TUI draws no placeholder shape).
 */
export const LOGO_MARK = ""

/** True while there is no approved mark (for reviewers and tests). */
export const LOGO_PLACEHOLDER = true
