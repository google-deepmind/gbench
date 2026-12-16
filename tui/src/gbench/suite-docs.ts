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

// What each gbench suite measures, from gbench's own notes
// (docs/evals/<suite>.md): its opening paragraph and how it is scored,
// embedded at bundle time (scripts/gen-assets.ts). The whole note is a link
// away; the metrics a run recorded are in its results (Metrics screen).

import { SUITE_NOTES } from "../assets.ts"

export interface SuiteDoc {
  name: string
  /** The note's opening paragraph (markdown: **bold**, `code`). */
  summary: string
  /** How the suite is scored, when the note says it in a sentence or a section. */
  scoring?: string
  /** The whole note in gbench's repository. */
  url: string
}

export const DOCS_URL = "https://github.com/google-deepmind/gbench/blob/main/docs/evals"

export const SUITE_DOCS: Record<string, SuiteDoc> = Object.fromEntries(
  Object.entries(SUITE_NOTES).map(([name, n]) => [name, { name, summary: n.summary, scoring: n.scoring, url: `${DOCS_URL}/${name}.md` }]),
)

export function suiteDoc(name: string): SuiteDoc | undefined {
  return SUITE_DOCS[name]
}

/** The markdown of a note as plain text (for the terminal). */
export function plain(md: string): string {
  return md.replace(/\*\*([^*]+)\*\*/g, "$1").replace(/`([^`]+)`/g, "$1")
}
