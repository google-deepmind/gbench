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

// gbench exit codes (docs/results.md):
//   0  every planned pillar produced its result
//   1  a model verdict failed (the Golden Set has failing cases)
//   2  a harness error, not a verdict on the model (it outranks 1)

export type Outcome = "ok" | "verdict_failed" | "harness_error" | "cancelled" | "unknown"

export interface ExitInfo {
  outcome: Outcome
  /** One line a person can read. */
  label: string
  /** Whether the run produced a verdict about the model at all. */
  isVerdict: boolean
}

export function interpretExit(code: number | null, signal: string | null = null, cancelled = false): ExitInfo {
  if (cancelled) return { outcome: "cancelled", label: "cancelled", isVerdict: false }
  if (code === 0) return { outcome: "ok", label: "every planned pillar produced its result", isVerdict: true }
  if (code === 1) return { outcome: "verdict_failed", label: "model verdict failed (Golden Set failing cases)", isVerdict: true }
  if (code === 2) return { outcome: "harness_error", label: "harness error, not a verdict on the model", isVerdict: false }
  if (signal) return { outcome: "cancelled", label: `stopped by ${signal}`, isVerdict: false }
  return { outcome: "unknown", label: `gbench exited with code ${code}`, isVerdict: false }
}
