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

// Every screen by name (static imports, so the bundle carries them all).

import type { Screen } from "../state.ts"

export const screens: Record<string, () => Promise<Screen>> = {
  live: async () => (await import("./live.ts")).default(),
  endpoints: async () => (await import("./endpoints.ts")).default(),
  results: async () => (await import("./results.ts")).default(),
  leaderboard: async () => (await import("./leaderboard.ts")).default(),
  suites: async () => (await import("./suites.ts")).default(),
  metrics: async () => (await import("./metrics.ts")).default(),
  hfmem: async () => (await import("./hfmem.ts")).default(),
  data: async () => (await import("./data.ts")).default(),
  settings: async () => (await import("./settings.ts")).default(),
  run: async () => (await import("./run.ts")).default(),
}
