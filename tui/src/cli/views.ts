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

// snake_case views of internal objects: the agent contract never leaks
// gbench tui's internal (camelCase) config format.

import type { Endpoint } from "../core/config.ts"
import type { RunSummary, Score } from "../core/runs.ts"

export function endpointView(e: Endpoint, active?: string) {
  return {
    name: e.name,
    base_url: e.baseUrl,
    model: e.model,
    served_model_id: e.servedModelId,
    tokenizer: e.tokenizer,
    tokenizer_source: e.tokenizerSource,
    tokenizer_confidence: e.tokenizerConfidence,
    tokenizer_trust_remote_code: e.tokenizerTrustRemoteCode ?? false,
    provider: e.provider,
    quant: e.quant,
    capabilities: e.capabilities ?? [],
    context_length: e.contextLength,
    parameter_count: e.parameterCount,
    api_key_env: e.apiKeyEnv,
    active: active === undefined ? undefined : e.name === active,
  }
}

export function scoreView(s: Score) {
  return {
    kind: s.kind,
    name: s.name,
    value: s.value,
    unit: s.unit,
    status: s.status,
    leaderboard_comparable: s.comparable,
    leaderboard_comparable_reason: s.comparableReasons,
    scaffold_id: s.scaffoldId,
    subject_id: s.subjectId,
    n: s.n,
    correct: s.correct,
    pillar: s.pillar,
  }
}

export function runView(r: RunSummary, withScores = true) {
  return {
    run_id: r.id,
    started: r.started,
    status: r.status,
    kind: r.kind,
    model: r.model,
    endpoint: r.endpoint,
    quant: r.quant,
    scaffold_ids: r.scaffoldIds,
    subject_ids: r.subjectIds,
    mean_pct_gbtui: r.meanPct,
    valid: r.valid,
    archived: r.archived,
    notes: r.notes,
    tags: r.tags,
    run_dir: r.dir,
    result_dir: r.gbenchDir,
    ...(withScores ? { scores: r.scores.map(scoreView) } : {}),
  }
}
