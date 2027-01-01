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

import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { fetchRunTraces } from '../api/client';
import { TraceInspector } from './TraceInspector';

vi.mock('../api/client', () => ({ fetchRunTraces: vi.fn() }));

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

/** The badge of each trace, in order; null where there is none. */
async function badges(
  traces: Array<Record<string, unknown>>,
  suite = 'gsm8k',
): Promise<Array<string | null>> {
  vi.mocked(fetchRunTraces).mockResolvedValue({
    run_id: 'run', suite, total: traces.length, offset: 0, limit: 20,
    traces: traces.map((trace, i) => ({ sample_idx: i, ...trace })),
  });
  render(<TraceInspector runId="run" suite={suite} onClose={() => {}} />);
  const labels = await screen.findAllByText(/^Sample #/);
  return labels.map((label) => label.nextElementSibling?.textContent ?? null);
}

describe('TraceInspector verdict badge', () => {
  it('reads is_correct, the field eval suites save', async () => {
    expect(await badges([
      { is_correct: true, status: 'OK' },
      { is_correct: false, status: 'OK' },
    ])).toEqual(['PASS', 'FAIL']);
  });

  it('marks samples left out of the accuracy as not scored', async () => {
    expect(await badges([
      {
        is_correct: false, status: 'FAILED', scoring_excluded: true,
        harness_error: { kind: 'endpoint_failure', detail: 'HTTP 500' },
      },
      { is_correct: false, judge_grade: 'JUDGE_OUTAGE' },
    ])).toEqual(['NOT SCORED', 'NOT SCORED']);
  });

  it('keeps FAIL for a wrong answer whose status is FAILED', async () => {
    expect(await badges([{ is_correct: false, status: 'FAILED' }], 'lcb')).toEqual(['FAIL']);
  });

  it.each([
    'covost2',
    'fleurs_asr',
    'i18n_translate',
    'librispeech_asr',
    'mrcr',
    'mtob',
    'omnidocbench',
    'spoken_squad',
    't_eval',
  ])(
    'gives no verdict for %s, which uses corpus or continuous scoring',
    async (suite) => {
      expect(await badges([
        { is_correct: false, status: 'OK' },
        { is_correct: false, status: 'FAILED', scoring_excluded: true },
      ], suite)).toEqual([null, 'NOT SCORED']);
    },
  );

  it.each(['SPOKEN_SQUAD', 'LibriSpeech_ASR', 'CoVoST2', 'MRCR', 'OmniDocBench', 'I18N_TRANSLATE'])(
    'matches non-binary suite names case-insensitively (%s)',
    async (suite) => {
      expect(await badges([
        { is_correct: true, status: 'OK' },
        { is_correct: false, status: 'OK' },
      ], suite)).toEqual([null, null]);
    },
  );

  it('still reads ok, correct and passed, and shows no badge without a verdict', async () => {
    expect(await badges([
      { ok: true }, { correct: false }, { passed: true }, { response_text: 'hi' },
    ])).toEqual(['PASS', 'FAIL', 'PASS', null]);
  });
});
