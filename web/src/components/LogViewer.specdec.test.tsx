import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import { LogViewer } from './LogViewer';
import * as client from '../api/client';
import { createDefaultJobSpec } from '../utils/cliPreview';
import type { JobSummary, RunDetail } from '../types/gbench';

vi.mock('../api/client', () => ({
  fetchRunDetail: vi.fn(),
  streamJobLogs: vi.fn(),
}));

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

function makeSpecDecJob(): JobSummary {
  return {
    id: 'job-specdec-1',
    status: 'running',
    priority: 1,
    position: 0,
    mode: 'specdec',
    spec: createDefaultJobSpec('specdec'),
    argv: ['--specdec-only'],
    results_dir: '/tmp/results',
    run_id: 'run-specdec-1',
    pid: 1234,
    pgid: 1234,
    exit_code: null,
    error: null,
    gcs_status: null,
    gcs_uri: null,
    created_at: '2026-12-01T00:00:00Z',
    started_at: '2026-12-01T00:00:01Z',
    finished_at: null,
    lease: null,
    progress: { completed: 1, total: 4, phase: 'running specdec', unit: 'models' },
  };
}

describe('LogViewer SpecDec partial result cards', () => {
  it('handles complete, zero, missing, NaN, failed, withheld, and duplicate SpecDec results cleanly', async () => {
    vi.mocked(client.streamJobLogs).mockResolvedValue(undefined);
    const detail: RunDetail = {
      run_id: 'run-specdec-1',
      source: 'local',
      local_path: '/tmp/results/run-specdec-1',
      gcs_prefix: null,
      host: 'h1',
      started_at: '2026-12-01T00:00:00Z',
      gbench_commit: 'abc1234',
      models: ['m1', 'm2', 'm3', 'm4', 'm5'],
      tags: [],
      benchmark_mode: 'specdec',
      files: [],
      metadata: null,
      summary: {
        models: [
          {
            benchmark_type: 'specdec',
            model_short: 'should-not-duplicate',
            specdec_config: { algorithm: 'eagle3', draft_length: 3, concurrency: 1 },
            overall: { output_tok_s: 999.9 },
          },
        ],
        failures: [],
      },
      results: [
        {
          benchmark_type: 'specdec',
          model_short: 'm1',
          specdec_config: { algorithm: 'eagle3', draft_length: 3, concurrency: 1 },
          overall: { output_tok_s: 142.3, mean_acceptance_length: 2.65 },
          speedup: { output_tok_s_speedup: 1.85 },
        },
        // Duplicate of m1 should be deduplicated
        {
          benchmark_type: 'specdec',
          model_short: 'm1',
          specdec_config: { algorithm: 'eagle3', draft_length: 3, concurrency: 1 },
          overall: { output_tok_s: 142.3, mean_acceptance_length: 2.65 },
          speedup: { output_tok_s_speedup: 1.85 },
        },
        // Explicit zero tok/s renders 0.0 tok/s
        {
          benchmark_type: 'specdec',
          model_short: 'm-zero',
          specdec_config: { algorithm: 'ngram', draft_length: 2, concurrency: 1 },
          overall: { output_tok_s: 0, mean_acceptance_length: null },
        },
        // Null/NaN missing metrics show dash, never 0.0 tok/s
        {
          benchmark_type: 'specdec',
          model_short: 'm2',
          specdec_config: { algorithm: 'mtp', draft_length: 3, concurrency: 1 },
          overall: {
            output_tok_s: Number.NaN,
            mean_acceptance_length: null,
          },
        },
        // Failed with error details
        {
          benchmark_type: 'specdec',
          model_short: 'm3',
          specdec_config: { algorithm: 'eagle3', draft_length: 5, concurrency: 4 },
          failed: true,
          error: 'OOM during eagle3',
        },
        // Failed by status without error details
        {
          benchmark_type: 'specdec',
          model_short: 'm-status-fail',
          specdec_config: { algorithm: 'dspark', draft_length: 4, concurrency: 2 },
          status: 'error',
        },
        // Withheld metric
        {
          benchmark_type: 'specdec',
          model_short: 'm4',
          specdec_config: { algorithm: 'dflash', draft_length: 4, concurrency: 1 },
          accuracy_withheld_reason: 'Withheld due to incomplete warmup',
        },
      ],
    };
    vi.mocked(client.fetchRunDetail).mockResolvedValue(detail);

    render(<LogViewer job={makeSpecDecJob()} />);

    expect(await screen.findByText('SpecDec · eagle3 · γ=3 · c=1')).toBeTruthy();
    expect(screen.getAllByText('142.3 tok/s')).toHaveLength(1);
    expect(screen.getByText('1.85×')).toBeTruthy();
    expect(screen.getByText('τ 2.65')).toBeTruthy();

    // Zero throughput displays 0.0 tok/s whereas NaN/missing displays dash
    expect(screen.getByText('0.0 tok/s')).toBeTruthy();
    expect(screen.getByText('SpecDec · mtp · γ=3 · c=1')).toBeTruthy();
    expect(screen.getByText('—')).toBeTruthy();

    // Failed cards distinguish available vs absent error message, withheld stays distinct
    const failedBadges = screen.getAllByText('failed');
    expect(failedBadges).toHaveLength(2);
    expect(failedBadges[0].getAttribute('title')).toBe('OOM during eagle3');
    expect(failedBadges[1].getAttribute('title')).toBe('Failed');
    expect(screen.getByText('— (withheld)')).toBeTruthy();

    // Summary is not duplicated when results.length > 0
    expect(screen.queryByText(/should-not-duplicate/)).toBeNull();
  });
});
