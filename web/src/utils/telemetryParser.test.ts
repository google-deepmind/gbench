import { describe, expect, it } from 'vitest';
import { parseTelemetryLines } from './telemetryParser';

describe('telemetryParser SpecDec milestones and edge cases', () => {
  it('tracks SpecDec pillar, server startup, baseline, out-of-order events, and saved results', () => {
    const mid = parseTelemetryLines(
      [
        "2026-12-01 10:00:01 - gbench.cli - INFO - Auto-detected speculative decoding algorithm 'eagle3' from draft model org/draft via vLLM",
        '2026-12-01 10:00:02 - gbench.cli - INFO - Running Speculative Decoding / MTP benchmark...',
        '2026-12-01 10:00:03 - gbench.runners.specdec - INFO - Running paired autoregressive baseline (no speculative decoding) for concurrencies=[1] before eagle3 pass(es)...',
        '2026-12-01 10:00:05 - gbench.runners.specdec - INFO - Launching managed vLLM server for specdec: vllm serve org/model',
      ],
      'specdec',
    );

    expect(mid.stage.pillar).toBe('specdec');
    expect(mid.stage.serverState).toBe('starting');
    expect(mid.stage.detail).toBe('Starting vLLM');
    expect(mid.completedSuites).toEqual([]);
    expect(mid.milestones.length).toBeGreaterThanOrEqual(4);

    // Preserves Auto-detected algorithm detail when Running SpecDec follows it
    const autoBeforeRun = parseTelemetryLines(
      [
        "2026-12-01 10:00:01 - gbench.cli - INFO - Auto-detected speculative decoding algorithm 'mtp' from draft model org/d via vLLM",
        '2026-12-01 10:00:02 - gbench.cli - INFO - Running Speculative Decoding / MTP benchmark...',
      ],
      'specdec',
    );
    expect(autoBeforeRun.stage.pillar).toBe('specdec');
    expect(autoBeforeRun.stage.detail).toBe('Auto-detected algorithm');

    const done = parseTelemetryLines(
      [
        '2026-12-01 10:00:05 - gbench.runners.specdec - INFO - Launching managed vLLM server for specdec: vllm serve org/model',
        '2026-12-01 10:01:00 - gbench.runners.specdec - INFO - Saved specdec results to /tmp/specdec_model.json',
        '2026-12-01 10:01:01 - gbench.runners.specdec - INFO - Saved specdec results to /tmp/specdec_model.json',
      ],
      'specdec',
    );
    expect(done.stage.pillar).toBe('specdec');
    expect(done.stage.serverState).toBeNull();
    expect(done.stage.detail).toBe('Saved results');
    expect(done.milestones.some((m) => m.level === 'success')).toBe(true);
  });

  it('clears serverState on terminal failure or malformed lines without classifying as eval/quality', () => {
    const failed = parseTelemetryLines(
      [
        '',
        '   malformed line without logger prefix   ',
        '2026-12-01 10:00:05 - gbench.runners.specdec - INFO - Launching managed vLLM server for specdec: vllm serve org/model',
        'specdec for model-a failed: CUDA OOM',
        '2026-12-01 10:00:12 - gbench.cli - ERROR - Failed to start vLLM server on port 8000',
      ],
      'specdec',
    );
    expect(failed.stage.pillar).toBe('specdec');
    expect(failed.stage.serverState).toBeNull();
    expect(failed.errorCount).toBe(2);
    expect(failed.latestError).toContain('Failed to start vLLM server');
    expect(failed.completedSuites).toEqual([]);
  });

  it('preserves non-SpecDec serving and eval telemetry parsing', () => {
    const nonSpecdec = parseTelemetryLines(
      [
        '2026-12-01 10:00:00 - gbench.cli - INFO - Running serving benchmarks (text)',
        '2026-12-01 10:00:02 - gbench.cli - INFO - Running eval: mmlu',
        '2026-12-01 10:00:10 - gbench.cli - INFO - Completed eval: mmlu',
      ],
      'evals',
    );
    expect(nonSpecdec.stage.pillar).toBe('evals');
    expect(nonSpecdec.completedSuites).toEqual(['mmlu']);
  });
});
