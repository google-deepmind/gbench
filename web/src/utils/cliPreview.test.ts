import { describe, expect, it } from 'vitest';
import {
  buildCliTokens,
  clientSideSpecWarnings,
  createDefaultJobSpec,
  sanitizeSpecForMode,
} from './cliPreview';

describe('cliPreview SpecDec sanitization and validation', () => {
  it('preserves specdec mode and valid fields while clearing incompatible modes', () => {
    const sanitized = sanitizeSpecForMode({
      ...createDefaultJobSpec('specdec'),
      specdec_algorithm: 'eagle3',
      draft_model: 'org/draft-eagle3',
      draft_length: [3, 5],
      specdec_dataset: 'speed',
      specdec_speed_split: 'throughput_8k',
      specdec_concurrency: [1, 4],
      specdec_max_output_tokens: 2048,
      specdec_limit: 25,
      specdec_warmup: 4,
      specdec_verify_golden: true,
      specdec_no_baseline: true,
      tp_size: 4,
      ep_size: 2,
      eval_thinking: true,
      campaigns: ['agentic'],
      evals: ['mmlu'],
      golden_tasks: ['t1'],
      scenarios: ['s1'],
      quality_only: true,
      evals_only: true,
      golden_only: true,
    });

    expect(sanitized.mode).toBe('specdec');
    expect(sanitized.quality_only).toBe(false);
    expect(sanitized.golden_only).toBe(false);
    expect(sanitized.evals_only).toBe(false);
    expect(sanitized.eval_thinking).toBe(false);
    expect(sanitized.campaigns).toEqual([]);
    expect(sanitized.evals).toEqual([]);
    expect(sanitized.golden_tasks).toEqual([]);
    expect(sanitized.scenarios).toEqual([]);
    expect(sanitized.specdec_algorithm).toBe('eagle3');
    expect(sanitized.draft_model).toBe('org/draft-eagle3');
    expect(sanitized.draft_length).toEqual([3, 5]);
    expect(sanitized.specdec_dataset).toBe('speed');
    expect(sanitized.specdec_speed_split).toBe('throughput_8k');
    expect(sanitized.specdec_random_isl).toBeNull();
    expect(sanitized.specdec_concurrency).toEqual([1, 4]);
    expect(sanitized.specdec_limit).toBe(25);
    expect(sanitized.tp_size).toBe(4);
    expect(sanitized.ep_size).toBe(2);

    const tokens = buildCliTokens(sanitized);
    expect(tokens).toContain('--specdec-only');
    expect(tokens).not.toContain('--quality-only');
    expect(tokens).toContain('--specdec-dataset=speed');
    expect(tokens).toContain('--specdec-speed-split=throughput_8k');
    expect(tokens).toContain('--specdec-limit=25');
    expect(tokens).toContain('--specdec-verify-golden');
    expect(tokens).toContain('--specdec-no-baseline');
    expect(tokens).toContain('--tp-size=4');
    expect(tokens).toContain('--ep-size=2');
  });

  it.each(['performance', 'quality', 'golden', 'evals'] as const)(
    'switches %s -> specdec cleanly without stale mode fields',
    (sourceMode) => {
      const sourceSpec = {
        ...createDefaultJobSpec(sourceMode),
        scenarios: ['scen-a'],
        gemmaclaw_commit: 'deadbeef',
        campaigns: ['decode-heavy' as const],
        stress_test: true,
        evals: ['mmlu'],
        evals_only: sourceMode === 'evals',
        golden_tasks: ['task-1'],
        golden_only: sourceMode === 'golden',
        quality_only: sourceMode === 'quality',
        eval_thinking: true,
      };
      const next = sanitizeSpecForMode({ ...sourceSpec, mode: 'specdec' });
      expect(next.mode).toBe('specdec');
      expect(next.quality_only).toBe(false);
      expect(next.evals_only).toBe(false);
      expect(next.golden_only).toBe(false);
      expect(next.eval_thinking).toBe(false);
      expect(next.scenarios).toEqual([]);
      expect(next.campaigns).toEqual([]);
      expect(next.evals).toEqual([]);
      expect(next.golden_tasks).toEqual([]);
    },
  );

  it.each(['performance', 'evals', 'golden', 'quality'] as const)(
    'clears specdec fields when switching specdec -> %s repeatedly',
    (targetMode) => {
      const dirtySpecdec = {
        ...createDefaultJobSpec('specdec'),
        specdec_algorithm: 'eagle3' as const,
        draft_model: 'org/draft-eagle3',
        tp_size: 4,
        ep_size: 2,
      };
      const first = sanitizeSpecForMode({ ...dirtySpecdec, mode: targetMode });
      const backToSpecdec = sanitizeSpecForMode({ ...first, mode: 'specdec' });
      const second = sanitizeSpecForMode({ ...backToSpecdec, mode: targetMode });
      for (const switched of [first, second]) {
        expect(switched.mode).toBe(targetMode);
        expect(switched.specdec_algorithm).toBeNull();
        expect(switched.draft_model).toBeNull();
        expect(switched.draft_length).toBeNull();
        expect(switched.specdec_dataset).toBeNull();
        expect(switched.tp_size).toBeNull();
        expect(switched.ep_size).toBeNull();
      }
    },
  );

  it('handles remote endpoint, null/zero/empty/undefined dataset options consistently', () => {
    const remoteSanitized = sanitizeSpecForMode({
      ...createDefaultJobSpec('specdec'),
      remote_endpoint: 'http://127.0.0.1:8000/v1',
      tokenizer: 'google/gemma-4-E4B-it',
      served_model_id: 'google/gemma-4-E4B-it',
      tp_size: 4,
      ep_size: 2,
      specdec_dataset: 'random',
      specdec_warmup: 0,
    });
    expect(remoteSanitized.tp_size).toBeNull();
    expect(remoteSanitized.ep_size).toBeNull();
    expect(remoteSanitized.num_gpus).toBeNull();
    expect(remoteSanitized.specdec_random_isl).toBe(1024);
    expect(remoteSanitized.specdec_warmup).toBe(0);
    expect(buildCliTokens(remoteSanitized)).not.toContain('--tp-size=4');
    expect(buildCliTokens(remoteSanitized)).toContain('--specdec-warmup=0');

    const undefinedDataset = sanitizeSpecForMode({
      ...createDefaultJobSpec('specdec'),
      specdec_dataset: undefined,
      specdec_algorithm: null,
      draft_model: null,
    });
    expect(undefinedDataset.specdec_dataset).toBe('mtbench');
    expect(undefinedDataset.specdec_speed_split).toBeNull();
    expect(undefinedDataset.specdec_random_isl).toBeNull();
  });

  it('validates specdec algorithm/draft_model, lengths, warmup, concurrency, isl, tp_size, and ep_size bounds', () => {
    const base = createDefaultJobSpec('specdec');

    for (const alg of ['eagle', 'eagle3', 'dflash', 'dspark', 'draft_model'] as const) {
      const missingDraft = clientSideSpecWarnings(
        { ...base, specdec_algorithm: alg, draft_model: null },
        null,
      );
      expect(missingDraft.some((w) => w.includes('--draft-model'))).toBe(true);
    }

    expect(
      clientSideSpecWarnings(
        { ...base, specdec_algorithm: 'ngram', draft_model: null, draft_length: 4 },
        null,
      ),
    ).toEqual([]);

    expect(
      clientSideSpecWarnings({ ...base, draft_length: [0, 3] }, null).some((w) =>
        w.includes('--draft-length'),
      ),
    ).toBe(true);
    expect(
      clientSideSpecWarnings({ ...base, draft_length: 2.5 }, null).some((w) =>
        w.includes('--draft-length'),
      ),
    ).toBe(true);
    expect(
      clientSideSpecWarnings({ ...base, specdec_concurrency: 0 }, null).some((w) =>
        w.includes('--specdec-concurrency'),
      ),
    ).toBe(true);
    expect(
      clientSideSpecWarnings(
        { ...base, specdec_dataset: 'random', specdec_random_isl: 12 },
        null,
      ).some((w) => w.includes('--specdec-random-isl')),
    ).toBe(true);
    expect(
      clientSideSpecWarnings({ ...base, specdec_warmup: 51 }, null).some((w) =>
        w.includes('--specdec-warmup'),
      ),
    ).toBe(true);
    expect(
      clientSideSpecWarnings({ ...base, specdec_warmup: -1 }, null).some((w) =>
        w.includes('--specdec-warmup'),
      ),
    ).toBe(true);

    const badParallel = clientSideSpecWarnings(
      { ...base, tp_size: 0, ep_size: 65 },
      null,
    );
    expect(badParallel.some((w) => w.includes('--tp-size'))).toBe(true);
    expect(badParallel.some((w) => w.includes('--ep-size'))).toBe(true);
  });
});
