# PIQA (`piqa`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `baber/piqa` (Parquet mirror of `ybisk/piqa`, `validation` split, 1,838 questions, pinned revision `142f6d73`)

PIQA tests physical commonsense reasoning using the `lm-evaluation-harness` `piqa` prompt (`Question: {goal}\nAnswer:`) and continuation log-likelihood over `sol1` and `sol2` on `/v1/completions`.

## Metrics & Options

- Headline metric: length-normalized accuracy (`acc_norm`, `%`), with raw `acc` in `headline_metrics`.
- Supports `--eval-n-shot N` (default `0`).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals piqa --max-output-tokens 16384
```
