# AI2 ARC-Challenge (`arc_challenge`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `allenai/ai2_arc` (`ARC-Challenge`, `test` split, 1,172 questions, pinned revision `210d026f`)

ARC-Challenge evaluates grade-school science reasoning using the `lm-evaluation-harness` `arc_challenge` prompt (`Question: {question}\nAnswer:`) and continuation log-likelihood over answer choices on `/v1/completions`.

## Metrics & Options

- Headline metric: length-normalized accuracy (`acc_norm`, `%`), with raw `acc` in `headline_metrics`.
- Supports `--eval-n-shot N` (default `0`; set `25` for 25-shot).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals arc_challenge --eval-n-shot 25 --max-output-tokens 16384
```
