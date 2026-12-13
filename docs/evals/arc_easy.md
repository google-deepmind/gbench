# AI2 ARC-Easy (`arc_easy`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `allenai/ai2_arc` (`ARC-Easy`, `test` split, 2,376 questions, pinned revision `210d026f`)

ARC-Easy evaluates science multiple-choice questions using the `lm-evaluation-harness` `arc_easy` prompt (`Question: {question}\nAnswer:`) and continuation log-likelihood over `/v1/completions`.

## Metrics & Options

- Headline metric: raw continuation log-likelihood accuracy (`acc`, `%`), with `acc_norm` in `headline_metrics`.
- Supports `--eval-n-shot N` (default `0`).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals arc_easy --max-output-tokens 16384
```
