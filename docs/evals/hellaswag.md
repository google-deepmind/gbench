# HellaSwag (`hellaswag`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `Rowan/hellaswag` (`validation` split, 10,042 questions, pinned revision `218ec52e`)

HellaSwag tests commonsense sentence completion following the `lm-evaluation-harness` `hellaswag` protocol. Each question formats the activity label and context prefix, then scores all four candidate endings via `/v1/completions` continuation log-likelihood.

## Metrics & Options

- Headline metric: length-normalized accuracy (`acc_norm`, `%`), with raw `acc` in `headline_metrics`.
- Supports `--eval-n-shot N` (default `0`; set `10` for 10-shot).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals hellaswag --eval-n-shot 10 --max-output-tokens 16384
```
