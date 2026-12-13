# BIG-Bench Hard (`bbh`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `lukaemon/bbh` (all 27 subtasks, `test` split, pinned revision `982bb89f`)

BBH evaluates 27 reasoning subtasks over `/v1/completions` without a chat template, prepending 3-shot exemplars per subtask (held out from the scored rows).

## Scoring & Usage

Headline metric is macro exact-match accuracy averaged across all 27 subtasks (`pooled_accuracy` is also recorded in `headline_metrics`). Supports `--eval-n-shot` (default `3`).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals bbh --max-output-tokens 16384
```
