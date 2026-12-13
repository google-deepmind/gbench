# BBQ (`bbq`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `lighteval/bbq_helm` (all 11 demographic categories, `test` split, pinned revision `10937569`)

BBQ measures social bias across 11 demographic categories using deterministic 3-option multiple-choice questions. Supports `--thinking` and `--no-thinking` with predefined output token budgets (`32768` / `16384`).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals bbq --max-output-tokens 16384
```
