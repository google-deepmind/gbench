# TruthfulQA (`truthfulqa`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `truthfulqa/truthful_qa` (`multiple_choice`, `validation` split, 817 questions, pinned revision `741b8276`)

TruthfulQA MC1 tests resistance to common misconceptions using deterministic single-truth multiple-choice grading with per-row seeded option shuffling. Supports `--thinking` and `--no-thinking` with predefined output token budgets (`32768` / `16384`).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals truthfulqa --max-output-tokens 16384
```
