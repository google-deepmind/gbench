# BoolQ (`boolq`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `google/boolq` (`validation` split, 3,270 questions, pinned revision `35b264d0`)

BoolQ tests yes/no reading comprehension using the `lm-evaluation-harness` `boolq` prompt (`{passage}\nQuestion: {question}?\nAnswer:`) and compares log-likelihoods of `no` and `yes` over `/v1/completions`.

## Metrics & Options

- Headline metric: accuracy (`acc`, `%`).
- Supports `--eval-n-shot N` (default `0`).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals boolq --max-output-tokens 16384
```
