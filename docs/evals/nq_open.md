# Natural Questions Open (`nq_open`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `google-research-datasets/nq_open` (`validation` split, 3,610 questions, pinned revision `5dd9790a`)

NQ-Open tests closed-book open-domain question answering over `/v1/completions` without a chat template. Prompts use 5-shot `Q: ...?\nA:` exemplars with greedy decoding and newline stop sequence.

## Scoring & Usage

Predictions are graded by SQuAD-style normalized exact match against all reference answers. Supports `--eval-n-shot` (default `5`).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals nq_open --max-output-tokens 16384
```
