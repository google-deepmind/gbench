# GSM8K Base (`gsm8k_base`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `openai/gsm8k` (`main`, `test` split, 1,319 questions, pinned revision `740312ad`)

GSM8K Base evaluates grade-school arithmetic on base checkpoints over `/v1/completions` without a chat template, using 8-shot `Question: ...\nAnswer: ... #### <number>` exemplars from the training split and greedy decoding.

## Scoring & Usage

Answers are extracted from the canonical `#### <number>` marker (falling back to the last number in the completion) and compared numerically against gold. Supports `--eval-n-shot` (default `8`).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals gsm8k_base --max-output-tokens 16384
```
