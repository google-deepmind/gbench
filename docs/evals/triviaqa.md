# TriviaQA (`triviaqa`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `mandarjoshi/trivia_qa` (`rc.nocontext`, `validation` split, pinned revision `0f7faf33`)

TriviaQA evaluates closed-book factual recall over `/v1/completions` without a chat template. Prompts use 5-shot `Question: ...\nAnswer:` exemplars from the training split with greedy decoding (`temperature=0.0`) and stop sequences (`\n`, `.`, `,`).

## Scoring & Usage

Predictions are graded by SQuAD-style normalized exact match (lowercased, punctuation and articles stripped) against all gold answer aliases. Supports `--eval-n-shot` (default `5`).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals triviaqa --max-output-tokens 16384
```
