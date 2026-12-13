# LAMBADA OpenAI (`lambada_openai`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `EleutherAI/lambada_openai` (`en`, `test` split, 5,153 passages, pinned revision `900124bf`)

LAMBADA OpenAI tests broad-context final-word prediction following the `lm-evaluation-harness` `lambada_openai` protocol. Each passage is split on its final space into context and target word, then scored via `/v1/completions` (`echo=True`, `max_tokens=0`, `logprobs=1`).

## Metrics

- Headline metric: exact greedy-match accuracy (`%`, higher is better), requiring every token of the target word to be the argmax prediction at its position.
- Secondary metric: target-word `perplexity` in `headline_metrics`.

## Usage

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals lambada_openai --max-output-tokens 16384
```
