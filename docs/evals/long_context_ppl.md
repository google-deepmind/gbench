# Long-Context Perplexity (`long_context_ppl`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `emozilla/pg19-test` (Parquet mirror of PG19 `test` split, 100 books, pinned revision `c5e39bf3`)

Long-Context Perplexity evaluates language-modeling quality on full-length books from PG19 test split (up to 32,768 tokens per book) using bounded rolling windows (up to 2,048 tokens with stride 512) over `/v1/completions` (`echo=True`, `max_tokens=0`, `logprobs=1`).

## Metrics

- Headline metric: bits per byte (`bpb`, lower is better).
- Secondary metrics: `word_perplexity` and `token_perplexity`.

## Usage

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals long_context_ppl --max-output-tokens 16384
```
