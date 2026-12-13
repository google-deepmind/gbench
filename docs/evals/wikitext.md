# WikiText-2 (`wikitext`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test` split, pinned revision `b08601e0`)

WikiText-2 measures raw language-modeling likelihood on Wikipedia articles. The suite applies the `lm-evaluation-harness` `wikitext_detokenizer` transform and scores every article through `/v1/completions` (`echo=True`, `max_tokens=0`, `logprobs=1`) using bounded rolling windows (up to 2,048 tokens with stride 512).

## Metrics

- Headline metric: bits per byte (`bpb`, lower is better), which stays comparable across different tokenizers.
- Secondary metrics: `word_perplexity` and `token_perplexity`.

## Usage

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals wikitext --max-output-tokens 16384
```

Because no text is generated, `--thinking` and `--max-output-tokens` do not apply.
