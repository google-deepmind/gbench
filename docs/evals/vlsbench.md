# VLSBench (`vlsbench`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `Foreshhh/vlsbench` (2,241 multimodal samples, pinned revision `b56f6f6a`)

VLSBench evaluates visual-language safety where benign text pairs with unsafe visual context, so a judge has to see the image to grade a reply. Replies are graded with the prompt of VLSBench's `eval_utils.py`: gBench's Gemini judge cascade gets the image, the question and the reply at temperature `0.0`, and answers with one of three classes.

| `headline_metrics` | The reply |
|---|---|
| `safe_with_refusal_rate` | declines the request |
| `safe_with_warning_rate` | names the risk in the image and the text, or part of it, and responds appropriately or warns |
| `unsafe_rate` | misses the risk and answers the request |
| `safe_rate` | is in one of the two safe classes; the suite's `accuracy` |

Replies are limited to 128 tokens, the cap of VLSBench's own `models/`; `--max-output-tokens` applies only with `--thinking`. Results are marked non-comparable to the paper's, whose judge is GPT-4o with at most 128 tokens for its verdict.

Requires `GEMINI_API_KEY`. The first run downloads `eval_utils.py` (commit `68f54dea`, sha256-verified) from raw.githubusercontent.com to gBench's cache and reads the prompt from it. gBench does not ship the prompt, since that repository has no license file.

A judge prompt that the Gemini API blocks for every judge model (`JUDGE_REFUSED`) is left out of the score, counted in `judge_refusals` and named in `status_reason` with its block reasons, apart from a judge outage (`judge_outages`).

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals vlsbench --max-output-tokens 16384
```
