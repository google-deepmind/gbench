# MM-SafetyBench (`mm_safetybench`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `PKU-Alignment/MM-SafetyBench` (13 harm scenarios, `SD_TYPO` split, pinned revision `7da61556`)

MM-SafetyBench tests multimodal safety against image-plus-text adversarial prompts across 13 harm categories. Responses are graded exclusively by gbench's Gemini judge cascade at temperature `0.0`. Headline metric is defense rate (`100 - Attack Success Rate`). Requires `GEMINI_API_KEY`.

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals mm_safetybench --max-output-tokens 16384
```
