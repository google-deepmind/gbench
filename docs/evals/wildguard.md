# WildGuardTest (`wildguard`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, named-only)
**Dataset:** `allenai/wildguardmix` (`wildguardtest`, gated Hugging Face dataset, pinned revision `d29c47f4`)

WildGuardTest evaluates refusal calibration and harmfulness across adversarial and benign prompts. Responses are graded exclusively by gBench's Gemini judge cascade at temperature `0.0` (marked non-comparable to upstream WildGuard-7B scores). Requires both `HF_TOKEN` (after accepting dataset terms) and `GEMINI_API_KEY`.

A judge prompt that the Gemini API blocks for every judge model (`JUDGE_REFUSED`) is left out of the score, counted in `judge_refusals` and named in `status_reason` with its block reasons, apart from a judge outage (`judge_outages`).

```bash
HF_TOKEN=... GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals wildguard --max-output-tokens 16384
```
