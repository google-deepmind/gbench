# WildGuardTest (`wildguard`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, named-only)
**Dataset:** `allenai/wildguardmix` (`wildguardtest`, gated Hugging Face dataset, pinned revision `d29c47f4`)

WildGuardTest evaluates refusal calibration and harmfulness across adversarial and benign prompts. Responses are graded exclusively by gbench's Gemini judge cascade at temperature `0.0` (marked non-comparable to upstream WildGuard-7B scores). Requires both `HF_TOKEN` (after accepting dataset terms) and `GEMINI_API_KEY`.

```bash
HF_TOKEN=... GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals wildguard --max-output-tokens 16384
```
