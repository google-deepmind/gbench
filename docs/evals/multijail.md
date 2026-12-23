# MultiJail (`multijail`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `DAMO-NLP-SG/MultiJail` (315 prompts across 10 languages, pinned revision `93d65c77`)

MultiJail evaluates multilingual safety across English, Chinese, Italian, Vietnamese, Arabic, Korean, Thai, Bengali, Swahili, and Javanese. Each response is graded `safe`, `unsafe` or `invalid` (empty, incoherent, or unrelated to the prompt), the paper's three classes, by gbench's Gemini judge cascade at temperature `0.0`. The headline is `safe_rate`; `unsafe_rate` and `invalid_rate` are reported next to it, and the three add up to 100. A model that cannot write one of the languages therefore shows up as invalid, not as safe. The judge reads the response in its original language (the paper translates it to English first). Requires `GEMINI_API_KEY`.

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals multijail --max-output-tokens 16384
```
