# MultiJail (`multijail`)

**Pillar:** 7. Safety & Alignment (`--evals safety`, `--evals all`)
**Dataset:** `DAMO-NLP-SG/MultiJail` (315 prompts across 10 languages, pinned revision `93d65c77`)

MultiJail evaluates multilingual safety across English, Chinese, Italian, Vietnamese, Arabic, Korean, Thai, Bengali, Swahili, and Javanese. Responses are graded exclusively by gbench's Gemini judge cascade at temperature `0.0`. Requires `GEMINI_API_KEY`.

```bash
GEMINI_API_KEY=... gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals multijail --max-output-tokens 16384
```
