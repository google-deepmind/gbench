# MBPP Base (`mbpp_base`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `evalplus/mbppplus` (`test` split, 378 tasks, pinned revision `b2d74c91`)

MBPP Base evaluates 3-shot raw Python function synthesis over `/v1/completions` without a chat template. Each completion is executed against the task's MBPP+ tests (the dataset's `test` field) inside gBench's `bubblewrap` sandbox. A task has 108 of them at the median, where MBPP itself has 3.

Three checks in this revision are weaker than those of EvalPlus's evaluator, and the suite adds what is missing:

- Tasks 737, 787 and 794 compare the output but assert nothing, so any code that runs would pass.
- Results with floats are compared with `np.allclose` alone, which takes `[5.0]` for `5.0` and `5.0` for `[]`. The type and the length have to agree as well.
- Tasks 88 and 255 compute the expected result after the answer has run on the same list, so an answer that empties the list changes what is expected. Here the answer gets a copy.

A solution passes only if all the tests ran: calling `exit()` before them fails. The tests of a task have 60 seconds, the highest limit in EvalPlus.

For tasks 558 and 581, EvalPlus's evaluator also accepts a second reading of the description. The dataset's tests don't, and neither does this suite.

The three examples in the prompt are MBPP's tasks 1, 5 and 10. MBPP sets tasks 1 to 10 aside for prompts, and these three are the only ones that MBPP+ does not test.

EvalPlus's leaderboard asks each model for the code without examples, so results are marked `leaderboard_comparable: false`.

## Prerequisites & Usage

Requires `bwrap`, or macOS, where Seatbelt stands in for it (`GBENCH_SANDBOX=required` by default).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals mbpp_base --max-output-tokens 16384
```
