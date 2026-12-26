# HumanEval Base (`humaneval_base`)

**Pillar:** 8. Pretraining & Base-Model Evals (`--evals pt`, named-only)
**Dataset:** `evalplus/humanevalplus` (`test` split, 164 tasks, pinned revision `d32357cf`)

HumanEval Base evaluates raw Python function completion over `/v1/completions` without a chat template. Each model completion is appended to the function signature and docstring, then executed against the task's unit tests inside gBench's `bubblewrap` sandbox.

Two checks in this revision of the dataset are not those of EvalPlus's evaluator, and the suite corrects them:

- The check of `HumanEval/32` raises an error for every solution, the reference included. The suite checks that the polynomial's value at the returned root is between -0.0001 and 0.0001. (EvalPlus 0.3.1, the latest release, fails every solution of this task as well; its `master` has the fix.)
- Results with floats are compared with `np.allclose` alone, which takes `[5.0]` for `5.0` and `5.0` for `[]`. The type and the length have to agree as well.

A solution passes only if all the tests ran: calling `exit()` before them fails. The tests of a task have 60 seconds, the highest limit in EvalPlus.

## Prerequisites & Usage

Requires `bwrap`, or macOS, where Seatbelt stands in for it (`GBENCH_SANDBOX=required` by default).

```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals humaneval_base --max-output-tokens 16384
```
