# OnePunchBench

Train one prompt. The per-chunk log-probs that any LLM gives to it, through a ridge readout, predict the model's six Open LLM Leaderboard v2 scores.

**Before you explore the code, read [`.claude/CODEBASE.md`](.claude/CODEBASE.md)** (pipeline, maths, data schemas, search, commands, gotchas). For the current state, read the newest file in `.claude/handoffs/` (not `archive/`). All plans are in `.claude-plans/` (not `docs/`); the handoff names only the plans that are still to be built. If the guide and the code disagree, trust the code and fix the guide.

## Rules

- **Do not start long GPU jobs** (`run_lmeval.sh`, `run_train.sh`, real training runs). Give the user the command. Smoke runs, dry runs and tests are OK if the GPU is free.
- `run_lmeval.sh` and `run_train.sh` have no `--help`: any flag starts them. Do not edit a script while it runs.
- Do not write to `data/registry/` or `data/scores/` while `run_lmeval.sh` or `add_model.py` runs.
- Do not print `.env`. Commit only if the user asks.
- **No validation set.** The prompt is selected by leave-one-family-out error on train. Choose all settings on train. **Frozen tests (2026-12-14, lineage splits):** `testI` (interpolation, main claim), `stressS` / `stressC` / `stressT`; list in `data/frozen_tests_2026-12-14.yaml`. Never use them to choose anything, and do not change `lineages` / `seen_models` in `data/splits.yaml`. `dev` is free for development.
- Reply in STE (Simplified Technical English). Experiments are standalone scripts in `experiments/`.

## Commands (from the repo root)

```bash
PY=/media/volume/DoubleSteeringLLM/miniconda3/envs/onepunch/bin/python
CUDA_VISIBLE_DEVICES= $PY -m pytest -q -m "not slow and not gpu"   # fast tests, no GPU
$PY scripts/describe_run.py pool=tier_s2 search=gcg                # what a run would use
$PY scripts/report_metrics.py runs/<date>/<time>_train             # read a finished run
```
