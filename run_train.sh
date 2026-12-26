#!/usr/bin/env bash
# Train on the `train` split of a pool (the prompt is selected by leave-one-family-out error on
# the train families; there is no val set), test on the unseen
# splits (roles.eval in configs/config.yaml), and print RMSE.
#
# Edit the settings below, then run:
#   ./run_train.sh
# Extra arguments are passed to train.py as Hydra overrides (they win over the settings below):
#   ./run_train.sh seed=1 features=chunk1
# To keep it running after you log out:
#   nohup ./run_train.sh > run_train.out 2>&1 &
#
# Output: runs/<date>/<time>_train/  (metrics.json, train.log, history.json, artifact/)
# During the search, checkpoint/ holds the best prompt so far (written at every selection check).
# If a run stops early, evaluate that prompt with:
#   ./run_train.sh search=none train.init_prompt=runs/<date>/<time>_train/checkpoint/best_prompt.txt
set -euo pipefail
cd "$(dirname "$0")"

# ----------------------------------------------------------------------------- settings

# Python of the project's conda env.
PY=/media/volume/DoubleSteeringLLM/miniconda3/envs/onepunch/bin/python

# glibc malloc arenas: 2 limits heap fragmentation from the many model load/evict cycles (RAM fix C).
# Override from the shell: MALLOC_ARENA_MAX=8 ./run_train.sh
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}

# Which models are loaded: a file in configs/pool/ (smoke = 12 tiny models, tier_s = search pool).
# Train / test membership comes from each model's split (data/splits.yaml) and `roles`.
POOL=tier_s2

# Prompt search algorithm: a file in configs/search/.
#   gcg          token swaps from the surrogate-gradient top-k (GCG), keep the best
#   random_swap  one random token swap per candidate, keep the best (gradient-free)
#   best_of_n    fresh random prompts every step
#   none         no search: fit the readout on the initial prompt only
SEARCH=gcg

# Feature map f(model, prompt): a file in configs/features/.
#   chunk16      log-probs of the prompt averaged over 16 byte chunks (default method)
#   chunk1       one feature: bits per byte of the whole prompt
#   chunk64      64 chunks
#   log_params   log(parameter count), ignores the prompt (use with SEARCH=none)
FEATURES=chunk16

# Number of search steps (each step proposes candidates and keeps the best one).
STEPS=500

# Check the selection loss (leave-one-family-out on train) every this many steps; the run returns the
# prompt with the lowest selection loss.
SELECT_EVERY=5

# Stop after this many selection checks without improvement (early stopping).
PATIENCE=10

# Random seed (episodes, candidate swaps, bootstrap).
SEED=0

# Where results go.
RUN_DIR=runs/$(date +%Y-%m-%d)/$(date +%H-%M-%S)_train

# ----------------------------------------------------------------------------- run

ARGS=(
    pool=$POOL
    search=$SEARCH
    features=$FEATURES
    search.loop.steps=$STEPS
    search.loop.select_every=$SELECT_EVERY
    search.loop.patience=$PATIENCE
    seed=$SEED
    episodes.n_episodes=64
    "$@"
)

echo "=== what this run uses"
"$PY" scripts/describe_run.py "${ARGS[@]}" hydra.run.dir="$RUN_DIR/describe"

echo "=== training -> $RUN_DIR"
"$PY" train.py "${ARGS[@]}" hydra.run.dir="$RUN_DIR"

echo "=== test results"
"$PY" scripts/report_metrics.py "$RUN_DIR"
