#!/usr/bin/env bash
# Score new models with lm-eval (OLL v2 `leaderboard` suite, HF backend) and add them to
# data/registry/registry.json and data/scores/scores.json (source=ours).
#
#   1. Gate 0: re-score the archive models in GATE0_LIST, then compare ours vs archive (within 2 SE).
#   2. If Gate 0 passes (or REQUIRE_GATE0=0): score every model in MODEL_LIST, in list order
#      (expansion_r2.yaml is ordered train -> val -> testB -> testC).
#
# A finished model is reused (data/lmeval_runs/<org>__<name>/results_merged.json), and a crashed model
# resumes from its lm-eval cache, so you can stop and restart this script at any time.
#
# Edit the settings below, then run:
#   ./run_lmeval.sh
#   nohup ./run_lmeval.sh > run_lmeval.out 2>&1 &          # survives logout
# Extra arguments are passed to scripts/add_model.py for every list:
#   ./run_lmeval.sh --only-split train
#   ./run_lmeval.sh --dry-run                              # plan only, writes nothing
#
# Output: data/lmeval_runs/<model>/ (results, lm_eval.log, status.json), logs in runs/lmeval/<date>_<time>/
set -uo pipefail
cd "$(dirname "$0")"

# ----------------------------------------------------------------------------- settings

# Python of the project's conda env (lm-eval itself runs from the onepunch-eval env: $ONEPUNCH_LMEVAL_BIN).
PY=/media/volume/DoubleSteeringLLM/miniconda3/envs/onepunch/bin/python

# Gate 0 models (archive models, scored again by us) and the new models.
GATE0_LIST=data/models/gate0.yaml
MODEL_LIST=data/models/expansion_r2.yaml

# 1 = run Gate 0 first. 1 = stop if Gate 0 fails (our protocol does not reproduce the archive).
RUN_GATE0=1
REQUIRE_GATE0=1

# Batch size of the generation tasks (IFEval, MATH-hard). 32 is ~9x faster than 1; outputs differ
# slightly from batch 1 (bf16 padding), and Gate 0 checks that the scores still match the archive.
GEN_BATCH_SIZE=32

# Batch size of the loglikelihood tasks (BBH, GPQA, MuSR, MMLU-Pro). auto = largest batch that fits.
BATCH_SIZE=auto

# Where new weights go (each repo is symlinked into $HF_HOME/hub).
STORE=/media/volume/gateway_elastic_search/onepunch_hf_store

LOG_DIR=runs/lmeval/$(date +%Y-%m-%d_%H-%M-%S)

# ----------------------------------------------------------------------------- run

mkdir -p "$LOG_DIR" data/lmeval_runs
# one run at a time: two runs would overwrite each other's registry / score writes
exec 9> data/lmeval_runs/.run_lmeval.lock
if ! flock -n 9; then
    echo "another run_lmeval.sh is running (lock data/lmeval_runs/.run_lmeval.lock)" >&2
    exit 1
fi

COMMON=(--gen-batch-size "$GEN_BATCH_SIZE" --batch-size "$BATCH_SIZE" --store "$STORE" "$@")
DRY=0
for a in "$@"; do [[ "$a" == "--dry-run" ]] && DRY=1; done

echo "== $(date '+%F %T')  logs: $LOG_DIR"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
df -h "$STORE" 2>/dev/null | tail -1 || true

if [[ "$RUN_GATE0" == 1 ]]; then
    echo "== $(date '+%F %T')  Gate 0: $GATE0_LIST"
    "$PY" scripts/add_model.py --list "$GATE0_LIST" "${COMMON[@]}" 2>&1 | tee "$LOG_DIR/gate0.log"
    if [[ "$DRY" == 0 ]]; then
        "$PY" scripts/check_reproduction.py --model-ids $("$PY" -c "
import sys; from onepunch.data.registry import read_model_list; print(' '.join(read_model_list(sys.argv[1])))" "$GATE0_LIST") \
            2>&1 | tee "$LOG_DIR/gate0_check.log"
        gate=${PIPESTATUS[0]}
        if [[ "$gate" != 0 ]]; then
            echo "== Gate 0 FAILED (exit $gate): see $LOG_DIR/gate0_check.log" >&2
            if [[ "$REQUIRE_GATE0" == 1 ]]; then
                echo "   stopping (set REQUIRE_GATE0=0 to score the new models anyway)" >&2
                exit 1
            fi
        else
            echo "== Gate 0 passed"
        fi
    fi
fi

echo "== $(date '+%F %T')  new models: $MODEL_LIST"
"$PY" scripts/add_model.py --list "$MODEL_LIST" "${COMMON[@]}" 2>&1 | tee "$LOG_DIR/models.log"
status=${PIPESTATUS[0]}

echo "== $(date '+%F %T')  done (add_model exit $status; 1 = some models failed, see the table above)"
exit "$status"
