"""Default locations of the data files (relative to the repo root).

Scripts use these as their argparse defaults. `configs/config.yaml` (`paths.*`) holds the same
values for Hydra entry points. JSON is the main format; the old parquet files stay as a backup.
"""

from __future__ import annotations

import os

REGISTRY = "data/registry/registry.json"
SCORES = "data/scores/scores.json"
HUB_PARENTS = "data/registry/hub_parents.json"
SPLITS = "data/splits.yaml"
SPLIT_OVERRIDES = "data/split_overrides.yaml"   # machine-written by scripts/add_model.py --split
BENCHMARKS = "data/benchmarks.yaml"
LMEVAL_RUNS = "data/lmeval_runs"
LMEVAL_SMOKE = "data/lmeval_runs/_smoke"        # --smoke runs; never parsed into the score table

#: Second volume that holds new model weights; each repo is symlinked into the HF hub cache.
WEIGHTS_STORE = os.environ.get("ONEPUNCH_WEIGHTS_STORE", "/media/volume/gateway_elastic_search/onepunch_hf_store")
