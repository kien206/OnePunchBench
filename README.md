# OnePunchBench

One prompt `p`, one forward pass per model: byte-chunk log-probabilities of `p`, passed through a ridge readout, predict a model's benchmark scores. Method: `docs/formulation_draft.txt` (bilevel section). Experiment plan: `.claude-plans/initial_plan.md`. Stage 2 plan: `.claude-plans/plan_model_expansion.md`. Full code guide: [`.claude/CODEBASE.md`](.claude/CODEBASE.md).

## Setup

```bash
PY=/media/volume/DoubleSteeringLLM/miniconda3/envs/onepunch/bin/python   # main env
cp .env.example .env        # fill in HF_TOKEN (gated Llama/Gemma) and optionally WANDB_API_KEY
$PY -m pytest -q            # -m "not slow" skips model/tokenizer downloads
```

`.env` is loaded automatically on `import onepunch`, and variables already exported in the shell take precedence. It sets `HF_HOME` to the data volume, because the root disk is small. Set `HF_HUB_OFFLINE=1` there once the weights are cached.

## Train and predict

```bash
./run_train.sh                                           # train, select the prompt on train, test; prints RMSE (settings at the top of the file)
nohup ./run_train.sh > run_train.out 2>&1 &              # same, survives logout
$PY scripts/describe_run.py pool=tier_s                  # what a run would use (models per role, cached weights)
$PY scripts/report_metrics.py runs/<date>/<time>_train   # RMSE / Spearman table of a finished run
$PY train.py                                             # smoke pool, fixed prompt, readout only
$PY train.py search=random_swap search.loop.steps=200    # prompt search (Algorithm 1 loop)
$PY train.py pool=tier_s search=random_swap logger.mode=offline
$PY train.py pool=tier_s2 search=gcg                      # GCG search with rotating surrogate groups
$PY predict.py predict.artifact=runs/<date>/<time>_train/artifact predict.model_ids=[Qwen/Qwen2.5-0.5B]
$PY predict.py predict.artifact=... pool=tier_s predict.splits=[testA]   # adds metrics where scores exist
```

- **Training** writes `runs/<date>/<time>_train/artifact/`: `prompt.txt` (p*), `predictor.npz` (W*, feature and score means, σ, d, p0, dtype), `config.yaml` and `train_models.txt`. It then evaluates on the splits in `roles.eval`.
- **Prediction** needs only the artifact. Any HF model id works, whether or not it is in the registry.
- **All settings**, and where the "optimizer / learning rate / epochs" knobs live, are explained in [`configs/README.md`](configs/README.md).

## Data

What every folder in `data/` holds, and which stage uses it: [`data/README.md`](data/README.md).

Models and scores are data, not config.
- **Models**: `data/registry/registry.json`, one row per model. A pool (`configs/pool/*.yaml`) selects rows.
- **Scores**: `data/scores/scores.json`, nested per model (one group per source / revision / date). In memory it is a long table with columns `model_id, revision, benchmark, score, stderr, n_items, source, protocol_version, date`.
- JSON is the main format since 2026-11-07. The old `*.parquet` files are a backup; `Registry` and `ScoreTable` load and save both, chosen by the file suffix.
- **Splits** are per family and stored in the registry, not the score table.

All runs use the six Open LLM Leaderboard v2 benchmarks, in two stages:
- **Stage 1**: leaderboard (archive) scores only. Pools `smoke` (12 models), `tier_s` (88), `tier_r`.
- **Stage 2** (current): also new models ≤ 2B that we score with lm-eval (`source=ours`). Pool `tier_s2` (141 models). `scores.sources: [archive, ours]`: the first source wins, so archive models keep their archive scores. Models without all six scores are dropped.

Build the archive data:

```bash
$PY scripts/pull_open_llm_leaderboard.py [--refresh]   # archive -> registry + scores (source=archive)
$PY scripts/hf_to_registry.py data/models/smoke.yaml   # Hub metadata, tokenizer hash, pinned revision
$PY scripts/assign_splits.py                           # family -> split (data/splits.yaml)
$PY scripts/download_models.py --pool smoke            # weights (safetensors only)
```

**Stage 2: our own ground truth with lm-eval**, for models that the leaderboard never scored. lm-eval lives in a separate env (`onepunch-eval`), because its math extra conflicts with Hydra. It is called by subprocess (HF backend, `leaderboard` suite). Plan and contracts: [`.claude-plans/plan_model_expansion.md`](.claude-plans/plan_model_expansion.md).

```bash
./run_lmeval.sh                                                               # Gate 0, then all new models (settings at the top)
nohup ./run_lmeval.sh > run_lmeval.out 2>&1 &                                # same, survives logout; safe to stop and restart
$PY scripts/add_model.py Qwen/Qwen3-0.6B --model-args enable_thinking=False   # Hub -> registry -> split -> weights -> lm-eval -> scores
$PY scripts/add_model.py --list data/models/expansion_r2.yaml --dry-run       # plan only, writes nothing
$PY scripts/add_model.py --list data/models/expansion_r2.yaml --smoke 20      # 20 items per task, never scored
$PY scripts/add_model.py --list data/models/gate0.yaml                        # Gate 0: re-score 4 archive models
$PY scripts/check_reproduction.py                                             # Gate 0: ours vs archive within 2 SE
$PY scripts/discover_finetunes.py Qwen/Qwen3-0.6B --top 4                     # candidate fine-tunes (model-list YAML)
# Gate 0 passed (24/24 pairs), so configs/config.yaml has scores.sources=[archive, ours]
```

- New weights go to `$ONEPUNCH_WEIGHTS_STORE` (default `/media/volume/gateway_elastic_search/onepunch_hf_store`). Each repo folder is symlinked into `HF_HOME/hub`, so training, prediction and lm-eval see one cache.
- Each model runs lm-eval twice: the generation tasks (IFEval, MATH-hard) with `--gen-batch-size 32`, and the loglikelihood tasks (BBH, GPQA, MuSR, MMLU-Pro) with `--batch-size auto`. With `auto` alone, lm-eval sizes the generation batch for the full context window and gets 1, which is about 11 h per model. Batch 32 is about 9x faster; individual outputs differ slightly from batch 1 (bf16 padding), so Gate 0 decides whether it is acceptable.
- Each model writes `data/lmeval_runs/<org>__<name>/` with `gen/` and `ll/` parts (`results_*.json`, `lm_eval.log`, `status.json`), and the merged `results_merged.json`. A finished part is reused, a crashed part resumes from its lm-eval cache; `--force-rerun` runs everything again.
- The split comes from `data/splits.yaml`: explicit family lists (`calib, testS, testB, testA, train`, first match wins) beat the release-date cutoff, which is only a default. `--split` / a list entry's `split:` writes a per-model override to `data/split_overrides.yaml`.
- Chat template: on for post-trained models, off for base models (list entry `chat_template:`, or `--chat-template on|off`). Qwen3, EXAONE-4.0 and Hunyuan instruct models run with `enable_thinking=False`.

## Experiments

```bash
$PY experiments/e0_feature_checks.py logger.mode=offline                  # E0 determinism checks
$PY experiments/t1_baselines.py pool=tier_s +exp.splits=[train]   # T1 baselines, Gate 1
```

Each experiment is a standalone script. Its own options are `EXP_DEFAULTS`, overridden with `+exp.<key>=...`.

## Layout

| Path | What |
| --- | --- |
| `train.py`, `predict.py` | Entry points (thin; the logic is in `src/onepunch/pipeline.py`) |
| `configs/` | Hydra configs; see `configs/README.md` |
| `experiments/` | One script per experiment |
| `scripts/` | Data and infra utilities |
| `src/onepunch/types.py` | Shared contracts: table schemas, `ModelSpec`, `TokenLogprobs`, `FeatureSource`, `Episode`, `SearchState`, `Optimizer` |
| `src/onepunch/data/` | `Registry`, `ScoreTable`, benchmarks, splits, archive census, Hub metadata, weights store |
| `src/onepunch/features/` | HF backend (`[BOS]+tok(p0)+tok(p)`, byte spans), chunk features, token gradients, log-prob cache, model pool, `FeatureExtractor` |
| `src/onepunch/readout/` | `Readout` ABC and `RidgeReadout` (closed form, float64, differentiable) |
| `src/onepunch/episodes/` | Episode sampler, episodic and leave-one-family-out loss, benchmark weights, λ0 CV |
| `src/onepunch/search/` | `SearchLoop`, objectives, constraints, `GCG` (surrogate hypergradient), surrogate-group schedule, `RandomSwap`, `BestOfN` |
| `src/onepunch/eval/` | Metrics, family bootstrap, LOFO, `FittedPredictor` |
| `src/onepunch/groundtruth/` | lm-eval wrapper and reproduction check (stage 2) |

## Extending

- **New model.** Not in the leaderboard archive: `scripts/add_model.py` (Hub, split, weights, lm-eval, scores). In the archive: add its id to a `data/models/*.yaml`, then run `hf_to_registry.py` and `assign_splits.py`.
- **New benchmark.** Add an entry to `data/benchmarks.yaml` and append score rows to `data/scores/scores.json` (`ScoreTable.append`).
- **New optimizer, readout or pool.** Add one class and one YAML; see `configs/README.md`. Gradient methods (GCG) also implement `before_step(objective, state)`, which receives the step's episodes, models, scores, σ and readout.
- **New experiment.** Write a script in `experiments/` using `onepunch.utils.experiment.{start_run, load_population, load_prompt}` and/or `onepunch.pipeline`.

## Conventions and findings so far

- **There is no validation set** (since 2026-11-29). The best prompt and early stopping use the leave-one-family-out error on the train models (`LofoSelector`). This is optimistic, so choose all settings on train and do not look at the test splits before the settings are fixed. `testS` (larger models) tests size extrapolation against the `log_params` baseline.
- **The search loss weights benchmarks by `1 − sampling-noise share`** (`episodes.benchmark_weights: noise`; gpqa ≈ 0.36, musr ≈ 0.69 on tier_s2, the others ≥ 0.97). λ0 selection, baselines and all reported metrics are unweighted.
- **Prompts are raw bytes and must be valid UTF-8 and NFC.** Qwen and Pythia tokenizers NFC-normalize their input. `PromptConstraints` enforces both.
- **Features are float32 by default.** In E0 on the smoke pool, bf16 features moved by 3.1% of the between-model spread when batch composition changed; fp32 moved by 0.001%.
- **Gated repos (Llama, Gemma) need `HF_TOKEN` in `.env`.** Without it, the pools use ungated fine-tunes.
