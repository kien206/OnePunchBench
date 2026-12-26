# OnePunchBench: codebase guide

Purpose: read this file and you do not need to explore the repo again.
Written 2026-11-29 from the code (working tree on `master`, many files uncommitted); results and RAM notes updated 2026-12-13. **If this file and the code disagree, the code wins: then fix this file.** Splits rewritten 2026-12-14 (lineages, §7).
Parts that change often are in section 13 (snapshot). Paths are relative to the repo root. `onepunch/` means `src/onepunch/`.
Symbols are named, not line-numbered: use `grep -n "def name"`.

Contents: 1 Idea · 2 Rules for agents · 3 Layout · 4 Pipeline · 5 Maths and shapes · 6 Data layer · 7 Splits · 8 Ground truth (lm-eval) · 9 Features and model pool · 10 Search · 11 Evaluation and run files · 12 Config and commands · 13 Snapshot · 14 Gotchas · 15 Planned, not built · 16 Stale docs · 17 How to extend

---

## 1. Idea

Find **one prompt** `p` (bytes). Any LLM reads `p` in one forward pass (no generation). The log-probs of `p`, averaged in `d` byte chunks, are a feature vector. A ridge readout maps it to the model's **6 Open LLM Leaderboard v2 scores**: `ifeval, bbh, math_lvl5, gpqa, musr, mmlu_pro` (raw accuracy in [0,1], no chance normalization).

- **Bilevel.** Inner: fit ridge on some model families. Outer: error on other, disjoint families. The prompt is changed to lower the outer error. Ridge is closed form, so the outer loss is differentiable in the features.
- **Search** = GCG-style token swaps. A gradient through "surrogate" models only *ranks* swaps. An exact check on all step models *decides*.
- Goal: NeurIPS 2026 paper. Spec: `docs/formulation_draft.txt` (the "Bilevel Formulation" section and Algorithm 1 are what the code implements).
- Stage 1 = archive (leaderboard) scores only. Stage 2 (current) = also new models ≤ 2B scored with our own lm-eval runs.

## 2. Rules for agents

- **Never start long GPU jobs** (`run_lmeval.sh`, `run_train.sh`, real `train.py` runs). Give the user the command. Smoke runs, dry runs and tests are OK if the GPU is free.
- **`run_lmeval.sh` and `run_train.sh` have no `--help`.** Any flag starts the script.
- While `run_lmeval.sh` or `add_model.py` runs, do not run another writer of the registry or scores (`add_model`, `assign_splits`, `hf_to_registry`, `pull_open_llm_leaderboard`, `run_groundtruth`). They rewrite whole files and updates get lost. Only `run_lmeval.sh` takes a lock (`data/lmeval_runs/.run_lmeval.lock`).
- `.env` holds secrets: do not print it.
- Commit only if the user asks. The user likes replies in STE (Simplified Technical English).
- Experiments are standalone scripts in `experiments/`. Subagents only if the user asks (≤ 3, separate files).
- Hardware: 1× A100 40 GB, 115 GB RAM. Run scripts from the repo root.

| Env | Python | For |
| --- | --- | --- |
| `onepunch` | `/media/volume/DoubleSteeringLLM/miniconda3/envs/onepunch/bin/python` | everything except lm-eval |
| `onepunch-eval` | `.../envs/onepunch-eval/bin/lm_eval` (override: `$ONEPUNCH_LMEVAL_BIN`) | lm-eval subprocess only (its math extra conflicts with Hydra) |

Keep transformers at 4.57.6 in both. Env vars (`.env`, loaded on `import onepunch`; shell values win): `HF_TOKEN, HF_HOME, HF_HUB_OFFLINE, WANDB_API_KEY, WANDB_ENTITY, ONEPUNCH_LMEVAL_BIN, ONEPUNCH_WEIGHTS_STORE, ONEPUNCH_ROOT`.

Tests without GPU/network: `CUDA_VISIBLE_DEVICES= $PY -m pytest -q -m "not slow and not gpu"` (176 passed, 70 deselected, 20 s, checked 2026-12-13).

## 3. Layout

| Path | What |
| --- | --- |
| `train.py`, `predict.py` | Hydra entry points (thin); logic in `onepunch/pipeline.py` |
| `run_train.sh` | describe_run → train → report_metrics (settings at the top) |
| `run_lmeval.sh` | Gate 0, then score `data/models/expansion_r2.yaml` with lm-eval |
| `configs/` | Hydra groups: `backend features readout episodes search pool logger` + `config.yaml` |
| `experiments/` | `e0_feature_checks.py` (determinism), `t1_baselines.py` (fixed-prompt baselines, Gate 1), `e1_metadata_readout.py` (metadata vs prompt features, family and lineage folds, cache only; see `.claude-plans/plan_interpolation.md`) |
| `scripts/` | data and infra tools (section 6, 8, 11) |
| `data/` | models, scores, splits, prompts, caches (data, not config). `registry/ scores/ cache/ archive/ lmeval_runs/` are git-ignored |
| `runs/` | outputs (git-ignored). `runs/lmeval/` = logs of `run_lmeval.sh` |
| `CLAUDE.md` | short rules + pointer to this file (auto-loaded by Claude Code) |
| `.claude/handoffs/` | session handoffs: **read the newest one for current state** (`archive/` = old) |
| `onepunch/types.py` | FROZEN shared contracts: table columns, `ModelSpec`, `TokenLogprobs`, `LogprobBackend`, `FeatureSource`, `Episode`, `SearchState`, `Optimizer` |
| `onepunch/data/` | `paths benchmarks registry scores census splits hub weights` |
| `onepunch/groundtruth/` | `lmeval_runner` (run/parse lm-eval), `reproduce` (Gate 0) |
| `onepunch/features/` | `spans chunking hf_backend gradients model_pool cache extractor params` |
| `onepunch/readout/` | `base` (ABC), `ridge` |
| `onepunch/episodes/` | `sampler`, `loss`, `cv` (lambda0 selection) |
| `onepunch/search/` | `loop objective gcg surrogates random_swap best_of_n constraints` |
| `onepunch/eval/` | `metrics bootstrap lofo baselines` |
| `onepunch/utils/` | `experiment` (Population, load_population, start_run), `wandb_logger seed hashing env` |

## 4. Pipeline

```
leaderboard snapshot ─ pull_open_llm_leaderboard.py ─┐
Hub metadata ──────── hf_to_registry.py / add_model ─┼─► registry.json ─ assign_splits ─► split per model
lm-eval runs ──────── add_model.py ──────────────────┴─► scores.json (source = archive | ours)
                                                              │
config.pool (model lists + filters) ─► load_population ─► Population(specs, families, tokenizers, splits, S[N,K])
                                                              │  (models without all K scores are dropped)
train():  CV lambda0 on init prompt ─► SearchLoop ─► CV lambda0 on p* ─► fit W* on all train models
          ─► save artifact/ ─► metrics per split + baselines ─► metrics.json
predict(): artifact + any HF model ─► predictions.csv
```

`pipeline.train(cfg)`:
1. `start_run` (seed, wandb, output dir); `load_population`; `tr` = roles.train. Needs ≥ 2 train families. There is no val role.
2. Two feature sources: `persistent` (named prompts → disk cache) and `source` (`persist=False`, search candidates → RAM only). They share **one** model pool and cache object (`share_with`).
3. `_cv_lambda0` on the initial prompt sets `readout.lambda0` (frozen during the search).
4. If the optimizer is not null: compute `benchmark_weights` (train scores), build `EpisodicObjective`, `LofoSelector`, constraints, surrogate schedule → `SearchLoop.run`.
5. `_cv_lambda0` again on the best prompt; `fit_predictor` on all train models; save artifact and `history.json`.
6. Evaluate: `train` (in-sample), `train_lofo`, then `roles.eval`. A model that fails to load is skipped and counted (`n_failed`). A failing split writes `eval/<split>/error`.
   Before the evaluation splits, the model pool is shrunk to `train.eval_pool_ram_gb` (default 0, see §9). `metrics.json` is written (atomic) after the training metrics and after each split with `metrics_complete: false`.
7. `baseline_metrics`; write `metrics.json` with `metrics_complete: true`; wandb summary and artifact.

`pipeline.predict(cfg)`: rebuilds the feature config and dtype from the artifact's `meta`. Ids not in the registry become `ModelSpec(model_id)`. Adds `true/<bench>` columns; metrics only if ≥ 3 models have full ground truth.

## 5. Maths and shapes (as the code does it)

**Reading.** `seq = [BOS if any] + tok(p0) + tok(p)`, `p0="\n"` tokenized alone, no chat template. `lp_u` = log-prob of each token of `tok(p)` given everything before it. Byte span of each token from its vocabulary piece (`SpanTokenizer.encode_with_spans`); it raises if the pieces do not rebuild the text (normalizing tokenizers fail loudly).

**Features.** Chunk bounds `b_j = floor(j·n/d)`; `omega_uj = |span_u ∩ c_j| / |span_u|` (0 for empty spans);
`f_j(M,p) = (1/|c_j|) · Σ_u omega_uj · lp_u`. `Phi` is `[N_models, N_prompts, d]` float64. No feature standardization. Prompts need ≥ `d·l_chunk` bytes (16·32 = 512).

**Normalization** (`episodes.loss.fit_predict`, not in the readout): center `Phi` and `S` with the fit-set means; divide `S` by `sigma_k` = std (ddof 0) over **all** train models (1 if tiny or `standardize=false`). `sigma` and the means are undone on output.

**Ridge** (`RidgeReadout`, float64, no intercept): `lam = lambda0·N` (if `scale_with_n`); `W = (PhiᵀPhi + lam I)⁻¹PhiᵀS` if `d ≤ N`, else the equal dual form. `W [d,K]`. Accepts a leading prompt dim (`supports_batch`).

**Losses** (all in "search units": squared error / sigma², mean over models × benchmarks):
- Episode: fit on `in`, `l_e = mean_{out,K} ((pred − S_out)/sigma)²` (unclipped). Step loss = mean over episodes.
- Selection (`lofo_loss`, `LofoSelector`): every train family predicted from all the others, unclipped, same `sigma`; always the same models and folds, so values of different steps compare. Optimistic: the search optimizes on these families.
- **Benchmark weights** `w_k = clip(1 − noise_k / var_k, 0, 1)`, `noise_k = mean p(1−p)/n_k` over train models. Episode and selection losses are weighted means over benchmarks (`Σ w_k e_k / Σ w_k`). The readout fit is not weighted (ridge fits each column separately, so W would not change). λ0 CV, baselines, `eval/*` metrics: unweighted. Off with `episodes.benchmark_weights=null`.
- lambda0 CV (`select_lambda0`): leave-one-family-out (≤ 10 families) or 10 family groups; grid 1e-4…10; ties → smaller.

**Gradient for GCG.** Autograd through centering + `linalg.solve` gives `G = dL/dPhi`. For the active models only: `a_u = Σ_j omega_uj g_j/|c_j|`, then `dL/dX[u,v] = (dE/d embed_u)·W_E[v] + a_u·log_softmax(logits_{u−1})[v]` (input path + target path), `omega` and `|c|` held fixed, summed over models. No straight-through estimator. `gradients.prompt_token_grad`, `FeatureExtractor.token_gradient`.

**Inference:** `clip(s_bar + ((f − f_bar)W)·sigma, 0, 1)` (`FittedPredictor.predict`).

## 6. Data layer

JSON is the main format. Parquet files are old backups (`Registry` and `ScoreTable` load both by suffix). Default paths: `onepunch/data/paths.py` and, for Hydra, `paths.*` in `configs/config.yaml`.

**`data/registry/registry.json`** `{"schema":"onepunch.registry/1","models":[row]}`. Row (`REGISTRY_COLUMNS`): `model_id, revision, family, root_model, parents[], tokenizer_hash, vocab_size, params_b, arch, moe, merged, release_date, dtype, loader, trust_remote_code, chat_template, on_hub, tier, split, surrogate_group`.
- `Registry`: `load save upsert(prefer="new"|"old", by_model) filter(...) spec specs families model_ids .df`. A null cell never satisfies a filter.
- `select_pool(reg, cfg.pool)`: pool keys `description, model_list (str or list), model_ids, where` (= `Registry.filter` args). Other keys raise.
- `tier`: S if params ≤ 4B else R. `loader`: `hf`, or `unsupported_*`.

**`data/scores/scores.json`** `{"schema":"onepunch.scores/1","models":{id:[{source, revision, protocol_version, date, scores:{bench:{score, stderr, n_items}}}]}}`. In memory: long table (`SCORE_COLUMNS`).
- Duplicate (model, revision, benchmark, source): newest date wins.
- `ScoreTable.matrix(ids, benches, sources, protocol_version)` → `S[N,K], mask`. **First source in `sources` wins per cell.** Config passes `[archive, ours]` to it unchanged (`load_population`, `predict`), so archive wins. (The method's own default is `("ours","archive")`; do not rely on it.)

**`data/benchmarks.yaml`**: per benchmark `lm_eval_task, metrics[], n_shots, n_items, archive_raw_column`.

| name | task | metric | shots | items |
| --- | --- | --- | --- | --- |
| ifeval | leaderboard_ifeval | mean of prompt- and inst-level strict acc | 0 | 541 |
| bbh | leaderboard_bbh | acc_norm | 3 | 5511 (our runs report 5761) |
| math_lvl5 | leaderboard_math_hard | exact_match | 4 | 1324 |
| gpqa | leaderboard_gpqa | acc_norm | 0 | 1192 |
| musr | leaderboard_musr | acc_norm | 0 | 756 |
| mmlu_pro | leaderboard_mmlu_pro | acc | 5 | 12032 |

**Model lists** (`data/models/*.yaml`, key `models:`): bare id, or mapping with `model_id, chat_template, lmeval_model_args, moe, split, family, tier, loader, trust_remote_code, dtype, note`. Lists: `smoke`, `tier_s_round1`, `val_round1`, `expansion_r2` (stage 2), `gate0`.
**`data/registry/hub_parents.json`**: `{model_id: [parents]}` cache from Hub cards.
**`data/prompts/`**: `generic_passage.txt` (1899 bytes, the initial prompt), `handwritten_probe.txt` (1120 bytes).

Modules: `census` (archive → registry + scores, pure; `resolve_roots`), `hub` (Hub metadata → row: `fetch`, `walk_parents`, `new_row`, `apply_hub`, `enrich_models`), `weights.ensure_weights` (download to the store + symlink into `HF_HOME/hub`, safetensors only).

| Data script | Use |
| --- | --- |
| `pull_open_llm_leaderboard.py [--refresh]` | snapshot → registry (fills nulls only) + `source=archive` scores |
| `hf_to_registry.py <lists> [--refresh --no-pin --parents-only]` | Hub metadata, tokenizer hash, pinned sha |
| `assign_splits.py` | re-run root, family, split, surrogate_group for **every** row |
| `add_model.py` | stage-2 entry point (section 8) |
| `run_groundtruth.py` | older lm-eval path, no gen/ll split: use `add_model.py` |
| `check_reproduction.py [--model-ids …]` | Gate 0 table; exit 0 pass, 1 fail, 2 no pairs |
| `discover_finetunes.py <bases>` | print candidate fine-tunes (review by hand) |
| `select_pool_models.py --out …` | make a model list from the registry |
| `download_models.py --pool X [--evict --dry-run]` | prefetch weights into the normal HF cache (ignores the store) |
| `convert_to_json.py` | one-off parquet → JSON |

## 7. Splits (`onepunch/data/splits.py`, `data/splits.yaml`)

**Since 2026-12-14: lineage splits, frozen** (`.claude-plans/plan_interpolation.md`). Main claim = interpolation:
predict models of unseen lineages inside the size / architecture range of train. Extrapolation = stress tests.
- **family** = lowercased root of the parent chain, then `family_aliases` (the LOFO unit, registry `family`).
- **lineage** = family, then `lineage_aliases` (lab-level series, e.g. all Qwen; no match = the family). The split unit, registry `lineage` (column added 2026-12-14; old files load with nulls).
- `lineages:` in `splits.yaml`: `train [qwen, llama3, gemma, smollm, granite, smol_llama]`, `test [mistral, phi, falcon, olmo, internlm, exaone]`, `dev [tinyllama, pythia, bloom, gpt-neo, stablelm2]`, `size_max_b 15`, `seen_models: seen_models_2026-12-14.yaml` (143 models of the smoke / tier_s / tier_s2 pools, whose results were looked at).

`_lineage_splits`, in order (per-model overrides win last):
1. Unscorable (loader `unsupported*`, `excluded_archs`, merge without one common root) → `excluded`.
2. Train lineage: params > 15B → `stressS`, else `train` (MoE / hybrid variants too, for architecture diversity).
3. Dev lineage → `dev`.
4. Test lineage: seen → `dev`; MoE / hybrid / recurrent (`testC.archs` or `moe` flag) → `stressC`; params unknown → `dev`; > 15B → `stressS`; family released after `cutoff_date` 2025-03-13 → `stressT`; else **`testI`**.
5. Lineage in no list (origin unknown): seen → `dev`; MoE / hybrid → `stressC`; else `excluded`.

| Split | Role | Registry (scored) |
| --- | --- | --- |
| train | search + readout | 700 (698) |
| testI | FROZEN interpolation test (main claim): unseen lineages, dense, ≤ 15B | 119 (mistral 54, phi 38, falcon 17, internlm 4, exaone 3, olmo 3) |
| stressS | FROZEN: > 15B (train and test lineages) | 114 |
| stressC | FROZEN: MoE / hybrid / recurrent of test / unknown lineages | 50 |
| stressT | FROZEN: test-lineage families after the cutoff (empty; for new models we score) | 0 |
| dev | already evaluated, or dev lineages: free for development, never for claims | 69 |

**The frozen list is `data/frozen_tests_2026-12-14.yaml`** (283 rows, `model_id@revision`). Never use frozen models to choose anything. `roles.eval` defaults to `[dev]`; pass the frozen splits explicitly only for final results. Registry backup before the change: `data/registry/registry.before_lineage_2026-12-14.json`.
The old family rule (lists calib / testS / testB / testA / train, cutoff → testB, ≥ 3 models → train) is still in the code and is used when `splits.yaml` has no `lineages:`. Runs before 2026-12-14 used it (splits train, calib, testA, testB, testC, testS).

`surrogate_group`: train models whose `tokenizer_hash` equals a reference model's. Groups (since 2026-12-14): `qwen2` 40 (Qwen2, Qwen2.5, Qwen3, R1-distill-Qwen: one hash, it ignores added/special tokens), `smollm2` 16, `gemma3` 12, `granite4` 6 (incl. the 2 hybrid Granite-4.0-H; their gradient is slow, 30-65 s), `llama3` 5. Before: only `qwen2`, `llama3`. Only these models give gradients; the groups take turns every `rotate_every` steps.

**Cross-fit** (`.claude-plans/plan_crossfit.md`): `train.holdout_lineages=[...]` removes these train lineages from search, selection, lambda0 CV and readout fit (`utils.experiment.split_holdout`); they are scored as split `xfit`. Folds: `scripts/make_crossfit_folds.py --pool tier_s2 --k 5` -> `data/crossfit_folds_tier_s2_k5.yaml` (5 groups of whole lineages: qwen 41 | smollm 18 | granite 13 | gemma 12 | llama3+smol_llama 9). Runner `run_crossfit.sh` (control `search=none` + GCG per fold; `RUN_GCG=0` = controls only), report `scripts/crossfit_report.py <parent> --folds FILE` (per-fold, pooled, per-lineage loss, decision rules).

## 8. Ground truth with lm-eval

`scripts/add_model.py` (one model id, or `--list`), per model:
1. Hub metadata → row (gated/missing: skipped, rolled back). 2. Checks: ≤ `--max-params-b` 2.1, loader hf, arch allowed. 3. Split override, `assign_splits` on the whole registry, save. (`--skip-run` stops here.) 4. Chat template: list entry, else registry value; `--chat-template on|off` for ids given on the CLI. 5. Weights → store + symlink. 6. lm-eval. 7. Parse → `scores.json`, saved after each model. Missing benchmarks fail the model unless `--allow-partial`.
One failing model never stops the batch; exit code 1 if any failed. Useful flags: `--dry-run` (plan only), `--smoke N` (→ `lmeval_runs/_smoke`, never scored), `--only-split`, `--force-rerun`, `--model-args k=v`.

- **Two lm-eval calls per model.** `gen` = ifeval + math_hard at batch 32; `ll` = bbh, gpqa, musr, mmlu_pro at `auto`. (With `auto`, generation gets batch 1 ≈ 11 h/model.) Then `results_merged.json`.
- **Resume.** Finished parts are reused; a crashed part resumes from `lm_cache/` (deleted only on success). Safe to stop and restart.
- **Output.** `data/lmeval_runs/<org>__<name>/{gen,ll}/…results_*.json, lm_eval.log, status.json, results_merged.json`. Failure: `status.json` has `failed_part`, `part_log`, `results: null`.
- Qwen3, EXAONE-4.0 and Hunyuan instruct run with `enable_thinking=False`.
- Mamba-type models need `mamba-ssm` + `causal-conv1d` in the env, else a slow path runs out of memory.

**Gate 0** (`groundtruth/reproduce.py`): `|ours − archive| ≤ 2·sqrt(se_o² + se_a²)` for 4 models × 6 benchmarks. **Passed 24/24**, so `ours` may be mixed with `archive`. Stderr: binomial for archive and ifeval, lm-eval's own otherwise.

## 9. Features and model pool

- `FeatureExtractor` (default `FeatureSource`): model-major. For each model it loads once, scores all uncached prompts, releases. `backend.dtype` overrides the registry dtype (default **float32**: bf16 features moved ~3% of the between-model spread with batch composition).
- `HFBackend`: batch 8, right padding, sdpa (→ eager fallback), fp32 LM head, `AutoModelForCausalLM`. Only `loader="hf"`; `hf_vlm_text` raises.
- `ModelPool`: LRU of weights in host RAM (`pool_ram_gb` 60), moved to GPU on `acquire`, dropped from GPU on `release`. `compact_host` stores lossless bf16 copies. `pin_memory` is off (it caused a host OOM). No OOM retry, no torch.compile.
  **`pool_ram_gb` does not limit the RAM of the process**: it counts only the bf16 host copies. Why RSS goes far above it: (1) a new model loads in float32 on the CPU, then `_host_copies` makes the bf16 copy (about 6 bytes/param at the same time; a 3.8B model ≈ 23 GB); (2) `acquire` evicts only **after** the load, so the pool is over budget during each load; (3) heap fragmentation from load/evict cycles (likely, not measured); (4) the pool stays full (60 GB) also in the evaluation, where each model is used once. Measured: `step_families=null` → RSS 112 GB, OOM-killed at step 16 (2026-12-04). Cyclic pools → RSS min ≈ 60 GB, peaks 104–106 GB during the search (the selection check over 85 models sets the peak), then killed at 108.6 GB while it loaded a 3.8B testS model in the evaluation (2026-12-09). **Fix since 2026-12-13:** before the evaluation `train` calls `ModelPool.set_capacity(train.eval_pool_ram_gb)` (default 0): idle host copies are evicted, `trim_host_heap()` (gc + glibc `malloc_trim`) gives the memory back, and each evaluation model then loads straight to the GPU and is freed on release. Not built yet: evict before load, `malloc_trim` after each eviction (the search peaks of ~105 GB remain).
- `LogprobCache`: `data/cache/logprobs/<model>@<rev>.<dtype>/<sha16(p)>_<sha16(p0)>.npz` + 200k-item RAM LRU. Stores **per-token** log-probs, so a new `d` needs no new forward pass. **Not in the key:** tokenizer, transformers version, attention type, batch size. No invalidation: delete the folder.
- `ParamFeatures` (`features=log_params`): `log(params_b)`, ignores the prompt. Use with `search=none`.

## 10. Search

`SearchLoop.run`, one step `t`:
1. `schedule(t)` → active surrogate group (`(t // rotate_every) % n_groups`) and its tokenizer.
2. `objective.new_step`: take the next **step pool** every `redraw_pool_every` steps or when the group changes. `step_pool_mode: cyclic` (default): train models split by family into pools of ≤ 24 (`partition_step_pools`), used in turn, so every model is used once per cycle (a new cycle starts when all pools are used); `random`: 8 families × 3 models drawn independently, ≥ 1 active model forced in (cyclic adds one if a pool has none); draw 8 fresh episodes inside it.
3. GCG `before_step`: `G` from episode loss; token gradient, one model at a time. No active model → random swaps + warning.
4. `propose`: per candidate, random position(s), random token from that position's top-256 (most negative gradient, allowed ids = printable ASCII); keep if `tok(detok(ids)) == ids` for the **active** tokenizer. 64 candidates, up to 4× oversampling.
5. Constraints: UTF-8, NFC, 512…2048 bytes, ≤ 1024 tokens under one tokenizer per distinct hash in the **whole** pool.
6. Exact check: `[current] + candidates` on every step model, same episodes. Accept the argmin (tie → current). **There is no screening level.**
7. Every `select_every` steps: selection loss (`LofoSelector`, all train models). Strict improvement replaces `best`; else `stall += 1`; stop at `patience`. The initial prompt is the first `best`. Extra check at the end. (Called without a selector, `SearchLoop` takes the lowest step loss; `train` always passes one.)

**Episodes** (`EpisodeSampler`): standard (family-disjoint) or, with prob `rho` 0.25, tokenizer-disjoint as well. The active group is inner in half of the standard episodes, outer in the other half, inner in tokenizer-disjoint ones. Family-disjointness always holds; sizes shrink with one warning if infeasible. `n_in` 15, `n_out` 9, `n_fam_cap` 3.

Other optimizers: `RandomSwap` (Qwen2.5-0.5B tokenizer), `BestOfN` (random prompts), `none`. Randomness: one `np.random.Generator` from `cfg.seed`. **Checkpoint, no resume**: after every selection check (initial prompt, every `select_every` steps, the end) `SearchLoop` calls `pipeline.write_search_checkpoint` -> `<run>/checkpoint/`. A failed checkpoint write is logged and the search goes on. There is no resume of the optimizer state; to use a stopped run, start a new run with `train.init_prompt=<run>/checkpoint/best_prompt.txt` (`search=none` = readout + evaluation only; `search=gcg` = a new search from that prompt, with a new rng and episodes).

**Cost** (tier_s, 20 steps, 3520 s, old val set of 17 models): warm step ≈ 88 s (gradient ≈ 9 s with 12 active models, 2–3 s with 3). The first step after a validation or pool redraw costs ≈ 500–600 s: the full pass over 65 models (train + old val) pushed weights out of the 60 GB pool (261 evictions in that log). tier_s2, `step_families=null`, 64 episodes: ≈ 20 min per step (about 110 evictions per step), then OOM-killed at step 16. tier_s2, cyclic pools (≈ 21 models), 64 episodes: median step 92 s; a step with a selection check (85 models) 13–16 min; 190 steps = 12.3 h, most of it in the selection checks.

## 11. Evaluation and run files

Metrics (`eval/metrics.py`): `<metric>/<bench>` and `<metric>/mean` for `spearman pearson rmse mae mse within_spearman`. **rmse and mae are in score points (×100); mse is not.** `loss` = search units. Family-bootstrap CIs only for spearman and pearson, only with > 1 family.
Baselines (`eval/baselines.py`): `mean` (constant, so its Spearman/Pearson are NaN), `log_params` (ridge on log size). `train_lofo` = leave-one-family-out, clipped. `train/lofo_loss` = CV, unclipped, so do not compare it with `eval/train_lofo/loss`.

| File in `runs/<date>/<time>_train/` | Content |
| --- | --- |
| `metrics.json` | written after each evaluation split, final at the end; `metrics_complete` false until then (`report_metrics.py` prints INCOMPLETE). Flat keys: `n_train_models, lambda0/{init,final}, select/{init_loss,best_loss}, search/benchmark_weight/<b>, prompt_changed, steps_run, stopped_early, train/lofo_loss, eval/<split>/…, baseline/<name>/<split>/{loss,mae,rmse,spearman,pearson}` |
| `history.json` | first record `{step:-1, select_loss}` (initial prompt; runs before 2026-11-29: `val_loss`); then per step `loss` (optimistic, after selection), `loss_before` (honest), `accepted, n_proposed, n_valid, wall_time, gcg/*`, `select_loss` |
| `artifact/` | `prompt.txt, predictor.npz (W, f_bar, s_bar, sigma, meta), config.yaml, train_models.txt` |
| `predictions/<split>.csv` | since 2026-12-14: one row per (model, predictor) for train, train_lofo, xfit and each eval split; columns `model_id, family, lineage, predictor (prompt, mean, log_params), pred/<b>..., true/<b>...` |
| `checkpoint/` | search runs only, written during the search: `best_prompt.txt` (lowest selection loss so far), `current_prompt.txt`, `history.json` (same format as above), `state.json` (`steps_done, finished, best_select_loss, best_at_step, init_select_loss, stall, wall_time_s, best_prompt_bytes, prompt_changed`) |
| `train.log`, `.hydra/`, `describe/` | logs, config, describe_run output |

Read a run with `scripts/report_metrics.py <run_dir> [--per mae]`. `t1_baselines` writes `t1_baselines.csv`, `gate1.json`.
Gates: **0** coded (`reproduce.py`); **1** coded (`t1_baselines.py`: passage beats log_params by ≥ 0.05 Spearman, CI lo > 0, RMSE ≥ 1.5 × noise ceiling); **2, 3** judged by hand.

## 12. Config and commands

Defaults: `backend=hf features=chunk16 readout=ridge episodes=default search=none pool=smoke logger=wandb`.

| Key | Default |
| --- | --- |
| `scores.sources` / `benchmarks` / `protocol_version` | `[archive, ours]` / the 6 / `oll_v2` |
| `roles.train / eval` | `[train]` / `[dev]` (frozen splits testI / stress* only when passed explicitly; before 2026-12-14: testA, testB, testC, testS, calib) |
| `episodes` | 8 episodes, n_in 15, n_out 9, step pool ≤ 8 × 3 (`step_pool_mode: cyclic`), `benchmark_weights: noise` |
| `train.init_prompt, cv_lambda0, n_boot, baselines, eval_pool_ram_gb` | `generic_passage` (or a path ending in `.txt`), `true, 1000, [mean, log_params], 0` |
| `features` | `chunk1 chunk16 chunk64` (`d`, `l_chunk 32`, `prefix "\n"`), `log_params` |
| `search` | `none random_swap best_of_n gcg` (gcg: 64 cands, top_k 256, groups [qwen2, llama3, gemma3, smollm2, granite4], rotate 10, steps 200, select_every 10, patience 5) |
| `pool` | `smoke` (12), `tier_s` (88), `tier_s2` (141), `tier_r` (readout/eval, ≤ 14B) |
| `logger.mode` | online / offline / disabled |

```bash
PY=/media/volume/DoubleSteeringLLM/miniconda3/envs/onepunch/bin/python
$PY scripts/describe_run.py pool=tier_s2 search=gcg          # what a run would use (no GPU; makes a runs/ folder)
./run_train.sh                                               # USER runs this (script defaults: tier_s2, gcg, chunk16, 500 steps, select_every 5, patience 10, 64 episodes)
$PY train.py pool=smoke search=gcg search.loop.steps=3 logger.mode=disabled
$PY predict.py predict.artifact=<run>/artifact predict.model_ids=[Qwen/Qwen2.5-0.5B]
$PY experiments/t1_baselines.py pool=tier_s +exp.splits=[train] logger.mode=offline
$PY scripts/add_model.py --list data/models/expansion_r2.yaml --dry-run
nohup ./run_crossfit.sh > run_crossfit.out 2>&1 &                # USER runs this (5 folds x control + GCG, ~30 h)
nohup ./run_lmeval.sh > run_lmeval.out 2>&1 &                # USER runs this
```

## 13. Snapshot (2026-12-13; re-check before you rely on it)

**State.** lm-eval is done: all 141 `tier_s2` models have scores. The val set is gone and the new splits are applied. Details: newest file in `.claude/handoffs/`.

**tier_s2 runs.**
- `2026-11-30/07-57-51_train`: GCG pilot, 20 steps, random 8 × 3 pools (40 of 85 train models seen). Selection loss 0.956 → 0.803. Loss vs `log_params`: train LOFO 0.784 vs 0.868, testA 0.394 vs 0.782 (mostly bias), testB 2.766 vs 2.150, testC 2.457 vs 2.350, testS 5.652 vs 4.710. Not better than `log_params` in general.
- `2026-12-04/06-24-32_train`: GCG, `step_families=null`, OOM-killed at step 16 (see §9). Its checkpoint: selection loss 0.956 → 0.693 at step 15.
- `2026-12-09/10-06-32_train` (wandb `zgg7u3dr`): GCG, cyclic pools, default passage, 64 episodes, select_every 5, patience 10. Early stop at step 190; selection loss 0.956 → **0.551** (step ~140). Artifact saved; killed (host RAM) in the testS evaluation, so this folder has no `metrics.json`.
- `2026-12-13/09-30-36_train`: `search=none` on the saved prompt of the 2026-12-09 run (12 min, no kill with fix A). **Its `metrics.json` holds the full results of the cyclic run**; train and testA/B/C are identical to the killed run's log. Loss / Spearman vs `log_params`: train LOFO 0.564 / 0.605 vs 0.868 / 0.366; testA 0.345 / 0.282 vs 0.782 / 0.304; testB 2.835 / 0.026 vs 2.150 / 0.136; testC 2.721 / 0.028 vs 2.350 / 0.112; testS 6.795 / −0.092 vs 4.710 / 0.468 (pilot 5.652); calib 1.002 vs 0.571 (2 models: noise). Good on train, testA better mostly by bias, no ranking skill on testB/testC, testS worse than the pilot.
- Slides of both runs: `docs/report_2026-11-30_gcg.html` (+ an owner-only claude.ai artifact, link in the handoff).
- 2026-12-14, lineage splits (train 93, dev 48): `04-44-56_train` passage, `04-52-08_train` cyclic (search=none). Cross-fit controls `runs/2026-12-14/08-40-45_xfit` (passage, 5 folds): pooled held-out loss 1.041 vs log_params 0.859 vs mean 1.112.

**Registry** 4552 rows (lineage splits, 2026-12-14): train 700, testI 119, stressS 114, dev 69, stressC 50, excluded 3500. **Scores** archive 4497 models, ours 57 (53 new + 4 Gate 0).

Pools before 2026-12-14 (old family splits): smoke 12, tier_s 88, tier_s2 141 (train 85, 17 families). Now tier_s2 = train 93, dev 48, no frozen model.

tier_s2 train: 40 qwen2, 5 llama3, 40 with no surrogate group (all Gemma-3 and SmolLM2 models among them). Weights: gpqa 0.36, musr 0.69, bbh 0.97, others ≈ 1. (old 85-model train set)

**Older results (tier_s, seed 0; runs before the val set was removed)**

| Run | val loss init → best | testA loss / MAE | note |
| --- | --- | --- | --- |
| baseline mean | (val MAE 10.81) | 0.635 / 3.25 | |
| baseline log_params | (val MAE 8.43) | 0.842 / 4.00 | train lofo 0.938 (best) |
| 2026-10-17/08-18-40 random_swap 20 | 9.744 → 9.467 | 0.550 / – | prompt changed, lofo 0.948 |
| 2026-10-24/14-48-27 gcg 20 | 9.744 → 9.744 | 0.698 / 3.29 | val never improved, initial prompt kept, lofo 1.012 |

**Gate 1 failed** on tier_s (2026-10-16/18-23-43, 50 models, train + monitor = old val): passage_d16 Spearman 0.163 vs log_params 0.309.

## 14. Gotchas

1. **No validation set** (user decision 2026-11-29). Nothing independent of train checks overfitting to the train families, and the selection loss is optimistic. All settings (`d`, steps, candidates, weights) must be chosen on train; a test split used to choose anything is no longer a clean test. `docs/formulation_draft.txt` still describes val families: the paper text must change. Old val: 17 models up to 3.8B; its loss was mostly size shift, so old val losses (9.7 …) do not compare with selection losses. Size test now = `testS`: compare `eval/testS/*` with `baseline/log_params/testS/*`. tier_s GCG run, same 17 old val models: val MAE 9.33 (prompt), 8.43 (log_params), 10.81 (mean).
2. Step loss after selection is optimistic (best of 65 on 8 noisy episodes). Use `loss_before`; it is noisy too (new episodes each step).
3. lambda0 is frozen during the search. Re-selected only for p*.
4. Noisy benchmarks: across tier_s2 train models, 64% of the gpqa variance and 31% of musr is sampling noise (binomial), hence their weights 0.36 and 0.69. A pool without spread gets lower weights (smoke: gpqa 0).
5. calib has 2 models in 1 family: no CIs, no real calibration yet.
6. `readout.cv.max_folds` in the config is **not** read; `select_lambda0` always uses its own default (10).
7. `search.surrogate.rotate_every` should equal `episodes.redraw_pool_every`.
8. The initial prompt is not checked against the constraints.
9. Early stop: with the `run_train.sh` defaults (500 steps, select_every 5, patience 10) a run stops 50 steps after the last strict improvement. There is no `min_delta`: very small gains reset the count.
10. `load_population` drops models with any missing score (one warning line only).
11. A missing `tokenizer_hash` becomes a unique placeholder, so that model counts as its own tokenizer.
12. `find_results` uses a recursive glob: do not mix `run_groundtruth.py` (no split) with `add_model.py` runs of the same model.
13. `download_models.py` ignores the weights store; `ensure_weights` raises on a dangling symlink in `HF_HOME/hub`.
14. `chunk_features_torch` is used only by tests. `types.py` protocols are shared: change with care.
15. Score `date` of `ours` rows is the parse date, not the run date.
16. Feature extraction for the new architectures in the `onepunch` env worked in the 2026-11-30 run (all test splits were evaluated).
17. Hunyuan-0.5B/1.8B-Instruct and MobileLLM-R1-950M (testB) are near chance on MMLU-Pro. Cause not known.
18. Runs before 2026-12-13 wrote `metrics.json` only at the very end, so a kill in the evaluation lost all eval and baseline numbers (the `eval <split>` lines in `train.log` remain). Now it is written after each split; the baselines are still computed only at the end. The artifact is saved before the evaluation, so `search=none` + `train.init_prompt=<run>/artifact/prompt.txt` recovers a run.
19. GCG can swap in offensive words (seen in two runs). Check the prompt text before you publish it.

## 15. Planned, not built

In the formulation or `.claude-plans/initial_plan.md`, but no code: candidate screening; evolutionary / LLM-rewrite optimizers; ablation switches (joint loss, fixed split, frozen-W gradient); MLP readout; error bars from calib; per-tokenizer test results; quantized-model test; n-gram contamination check; black-box variant; KV-cache reuse across candidates; search resume (optimizer state, rng); automatic Gates 2 and 3.

## 16. Stale docs

`README.md`, `configs/README.md`, `data/README.md`, the `config.yaml` comments and some docstrings were updated on 2026-11-29. Still old:
- `.claude-plans/plan_milestone1.md`: historical (has a banner). `.claude-plans/initial_plan.md`: hardware and pool sizes are larger than what we have; see section 15 for what is not built.
- `.claude-plans/plan_model_expansion.md` is current for stage 2 decisions and contracts.
- Old runs call the val split `monitor`.

## 17. How to extend

| Add | Do |
| --- | --- |
| Optimizer | class with `propose(state) -> list[bytes]` (optional `before_step(objective, state)`, `last_stats`); YAML in `configs/search/` |
| Readout | subclass `Readout` / `FittedReadout`; YAML in `configs/readout/`. Gradient search needs a differentiable `fit` |
| Feature source | class with `d`, `features()`, `from_cfg()` (+ `token_gradient` for GCG); set `features._target_` |
| Backend | implement `LogprobBackend`; set `backend._target_`; new `spec.loader` → `hf_backend.load_model` |
| Pool | model list in `data/models/` + `configs/pool/<name>.yaml` |
| Model | `add_model.py` (stage 2), or list + `hf_to_registry.py` + `assign_splits.py` (archive) |
| Benchmark | `data/benchmarks.yaml` + score rows + `scores.benchmarks` |
| Surrogate group | `surrogates` in `data/splits.yaml` → `assign_splits.py` → `configs/search/gcg.yaml` `groups` |
| Experiment | script in `experiments/` with `start_run`, `load_population`, `load_prompt` and `EXP_DEFAULTS` (`+exp.k=v`) |
