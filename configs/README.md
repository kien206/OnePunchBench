# Configs

All entry points (`train.py`, `predict.py`, `experiments/*.py`) load `config.yaml` with Hydra. It picks one file from each **group** folder below and adds a few top-level blocks. Change anything from the command line:

```bash
python train.py search=random_swap                 # pick another file in a group
python train.py search.loop.steps=500 seed=3       # change one value
python train.py search.optimizer.n_candidates=64 episodes.n_episodes=16 readout.lambda0=0.01
python train.py -m seed=0,1,2 features=chunk1,chunk16    # sweep (multirun): 6 runs
python train.py --cfg job                          # print the composed config and exit
```

Each run saves its full resolved config to `runs/<date>/<time>_<script>/.hydra/config.yaml`, and the trained artifact also keeps a copy.

## Where the "training settings" are

This method has **no learning rate and no gradient-descent optimizer** (formulation, Bilevel section):
- The readout is ridge regression, solved in closed form.
- The prompt is optimized by **discrete search**: propose candidate prompts, score each exactly, keep the best.

The knobs that play the role of "optimizer, learning rate, epochs, early stopping, regularization":

| What you'd call it | Where | Keys |
| --- | --- | --- |
| Optimizer (prompt search algorithm) | `search/*.yaml` → `optimizer` | `_target_` picks the class. `random_swap`: `n_candidates`, `allowed` tokens, surrogate `tokenizer`. `best_of_n`: `generator`, `length_bytes`, `n_candidates`. `gcg`: `n_candidates`, `top_k`, `n_replace`, `allowed`, plus `search.surrogate` (`groups` that give gradients, `rotate_every`) |
| "Step size" | `search.optimizer` | Candidates per step (`n_candidates`). Each candidate is a single-token swap, so steps are small by design |
| Epochs / iterations | `search.loop` | `steps` |
| Early stopping | `search.loop` | `select_every` (check the selection loss, i.e. leave-one-family-out error on train, every N steps) and `patience` (stop after N checks without improvement) |
| Batch / minibatch | `episodes/*.yaml` | `n_episodes` per step, `n_in`/`n_out` models per episode, `step_families` × `step_models_per_family` models loaded per step, `redraw_pool_every`, `step_pool_mode` (`cyclic`: every model once per cycle; `random`) |
| Regularization | `readout/ridge.yaml` | `lambda0` (λ = λ0·N) and the `cv.lambda0_grid` searched when `train.cv_lambda0=true` |
| Model size / capacity | `features/*.yaml` | `d` (chunks = features), `l_chunk` (bytes per chunk, so \|p\| ≥ d·l_chunk) |
| Search constraints | `search.constraints` | `max_bytes` (L_in) and `max_tokens` (n_max) |
| Data | `pool/*.yaml`, `roles`, `scores` | Which models are loaded, what each split is used for, which benchmarks are predicted |
| Initialization | `train.init_prompt` | `data/prompts/<name>.txt` |
| Seed | `seed` | Episodes, candidates and bootstrap all derive from it |

If a readout trained by gradient descent is added later (e.g. the MLP ablation), its learning rate, optimizer and epochs go in **its own** readout file, e.g. `readout/mlp.yaml`:

```yaml
_target_: onepunch.readout.mlp.MLPReadout   # subclass of onepunch.readout.base.Readout
hidden: 64
lr: 1.0e-3
weight_decay: 1.0e-4
epochs: 500
optimizer: adam
```

Select it with `python train.py readout=mlp readout.lr=3e-4`. Each file holds the settings of the component it builds. No global "lr" exists, because the components that need one differ.

## Groups

| Group | Files | Built by | Contents |
| --- | --- | --- | --- |
| `backend/` | `hf.yaml` | `FeatureExtractor.from_cfg` | Model loading. `dtype` defaults to **float32**: E0 showed bf16 features depend on batch composition. Also `batch_size`, `attn_implementation`, and `pool_ram_gb` (host RAM for the model cache; pinned only with `pin_memory: true`) |
| `features/` | `chunk1`, `chunk16`, `chunk64`, `log_params` | `onepunch.features.build_feature_source` | **The feature map** `f(M, p)`: `_target_` picks the class (see "Feature maps" below), and the other keys are its settings. For chunk*: `d`, `l_chunk`, prefix `p0`, `persist` |
| `readout/` | `ridge.yaml` | `onepunch.readout.build_readout` | Readout class plus its hyperparameters. `cv` is used only for λ0 selection |
| `episodes/` | `default.yaml` | `EpisodeSampler.from_cfg`, `build_step_pool_cfg` | Inner/outer sizes, per-family cap, ρ (tokenizer-disjoint fraction), episodes per step, step model pool, σ-standardization, `benchmark_weights` (`noise` = weight 1 − sampling-noise share per benchmark in the search loss, `null` = equal) |
| `search/` | `none`, `random_swap`, `best_of_n`, `gcg` | `onepunch.search.build_optimizer` | `optimizer` (null = no search; train only the readout on the initial prompt), `loop`, `constraints` |
| `pool/` | `smoke`, `tier_s`, `tier_s2`, `tier_r` | `onepunch.data.select_pool` | **Which models are loaded**, nothing else: `model_list` (file(s) in `data/models/`), `model_ids` (inline) and `where` (conditions on registry columns, i.e. `Registry.filter` arguments such as `max_params_b`, `on_hub`, `max_per_family`). Unknown keys are an error |
| `logger/` | `wandb.yaml` | `onepunch.utils.wandb_logger.Logger` | `project`, `entity`, `group`, `tags`, and `mode`: `online`, `offline` or `disabled` |

## Models, splits and roles: how a run decides what to use

Three things, each in one place:

1. **Pool** (`pool/*.yaml`): which models are loaded at all.
2. **Split** of each model (column of `data/registry/registry.json`): assigned once per *family* by `scripts/assign_splits.py`, using the rules in `data/splits.yaml`:

   | Split | Meaning |
   | --- | --- |
   | `train` | Search episodes, prompt selection (leave-one-family-out error) and the final readout |
   | `calib` | Archive families: error bars only |
   | `testA` | Held-out archive families of the same era |
   | `testB` | Families released after the leaderboard closed (2025-03-13) and families listed as testB in `data/splits.yaml`. They need our own lm-eval scores, so only pools with stage 2 models (`tier_s2`) have them |
   | `testC` | Held-out architectures (MoE, hybrid, recurrent) |
   | `testS` | Families of larger models (2.5B and up; larger than every train model of `tier_s` / `tier_s2`): size extrapolation. Shows whether the method only learns model size; compare with `log_params` |
   | `excluded` | Unusable: mixed-root merges, unsupported architectures, families with fewer than 3 models |

3. **Roles** (`roles:` in `config.yaml`): which splits of the pool train and evaluate. Example: `roles.eval=[testA]`.

Models without a score on every benchmark in `scores.benchmarks` are dropped. To see the result for any config before running it:

```bash
python scripts/describe_run.py pool=tier_s            # models/families per role, weights cached or not
python scripts/describe_run.py pool=tier_s --models   # ... and every model id
```

## Top-level blocks in `config.yaml`

- **`scores`**: what is predicted.
  - `benchmarks`: the six OLL v2 benchmarks; keys of `data/benchmarks.yaml`.
  - `sources: [archive, ours]`: leaderboard archive scores, then our lm-eval scores. The first source that has a value wins. Use `[archive]` for stage 1 runs.
  - `protocol_version`: scores from different evaluation protocols are never mixed.
- **`roles`**: see above.
- **`train`**: `init_prompt`, `cv_lambda0`, `n_boot`, `baselines` (`[mean, log_params]`: prompt-free reference
  metrics written to `metrics.json` as `baseline/<name>/...` and printed by `scripts/report_metrics.py`; `[]` = off),
  `eval_pool_ram_gb` (`0`: empty the model pool before the final evaluation and load each evaluation model straight
  to the GPU; each is used once, and a full pool plus a large testS model ran out of host RAM on 2026-12-09).
- **`predict`**: `artifact` (required), plus `model_ids` (any HF ids) or `splits` of the pool.
- **`paths`**: data locations. Override the root with `ONEPUNCH_ROOT`.
- Experiment scripts add their own options under `exp` (see each script's `EXP_DEFAULTS`). Set them with a leading `+`, e.g. `+exp.splits=[train]`.

## Feature maps

`features._target_` selects the class that turns (model, prompt) into the feature vector the readout sees. `train.py`, `predict.py` and the search all go through `onepunch.features.build_feature_source(cfg)`. The artifact stores the whole `features` group, so `predict.py` rebuilds the same feature map.

| File | `_target_` | Features |
| --- | --- | --- |
| `chunk16.yaml` (default), `chunk1`, `chunk64` | `onepunch.features.extractor.FeatureExtractor` | Byte-chunked log-probs of the prompt (formulation, Eq. chunk) |
| `log_params.yaml` | `onepunch.features.params.ParamFeatures` | log(parameter count), no forward pass. Ignores the prompt, so use `search=none` |

```bash
./run_train.sh features=chunk1                    # d = 1: bits per byte (or set FEATURES= in run_train.sh)
./run_train.sh features=log_params search=none    # size-only baseline, same splits and metrics
```

To add a feature map (e.g. hidden states):
1. Write a class in `src/onepunch/features/<name>.py` with an attribute `d`, a classmethod `from_cfg(cfg, persist=None, share_with=None)`, and `features(models, prompts) -> np.ndarray [N_models, N_prompts, d]`.
   - `share_with` is the other extractor in the same run. Reuse its model pool, or host RAM doubles.
2. Add `configs/features/<name>.yaml` with `_target_` and the class's settings.
3. Run with `features=<name>`.

The one hard requirement is that **feature j must mean the same thing for every model**, because a single readout W is shared by all models.

## Adding a component

1. Write the class, e.g. `src/onepunch/search/evo.py` implementing `propose(state) -> list[bytes]`.
2. Add `configs/search/evo.yaml` with `optimizer._target_: onepunch.search.evo.Evolutionary` and its arguments, plus `loop` and `constraints`. Copy these from `random_swap.yaml`.
3. Run `python train.py search=evo`.

Readouts (`readout/`), pools (`pool/`) and feature settings (`features/`) work the same way.

Secrets (`HF_TOKEN`, `WANDB_API_KEY`) never go in configs. They go in the repo's `.env`; copy it from `.env.example`.
