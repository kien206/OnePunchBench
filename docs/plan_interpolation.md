# Plan: interpolation claim, frozen tests, metadata + prompt readout

Started 2026-12-14. Status: step 1 done, step 3 done (first pass), **step 2 applied 2026-12-14** (user approved the
lineage table; rule and counts in `.claude/CODEBASE.md` §7; frozen list `data/frozen_tests_2026-12-14.yaml`,
sha256 023ed5ebe2e977448237c7cf7b830d69a3d071d3675b4b1c03c1859b7681c263). Final counts: train 700, testI 119,
stressS 114, stressC 50, stressT 0, dev 69. Lineages in no list are `excluded` (not dev).

## 1. Decisions (user, 2026-12-14)

1. **Main claim = interpolation.** Predict the scores of models from **unseen lineages** whose size and
   architecture are inside the range of a diverse train set. Extrapolation (larger sizes, new
   architectures) is a **stress test**, reported as a limitation.
2. **Freeze new test sets before the redesign.** The old testA/B/C/S results caused the redesign, so they
   are now **development** results. The frozen tests are never used to choose anything.
3. **Readout = metadata + prompt features** (residual design). The main baseline becomes a
   **metadata ridge**, not only `log_params`. The prompt must add value over it.
4. First experiment: cached features, train models only (step 3 below).

## 2. Step 3 result: does the prompt add value over metadata? (`experiments/e1_metadata_readout.py`)

Run: `CUDA_VISIBLE_DEVICES= $PY experiments/e1_metadata_readout.py pool=tier_s2 logger.mode=disabled`
(CPU, about 1 min, cache only). 85 tier_s2 train models. Nested ridge: leave one group out, lambda0 chosen
inside each fold with the same grouping. Two groupings: **family** (17, the current LOFO unit) and
**lineage** (7: qwen 41, smollm2 16, gemma3 12, llama3 6, granite4 4, smol_llama 3, tinyllama 3).
Every feature column is z-scored with the fold's training rows. Loss = search units, unweighted.
Sanity check: `cyclic` family loss 0.561 (pipeline `metrics.json`: 0.564); `log_params` 0.871 (0.868).

| Features | dim | loss family | loss lineage | Spearman lineage |
| --- | --- | --- | --- | --- |
| mean | 0 | 1.084 | 1.139 | – |
| log_params | 1 | 0.871 | 0.938 | 0.363 |
| meta_small (log params, instruct, base year) | 3 | **0.834** | **0.919** | 0.350 |
| meta (+ layers, width, ffn, kv, vocab, ctx, tied) | 10 | 0.922 | 1.019 | 0.311 |
| passage (initial prompt, d16) | 16 | 1.005 | 1.112 | 0.081 |
| passage_level (mean of chunks) | 1 | 1.055 | 1.067 | 0.029 |
| passage_shape (chunks − mean) | 16 | 0.974 | 1.058 | 0.176 |
| meta_small + passage | 19 | 0.853 | 0.954 | 0.355 |
| cyclic (searched prompt, **selected on these models**) | 16 | 0.561 | 0.708 | 0.538 |
| cyclic_shape | 16 | 0.626 | 0.711 | 0.553 |
| meta_small + cyclic | 19 | **0.522** | **0.690** | 0.570 |

Paired lineage bootstrap (a − b, 95% CI): meta + passage vs meta: loss +0.009 [−0.05, 0.12];
passage vs log_params: Spearman −0.28 [−0.35, −0.00]; passage_shape vs passage: MAE −0.33 [−0.78, −0.15];
meta + cyclic vs meta: loss −0.32 [−0.44, −0.22]. Files: `runs/2026-12-14/03-18-31_e1_metadata_readout/`
`e1_table.csv, e1_per_group.csv, e1_compare.csv, metadata.csv`.

Reading:
- **The clean prompt (initial passage) adds nothing over metadata**, and alone it is worse than
  `log_params`. This agrees with the failed Gate 1.
- **The searched prompt is much better than metadata on train**, also with lineage folds. But it was
  selected on these 85 models, so this is in-sample for the search. The development test splits show weak
  transfer. A clean number needs a **cross-fitted search** (search without one lineage fold, evaluate on
  it). This is the decisive experiment for "the prompt adds value over metadata". It needs the GPU.
- **Keep metadata small.** The 10-column set overfits: with 7 lineages the architecture columns act as
  lineage IDs. Revisit when the train set has more lineages.
- **The level of the log-probs has no signal; the shape has all of it.** `shape` is as good as or a little
  better than the raw chunks, and it removes the part that moves most with size. Cheap to adopt.
- **Lineage folds are stricter** than family folds (every loss goes up by 0.05–0.15). Proposal: select
  settings with lineage folds from now on. Folds are unbalanced (qwen = 41 of 85).
- Limit: these train models are all ≤ 2B, so size has a small range here. Metadata matters more in the
  wide train set.

## 3. Step 2: frozen tests (applied 2026-12-14; this section is the proposal as approved)

### Problem with the current splits
The split unit is the **family** (root base model, often one size: `qwen/qwen2.5-3b`). Many labs span
train and test: `smollm2` train vs `smollm` (v1) testA; a TinyLlama fine-tune train vs TinyLlama testA;
`microsoft/phi-4` train vs `phi3` testS; granite-4 train vs granite-3 testS; Gemma-2/3 train vs Gemma-1 calib;
Mistral-7B train vs Mistral-Nemo testS. So "unseen family" today is often "same lab, other version".

### Rule
**Lineage = lab-level model series** (all Qwen, all Llama-3, all Gemma, all Mistral, all Phi, all Falcon,
all OLMo, ...). A lineage is **either train or test, never both**. Architecture variants of a train
lineage (Qwen-MoE, Granite-MoE/hybrid, RecurrentGemma) go to train, so the train set gets architecture
diversity without a leak. Variants of a test lineage (Mixtral, Falcon-Mamba/H1, OLMoE) stay test.

### Scored models per lineage (archive + ours, all six scores)
"seen" = in the tier_s2 pool (its results were looked at). Others were never evaluated in any run.

| Lineage | models | never evaluated ≤ 15B | > 15B | seen | Proposed |
| --- | --- | --- | --- | --- | --- |
| qwen | 334 | 251 | 42 | 41 | train |
| llama3 | 247 | 215 | 26 | 6 | train |
| gemma | 73 | 53 | 8 | 12 | train |
| smollm | 44 | 26 | 0 | 18 | train |
| granite | 15 | 2 | 0 | 13 | train |
| **mistral** | 67 | 51 | 16 | 0 | **test** |
| **phi** | 46 | 36 | 2 | 8 | **test** |
| **falcon** | 22 | 16 | 0 | 6 | **test** |
| **olmo** | 11 | 8 | 0 | 3 | **test** |
| **internlm** | 6 | 5 | 1 | 0 | **test** |
| **exaone** | 5 | 3 | 1 | 1 | **test** |
| tinyllama, pythia, bloom, gpt-neo, stablelm2 | 31 | – | – | 13 | dev only (old, small, mostly seen) |

### Proposed frozen sets
- **testI** (interpolation, main claim): dense models ≤ 15B of the test lineages, never evaluated
  (about 110 models from 6 lineages; Mistral fine-tunes dominate, so report metrics per lineage and
  lineage-weighted).
- **stressS** (size): > 15B models. Two parts: test lineages (unseen lineage + larger), train lineages
  above the train maximum (seen lineage + larger: Qwen 32B/72B, Llama 70B, Gemma-2 27B).
- **stressC** (architecture): MoE / hybrid / recurrent models of test lineages and of lineages that are
  in no list (Mixtral, OLMoE, Falcon-Mamba/H1, DeepSeek-MoE, Jamba, RWKV, Hymba, LFM2).
- **stressT** (time): families released after the training cutoff. Needs our own lm-eval runs, later.
- **dev**: every model that was already evaluated (the 141 tier_s2 models outside train). Free to use
  for debugging, never for claims.

### How to freeze (after approval)
1. Add `lineage_aliases` to `data/splits.yaml`; a lineage-level split rule in `onepunch/data/splits.py`.
2. Write `data/frozen_tests_2026-12-XX.yaml` (model ids per frozen set, rule text, date) and record its
   sha256 in a commit. No one looks at frozen-set scores or features until the final evaluation.
3. Re-run `assign_splits.py`. Pools for the new train set get the 15B limit (bf16 forward pass on the A100).

## 4. Baseline reruns on the lineage splits (2026-12-14, tier_s2: train 93, dev 48, no frozen model)

`search=none`, cached features (< 1 min each). `metrics_complete: true`; only train, train_lofo, dev evaluated.

| Run | Prompt | lambda0 | train LOFO loss / Spearman | dev loss / Spearman |
| --- | --- | --- | --- | --- |
| `runs/2026-12-14/04-44-56_train` | default passage | 0.01 | 0.940 / 0.256 | 2.239 / 0.500 |
| `runs/2026-12-14/04-52-08_train` | cyclic (2026-12-09 search) | 0.01 | 0.702 / 0.570 | 2.421 / 0.412 |
| baseline `log_params` | – | – | **0.812** / 0.456 | **2.071** / 0.178 |
| baseline `mean` | – | – | 1.075 / – | 2.528 / – |

- The passage is worse than `log_params` on train (as Gate 1 and E1). dev (48 old test models, mixed) is
  noisy; the searched prompt is worse than the passage on dev.
- **The search overfits its own families.** 11 of the 93 train models were test models during the
  2026-12-09 search (granite3 5, smollm 2, granite-3.1 MoE 2, granite-4.0-h 2). E1 on the new train set
  (`runs/2026-12-14/04-57-38_e1_metadata_readout`), family-LOFO loss: on the 82 models the search saw,
  cyclic 0.600 vs log_params 0.809; on the 11 it never saw, cyclic **1.579** vs log_params 0.843 vs passage
  1.298. Caveat: 11 models, granite3 (2.5B, the largest train models) dominates; without it cyclic is
  about 0.69 vs 0.87.
- With lineage folds the cyclic prompt is only a little better than metadata (0.841 vs log_params 0.861;
  meta_small + cyclic 0.796).
- **Lineage folds are noise with 6 lineages** (user, 2026-12-14): qwen = 41 of 93 models, one lineage can
  flip a result. Family folds are precise but optimistic, and the search uses that bias. Neither is a good
  selection criterion now. Report both; the real fix is more train lineages (section 6).

## 5. Open decisions
1. ~~Approve the lineage table~~ (done 2026-12-14).
2. Feature dtype for the wide set: float32 does not fit > ~8B on the A100. Proposal: bf16 for all
   readout models with **one prompt per batch** (no padding, so no batch-composition effect), and recompute
   the small models in bf16 too. Measure the bf16 vs fp32 difference on the small models first.
3. Selection folds: family (precise, optimistic) vs lineage (honest, noisy with 6 lineages). Decide after
   the train-lineage expansion (section 6).
4. Shape features (`f − mean f`) as the default prompt features, plus `meta_small` in the readout.

## 6. Deferred (needs GPU): train-lineage expansion

Status: **plan only, not applied** (user, 2026-12-14: wait until more GPU is available). Goal: about 14-16
train lineages instead of 6, so that lineage folds become usable and the readout sees more pretraining
recipes.

Candidates (scored in the archive; counts = scored models):

| Source | Lineage | Models | Sizes | Note |
| --- | --- | --- | --- | --- |
| dev lineages (already seen; free to move) | tinyllama | 11 | 1.1B | 13 of the 31 dev-lineage models are in tier_s2, features cached |
| | EleutherAI (pythia + gpt-neo; + gpt-j) | 11 (+2) | 0.1-12B | one lab: merge into one lineage |
| | bloom | 5 | 0.6-7B | |
| | stablelm2 (+ stablelm-3b) | 5 (+2) | 1.6-12B | |
| excluded lab series (now `excluded`: lineage in no list) | Yi (01-ai) | 27 | 6-34B | |
| | Llama-2 (Meta) | 26 | 2.7-69B | same lab as llama3 (train side): consistent |
| | Nemotron / Minitron (NVIDIA) | 11 | 4-71B | some Minitron are pruned Llama-3.1: llama3 side, consistent |
| | Aya / Command (Cohere) | 9 | 8-104B | |
| | GPT-2 | 8 | 0.1-1.6B | |
| | StarCoder2 | 5 | 3-29B | code model |
| | MPT | 2 | 7B (+ a 24B merge to check) | check roots |

Do NOT add: SOLAR (built from Mistral-7B = test lineage), SeaLLM / Zephyr / OpenChat / most Hermes (Mistral or
Qwen fine-tunes), "deepseek" families (mostly R1-distill-Qwen fine-tunes = qwen), GLM (remote code).

How to apply (later):
1. Add `lineage_aliases` with **narrow** patterns and add the names to `lineages.train` in `data/splits.yaml`.
   Move the dev lineages from `dev` to `train`.
2. Rule: only lineages with **no model in a frozen split today**. Check: after `assign_splits.py`, the
   regenerated frozen list must be byte-identical to `data/frozen_tests_2026-12-14.yaml` (sha256 023ed5eb…).
   Add a test for this. A broad pattern (e.g. `*yi-*`) would move `cloudyu/yi-34bx2-moe` out of stressC.
3. Most new models are > 4B: they need the wide train set (downloads into the weights store, bf16 features,
   decision 2). The small ones (GPT-2, pythia, bloom, tinyllama, stablelm2) are cheap.
4. Then re-run E1 with lineage folds and decide the selection folds (decision 3).

## 7. Next steps
No GPU:
1. ~~Implement the freeze~~ (done 2026-12-14).
2. Lineage grouping in `LofoSelector` / `select_lambda0` (config switch), metadata columns in the readout
   (config switch), a metadata-ridge baseline in `metrics.json`, shape features (config switch). Tests.
3. Fetch `config.json` for the new train models (small files) for the metadata.
GPU (the user runs; when GPU is available):
4. bf16 vs fp32 feature check on the small models (`e0_feature_checks.py` style).
5. **Cross-fitted search** on the current train set (lineage groups) → clean "prompt over metadata" number.
6. Train-lineage expansion (section 6) and the wide train set (≤ 15B); forward passes of passage + cyclic;
   E1 again on it.
