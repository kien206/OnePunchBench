"""E1: does the prompt add information over model metadata? (train models only; plan step 3, 2026-12-14)

Readout = ridge on one feature set; leave-one-group-out predictions, lambda0 re-selected inside each fold
with the same grouping (nested). Two groupings: `family` (the current LOFO unit) and `lineage` (families
of one pretraining line merged, see LINEAGE_ALIASES; stricter, ~7 groups on tier_s2).

Feature sets (every column z-scored with the fold's training rows):
  mean                        constant (reference)
  log_params                  log parameter count
  meta_small                  log params, instruct flag, base release year
  meta                        meta_small + architecture shape from config.json (layers, width, ffn ratio,
                              kv ratio, vocab, context, tied embeddings)
  <prompt>                    per-chunk mean log-probs (d chunks), as in the pipeline
  <prompt>_level              mean over chunks (one number per model)
  <prompt>_shape              chunks minus their mean (size-invariant part, d columns)
  meta+<prompt>, meta+<prompt>_shape, log_params+<prompt>

For a linear readout, `level + shape` spans the same space as the raw chunks; only `shape` alone (or a
different penalty) can differ. The search prompt (`cyclic`) was SELECTED on these train families, so its
numbers are optimistic; `passage` (the initial prompt) is clean.

Only cached log-probs are used when the cache is complete (no GPU needed):
  CUDA_VISIBLE_DEVICES= python experiments/e1_metadata_readout.py pool=tier_s2 logger.mode=disabled
"""

from __future__ import annotations

import fnmatch
import json
import logging
import math
from datetime import date

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from onepunch.data.registry import Registry
from onepunch.episodes import fit_predict, select_lambda0, standardize_scales
from onepunch.eval.bootstrap import family_bootstrap
from onepunch.eval.metrics import mean_mae, mean_spearman, summarize
from onepunch.features import FeatureExtractor, chunk_features
from onepunch.readout import RidgeReadout, lambda0_grid
from onepunch.utils.experiment import load_population, load_prompt, start_run

log = logging.getLogger(__name__)

EXP_DEFAULTS = {
    "splits": ["train"],
    # name -> data/prompts/<name>.txt, or a path ending in .txt
    "prompts": {"passage": "generic_passage",
                "cyclic": "runs/2026-12-09/10-06-32_train/artifact/prompt.txt"},
    "groupings": ["family", "lineage"],
    "n_boot": 2000,
    # paired comparisons (a minus b; negative loss difference = a is better)
    "compare": [["meta+passage", "meta"], ["meta+passage_shape", "meta"], ["passage", "log_params"],
                ["meta", "log_params"], ["passage_shape", "passage"], ["meta+cyclic", "meta"]],
}

# Fallback for a registry without a `lineage` column (before 2026-12-14): family -> lineage; fnmatch
# patterns, first match wins. Families that match nothing are their own lineage.
LINEAGE_ALIASES = {
    "qwen/*": "qwen",
    "deepseek-ai/deepseek-r1-distill-qwen-*": "qwen",
    "kingnish/depth20-qwen-*": "qwen",
    "llama3": "llama3",
    "deepseek-ai/deepseek-r1-distill-llama-*": "llama3",
    "huggingfacetb/smollm2-*": "smollm2",
    "google/gemma-3-*": "gemma3",
    "ibm-granite/granite-4.0-*": "granite4",
    "josephgflowers/tinyllama-*": "tinyllama",
}


def lineage_of(family: str) -> str:
    for pat, lin in LINEAGE_ALIASES.items():
        if fnmatch.fnmatch(family, pat):
            return lin
    return family


def _year(d) -> float:
    if d is None or (isinstance(d, float) and math.isnan(d)):
        return float("nan")
    d = pd.Timestamp(d).date()
    return d.year + (d - date(d.year, 1, 1)).days / 365.25


def metadata(pop, reg: Registry) -> pd.DataFrame:
    """One row per model: metadata from the registry and the model's config.json (local HF cache)."""
    from huggingface_hub import try_to_load_from_cache

    df = reg.df.set_index("model_id")
    fam_start = reg.df.groupby("family")["release_date"].min()   # base release = first model of the family
    rows = []
    for spec, fam in zip(pop.specs, pop.families):
        r = df.loc[spec.model_id]
        path = try_to_load_from_cache(spec.model_id, "config.json", revision=r["revision"])
        if not isinstance(path, str):
            raise FileNotFoundError(f"config.json of {spec.model_id} is not in the local HF cache")
        c = json.load(open(path))
        c = c.get("text_config", c)
        L, H = c["num_hidden_layers"], c["hidden_size"]
        heads = c.get("num_attention_heads") or 1
        rows.append({
            "log_params": math.log(float(r["params_b"])),
            "instruct": float(bool(r["chat_template"])),
            "base_year": _year(fam_start.get(fam)),
            "log_layers": math.log(L),
            "log_width": math.log(H),
            "log_ffn_ratio": math.log((c.get("intermediate_size") or 4 * H) / H),
            "kv_ratio": (c.get("num_key_value_heads") or heads) / heads,
            "log_vocab": math.log(c["vocab_size"]),
            "log_ctx": math.log(c.get("max_position_embeddings") or 2048),
            "tied": float(bool(c.get("tie_word_embeddings", False))),
        })
    out = pd.DataFrame(rows, index=pop.model_ids)
    if out.isna().any().any():
        raise ValueError(f"missing metadata:\n{out[out.isna().any(axis=1)]}")
    return out


def zfit(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = X_tr.mean(0), X_tr.std(0)
    keep = sd > 1e-9                      # a column that is constant in the fold carries no information
    return (X_tr[:, keep] - mu[keep]) / sd[keep], (X_te[:, keep] - mu[keep]) / sd[keep]


def nested_cv(X: np.ndarray, S: np.ndarray, groups: np.ndarray, grid: list[float]) -> tuple[np.ndarray, list[float]]:
    """Leave-one-group-out predictions (raw units, clipped); lambda0 chosen by inner CV on the same grouping."""
    preds, lams = np.empty_like(S), []
    for g in sorted(set(groups.tolist())):
        te, tr = groups == g, groups != g
        if X.shape[1] == 0:               # the `mean` baseline
            preds[te] = S[tr].mean(0)
            continue
        Xtr, Xte = zfit(X[tr], X[te])
        if Xtr.shape[1] == 0:
            preds[te] = S[tr].mean(0)
            continue
        lam, _ = select_lambda0(Xtr, S[tr], groups[tr], grid)
        lams.append(lam)
        with torch.no_grad():
            p = fit_predict(torch.as_tensor(Xtr), torch.as_tensor(S[tr]), torch.as_tensor(Xte),
                            RidgeReadout(lam), standardize_scales(S[tr]))
        preds[te] = np.clip(p.numpy(), 0.0, 1.0)
    return preds, lams


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    run = start_run(cfg, "e1_metadata_readout", EXP_DEFAULTS)
    exp, d = run.exp, int(cfg.features.d)
    pop = load_population(cfg, exp["splits"])
    reg = Registry.load(cfg.paths.registry)
    # registry `lineage` (lineage splits, 2026-12-14); LINEAGE_ALIASES only for an old registry without it
    lin_col = reg.df.set_index("model_id")["lineage"]
    lineages = np.array([lin_col.get(m) if isinstance(lin_col.get(m), str) else lineage_of(f)
                         for m, f in zip(pop.model_ids, pop.families)])
    groupings = {"family": pop.families, "lineage": lineages}
    log.info("population: %d models, %d families, %d lineages", len(pop), len(set(pop.families)), len(set(lineages)))
    log.info("lineages: %s", dict(pd.Series(lineages).value_counts()))

    meta = metadata(pop, reg)
    meta.to_csv(run.out_dir / "metadata.csv")
    small = ["log_params", "instruct", "base_year"]

    names = list(exp["prompts"])
    prompts = [load_prompt(cfg, exp["prompts"][n]) for n in names]
    tls = FeatureExtractor.from_cfg(cfg).token_logprobs(pop.specs, prompts)
    feats = {}
    for j, n in enumerate(names):
        F = np.stack([chunk_features(row[j], d) for row in tls])
        level = F.mean(1, keepdims=True)
        feats[n], feats[f"{n}_level"], feats[f"{n}_shape"] = F, level, F - level

    M, Ms, LP = meta.to_numpy(), meta[small].to_numpy(), meta[["log_params"]].to_numpy()
    sets = {"mean": np.zeros((len(pop), 0)), "log_params": LP, "meta_small": Ms, "meta": M}
    for n in names:
        sets |= {n: feats[n], f"{n}_level": feats[f"{n}_level"], f"{n}_shape": feats[f"{n}_shape"],
                 f"log_params+{n}": np.hstack([LP, feats[n]]),
                 f"meta_small+{n}": np.hstack([Ms, feats[n]]),
                 f"meta+{n}": np.hstack([M, feats[n]]),
                 f"meta+{n}_shape": np.hstack([M, feats[f"{n}_shape"]])}

    sigma_all = standardize_scales(pop.S)

    def loss_fn(P, T, F=None):            # search units, unweighted (same as eval/* in the pipeline)
        return float((((P - T) / sigma_all) ** 2).mean())

    grid = lambda0_grid(cfg.readout)
    rows, per_group, preds = [], [], {}
    for gname in exp["groupings"]:
        groups = groupings[gname]
        for sname, X in sets.items():
            P, lams = nested_cv(X, pop.S, groups, grid)
            preds[(gname, sname)] = P
            summ = summarize(P, pop.S, groups, pop.benchmarks)
            rows.append({"grouping": gname, "features": sname, "dim": X.shape[1], "loss": loss_fn(P, pop.S),
                         "mae": summ["mae/mean"], "spearman": summ["spearman/mean"],
                         "within_spearman": summ["within_spearman/mean"],
                         "lambda0_median": float(np.median(lams)) if lams else float("nan")})
            for g in sorted(set(groups.tolist())):
                m = groups == g
                per_group.append({"grouping": gname, "features": sname, "group": g, "n": int(m.sum()),
                                  "loss": loss_fn(P[m], pop.S[m])})
            log.info("%-8s %-24s loss=%.3f mae=%.2f spearman=%.3f", gname, sname, rows[-1]["loss"],
                     rows[-1]["mae"], rows[-1]["spearman"])

    # paired group bootstrap of differences (a - b)
    K = pop.S.shape[1]
    comps = []
    for gname in exp["groupings"]:
        groups = groupings[gname]
        for a, b in exp["compare"]:
            if (gname, a) not in preds or (gname, b) not in preds:
                continue
            both = np.hstack([preds[(gname, a)], preds[(gname, b)]])
            for metric, fn in (("loss", lambda P, T, F: loss_fn(P[:, :K], T) - loss_fn(P[:, K:], T)),
                               ("spearman", lambda P, T, F: mean_spearman(P[:, :K], T, F) - mean_spearman(P[:, K:], T, F)),
                               ("mae", lambda P, T, F: mean_mae(P[:, :K], T, F) - mean_mae(P[:, K:], T, F))):
                pt, lo, hi = family_bootstrap(fn, both, pop.S, groups, n_boot=exp["n_boot"], rng=run.rng)
                comps.append({"grouping": gname, "a": a, "b": b, "metric": metric, "diff": pt, "lo": lo, "hi": hi})

    table, pg, cmp = pd.DataFrame(rows), pd.DataFrame(per_group), pd.DataFrame(comps)
    table.to_csv(run.out_dir / "e1_table.csv", index=False)
    pg.to_csv(run.out_dir / "e1_per_group.csv", index=False)
    cmp.to_csv(run.out_dir / "e1_compare.csv", index=False)
    run.logger.log_table("e1/table", list(table.columns), table.itertuples(index=False))
    run.logger.summary({"n_models": len(pop), "n_families": len(set(pop.families)),
                        "n_lineages": len(set(lineages))})
    run.logger.finish()

    pd.set_option("display.width", 200)
    print(table.pivot(index="features", columns="grouping", values=["loss", "mae", "spearman"])
          .reindex(list(sets)).round(3).to_string())
    print()
    print(pg[pg.grouping == "lineage"].pivot(index="features", columns="group", values="loss")
          .reindex(list(sets)).round(2).to_string())
    print()
    print(cmp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
