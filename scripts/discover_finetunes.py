"""List the most downloaded fine-tunes of some base models (Hub metadata only, no weights).

    python scripts/discover_finetunes.py Qwen/Qwen3-0.6B Qwen/Qwen3-0.6B-Base --top 4 --max-params-b 2.1
    python scripts/discover_finetunes.py google/gemma-3-1b-it --exclude-registry

Per base: `list_models(filter="base_model:finetune:<base>", sort="downloads")`, then `model_info` per
candidate. Kept: repos with *.safetensors files, a config.json architecture that transformers can load,
params <= --max-params-b, not an adapter / quantized / merge, and no quantization word in the name.
Prints model-list YAML entries (data/models/*.yaml) with base / params / downloads as a comment.
Review them by hand before use (empty cards, near-duplicates, unclear chat templates).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import onepunch  # noqa: F401  (loads .env: HF_TOKEN, HF_HOME) before huggingface_hub
from huggingface_hub import HfApi

from onepunch.data import paths

BAD_NAME = re.compile(r"gguf|awq|gptq|bnb|4bit|8bit|mlx|onnx|exl2|int4|int8|fp8", re.I)
BAD_RELATIONS = {"adapter", "quantized", "merge"}
BAD_TAGS = {"gguf", "peft", "lora", "adapter", "mergekit", "merge", "awq", "gptq", "bitsandbytes", "4-bit", "8-bit"}


def transformers_archs() -> set[str]:
    """Class names of the causal-LM architectures that transformers knows."""
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    return set(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values())


def reject_reason(info: Any, max_params_b: float, archs: set[str]) -> str | None:
    """Why a repo is not usable (None = keep it)."""
    if BAD_NAME.search(info.id):
        return "name"
    cd = getattr(info, "card_data", None)
    rel = getattr(cd, "base_model_relation", None) if cd else None
    tags = {t.lower() for t in (info.tags or [])}
    if rel in BAD_RELATIONS or any(t.startswith(f"base_model:{r}:") for t in tags for r in BAD_RELATIONS) \
            or tags & BAD_TAGS:
        return "adapter/quantized/merge"
    if not any(s.rfilename.endswith(".safetensors") for s in (info.siblings or [])):
        return "no safetensors"
    arch = ((info.config or {}).get("architectures") or [None])[0]
    if arch is None or arch not in archs:
        return f"arch {arch}"
    st = getattr(info, "safetensors", None)
    if st is None or not st.total:
        return "no param count"
    if st.total / 1e9 > max_params_b:
        return "too large"
    return None


def discover(
    api: HfApi, base: str, top: int, max_params_b: float, archs: set[str],
    skip: Callable[[str], bool] | None = None, scan: int = 100,
) -> list[dict[str, Any]]:
    """Up to `top` usable fine-tunes of `base`, most downloaded first."""
    out: list[dict[str, Any]] = []
    for cand in api.list_models(filter=f"base_model:finetune:{base}", sort="downloads", limit=scan):
        if len(out) >= top:
            break
        if skip is not None and skip(cand.id):
            continue
        if BAD_NAME.search(cand.id):
            continue
        try:
            info = api.model_info(cand.id, files_metadata=False)
        except Exception:
            continue
        if reject_reason(info, max_params_b, archs) is not None:
            continue
        out.append({"model_id": info.id, "base": base, "params_b": info.safetensors.total / 1e9,
                    "downloads": getattr(info, "downloads", None) or getattr(cand, "downloads", None)})
    return out


def format_entry(e: dict[str, Any]) -> str:
    return f"- model_id: {e['model_id']}   # {e['base']} / {e['params_b']:.2f}B / {e['downloads']} downloads"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bases", nargs="+", help="base model ids")
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--max-params-b", type=float, default=2.1)
    ap.add_argument("--scan", type=int, default=100, help="candidates inspected per base")
    ap.add_argument("--exclude-registry", action="store_true", help="skip ids already in the registry")
    ap.add_argument("--registry", default=paths.REGISTRY)
    args = ap.parse_args(argv)

    known: set[str] = set()
    if args.exclude_registry and Path(args.registry).exists():
        from onepunch.data.registry import Registry

        known = set(Registry.load(args.registry).df["model_id"])
    api, archs = HfApi(), transformers_archs()
    seen: set[str] = set()
    for base in args.bases:
        found = discover(api, base, args.top, args.max_params_b, archs,
                         skip=lambda i: i in known or i in seen, scan=args.scan)
        print(f"# fine-tunes of {base}: {len(found)}")
        for e in found:
            seen.add(e["model_id"])
            print(format_entry(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
