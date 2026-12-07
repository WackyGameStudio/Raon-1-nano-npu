"""Publish converted Raon-1-nano-NPU2 weights to HuggingFace and wire catalog.json for `flm pull`."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REQUIRED_FILES = [
    "config.json",
    "model.q4nx",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
]
OPTIONAL_FILES = ["generation_config.json"]

MODEL_CARD_TEMPLATE = """---
license: apache-2.0
base_model: KRAFTON/Raon-1-nano
language:
  - ko
  - en
library_name: fastflowlm
tags:
  - fastflowlm
  - npu2
  - xdna2
  - q4nx
  - ryzen-ai
  - korean
  - mtp
---

# Raon-1-nano-NPU2 (Q4NX for FastFlowLM / AMD XDNA 2)

[![GitHub Repo](https://img.shields.io/badge/GitHub-Raon--1--nano--npu-181717?logo=github)](https://github.com/WackyGameStudio/Raon-1-nano-npu)
[![Release v0.3.0](https://img.shields.io/badge/Release-v0.3.0-blue)](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.3.0)
[![Base Model](https://img.shields.io/badge/Base%20Model-KRAFTON%2FRaon--1--nano-green)](https://huggingface.co/KRAFTON/Raon-1-nano)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-lightgrey)](https://github.com/WackyGameStudio/Raon-1-nano-npu/blob/main/LICENSE)

> **Source Code, Custom XDNA 2 Kernels, Empirical Studies & Interactive Web Demos:**
> **[github.com/WackyGameStudio/Raon-1-nano-npu](https://github.com/WackyGameStudio/Raon-1-nano-npu)**

Pre-quantized `Q4NX` checkpoint (`v0.3.0`, `3,215.26 MB` / `~2.99 GiB`) of [`KRAFTON/Raon-1-nano`](https://huggingface.co/KRAFTON/Raon-1-nano) (`3.13B` total parameters = `1.60B` Per-Layer Embeddings + **`1.53B` active weights**) compiled and accelerated for **AMD Ryzen AI XDNA 2 (`npu2` / `aie2p`)** via the custom FastFlowLM extension in [`Raon-1-nano-npu`](https://github.com/WackyGameStudio/Raon-1-nano-npu).

> **v0.3.0 Highlights:** Uses unified **`Q4_K` `lm_head`** + bundles native **`Raon1NanoMTP` (`k=1` transparent speculative decoding)** + unified `M=2` XDNA 2 IRON decode kernels (`mode 4/5`) + internal **Prefix Tree Cache** + **`RAON_GAME_MODE=1`** Zen 5c E-core isolation. Requires the [`Raon-1-nano-npu v0.3.0`](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.3.0) extension bundle.

---

## Architecture & Quantization Specs

- **Hybrid Backbone (`24` layers):** `18` Raon Delta Attention (**RDA**) vector-decay linear layers + `6` NoPE Gated Multi-Head Latent Attention (**MLA**, `262,144` / `256K` max context) + **Raon-mHC** 4-stream hyper-connections + **PLE** (`mmap`-backed)
- **Active Footprint:** `1.53B` active compute weights (`1.13B` core + `0.40B` `Q4_K` `lm_head`) + `54.8M` `Raon1NanoMTP` draft head (`36.61 MB` Q4NX)
- **Chat & Tool Template:** Native FastFlowLM **`qwen_xml`** (`<think>...</think>` reasoning + OpenAI-compatible `<tool_call>` JSON)

---

## Verified AMD XDNA 2 (`npu2`) Performance

Measured on **AMD Ryzen AI 7 350** (XDNA 2 `npu2`, Zen 5 8C/16T, 64 GB RAM, Windows 11, FastFlowLM `v1.0.14`):

| Benchmark / Workload | `Default Mode` | `RAON_GAME_MODE=1` | Notes |
|---|---:|---:|---|
| **Prefill (`L = 512` / `4096` / `8192`)** | **`884.89`** / `763.01` / `734.20 tok/s` | — | Custom `raon_mla_prefill.xclbin` + `mm_rtm2_glu.xclbin` |
| **Offline C++ Decode (`64-tok` / `@ctx=512`)** | **`46.23`** / **`52.10 tok/s`** | `42.01` / **`48.67 tok/s`** | Transparent `k=1` MTP (`75.16%` acceptance, `96.77%` in `<tool_call>`) |
| **Live `flm.exe serve` (`256-tok` / `<tool_call>`)** | `42.55` / **`48.48 tok/s`** | `40.87` / **`46.20 tok/s`** | `budget_512` Game NPC turns `0.89 s` (`53.6 tok/s`, `bf=0/20`) |
| **Prefix Tree Cache Hit (`4K~12K` multi-turn)** | — | **`2,533 ~ 2,618 tok/s`** | **`4.4x ~ 8.7x` TTFT speedup** (`cos = 1.0`) |
| **`CLIcK-100` (Korean) / `IFBench-300` (EN)** | — | **`62.00%`** / **`63.00%`** | `IFBench` Turn-1 completion **`76.38%`** (on par with official BF16 `75.9%`) |

Full profiling, kernel design, and accuracy validation are documented in [`docs/06-v3-optimization-plan.md`](https://github.com/WackyGameStudio/Raon-1-nano-npu/blob/main/docs/06-v3-optimization-plan.md).

---

## 1.53B Active Suitability & Prompting Best Practices

Because `Raon-1-nano` uses **`1.53B` active weights**, prompting style matters significantly more than on 7B–70B+ models. Extensive NPU studies in our GitHub repository ([`docs/09`](https://github.com/WackyGameStudio/Raon-1-nano-npu/blob/main/docs/09-prompt-decoding-study.md) – [`docs/13`](https://github.com/WackyGameStudio/Raon-1-nano-npu/blob/main/docs/13-persona-role-prompting-study.md)) established the following rules:

- 🟢 **Best Fit (`U3 / U2 / U6 / U5`):**
  - **Micro-Copy & Barks (`U3`, `~0.36–0.50 s`):** `think=False`, `T=0.8`, `min_p=0.08`, `presence_penalty=1.1`, `max_tokens=80`.
  - **Structured Beat → Tone Rewrite (`U2`, `~0.9–1.0 s`):** Keep factual truth (`Beat`) in application code; use the model only for tone/register rendering (`think=False`, `T=0.75`).
  - **Local Grounded RAG & Summary (`U6`, `~0.8–1.0 s`):** Supply `150–800 tok` source text directly with `think=False, T=0.1` (`11.8K NIAH 100%`).
  - **Scoped Tool Calling (`U5`):** Limit to `2–4` tools per turn, `<= 220 tok` system prompt, **mandatory `enum` on all ID parameters**, `think=True (budget=512), T=0.0`, and split compound multi-action commands sequentially (`R1 Read-Gate v2` + `R2` patterns).
- 🟡 **Conditional (`U4` Intent JSON):** JSON syntax compliance is `100%` (`think=False, T=0.0, ~0.73 s`), but accuracy drops on `>= 10` fine classes (`60%`). Narrow to **3–4 coarse routing classes**.
- 🔴 **Avoid Heavy Personas + Roleplay Chat (`C1/C2`):** `~1.8K` bloated lore/wrappers + `think=True` freeform chat produces short `<think>` stubs (`"We need Korean."`), high TTFT, and opener loops. Keep prompts lean (`<= 150 tok`) and set `think=False` for chat/style tasks.
- 💡 **Skip `"You are a ... agent"` Role Prompting on 1.5B (`docs/13`):** In a 28-call NPU ablation, dropping `"너는 주문 처리 에이전트다"` and specifying **`[Catalog/Data Mapping + Positive & Negative Boundary Rules]`** cut `<think>` length by **`41.5%`** and made out-of-catalog refusal **`3.5x` faster (`13.29 s → 3.81 s`)** without losing `5/5` tool accuracy; for Korean register/style (`사극체`), explicit sentence-ending constraints succeeded where role labels alone collapsed to modern speech.

---

## Interactive Demos & Toolkits (on GitHub)

1. **[`demo_showcase/` (Demo 2 — Non-Game NPU Capability & Fit Studio)](https://github.com/WackyGameStudio/Raon-1-nano-npu/tree/main/demo_showcase):** Interactive engineering workbench across all 6 capability areas (`U3`, `U2`, `U6`, `U5`, `U4`, `C1/C2`) with `24` business/CS/agent presets, beginner guides, A/B limit lab, and Architecture Advisor (`.\\demo_showcase\\run_showcase.ps1`).
2. **[`demo_rpg/` (CRPG Mini-Game & 5-Tab AI System Lab)](https://github.com/WackyGameStudio/Raon-1-nano-npu/tree/main/demo_rpg):** Full 5-Act story RPG built on the `U2` Action Card + `U3` Bark + `R1/R2` Scoped Tool + `R6` Dual-Actor Group Chat architecture (`.\\demo_rpg\\run_rpg.ps1`).
3. **[`demo/` (4K / 8K / 12K Long-Context RPG Benchmark Sandbox)](https://github.com/WackyGameStudio/Raon-1-nano-npu/tree/main/demo):** Multi-faction Prefix Tree Cache & 6-axis stress verification suite (`.\\demo\\run_demo.ps1`).

---

## Hardware Compatibility

| Hardware Family | Status | Notes |
|---|:---:|---|
| **AMD Ryzen AI 300 / Max / Max+ / 400 Series, Z2 Extreme (`XDNA 2 / npu2`)** | **Supported** | Validated on `4x8` (32 compute tiles) XDNA 2 architecture |
| **AMD Ryzen 7040 / 8040 / 200 Series (`XDNA 1 / npu1`)** | Not Supported | Different `5x4` tile architecture and ISA |

> **RAM Recommendation:** `16 GB` handles short/medium prompts via `read-only mmap` PLE; `32–64 GB` recommended for `32K+` long-context workloads.

---

## One-Click Download & Serve (`flm.exe v1.0.14+`)

1. Download **`raon1-nano-npu-v0.3.0-win-x64-npu2.zip`** from [GitHub Releases (`v0.3.0`)](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.3.0) and extract it.
2. Pull the pre-quantized weights from this HuggingFace repo via `flm`:
   ```powershell
   flm.exe --model-extension .\\extension.json pull raon1-nano:3.1b
   ```
3. Launch the OpenAI-compatible server:
   ```powershell
   .\\run_server.ps1 -GameMode -CtxLen 65536
   ```

## License

Derived from [`KRAFTON/Raon-1-nano`](https://huggingface.co/KRAFTON/Raon-1-nano) under the **Apache License 2.0**. Full extension source code, kernels, benchmarks, and docs are available at [github.com/WackyGameStudio/Raon-1-nano-npu](https://github.com/WackyGameStudio/Raon-1-nano-npu).
"""


def validate_model_dir(model_dir: Path) -> tuple[list[Path], int]:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    missing = [name for name in REQUIRED_FILES if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required model files in {model_dir}: {', '.join(missing)}"
        )
    upload_paths = [model_dir / name for name in REQUIRED_FILES]
    for opt in OPTIONAL_FILES:
        p = model_dir / opt
        if p.is_file():
            upload_paths.append(p)
    total_bytes = sum(p.stat().st_size for p in upload_paths)
    return upload_paths, total_bytes


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def update_catalog(
    catalog_path: Path,
    repo_id: str,
    total_bytes: int | None,
    model_dir: Path | None = None,
) -> None:
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    entry = data["models"]["raon1-nano"]["3.1b"]
    entry["url"] = f"https://huggingface.co/{repo_id}"
    entry["file_url"] = f"https://huggingface.co/api/models/{repo_id}/tree/main"
    if model_dir is not None and model_dir.is_dir():
        file_records = []
        for fname in entry["files"]:
            p = model_dir / fname
            if not p.is_file():
                raise FileNotFoundError(f"Missing catalog file in {model_dir}: {fname}")
            file_records.append(
                {
                    "path": fname,
                    "size": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )
        entry["file_records"] = file_records
        catalog_bytes = sum(r["size"] for r in file_records)
        entry["size"] = catalog_bytes
        entry["footprint"] = round(catalog_bytes / (1024**3) + 0.5, 2)
    elif total_bytes is not None:
        entry["size"] = total_bytes
        entry["footprint"] = round(total_bytes / (1024**3) + 0.5, 2)
    catalog_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload Raon-1-nano-NPU2 to HuggingFace and update src/extension/catalog.json."
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target HuggingFace repo ID (e.g. OrgName/Raon-1-nano-NPU2)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("artifacts/flm_home/models/Raon-1-nano-NPU2"),
        help="Directory containing converted Q4NX files",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("src/extension/catalog.json"),
        help="Path to FastFlowLM extension catalog.json",
    )
    parser.add_argument(
        "--update-catalog",
        action="store_true",
        help="Update catalog.json with HuggingFace url and file_url",
    )
    parser.add_argument(
        "--update-catalog-only",
        action="store_true",
        help="Skip HuggingFace upload and only update catalog.json",
    )
    parser.add_argument(
        "--update-card-only",
        action="store_true",
        help="Upload only the HuggingFace README.md Model Card without re-uploading weights",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the HuggingFace repository as private",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate files and auth without uploading or writing catalog.json",
    )
    args = parser.parse_args()

    if args.update_card_only:
        if args.dry_run:
            print(f"[publish_hf] [dry-run] Would upload README.md ({len(MODEL_CARD_TEMPLATE.encode('utf-8'))} bytes) to https://huggingface.co/{args.repo_id}")
            return 0
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_file(
            path_or_fileobj=MODEL_CARD_TEMPLATE.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Update Raon-1-nano-NPU2 model card with benchmarks, prompting guide, and GitHub links",
        )
        print(f"[publish_hf] Updated Model Card: https://huggingface.co/{args.repo_id}")
        return 0

    total_bytes: int | None = None
    upload_paths: list[Path] = []
    if not args.update_catalog_only or args.model_dir.exists():
        upload_paths, total_bytes = validate_model_dir(args.model_dir)
        print(
            f"[publish_hf] Verified {len(upload_paths)} files in {args.model_dir} "
            f"({total_bytes / (1024**3):.2f} GiB)"
        )

    if args.dry_run:
        print(f"[publish_hf] [dry-run] Target repo: https://huggingface.co/{args.repo_id}")
        print(
            f"[publish_hf] [dry-run] Would set catalog url -> https://huggingface.co/{args.repo_id}"
        )
        print(
            f"[publish_hf] [dry-run] Would set catalog file_url -> "
            f"https://huggingface.co/api/models/{args.repo_id}/tree/main"
        )
        try:
            from huggingface_hub import HfApi

            who = HfApi().whoami()
            auth_role = who.get("auth", {}).get("accessToken", {}).get("role", "unknown")
            print(f"[publish_hf] [dry-run] HF user={who.get('name')} token_role={auth_role}")
        except Exception as exc:
            print(f"[publish_hf] [dry-run] HF auth check skipped/failed: {exc}")
        return 0

    if not args.update_catalog_only:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="model",
            private=args.private,
            exist_ok=True,
        )
        api.upload_file(
            path_or_fileobj=MODEL_CARD_TEMPLATE.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Add Raon-1-nano-NPU2 model card for FastFlowLM",
        )
        for path in upload_paths:
            print(f"[publish_hf] Uploading {path.name}...")
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=path.name,
                repo_id=args.repo_id,
                repo_type="model",
                commit_message=f"Upload {path.name}",
            )
        print(f"[publish_hf] Upload complete: https://huggingface.co/{args.repo_id}")

    if args.update_catalog or args.update_catalog_only:
        update_catalog(
            args.catalog,
            args.repo_id,
            total_bytes,
            args.model_dir if args.model_dir.exists() else None,
        )
        print(f"[publish_hf] Updated {args.catalog} for repo {args.repo_id}")
        print(
            "[publish_hf] Rebuild (`cmake --build build --config Release`) or rerun "
            "scripts/package_release.ps1 to bundle the updated catalog.json."
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
