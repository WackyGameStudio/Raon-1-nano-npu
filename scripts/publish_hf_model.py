"""Publish converted Raon-1-nano-NPU2 weights to HuggingFace and wire catalog.json for `flm pull`."""

from __future__ import annotations

import argparse
import copy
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


def render_model_card(is_q4ple: bool, repo_id: str) -> str:
    variant_title = (
        "Raon-1-nano-NPU2-Q4PLE (4-bit PLE Q4NX for FastFlowLM / AMD XDNA 2)"
        if is_q4ple
        else "Raon-1-nano-NPU2 (Q4NX for FastFlowLM / AMD XDNA 2)"
    )
    if is_q4ple:
        ckpt_summary = (
            "Lightweight `Q4_0 PLE` (`v0.4.0+`, **`2,317.25 MB` / `~2.16 GiB`**, **`-898.01 MB` / `-27.9%`** vs `Q8_0 PLE`) "
            "checkpoint of [`KRAFTON/Raon-1-nano`](https://huggingface.co/KRAFTON/Raon-1-nano) (`3.13B` total parameters = `1.60B` "
            "4-bit Per-Layer Embeddings + **`1.53B` active weights**) accelerated for **AMD Ryzen AI XDNA 2 (`npu2` / `aie2p`)** "
            "via [`Raon-1-nano-npu v0.4.0`](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.4.0).\n\n"
            "> **Sibling Default Checkpoint (`Q8_0 PLE`, `2.99 GiB`):** [`WackyGameStudio/Raon-1-nano-NPU2`](https://huggingface.co/WackyGameStudio/Raon-1-nano-NPU2) (`raon1-nano:3.1b`). "
            "This `Q4_0 PLE` checkpoint uses Group-32 split-half 4-bit symmetric quantization with 2-step MSE refinement (`table cos=0.9953`, `logit cos=0.9990`, CUDA `CLIcK-100` **`53.00%`** vs BF16 `51.00%`) and **requires `v0.4.0+`**."
        )
        ple_spec = "Group-32 `Q4_0` row-major (`898.01 MB`, `mmap`-backed, AVX-512 nibble unpack)"
        pull_tag = "raon1-nano:3.1b-q4ple"
        run_server_cmd = ".\\run_server.ps1 -GameMode -ModelTag raon1-nano:3.1b-q4ple -CtxLen 65536"
    else:
        ckpt_summary = (
            "Default `Q8_0 PLE` (`v0.3.0 / v0.4.0`, `3,215.26 MB` / `~2.99 GiB`) checkpoint of [`KRAFTON/Raon-1-nano`](https://huggingface.co/KRAFTON/Raon-1-nano) "
            "(`3.13B` total parameters = `1.60B` Per-Layer Embeddings + **`1.53B` active weights**) compiled and accelerated for "
            "**AMD Ryzen AI XDNA 2 (`npu2` / `aie2p`)** via [`Raon-1-nano-npu`](https://github.com/WackyGameStudio/Raon-1-nano-npu).\n\n"
            "> **Sibling Lightweight Variant (`Q4_0 PLE`, `2.16 GiB`, `-27.9%`):** [`WackyGameStudio/Raon-1-nano-NPU2-Q4PLE`](https://huggingface.co/WackyGameStudio/Raon-1-nano-NPU2-Q4PLE) (`raon1-nano:3.1b-q4ple`, requires `v0.4.0+`)."
        )
        ple_spec = "`Q8_0` row-major (`1,796.01 MB`, `mmap`-backed)"
        pull_tag = "raon1-nano:3.1b"
        run_server_cmd = ".\\run_server.ps1 -GameMode -CtxLen 65536"

    return f"""---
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

# {variant_title}

[![GitHub Repo](https://img.shields.io/badge/GitHub-Raon--1--nano--npu-181717?logo=github)](https://github.com/WackyGameStudio/Raon-1-nano-npu)
[![Release v0.4.0](https://img.shields.io/badge/Release-v0.4.0-blue)](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.4.0)
[![Base Model](https://img.shields.io/badge/Base%20Model-KRAFTON%2FRaon--1--nano-green)](https://huggingface.co/KRAFTON/Raon-1-nano)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-lightgrey)](https://github.com/WackyGameStudio/Raon-1-nano-npu/blob/main/LICENSE)

> **Source Code, Custom XDNA 2 Kernels, 4-Way Benchmarks & Interactive Web Demos:**
> **[github.com/WackyGameStudio/Raon-1-nano-npu](https://github.com/WackyGameStudio/Raon-1-nano-npu)**

{ckpt_summary}

> **v0.4.0 Engine Highlights (`M9`–`M11`):** **`aie2p-launchlib` single-context control-packet switching** (`raon_prefill.switches`, `-39~44%` load time) + **`xrt::runlist` Fused Prefill MLP** (`-14~16%` mlp) + **`raon_decode_gemv v2.1` 8-Head / `M=2` MLA** (`3.3x` faster unit kernel, `MIN_KV=1024`) + **Split-KV Double Buffering** (`64K~256K 1.35x`) + **`96K` 3-Band MTP Shortlist** + **Zero-Cost Prompt-Lookup (`n=4, k=1`)** + **Zen 5 `AVX512_BF16`/`VNNI`** + **`RAON_GAME_MODE=1`** (`0%` GPU contention).

---

## Architecture & Quantization Specs

- **Hybrid Backbone (`24` layers):** `18` Raon Delta Attention (**RDA**) vector-decay linear layers + `6` NoPE Gated Multi-Head Latent Attention (**MLA**, `262,144` / `256K` max context) + **Raon-mHC** 4-stream hyper-connections + **PLE** ({ple_spec})
- **Active Footprint:** `1.53B` active compute weights (`1.13B` core + `0.40B` `Q4_K` `lm_head`) + `54.8M` `Raon1NanoMTP` draft head (`36.61 MB` Q4NX)
- **Chat & Tool Template:** Native FastFlowLM **`qwen_xml`** (`<think>...</think>` reasoning + OpenAI-compatible `<tool_call>` JSON)

---

## Verified `v0.4.0` 4-Way Benchmark (`CPU-only` vs `iGPU Radeon 860M` vs `NPU Default / GameMode`)

Measured on **AMD Ryzen AI 7 350** (Zen 5 8C/16T, **Radeon 860M Vulkan 1.4**, **XDNA 2 `npu2`**, 64 GB DDR5, Windows 11, FastFlowLM `v1.0.14`, `llama.cpp-raon` `b662635` `Q4_K_M` GGUF):

| Workload / Metric | `CPU-only` (`llama.cpp -t 8`) | `iGPU Radeon 860M` (`Vulkan1`) | **`NPU v0.4.0 Default`** (`Q8` / `Q4 PLE`) | **`NPU v0.4.0 GameMode`** (`Q8` / `Q4 PLE`) |
|---|---:|---:|---:|---:|
| **Offline Prefill `L = 512` / `2048` / `4096`** | `124.4` / `82.7` / `55.6 tok/s` | `884.1` / `799.3` / `677.5 tok/s` | **`1,157.7` / `1,117.1` / `1,073.3`** *(Q4: `1,108.8 / 1,033.4 / 1,007.9`)* | `928.3` / `925.4` / `937.7 tok/s` *(`cpu_fb=0`)* |
| **Offline Prefill `L = 8192` / `16384`** | — | — | **`972.3` / `804.0 tok/s`** | `873.3` / `738.0 tok/s` |
| **Offline Decode `64-tok` (`MTP=OFF` / `ON`)** | `30.7` / — | `43.6` / *(see Live)* | `38.2` / **`45.5 tok/s`** *(Q4: `37.5 / 44.8`)* | `34.6` / **`42.8 tok/s`** *(Q4: `33.8 / 42.2`)* |
| **Offline Decode `@ctx=512` / `@2048`** | `28.3` / `23.4` *(OFF)* | `42.9` / `38.8` *(OFF)* | **`52.2` / `53.1 tok/s`** *(Q4: `48.8 / 51.2`)* | `46.2` / `49.1 tok/s` *(Q4: `47.3 / 47.8`)* |
| **Live Server `short_ko` TTFT / Decode** | `233 ms` / `29.9 tok/s` | `166 ms` / `41.4 tok/s` | **`91 ms` / `52.5~64.5 tok/s`** | `113 ms` / `49.2~61.5 tok/s` |
| **Live Server `gen256_ko` Wall / Decode** | `9.74 s` / `27.3 tok/s` | `6.38 s` / `41.0 tok/s` *(`draft-mtp`: `26.4`)* | **`5.63 s` / `46.2~46.9 tok/s`** | `5.96 s` / `43.9~45.2 tok/s` |
| **Live Server `ctx3k_ko (3,244 tok)` Cold TTFT / Decode** | `47.02 s` / `21.8 tok/s` | `4.28 s` / `38.4 tok/s` | **`3.14 s` / `43.6~50.9 tok/s`** *(Cache hit `0.65 s`)* | `3.46 s` / `42.5~49.6 tok/s` *(Cache hit `0.69 s`)* |
| **Live Suite Avg CPU Cores Used (of 8C)** | **`7.63` cores** (`471.1 s`) | **`6.07` cores** (`131.3 s`) | **`1.03` cores** (`20.7 s`, GPU `0%`) | **`1.13` E-cores** (`23.9 s`, P-core & GPU `0%`) |
| **`CLIcK-100` (KO) / `IFBench-300` (EN)** | — | — | `v0.3.0 GameMode`: **`62.00%`** / **`63.00%`** | CUDA `CLIcK-100`: `Q8 51%`, **`Q4_0 PLE 53%`** |

Full methodology, logs, and analysis are in [`docs/14-v4-npu-optimization-roadmap.md`](https://github.com/WackyGameStudio/Raon-1-nano-npu/blob/main/docs/14-v4-npu-optimization-roadmap.md) and [`docs/15-v0.4.0-cpu-igpu-npu-benchmark.md`](https://github.com/WackyGameStudio/Raon-1-nano-npu/blob/main/docs/15-v0.4.0-cpu-igpu-npu-benchmark.md).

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

1. **[`demo_showcase/` (Demo 1 — Non-Game NPU Capability & Fit Studio)](https://github.com/WackyGameStudio/Raon-1-nano-npu/tree/main/demo_showcase):** Interactive engineering workbench across all 6 capability areas (`U3`, `U2`, `U6`, `U5`, `U4`, `C1/C2`) with `24` business/CS/agent presets, beginner guides, A/B limit lab, and Architecture Advisor (`.\\demo_showcase\\run_showcase.ps1`).
2. **[`demo_rpg/` (Demo 2 — `RAON_GAME_MODE=1` & `PrefixTreeCache` CRPG Reference)](https://github.com/WackyGameStudio/Raon-1-nano-npu/tree/main/demo_rpg):** Full 5-Act story RPG built on the `U2` Action Card + `U3` Bark + `R1/R2` Scoped Tool + `R6` Dual-Actor Group Chat architecture (`.\\demo_rpg\\run_rpg.ps1`).

---

## Hardware Compatibility

| Hardware Family | Status | Notes |
|---|:---:|---|
| **AMD Ryzen AI 300 / Max / Max+ / 400 Series, Z2 Extreme (`XDNA 2 / npu2`)** | **Supported** | Validated on `4x8` (32 compute tiles) XDNA 2 architecture |
| **AMD Ryzen 7040 / 8040 / 200 Series (`XDNA 1 / npu1`)** | Not Supported | Different `5x4` tile architecture and ISA |

> **RAM Recommendation:** `16 GB` handles short/medium prompts via `read-only mmap` PLE; `32–64 GB` recommended for `32K+` long-context workloads.

---

## One-Click Download & Serve (`flm.exe v1.0.14+`)

1. Download **`raon1-nano-npu-v0.4.0-win-x64-npu2.zip`** from [GitHub Releases (`v0.4.0`)](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.4.0) and extract it.
2. Pull the pre-quantized weights from this HuggingFace repo (`{repo_id}`) via `flm`:
   ```powershell
   flm.exe --model-extension .\\extension.json pull {pull_tag}
   ```
3. Launch the OpenAI-compatible server:
   ```powershell
   {run_server_cmd}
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
    tag: str,
    variant_name: str,
    total_bytes: int | None,
    model_dir: Path | None = None,
) -> None:
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    family = data["models"]["raon1-nano"]
    if tag in family:
        entry = family[tag]
    else:
        entry = copy.deepcopy(family["3.1b"])
        family[tag] = entry
    entry["name"] = variant_name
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
        help="Target HuggingFace repo ID (e.g. WackyGameStudio/Raon-1-nano-NPU2)",
    )
    parser.add_argument(
        "--tag",
        default="3.1b",
        help="Catalog tag key under models.raon1-nano (e.g. 3.1b or 3.1b-q4ple)",
    )
    parser.add_argument(
        "--variant-name",
        default="",
        help="Local model directory / catalog entry name (defaults to repo basename)",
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

    variant_name = args.variant_name or args.repo_id.split("/")[-1]
    is_q4ple = ("q4ple" in args.tag.lower()) or ("q4ple" in variant_name.lower())
    card_md = render_model_card(is_q4ple=is_q4ple, repo_id=args.repo_id)

    if args.update_card_only:
        if args.dry_run:
            print(
                f"[publish_hf] [dry-run] Would upload README.md ({len(card_md.encode('utf-8'))} bytes, "
                f"q4ple={is_q4ple}) to https://huggingface.co/{args.repo_id}"
            )
            return 0
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_file(
            path_or_fileobj=card_md.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Update model card to v0.4.0 (4-way benchmarks, Q4PLE link & highlights)",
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
        print(f"[publish_hf] [dry-run] Target repo: https://huggingface.co/{args.repo_id} (tag={args.tag})")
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
            path_or_fileobj=card_md.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Add {variant_name} v0.4.0 model card for FastFlowLM",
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
            args.tag,
            variant_name,
            total_bytes,
            args.model_dir if args.model_dir.exists() else None,
        )
        print(f"[publish_hf] Updated {args.catalog} tag={args.tag} ({variant_name}) for {args.repo_id}")
        print(
            "[publish_hf] Rebuild (`cmake --build build --config Release`) or rerun "
            "scripts/package_release.ps1 to bundle the updated catalog.json."
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
