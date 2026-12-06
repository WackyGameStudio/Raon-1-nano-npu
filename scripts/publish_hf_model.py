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
tags:
  - fastflowlm
  - npu2
  - xdna2
  - q4nx
---

# Raon-1-nano-NPU2 (Q4NX for FastFlowLM / AMD XDNA 2)

Pre-quantized `Q4NX` checkpoint (`v3.0.0`, `~2.99 GiB` / `3.22 GB`) of [`KRAFTON/Raon-1-nano`](https://huggingface.co/KRAFTON/Raon-1-nano) (`3.1B`) packaged for **AMD Ryzen AI XDNA 2 (`npu2`)** via the `Raon-1-nano-npu` FastFlowLM extension.

> **v3.0.0 Highlights:** Uses `Q4_K` `lm_head` and bundles native `Raon1NanoMTP` (`k=1` transparent speculative decoding) weights, requiring **`Raon-1-nano-npu v3.0.0+`** (with the unified `M=2` `raon_decode_gemv.xclbin` kernel).

## One-Click Download & Serve (`flm.exe v1.0.14+`)

1. Download the prebuilt Windows extension bundle from GitHub Releases (`raon1-nano-npu-v3.0.0-win-x64-npu2.zip`) and extract it.
2. Download weights via `flm`:
   ```powershell
   flm.exe --model-extension .\\extension.json pull raon1-nano:3.1b
   ```
3. Launch the OpenAI-compatible server:
   ```powershell
   .\\run_server.ps1 -GameMode -CtxLen 65536
   ```

## License

Derived from [`KRAFTON/Raon-1-nano`](https://huggingface.co/KRAFTON/Raon-1-nano) under the Apache License 2.0.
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
