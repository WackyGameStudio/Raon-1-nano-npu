# v2 Implementation Plan: 262K Max Context, Game-Coexistence Runtime & Control-Packet Switching

## 1. v1.0 Baseline & Target Use Case

v1.0 (`197b2cd`) established a verified hybrid NPU+CPU engine for `KRAFTON/Raon-1-nano` (`3.1B`) on AMD Ryzen AI 7 350 (`XDNA 2 / npu2`, 8c/16t Zen 5, 64 GB RAM):
- **Prefill `L = 512`:** **`836.29 tok/s`** (`612.23 ms` — **3.01x** vs Phase 2.5, **12.76x** vs Phase 2B)
- **Prefill `L = 4096`:** **`735.99 tok/s`** (`5,565.32 ms` — **5.51x** vs Phase 2.5)
- **Decode `M = 1`:** **`31.81–32.99 tok/s`** (`raon_core_test.exe`), live `flm.exe serve --ctx-len 8192`: **`35.30 tok/s`** (`short_ko`), **`32.68 tok/s`** (`256 tok`), **`750.31 tok/s`** (`735 tok` prefill, TTFT `0.98 s`).

**v2 Target Scenario:** Running GPU+CPU-intensive games concurrently with multi-agent LLM reasoning/tool calls (shared world lore, isolated faction knowledge, chronological NPC long-term memory, background NPC gossip) over the standard OpenAI HTTP API (`flm.exe serve`).
This shifts the design priority toward:
1. Full **`262,144` (`256K`)** native context support without memory blowup.
2. **Low-CPU / DRAM-friendly Game Coexistence** so game 1% Low FPS does not stutter.
3. **Fast prefix reuse & delta updates** across multiple game entities (World → Faction → NPC Timeline → Current Turn).

---

## 2. Root-Cause Audit: Why v1.0 Stopped at ~4K–32K

While persistent state memory at `262,144` tokens is small (`1.69 GiB` MLA latent cache at `6.75 KiB/tok` across 6 layers + `19.27 MiB` constant `O(1)` RDA state), four execution blockers prevent scaling to `64K–256K`:

1. **Shim DMA 10-bit Hardware Limit (`kv_pad <= 65,536`) & Offset Overflow:**
   - `build_mla_prefill_seq` passed full `kv_blocks = kv_pad / 64` as `size[1]` to `npu_dma_memcpy_nd`, hitting AIE2p Shim DMA's 10-bit wrap cap (`size[1] <= 1024` ➔ max `65,536` tokens) and 32-bit element offset overflow at `256K`.
2. **Transient Expansion Buffer & Single-BO Explosion (`4.0 GiB` + `5.0 GiB`):**
   - `run_mla_unabsorbed_batch` expanded `[0..max_kv]` into `kv_exp` (`16 KiB/tok` ➔ `4.0 GiB` @256K) and `mla_bo_kv` (`20 KiB/tok` ➔ `5.0 GiB` single contiguous pinned XRT BO @256K).
3. **$O(L^2 / 512)$ Redundant `kv_b_proj` Expansion:**
   - Re-expanding `[0..max_kv]` on every 512-token prefill chunk or short `100–300` token game delta on top of a `16K–256K` prefix caused avoidable NPU/memory overhead.
4. **`M = 1` Decode DRAM Bandwidth Blowup at 64K–256K:**
   - Head-outer `run_mla_attn_step` (32 heads across threads) re-read `288 MiB/layer` latent cache multiple times per token (`~27.6 GiB` DRAM reads/token @256K), starving co-running GPU/CPU game workloads.

---

## 3. v2 Milestones

### Milestone 5A — 262,144 (256K) Core & Game Memory Protection
1. **`raon_mla_prefill` v2 (Split-KV + Native `bfp16ebs8` + `conv_even` + `(m, l)` FP32 Output Strip):**
   - Emits `d_v_out = 136` BF16 (`128` normalized output + `8` BF16 slots carrying FP32 `(m_w, l_w)` per row) and window-relative `rtp_buffer[3] = kv_win_start`.
   - Applies AIE `aie::set_rounding(aie::rounding_mode::conv_even)` and native `bfp16ebs8` `mmul<8,8,8>` matching FLM's long-context accuracy & register-pressure fix.
   - Host splits `[0, max_kv)` into bounded windows (`RAON_MLA_KV_WIN`, default `4096`), capping `mla_bo_kv <= 80 MiB`, `kv_exp <= 64 MiB`, and `kv_blocks <= 64 << 1024` at any context length up to `262,144`.
   - Zero extra overhead on single-window prompts (`max_kv <= 4096`).
2. **Shared-KV Tiled Online Softmax (`run_mla_attn_step` & `run_mla_batch` for `kv_len > 2048`):**
   - Precomputes `q_abs` across 32 heads (`72 KiB`), sweeps KV cache in L2-resident `256`-token tiles across all 32 heads simultaneously, and merges thread partials — reducing `256K` decode DRAM reads by **~16x** (`~27.6 GiB → ~1.7 GiB/tok`).
3. **Long-Prefix + Short-Delta Absorbed Auto-Branch (`RAON_MLA_ABSORBED_DELTA_MAX_T`, default `16`):**
   - When `ctx_start >= 2048`, `T <= 16`, and `ctx_start >= 4 * T`, bypasses full-prefix `kv_b_proj` expansion and runs Shared-KV Absorbed MLA directly (`T >= 16` uses NPU Split-KV, which measured `2.95x` faster than CPU Absorbed at `ctx=4096, T=64`).

### Milestone 5B — Game-Coexistence Low-CPU Profile & Automatic Prefix Tree Cache
1. **Multi-Slot Automatic Prefix Tree Cache inside `raon_core`:**
   - Survives `clear_context()` across OpenAI HTTP turns (no `flm.exe` modification needed), performs longest-common-prefix (LCP) matching (`Root` World → Faction → NPC Timeline), and restores matching state in milliseconds with LRU + memory budget eviction.
2. **Game-Coexistence CPU Profile:**
   - E-core (`Zen 5c`) thread affinity + `BELOW_NORMAL` priority + `RAON_DECODE_NPU_MIN_MB=0` full NPU decode offload to shield game 1% Low FPS.
3. **Host Compute & Async Pipeline:**
   - Dynamic Q chunking (`1024–2048`) to cut `kv_b_proj` recomputation, Split-KV CPU↔NPU double-buffered packing/merging, Zen 5 `AVX512_BF16`/`VNNI` (`ple`/`mhc`/Shared-KV), and optional `BFP16` 2-half `raon_mla_prefill` throughput upgrade.

### Milestone 5C — `aie2p-launchlib` Control-Packet Switching (+ Optional NPU MLA Decode)
1. Bundle `mm_rtm2_glu` and `raon_mla_prefill` v2 in a single XRT `hw_context` via `aie2p-launchlib`, cutting inter-op switch cost **~26x** (`2.32 ms → ~0.09 ms`) across 64K–256K Split-KV runs.
2. Optionally offload `Absorbed MLA` decode (`M = 1`) to a dedicated NPU bitstream (`raon_mla_decode.xclbin`).

*(Future v3 Track: `Raon1NanoMTP` 55M speculative decoding via `flm_backend_speculation_v1`.)*

---

## 4. Milestone 5A Measured Results

### 4.1 `raon_mla_prefill` v2 Direct Unit Parity (Up to `262,144` / `256K` Tokens)

| Case | Windows (`W`) | Cosine (NPU vs CPU) | NPU Time | CPU Time |
|---|---:|---:|---:|---:|
| Single-window `ctx=0, T=128` | 1 | **0.999794** | 0.90 ms | 12.47 ms |
| Single-window `ctx=0, T=200` | 1 | **0.999788** | 1.33 ms | 23.43 ms |
| Single-window `ctx=37, T=150` | 1 | **0.999749** | 1.05 ms | 20.55 ms |
| Single-window `ctx=0, T=512` | 1 | **0.999771** | 2.96 ms | 156.08 ms |
| Single-window `ctx=0, T=1024` | 1 | **0.999755** | 7.65 ms | 686.46 ms |
| Split-KV `ctx=0, T=512` (`W=256`) | 2 | **0.999775** | 6.12 ms | 162.10 ms |
| Split-KV `ctx=4096, T=256` (`W=4096`) | 2 | **0.999611** | 16.74 ms | 2,057.37 ms |
| Split-KV `ctx=65536, T=128` (`W=4096`) | 17 | **0.999626** | 150.70 ms | 1,038.48 ms |
| **Split-KV `ctx=262016, T=128` (`max_kv = 262,144`)** | **64** | **0.999632** | **602.71 ms** | 2,150.21 ms |

- All `Q4_K` GEMM (`30` dispatches, `cos=0.999797–0.999940`), unified Decode GEMV + Fused MLP (`cos=0.999920–0.999994`), and `Q8_NPU` `lm_head` (`cos=0.999992`, `4/4` argmax match) PASS; full-model `L=512` NPU MLA vs Absorbed CPU MLA PASS (`top1=626`, `cos=0.999104`).
- `update_max_length(262144)` PASS (`1.69 GiB` MLA latent cache allocated cleanly).

### 4.2 End-to-End Offline Benchmarks (`raon_core_test.exe --bench --test-long-ctx`, `cpu_fb = 0`)

| Workload | Latency | Throughput | Key Notes |
|---|---:|---:|---|
| Prefill `L = 28` | 102.36 ms | **273.56 tok/s** | `disps=104`, `mla_attn=11.97 ms` |
| Prefill `L = 128` | 224.10 ms | **571.17 tok/s** | `disps=110`, `mla_attn=22.30 ms` |
| Prefill `L = 512` | 625.62 ms | **818.39 tok/s** | `disps=116`, `mla_attn=53.71 ms` |
| Prefill `L = 2048` | 2,638.69 ms | **776.14 tok/s** | `disps=497`, `mla_attn=396.31 ms` |
| Prefill `L = 4096` | 5,675.07 ms | **721.75 tok/s** | `disps=1089`, `mla_attn=1,222.12 ms` |
| **Long Split-KV `L = 8192`** | 13,241.9 ms | **618.64 tok/s** | `disps=2609`, `mla_attn=4,349.49 ms`, `top1=48920` |
| **Long Split-KV `L = 16384`** | 32,900.1 ms | **497.99 tok/s** | `disps=6945`, `mla_attn=15,654.5 ms`, `top1=80774` |
| Decode `32 tok @ctx=512` | 1,035.66 ms | **30.90 tok/s** | `33.17 tok/s` (`23 tok @ctx=28`) |
| Shared-KV Decode `8 tok @ctx=8192` | 461.08 ms | **17.35 tok/s** | `mla_attn=214.23 ms` (`~26.8 ms/tok`) |
| Shared-KV Decode `8 tok @ctx=16384` | 613.15 ms | **13.05 tok/s** | `mla_attn=359.54 ms` (`~44.9 ms/tok`) |
| Long-Prefix+Delta `ctx=4096, T=64` | 347.75 ms (`Unab`) vs 1,027.83 ms (`Abs`) | `cos = 0.999066` | `top1=28100 == 28100`; default threshold tuned to `16` (`T >= 16` stays on NPU Split-KV) |

### 4.3 Live `flm.exe serve --ctx-len 65536` End-to-End Verification

| Prompt | Prompt -> Completion | Prefill Speed (TTFT) | Decode Speed | Output Verification |
|---|---:|---:|---:|---|
| `short_ko` | `22 -> 28 tok` | **158.00 tok/s** (`0.139 s`) | **33.31 tok/s** | Coherent Korean reply |
| `long_prefill_600` | `790 -> 95 tok` | **737.07–752.54 tok/s** (`1.05–1.07 s`) | **30.31–31.09 tok/s** | Accurate Korean reasoning & summary |
| **`long_prefill_5k`** (`>8K` Split-KV) | `8,353 -> 96 tok` | **597.92–598.72 tok/s** (`13.95–13.97 s`) | **18.37–19.14 tok/s** | Accurate fact extraction (`12.89%` of 64K KV) |
