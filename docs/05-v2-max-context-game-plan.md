# v0.2.0 Implementation Plan: 262K Max Context, Game-Coexistence Runtime & Control-Packet Switching

## 1. v0.1.0 Baseline & Target Use Case

v0.1.0 (`197b2cd`) established a verified hybrid NPU+CPU engine for `KRAFTON/Raon-1-nano` (`3.1B`) on AMD Ryzen AI 7 350 (`XDNA 2 / npu2`, 8c/16t Zen 5, 64 GB RAM):
- **Prefill `L = 512`:** **`836.29 tok/s`** (`612.23 ms` — **3.01x** vs Phase 2.5, **12.76x** vs Phase 2B)
- **Prefill `L = 4096`:** **`735.99 tok/s`** (`5,565.32 ms` — **5.51x** vs Phase 2.5)
- **Decode `M = 1`:** **`31.81–32.99 tok/s`** (`raon_core_test.exe`), live `flm.exe serve --ctx-len 8192`: **`35.30 tok/s`** (`short_ko`), **`32.68 tok/s`** (`256 tok`), **`750.31 tok/s`** (`735 tok` prefill, TTFT `0.98 s`).

**v0.2.0 Target Scenario:** Running GPU+CPU-intensive games concurrently with multi-agent LLM reasoning/tool calls (shared world lore, isolated faction knowledge, chronological NPC long-term memory, background NPC gossip) over the standard OpenAI HTTP API (`flm.exe serve`).
This shifts the design priority toward:
1. Full **`262,144` (`256K`)** native context support without memory blowup.
2. **Low-CPU / DRAM-friendly Game Coexistence** so game 1% Low FPS does not stutter.
3. **Fast prefix reuse & delta updates** across multiple game entities (World → Faction → NPC Timeline → Current Turn).

---

## 2. Root-Cause Audit: Why v0.1.0 Stopped at ~4K–32K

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

## 3. v0.2.0 Milestones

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

*(Future v0.3.0 Track: `Raon1NanoMTP` 55M speculative decoding via `flm_backend_speculation_v1`.)*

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

---

## 5. Milestone 5B Measured Results

### 5.1 Dynamic Prefill Chunking (`T = 1024`) & Persistent `PrefillScratch` (Default Mode, `raon_core_test.exe`)

| Workload | M5A (`T = 512`) | M5B (`T = 1024`) | Speedup vs M5A | Key Notes |
|---|---:|---:|---:|---|
| Prefill `L = 512` | `818.39 tok/s` (`625.6 ms`) | **850.21 tok/s** (`602.2 ms`) | **+3.9%** | `disps=116`, `cpu_fb=0` |
| Prefill `L = 2048` | `776.14 tok/s` (`2,638.7 ms`) | **825.78 tok/s** (`2,480.1 ms`) | **+6.4%** | `disps=461`, `mla_attn=290.0 ms` |
| Prefill `L = 4096` | `721.75 tok/s` (`5,675.1 ms`) | **792.45 tok/s** (`5,168.8 ms`) | **+9.8%** | `disps=969`, `mla_attn=869.4 ms` |
| **Long Split-KV `L = 8192`** | `618.64 tok/s` (`13,241.9 ms`) | **699.33–702.80 tok/s** (`11,656–11,714 ms`) | **+13.1–13.6%** | `disps=2153`, `mla_attn=3,101.5 ms`, `top1=48920` |
| **Long Split-KV `L = 16384`** | `497.99 tok/s` (`32,900.1 ms`) | **574.96–575.37 tok/s** (`28,475.6 ms`) | **+15.5%** | `disps=5169`, `mla_attn=11,335.9 ms`, `top1=80774` |

### 5.2 Game-Coexistence Profile (`RAON_GAME_MODE=1`, Ryzen AI 7 350)

Auto-detected hybrid topology via Windows `GetLogicalProcessorInformationEx(RelationProcessorCore)`: Zen 5c E-cores `0xcccc` (4 physical E-cores, pinned workers + RAII caller guard), `BELOW_NORMAL` priority, `decode_gemv_min_bytes = 0` (100% NPU decode GEMV offload).

| Metric | Default Mode (All Cores, `Normal`) | Game Mode (`RAON_GAME_MODE=1`, E-Core `0xcccc`, `BelowNormal`) | Notes |
|---|---:|---:|---|
| Active CPU affinity / decode min bytes | `0x0` (OS auto) / `3.0 MiB` | **`0xcccc` (Zen 5c only) / `0.0 MiB`** | Zero P-core thread scheduling during LLM ops |
| Decode `32 tok @ctx=512` | **31.06 tok/s** (`31.87 tok/s` `@ctx=28`) | **27.79 tok/s** (`29.09 tok/s` `@ctx=28`) | Retains **~89.5–91.3%** decode throughput |
| Prefill `L = 2048` / `L = 4096` | `825.78` / `792.45 tok/s` | **648.20** / **628.22 tok/s** | Predictable background prefill on E-cores |

### 5.3 Internal Multi-Slot Prefix Tree Cache (`raon_core`, Option A — Zero `flm.exe` Changes)

Tree nodes store O(1) `19.27 MiB` RDA+ShortConv snapshot + delta-only MLA KV (`6.75 KiB/delta tok`) + optional `12 KiB` `last_stream` / `508 KiB` `last_logits`, surviving `clear_context()`, auto-saving outgoing turns before context clears, and zero-copy skipping ancestor MLA tokens already resident in `mla_latent_cache_`.

| Scenario (Hierarchical RPG Tree) | Reused Tokens | Warm Latency (vs Cold) | Cosine vs Cold | Top-1 Parity |
|---|---:|---:|---:|---|
| **CPU** Turn 2 (`World+FactionA -> NPC2`) | `384 / 448` | `1,878.5 ms` (vs `11,722.5 ms`, **6.24x**) | **1.000000** | `2323 == 2323` |
| **NPU Default** Turn 2 (`World+FactionA -> NPC2`) | `3,072 / 3,328` | `488.5 ms` (vs `4,223.7 ms`, **8.65x**) | **1.000000** | `22739 == 22739` |
| **NPU Default** Turn 3 (`World+FactionB -> NPC3`) | `2,048 / 3,328` | `1,847.9 ms` (**2.29x**) | **1.000000** | `39529 == 39529` |
| **NPU Default** Turn 4 (Return to `NPC1 + 8 dec + Followup`) | `3,336 / 3,368` | `483.1 ms` | **0.998447** | `259202 == 259202` |
| **NPU Default** Turn 5 (`FLM 2-chunk 2048 + 1280`) | `2,048 + 1,280` | **8.66 ms** (`chunk0`, `disps=1`) | **1.000000** | Exact |
| **NPU Game Mode** Turn 2 (`World+FactionA -> NPC2`) | `3,072 / 3,328` | `602.7 ms` (vs `5,346.0 ms`, **8.87x**) | **0.999958** | `22739 == 22739` |
| Tight Budget LRU Eviction (`88 MiB` NPU / `64 MiB` CPU) | — | Bounded `<= 73.52 MiB` (`3` evictions) | — | PASS |

### 5.4 Live `flm.exe serve --ctx-len 65536` (`RAON_GAME_MODE=1`) Multi-Entity OpenAI HTTP E2E

| Request (OpenAI `/v1/chat/completions`, `temp=0`, `max_tokens=32`) | Prompt Tokens | Cache Hit inside `raon_core` | Prefill TTFT & Speed | Decode Speed | Total Wall Time |
|---|---:|---|---:|---:|---:|
| **Req 1 (Cold):** `World + Faction A + NPC 1` | `4,926` | Cold miss (`0`) | `8.582 s` (`574.0 tok/s`) | `19.59 tok/s` | `9,545 ms` |
| **Req 2 (Hit World+FactionA):** `World + Faction A + NPC 2` | `4,923` | **`4,096 / 4,096`** (`zero_copy_mla=4096`, **`1.00 ms`**) | **1.880 s** (`2,618.5 tok/s`, **4.56x**) | `17.66 tok/s` | `3,564 ms` |
| **Req 3 (Hit World):** `World + Faction B + NPC 3` | `4,775` | **`3,072 / 4,096`** (`zero_copy_mla=3072`) | **3.649 s** (`1,308.5 tok/s`, **2.35x**) | `18.32 tok/s` | `4,722 ms` |
| **Req 4 (Return NPC 1):** `World + Faction A + NPC 1 + Reply + Followup` | `4,964` | **`4,096 / 4,096`** (`zero_copy_mla=3725`, **`1.32 ms`**) | **1.960 s** (`2,533.0 tok/s`, **4.38x**) | `20.27 tok/s` | `2,582 ms` |

---

## 6. Milestone 5C Results (Zero-Switch NPU MLA Decode, Window-Grouped Split-KV & Determinism Fix)

### 6.1 Zero-Switch Fused NPU Absorbed MLA Decode (`mode == 3` in `raon_decode_gemv.xclbin`)

- **Design:** Fused Absorbed MLA Decode (`mode == 3`) directly into `kernels/raon_decode_gemv/kernel/qmm.cc` alongside `mode == 0` (`Q4_K` GEMV), `mode == 1` (Fused SwiGLU MLP), and `mode == 2` (`Q8_NPU` `lm_head`). All decode kernels run inside a single persistent XRT `hw_context` with **zero context switches**.
- **Geometry & Streaming:** Processes 4 heads/pass × 8 passes (32 heads) and streams `128` latent KV tokens per stripe across the 32 AIE2p cores (4 tokens/core/block, reused `4,736 B` Ping/Pong buffers, static `.bss` `mla_o_acc[4 * 512]`, `aie::exp2<bf16>` online softmax, and FP32 `(m, l)` metadata merged across stripes in AVX-512 on host). Incremental KV synchronization (`mla_kv_dirty_from_`) packs and 4 KiB-page-syncs only dirty suffix stripes plus tail handling.
- **Direct NPU vs CPU Unit Parity & Latency (`tests/test_raon_core.cpp`, `RAON_GAME_MODE=1` vs Default):**
  - `kv_len = 512`: `cos = 0.999541`, NPU **`0.6372 ms`** (vs CPU `1.99–2.22 ms`)
  - `kv_len = 2,048`: `cos = 0.999623`, NPU **`1.3805 ms`** (vs CPU `5.16–7.55 ms`)
  - `kv_len = 2,049` (128-tok stripe + 1 CPU tail token): `cos = 0.999622`, NPU **`1.397 ms`**
  - `kv_len = 8,237`: `cos = 0.999732`, NPU **`4.597 ms`** (vs E-core CPU `35.79 ms`, **7.78x**)
  - `kv_len = 16,384`: `cos = 0.999785`, NPU **`8.7487 ms`** (vs E-core CPU `87.04 ms`, **9.95x**; Default CPU `44.88 ms`, **5.12x**)
  - `kv_len = 65,536`: `cos = 0.999913`, NPU **`33.6908 ms`** (vs E-core CPU `275.88 ms`, **8.19x**; Default CPU `181.09 ms`, **5.37x**)
- **Calibrated Dispatch Crossovers (`RAON_MLA_DECODE_NPU_MIN_KV`):**
  - End-to-end measurement showed that on **Default Mode** (all P+E cores), L2-tiled CPU Shared-KV beats 8-pass NPU MLA decode at 8K (`18.80 tok/s`) and 16K (`12.05 tok/s`) because per-token absorbed Q (`32×512`) still dominates at medium context, so Default Mode sets **`mla_decode_min_kv = 32,768`**.
  - On **`RAON_GAME_MODE=1`** (4× Zen 5c E-cores only, P-cores reserved for game), NPU MLA decode (`mode == 3`) beats E-core Shared-KV at both 8K (**`15.47 tok/s`** vs `14.73`, `+5.0%`) and 16K (**`10.48 tok/s`**, `mla_attn=472.14 ms` vs `9.04 tok/s`, `612.8 ms`, **`+15.9%`**) while keeping CPU load minimal, so `RAON_GAME_MODE=1` auto-calibrates **`mla_decode_min_kv = 4,096`**.

### 6.2 Window-Grouped Split-KV Prefill (`RAON_MLA_KV_WIN_GROUP=2` + Persistent Scratch)

- Batches `G = 2` consecutive KV windows inside `RaonModel::run_mla_unabsorbed_batch` on `mm_rtm2_glu` before switching to `raon_mla_prefill` (cutting `mm_rtm2_glu <-> raon_mla_prefill` `hw_context` switches by **50%** across long prompts) and reuses persistent `prefill_scratch_.kv_lat_win` / `kv_exp_group` buffers to eliminate per-chunk 128 MiB OS page faults.
- **Measured End-to-End Prefill (post-fix release suite):**
  - **Default Mode:** `L = 512: 884.89 tok/s`, `L = 4096: 763.01 tok/s`, **`L = 8192: 734.20 tok/s`**, **`L = 16384: 655.19 tok/s`** (**+31.6%** over M5A `498.0 tok/s`), Prefix Cache Turn 2 (`3,072 / 3,328` reused) = **`8.72x`** (`cos = 1`).
  - **`RAON_GAME_MODE=1`:** `L = 512: 671.47 tok/s`, `L = 4096: 624.59 tok/s`, **`L = 8192: 634.39 tok/s`**, **`L = 16384: 519.75 tok/s`**, Prefix Cache Turn 2 = **`8.71x`** (`cos = 1`).

### 6.3 Root-Cause Fix for Intermittent NPU `checkpoint()/restore()` Bit-Diff

- **Symptom:** CPU-only runs were 100% deterministic across `restore()`, while NPU decode runs intermittently failed bit-identity (`ndiff ~242K–255K / 259,840`, `argmax1 == argmax2`) on `restore(); forward()`.
- **Root Cause:** Sub-layer tracing + back-to-back probes in `execute_decode_gemv_locked` and `execute_decode_mlp_locked` showed that every mismatch originated in 1536-row (`3,072 B`) decode outputs in `decode_bo_y`, where `bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, 4096, 0)` on Windows XRT intermittently left the tail (`idx=1520..1535`, bytes `3040..3071`) or head (`idx=0..15`) cache line holding the prior call's `decode_bo_y` contents.
- **Fix:** Added `sync_decode_y()` in `src/core/xrt_linear_executor.cpp` enforcing `kMinFromDeviceSyncBytes = 16384` (matching normal >=16 KiB NPU BO readbacks) alongside `normal_cache` on S2MM descriptors in `append_decode_gemv_seq`. Verified across **15/15** `RAON_GAME_MODE=1` runs + **5/5** Default Mode runs (**300/300** consecutive `restore()` checks bit-exact, zero throughput regression) and added an alternating-input determinism test for `decode_mlp` in `tests/test_raon_core.cpp`.

### 6.4 Live `flm.exe serve --ctx-len 65536` (`RAON_GAME_MODE=1`) M5C Verification

| Request (`/v1/chat/completions`, `temp=0`, `--ctx-len 65536`, `RAON_GAME_MODE=1`) | Prompt Tokens | Notes / Cache Behavior | Prefill Speed (TTFT) | Decode Speed |
|---|---:|---|---:|---:|
| **8K Chronicle (`max_tokens=32`)** | `8,018` | `G=2` Split-KV prefill + NPU MLA decode (`min_kv=4096`), `kv 8049/65536` | **`589.29 tok/s`** (`13.606 s`) | **`16.39 tok/s`** |
| **8K QA (`max_tokens=160`)** | `7,877` | Full reasoning + exact answer (`stop`), `kv 7980/65536` | **`599.76 tok/s`** (`13.134 s`) | **`16.20 tok/s`** (`104 tok`) |
| **Multi-Entity RPG Prefix Hit** | `2,993` | `prefix_cache HIT: reused=2048/2993 tok (zero_copy_mla=2048)` | **`1,774.80 tok/s`** (`1.686 s`) | **`21.10 tok/s`** |

