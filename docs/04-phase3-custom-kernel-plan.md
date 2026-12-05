# Phase 3 Implementation Plan: XDNA 2 Kernel Optimization & Custom `amd/IRON` Bitstreams

## 1. Purpose & Measured Starting Point (Phase 2.5 Baseline)

Phase 2.5 (`14840a8`) brought **Prefill `L = 512` from `65.55 tok/s` to `278.12 tok/s` (`4.24x`)** and live `flm.exe serve` (`430 tok`) to **`291.84 tok/s`** using only the shipped fixed-512 `mm.xclbin`. Per-stage profiling (`docs/03-phase25-profiling-report.md`) proved that all 103 `Q4_K` NPU dispatches account for only **222.0 ms (12.1%)** at `L = 512` and **5.8%** at `L = 4096`, while remaining CPU stages dominate:

| Workload | Baseline (Phase 2.5 NPU) | #1 Bottleneck | #2 Bottleneck | #3 Bottleneck |
|---|---:|---|---|---|
| Prefill `L = 28` | `104.45 tok/s` (268.1 ms) | NPU fixed-512 overcompute (`175.5 ms`, 65.5%) | `mlp` + SwiGLU (`117.8 ms` incl. NPU) | `rda_core` (`28.7 ms`) |
| Prefill `L = 512` | `278.12 tok/s` (1840.9 ms) | `mla_attn` CPU O(L²) (`557.3 ms`, 30.3%) | `rda_core` CPU WY (`427.7 ms`, 23.2%) | `ple_gate` (`289.4 ms`) + CPU SwiGLU (~`190 ms`) |
| Prefill `L = 4096` | `133.61 tok/s` (30655.4 ms) | **`mla_attn` CPU O(L²)** (`21187.4 ms`, **69.1%**) | `rda_core` (`3103.5 ms`, 10.1%) | `mlp` (`2332.9 ms`) + `ple_gate` (`2086.3 ms`) |
| Decode `M = 1` (`@512`) | `23.57 tok/s` (42.4 ms/tok) | CPU `mlp` GEMV (`38.9%`) | CPU `lm_head` `Q8_NPU` (`22.6%`) | CPU `rda_proj` + `mla_proj` (`22.1%`) |

Target host environment verified for execution:
- **Device:** AMD Ryzen AI 7 350 (`XDNA 2` / `npu2` / `aie2p`, 8 cores / 16 threads Zen 5, 64 GB RAM).
- **Host Runtime:** FastFlowLM `v1.0.14` (`C:\Program Files\flm\flm.exe`, shipped signed `.xclbin` suite including `D3-Edge-NPU2\mm_rtm2_glu.xclbin`).
- **Custom Bitstream Toolchain:** WSL2 `Ubuntu-24.04` (`uv` / `python3`) for `mlir-aie` (`amd/IRON`) + Peano (`llvm-aie` targeting `aie2p-none-unknown-elf`).

---

## 2. Two-Track Phase 3 Architecture

Phase 3 splits cleanly into two sequential tracks so immediate XDNA 2 gains ship right away while custom `amd/IRON` bitstreams are compiled and validated individually.

### 2.1 Track 3A — Immediate Signed-Xclbin + Algorithmic Prefill Acceleration (Zero Custom Compile Risk)

1. **`mm_rtm2_glu.xclbin` (`dequant_mm_bfp16_rtm2_glu_512x512x512`, `D3-Edge-NPU2`):**
   - **Parallel memtile Y join (`rtm2`):** Removes inter-column serialization stalls (~1.05–1.12x plain GEMM speedup, bit-identical to `mm.xclbin`).
   - **Runtime row count (`rtm`, `m ∈ {16, 32, …, 128}`, covered `4·m` rows):** Replaces wasted fixed-512 padding on short prompts (`L = 28 → 64 rows`, `L = 128 → 128 rows`), cutting short-prompt NPU compute and H2D sync up to **8x**. Note memtile re-arm/restore sequence runs cleanly per reduced-row call when `(blocks * 512 - covered) >= 128`.
   - **Fused MLP `SwiGLU` epilogue (`rtp_act = 3`):** Re-packs `mlp_gate_up` (`[gate | up]` → 64-row core pairs `[up_block | gate_block]` via `interleave_q4k_weights_glu`), computing `y = silu(gate) * up` directly inside AIE2p cores. Eliminates `~190 ms` CPU SwiGLU at `L = 512` (`~1,520 ms` at `L = 4096`) and halves MLP output D2H transfer bytes.

2. **NPU-Expanded Unabsorbed Prefill MLA (`use_unabsorbed_mla = true` for `kv_len >= 64`):**
   - Persistent context cache stays compact at **`[kv_len, 576]` BF16 latent (`6.75 KiB / token`)** (`checkpoint`/`restore` zero-copy semantics unchanged).
   - Instead of computing high-dimensional `512 + 64 = 576` latent dot products + `W_UK`/`W_UV` per-head absorption on CPU (`O(L² × 576 + L × 576 × 128)` per head), Phase 3A expands the contiguous latent prefix **`[kv_len, 512]` via `lw.mla.kv_b_proj` `[8192, 512]` Q4_K on the NPU** (`~1–4 ms`), then executes **AVX-512 4-query shared-KV unabsorbed causal attention** at **`d_k = 192` (`k_nope[128] | k_pe[64]`)** and **`d_v = 128`**.
   - Reduces `mla_attn` CPU FLOPs and KV cache traffic by **~3.4x** (`L = 512..4096`), immediately reclaiming the majority of the `21.19 s` `L = 4096` bottleneck without sacrificing long-context KV footprint.
   - `M = 1` single-token decode retains the CPU matrix-absorption path (`W_UK`/`W_UV`) so interactive decode avoids `kv_b_proj` expansion overhead.

---

### 2.2 Track 3B — Custom `amd/IRON` (`mlir-aie`) + Peano Bitstreams (`WSL2 Ubuntu-24.04`)

Track 3B compiles model-specific `.xclbin` kernels in WSL2 (`~/.venv-iron` with `mlir_aie` + pinned `llvm-aie` Peano targeting `aie2p`) and bundles them for Windows XRT execution alongside `flm.exe`. Every custom design parameterizes `num_columns = 8 | 4` for multi-XDNA-2 compatibility.

1. **WSL2 `IRON` Toolchain Bring-Up:**
   - Install `mlir_aie` + `llvm-aie` (`peano`) inside WSL2 `Ubuntu-24.04` (`uv` venv) and verify bitstream build smoke test against `refs/FastFlowLM/flm-dev-kit/FLM_Xclbin/dequant_mm_bfp16_rtm2_glu_512x512x512`.

2. **Custom Kernel 1 — `raon_lm_head_q8.xclbin` & `raon_decode_q4k_gemv.xclbin` (Decode `M = 1`):**
   - *Design check:* Shipped `Gemma4-E2B\lm_head.xclbin` cannot be reused because it targets `Q4_1` weights and bakes Gemma-4's `30.0 * tanh(x / 30)` logit softcap inside the kernel.
   - Derive **`raon_lm_head_q8.xclbin`** from `refs/FastFlowLM/flm-dev-kit/FLM_Xclbin/Qwen3_5/lm_head_npu_bin` with baked `D = 1536` (`vocab_padded = 262144` or chunked `split_apps`) and `Q8_NPU` (`5/8` byte layout matching Raon's `lm_head` tensor), targeting `lm_head` latency (`307 ms / 32 tok` → **`< 90 ms`**).
   - Pair with `Q4_K` `M = 1..8` `dequant_gemv` for `mlp` + `rda_proj` + `mla_proj` to push interactive decode from `23.57 tok/s` toward **35–45+ tok/s**.

3. **Custom Kernel 2 — `raon_mla_prefill.xclbin` (Long-Context Prefill Attention):**
   - Derive from `FLM_Xclbin/Qwen3_5/gated_attention_prefill` / `Gemma4/attention_DH_256_prefill` (`aie2p` Flash-Attention2 tiling, causal masking, online softmax, `lc = 16`–`32` query blocks):
     - Specialize for Raon-1-nano MLA unabsorbed head dimensions **`DH_QK = 192`** (`k_nope[128] + k_pe[64]`), **`DH_V = 128`**, MHA `GQA = 1:1` (`32` heads).
     - Keeps `mla_attn` on XDNA 2 AIE2p cores at **`~40 TFLOPS` effective**, targeting `L = 4096` `mla_attn` `< 500 ms` and **`500+ tok/s` prefill at 4K**.

4. **Custom Kernel 3 — `raon_rda_wy_prefill.xclbin` (`RDA_prefill.xclbin`, 32-Tile WY Vector-Decay):**
   - Derive from `FLM_Xclbin/Qwen3_5/gate_delta_net_prefill` (`C = 16` WY recurrence).
   - Map `16` RDA heads across 32 tiles (`2` tiles/head, or `4`-column fallback), executing `ShortConv1d` + L2-norm + vector-decay WY solve (`S` resident in L1 `64 KiB/head`), targeting `L = 512` `rda_core` `< 80 ms`.

5. **Custom Kernel 4 — `raon_prefill.switches` (`aie2p-launchlib` Control-Packet Switching):**
   - Combine `mm_rtm2_glu`, `raon_mla_prefill`, and `raon_rda_wy_prefill` apps inside a single XRT `hw_context` so inter-stage NPU switches cost `~0.1 ms` instead of `~2.5 ms`.

---

## 3. Verification & Exit Criteria

### Phase 3A Exit Criteria
- Direct NPU vs CPU unit parity (`M = 28, 128, 512`):
  - Plain RTM GEMMs (`mm_rtm2_glu.xclbin`) `cos >= 0.995` across reduced-row (`m = 16, 32`) and full (`m = 128`) dispatches.
  - Fused `linear_q4k_swiglu` (`mlp_gate_up`) vs CPU `linear_q4k + SwiGLU` `cos >= 0.995`.
- Unabsorbed vs Absorbed MLA parity (`L = 128`, `L = 512`, CPU oracle): `cos >= 0.995`, identical greedy `top1`.
- End-to-end NPU (`mm_rtm2_glu.xclbin`) suite (`raon_core_test.exe --npu ... --bench`):
  - `top1 = 171038` matching Python BF16 oracle, `checkpoint()`/`restore()` bit-exact, `309+` consecutive NPU launches with 0 timeouts, measurable speedups across `L = 28..4096`, and live `flm.exe serve` (`--ctx-len 8192`) green.

### Phase 3B Exit Criteria
- Native WSL2 `mlir-aie` + Peano compilation produces verified `aie2p` `.xclbin` binaries under Windows XRT.
- `1000+` consecutive multi-context/switch launches with zero Shim DMA queue leaks or ERT hangs.
- Long-context prefill `L = 4096 >= 400–500 tok/s`, decode `M = 1 >= 35–45 tok/s`, and `32K–262K` context memory budget validation.

---

## 4. Phase 3A Measured Results (Ryzen AI 7 350 XDNA 2, `mm_rtm2_glu.xclbin`)

### 4.1 Direct Unit Parity (`M = 28, 128, 512`, `dispatches = 30`)

| Kernel Mode / Projection | `M = 28` Cos (NPU vs CPU) | `M = 128` Cos (NPU vs CPU) | `M = 512` Cos (NPU vs CPU) |
|---|---:|---:|---:|
| Plain RTM `ple_emb_proj (6144x1536)` | 0.999937 (`0.46 ms vs 5.26 ms`) | 0.999935 (`0.59 ms vs 18.43 ms`) | 0.999934 (`1.40 ms vs 69.64 ms`) |
| Plain RTM `layer0.rda.qkvgf_a (8320x1536)` | 0.999938 (`0.57 ms vs 6.28 ms`) | 0.999936 (`0.76 ms vs 22.76 ms`) | 0.999937 (`1.99 ms vs 89.58 ms`) |
| Plain RTM `layer3.mla.q_b (6144x512)` | 0.999940 (`0.32 ms vs 1.23 ms`) | 0.999939 (`0.42 ms vs 5.84 ms`) | 0.999939 (`0.88 ms vs 21.53 ms`) |
| Plain RTM `layer0.mlp.gate_up (12288x1536)` | 0.999940 (`0.74 ms vs 8.01 ms`) | 0.999939 (`1.06 ms vs 33.36 ms`) | 0.999939 (`2.42 ms vs 133.33 ms`) |
| **Fused SwiGLU `layer0.mlp.gate_up`** | **0.999800** (`0.74 ms vs 8.20 ms`) | **0.999799** (`0.94 ms vs 36.42 ms`) | **0.999797** (`2.24 ms vs 166.63 ms`) |

- CPU Unabsorbed vs Absorbed MLA parity:
  - `L = 128`: `top1 = 48920 == 48920`, `cos = 0.999188`
  - `L = 512`: `top1 = 626 == 626`, `cos = 0.999370`
- End-to-End NPU parity: `top1 = 171038 == oracle`, `checkpoint()`/`restore()` bit-exact PASS, `prefill(27)+forward(1)` `cos = 0.998164`, **309 consecutive launches** stress test PASS (`cpu_fb = 0`).

### 4.2 Prefill & Live Server Speedups (Phase 2.5 NPU vs Phase 3A NPU)

| Benchmark | Phase 2.5 NPU (`mm.xclbin`) | Phase 3A NPU (`mm_rtm2_glu.xclbin`) | Phase 3A Speedup vs 2.5 | Major Component Wins (`mla_attn`, `mlp`, `ert`) |
|---|---:|---:|---:|---|
| Prefill `L = 28` | `104.45 tok/s` (268.1 ms) | **`219.10 tok/s`** (127.8 ms) | **2.10x** | `ert`: `163.3 -> 49.4 ms`, `mlp`: `117.8 -> 29.3 ms` |
| Prefill `L = 128` | `242.56 tok/s` (527.7 ms) | **`356.50 tok/s`** (359.0 ms) | **1.47x** | `mlp`: `156.1 -> 46.9 ms`, `mla_attn`: `60.7 -> 22.0 ms` |
| Prefill `L = 512` | `278.12 tok/s` (1840.9 ms) | **`436.62 tok/s`** (1172.6 ms) | **1.57x** | `mla_attn`: `557.3 -> 147.7 ms` (**3.77x**), `mlp`: `294.9 -> 85.4 ms` (**3.45x**) |
| Prefill `L = 2048` | `182.02 tok/s` (11251.6 ms) | **`334.91 tok/s`** (6115.2 ms) | **1.84x** | `mla_attn`: `6311.8 -> 1916.4 ms` (**3.29x**), `mlp`: `1171.9 -> 352.5 ms` |
| Prefill `L = 4096` | `133.61 tok/s` (30655.4 ms) | **`268.86 tok/s`** (15234.5 ms) | **2.01x** | `mla_attn`: `21187.4 -> 7194.9 ms` (**2.94x**), `mlp`: `2332.9 -> 700.1 ms` |
| Live `flm.exe serve` (`short_ko`, `27 tok`) | `91.59 tok/s` (0.295 s) | **`167.24 tok/s`** (0.161 s) | **1.83x** | Decode `22.85 tok/s` (`22 tok`) |
| Live `flm.exe serve` (`long_200plus`, `430 tok`) | `291.84 tok/s` (1.473 s) | **`503.76 tok/s`** (0.854 s) | **1.73x** | Decode `19.29 tok/s` (`24 tok`), `--ctx-len 8192` |
| Decode `32 tok @ ctx=512` (`M=1`) | `23.57 tok/s` | `18.40 tok/s` (CPU fallback) | — | Confirms Track 3B Kernel 1 (`raon_lm_head_q8` + `gemv`) priority |

### 4.3 Updated Remaining Bottlenecks Entering Track 3B

After Phase 3A, NPU linear GEMMs at `L = 512` (`161.6 ms`, 13.8%) and `L = 4096` (`1,513.5 ms`, 9.9%) remain fast, leaving three clear Track 3B targets:
1. **`mla_attn` (`L = 4096`: `7,194.9 ms`, 47.2%)** → Custom `raon_mla_prefill.xclbin` (`DH_QK=192`, `DH_V=128`).
2. **`rda_core` (`L = 512`: `408.9 ms`, 34.9% / `L = 4096`: `3,255.3 ms`, 21.4%)** → Custom `raon_rda_wy_prefill.xclbin`.
3. **`ple_gate` (`L = 512`: `279.3 ms`, 23.8% / `L = 4096`: `2,222.6 ms`, 14.6%) + `M = 1` Decode (`18.4–22.9 tok/s`)** → Custom `raon_lm_head_q8.xclbin` + `Q4_K` GEMV + `mhc`/`ple` fusion.

---

## 5. Track 3B Milestone 1 Results: Custom `raon_lm_head_q8.xclbin`

Built natively via WSL2 `Ubuntu-24.04` using pinned `mlir-aie` (`4143812c93bf205250a9b762fb09147410e87558`), Peano `llvm-aie==22.0.0.2026090201+a36c62b9`, and standalone `xclbinutil` (`XRT 2.29.0`) from `kernels/raon_lm_head_q8/`, targeting `npu2` (`8` columns × `4` cores = `32` cores, `MODEL_DIM=1536`, `VOCAB_SIZE=259840`, padded `260096` / `254` rounds, pre-normalized `BF16` activation `x_ty=(1536, 1)`, `Q8_NPU` weights).

### 5.1 Toolchain & Bitstream Build
- **Kernel & IRON Graph (`kernels/raon_lm_head_q8/`):** Compiled cleanly to `raon_lm_head_q8.xclbin` (`101 KB`) and staged to `build/bundle/xclbins/raon_lm_head_q8.xclbin`.
- **Host Integration:** `XrtNpuLinearExecutor` (`prepare_q8_npu_weight`, `linear_q8_npu`, `is_lm_head_npu_active`), `RaonModel::prepare_weights_for_executor()`, and `src/extension/raon_extension.cpp` auto-discover `raon_lm_head_q8.xclbin` alongside `mm_rtm2_glu.xclbin`.

### 5.2 Direct Unit Parity & End-to-End Verification (`raon_core_test.exe --bench` + Live `flm.exe serve`)
- **Direct 4-Trial `lm_head` Parity (`NPU Q8_NPU` vs `CPU AVX-512`):**
  - Trial 0: `cos = 0.999992`, `argmax = 9770 (cpu=9770)`, `npu = 6.82 ms` vs `cpu = 8.57 ms`
  - Trial 1: `cos = 0.999992`, `argmax = 153950 (cpu=153950)`, `npu = 6.50 ms` vs `cpu = 9.22 ms`
  - Trial 2: `cos = 0.999992`, `argmax = 14439 (cpu=14439)`, `npu = 6.64 ms` vs `cpu = 8.52 ms`
  - Trial 3: `cos = 0.999992`, `argmax = 110929 (cpu=110929)`, `npu = 7.98 ms` vs `cpu = 10.44 ms`
- **Full Suite (`ALL RAON_CORE C++ TESTS PASSED`):**
  - `npu_active=true`, `lm_head_npu_active=true`, prefill `top1 = 171038 == oracle`, `checkpoint()/restore()` bit-exact, `prefill(N-1)+forward(1)` `cos = 0.998166`, **312 consecutive NPU launches** PASS (`cpu_fb = 0`).
  - `DECODE 32tok @ctx=512`: `20.80 tok/s` (`1538.75 ms`, `lm = 204.55 ms` = **`6.39 ms/tok`**, up from Phase 3A CPU `lm_head` decode baseline `18.40 tok/s`, **+13.0%**). Short 23-tok greedy decode: **`24.63 tok/s`** (`933.75 ms`).
  - Prefill benchmarks (`L = 512`: `438.05 tok/s` / `1168.81 ms`; `L = 2048`: `350.70 tok/s` / `5839.72 ms`; `L = 4096`: `276.80 tok/s` / `14797.5 ms`).
- **Live `flm.exe --model-extension build\bundle\extension.json serve raon1-nano:3.1b --ctx-len 8192`:**
  - Startup verified: `[raon1-nano-npu] XRT NPU offload active (mm.xclbin: mm_rtm2_glu.xclbin, lm_head: raon_lm_head_q8.xclbin)`.
  - `short_ko` (`20 prompt -> 12 tok`): `"한국의 수도는 서울입니다."`, decode **`22.18 tok/s`**.
  - `long_200plus` (`30 prompt -> 256 tok`): coherent Korean technical Markdown explanation, prefill `224.57 tok/s`, decode **`20.87 tok/s`**.
  - `352-tok` Korean prefill (`32 gen tok`): prefill **`420.06 tok/s`**, decode **`19.23 tok/s`**.

### 5.3 Next Track 3B Milestones
1. **Custom Kernel 1b — `Q4_K` Decode GEMV (`mlp`, `rda_proj`, `mla_proj`):** Completed below in Section 6 (`raon_decode_gemv.xclbin`).
2. **Custom Kernel 2 — `raon_mla_prefill.xclbin` (`DH_QK=192`, `DH_V=128`):** Targets the `6.84 s` (`46.2%`) `mla_attn` bottleneck at `L = 4096`.
3. **Custom Kernel 3 — `raon_rda_wy_prefill.xclbin` (`C=16` WY Vector-Decay):** Targets the `3.27 s` (`22.1%`) `rda_core` bottleneck at `L = 4096`.

---

## 6. Track 3B Milestone 2 Results: Unified `raon_decode_gemv.xclbin`

Built natively via WSL2 `Ubuntu-24.04` (`mlir-aie` + Peano `llvm-aie==22.0.0.2026090201+a36c62b9` + `xclbinutil 2.29.0`) from `kernels/raon_decode_gemv/` into a single unified XRT context bitstream (`274 KB`, staged at `build/bundle/xclbins/raon_decode_gemv.xclbin`). All three decode modes execute inside one hardware context without `~2.7 ms` inter-context switches:
- `mode = 0`: arbitrary-shape `Q4_K` `M = 1` GEMV (`K <= 6144`, `K % 256 == 0`, `N % 32 == 0`).
- `mode = 1`: `Q4_K` Fused SwiGLU (`mlp_gate_up` -> non-LUT vector `getSiluBf16_nonLUT`), chained via DDR Slot 1 directly into `mode = 0` (`mlp_down`) so an entire MLP block runs in **1 XRT dispatch**.
- `mode = 2`: `Q8_NPU` 2-slot `lm_head` (`4736 B × 2` per `32×256` block).
- 64-byte header alignment (`HEADER_BF16 = 32`) ensures `x_data` satisfies AIE2p 512-bit vector load alignment (`addr & ~0x3F`).

### 6.1 Unit Parity, Threshold Tuning & End-to-End Verification (`DECODE 32tok @ctx=512`)
- **Direct Unified Decode Unit Parity (`raon_core_test.exe`):**
  - Plain `Q4_K` GEMV across all 7 projection shapes (`ple_emb_proj`, `rda.qkvgf_a`, `rda.o_proj`, `mla.qkv_a_g`, `mla.q_b`, `mla.o_proj`, `mlp.down`): **`cos = 0.999992–0.999994`**.
  - Fused Chained Decode MLP (`layer0` `1536 -> 6144 -> 1536`, single dispatch): **`cos = 0.99992`** (`0.367 ms` NPU vs `0.373 ms` warm L3 CPU).
  - Unified 2-slot `Q8_NPU` `lm_head` (4 trials): **`cos = 0.999992`**, **`argmax` 100% identical** (`6.91–7.24 ms` NPU vs `8.26–9.68 ms` CPU).
- **`RAON_DECODE_NPU_MIN_MB` Empirical Sweep (`DECODE 32tok @ctx=512`):**
  - `100 MB` (fused MLP + `lm_head` only): `27.10 tok/s` (`1180.72 ms`)
  - `6 MB` (`rda.qkvgf_a` + fused MLP + `lm_head`): `29.54 tok/s` (`1083.15 ms`)
  - **`3 MB` (default, `>= 3 MiB` Q4_K + fused MLP + `lm_head`):** **`30.04 tok/s`** (`1065.10 ms`; `mlp = 302.74 ms` down `2.19x` from `661.87 ms`, `rda_proj = 187.55 ms` down `1.47x` from `274.86 ms`, `mla_proj = 91.36 ms`, `lm = 214.46 ms`)
  - `0 MB` (all aligned `Q4_K`, including `< 3 MiB` `rda.o_proj` & `mla.q_b`): `29.75 tok/s` (`1075.54 ms`)
- **Full Suite (`ALL RAON_CORE C++ TESTS PASSED`, default `3 MB`):**
  - `npu_active=true, lm_head_npu_active=true, decode_gemv_npu_active=true`, prefill `top1 = 171038 == oracle`, `checkpoint()/restore()` bit-exact, **312 consecutive NPU launches** PASS.
  - Short 23-tok greedy decode: **`32.28 tok/s`** (`712.53 ms`, greedy IDs bit-identical to Milestone 1).
  - Prefill benchmarks (`L = 512`: `444.49 tok/s` / `1151.88 ms`; `L = 2048`: `359.39 tok/s` / `5698.56 ms`; `L = 4096`: `279.05 tok/s` / `14678.4 ms`).
- **Live `flm.exe --model-extension build\bundle\extension.json serve raon1-nano:3.1b --ctx-len 8192`:**
  - Startup verified: `[raon1-nano-npu] XRT NPU offload active (mm.xclbin: mm_rtm2_glu.xclbin, decode_gemv: raon_decode_gemv.xclbin)`.
  - `short_ko` (`20 prompt -> 12 tok`): `"한국의 수도는 서울입니다."`, **`decoding_speed_tps = 33.26 tok/s`**.
  - `long_200plus` (`30 prompt -> 256 tok`): coherent Korean technical output, **`decoding_speed_tps = 30.90 tok/s`** (`+48.0%` vs Milestone 1's `20.87 tok/s`).
  - `352-tok` Korean prefill (`32 gen tok`): **`prefill_speed_tps = 430.47 tok/s`**, **`decoding_speed_tps = 31.37 tok/s`**.

### 6.2 Remaining Track 3B Prefill Targets
1. **Custom Kernel 2 — `raon_mla_prefill.xclbin` (`DH_QK=192`, `DH_V=128`):** Completed in Section 7 below.
2. **Custom Kernel 3 — `raon_rda_wy_prefill.xclbin` (`C=16` WY Vector-Decay):** Targets the `rda_core` bottleneck (`2,080.5 ms` / `29.5%` at `L = 4096`).

---

## 7. Track 3B Milestone 3 Results: Native `raon_mla_prefill.xclbin`

Built natively via WSL2 (`mlir-aie` + Peano + `xclbinutil`) from `kernels/raon_mla_prefill/` into `raon_mla_prefill.xclbin` (`262 KB`, staged at `build/bundle/xclbins/raon_mla_prefill.xclbin`). Implements unabsorbed FlashAttention for Raon-1-nano's exact MLA geometry without `DH=256` padding:
- **Geometry:** `n_heads = 32` (`MHA 1:1`), `d_qk = 192` (`128` nope + `64` rope), `d_v = 128`, `lq = 16`, `lk = 16`, `lk_mt = 64` (`4` KV sub-blocks per MemTile pass), `lq_ct = 32`, `lq_mt = 64`, 4 independent CUs (`8` CT tiles/CU, `128` Q tokens/round, `8` head groups/dispatch).
- **Race-Free MemTile & CT Synchronization:** Odd MemTiles maintain separate double buffers and locks for K (`64x192`) and V (`64x128`), streaming strictly ordered `k0 -> v0 -> k1 -> v1` to the 8-BD CT `S2MM ch1` ring (`is_in_ping` and `is_o_ping` remain parity-synchronized via `.data` placement `AIE_PERSIST_ZERO`).
- **Host Packing & Arbitrary Prefix Contexts:** `XrtNpuLinearExecutor::mla_prefill_attention` (threshold `RAON_MLA_NPU_MIN_KV=256`) pre-scales `Q` by FP32 `softmax_scale = 1 / sqrt(192)` with AVX-512 RNE, aligns `L_begin = (ctx_start / 128) * 128` so arbitrary prefix-cached `ctx_start` and unaligned `T` execute identically without kernel branching, uses partial BO syncs, and applies the CPU sigmoid gate on unpack.

### 7.1 Direct Unit Parity & End-to-End Verification (`raon_core_test.exe --bench`)
- **Direct NPU vs CPU Reference MLA Parity (`run_mla_prefill_unit_test`):**
  - `ctx=0, T=128`: **`cos = 0.998968`** (`2.00 ms` NPU vs `10.82 ms` CPU)
  - `ctx=0, T=200`: **`cos = 0.998607`** (`3.41 ms` NPU vs `23.71 ms` CPU)
  - `ctx=37, T=150`: **`cos = 0.996731`** (`2.81 ms` NPU vs `20.88 ms` CPU)
  - `ctx=0, T=512`: **`cos = 0.997336`** (`7.85 ms` NPU vs `165.04 ms` CPU — **21.0x**)
  - `ctx=0, T=1024`: **`cos = 0.995452`** (`15.65 ms` NPU vs `693.97 ms` CPU — **44.3x**)
- **Full-Model End-to-End Parity & Benchmarks (`ALL RAON_CORE C++ TESTS PASSED`):**
  - `L = 512` NPU Unabsorbed MLA vs CPU Absorbed MLA: **`top1 = 626`** exact match, **`cos = 0.999161`**.
  - Prompt prefill (`28 tok`): **`top1 = 171038 == oracle`**, `checkpoint()/restore()` bit-exact, **312 consecutive NPU launches** PASS.
  - **Prefill Throughput (`mm_rtm2_glu` + `raon_decode_gemv` + `raon_mla_prefill`):**

| Metric | Milestone 2 (`CPU mla_attn`) | Milestone 3 (`raon_mla_prefill`) | Speedup | Stage Detail (`mla_attn`) |
|---|---:|---:|---:|---|
| Prefill `L = 512` | `444.49 tok/s` (`1151.88 ms`) | **`568.12 tok/s`** (`901.21 ms`, peak `631.92 tok/s`) | **1.28x** | `mla_attn = 73.38 ms` |
| Prefill `L = 2048` | `359.39 tok/s` (`5698.56 ms`) | **`603.65 tok/s`** (`3392.68 ms`) | **1.68x** | `mla_attn = 1774.7 -> 475.19 ms` (**3.74x**) |
| Prefill `L = 4096` | `279.05 tok/s` (`14678.4 ms`) | **`580.84 tok/s`** (`7051.83 ms`) | **2.08x** | `mla_attn = 6839.2 -> 1397.27 ms` (**4.90x**) |
| Decode `32tok @ctx=512` | `30.04 tok/s` (`1065.10 ms`) | **`31.75 tok/s`** (`1007.96 ms`) | **1.06x** | 23-tok greedy: **`32.44 tok/s`** |

- **Live `flm.exe --model-extension build\bundle\extension.json serve raon1-nano:3.1b --ctx-len 8192`:**
  - Startup banner: `[raon1-nano-npu] XRT NPU offload active (mm.xclbin: mm_rtm2_glu.xclbin, decode_gemv: raon_decode_gemv.xclbin, mla_prefill: raon_mla_prefill.xclbin)`.
  - `short_ko` (`26 prompt -> 23 tok`): `prefill_speed_tps = 177.33 tok/s`, **`decoding_speed_tps = 32.87 tok/s`**.
  - `long_200plus` (`24 prompt -> 256 tok`): `prefill_speed_tps = 210.38 tok/s`, **`decoding_speed_tps = 32.19 tok/s`**.
  - `long_prefill_600` (`633 prompt -> 26 tok`): **`prefill_speed_tps = 547.47 tok/s`** (TTFT `1.156 s`), **`decoding_speed_tps = 32.35 tok/s`**.

---

## 8. Track 3B Milestone 4 Results: AVX-512 Math, 8-Token Blocked GEMM & Zero-`hsum` WY RDA

### 8.1 Architectural Decision & Host CPU Optimization
An architectural feasibility audit of FLM's `gate_delta_net_prefill` (`gdn_chunked.h`, scalar decay with 32-lane hi/lo limbs) confirmed that Raon-1-nano's per-key vector decay (`alpha[128]`, `gate_lower_bound = -5.0`) and `128x128` recurrent state cannot remain co-resident in 64 KB AIE2p CT L1 alongside working chunk buffers without heavy context-switching overhead and missing native BF16 matmul tiling. Instead of compiling a memory-bound custom RDA bitstream, Milestone 4 eliminates the four remaining CPU bottlenecks directly on the Zen 5 AVX-512 host:

1. **Shared Vectorized Math Primitives (`src/core/avx512_math.hpp`):**
   - Header-only AVX-512 helpers (`load_bf16_16_as_f32_v`, `load_i8_16_as_f32_v`, `pack_f32_16_to_bf16_rne_v`, `round_f32_16_bf16_v`, `hsum_f32_v`) plus Cody-Waite degree-6 `exp_f32_avx512`, `sigmoid_f32_avx512`, `silu_f32_avx512`, and `gelu_tanh_f32_avx512`.
2. **Zero-`hsum` Transposed-State WY RDA (`src/core/raon_model.cpp`):**
   - `run_rda_wy_batch` (`kChunk = 16`): Transposes per-head state (`S_T[128][128]`) and `conv1d` weights/history (`qw_t`, `q_hist`, etc.), runs AVX-512 Step A (`conv1d + silu + norm + alpha`), eliminates inner horizontal reductions via vertical-FMA `4x4` ZMM halves in Step C, vectorizes Step F (`o_norm` + `sigmoid_f32_avx512`), and performs vertical-FMA Step G (`S_T` update) before writing back `S` and `conv_base`.
   - `run_rda_core_step` (`M = 1` decode): Vectorized 8-ZMM L2 norm, `exp_f32_avx512` alpha, 8-ZMM `S[v, k]` delta update, and vectorized `o_norm` + sigmoid gate (`rda_core` decode `113.04 -> 65.77 ms`, **1.72x**).
3. **8-Token Register-Blocked Q8/BF16 GEMM (`src/core/cpu_linear_executor.cpp`):**
   - Added 8-token register-blocked (`4`-token and `1`-token remainders) `compute_q8_rowmajor_block` and `compute_bf16_f32_block`, removing inner per-group `hsum_f32` stalls, with 8-token aligned `t_grain` / row-parallel dispatch and direct single-thread execution for `<64` rows and `<16` tokens (`M = 1` decode).
4. **L3-Tiled `mHC`/`PLE` & Vectorized MLA D2H Unpack (`src/core/raon_model.cpp`, `src/core/xrt_linear_executor.cpp`):**
   - Tiled `run_mhc_route_batch` (`kMhcTile = 64`) and `run_ple_gate_batch` (`kPleTile = 128`) for L3 cache residency with vectorized `gelu_tanh_f32_avx512` in PLE Step 3, and vectorized MLA gated unpack (`sigmoid_f32_avx512` + `pack_f32_16_to_bf16_rne_v`) in `execute_mla_prefill_locked`.

### 8.2 Verification & Parity (`ALL RAON_CORE C++ TESTS PASSED`)
- **CPU WY vs Serial RDA Parity (`raon_core_test.exe`, `npu_dispatches = 0`):**
  - Prompt prefill (`28 tok`): **`top1 = 171038 == oracle`** (`590.638 ms`), WY vs Serial **`cos = 0.999553`** (`max_abs_diff = 0.5625`), `checkpoint()`/`restore()` bit-exact PASS, `prefill(N)` vs `prefill(N-1)+forward(1)` `cos = 0.999829`.
  - Long-context parity (`L = 512`): WY vs Serial **`top1 = 626 == 626`**, **`cos = 0.999956`** (`layer_0_rda cos = 1.0`, `layer_23_mla cos = 0.999908`); Unabsorbed vs Absorbed MLA `top1 = 626`, `cos = 0.999374`.
- **Full NPU Suite Parity (`mm_rtm2_glu` + `raon_decode_gemv` + `raon_mla_prefill`):**
  - Prompt prefill (`28 tok`): **`top1 = 171038 == oracle`** (`115.801 ms`, `241.794 tok/s`, `npu_dispatches = 104`), greedy decode (23 tok) **`32.9902 tok/s`**.
  - Full-model `L = 512` NPU MLA vs Absorbed CPU MLA: **`top1 = 626 == 626`**, **`cos = 0.999268`**.
  - Direct NPU vs CPU MLA unit parity (`cos = 0.995452–0.998968`), Q4_K GEMM unit parity (`dispatches = 30`), unified decode GEMV + MLP + `lm_head` parity, `checkpoint()`/`restore()` bit-exact, `prefill(N)` vs `prefill(N-1)+forward(1)` `cos = 0.998276`, and **312 consecutive NPU launches** PASS (`cpu_fb = 0`).

### 8.3 Milestone 3 -> Milestone 4 Performance Comparison & Cumulative Gains

| Metric | Phase 2.5 Baseline | Milestone 3 (`raon_mla_prefill`) | Milestone 4 (AVX-512 + Blocked) | M3 -> M4 Speedup | Cumulative vs P2.5 |
|---|---:|---:|---:|---:|---:|
| Prefill `L = 28` | `104.45 tok/s` (`268.1 ms`) | — | **`271.84 tok/s`** (`103.00 ms`) | — | **2.60x** |
| Prefill `L = 128` | — | — | **`591.29 tok/s`** (`216.48 ms`) | — | — |
| Prefill `L = 512` | `278.12 tok/s` (`1840.9 ms`) | `568.12 tok/s` (`901.21 ms`) | **`836.29 tok/s`** (`612.23 ms`) | **1.47x** | **3.01x** |
| Prefill `L = 2048` | — | `603.65 tok/s` (`3392.68 ms`) | **`797.16 tok/s`** (`2569.14 ms`) | **1.32x** | — |
| Prefill `L = 4096` | `133.61 tok/s` (`30655.4 ms`) | `580.84 tok/s` (`7051.83 ms`) | **`735.99 tok/s`** (`5565.32 ms`) | **1.27x** | **5.51x** |
| Decode `32tok @ctx=512` | `23.57 tok/s` | `31.75 tok/s` (`1007.96 ms`) | **`31.81 tok/s`** (`1005.91 ms`, 23-tok **`32.99 tok/s`**) | **1.00x** | **1.35x** |

- **Per-Stage Breakdown Changes (Milestone 3 -> Milestone 4):**
  - `L = 512`: `rda_core` `320.88 -> 139.92 ms` (**2.29x**), `ple` `197.51 -> 117.63 ms` (**1.68x**), `mhc` `110.86 -> 98.49 ms`, `mla_attn` `73.38 -> 54.41 ms`.
  - `L = 2048`: `rda_core` `1085.98 -> 572.78 ms` (**1.90x**), `ple` `692.21 -> 471.33 ms` (**1.47x**), `mhc` `420.61 -> 391.60 ms`, `mla_attn` `475.19 -> 411.81 ms`.
  - `L = 4096`: `rda_core` `2080.50 -> 1146.81 ms` (**1.81x**), `ple` `1329.93 -> 933.43 ms` (**1.42x**), `mhc` `830.88 -> 776.65 ms`, `mla_attn` `1397.27 -> 1284.84 ms`.
  - `DECODE 32tok @ctx=512`: `rda_core` `113.04 -> 65.77 ms` (**1.72x**).

### 8.4 Live `flm.exe` HTTP Server Verification (`--ctx-len 8192`)
- **Command:** `flm.exe --model-extension build\bundle\extension.json serve raon1-nano:3.1b --port 52629 --ctx-len 8192`
- **Startup Banner:** `[raon1-nano-npu] XRT NPU offload active (mm.xclbin: mm_rtm2_glu.xclbin, decode_gemv: raon_decode_gemv.xclbin, mla_prefill: raon_mla_prefill.xclbin)` (loaded in `1.10 s`).
- **`short_ko` (`20 prompt -> 12 tok`, wall `0.513 s`):** `prefill_speed_tps = 143.58 tok/s` (`prefill_duration_ttft = 0.139 s`), **`decoding_speed_tps = 35.30 tok/s`**, coherent answer (`'한국의 수도는 서울입니다.'`).
- **`long_200plus` (`33 prompt -> 256 tok`, wall `8.056 s`):** `prefill_speed_tps = 295.09 tok/s` (`prefill_duration_ttft = 0.112 s`), **`decoding_speed_tps = 32.68 tok/s`**.
- **`long_prefill_600` (`735 prompt -> 60 tok`, wall `2.969 s`):** **`prefill_speed_tps = 750.31 tok/s`** (`prefill_duration_ttft = 0.980 s` vs Milestone 3's `547.47 tok/s`), **`decoding_speed_tps = 30.53 tok/s`**, coherent single-line Korean summary.


