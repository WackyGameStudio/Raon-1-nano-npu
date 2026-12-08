# Raon-1-nano-npu

[![Release](https://img.shields.io/badge/release-v0.4.0-blue.svg)](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.4.0)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Raon--1--nano--NPU2-yellow.svg)](https://huggingface.co/WackyGameStudio/Raon-1-nano-NPU2)
[![Base Model](https://img.shields.io/badge/Base%20Model-KRAFTON%2FRaon--1--nano-green.svg)](https://huggingface.co/KRAFTON/Raon-1-nano)
[![Target](https://img.shields.io/badge/NPU-AMD%20XDNA%202%20(npu2)-red.svg)](#-하드웨어-호환성-매트릭스)
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg)](LICENSE)

`KRAFTON/Raon-1-nano` (`3.1B`) 모델을 AMD Ryzen AI **XDNA 2 (`npu2` / `aie2p`) NPU** 및 **FastFlowLM (`flm.exe v1.0.14+`)** 환경에서 네이티브로 가속 실행하기 위한 **v0.4.0 하이브리드 추론 엔진**입니다.

> **v0.4.0 핵심 요약 (`M9`–`M11`):** **단일 컨텍스트 제어 패킷 스위칭(`raon_prefill.switches`)** + **`xrt::runlist` 프리필 MLP 융합** + **8-Head/`M=2` NPU MLA(`v2.1`)** + **Split-KV 더블 버퍼링** + **`96K` MTP Shortlist** + **Zen 5 `AVX512_BF16`/`VNNI`** + **Zero-Cost Prompt-Lookup** + **`--ple-quant q4_0` (`-27.9%` 용량)** 을 결합해 프리필 · 장문 디코드 · CPU 점유율을 대폭 개선했습니다.
> - **Prefill (`Default` / `GameMode`):** `L = 512` **`1,157.7` / `928.3 tok/s`** · `L = 2048` **`1,117.1` / `925.4 tok/s`** · `L = 4096` **`1,073.3` / `937.7 tok/s`** · `L = 8192` **`972.3 tok/s`** · `L = 16384` **`804.0 tok/s`** *(동일 PC Radeon 860M Vulkan 대비 `L=4096` **`+58.4%`**)*
> - **오프라인 Decode (`raon_core_test.exe`):** `Default` `64-tok` **`45.48 tok/s`**, `@ctx=512` **`52.20 tok/s`**, `@ctx=2048` **`52.49~53.08 tok/s`** · `GameMode` `64-tok` **`42.78 tok/s`**, `@ctx=2048` **`48.82~49.14 tok/s`** (`cpu_fb=0`)
> - **4-Way 라이브 서버 E2E (`flm.exe serve` vs `llama-server`):** `NPU Default` `short_ko` **`91 ms TTFT` (`52.5~64.5 tok/s`)** · `gen256` **`5.63 s` (`46.9 tok/s`)** · `ctx3k (3,244 tok)` **Cold TTFT `3.14 s`** *(CPU `47.0 s` 대비 `15.0×`, Radeon 860M `4.28 s` 대비 `1.36×`)* · Prefix 캐시 적중 **`0.65 s`** · **평균 CPU 코어 점유 `1.03`코어** *(CPU-only `7.63`코어 · 860M `6.07`코어)*
> - **모델 경량화 (`M11C-1`) & 이식성:** `--ple-quant q4_0` 선택 시 `model.q4nx` **`3,215 MB → 2,317 MB` (`-898 MB / -27.9%`)**, CUDA `CLIcK-100` **`53.00%`** (`BF16`/`Q8_0` `51.00%`), `FLM_USE_HRX` 듀얼 런타임 추상화 탑재

---

## v0.4.0 주요 변경점 (`M9`–`M11`)

세부 설계·프로파일링 근거는 [14-v4-npu-optimization-roadmap.md](docs/14-v4-npu-optimization-roadmap.md), 4-Way 백엔드 비교는 [15-v0.4.0-cpu-igpu-npu-benchmark.md](docs/15-v0.4.0-cpu-igpu-npu-benchmark.md), 기존 `v0.3.0` (`M6`–`M8`) 내역은 [06-v3-optimization-plan.md](docs/06-v3-optimization-plan.md)에 정리되어 있습니다.

1. **`M9` — Zen 5 ISA(`AVX512_BF16`/`VNNI`) · `96K` 3-Band MTP Shortlist:**
   - 호스트 CPU 코어를 `AVX512_BF16`(`vdpbf16ps`)·`VNNI`·`VBMI`로 벡터화해 PLE·`mHC`·Absorbed MLA 지연을 단축했습니다.
   - Super-BPE 어휘(`259,840`) 구조에 맞춘 **`98,304` 3-Band MTP Shortlist** + 프롬프트 고유 토큰 **CPU Context Overlay**로 MTP 드래프트 지연을 **`-36% ~ -51%`** 절감했습니다(최종 출력 무손실).
2. **`M10` — `raon_decode_gemv v2.1` 8-Head/`M=2` MLA & Split-KV 더블 버퍼링:**
   - `raon_decode_gemv.xclbin`에서 레거시 `Q8_NPU`를 지연 로드로 분리해 확보한 L1 SRAM으로 **`mode 3` 8-Head + `M=2` 단일 디스패치 + `log2` 온라인 Softmax 고속 경로**를 구현, 단위 MLA 커널을 최대 **`3.3×`**(`kv=64K 26.18 → 7.90 ms`) 가속하고 기본 전환 임계값을 **`1024`**로 통합했습니다.
   - CPU↔NPU 비동기 중첩 및 **Split-KV 2-슬롯 더블 버퍼링**으로 `64K/256K` 장문 MLA를 `~1.35×` 단축했습니다.
3. **`M11` — 제어 패킷 스위칭 · Prompt-Lookup · `4-bit PLE` · `xrt::runlist` Fused MLP · `HRX`:**
   - **`aie2p-launchlib` 단일 컨텍스트 스위칭 (`M11A`):** `mm_rtm2_glu` 단일 `hw_context` 위에서 **`raon_prefill.switches`** 제어 패킷으로 `mm <-> mla_prefill`을 `~160 µs` 만에 전환해 별도 MLA 컨텍스트를 제거했습니다(로드 `-39% ~ -44%`, 선택적 Split-ELF 디코드 지원).
   - **Zero-Cost Prompt-Lookup (`M11B`):** `n=4, k=1` n-gram 매칭으로 반복 문맥에서 MTP `lm_head`를 무손실 우회합니다. *(참고: `k>1` 재귀 MTP와 32타일 V-분할 RDA는 실증 Gate 미달로 보류)*
   - **`--ple-quant q4_0` (`M11C-1`) & `xrt::runlist` 프리필 융합 MLP (`M11C-3`):** Group-32 `Q4_0` PLE 옵션으로 모델 크기를 `2,317.25 MB`(`-27.9%`)로 줄이고, 프리필 `mlp_gate_up(SwiGLU) → mlp_down`을 단일 `runlist`로 온디바이스 연쇄 실행해 중간 `144 MB` 왕복을 제거(`mlp -14~16%`), `FLM_USE_HRX` 추상화를 추가했습니다.

> **v0.3.0에서 업그레이드:** 기존 `Q8_0 PLE` (`model.q4nx`, `3.22 GB`) 모델과 완전 호환되며, [v0.4.0 릴리즈 ZIP](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.4.0)(`raon_prefill.switches` 포함)을 적용하면 즉시 `v0.4.0` 가속이 활성화됩니다. 용량 절감이 필요할 경우 `--ple-quant q4_0` 체크포인트(`2.32 GB`)를 선택 사용할 수 있습니다.

---

## 프로젝트 개요: 왜 전용 포팅이 필요한가?

`KRAFTON/Raon-1-nano`는 총 `3.13B` 파라미터 중 `1.60B`가 룩업 전용 **Per-Layer Embeddings(PLE)**이고 실제 토큰당 행렬 연산에 참여하는 활성 가중치는 **`1.53B`**(코어 `1.13B` + 공유 `lm_head` `0.40B`)로 온디바이스 NPU 추론에 유리합니다.

다만 표준 Transformer가 아닌 비표준 하이브리드 구조를 사용하므로 범용 변환기만으로는 실행할 수 없어 전용 C++20 엔진과 커스텀 NPU 커널을 구현했습니다.

- **Raon Delta Attention (RDA, 18층):** 16헤드(`d=128`), 랭크-128 채널별 벡터 감쇠(`f_a_proj → f_b_proj`, `gate_lower_bound=-5.0`), 인과 합성곱(`ShortConv`, kernel=4), `[16, 128, 128]` 순환 상태 (`O(1)` 메모리).
- **NoPE Gated MLA (6층):** 32헤드, `192`차원 내적(`128` nope + `64` rope, `mla_use_nope=true`), `6.75 KiB/토큰` 잠재 KV 캐시(`512 + 64` BF16), 시그모이드 출력 게이트.
- **Raon-mHC (전 층 48사이트):** 4-스트림 잔차 하이퍼커넥션, 헬메르트 기저(Helmert basis) 기반 FP32 라우팅·혼합.
- **Per-Layer Embeddings (PLE, 24층):** `[259840, 24×256]` `read-only mmap` 룩업 테이블(`Q8_0` 기본 또는 `--ple-quant q4_0` 경량화)과 `gelu_tanh` 게이팅.
- **Native Multi-Token Prediction (`Raon1NanoMTP`, Layer 24):** `54.8M` 파라미터(`36.61 MB` Q4NX) 1층 헤드를 통합 `model.q4nx`에 패킹해 `k=1` 투기 디코딩 + `Prompt-Lookup(n=4)`을 엔진 내부에서 투명하게 수행.

채팅 및 도구 호출(`<think>...</think>`) 템플릿은 FastFlowLM에 이미 내장된 **`qwen_xml`** 포맷과 호환되므로 `flm.exe` 코어 수정 없이 `--model-extension` 플러그인만으로 통합됩니다.

---

## 하이브리드 실행 아키텍처 (NPU + CPU 분업)

각 연산의 연산 강도(Arithmetic Intensity)와 AIE2p 64 KB 로컬 메모리 제약에 맞춰 **XDNA 2 NPU**와 **Zen 5 AVX-512 CPU**가 역할을 나눕니다.

```text
입력 토큰 ──▶ PLE(mmap Q8/Q4) + mHC(Zen 5 AVX-512 인라인 / L3타일)
                   │
      ┌────────────┴────────────┐
      ▼                         ▼
[Prefill (M >= 16)]       [Decode (M = 1 / M = 2 MTP)]
 • Q4_K 대형 GEMM /        • M=1/M=2 Q4_K GEMV + 체인 SwiGLU MLP
   runlist Fused MLP         + 96K Shortlist Q4_K lm_head + PL(n=4)
 • Unabsorbed Split-KV MLA • Absorbed MLA (AVX-512 / v2.1 mode 3 NPU)
   ▶ 단일 mm_ctx +            ▶ raon_decode_gemv.xclbin (v2.1 단일 컨텍스트)
     raon_prefill.switches   • RDA Step + Ping-Pong MTP 검증 (AVX-512)
 • RDA Core (Zero-hsum 전치 WY, Zen 5 AVX512_BF16)
```

| 실행 계층 | 담당 커널 / 소스 | 수행 연산 및 핵심 설계 |
|---|---|---|
| **NPU Prefill 단일 컨텍스트 + 스위처** | `mm_rtm2_glu.xclbin` + `raon_mla_prefill.xclbin` + `raon_prefill.switches` ([kernels/raon_switches](kernels/raon_switches/), [raon_npu_switch.hpp](src/core/raon_npu_switch.hpp)) | `xrt::runlist` Fused SwiGLU MLP(`gate_up→down` 온디바이스 연쇄) + `aie2p-launchlib` 제어 패킷(`~160 µs`) 전환 + 2-슬롯 Split-KV 더블 버퍼링 (`256K`) |
| **NPU Decode 통합 (`v2.1`)** | `raon_decode_gemv.xclbin` ([kernels/raon_decode_gemv](kernels/raon_decode_gemv/)) | 단일 `hw_context` 내 `mode 0`/`4`(`M=1`/`M=2 Q4_K` GEMV) · `mode 1`/`5`(`M=1`/`M=2` 체인 MLP) · **`mode 3` v2.1**(8-Head + `M=2` 단일 디스패치 + `log2` NPU MLA, `min_kv=1024`) |
| **MTP Shortlist / Prompt-Lookup** | [raon_model.cpp](src/core/raon_model.cpp), [xrt_linear_executor.cpp](src/core/xrt_linear_executor.cpp) | `98,304` 3-Band Super-BPE Shortlist + CPU Context Overlay + Zero-Cost `Prompt-Lookup (n=4, k=1)` + `FLM_USE_HRX` 런타임 추상화 |
| **Prefix Tree 캐시 / 게임 스케줄러** | [prefix_cache.hpp](src/core/prefix_cache.hpp), [prefix_cache.cpp](src/core/prefix_cache.cpp), [thread_pool.hpp](src/core/thread_pool.hpp) | `flm.exe` 무수정 내부 Prefix Tree 캐시(LCP + `zero_copy_mla` + LRU), Zen 5c E-코어 격리 (`RAON_GAME_MODE=1`) |
| **CPU Zen 5 AVX-512 호스트** | [avx512_math.hpp](src/core/avx512_math.hpp), [cpu_linear_executor.cpp](src/core/cpu_linear_executor.cpp) | 상태 전치(`S_T`) Zero-`hsum` WY RDA(`C=16`), `AVX512_BF16`(`vdpbf16ps`)/`VNNI` 가속, `Q8_0`/`Q4_0` PLE 언팩, `W_UK`/`W_UV` NPU 공유, Ping-Pong RDA 스냅샷 |

> **왜 RDA 코어는 CPU Zen 5 AVX-512에 남겼는가?** (`M11C-2` Gate 검증)
> Raon RDA는 키별 벡터 감쇠(`alpha[128]`)와 `[128, 128]` FP32 순환 상태(`32 KiB/타일` in V-split)를 유지해야 해 AIE2P `64 KiB` L1 SRAM을 초과하고 FP32 벡터 MAC 부재로 에뮬레이션 비용이 큽니다. 반면 Zen 5 `AVX-512` `run_rda_batch`는 이미 `L=512` `113 ms` · `L=4096` `851 ms`를 달성해 NPU 이전 시 오히려 역전 위험이 확인되어 보류했습니다.

---

## 성능 벤치마크 및 정확도 검증

테스트 환경: **AMD Ryzen AI 7 350** (XDNA 2 `npu2`, 8코어/16스레드 Zen 5, **Radeon 860M iGPU**, 64 GB RAM, Windows 11, FastFlowLM `v1.0.14`, `refs/llama.cpp-raon` `b662635` + Vulkan `1.4.359`)

### 1. 4-Way 백엔드 종합 비교 (`CPU-only` vs `iGPU Radeon 860M` vs `NPU v0.4.0 Default` vs `GameMode`)

동일 노트북에서 **오프라인(`llama-bench` / `raon_core_test.exe`)** 및 **라이브 OpenAI 서버(`llama-server` / `flm.exe serve`, [`bench_4way_backends.py`](scripts/bench_4way_backends.py))** 를 실측 비교했습니다([상세 보고서](docs/15-v0.4.0-cpu-igpu-npu-benchmark.md)).

#### (A) 오프라인 Prefill · Decode · 메모리 크기 비교

| 워크로드 / 지표 | `CPU-only` (`llama.cpp -t 8`) | `CPU-only` (`Raon AVX-512`) | `iGPU Radeon 860M` (`Vulkan1`) | **`NPU v0.4.0 Default`** (`Q8` / `Q4 PLE`) | **`NPU v0.4.0 GameMode`** (`Q8` / `Q4 PLE`) |
|---|---:|---:|---:|---:|---:|
| **모델 크기 (`GGUF Q4_K_M` vs `Q4NX`)** | `2,125.4 MB` (`1.97 GiB`) | `3,215.3 MB` (`2.99 GiB`) | `2,125.4 MB` (`1.97 GiB`) | `3,215.3` / **`2,317.3 MB`** | `3,215.3` / **`2,317.3 MB`** |
| **Prefill `L = 28` / `L = 128`** | `163.0` / `202.1 tok/s` | `95.2` / `105.5 tok/s` | `291.4` / `772.3 tok/s` | **`336.9`** / **`772.8 tok/s`** | `300.4` / `610.0 tok/s` |
| **Prefill `L = 512`** | `124.4 tok/s` | `105.4 tok/s` | `884.1 tok/s` | **`1,157.7`** / `1,108.8 tok/s` | `928.3` / `908.6 tok/s` |
| **Prefill `L = 2048`** | `82.7 tok/s` | `101.8 tok/s` | `799.3 tok/s` | **`1,117.1`** / `1,033.4 tok/s` | `925.4` / `948.8 tok/s` |
| **Prefill `L = 4096`** | `55.6 tok/s` | `93.4 tok/s` | `677.5 tok/s` | **`1,073.3`** / `1,007.9 tok/s` | `937.7` / `897.0 tok/s` |
| **Prefill `L = 8192` / `L = 16384`** | — | — | — | **`972.3`** / **`804.0 tok/s`** | `873.3` / `738.0 tok/s` |
| **Decode `64-tok` (`MTP=OFF` / `ON`)** | `30.7` / — | `27.5` / `30.7 tok/s` | **`43.6`** / *(아래 라이브 참조)* | `38.2` / **`45.5 tok/s`** | `34.6` / **`42.8 tok/s`** |
| **Decode `@ctx=512` / `@ctx=2048`** | `28.3` / `23.4` *(OFF)* | `28.9` / `35.5` *(ON)* | `42.9` / `38.8` *(OFF)* | **`52.2`** / **`53.1 tok/s`** *(ON)* | `46.2` / `49.1 tok/s` *(ON)* |

#### (B) 라이브 OpenAI 서버 E2E 비교 (`llama-server` vs `flm.exe serve`, 동일 4종 프롬프트)

| 라이브 워크로드 / 시스템 부하 | `CPU-only` (`llama-server`) | `iGPU 860M` (`MTP=OFF`) | `iGPU 860M` (`draft-mtp`) | `NPU v0.4.0` (`MTP=OFF`) | **`NPU v0.4.0 Default`** (`MTP=ON`) | **`NPU v0.4.0 GameMode`** (`E-core+MTP`) |
|---|---:|---:|---:|---:|---:|---:|
| **`short_ko` (`p=30`) TTFT / Decode** | `233 ms` / `29.9 tok/s` | `166 ms` / `41.4 tok/s` | `181 ms` / `42.7 tok/s` | `94 ms` / `42.1` | **`91 ms` / `52.5~64.5 tok/s`** | `113 ms` / `49.2~61.5 tok/s` |
| **`gen256_ko` (`c=256`) Wall / Decode** | `9.74 s` / `27.3 tok/s` | `6.38 s` / `41.0 tok/s` | `9.83 s` / `26.4 tok/s` | `6.85 s` / `39.4` | **`5.63 s` / `46.2~46.9 tok/s`** | `5.96 s` / `43.9~45.2 tok/s` |
| **`ctx3k_ko` (`p=3244`) Cold TTFT / Wall** | `47.02 s` / `48.35 s` | `4.28 s` / `5.05 s` | `5.80 s` / `6.53 s` | **`3.10 s`** / `4.03 s` | **`3.14 s` / `3.81 s`** *(캐시 `0.65 s`)* | `3.46 s` / `4.14 s` *(캐시 `0.69 s`)* |
| **`ctx3k_ko` Decode (SSE / Server)** | `21.8` / `21.8 tok/s` | `37.7` / `38.4 tok/s` | `41.2` / `41.3 tok/s` | `31.1` / `35.2` | **`43.6` / `50.9 tok/s`** | `42.5` / `49.6 tok/s` |
| **`tool_call` Wall / Server Decode** | `2.95 s` / `24.5 tok/s` | **`1.33 s`** / `40.0 tok/s` | `1.64 s` / `30.6 tok/s` | `2.17 s` / `40.2` | `1.96 s` / **`56.4 tok/s`** | `2.02 s` / **`53.2 tok/s`** |
| **누적 CPU 시간 / 평균 코어 점유** | `471.1 s` (**`7.63`코어**) | `131.3 s` (**`6.07`코어**) | `98.3 s` (`5.32`코어) | `24.9 s` (`1.06`코어) | **`20.7 s` (`1.03`코어)** | **`23.9 s` (`1.13`코어, E-코어)** |
| **GPU (3D/Compute) 점유 여부** | `0%` | 높음 (iGPU 풀로드) | 높음 (iGPU 풀로드) | **`0%` (NPU 전용)** | **`0%` (NPU 전용)** | **`0%` (게임 GPU 무간섭)** |

### 2. 세대별 성능 진화 (`v0.2.2` → `v0.3.0` → **`v0.4.0`**)

| 워크로드 / 지표 | `v0.2.2 (Q8_NPU)` | `v0.3.0 (M6~M8)` | **`v0.4.0 (M9~M11)`** | `v0.3.0 → v0.4.0` 향상 |
|---|---:|---:|---:|---|
| **Prefill `L = 512` / `L = 2048` (`Default`)** | `~680` / — | `884.89` / `797.16 tok/s` | **`1,157.70` / `1,117.06 tok/s`** | **`+30.8%` / `+40.1%`** |
| **Prefill `L = 4096` / `L = 8192` (`Default`)** | — | `763.01` / `734.20 tok/s` | **`1,073.33` / `972.31 tok/s`** | **`+40.7%` / `+32.4%`** |
| **Prefill `L = 16384` (`Default` / `GameMode`)** | — | `655.19` / — `tok/s` | **`804.02` / `737.97 tok/s`** | **`+22.7%`** |
| **Prefill `L = 512 / 2048 / 4096` (`GameMode`)** | — | — | **`928.33 / 925.36 / 937.72 tok/s`** | 전 구간 `cpu_fb=0` · `~930+ tok/s` |
| **C++ Decode `@ctx=512` / `@2048` (`Default`)** | `32.56` / — | `52.10` / `45.91 tok/s` | **`52.20` / `53.08 tok/s`** | `@2048` **`+15.6%`** (`v2.1` MLA) |
| **C++ Decode `@ctx=512` / `@2048` (`GameMode`)** | `29.1` / — | `48.67` / `39.46 tok/s` | **`46.21` / `49.14 tok/s`** | `@2048` **`+24.5%`** (`cpu_fb=0`) |
| **Split-KV MLA `64K` / `256K` (`T=128`)** | — | `135.3` / `555.1 ms` | **`103.99` / `392.35 ms`** | **`1.30× ~ 1.41×`** (`-23% ~ -29%`) |
| **라이브 `flm.exe` `Default` `short` / `256-tok` / `3K`** | `35.3` / `32.7` / — | `42.98` / `42.55` / `38.26 tok/s` | **`52.5~64.5`** / **`46.9`** / **`43.6~50.9 tok/s`** | **`+10% ~ +22%`** (SSE/Server) |
| **라이브 `flm.exe` `GameMode` `short` / `256-tok` / `3K`** | `32.7` / — / `21.8 (4K)` | `40.23` / `40.87` / `33.74 tok/s` | **`49.2~61.5`** / **`45.2`** / **`42.5~49.6 tok/s`** | **`+11% ~ +26%`** |
| **모델 로드 시간 (`Default`) / 모델 용량** | — / `3,372 MB` | `~871 ms` / `3,215 MB` | **`527 ms`** / `3,215` or **`2,317 MB`** (`Q4 PLE`) | **로드 `-39%` · 용량 최대 `-27.9%`** |

### 3. 공개 벤치마크 & 양자화 품질 검증

| 벤치마크 | `N` | 측정 대상 / 조건 | 정확도 (`Accuracy`) | 비고 |
|---|---:|---|---|---|
| **`CLIcK (ko)`** | `100` | `v0.3.0 GameMode` (`Q8_0 PLE`, 2턴 포함) | **`62.00%`** (`Turn-1 44.00%`) | 공식 BF16 `65.2%` (`-3.20 pp`), `26.52 tok/s` (`v0.2.2` 대비 `+45.7%`) |
| **`IFBench (en)`** | `300` | `v0.3.0 GameMode` (`Q8_0 PLE`) | **`63.00%`** (`Loose 66.00%`) | **1턴 완결 `199/300 = 76.38%`** (공식 BF16 `75.9%` 동등), `27.91 tok/s` |
| **`CLIcK-100` `PLE` A/B** (`M11C-1`) | `100` | CUDA BF16 기준 vs `Q8_0 PLE` vs **`Q4_0 PLE`** | `51.00%` / `51.00%` / **`53.00%`** | `Q4_0 PLE`: 테이블 `cos=0.9953`, 로그잇 `cos=0.9990`, 모델 **`2,317.25 MB`** |

### 4. 수치 정합성 및 안정성 (`ALL RAON_CORE C++ TESTS PASSED`)
- **Python BF16 오라클 일치:** `L = 28` (`top1 = 171038 == oracle`), `L = 512` (`top1 = 626 == 626`) 100% 일치
- **`v0.4.0` 전 기능 패리티:** `96K` MTP Shortlist + Context Overlay 일치(`draft=1826`), `M7C 64-tok` MTP ON/OFF **`64/64` 완전 일치** (`Q8_0 PLE` & `Q4_0 PLE`), `M11B Prompt-Lookup (n=4)` `32/32` 일치, `Split-KV` (`0/4K/64K/256K`) 4/4 `cos >= 0.9996`, Full-model NPU vs Absorbed MLA `cos = 0.99926` (`Q4_0 PLE` `0.99928`)
- **스위칭 · 캐시 · 장기 안정성:** `M11A` 제어 패킷 교대 실행 **`1,024 + 1,024`회**(`Default`·`GameMode`) 무오류 통과, `checkpoint()`/`restore()` 10회 비트 일치, `262,144` 컨텍스트(`1.69 GiB` KV) 할당 및 `318회` 연속 NPU 디스패치 타임아웃 **0건**

---

## 하드웨어 호환성 매트릭스

| 구분 | 프로세서 / 라인업 | 지원 여부 | 비고 |
| :--- | :--- | :---: | :--- |
| **AMD XDNA 2 (`npu2`)** | **Ryzen AI 300 시리즈** (AI 5 340, AI 7 350, AI 9 365, HX 370/375 등) | **지원** | 4×8 (32 연산 타일) XDNA 2 기준 검증 완료 |
| **AMD XDNA 2 (`npu2`)** | **Ryzen AI Max / Max+ 300 시리즈** (Strix Halo) | **지원** | 고대역폭 통합 메모리로 디코드 성능 유리 |
| **AMD XDNA 2 (`npu2`)** | **Ryzen AI 400 시리즈**, **Z2 Extreme** | **지원** | FastFlowLM 공식 XDNA 2 호환 대상 |
| **AMD XDNA 1 (`npu1`)** | Ryzen 7040 / 8040 / 200 시리즈 | **미지원** | 5×4 타일 구조·명령어 차이로 미지원 |

> **시스템 RAM 권장 사항:** PLE 테이블 `read-only mmap` 덕분에 16 GB RAM에서도 단문~중문 실행은 가능하지만, `32K` 이상 장문 컨텍스트 운용에는 32 GB 이상(64 GB 권장)을 권장합니다.

---

## 빠른 시작 (빌드 및 실행 가이드)

### 0. 사전 빌드 릴리즈로 바로 실행 (컴파일 · 가중치 변환 불필요)
Windows 11 + **AMD Ryzen AI XDNA 2 (`npu2`)** + **FastFlowLM `v1.0.14+`** 환경이면 소스 빌드나 가중치 변환 없이 바로 실행할 수 있습니다.

1. [GitHub Releases (`v0.4.0`)](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.4.0)에서 **`raon1-nano-npu-v0.4.0-win-x64-npu2.zip`** 다운로드 후 압축 해제
2. 압축 해제한 폴더에서 양자화 모델 다운로드 및 실행 (기본 **`Q8_0 PLE` (`2.99 GiB`)**: [Raon-1-nano-NPU2](https://huggingface.co/WackyGameStudio/Raon-1-nano-NPU2) / 경량 **`Q4_0 PLE` (`2.16 GiB`, `-27.9%`)**: [Raon-1-nano-NPU2-Q4PLE](https://huggingface.co/WackyGameStudio/Raon-1-nano-NPU2-Q4PLE)):
   ```powershell
   # 1-A) 기본 Q8_0 PLE 체크포인트 다운로드 (약 2.99 GiB, v0.3.0 / v0.4.0 공용)
   flm.exe --model-extension .\extension.json pull raon1-nano:3.1b

   # 1-B) 또는 경량 Q4_0 PLE 체크포인트 다운로드 (약 2.16 GiB, v0.4.0+ 전용)
   flm.exe --model-extension .\extension.json pull raon1-nano:3.1b-q4ple

   # 2) OpenAI 호환 서버 실행 (-GameMode: 게임 병행 E-코어 격리 모드)
   .\run_server.ps1 -GameMode -CtxLen 65536
   # Q4_0 PLE 모델 사용 시: .\run_server.ps1 -GameMode -ModelTag raon1-nano:3.1b-q4ple -CtxLen 65536
   ```

### 1. 소스 빌드 사전 준비
- **OS / 런타임:** Windows 11, AMD XDNA 2 NPU 드라이버, **FastFlowLM `v1.0.14+`** (`flm.exe`)
- **빌드 도구:** Visual Studio Build Tools (MSVC, `/arch:AVX512`), `cmake >= 3.22`, `ninja`, Rust 툴체인(`tokenizers-cpp` 빌드용)
- **참조 의존성 (`refs/`, git 미포함):**
  - `refs/FastFlowLM` (`ROCm/FastFlowLM` 체크아웃)
  - `refs/xrt_win_deps` (XRT 헤더 및 `xrt_coreutil.lib`)
- **(선택) 커스텀 `.xclbin` 빌드 환경:** WSL2 `Ubuntu-24.04` + `mlir-aie` (`amd/IRON`) + Peano (`llvm-aie`)

### 2. 모델 양자화 및 정합성 검증 (또는 HuggingFace `flm pull`)
원본 HuggingFace 모델을 `Q4NX` 포맷으로 변환합니다.

> **HuggingFace 원격 `flm pull` 배포:** 변환된 `Raon-1-nano-NPU2` 가중치를 본인 HuggingFace 저장소에 올리고 `catalog.json`의 `url`/`file_url`을 연결하면 사용자 PC에서 `flm --model-extension .\extension.json pull raon1-nano:3.1b`만으로 자동 다운로드됩니다.
> ```powershell
> # Write 권한 HuggingFace 토큰으로 로그인 후 업로드 + catalog.json 자동 갱신
> python scripts\publish_hf_model.py --repo-id <HF_ORG>/Raon-1-nano-NPU2 --update-catalog
> ```

```powershell
# 1) Q4NX 변환 (기본: Q8_0 PLE 3.22 GB / 경량 옵션: --ple-quant q4_0 2.32 GB)
python scripts\convert_q4nx.py --model-dir models\Raon-1-nano --out-dir artifacts\Raon-1-nano-NPU2 --include-mtp
# 선택 경량화 (-27.9% 용량):
python scripts\convert_q4nx.py --model-dir models\Raon-1-nano --out-dir artifacts\Raon-1-nano-NPU2-pleq4 --include-mtp --ple-quant q4_0

# 2) 양자화 무결성 및 토크나이저 검증
python scripts\verify_q4nx.py --model-dir models\Raon-1-nano --q4nx artifacts\Raon-1-nano-NPU2\model.q4nx
python scripts\verify_tokenizer.py --model-dir artifacts\Raon-1-nano-NPU2
```

### 3. (선택) 커스텀 `.xclbin` & 제어 패킷 스위처 빌드 (WSL2)
커스텀 커널과 `raon_prefill.switches`를 직접 빌드해 `build/bundle/xclbins/`에 배치하면 최고 성능이 활성화됩니다. (미배치 시에도 FLM 내장 `mm_rtm2_glu.xclbin` + CPU AVX-512로 정상 실행됩니다.)

```bash
# WSL2 Ubuntu-24.04 환경 (mlir-aie / Peano / xclbinutil / aie2p-launchlib 활성화 상태)
make -C kernels/raon_decode_gemv bitstream
make -C kernels/raon_mla_prefill bitstream
bash kernels/raon_switches/build_switches.sh
# 생성된 .xclbin / .switches 파일을 build/bundle/xclbins/ 아래에 복사
```

### 4. C++ 엔진 및 FLM 플러그인 빌드 (Windows x64 Native Tools 프롬프트)

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

빌드가 완료되면 `build\raon_core_test.exe`와 `build\bundle\`(`raon_model_extension.dll`, `extension.json`, `catalog.json`)가 생성됩니다.

### 5. 단위 테스트 및 벤치마크 실행

```powershell
# 오라클 덤프 생성 (최초 1회)
python scripts\dump_oracle.py --model-dir models\Raon-1-nano --out-dir artifacts\oracle

# 전체 NPU 정합성 테스트 + 속도 벤치마크
.\build\raon_core_test.exe artifacts\Raon-1-nano-NPU2 artifacts\oracle\summary_bf16.json artifacts\oracle\cpp_out ^
  --npu "<FLM_INSTALL_DIR>\xclbins\D3-Edge-NPU2\mm_rtm2_glu.xclbin" ^
  --decode-gemv build\bundle\xclbins\raon_decode_gemv.xclbin ^
  --mla-prefill build\bundle\xclbins\raon_mla_prefill.xclbin ^
  --bench
```

### 6. 라이브 OpenAI 호환 서버 실행 (`flm.exe`)

```powershell
$env:FLM_MODEL_PATH = (Resolve-Path "artifacts\flm_home").Path
# 선택: 게임 병행 실행 모드(Zen 5c E-코어 격리 + NPU MLA/GEMV 디코드 우선)
$env:RAON_GAME_MODE = "1"
flm.exe --model-extension build\bundle\extension.json serve raon1-nano:3.1b --port 52629 --ctx-len 65536
```

> `artifacts\flm_home\models\Raon-1-nano-NPU2` 경로에 변환된 모델 디렉터리가 위치해야 합니다.

#### 주요 런타임 환경변수

| 환경변수 | 기본값 (`Default` / `GameMode`) | 설명 |
|---|---|---|
| `RAON_MTP` | 자동 (`model.q4nx` 포함 시 ON) | 투명 `k=1` MTP 투기 디코딩 제어 (`0`으로 비활성화) |
| `RAON_MTP_SHORTLIST` | `98304` (`96K`) | 3-Band Super-BPE MTP Shortlist 행 수 (`0`으로 259K 전체 평가) |
| `RAON_PL_NGRAM` | `4` | Zero-Cost Prompt-Lookup n-gram 길이 (`0` 비활성화, `2..8`) |
| `RAON_GAME_MODE` | `0` (`1` 활성화) | `1` 설정 시 Zen 5c E-코어(`0xcccc`) · `below_normal` 우선순위 격리 + 전층 NPU 디코드 |
| `RAON_DECODE_NPU_MIN_MB` | `3.0` / `0.0` (`GameMode`) | `M=1` 디코드 GEMV NPU 오프로드 최소 텐서 크기 임계값 (MB) |
| `RAON_M2_DECODE_NPU_MIN_MB` | `1.5` / `0.0` (`GameMode`) | `M=2` MTP 검증 스텝(`mode 4/5`) NPU 오프로드 최소 크기 임계값 (MB) |
| `RAON_MLA_DECODE_NPU_MIN_KV` | `1024` (공통 기본값) | Zero-Switch NPU Absorbed MLA Decode(`mode == 3 v2.1`) 임계 KV 길이 (`0` 비활성화) |
| `RAON_NO_SWITCH` / `RAON_NO_PREFILL_MLP_RUNLIST` | `0` (모두 ON) | `1` 설정 시 제어 패킷 단일 컨텍스트 스위칭 / `xrt::runlist` Fused MLP 비활성화(A/B용) |
| `RAON_DECODE_SPLIT_SWITCH` | `0` (`1` opt-in) | `raon_decode_q4k.xclbin` + `raon_decode_split.switches` Split-ELF 디코드 활성화 |
| `RAON_MLA_KV_WIN_GROUP` | `2` | Split-KV Prefill 윈도우 그룹핑 배치 수 (더블 버퍼링 파이프라인과 연동) |
| `RAON_PREFIX_CACHE_MB` / `RAON_PREFIX_STRIDE` | `1024` MiB / `1024` tok | 내부 Prefix Tree 캐시 메모리 예산 및 체크포인트 스트라이드 |

```bash
curl http://127.0.0.1:52629/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"raon1-nano:3.1b","messages":[{"role":"user","content":"한국의 수도는 어디인가요?"}],"max_tokens":64}'
```

---

## 공식 인터랙티브 데모 (2-트랙)

### 데모 1: 비게임 `Raon-1-nano` NPU 적합성 · 역량 쇼케이스 스튜디오 (`demo_showcase/`)

게임 형식을 완전히 벗어나 **`Raon-1-nano (1.53B 활성)` 모델이 어떤 실무 작업에서 가장 강하고 어떤 영역이 한계인지**를 6대 워크스테이션과 **초보자용 실험 가이드 · 실제 전송 프롬프트 미리보기 · 아키텍처 진단 위자드**로 직접 테스트하는 대표 기술 스튜디오입니다 ([설계서](docs/12-demo2-capability-showcase-design.md)).

![데모 1 적합성 맵 및 1분 AI 용어 가이드](docs/images/demo2-showcase-overview.png)
![데모 1 WS4 스코핑 도구 에이전트 R2 순차 실행 트레이스](docs/images/demo2-showcase-ws4-tools.png)
![데모 1 WS6 한계 체험 및 프롬프트 다이어트 A/B Lab](docs/images/demo2-showcase-ws6-ab.png)
![데모 1 내 서비스 적합도 진단 위자드](docs/images/demo2-showcase-advisor.png)

| 워크스테이션 | 적합도 | 실측 지연 / 결과 | 다크 스튜디오 체험 기능 (`24`종 실전 프리셋) |
|---|:---:|---|---|
| **1. 즉석 상황 반응 & 마이크로 카피 (`U3`)** | 🟢 최적 | `Wall ~0.36 s` (`TTFT ~0.25 s`) | 운동 배지·전투 위기·커머스 배너·NPU 알림 × `3 Seed` 동시 생성 비교 |
| **2. 구조화 비트(Beat) → 다중 톤 리라이터 (`U2`)** | 🟢 최적 | `Wall ~0.99 s` (`TTFT ~0.25 s`) | CS 폭설 사과·서버 공지·가격 협상·액션 아이템 × 6종 말투 변환 & 사실/화체 자동 채점 |
| **3. 로컬 문서 RAG · 3줄 요약 · 관점 변환 (`U6`)** | 🟢 최적 | `Wall ~1.03 s` (`TTFT ~0.34 s`) | 규정 Q&A·회의록 3줄 요약·장애 수치 추출·3개 부서 관점 분리 + 원문 근거 하이라이트 |
| **4. 경량 스코핑 함수 호출 에이전트 (`U5`)** | 🟢 최적 | `R1 7.05 s` · `R2 8.14 s` | `R1` 잠금 자산 거절 · `R2` 주문+환불 분해 · 일정 선행 조회 · 2K 오염 프롬프트 대조 (`P3` 패턴 적용) |
| **5. 의도 분류 & 엄격 JSON 추출 (`U4`)** | 🟡 조건부 | `~0.73 s` (`JSON 100%`) | `10-Class` 과부하(60% 정확도) vs `4-Class` 대분류 라우터 나란히 A/B 비교 |
| **6. 한계 체험실 & 프롬프트 다이어트 (`C1/C2`)** | 🔴 비권장 | **`TTFT 16~19x` 가속 (`프롬프트 97% 절감`)** | `1.8K + think=True` 스텁/이탈 vs `100 tok + think=False` · `S4` 4중 제약 · `R5` OOC 탈옥 · `3.5K` 드리프트 |

```powershell
# 데모 1 역량·적합성 쇼케이스 스튜디오 원클릭 실행 (http://127.0.0.1:8092)
.\demo_showcase\run_showcase.ps1
```

### 데모 2: `RAON_GAME_MODE=1` · `PrefixTreeCache` CRPG 레퍼런스 (`demo_rpg/`)

`RAON_GAME_MODE=1`(Zen 5c E-코어 격리) + `PrefixTreeCache`(`2048 MiB`, `Stride=512`)를 실제 멀티-엔티티 게임 루프에 통합한 CRPG 미니게임 & 5탭 AI 시스템 실험실입니다. **3대 국가 · 6개 지역 · 7명 NPC**로 구성된 5막(`Act I~V`) 메인 퀘스트와 3종 멀티 엔딩(`질서` · `그림자` · `균형`)을 **대륙 지도 → 동적 선택지·행동 카드(`U2`) → 즉석 바크 토스트(`U3`) → 2단계 안전 도구(`R1`/`R2`) → 듀얼 액터 합동 회의(`R6`)** 로 플레이하며, [11-model-capability-and-optimal-direction.md](docs/11-model-capability-and-optimal-direction.md) 및 [13-persona-role-prompting-study.md](docs/13-persona-role-prompting-study.md)에서 검증된 **1순위 경량(`<=150 tok`) 무역할·선언형 프롬프트 아키텍처**를 적용했습니다 ([설계 및 검증 보고서](docs/08-playable-story-rpg-demo.md)).

![에텔가드: 붉은 달의 7일 대륙 지도](docs/images/story-rpg-world-map.png)
![CRPG R1 Read-Gate v2 2단계 물약·도구 핸드오버](docs/images/demo-rpg-v3-r1-handover.png)
![CRPG 5탭 AI 연구실 및 R6 듀얼 액터 그룹 챗](docs/images/demo-rpg-v3-group-lab.png)

- **행동 카드(`U2`) + 즉석 반응(`U3`) + 경량 자유 대화:** 행동 카드(`U2`, `think=False`) **`0.85~1.17 s`**, 현장 조우·치유 즉석 바크(`U3`) **`TTFT 0.168~0.239 s` (`Wall 0.239~0.603 s`)**, 3턴 연쇄 비꼼·화제 전환 도발 시 오프너/로어 반복 **`0%`**, 그룹 챗(`R6`) 화체 이염 **`0건`**
- **2단계 Read-Gate(`R1`) & 순차 상점 툴(`R2`):** `get_inventory` 선행 조회 → `hp_potion` 부재 시 대체품(`dried_herb_bread`) 제안 → 수락 시 `give_item` 실행, `buy_item` + `sell_item` 복합 매매 순차 분해, `quest_item=true` 고대 인장 판매·양도 **`100%` 안전 거절** (`scripts/verify_demo_rpg_v3.py` 6/6 전 항목 통과)
- *(참고: 초기 `4K/8K/12K` 컨텍스트 6축 스트레스 및 Prefix Tree 재방문 `8.18x` TTFT 가속 실측 기록은 [07-game-rpg-demo-validation.md](docs/07-game-rpg-demo-validation.md)에 보존되어 있습니다.)*

```powershell
# 데모 2 CRPG 미니게임 & 5탭 AI 시스템 실험실 원클릭 실행 (http://127.0.0.1:8090)
.\demo_rpg\run_rpg.ps1
```

### 1.53B 활성 모델 역량 진단 · 프롬프트 & 페르소나 실증 연구 (`docs/09` ~ `docs/13`)

`Raon-1-nano` NPU 실측을 통해 소형(`1.53B` 활성) 언어모델의 최적 프롬프트·디코딩·아키텍처 원칙을 단계적으로 검증했습니다.

| 문서 | 연구 주제 | 핵심 실증 결과 |
|---|---|---|
| [09-prompt-decoding-study.md](docs/09-prompt-decoding-study.md) | 프롬프트·디코딩·말투 스윕 (`S1~S5`) | `think=False` 단문/바크 최적, `T=0.15` 전략 준수, `T=0.0 + enum` 툴 호출 안정화 |
| [10-advanced-game-ai-research.md](docs/10-advanced-game-ai-research.md) | 심화 게임 AI 6대 트랙 (`R1~R6`) | `482`행 전 트랙 완료: Read-Gate v2, 순차 상점 분해, `recency_anchor` 화체 방어, `11.8K NIAH 100%` |
| [11-model-capability-and-optimal-direction.md](docs/11-model-capability-and-optimal-direction.md) | `1.53B` 한계 정밀 진단 (`C1~C3`) | Heavy 1.8K 설정 80% 반복 → `<=150 tok` **0%** (`0.12~0.16 s`), `think=True` 자유대화 `'We need.'` 스텁 규명 |
| [12-demo2-capability-showcase-design.md](docs/12-demo2-capability-showcase-design.md) | 데모 1 쇼케이스 스튜디오 설계서 | 비게임 비즈니스·CS·에이전트·개발 도메인 `24`종 프리셋 및 아키텍처 위자드 정의 |
| [13-persona-role-prompting-study.md](docs/13-persona-role-prompting-study.md) | **`"너는 ~ 에이전트다"` 역할 프롬프트 실증** | **도구 호출 시 역할 제거 + 긍정/부정 경계(`P3`)로 `<think>` `-41.5%`, 미등록 거절 `3.5배` 단축(`13.29 s → 3.81 s`); 말투는 역할 단독(`S1` 실패) 대신 명시적 어미 제약(`S2`) 필수** |

---

## 저장소 구조 및 기술 문서

```text
Raon-1-nano-npu/
├── .github/workflows/
│   └── release-win-x64.yml                # v* 태그 푸시 시 Windows 번들 자동 빌드·릴리즈 CI
├── CMakeLists.txt
├── README.md
├── LICENSE
├── src/
│   ├── core/                              # 런타임 중립 C++20 추론 엔진
│   │   ├── avx512_math.hpp                #   Zen 5 AVX-512F/BF16/VNNI/VBMI · 초월함수 프리미티브
│   │   ├── bf16_math.hpp                  #   스칼라/공통 BF16 및 헬메르트 수학
│   │   ├── cpu_linear_executor.cpp        #   8-토큰 레지스터 블록 + M=2 가중치 재사용 GEMM
│   │   ├── raon_npu_switch.hpp            #   XRT/HRX 이중 추상화 · ArrayLock · 제어 패킷 스위처
│   │   ├── xrt_linear_executor.cpp/.hpp   #   단일 컨텍스트 스위칭 · runlist Fused MLP · Split-KV 더블버퍼링
│   │   ├── prefix_cache.cpp/.hpp          #   LCP 기반 내부 멀티-엔티티 Prefix Tree 캐시
│   │   ├── raon_model.cpp/.hpp            #   RDA(WY)/MLA/mHC/PLE(Q8/Q4), 96K Shortlist MTP & Prompt-Lookup
│   │   ├── raon_q4nx.cpp/.hpp             #   Q4NX mmap 로더 (`Q4_K`, `Q8_0`, `Q4_0`)
│   │   └── thread_pool.hpp                #   고정 스레드 풀 (Zen 5c E-코어 친화도 지원)
│   └── extension/                         # FastFlowLM C ABI v1 플러그인
│       ├── raon_extension.cpp             #   백엔드/xclbin/스위처 디스커버리·생명주기 바인딩
│       ├── raon_frontend.cpp/.hpp         #   토크나이저 + qwen_xml 채팅 템플릿 어댑터
│       ├── extension.json
│       └── catalog.json
├── kernels/                               # 커스텀 amd/IRON + Peano NPU 커널 소스
│   ├── raon_lm_head_q8/                   #   단독 Q8_NPU 259K lm_head GEMV 커널 (지연 로드 호환)
│   ├── raon_decode_gemv/                  #   통합 디코드 (`v2.1`: M=1/M=2 Q4_K GEMV · 체인 MLP · 8-Head M=2 MLA)
│   ├── raon_mla_prefill/                  #   Raon 전용 Unabsorbed MLA FlashAttention
│   └── raon_switches/                     #   `aie2p-launchlib` 단일 컨텍스트 제어 패킷 패키지(`raon_prefill.switches` 등)
├── scripts/                               # Q4NX 변환(`convert_q4nx.py` `--ple-quant q4_0`), 4-Way 서버 벤치(`bench_4way_backends.py`),
│                                          # 정합/벤치(`eval_benchmarks.py`, `eval_mtp_acceptance.py`, `eval_ple_q4_ab.py`, `npc_budget_bench.py`),
│                                          # 배포(`publish_hf_model.py`, `run_server.ps1`, `package_release.ps1`), 검증 및 AI 연구 스크립트
├── demo_showcase/                         # 데모 1: 비게임 Raon-1-nano NPU 적합성·역량 쇼케이스 스튜디오
│   ├── studio_presets.py                  #   6대 워크스테이션(U3·U2·U6·U5·U4·C1/C2) · 실전 프리셋 24종 · 적합도 위자드
│   ├── studio_engine.py                   #   FLM 실시간 NPU 실행 엔진 · R1/R2 툴 추적 · 10 vs 4 분류 & 한계 A/B 실험
│   ├── server.py & static/                #   다크 엔지니어링 스튜디오 웹 UI · A/B 나란히 비교 · 텔레메트리 내보내기
│   └── run_showcase.ps1                   #   GameMode FLM + 쇼케이스 스튜디오 원클릭 런처
├── demo_rpg/                              # 데모 2: 1순위 아키텍처 기반 CRPG 레퍼런스 (U2 + U3 + R1/R2 + R6)
│   ├── world_blueprint.py                 #   3국가·6지역·7NPC·5막 메인 퀘스트·3엔딩·관점 소문 규칙
│   ├── game_data.py                       #   실물 아이템(소비/전술/귀속/잡화)·3개 상점·5대 CRPG 현장 조우·4대 합동 회의
│   ├── story_beats.py                     #   <=150토큰 경량 페르소나 · 동적 선택지/행동 카드(U2) · 즉석 반응(U3) 프롬프트
│   ├── tool_runtime.py                    #   R1 Read-Gate v2 · R2 순차 상점 툴 · 모드 라우터 · 실시간 화체 채점기
│   ├── story_engine.py                    #   생존 스탯(HP/MP/7일)·R4 우선규칙·R5 <=4K 롤링 요약·R6 듀얼액터 그룹챗
│   ├── server.py & static/                #   CRPG 행동 카드 그리드 · U3 바크 토스트 · 상점/조우 모달 · 5탭 AI 연구실
│   └── run_rpg.ps1                        #   GameMode FLM + CRPG 데모 원클릭 런처
├── tests/
│   └── test_raon_core.cpp                 # C++ 정합성·체크포인트·MTP·스트레스·벤치마크 스위트
└── docs/
    ├── 01-research-baseline.md            # 기초 기술 조사 (아키텍처·루프라인)
    ├── 02-architecture-and-roadmap.md     # 상세 설계 및 Phase 0~3 로드맵
    ├── 03-phase25-profiling-report.md     # Phase 2.5 단계별 프로파일링 분석
    ├── 04-phase3-custom-kernel-plan.md    # Phase 3 커스텀 커널 계획 및 M1~M4 실측 기록
    ├── 05-v2-max-context-game-plan.md     # v0.2.0 256K 컨텍스트 · 게임 모드 · Prefix 캐시 · M5C 결과
    ├── 06-v3-optimization-plan.md         # v0.3.0 Q4_K lm_head · M7 투명 MTP · M8 디코드 최적화 · 공개 벤치 기록
    ├── 07-game-rpg-demo-validation.md     # 실전 RPG 웹 데모 · 6축 검증 및 4대 이슈 개선 보고서
    ├── 08-playable-story-rpg-demo.md      # 플레이 가능한 스토리형 RPG 미니게임 & AI 시스템 실험실 보고서
    ├── 09-prompt-decoding-study.md        # 프롬프트 · 디코딩 · 말투 · 에이전트형 툴 콜링 실증 연구 보고서
    ├── 10-advanced-game-ai-research.md    # 심화 게임 AI 6대 트랙(R1~R6: Read-Gate v2·복합툴·화체방어·성격충돌·12K·멀티NPC) 연구 보고서
    ├── 11-model-capability-and-optimal-direction.md # 1.53B 활성 한계 정밀 진단(C1~C3) 및 최적 게임 AI 활용 방향 보고서
    ├── 12-demo2-capability-showcase-design.md # 데모 1: 비게임 Raon-1-nano NPU 적합성·역량 쇼케이스 스튜디오 설계서
    ├── 13-persona-role-prompting-study.md # "너는 ~다" 역할 지정 vs 무역할·경계조건 프롬프트 실증 분석
    ├── 14-v4-npu-optimization-roadmap.md # NPU 최적화 로드맵 · v0.4.0 M9~M11 실측 · Gate 검증 보고서
    ├── 15-v0.4.0-cpu-igpu-npu-benchmark.md # v0.4.0 4-Way 백엔드 종합 벤치마크 (CPU vs Radeon 860M vs NPU Default/GameMode)
    └── images/                            # 웹 데모 · CRPG · 쇼케이스 스튜디오 실측 스크린샷 12종
```

---

## v0.2.0 / v0.3.0 / v0.4.0 마일스톤 현황

세부 설계와 전체 벤치마크는 [05-v2-max-context-game-plan.md](docs/05-v2-max-context-game-plan.md), [06-v3-optimization-plan.md](docs/06-v3-optimization-plan.md), [14-v4-npu-optimization-roadmap.md](docs/14-v4-npu-optimization-roadmap.md), [15-v0.4.0-cpu-igpu-npu-benchmark.md](docs/15-v0.4.0-cpu-igpu-npu-benchmark.md)에 기록되어 있습니다.

1. **M5A–M5C (`v0.2.0`):** Split-KV `raon_mla_prefill` `256K`, `RAON_GAME_MODE=1` E-코어 격리, 내부 Prefix Tree 캐시, `mode == 3` NPU MLA Decode.
2. **M6–M8 (`v0.3.0`):** `Q4_K lm_head`, `M=2` 커널(`mode 4/5`) + 투명 `k=1` MTP, `T<=4` 배리어 제거 및 AVX-512 벡터화.
3. **M9A–M9C (`v0.4.0`):** Zen 5 `AVX512_BF16`/`VNNI`, `PLE`/`mHC`/Absorbed MLA 벡터화, `96K` 3-Band MTP Shortlist + CPU Context Overlay (`MTP -36~51%`).
4. **M10A–M10B (`v0.4.0`):** Split-KV 더블 버퍼링(`64K/256K ~1.35×`), `raon_decode_gemv v2.1` 8-Head + `M=2` 단일 디스패치 + `log2` NPU MLA(`3.3×`), `MIN_KV=1024`.
5. **M11A–M11C (`v0.4.0`):** `aie2p-launchlib` 제어 패킷 단일 컨텍스트 스위칭(`raon_prefill.switches`), Zero-Cost Prompt-Lookup(`n=4`), `--ple-quant q4_0` (`-27.9%`), `xrt::runlist` Fused Prefill MLP (`mlp -14~16%`), `FLM_USE_HRX` 이식성 및 CPU/860M/NPU 4-Way 검증 완료.

---

## 라이선스 및 참조 프로젝트

본 저장소의 소스 코드 및 문서는 **Apache License 2.0**([LICENSE](LICENSE))을 따릅니다.

- **원본 모델:** [KRAFTON/Raon-1-nano](https://huggingface.co/KRAFTON/Raon-1-nano) (Apache 2.0)
- **추론 런타임 & SDK:** [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM) (MIT / FLM Binary License), [ROCm/FastFlow-SDK](https://github.com/ROCm/FastFlow-SDK) (MIT)
- **NPU 컴파일러 & 연산자:** [amd/IRON](https://github.com/amd/IRON) (Apache 2.0)
- **참조 구현:** [krafton-ai/llama.cpp (`raon-1-nano` 브랜치)](https://github.com/krafton-ai/llama.cpp)
