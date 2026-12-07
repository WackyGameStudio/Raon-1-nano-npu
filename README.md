# Raon-1-nano-npu

[![Release](https://img.shields.io/badge/release-v0.3.0-blue.svg)](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.3.0)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Raon--1--nano--NPU2-yellow.svg)](https://huggingface.co/WackyGameStudio/Raon-1-nano-NPU2)
[![Base Model](https://img.shields.io/badge/Base%20Model-KRAFTON%2FRaon--1--nano-green.svg)](https://huggingface.co/KRAFTON/Raon-1-nano)
[![Target](https://img.shields.io/badge/NPU-AMD%20XDNA%202%20(npu2)-red.svg)](#-하드웨어-호환성-매트릭스)
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg)](LICENSE)

`KRAFTON/Raon-1-nano` (`3.1B`) 모델을 AMD Ryzen AI **XDNA 2 (`npu2` / `aie2p`) NPU** 및 **FastFlowLM (`flm.exe v1.0.14+`)** 환경에서 네이티브로 가속 실행하기 위한 **v0.3.0 하이브리드 추론 엔진**입니다.

> **v0.3.0 핵심 요약 (`M6`–`M8`):** **`Q4_K` `lm_head`** + **`Raon1NanoMTP` (`k=1` 투명 투기 디코딩)** + **통합 `M=2` XDNA 2 커널(`mode 4/5`)** + **M8 호스트·스케줄러 최적화**를 결합해 가중치 용량은 줄이고(`3,215.26 MB`, `v0.2.2` 대비 `-156.71 MB`) 디코드 속도를 대폭 끌어올렸습니다.
> - **Prefill (`Default Mode`):** `L = 512` **`884.89 tok/s`**, `L = 4096` **`763.01 tok/s`**, `L = 8192` **`734.20 tok/s`**, `L = 16384` **`655.19 tok/s`**
> - **오프라인 Decode (`raon_core_test.exe`):** Default `64-tok` **`46.23 tok/s`**, `@ctx=512` **`52.10 tok/s`** (`+60.0%` vs `v0.2.2` `32.56 tok/s`) · GameMode `64-tok` **`42.01 tok/s`** (`64/64` exact), `@ctx=512` **`48.67 tok/s`**, `@ctx=2048` **`39.46 tok/s`**
> - **라이브 `flm.exe serve`:** Default `short` **`42.98`** / `256-tok` **`42.55`** / `3K` **`38.26`** / `<tool_call>` **`48.48 tok/s`** · `RAON_GAME_MODE=1` `short` **`40.23`** / `256-tok` **`40.87`** / `3K` **`33.74`** / `<tool_call>` **`46.20 tok/s`** · 게임 NPC(`budget_512`) **`0.89 s`** (`<tool_call>` **`53.6 tok/s`**, `bf=0/20`)
> - **정확도 & Prefix Tree 캐시:** PyTorch BF16 MTP 정합성 `cos = 0.937823` (Top-3 완전 일치), `RAON_GAME_MODE=1` 공개 벤치 **`CLIcK-100` `62.00%`** (`v0.2.2` 대비 `+1.00 pp`, `+45.7%` 가속) · **`IFBench-300` `63.00%`** (1턴 완결 구간 **`76.38%`**, 공식 BF16 `75.9%` 동등), Prefix 캐시 적중 시 **`2,533 ~ 2,618 tok/s`** (`4.4x~8.7x` TTFT 가속, `cos = 1.0`)
> - **Max Context & 게임 병행 모드:** `262,144` (`256K`) 토큰 KV 상한 + `RAON_GAME_MODE=1` 시 Zen 5c E-코어 격리(`0xcccc`, `below_normal`), 전층 `decode_gemv`(`0 MB`) & NPU MLA 디코드(`mode == 3`, `min_kv=2048`)로 게임 CPU 간섭 최소화

---

## v0.3.0 주요 변경점

세부 구현과 단계별 프로파일링 근거는 [06-v3-optimization-plan.md](docs/06-v3-optimization-plan.md)에 정리되어 있습니다.

1. **`M6` — `Q4_K` `lm_head` 전환 & `RAON_GAME_MODE=1` `min_kv=2048`:**
   - 259,840 어휘 `lm_head`를 `Q8_NPU`에서 **`Q4_K` 단일 커널 파이프라인**으로 통합해 단위 지연을 **`6.73 ms → 3.41 ms`**로 단축하고, 모델 전체 용량을 `3,372 MB → 3,215 MB`(`-157 MB`, MTP 포함)로 절감했습니다.
   - `RAON_GAME_MODE=1`의 Zero-Switch NPU MLA 임계값을 `4096 → 2048`로 하향해 E-코어 장문 병목을 해소했습니다 (`CLIcK-25` 정확도 `16/25 → 17/25`).
2. **`M7` — 투명 `k=1` MTP 투기 디코딩 & 통합 `M=2` XDNA 2 커널:**
   - 단일 `hw_context` 내 `raon_decode_gemv.xclbin`에 **`mode 4` (`M=2 Q4_K` GEMV)**와 **`mode 5` (`M=2` Fused SwiGLU MLP)**를 추가했습니다 (`core_0_2.elf .text = 15,600 B <= 16,384 B`).
   - `flm.exe` 수정 없이 `RaonModel::forward()` 내부에서 `Raon1NanoMTP` 드래프트, `M=2` 일괄 검증, **Ping-Pong RDA shadow buffers** 롤백을 투명 처리합니다 (`CLIcK`+`NPC` 1,900토큰 실측 Top-1 채택률 **`75.16%`**, `<tool_call>` 본문 **`96.77%`**).
3. **`M8` — 비대칭 임계값 · 배리어 제거 · AVX-512 벡터화:**
   - `M=2` 검증 스텝 전용 `RAON_M2_DECODE_NPU_MIN_MB=1.5` 분리(`Default`), `T <= 4` 초소형 스레드풀 배리어 **264회/사이클** 제거(`mHC -68.3%`, `PLE -35.6%`), `Q8`/`BF16` $M=2$ 2-토큰 가중치 재사용(`~28.5 MB/cycle` 절감), `argmax`/`norm` AVX-512 벡터화 및 `W_UK`/`W_UV` NPU 공유를 적용했습니다.

> **v0.2.x에서 업그레이드 시 주의:** `v0.3.0` 모델 가중치(`Q4_K lm_head` + `Raon1NanoMTP`)는 **`M=2` 커널(`mode 4/5`)이 포함된 `v0.3.0` 확장 번들**과 함께 사용해야 합니다. [v0.3.0 릴리즈 ZIP](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.3.0)을 받은 뒤 `flm pull raon1-nano:3.1b`를 다시 실행하세요. (기존 `Q8_NPU` 체크포인트도 하위 호환됩니다.)

---

## 프로젝트 개요: 왜 전용 포팅이 필요한가?

`KRAFTON/Raon-1-nano`는 총 `3.13B` 파라미터 중 `1.60B`가 룩업 전용 **Per-Layer Embeddings(PLE)**이고 실제 토큰당 행렬 연산에 참여하는 활성 가중치는 **`1.53B`**(코어 `1.13B` + 공유 `lm_head` `0.40B`)로 온디바이스 NPU 추론에 유리합니다.

다만 표준 Transformer가 아닌 비표준 하이브리드 구조를 사용하므로 범용 변환기만으로는 실행할 수 없어 전용 C++20 엔진과 커스텀 NPU 커널을 구현했습니다.

- **Raon Delta Attention (RDA, 18층):** 16헤드(`d=128`), 랭크-128 채널별 벡터 감쇠(`f_a_proj → f_b_proj`, `gate_lower_bound=-5.0`), 인과 합성곱(`ShortConv`, kernel=4), `[16, 128, 128]` 순환 상태 (`O(1)` 메모리).
- **NoPE Gated MLA (6층):** 32헤드, `192`차원 내적(`128` nope + `64` rope, `mla_use_nope=true`), `6.75 KiB/토큰` 잠재 KV 캐시(`512 + 64` BF16), 시그모이드 출력 게이트.
- **Raon-mHC (전 층 48사이트):** 4-스트림 잔차 하이퍼커넥션, 헬메르트 기저(Helmert basis) 기반 FP32 라우팅·혼합.
- **Per-Layer Embeddings (PLE, 24층):** `[259840, 24×256]` `read-only mmap` 룩업 테이블과 `gelu_tanh` 게이팅.
- **Native Multi-Token Prediction (`Raon1NanoMTP`, Layer 24):** `54.8M` 파라미터(`36.61 MB` Q4NX) 1층 헤드를 통합 `model.q4nx`에 패킹해 `k=1` 투기 디코딩을 엔진 내부에서 투명하게 수행.

채팅 및 도구 호출(`<think>...</think>`) 템플릿은 FastFlowLM에 이미 내장된 **`qwen_xml`** 포맷과 호환되므로 `flm.exe` 코어 수정 없이 `--model-extension` 플러그인만으로 통합됩니다.

---

## 하이브리드 실행 아키텍처 (NPU + CPU 분업)

각 연산의 연산 강도(Arithmetic Intensity)와 AIE2p 64 KB 로컬 메모리 제약에 맞춰 **XDNA 2 NPU**와 **Zen 5 AVX-512 CPU**가 역할을 나눕니다.

```text
입력 토큰 ──▶ PLE(mmap) + mHC(AVX-512 인라인 / L3타일)
                   │
      ┌────────────┴────────────┐
      ▼                         ▼
[Prefill (M >= 16)]       [Decode (M = 1 / M = 2 MTP)]
 • Q4_K 대형 GEMM /        • M=1/M=2 Q4_K GEMV + 체인 SwiGLU MLP
   Fused SwiGLU MLP          + Q4_K (기본) / Q8_NPU (레거시) lm_head
   ▶ mm_rtm2_glu.xclbin      ▶ raon_decode_gemv.xclbin (단일 컨텍스트)
 • Unabsorbed MLA          • Absorbed MLA (AVX-512 / mode 3 NPU)
   ▶ raon_mla_prefill.xclbin  • RDA Step + Ping-Pong MTP 검증 (AVX-512)
 • RDA Core (Zero-hsum 전치 WY, AVX-512)
```

| 실행 계층 | 담당 커널 / 소스 | 수행 연산 및 핵심 설계 |
|---|---|---|
| **NPU Prefill GEMM** | `mm_rtm2_glu.xclbin` (FLM 내장) | 동적 행 수(`rtm`) `Q4_K` 행렬곱 + NPU 내부 `SwiGLU` 융합(`mlp_gate_up`) |
| **NPU Prefill MLA** | `raon_mla_prefill.xclbin` ([kernels/raon_mla_prefill](kernels/raon_mla_prefill/)) | 패딩 없는 Raon 전용 FlashAttention (`DH_QK=192`, `DH_V=128`, 32헤드), 4 CU |
| **NPU Decode 통합** | `raon_decode_gemv.xclbin` ([kernels/raon_decode_gemv](kernels/raon_decode_gemv/)) | 단일 `hw_context` 내 `mode 0`(`M=1 Q4_K` GEMV) · `mode 1`(`M=1` 체인 MLP) · `mode 2`(`Q8_NPU` `lm_head`) · `mode 3`(Zero-Switch NPU MLA Decode) · `mode 4`(`M=2 Q4_K` GEMV) · `mode 5`(`M=2` 체인 MLP) 통합 |
| **Prefix Tree 캐시 / 게임 스케줄러** | [prefix_cache.hpp](src/core/prefix_cache.hpp), [prefix_cache.cpp](src/core/prefix_cache.cpp), [thread_pool.hpp](src/core/thread_pool.hpp) | `flm.exe` 무수정 내부 Prefix Tree 캐시(LCP + `zero_copy_mla` + LRU), Zen 5c E-코어 격리 (`RAON_GAME_MODE=1`) |
| **CPU AVX-512 호스트** | [avx512_math.hpp](src/core/avx512_math.hpp), [cpu_linear_executor.cpp](src/core/cpu_linear_executor.cpp), [raon_model.cpp](src/core/raon_model.cpp), [xrt_linear_executor.cpp](src/core/xrt_linear_executor.cpp) | 상태 전치(`S_T`) Zero-`hsum` WY RDA(`C=16`), 8-토큰 레지스터 블록 + $M=2$ 2-토큰 가중치 재사용, AVX-512 `argmax`/norm, L3 타일드 `mHC`/`PLE`, Ping-Pong RDA MTP 스냅샷 |

> **왜 RDA 코어는 CPU AVX-512에 남겼는가?**
> FLM의 `gate_delta_net_prefill`은 헤드당 스칼라 감쇠를 사용하지만, Raon RDA는 키별 **벡터 감쇠(`alpha[128]`)**와 `[128, 128]` 순환 상태를 유지해야 하므로 64 KB AIE2p 타일 L1에 상주시킬 경우 잦은 컨텍스트 스위치로 메모리 병목이 커집니다. 대신 상태 전치 + 수직 FMA WY 알고리즘으로 `rda_core`를 최대 **2.29x**(`L=512`) 단축했습니다.

---

## 성능 벤치마크 및 정확도 검증

테스트 환경: **AMD Ryzen AI 7 350** (XDNA 2 `npu2`, 8코어/16스레드 Zen 5, 64 GB RAM, Windows 11, FastFlowLM `v1.0.14`)

### 1. 세대별 디코드 · 라이브 서빙 성능 비교 (`v0.2.2` → `v0.3.0`)

| 워크로드 / 지표 | `v0.2.2 (Q8_NPU)` | `M6 (Q4_K)` | `M7 (MTP)` | **`v0.3.0 (M8 최종)`** | 비고 / 향상 |
|---|---:|---:|---:|---:|---|
| **C++ `Default` Decode `64-tok` (`28-tok prompt`)** | — | `38.26 tok/s` (`MTP=OFF`) | `40.92 tok/s` | **`46.23 tok/s`** | vs `MTP=OFF` **`+20.8%`** |
| **C++ `Default` Decode `@ctx=512` / `@2048` (`32tok`)** | `32.56` / — | `35.47` / — | `51.44` / `46.69` | **`52.10`** / **`45.91 tok/s`** | vs `v0.2.2 @512` **`+60.0%`** |
| **C++ `GameMode` Decode `64-tok` (`64/64` 일치)** | — | `33.10 tok/s` (`MTP=OFF`) | `37.77 tok/s` | **`42.01 tok/s`** | vs `MTP=OFF` **`+26.9%`** |
| **C++ `GameMode` `@ctx=512` / `@2048` (`32tok`)** | `29.1` / — | `31.52` / — | `44.80` / `37.68` | **`48.67`** / **`39.46 tok/s`** | vs `v0.2.2 @512` **`+67.3%`** |
| **라이브 `flm.exe` `Default` 단문 / 256토큰 한국어** | `35.30` / `32.68` | `41.58` / `37.68` | `42.26` / `41.48` | **`42.98`** / **`42.55 tok/s`** | vs `v0.2.2` **`+21.8%` / `+30.2%`** |
| **라이브 `flm.exe` `Default` `3K` 장문 / `<tool_call>`** | — | `31.00` / `39.21` | `37.04` / **`49.31`** | **`38.26`** / **`48.48 tok/s`** | vs M6 **`+23.4%` / `+23.6%`** |
| **라이브 `flm.exe` `GameMode` 단문 / 256토큰** | `32.66` (M6 이전) | `34.15` (`256/512`) | — / `37.94` | **`40.23`** / **`40.87 tok/s`** | Zen 5c E-코어 + `min_mb=0` |
| **라이브 `flm.exe` `GameMode` `3K` 장문 / `<tool_call>`** | `21.82` (`4K`) | `27.40` / — | `31.56` / `41.76` | **`33.74`** / **`46.20 tok/s`** | NPU MLA `min_kv=2048` |
| **라이브 `GameMode` NPC (`budget_512` / 무제한)** | — | `1.16 s` / `1.06 s` | `0.93 s` / `0.96 s` | **`0.89 s`** / **`0.88 s`** | `<tool_call>` **`53.6 tok/s`**, `bf=0/20` |
| **모델 용량 (`model.q4nx`) / `CLIcK-100` (`N=100`)** | `3,372 MB` / `61.00%` (`18.20 tok/s`) | `3,179 MB` / — | `3,215 MB` / — | **`3,215 MB`** / **`62.00%` (`26.52 tok/s`)** | **`-157 MB`**, GameMode **`+45.7%` 가속** |

### 2. Prefill 스케일링 & Prefix Tree 캐시 (`raon_core_test.exe --bench` & `flm.exe serve`)

| 워크로드 | Phase 2.5 NPU | Phase 3A (`mm_rtm2_glu`) | Phase 3B M3 (`mla_prefill`) | **v0.2.0 / v0.3.0 (AVX-512 + NPU)** | P2.5 대비 배속 |
|---|---:|---:|---:|---:|---|
| **Prefill `L = 28`** | `104.45 tok/s` (`268.1 ms`) | `219.10 tok/s` | — | **`271.84 tok/s`** (`103.00 ms`) | **2.60x** |
| **Prefill `L = 128`** | `242.56 tok/s` | `356.50 tok/s` | — | **`591.29 tok/s`** (`216.48 ms`) | **2.44x** |
| **Prefill `L = 512`** | `278.12 tok/s`* (`1840.9 ms`) | `436.62 tok/s` | `568.12 tok/s` | **`884.89 tok/s`** (`578.61 ms`) | **3.18x** |
| **Prefill `L = 2048`** | `182.02 tok/s` | `334.91 tok/s` | `603.65 tok/s` | **`797.16 tok/s`** (`2569.14 ms`) | **4.38x** |
| **Prefill `L = 4096`** | `133.61 tok/s` (`30655.4 ms`) | `268.86 tok/s` | `580.84 tok/s` | **`763.01 tok/s`** (`5368.23 ms`) | **5.71x** |
| **Prefill `L = 8192` / `L = 16384`** | — | — | — | **`734.20`** / **`655.19 tok/s`** | Split-KV `G=2` |
| **RPG Prefix Tree 캐시 적중 (`--ctx-len 65536`)** | — | — | — | **`2,533 ~ 2,618 tok/s`** | **`4.4x~8.7x` TTFT 가속**, `cos = 1.0` |

*\* Phase 2.5 이전 최초 NPU 버전(Phase 2B)의 `L = 512` 속도는 `65.55 tok/s`로, 최초 대비 **12.76x** 향상되었습니다.*

### 3. 공개 벤치마크 실측 (`v0.3.0`, `RAON_GAME_MODE=1`)

| 벤치마크 | `N` | `v0.3.0 GameMode` | 공식 `BF16` | `Delta` | 1턴 완결 / 절단 분석 & Avg Decode |
|---|---:|---:|---:|---:|---|
| **`CLIcK (ko)`** | `100` | **`62.00%`** (`Turn-1 44.00%`) | `65.2%` | `-3.20 pp` | `95% CI [52.2, 70.9]`, `bf=54` (`25/54` 복구), `pf=1`, **`26.52 tok/s`** (`+45.7%` vs `v0.2.2` `18.20 tok/s`) |
| **`IFBench (en)`** | `300` | **`63.00%`** (`Loose 66.00%`) | `75.9%` | `-12.90 pp` | **1턴 완결 `199/300 = 76.38%`** (공식 BF16 동등) · `3072` 절단 `101/300 = 36.63%`, Inst Strict `63.95%`, **`27.91 tok/s`** |

### 4. 수치 정합성 및 안정성 (`ALL RAON_CORE C++ TESTS PASSED`)
- **Python BF16 오라클 일치:** `L = 28` (`top1 = 171038 == oracle`), `L = 512` (`top1 = 626 == 626`) 100% 일치
- **v0.3.0 MTP · `Q4_K lm_head` · 회귀 검증:** PyTorch BF16 MTP 대비 `cos = 0.937823` (Top-3 `[1826, 217211, 194357]` 완전 일치), `CLIcK-25` `17/25 (68.00%, 42.23 tok/s)`, 레거시 `Q8_NPU` 회귀 통과
- **커널·모드 간 정밀도:** WY vs Serial RDA `cos = 0.999956`, NPU vs CPU MLA `cos = 0.999268`, NPU `Q8_NPU` `lm_head` `cos = 0.999992` (`argmax` 100% 일치)
- **안정성:** `checkpoint()` / `restore()` 프리픽스 캐시 복원 10회 연속 비트 단위 일치 (`ALL RAON_CORE C++ TESTS PASSED`), GameMode `64/64` 정확 일치, **312회 연속 NPU 디스패치** 중 타임아웃/폴백 **0건**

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

1. [GitHub Releases (`v0.3.0`)](https://github.com/WackyGameStudio/Raon-1-nano-npu/releases/tag/v0.3.0)에서 **`raon1-nano-npu-v0.3.0-win-x64-npu2.zip`** 다운로드 후 압축 해제
2. 압축 해제한 폴더에서 [WackyGameStudio/Raon-1-nano-NPU2](https://huggingface.co/WackyGameStudio/Raon-1-nano-NPU2) 양자화 모델 다운로드 및 실행:
   ```powershell
   # 1) Q4NX 모델 자동 다운로드 (최초 1회, 약 2.99 GiB / v0.3.0 MTP 포함)
   flm.exe --model-extension .\extension.json pull raon1-nano:3.1b

   # 2) OpenAI 호환 서버 실행 (-GameMode: 게임 병행 E-코어 격리 모드)
   .\run_server.ps1 -GameMode -CtxLen 65536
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
# 1) Q4NX 변환 (v0.3.0 MTP 가중치 + Q4_K lm_head 포함, 예: artifacts\Raon-1-nano-NPU2 생성)
python scripts\convert_q4nx.py --model-dir models\Raon-1-nano --out-dir artifacts\Raon-1-nano-NPU2 --include-mtp

# 2) 양자화 무결성 및 토크나이저 검증
python scripts\verify_q4nx.py --model-dir models\Raon-1-nano --q4nx artifacts\Raon-1-nano-NPU2\model.q4nx
python scripts\verify_tokenizer.py --model-dir artifacts\Raon-1-nano-NPU2
```

### 3. (선택) 커스텀 `.xclbin` 빌드 (WSL2)
커스텀 커널을 직접 빌드해 `build/bundle/xclbins/`에 배치하면 최고 성능이 활성화됩니다. (미배치 시에도 FLM 내장 `mm_rtm2_glu.xclbin` + CPU AVX-512로 정상 실행됩니다.)

```bash
# WSL2 Ubuntu-24.04 환경 (mlir-aie / Peano / xclbinutil 활성화 상태)
make -C kernels/raon_decode_gemv bitstream
make -C kernels/raon_mla_prefill bitstream
# 생성된 .xclbin 파일을 build/bundle/xclbins/ 아래에 복사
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
| `RAON_GAME_MODE` | `0` (`1` 활성화) | `1` 설정 시 Zen 5c E-코어(`0xcccc`) · `below_normal` 우선순위 격리 + 전층 NPU 디코드 |
| `RAON_DECODE_NPU_MIN_MB` | `3.0` / `0.0` (`GameMode`) | `M=1` 디코드 GEMV NPU 오프로드 최소 텐서 크기 임계값 (MB) |
| `RAON_M2_DECODE_NPU_MIN_MB` | `1.5` / `0.0` (`GameMode`) | `M=2` MTP 검증 스텝(`mode 4/5`) NPU 오프로드 최소 크기 임계값 (MB) |
| `RAON_MLA_DECODE_NPU_MIN_KV` | `32768` / `2048` (`GameMode`) | Zero-Switch NPU Absorbed MLA Decode(`mode == 3`) 임계 KV 길이 (`0` 비활성화) |
| `RAON_MLA_KV_WIN_GROUP` | `2` | Split-KV Prefill 윈도우 그룹핑 배치 수 (컨텍스트 스위치 50% 절감) |
| `RAON_PREFIX_CACHE_MB` / `RAON_PREFIX_STRIDE` | `1024` MiB / `1024` tok | 내부 Prefix Tree 캐시 메모리 예산 및 체크포인트 스트라이드 |

```bash
curl http://127.0.0.1:52629/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"raon1-nano:3.1b","messages":[{"role":"user","content":"한국의 수도는 어디인가요?"}],"max_tokens":64}'
```

---

## 실전 게임 NPC 샌드박스 데모 및 검증 (`4K ~ 12K`)

`RAON_GAME_MODE=1` + `PrefixTreeCache`(`2048 MiB`, `Stride=512`) 기반 **3대 진영 · 6명 NPC · 시간순 장기기억(`4K`/`8K`/`12K`) · 백그라운드 소문 전파 · `<tool_call>` 상태 연동** 실전 RPG 검증 워크벤치를 `demo/`에 구현하고 실기 검증을 완료했습니다. 자세한 설계·스크린샷·이슈 분석은 [07-game-rpg-demo-validation.md](docs/07-game-rpg-demo-validation.md)를 참고하세요.

![에텔가드 연대기 8K RPG 샌드박스 웹 UI](docs/images/rpg-demo-sandbox-8k.png)

- **재방문 TTFT 가속 (`PrefixTreeCache`):** `4K` **`1.30 s` (`4.49x`)**, `8K` **`1.45 s` (`8.00x`)**, `12K` **`2.55 s` (`8.18x`)** (평균 Decode `4K 24.56` / `8K 19.53` / `12K 13.56 tok/s`)
- **장기기억 · 기밀 격리 · 전투 응답:** `8K` & `12K` Early/Mid/Late 회상 **`100.0%` (`6/6`)**, 타 진영 기밀 누출 **`0/6 (0.0%)`**, Zone Pre-Warm 후 `think=false` 전투 콜아웃 **`1.26 ~ 2.40 s`**, 하이브리드 기억 압축 보존 **`100.0%` (`5/5`)**, UTF-8 깨짐 **`0건`**

```powershell
# 실전 RPG 웹 데모 원클릭 실행 (http://127.0.0.1:8080)
.\demo\run_demo.ps1 -Scale 8k
```

### 플레이 가능한 CRPG 미니게임 · AI 시스템 실험실 (`demo_rpg/` — 1순위 아키텍처 반영)

기존 `demo/`를 유지한 상태에서, **3대 국가 · 6개 지역 · 7명 NPC**로 구성된 5막(`Act I~V`) 메인 퀘스트와 3종 멀티 엔딩(`질서` · `그림자` · `균형`)을 **대륙 지도 → 동적 선택지·행동 카드(`U2`) → 즉석 바크 토스트(`U3`) → 2단계 안전 도구(`R1`/`R2`) → 듀얼 액터 합동 회의(`R6`)** 로 플레이하는 CRPG 데모 **`demo_rpg/`** 입니다. 초기 검증 결과([08-playable-story-rpg-demo.md](docs/08-playable-story-rpg-demo.md))에 더해, [11-model-capability-and-optimal-direction.md](docs/11-model-capability-and-optimal-direction.md) 및 [13-persona-role-prompting-study.md](docs/13-persona-role-prompting-study.md)에서 검증된 **1순위 경량(`<=150 tok`) 무역할·선언형 프롬프트 아키텍처**로 고도화했습니다.

![에텔가드: 붉은 달의 7일 대륙 지도](docs/images/story-rpg-world-map.png)
![CRPG R1 Read-Gate v2 2단계 물약·도구 핸드오버](docs/images/demo-rpg-v3-r1-handover.png)
![CRPG 5탭 AI 연구실 및 R6 듀얼 액터 그룹 챗](docs/images/demo-rpg-v3-group-lab.png)

- **행동 카드(`U2`) + 즉석 반응(`U3`) + 경량 자유 대화:** 행동 카드(`U2`, `think=False`) **`0.85~1.17 s`**, 현장 조우·치유 즉석 바크(`U3`) **`TTFT 0.168~0.239 s` (`Wall 0.239~0.603 s`)**, 3턴 연쇄 비꼼·화제 전환 도발 시 오프너/로어 반복 **`0%`**, 그룹 챗(`R6`) 화체 이염 **`0건`**
- **2단계 Read-Gate(`R1`) & 순차 상점 툴(`R2`):** `get_inventory` 선행 조회 → `hp_potion` 부재 시 대체품(`dried_herb_bread`) 제안 → 수락 시 `give_item` 실행, `buy_item` + `sell_item` 복합 매매 순차 분해, `quest_item=true` 고대 인장 판매·양도 **`100%` 안전 거절** (`scripts/verify_demo_rpg_v3.py` 6/6 전 항목 통과)

```powershell
# CRPG 미니게임 & 5탭 AI 시스템 실험실 원클릭 실행 (http://127.0.0.1:8090)
.\demo_rpg\run_rpg.ps1
```

### 데모 2: 비게임 `Raon-1-nano` NPU 적합성 · 역량 쇼케이스 스튜디오 (`demo_showcase/`)

게임 형식을 완전히 벗어나 **`Raon-1-nano (1.53B 활성)` 모델이 어떤 실무 작업에서 가장 강하고 어떤 영역이 한계인지**를 6대 워크스테이션과 **초보자용 실험 가이드 · 실제 전송 프롬프트 미리보기 · 아키텍처 진단 위자드**로 직접 테스트하는 기술 스튜디오입니다 ([설계서](docs/12-demo2-capability-showcase-design.md)).

![데모 2 적합성 맵 및 1분 AI 용어 가이드](docs/images/demo2-showcase-overview.png)
![데모 2 WS4 스코핑 도구 에이전트 R2 순차 실행 트레이스](docs/images/demo2-showcase-ws4-tools.png)
![데모 2 WS6 한계 체험 및 프롬프트 다이어트 A/B Lab](docs/images/demo2-showcase-ws6-ab.png)
![데모 2 내 서비스 적합도 진단 위자드](docs/images/demo2-showcase-advisor.png)

| 워크스테이션 | 적합도 | 실측 지연 / 결과 | 다크 스튜디오 체험 기능 (`24`종 실전 프리셋) |
|---|:---:|---|---|
| **1. 즉석 상황 반응 & 마이크로 카피 (`U3`)** | 🟢 최적 | `Wall ~0.36 s` (`TTFT ~0.25 s`) | 운동 배지·전투 위기·커머스 배너·NPU 알림 × `3 Seed` 동시 생성 비교 |
| **2. 구조화 비트(Beat) → 다중 톤 리라이터 (`U2`)** | 🟢 최적 | `Wall ~0.99 s` (`TTFT ~0.25 s`) | CS 폭설 사과·서버 공지·가격 협상·액션 아이템 × 6종 말투 변환 & 사실/화체 자동 채점 |
| **3. 로컬 문서 RAG · 3줄 요약 · 관점 변환 (`U6`)** | 🟢 최적 | `Wall ~1.03 s` (`TTFT ~0.34 s`) | 규정 Q&A·회의록 3줄 요약·장애 수치 추출·3개 부서 관점 분리 + 원문 근거 하이라이트 |
| **4. 경량 스코핑 함수 호출 에이전트 (`U5`)** | 🟢 최적 | `R1 7.05 s` · `R2 8.14 s` | `R1` 잠금 자산 거절 · `R2` 주문+환불 분해 · 일정 선행 조회 · 2K 오염 프롬프트 대조 (`P3` 패턴 적용) |
| **5. 의도 분류 & 엄격 JSON 추출 (`U4`)** | 🟡 조건부 | `~0.73 s` (`JSON 100%`) | `10-Class` 과부하(60% 정확도) vs `4-Class` 대분류 라우터 나란히 A/B 비교 |
| **6. 한계 체험실 & 프롬프트 다이어트 (`C1/C2`)** | 🔴 비권장 | **`TTFT 16~19x` 가속 (`프롬프트 97% 절감`)** | `1.8K + think=True` 스텁/이탈 vs `100 tok + think=False` · `S4` 4중 제약 · `R5` OOC 탈옥 · `3.5K` 드리프트 |

```powershell
# 데모 2 역량·적합성 쇼케이스 스튜디오 원클릭 실행 (http://127.0.0.1:8092)
.\demo_showcase\run_showcase.ps1
```

### 1.53B 활성 모델 역량 진단 · 프롬프트 & 페르소나 실증 연구 (`docs/09` ~ `docs/13`)

`Raon-1-nano` NPU 실측을 통해 소형(`1.53B` 활성) 언어모델의 최적 프롬프트·디코딩·아키텍처 원칙을 단계적으로 검증했습니다.

| 문서 | 연구 주제 | 핵심 실증 결과 |
|---|---|---|
| [09-prompt-decoding-study.md](docs/09-prompt-decoding-study.md) | 프롬프트·디코딩·말투 스윕 (`S1~S5`) | `think=False` 단문/바크 최적, `T=0.15` 전략 준수, `T=0.0 + enum` 툴 호출 안정화 |
| [10-advanced-game-ai-research.md](docs/10-advanced-game-ai-research.md) | 심화 게임 AI 6대 트랙 (`R1~R6`) | `482`행 전 트랙 완료: Read-Gate v2, 순차 상점 분해, `recency_anchor` 화체 방어, `11.8K NIAH 100%` |
| [11-model-capability-and-optimal-direction.md](docs/11-model-capability-and-optimal-direction.md) | `1.53B` 한계 정밀 진단 (`C1~C3`) | Heavy 1.8K 설정 80% 반복 → `<=150 tok` **0%** (`0.12~0.16 s`), `think=True` 자유대화 `'We need.'` 스텁 규명 |
| [12-demo2-capability-showcase-design.md](docs/12-demo2-capability-showcase-design.md) | 데모 2 스튜디오 설계서 | 비게임 비즈니스·CS·에이전트·개발 도메인 `24`종 프리셋 및 아키텍처 위자드 정의 |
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
│   │   ├── avx512_math.hpp                #   공용 AVX-512 초월함수·BF16/I8 프리미티브
│   │   ├── bf16_math.hpp                  #   스칼라/공통 BF16 및 헬메르트 수학
│   │   ├── cpu_linear_executor.cpp        #   8-토큰 레지스터 블록 + M=2 2-토큰 가중치 재사용 GEMM
│   │   ├── xrt_linear_executor.cpp/.hpp   #   XRT NPU 오프로드, 비대칭 M=1/M=2 임계값 및 부분 BO 동기화
│   │   ├── prefix_cache.cpp/.hpp          #   LCP 기반 내부 멀티-엔티티 Prefix Tree 캐시
│   │   ├── raon_model.cpp/.hpp            #   RDA(WY)/MLA/mHC/PLE 그래프, 투명 MTP 및 Ping-Pong 스냅샷
│   │   ├── raon_q4nx.cpp/.hpp             #   Q4NX mmap 로더
│   │   └── thread_pool.hpp                #   고정 스레드 풀 (Zen 5c E-코어 친화도 지원)
│   └── extension/                         # FastFlowLM C ABI v1 플러그인
│       ├── raon_extension.cpp             #   백엔드/xclbin 디스커버리·생명주기 바인딩
│       ├── raon_frontend.cpp/.hpp         #   토크나이저 + qwen_xml 채팅 템플릿 어댑터
│       ├── extension.json
│       └── catalog.json
├── kernels/                               # 커스텀 amd/IRON + Peano NPU 커널 소스
│   ├── raon_lm_head_q8/                   #   단독 Q8_NPU 259K lm_head GEMV 커널 (레거시 호환)
│   ├── raon_decode_gemv/                  #   통합 디코드 (`mode 0..5`: M=1/M=2 Q4_K GEMV · 체인 MLP · Q8 lm_head · MLA)
│   └── raon_mla_prefill/                  #   Raon 전용 Unabsorbed MLA FlashAttention
├── scripts/                               # Q4NX 변환(`convert_q4nx.py`), 정합/벤치(`eval_benchmarks.py`,
│                                          # `eval_mtp_acceptance.py`, `npc_budget_bench.py`), 배포(`publish_hf_model.py`,
│                                          # `run_server.ps1`, `package_release.ps1`), 검증(`verify_demo_rpg_v2/v3.py`, `verify_demo_showcase.py`),
│                                          # AI 연구(`study_decoding/`, `study_advanced/`, `study_capability_fit/`, `study_role_prompting/`)
├── demo/                                  # 실전 4-Tier RPG 샌드박스 웹 데모 및 6축 스트레스 검증기
│   ├── world_data.py                      #   3진영·6NPC 4K/8K/12K 장기기억 및 기밀·기억 프로브
│   ├── engine.py                          #   Zone Pre-Warm·하이브리드 팩트 원장·<tool_call>·소문 오케스트레이터
│   ├── run_stress_suite.py                #   6축 실전 스케일 자동 검증 스위트
│   ├── server.py & static/index.html      #   2탭 RPG 플레이 & 대시보드 웹 UI
│   └── run_demo.ps1                       #   GameMode FLM + 웹 데모 원클릭 런처
├── demo_rpg/                              # 1순위 아키텍처 기반 CRPG 데모 (선택지·행동 카드 U2 + 즉석 반응 U3 + 경량 U5 툴)
│   ├── world_blueprint.py                 #   3국가·6지역·7NPC·5막 메인 퀘스트·3엔딩·관점 소문 규칙
│   ├── game_data.py                       #   실물 아이템(소비/전술/귀속/잡화)·3개 상점·5대 CRPG 현장 조우·4대 합동 회의
│   ├── story_beats.py                     #   <=150토큰 경량 페르소나 · 동적 선택지/행동 카드(U2) · 즉석 반응(U3) 프롬프트
│   ├── tool_runtime.py                    #   R1 Read-Gate v2 · R2 순차 상점 툴 · 모드 라우터 · 실시간 화체 채점기
│   ├── story_engine.py                    #   생존 스탯(HP/MP/7일)·R4 우선규칙·R5 <=4K 롤링 요약·R6 듀얼액터 그룹챗
│   ├── server.py & static/                #   CRPG 행동 카드 그리드 · U3 바크 토스트 · 상점/조우 모달 · 5탭 AI 연구실
│   └── run_rpg.ps1                        #   GameMode FLM + CRPG 데모 원클릭 런처
├── demo_showcase/                         # 데모 2: 비게임 Raon-1-nano NPU 적합성·역량 쇼케이스 스튜디오
│   ├── studio_presets.py                  #   6대 워크스테이션(U3·U2·U6·U5·U4·C1/C2) · 실전 프리셋 24종 · 적합도 위자드
│   ├── studio_engine.py                   #   FLM 실시간 NPU 실행 엔진 · R1/R2 툴 추적 · 10 vs 4 분류 & 한계 A/B 실험
│   ├── server.py & static/                #   다크 엔지니어링 스튜디오 웹 UI · A/B 나란히 비교 · 텔레메트리 내보내기
│   └── run_showcase.ps1                   #   GameMode FLM + 쇼케이스 스튜디오 원클릭 런처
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
    ├── 12-demo2-capability-showcase-design.md # 데모 2: 비게임 Raon-1-nano NPU 적합성·역량 쇼케이스 스튜디오 설계서
    ├── 13-persona-role-prompting-study.md # "너는 ~다" 역할 지정 vs 무역할·경계조건 프롬프트 실증 분석
    └── images/                            # 웹 데모 · CRPG · 쇼케이스 스튜디오 실측 스크린샷 12종
```

---

## v0.2.0 / v0.3.0 마일스톤 현황

세부 설계와 전체 벤치마크는 [05-v2-max-context-game-plan.md](docs/05-v2-max-context-game-plan.md) 및 [06-v3-optimization-plan.md](docs/06-v3-optimization-plan.md)에 기록되어 있습니다.

1. **M5A–M5C (v0.2.0 완료):** Split-KV `raon_mla_prefill` `256K` 지원, `RAON_GAME_MODE=1` Zen 5c E-코어 격리, 내부 Prefix Tree 캐시, `mode == 3` Zero-Switch NPU MLA Decode.
2. **M6A–M6C (v0.3.0 완료):** `Q4_K` `lm_head` 전환(`model.q4nx` `3,215.26 MB`), `Raon1NanoMTP` Q4NX 패키징(`--include-mtp`), `CLIcK-25` · NPC 예산 하네스 구축.
3. **M7 (v0.3.0 완료):** 통합 `M=2` AIE2p IRON 커널(`mode 4/5`), `RaonModel::forward()` 투명 `k=1` MTP 투기 디코딩, Ping-Pong RDA shadow buffers (`cos=0.937823`, `CLIcK-25 68.00%`).
4. **M8 (v0.3.0 완료):** `M=2` 임계값 분리(`1.5 MB`), `T<=4` 배리어 264개/cycle 제거, `W_UK`/`W_UV` NPU 공유, `argmax`/norm AVX-512 벡터화로 오프라인 `46.23 tok/s`, 라이브 `42.55~48.48 tok/s` 달성.

---

## 라이선스 및 참조 프로젝트

본 저장소의 소스 코드 및 문서는 **Apache License 2.0**([LICENSE](LICENSE))을 따릅니다.

- **원본 모델:** [KRAFTON/Raon-1-nano](https://huggingface.co/KRAFTON/Raon-1-nano) (Apache 2.0)
- **추론 런타임 & SDK:** [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM) (MIT / FLM Binary License), [ROCm/FastFlow-SDK](https://github.com/ROCm/FastFlow-SDK) (MIT)
- **NPU 컴파일러 & 연산자:** [amd/IRON](https://github.com/amd/IRON) (Apache 2.0)
- **참조 구현:** [krafton-ai/llama.cpp (`raon-1-nano` 브랜치)](https://github.com/krafton-ai/llama.cpp)
