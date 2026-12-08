# NPU 완전 이전 한계 분석 · v0.3 해결책 · v0.4+ 3단계 최적화 로드맵 (`M9`–`M11`)

본 문서는 `Raon-1-nano-npu` **v0.3.0 (`M8` 완료)** 기준 실제 코드베이스([`src/core/`](../src/core/), [`kernels/`](../kernels/))와 [`refs/FastFlowLM`](../refs/FastFlowLM/flm-dev-kit/aie2p-launchlib/README.md) 런타임·하드웨어 제약을 전수 감사하여,

1. **왜 `Raon-1-nano`를 100% NPU 커널만으로 옮길 수 없었는지** (4계층 근본 원인),
2. **현재까지 어떤 하이브리드·커널·호스트 우회 방안으로 이를 해결했는지** (`v0.1.0`–`v0.3.0`),
3. **추가로 더 끌어올릴 수 있는 3단계 최적화 과제(`M9`–`M11`)의 상세 설계와 통과 게이트**

를 체계적으로 정리한 마스터 엔지니어링 계획서입니다. 이후 각 단계는 본 문서의 체크리스트(`M9A → M11C`) 순서대로 순차 구현·검증합니다.

---

## 1. v0.3.0 (`M8`) 현재 베이스라인

테스트 기준 플랫폼: **AMD Ryzen AI 7 350** (`XDNA 2 / npu2 / aie2p`, 8코어/16스레드 Zen 5 + Zen 5c, 64 GB RAM, Windows 11, FastFlowLM `v1.0.14+`).

| 영역 | 워크로드 / 지표 | `v0.3.0 (M8)` 실측 | 비고 |
|---|---|---:|---|
| **패키징** | `model.q4nx` (`Q4_K lm_head` + `Raon1NanoMTP`) | **`3,215.26 MB`** (`2.994 GiB`) | `v0.2.2 Q8_NPU` 대비 `-156.71 MB` |
| **Prefill (`Default`)** | `L = 512 / 4096 / 8192 / 16384` | **`884.89 / 763.01 / 734.20 / 655.19 tok/s`** | `mm_rtm2_glu` + `raon_mla_prefill` (`G=2` Split-KV) |
| **Prefix Cache** | RPG 멀티 엔티티 재방문 (`--ctx-len 65536`) | **`2,533 ~ 2,618 tok/s`** | `4.4x ~ 8.7x` TTFT 가속, `cos = 1.0` |
| **오프라인 Decode** | `Default` `64-tok` / `@ctx=512` / `@2048` | **`46.23`** / **`52.10`** / **`45.91 tok/s`** | `M=1` `min_mb=3.0`, `M=2` `min_mb=1.5` |
| **오프라인 Decode** | `GameMode` `64-tok` / `@ctx=512` / `@2048` | **`42.01`** / **`48.67`** / **`39.46 tok/s`** | Zen 5c E-코어(`0xcccc`), `min_mb=0`, `min_kv=2048` |
| **라이브 `flm.exe`** | `Default` `short / 256-tok / 3K / <tool_call>` | **`42.98 / 42.55 / 38.26 / 48.48 tok/s`** | 투명 `k=1` MTP (`acc=75.16%`, `<tool_call> 96.77%`) |
| **라이브 `flm.exe`** | `GameMode` `short / 256-tok / 3K / <tool_call>` | **`40.23 / 40.87 / 33.74 / 46.20 tok/s`** | NPC `budget_512` **`0.89 s`** (`<tool_call> 53.6 tok/s`) |
| **공개 벤치 (`GameMode`)** | `CLIcK-100` / `IFBench-300` | **`62.00%`** / **`63.00%`** (1턴 `76.38%`) | 공식 BF16 (`65.2%` / `75.9%`), `CLIcK` `+45.7%` 가속 |

---

## 2. 왜 100% NPU로 옮길 수 없었는가? (근본 원인 4계층 분석)

`Gemma 4`나 `Qwen3.5`처럼 전 층을 NPU 커널 시퀀스로 묶어 작업 관리자 NPU ~100% 연속 점유를 달성하지 못한 이유는 단일 결함이 아니라 **모델 · XDNA 2 하드웨어 · XRT/호스트 동기 · `flm.exe` 런타임 4계층의 구조적 제약**이 동시에 겹쳤기 때문입니다.

### 2.1 [계층 1] 모델 아키텍처 자체의 비표준 4중 하이브리드 구조

`KRAFTON/Raon-1-nano`는 기존 FastFlowLM 공식 엔진·커널과 호환되지 않는 4가지 비표준 연산을 결합하고 있습니다 ([01-research-baseline.md](01-research-baseline.md#L49-L89)).

1. **18층 Raon Delta Attention (RDA):**
   - FLM 내장 `GateDeltaNet` 커널은 *헤드당 스칼라 감쇠*를 사용하지만, Raon RDA는 **키 차원별 랭크-128 벡터 감쇠**(`f_a_proj [128, 1536] → f_b_proj [2048, 128]`, `gate_lower_bound = -5.0`), **분리된 삭제/쓰기 이중 게이트**(`b_proj`, `rda_w_proj [16, 1536]`), 인과 **`ShortConv(k=4)`**, **`[16, 128, 128]` FP32 순환 상태**를 유지해야 합니다.
   - 특히 쓰기/삭제 게이트 비율은 `exp(logsigmoid(β+δ) - logsigmoid(β))` 연산이 필수이며, 출력 게이트도 `o_norm`과 `sigmoid(g_proj)`를 모두 FP32에서 계산한 뒤 단일 BF16 라운딩을 적용해야 수치가 무너지지 않습니다 ([02-architecture-and-roadmap.md](02-architecture-and-roadmap.md#L57-L67)).
2. **6층 NoPE Gated MLA:**
   - `32`헤드, `q_lora_rank=512`, `kv_lora_rank=512`, `DH_QK=192`(`128` nope + `64` rope, RoPE 미적용 NoPE), `DH_V=128`, 시그모이드 출력 게이트를 사용합니다.
   - 비압축 KV(`120 KiB/tok`)는 262K에서 30 GiB로 폭발하므로 **`576`차원 잠재 KV(`6.75 KiB/tok`)** 유지 + 디코드 시 $W_{UK}/W_{UV}$ 행렬 흡수(`Q8RowMajor` 32×128×512)가 필수입니다.
3. **전 층 48사이트 Raon-mHC:**
   - 4-스트림 잔차(`[N, 4, 1536]`)를 평탄화(`6144`)해 `[17, 6144]`로 투영하고 `4×3` 헬메르트 기저(Helmert basis)로 이중확률 근사 혼합 행렬 $H \in \mathbb{R}^{4\times 4}$를 **전 과정 FP32**로 계산합니다.
4. **24층 Per-Layer Embeddings (PLE):**
   - `[259840, 24×256]`(`1.60B` 파라미터, `model.q4nx` 기준 **`1,796.01 MB`**) 랜덤 룩업 테이블과 각 층 말단 `gelu_tanh` 게이트(`gate [256, 1536]`, `projection [1536, 256]`)가 매 층 직후 4-스트림 전체에 결합됩니다.

### 2.2 [계층 2] AMD XDNA 2 (`aie2p` / `npu2`) 하드웨어의 물리적 한계

| 하드웨어 제약 | 실제 스펙 vs Raon 요구량 | NPU 완전 이전이 막힌 직접 이유 |
|---|---|---|
| **연산 타일 L1 데이터 SRAM** | **64 KiB / 타일** vs RDA 1헤드 `[128,128]` FP32 = **64.0 KiB** | 상태 1헤드가 타일 L1을 **100% 점유**해 `alpha[128]`, 청크 버퍼, 더블 버퍼링 공간이 0 B 남음. MemTile L2도 전체 **4.0 MiB**뿐이라 18층 상태(**18.0 MiB**) 상주 불가 → 층별 DDR 왕복 필수 ([01-research-baseline.md](01-research-baseline.md#L98-L132)) |
| **연산 타일 프로그램 메모리 (`.text`)** | **16,384 B / 타일** vs `raon_decode_gemv` `core_0_2.elf` = **15,600 B (95.2%)** | 디코드 `mode 0..5` 통합만으로 여유가 **784 B**뿐. 단일 디코드 컨텍스트에 RDA·mHC·PLE 커널 코드를 추가할 물리 공간 자체가 부족 ([06-v3-optimization-plan.md](06-v3-optimization-plan.md#L235)) |
| **행렬 정렬·정밀도 예외** | `mhc.phi [17,6144]`, `rda.f_b [2048,128]`, `b/w_proj [16,1536]` | `17`·`16`은 32/64 타일 비정렬, `f_b` `In=128`은 `Q4_K` 슈퍼블록(`256`) 미달 + 감쇠/라우팅 FP32 정밀도 필수 ([01-research-baseline.md](01-research-baseline.md#L111-L125)) |
| **대형 룩업 테이블 비적합** | `PLE table` `1,796 MB` + `embed_tokens` `449 MB` | 토큰당 수 KB만 랜덤 룩업하므로 NPU BO 적재 대신 OS `read-only mmap`이 필수 ([06-v3-optimization-plan.md](06-v3-optimization-plan.md#L44)) |
| **Shim DMA 10-bit Wrap & BO 한계** | `size[1] <= 1024` (최대 `65,536` tok) | 단일 디스패치로는 `262K` MLA 프리필 불가, 32-bit 오프셋 오버플로 및 5 GiB 단일 BO 폭증 유발 ([05-v2-max-context-game-plan.md](05-v2-max-context-game-plan.md#L22-L25)) |

### 2.3 [계층 3] XRT 디스패치 · 컨텍스트 스위치 · 호스트 동기화 병목

- **호출 고정 오버헤드 (`72~160 µs`) 및 `hw_context` 스위치 (`~2.32 ms`):** 소형 행렬(`M=1 < 3 MB`, `M=2 < 1.5 MB`, `PLE gate/proj`)은 NPU 연산보다 XRT 디스패치 + H2D/D2H 동기 비용이 더 커서 CPU AVX-512(L3 상주)가 오히려 빠릅니다 ([06-v3-optimization-plan.md](06-v3-optimization-plan.md#L160-L169), [aie2p-launchlib README](../refs/FastFlowLM/flm-dev-kit/aie2p-launchlib/README.md#L24-L27)).
- **`NPU → CPU → NPU` 동기식 핑퐁 버블:** 매 레이어가 `mHC(CPU) → NPU GEMV → RDA(CPU) → NPU o_proj → mHC(CPU) → NPU MLP → mHC(CPU) → PLE(CPU)`로 분절되며, [`xrt_linear_executor.cpp`](../src/core/xrt_linear_executor.cpp#L1292-L1299)의 모든 NPU 호출이 `run.start() → wait_for_completion()` 동기 대기로 묶여 CPU 유휴 구간이 작업 관리자 NPU % 저하로 나타납니다.
- **Windows XRT `<= 4 KiB` `FROM_DEVICE` 캐시 라인 stale 버그:** `1536`-row(`3,072 B`) 출력 readback 시 `bo.sync(FROM_DEVICE, 4096, 0)`이 간헐적으로 이전 호출의 캐시 라인을 남겨 `checkpoint()/restore()` 비트 불일치를 일으켰습니다 ([`xrt_linear_executor.cpp:1254`](../src/core/xrt_linear_executor.cpp#L1254-L1264)).

### 2.4 [계층 4] `flm.exe` 호스트 런타임 인터페이스 제약

- `refs/FastFlowLM/src/common/AutoModel/automodel.cpp`의 `_shared_generate()`는 확장 모델에 대해 `flm_backend_speculation_v1::speculate()`를 호출하지 않고 **`forward(x_t)`만 1토큰씩 호출**합니다 ([06-v3-optimization-plan.md](06-v3-optimization-plan.md#L89)).
- OpenAI HTTP 멀티턴 요청마다 `flm.exe`가 `clear_context()`를 호출하므로, 엔진 자체 Prefix Tree 캐시가 없으면 매 턴 프롬프트 전체를 재프리필해야 했습니다 ([05-v2-max-context-game-plan.md](05-v2-max-context-game-plan.md#L47-L48)).

---

## 3. 현재까지의 해결 방안 및 성과 요약 (`v0.1.0` → `v0.3.0`)

전부 NPU로 옮기는 대신 **연산 강도·대역폭 비중·L1/L3 적합도에 따라 NPU+CPU를 정밀 분업**하고, 병목이 큰 축부터 커스텀 커널과 호스트 우회 기법으로 해결했습니다.

| 직면한 한계 | 채택한 해결 방안 | 핵심 구현 위치 | 실측 성과 |
|---|---|---|---|
| **비융합 호출 폭증 (~150~200회/토큰)** | Q4NX 세로 융합(`gate+up`, `q+k+v+g+f_a`, `q_a+kv_a+g(+64pad)`) + `mode 1/5` DDR Slot 1 MLP 체이닝 (**1 디스패치**) | [`xrt_linear_executor.cpp:606`](../src/core/xrt_linear_executor.cpp#L606-L629), [`qmm.cc:396`](../kernels/raon_decode_gemv/kernel/qmm.cc#L396-L439) | MLP 디코드 **2.19×** 단축 (`661.9 → 302.7 ms`) |
| **디코드 `hw_context` 전환 (`~2.7 ms`)** | 단일 `raon_decode_gemv.xclbin`에 `mode 0..5` 통합 (`noinline` 공유 헬퍼로 `15,600 B <= 16 KiB` 준수) | [`qmm.cc:360`](../kernels/raon_decode_gemv/kernel/qmm.cc#L360-L443), [`decode_gemv_aie.py`](../kernels/raon_decode_gemv/iron/decode_gemv_aie.py) | **디코드 컨텍스트 스위치 0회** |
| **장문 프리필 CPU MLA `O(L²)` & 256K 한계** | Raon 전용 `raon_mla_prefill.xclbin` (`DH_QK=192, DH_V=128`, `bfp16ebs8`, FP32 `(m,l)` 출력) + **Split-KV (`W=4096`, `G=2`)** | [`attn.cc`](../kernels/raon_mla_prefill/kernel/attn.cc), [`xrt_linear_executor.cpp:1746`](../src/core/xrt_linear_executor.cpp#L1746-L1931) | `L=4K` `133.6 → 763.0 tok/s` (**5.71×**), **262K** BO `5 GiB → 80 MiB` |
| **RDA의 64 KiB L1 한계** | CPU에서 **상태 전치(`S_T`) + Zero-`hsum` 수직 FMA WY 알고리즘(`C=16`)** + `ShortConv` 헤드 병렬화 | [`raon_model.cpp:1069`](../src/core/raon_model.cpp#L1069-L1316) | `rda_core` 프리필 **2.29×**, 디코드 **1.72×** 단축 |
| **259K `lm_head` 대역폭 37.6% 점유** | `Q8_NPU (424 MB)` → **`Q4_K (231 MB)`** 전환 (`mode 0/4` 재사용) | [`raon_model.cpp:3250`](../src/core/raon_model.cpp#L3250-L3251), [06-v3-optimization-plan.md](06-v3-optimization-plan.md#L131-L156) | `lm_head` **`6.73 → 3.41 ms`**, 지속 부하 **`+33.8%`** |
| **M=1 대역폭 천장 & `speculate()` 미호출** | `forward()` 내부 **투명 `k=1` MTP** + **`M=2` 커널(`mode 4/5`)** + **Ping-Pong RDA 섀도우 버퍼** | [`raon_model.cpp:3595`](../src/core/raon_model.cpp#L3595-L3864), [`raon_model.cpp:4271`](../src/core/raon_model.cpp#L4271-L4344) | 채택률 `75.2%`(`<tool_call> 96.8%`), `@512` **`52.10 tok/s` (+60%)** |
| **잔여 CPU 오버헤드 & 게임 CPU 간섭** | `M=1(3MB)`/`M=2(1.5MB)` 비대칭 오프로드, `T<=4` 배리어 264회 제거, Zen 5c E-코어(`RAON_GAME_MODE=1`), 내부 **Prefix Tree 캐시** | [`thread_pool.hpp`](../src/core/thread_pool.hpp), [`cpu_linear_executor.cpp`](../src/core/cpu_linear_executor.cpp), [`prefix_cache.cpp`](../src/core/prefix_cache.cpp) | `mHC -68%`, `PLE -36%`, Prefix Hit **`2,618 tok/s` (8.7×)** |
| **Windows XRT `<=4 KiB` stale readback** | `sync_decode_y` `kMinFromDeviceSyncBytes=16384` + S2MM `normal_cache` | [`xrt_linear_executor.cpp:1254`](../src/core/xrt_linear_executor.cpp#L1254-L1276) | `checkpoint()/restore()` **300/300** 비트 일치 |

---

## 4. `v0.4.0+` 추가 최적화 종합 로드맵 (3단계)

코드 감사 결과, 아직 손대지 않았거나 구조적 레버리지가 큰 **8개 개선 과제**를 **1순위(`M9`) · 2순위(`M10`) · 3순위(`M11`)**로 체계화했습니다.

| 단계 | ID | 과제명 | 주요 타깃 병목 | 난이도 / 리스크 | 기대 효과 | 선행 의존성 |
| :---: | :---: | :--- | :--- | :---: | :--- | :--- |
| **1순위** | **M9A** | **MTP 드래프트 전용 Shortlist `lm_head` (`32K~64K`)** | MTP 사이클당 259K `lm_head` (`3.41 ms`) | 낮음 / 낮음 | 사이클당 **`-2.5~2.9 ms`** (**디코드 +8~10%**, 무손실) | 없음 (즉시) |
| **1순위** | **M9B** | **Zen 5 네이티브 `AVX512_BF16` & `AVX512_VNNI`** | CPU `Q8/BF16` GEMM (`ple`+`mhc` `1.71 s @4K`) 및 `Shared-KV` | 낮음 / 낮음 | 프리필 CPU 구간 **`1.4~2×`**, 중장문 디코드 가속 | MSVC/Clang 플래그 확인 |
| **1순위** | **M9C** | **5대 CPU/H2D 마이크로 병목 제거** | `W_UV` `hsum` 16회, `Q4K M=2`, `1.04 MB` 로짓 복사, MLP `20 KB` 갭 sync, `std::vector` 힙 할당 | 매우 낮음 / 매우 낮음 | 사이클당 고정 지연·CPU 폴백·D2H/H2D 절감 | 없음 (즉시) |
| **2순위** | **M10A** | **CPU↔NPU 비동기 오버랩 & Split-KV 더블 버퍼링** | 동기식 `run.start()+wait` 핑퐁 버블 & 단일 `mla_bo_kv/o` | 중간 / 중간 | 디코드 MLP/RDA 병렬 은닉, 장문 Split-KV 패킹/병합 은닉 | XRT non-blocking split |
| **2순위** | **M10B** | **`raon_decode_gemv` v2 (`mode 2` 분리 + `mode 3` `M=2`/8-Head MLA)** | `M=2` 시 KV 캐시 **16패스 중복 읽기** + 패스당 `24.64 KB` 과다 DMA | 중간 / 중간 | 장문/`GameMode` 디코드 **KV 대역폭 2~4× 절감** + 커널 내 `argmax` 옵션 | WSL2 IRON/Peano 빌드 |
| **3순위** | **M11A** | **`aie2p-launchlib` Control-Packet 스위칭 & `pm_runtime_load`** | `16 KiB` `.text` 벽 & 프리필 `2.32 ms` 컨텍스트 스위치 | 높음 / 중~높음 | 스위치 **`2.32 ms → 26~90 µs` (26~89×)**, 다중 ELF 분리 | `launchlib` + XRT 드라이버 검증 |
| **3순위** | **M11B** | **`k > 1` 다단계 투기 디코딩 (`M=3..4`, 재귀 MTP + Prompt-Lookup)** | `k=1` (최대 `1.75 tok/cycle`) 천장 | 높음 / 중간 | 사이클당 확정 토큰 **`1.75 → 2.2~2.8`**, `<tool_call>`/RAG 급가속 | M9A/M10B 또는 L1 K-tiling |
| **3순위** | **M11C** | **선택 과제: `PLE Q4` 경량화 · 32타일 V-분할 NPU RDA · `HRX`/`runlist`** | 디스크/RAM `3.2 GB`, 콜드 `rda_core`, SDK 전환 | 중~높음 / 중간 | 용량 `-900 MB`, 콜드 `rda_core` NPU화, SDK 정합 | 필요 시 선택 착수 |

---

## 5. [1순위 · `M9`] 즉시·고ROI C++/호스트 디코드·프리필 가속

커스텀 `.xclbin` 재컴파일 없이 순수 C++20/AVX-512/XRT 호스트 수정만으로 **가장 빠르게 체감 성능을 끌어올리는 트랙**입니다.

### 5.1 `M9A` — MTP 드래프트 전용 Shortlist `lm_head` (Top-32K~64K 어휘)

* **발견된 병목 ([`raon_model.cpp:3404-3411`](../src/core/raon_model.cpp#L3404-L3412)):**
  * `RaonModel::mtp_predict_next_token()`은 매 투기 사이클마다 `259,840` 전체 어휘에 `lm_head_q4k_`(`230.74 MB`)를 실행해 **오직 `argmax` 1토큰**만 추출합니다.
  * 그 결과 MTP 사이클당 `lm_head` 비용만 **`3.41 ms` (MTP) + `3.56 ms` (Target `M=2`) = `~7.0 ms`**로 전체 디코드 시간의 약 20%를 차지합니다.
* **설계 방안:**
  1. **Shortlist 구축 (`K = 32,768` 또는 `65,536`, `1,024` 배수 정렬):** `CLIcK`, `IFBench`, 한국어/영어 위키·코드·RPG 대화 코퍼스에서 **고빈도 토큰 + 모든 제어/특수/ASCII/XML 구문 토큰**(`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<function=`, `<parameter=`, EOS `259200`/`259202` 등)을 우선 포함한 Top-`K` 인덱스 테이블 `shortlist_to_vocab[K]`를 생성합니다.
  2. **가중치 로딩 전략 (하위 호환성 유지):**
     * **방안 A (무포맷 변경 런타임 추출, 우선 권장):** 기존 `model.q4nx` 포맷을 건드리지 않고, `RaonModel::load()` 또는 `prepare_weights_for_executor()` 시점에 `lm_head_q4k_`에서 Top-`K` row 블록(32행 단위 Q4NX 블록 또는 고정 블록 인덱스)만 추려 작은 `Q4K` 버퍼(`~28.9 MB @32K` 또는 `~57.7 MB @64K`)를 생성해 NPU `decode_gemv` `mode 0`로 실행합니다. *(참고: 32행 블록 단위 정렬을 맞추면 블록 단위 `memcpy`만으로 재양자화 없이 즉시 추출 가능하며, 32행 블록 1,024개 = 32,768행에 최대 32K~64K의 빈도 상위 블록을 매핑 가능)*
     * **방안 B (`convert_q4nx.py` 옵션 패킹):** `mtp_shortlist_ids` (`uint32[K]`)와 행 정렬된 `mtp_lm_head.q4k`를 별도 텐서로 패킹해 `32K` 내 토큰 밀도를 100% 최적화합니다.
  3. **무손실 보장:** 드래프트가 Shortlist 밖 토큰을 놓치더라도 `step_2_tokens()`의 Target 검증은 항상 전체 `259,840` 어휘에서 수행되므로 **출력 분포와 정확도는 100% 무손실**입니다.
* **사전 검증 게이트 (Gate 1):** [`scripts/eval_mtp_acceptance.py`](../scripts/eval_mtp_acceptance.py)에 Top-`32K` / `64K` Shortlist 마스킹 시뮬레이션을 추가해 `overall` 채택률(`75.16%`) 하락이 **`<= 1.0 pp`** 이내인지 확인 후 C++ 구현으로 진입합니다.
* **기대 효과:** MTP `lm_head` 지연 **`3.41 ms → 0.45~0.90 ms`** (`-2.5~2.9 ms/cycle`), 전체 디코드 속도 **+8~10% 즉시 향상** (오프라인 `~50+ tok/s`, 라이브 `~47+ tok/s` 가시권).

### 5.2 `M9B` — Zen 5 네이티브 `AVX512_BF16` & `AVX512_VNNI` 가속

* **발견된 병목 ([`CMakeLists.txt:81`](../CMakeLists.txt#L81), [`avx512_math.hpp`](../src/core/avx512_math.hpp)):**
  * XDNA 2(`npu2`) 탑재 APU(Ryzen AI 300/400/Max)는 **100% Zen 5 / Zen 5c 코어**이므로 `AVX512_BF16` 및 `AVX512_VNNI` 명령어를 하드웨어로 지원합니다.
  * 그러나 현재 [`CMakeLists.txt`](../CMakeLists.txt#L81-L83)는 기본 `/arch:AVX512`만 사용하며 `src/core/` 전체에서 `_mm512_dpbf16_ps`, `_mm512_cvtneps_pbh`, `_mm512_dpbusd_epi32` 사용이 **0건**입니다.
* **구현 대상 3대 경로:**
  1. **`pack_f32_16_to_bf16_rne_v` ([`avx512_math.hpp:21`](../src/core/avx512_math.hpp#L21-L26)):** 6개 정수 RNE 에뮬레이션 명령어를 단일 하드웨어 명령 **`_mm512_cvtneps_pbh`**(및 32원소 쌍 `_mm512_cvtne2ps_pbh`)로 대체.
  2. **`compute_q8_rowmajor_block` ([`cpu_linear_executor.cpp:31`](../src/core/cpu_linear_executor.cpp#L31-L165)):** `mhc.phi`, `ple_gate`, `ple_proj`, `rda.f_b_proj`에서 `int8 → fp32` 언팩 후 FMA 대신, 32-요소 그룹별 입력 벡터를 동적 `int8` 양자화해 **`_mm512_dpbusd_epi32` (`64 int8 MAC/cycle`)** 적용 (`L=4096` 기준 `ple 933 ms + mhc 777 ms = 1.71 s`, 전체 프리필의 ~31% 타깃). *(단, `mhc.phi` 등 정밀도 민감 텐서는 cos 검증을 통해 적용 여부 분리)*
  3. **`compute_bf16_f32_block` ([`cpu_linear_executor.cpp:167`](../src/core/cpu_linear_executor.cpp#L167-L268)) & CPU Shared-KV MLA Decode ([`raon_model.cpp`](../src/core/raon_model.cpp)):** BF16→FP32 언팩 대신 **`_mm512_dpbf16_ps` (`32 BF16 MAC/cycle`, 이론 2× 처리량)** 적용.
* **컴파일러 호환성 주의:** Windows MSVC의 `/arch:AVX512`에서 `__AVX512BF16__`/`__AVX512VNNI__` 인트린식이 기본 허용되는지 또는 별도 TU/CPUID 런타임 디스패치(`__cpuidex`) 가드가 필요한지 빌드 단계에서 먼저 확인하고, 비지원 CPU 환경에서도 크래시하지 않도록 CPUID 폴백을 유지합니다.

### 5.3 `M9C` — 코드 감사에서 발견된 5대 CPU/H2D 마이크로 병목 제거

| # | 파일 및 위치 | 현재 코드의 비효율 | 수정 방안 | 기대 이득 |
|---|---|---|---|---|
| **1** | [`raon_model.cpp:1705-1715`](../src/core/raon_model.cpp#L1705-L1715), [`3750-3770`](../src/core/raon_model.cpp#L3750-L3770) | NPU MLA Decode 후 `W_UV` 투영 시 16개 그룹마다 **`hsum_f32_v`를 16회 호출**하고 출력 게이트 `sigmoid_f32`도 **스칼라** 실행 | 그룹 내 `acc`에 `sc` 곱을 누적해 row당 `hsum` **16→1회**로 축소, 128채널 출력 게이트에 `sigmoid_f32_avx512` 벡터화 적용 | `W_UV` CPU 후처리 지연 크게 감소 |
| **2** | [`cpu_linear_executor.cpp:270-366`](../src/core/cpu_linear_executor.cpp#L270-L366) | `compute_q4k_pblock_range`에 **`M=2` 가중치 재사용 미구현**(`Q8`/`BF16`만 구현됨) + 매 슈퍼블록 `s/m` 디인터리빙 스칼라 루프 | `m_tokens >= 2` 전용 `2-token` 블록 경로 추가(`Default` `< 1.5 MB` 및 `mtp.eh_proj` 가속) + SIMD scale unpack | `Default` CPU Q4_K 폴백 트래픽 50% 절감 |
| **3** | [`raon_model.cpp:3842-3843`](../src/core/raon_model.cpp#L3842-L3843) | `step_2_tokens` 종료 시 `m2_logits_buf_`에서 `logits_buf_`·`shadow_logits`로 **`1.04 MB` (`2 × 259,840 × 2 B`) 매 사이클 `memcpy`** | `step_2_tokens` 전용 버퍼가 아닌 `logits_buf_` / `shadow_logits` 포인터 기반 직접 쓰기 또는 스왑(zero-copy) | 사이클당 `1.04 MB` 메모리 복사 제거 |
| **4** | [`xrt_linear_executor.cpp:1355-1398`](../src/core/xrt_linear_executor.cpp#L1355-L1398) | `execute_decode_mlp(_m2)_locked`에서 `slot0`(입력 `3~6 KB`)과 `slot1` 헤더(`64 B`, offset `24,640 B`) 사이의 **빈 20 KB 갭까지 묶어 `28 KB` H2D sync** | `decode_bo_x`에 Pass 2 `slot1` 헤더(`M=1`, `M=2`)를 별도 오프셋에 정적 프리라이트하거나 2회 분할/인접 슬롯화해 **4~8 KB**만 sync | 24층 MLP 합산 사이클당 `~480 KB` H2D 절감 |
| **5** | [`raon_model.cpp:1724-1725`](../src/core/raon_model.cpp#L1724-L1725) | `kv_len > 2048` CPU Shared-KV MLA 폴백 진입 시 매번 **`std::vector<float>` 힙 할당** 수행 | `RaonModel` 멤버 재사용 스크래치 버퍼(`mla_shared_q_abs_buf_` 등)로 치환 | 장문 디코드 중 힙 할당·페이지 폴트 제거 |

### 5.4 `M9` 완료 기준 (Exit Criteria)
- `raon_core_test.exe` 전수 통과 (`ALL RAON_CORE C++ TESTS PASSED`), Python BF16 오라클 및 `GameMode 64/64` 정확 일치 유지.
- `M9A` Shortlist 적용 시 `CLIcK-25` / `CLIcK-100` 정확도 하락 `0` (이론상 완전 무손실) 및 `eval_mtp_acceptance.py` 채택률 실측 기록.
- `raon_core_test.exe --bench` & 라이브 `flm.exe serve` A/B 측정으로 `M8` 대비 `Default`/`GameMode` 디코드·프리필 향상 수치 확정.

---

## 6. [2순위 · `M10`] 비동기 파이프라이닝 & `mode 3` `M=2`/8-Head NPU MLA Decode

`M9`로 단일 연산과 호스트 효율을 극대화한 뒤, **`NPU ↔ CPU` 직렬 대기 버블**과 **장문/GameMode MLA 디코드의 16패스 중복 KV 스트리밍 병목**을 해소하는 트랙입니다.

### 6.1 `M10A` — CPU↔NPU 비동기 오버랩 & Split-KV 더블 버퍼링

* **현재 구조 ([`xrt_linear_executor.cpp`](../src/core/xrt_linear_executor.cpp)):**
  * 모든 `execute_*_locked`가 `run.start(); flm::npu::wait_for_completion(...);`으로 즉시 블로킹합니다.
  * `mla_bo_kv` / `mla_bo_o`([`xrt_linear_executor.cpp:958-960`](../src/core/xrt_linear_executor.cpp#L958-L960))가 단일 버퍼이므로 Split-KV 프리필 시 `CPU 패킹 → NPU 실행 → CPU Softmax 병합`이 완전 직렬화됩니다.
* **비동기 실행기 인터페이스 확장 ([`linear_executor.hpp`](../src/core/linear_executor.hpp), [`xrt_linear_executor.hpp`](../src/core/xrt_linear_executor.hpp)):**
  * `AsyncToken` 핸들 기반 `start_linear_q4k(...)` / `start_linear_q4k_decode_mlp(...)` / `wait_npu(...)` 추가 (`CpuAvx512LinearExecutor`는 즉시 실행 후 no-op wait).
* **데이터 의존성이 없는 4대 오버랩 구간:**
  1. **Decode 시작부 (`embed + PLE`):** NPU가 `ple_emb_proj` (`6144×1536`)를 실행하는 동안, CPU가 **`ple_table` (`mmap`) 행 룩업**(`24×256` 페이지 폴트/DRAM 읽기)을 동시 수행.
  2. **Decode RDA 18층 (`qkvgf_a_proj` ∥ `b_w_proj`):** NPU가 `qkvgf_a_proj` (`8320×1536`)를 실행하는 동안, 입력 `branch_in`이 이미 준비되어 있으므로 CPU가 **`b_w_proj` (`branch_in @ [32, 1536]`)** 를 병렬 계산.
  3. **Decode MLP 24층 & RDA `o_proj` (`H_res @ stream` 은닉):** NPU가 `decode_mlp` (24층 × `~0.40 ms` = **`~9.6 ms/cycle`**) 또는 `o_proj`를 도는 동안, CPU가 **`mHC` 라우팅의 `H_res @ stream` 항**(branch 출력과 완전히 독립!)을 미리 계산해 두고 `wait_npu()` 직후 `+= h_post * branch_out`만 가산.
  4. **Prefill Split-KV (`8K~256K`) 더블 버퍼링:** `mla_bo_kv[2]` 및 `mla_bo_o[2]` 2-슬롯 Ping-Pong 구성을 도입해([05-v2-max-context-game-plan.md](05-v2-max-context-game-plan.md#L52) 미구현 항목 완성), **NPU가 윈도우 $w$ 실행 중 CPU가 윈도우 $w+1$ KV 패킹 + 윈도우 $w-1$ Softmax 병합을 병렬 수행**.

### 6.2 `M10B` — `raon_decode_gemv.xclbin` v2 (`mode 2` 분리 + `mode 3` `M=2`/8-Head MLA Decode)

* **코드 감사로 발견한 결정적 장문 디코드 병목:**
  1. [`qmm.cc:225`](../kernels/raon_decode_gemv/kernel/qmm.cc#L225)에서 `mode 3`은 `kMlaHeadsPerPass = 4` × **8패스**로 동작하므로 **토큰당 전체 잠재 KV 캐시를 DRAM에서 8번 반복 스트리밍**합니다.
  2. 더 심각하게도 [`raon_model.cpp:3728-3731`](../src/core/raon_model.cpp#L3728-L3731)의 `step_2_tokens` (`M=2` MTP 검증)는 `mla_decode_attention`을 **`ok0`, `ok1` 두 번 순차 호출**합니다. 즉 MTP 사이클당 **KV 캐시를 무려 16번(8패스 × 2토큰)**이나 읽고 있습니다.
  3. [`xrt_linear_executor.cpp:393-397`](../src/core/xrt_linear_executor.cpp#L393-L397)의 `build_mla_decode_seq`는 패스당 실제 입력이 `32 + 4 × 576 = 2,336 BF16 (4.67 KB)`뿐인데 매 패스 `kDecodeGemvSlotBf16 = 12,320 BF16 (24.64 KB)` 전체(8패스 합계 `197 KB`)를 DMA 전송하고 있습니다.
  * *결과:* `@ctx=2048`에서 NPU MLA가 CPU `run_mla_batch(2)`(KV 1회 읽기)에 밀려 `Default min_kv=32768`에 묶였고, `GameMode`에서도 `@512 48.67 → @2048 39.46 tok/s`로 하락했습니다.
* **해결 설계 (`16 KiB` `.text` 예산 재분배):**
  1. **레거시 `mode 2` (`Q8_NPU`) 제거로 `.text ~2.5~3.0 KiB` 회수:**
     * `v0.3.0` 기본 모델은 `Q4_K lm_head`이며, 기존 `Q8_NPU` 체크포인트 지원용으로는 이미 단독 [`raon_lm_head_q8.xclbin`](../kernels/raon_lm_head_q8/)이 존재합니다.
     * [`qmm.cc`](../kernels/raon_decode_gemv/kernel/qmm.cc#L135-L217)에서 `_Q80_4groups_x_bf16`과 `run_q8_decode_mode`를 제거하면 현재 `15,600 B`(`16,384 B` 중 여유 `784 B`)인 `.text`에서 **`~2.5~3.0 KiB` 여유**를 확보합니다. *(호스트 `XrtNpuLinearExecutor`는 `Q8_NPU lm_head`가 들어올 때만 `raon_lm_head_q8.xclbin`으로 자동 폴백)*
  2. **`mode 3` `M=2` 공유-KV MLA Decode (및/또는 8-Head 4패스):**
     * **핵심 아이디어:** 동일한 KV 스트림 `k0..k3` (`[4, 576]` BF16)를 L1에 1번 읽어와 **`tok0`과 `tok1`의 쿼리 `q0`, `q1`에 동시 내적**합니다.
     * L1 메모리(`.bss` `mla_o_acc`) 제약(`4 heads × 512 × 4 B = 8 KiB`) 내에서:
       - **옵션 1:** 패스당 `2헤드 × 2토큰` (`mla_o_acc` 동일 `8 KiB`, 16패스 → 2토큰 합산 패스 수 동일, 또는 `mla_o_acc`를 BF16 `4 heads × 2 tokens × 512 × 2 B = 8 KiB`로 유지해 **8패스만으로 `M=2` 완료 = KV 트래픽 정확히 50% 절감**).
       - **옵션 2:** `M=1`에서도 `mla_o_acc`를 BF16 또는 재사용해 **8헤드 × 4패스**로 확장(KV 트래픽 추가 50% 절감).
     * 부가 정리: `build_mla_decode_seq` 패스당 `x` DMA 크기를 `kDecodeGemvSlotBf16`에서 실제 `q` 크기(`32 + heads_per_pass * 576` BF16)로 축소.
  3. **(선택) 커널 내 `argmax` 축약 모드:** MTP 드래프트(또는 그리디 디코드) 시 각 컬럼이 담당 `128` 로짓 중 로컬 `(max_val, max_idx)`만 반환하면 D2H 동기/복사가 **`520 KB → 256 B` (`32코어 × 8 B`)**로 축소됩니다.
* **재보정 및 Exit Criteria:**
  * `RAON_MLA_DECODE_NPU_MIN_KV`를 `Default`와 `GameMode` 모두에서 재스윕(`512 / 1024 / 2048 / 4096 / 8192`).
  * 단위 정합성 `cos >= 0.999`, `300+`회 연속 NPU 디스패치 ERT 행/타임아웃 0건, `@ctx=2048..16384` 장문 디코드 속도 향상 실측 검증.

---

## 7. [3순위 · `M11`] `aie2p-launchlib` 스위칭 · 다단계 투기(`M=3..4`) · 장기 확장

단일 ELF `16 KiB` 한계와 `k=1` 투기 천장(`<= 1.75 tok/cycle`) 자체를 구조적으로 돌파하는 장기 고도화 트랙입니다.

### 7.1 `M11A` — `aie2p-launchlib` Control-Packet 스위칭 & `pm_runtime_load`

* **근거 자산 ([`refs/FastFlowLM/flm-dev-kit/aie2p-launchlib/README.md`](../refs/FastFlowLM/flm-dev-kit/aie2p-launchlib/README.md)):**
  * XRT `hw_context` 전환 비용: Windows Krackan `8×4` 기준 **`2,321 µs`** vs `aie2p-launchlib` **warm full switch `89.7 µs` (`26×`)**, **program-only switch `26.2 µs` (`89×`)**.
  * Windows 안정성 검증 완료: **`0.95M`회** checked launch (1~1000 runlist, 최대 16.8 MB 버퍼)에서 **오출력 0건, 행 0건**.
* **적용 대상 2축:**
  1. **디코드 16 KiB `.text` 한계 근본 해소 (Program-Only Switch):** Floorplan(BD·락·라우팅)을 공유하는 특화 ELF들을 분리(`q4k_gemv_m1_m2.elf`, `mla_decode_8head_m2.elf`, 향후 `rda_step.elf` 등)하여 **단일 `hw_context` 안에서 `26 µs` 비용으로 교체 실행** → 커널당 16 KiB 전체를 단일 연산 최적화(더 깊은 언롤, 3-limb 정확도/속도 튜닝, 커널 내 argmax)에 온전히 사용 가능.
  2. **프리필 `mm_rtm2_glu ↔ raon_mla_prefill` 워밍 스위칭:** 16K~256K Split-KV 프리필에서 반복되는 컨텍스트 스위치 비용을 `2.32 ms → ~90 µs` (`26×`)로 절감.
* **주의 및 리스크 관리:** `aie2p-launchlib` 문서에 명시된 **단일 `hw_context` 독점 규칙**(`launch::Session`의 `max_gap` 체크로 idle gap 또는 타 프로세스 개입 후 자동 `cold` 리셋)과 Windows XRT/드라이버 버전 요구사항(`>= 2.21.0`)을 반드시 준수해야 합니다.

### 7.2 `M11B` — `k > 1` 다단계 투기 디코딩 (`M=3..4`, 재귀 MTP + Prompt-Lookup)

* **목적:** 현재 `k=1`(`M=2`)의 이론 상한인 `2.0 tok/cycle`(실측 `1.75 tok/cycle`)을 넘어 메모리 대역폭 바운드인 XDNA 2 디코드 효율을 극대화합니다.
* **2트랙 드래프트 전략:**
  1. **재귀적 `Raon1NanoMTP` `k=2` (`1층` 2회 실행):** 1차 드래프트 `d_{t+1}`의 임베딩과 MTP 1층 hidden을 재입력해 `d_{t+2}`까지 초안 생성 (`~2~3 ms` 추가 vs 타깃 백본 1회 스킵 이득).
  2. **Zero-Cost Prompt-Lookup / N-gram 하이브리드:** 로컬 RAG 원문 인용, `<tool_call>` XML/JSON 골격, RPG 반복 지명/대화에서 최근 컨텍스트 N-gram 매칭이 적중하면 MTP 계산 없이 즉시 `k=2~3` 초안을 공급.
* **L1 SRAM 및 엔진 제약 해결:**
  * `raon_decode_gemv`에서 `M=3..4` 입력을 한 번에 받으면 `K=6144`인 `mlp_down` 입력이 `4 × 6144 × 2 B = 48 KiB`로 64 KiB 타일 L1을 초과합니다(`K=1536`은 `12 KiB`로 여유).
  * 따라서 **`K=1536` 투영은 네이티브 `M=3..4` 커널**로 처리하고, **`mlp_down (K=6144)`은 K-타일링 또는 `2 × M=2` 분할**로 처리하거나 `M11A` 분리 ELF로 L1 여유를 확보해 수용합니다.
  * `RaonModel`의 RDA Ping-Pong 섀도우 버퍼를 `k`-스텝 롤백 링(`step 0..k` 상태 체크포인트)과 다중 토큰 룩어헤드 큐로 확장해 `flm.exe`의 `forward()` 1토큰 인터페이스를 그대로 유지합니다.
* **선행 Gate 1:** `eval_mtp_acceptance.py` 확장으로 `k=2` 재귀 MTP + Prompt-Lookup 합산 기대 확정 토큰(`E[tokens/cycle] >= 2.2`)을 먼저 실측한 뒤 커널 구현에 착수합니다.

### 7.3 `M11C` — 선택적 장기 과제 (수요에 따라 순차 착수)

1. **`PLE table` 4-bit(`Q4_0`/`Q4_K`) 경량화 옵션:** 현재 `model.q4nx`(`3,215 MB`)의 **55.9%(`1,796 MB`)**가 `PLE table (Q8_0)`입니다. 16 GB RAM 및 초경량 배포용으로 `--ple-quant q4_0` 옵션을 추가하면 모델 전체 크기를 **`~2.3 GB` (`-900 MB`)**로 축소할 수 있습니다(`CLIcK-100` / `IFBench` 품질 회귀 A/B 통과 시 채택).
2. **32타일 V-분할 `raon_rda_wy_prefill.xclbin`:** [01-research-baseline.md](01-research-baseline.md#L131)에서 도출한 **V-차원 2분할(`[64, 128]` FP32 = `32 KiB/타일 × 32타일`, 4×8 어레이 100% 가동)**로 콜드 `rda_core`(`L=4096` `1,147 ms`)를 NPU로 이전합니다. 현재 프리필(`763~885 tok/s`, Prefix Hit `2,618 tok/s`)이 충분히 빠르므로 콜드 장문 또는 `GameMode` E-코어 프리필 강화가 필요할 때 진행합니다.
3. **`HRX` 런타임 (`HrxLinearExecutor`, `FLM_USE_HRX`) & `xrt::runlist` 연동:** [`raon_extension.cpp:416`](../src/extension/raon_extension.cpp#L416)의 `FLM_USE_HRX` 분기를 완성해 FastFlow-SDK HRX 백엔드 및 [`npu_utils_xrt.hpp:497`](../refs/FastFlowLM/src/include/npu_utils/npu_utils_xrt.hpp#L497)의 `xrt::runlist` 기반 다중 연산 배치 제출을 지원합니다.
4. **명시적 비대상 (Non-Goal):** `Default` 모드에서 Radeon iGPU를 동원한 NPU+iGPU 이기종 병렬화는 가능할 수 있으나, 본 프로젝트의 핵심 시나리오인 **게임 병행 모드(`RAON_GAME_MODE=1`)에서는 iGPU 자원을 게임에 온전히 양보**해야 하므로 제외합니다.

---

## 8. 단계별 실행 체크리스트 (진행 트래커)

하나씩 순차 구현할 때 각 마일스톤의 상태와 통과 기준을 여기에 갱신합니다.

| 순서 | ID | 마일스톤 | 핵심 산출물 / 변경 파일 | 검증 명령 & 통과 기준 | 상태 |
| :---: | :---: | :--- | :--- | :--- | :---: |
| 1 | **M9C** | 5대 CPU/H2D 마이크로 병목 제거 | `raon_model.cpp`, `cpu_linear_executor.cpp`, `xrt_linear_executor.cpp` | `raon_core_test.exe --bench` PASS, 64/64 일치, H2D/CPU 구간 단축 확인 | **`완료`** |
| 2 | **M9B** | Zen 5 `AVX512_BF16` & `AVX512_VNNI` | `avx512_math.hpp`, `cpu_linear_executor.cpp`, `raon_model.cpp` | `cos >= 0.9999`, `ple`/`mhc`/`Shared-KV` 구간 단축 실측 | **`완료`** |
| 3 | **M9A** | MTP 전용 Shortlist `lm_head` (`32K~64K` / `96K` Super-BPE + Context Overlay) | `eval_mtp_acceptance.py`, `linear_executor.hpp`, `xrt_linear_executor.hpp/.cpp`, `raon_model.hpp/.cpp`, `test_raon_core.cpp` | Gate 1 채택률 하락 `<= 1.0 pp` (`-0.95 pp` @`98,304`), `raon_core_test` 전 모드 `+7.9~12.4%+` | **`완료`** |
| 4 | **M10A** | CPU↔NPU 비동기 오버랩 & Split-KV 더블 버퍼링 | `linear_executor.hpp`, `xrt_linear_executor.hpp/.cpp`, `raon_model.cpp`, `test_raon_core.cpp` | `300+` 연속 디스패치 무결성, `Split-KV 64K/262K -23~26% (1.30~1.35x)` | **`완료`** |
| 5 | **M10B** | `raon_decode_gemv` v2 (`mode 3` `M=2`/8-Head MLA) | `kernels/raon_decode_gemv/`, `xrt_linear_executor.cpp`, `raon_model.cpp` | `.text <= 16,384 B`, 장문/`GameMode` `@2K..16K` 대폭 가속, 300+ 안정성 | **`완료`** |
| 6 | **M11A** | `aie2p-launchlib` Control-Packet 스위칭 | `kernels/raon_switches/`, `raon_npu_switch.hpp`, `xrt_linear_executor.cpp`, `qmm.cc` | `prefill_switch=true` 기본 탑재, 1,024+1,024 runlist PASS, `L=512..4096 +17.1~23.4%` | **`완료`** |
| 7 | **M11B** | `k > 1` 다단계 투기 (`M=3..4` Gate 1 + Prompt-Lookup) | `eval_mtp_acceptance.py`, `raon_model.hpp/.cpp`, `test_raon_core.cpp` | Gate 1 `E<2.2`(`2.03`)→재귀 `M=3..4` 보류, 무비용 `PL(n=4,k=1)` 편입 PASS | **`완료 (Gate 1 판정 + PL)`** |
| 8 | **M11C** | 선택 과제 (`PLE Q4` / V-분할 RDA Gate / `xrt::runlist` + `HRX`) | `q4nx_packing.py`, `convert_q4nx.py`, `raon_q4nx.*`, `raon_model.*`, `xrt_linear_executor.*`, `CMakeLists.txt` | `PLE Q4 -898 MB` & `CLIcK-100 53.0%>=51.0%`, `runlist MLP -14.4~16.0%`, V-분할 RDA 보류, `FLM_USE_HRX` 이식성 확보 | **`완료`** |

---

## 9. `M9C` 실측 결과 (5대 CPU/H2D 마이크로 병목 제거)

### 9.1 구현 내역
1. **`W_UV` 투영 벡터화 (`project_w_uv_gated_1tok` / `project_w_uv_gated_2tok`):** [`raon_model.cpp`](../src/core/raon_model.cpp) 내 4개 `W_UV` 경로의 그룹별 `hsum_f32_v`를 row당 `16→1회`로 통합하고, `sigmoid_f32_avx512` + `round_f32_16_bf16_v` + `pack_f32_16_to_bf16_rne_v` 벡터화 출력 게이트로 치환.
2. **CPU `Q4_K` `M=2` 가중치 재사용 & SIMD 스케일 언팩:** [`cpu_linear_executor.cpp`](../src/core/cpu_linear_executor.cpp)에 `compute_q4k_pblock_range_2tok`·`convert_bf16_to_f32_avx512`·SIMD `S/M`/`sg/mg` 디인터리빙 및 인터리브 BF16 저장 적용.
3. **`1.04 MB` `M=2` 로짓 복사 제거 (`linear_q4k_m2_split`):** [`linear_executor.hpp`](../src/core/linear_executor.hpp), [`xrt_linear_executor.hpp`](../src/core/xrt_linear_executor.hpp), [`raon_model.cpp`](../src/core/raon_model.cpp)에서 `m2_logits_buf_` 제거 후 `logits_buf_`와 `spec_.shadow_logits`에 직접 기록.
4. **MLP `slot1` 20 KB 빈 갭 H2D sync 제거 (`sync_decode_mlp_x_locked`):** [`xrt_linear_executor.cpp`](../src/core/xrt_linear_executor.cpp)에서 `decode_slot1_hdr_` 캐싱(`mode 3` MLA Decode 실행 시에만 무효화)으로 매 MLP 호출 시 `slot0`만 sync.
5. **CPU Shared-KV MLA 힙 할당 제거:** [`raon_model.hpp`](../src/core/raon_model.hpp) 및 [`raon_model.cpp`](../src/core/raon_model.cpp)의 `kv_len > 2048` 경로에 재사용 스크래치 버퍼(`mla_shared_*_buf_`) 적용.

### 9.2 정합성 및 벤치마크 비교 (`Pre-M9C` vs `Post-M9C`, 동일 기기 실측)
- **정합성 전수 통과 (`ALL RAON_CORE C++ TESTS PASSED`):**
  - CPU 전용 suite: `L=28` (`top1=171038 == oracle`, WY vs Serial `cos=0.999552`), `L=512` (`top1=626`, `cos=0.999956`), `checkpoint()/restore()` 10회 비트 일치 PASS.
  - NPU `Default` & `RAON_GAME_MODE=1` suite: 전 유닛 `cos` 기준 유지, `GameMode` `64/64` 정확 일치, **318회 연속 NPU 디스패치** PASS.
- **CPU `Q4_K` 단위 커널 및 E2E 비교:**

| 측정 항목 | `Pre-M9C` | `Post-M9C` | 변화 |
|---|---:|---:|---|
| **CPU `Q4_K` `M=512` `mlp.gate_up` (`Default` / `GameMode`)** | `146.58` / `189.72 ms` | **`72.94`** / **`93.52 ms`** | **2.01× / 2.03× 가속** |
| **CPU `Q4_K` `M=2` `rda.qkvgf_a` (`Default` / `GameMode`)** | `0.2687` / `0.4334 ms` | **`0.1269`** / **`0.1849 ms`** | **2.12× / 2.34× 가속** |
| **CPU `Q4_K` `M=2` `mla.q_b` (`Default` / `GameMode`)** | `0.1032` / `0.1411 ms` | **`0.0369`** / **`0.0518 ms`** | **2.80× / 2.72× 가속** |
| **`Default` Decode `32tok @ctx=512`** | `623.98 ms` (`51.28 tok/s`) | **`621.51 ms` (`51.49 tok/s`)** | `h2d 1.144 → 1.074 ms`, `mla_attn 72.48 → 68.53 ms` |
| **`GameMode` Decode `32tok @ctx=512`** | `658.58 ms` (`48.59 tok/s`) | **`645.33 ms` (`49.59 tok/s`)** | **`+2.1%`**, `mla_attn 93.72 → 82.25 ms`, `h2d 1.886 → 1.538 ms` |
| **`GameMode` Decode `32tok @ctx=2048`** | `798.74 ms` (`40.06 tok/s`) | **`782.29 ms` (`40.91 tok/s`)** | **`+2.1%`**, `mla_attn 251.20 → 242.96 ms`, `h2d 2.204 → 2.066 ms` |
| **`Default` Prefill `L=28` / `L=128`** | `332.92` / `667.72 tok/s` | **`357.98`** / **`753.94 tok/s`** | **`+7.5%` / `+12.9%`** |

---

## 10. `M9B` 실측 결과

- **핵심 구현 요약**:
  1. `src/core/avx512_math.hpp`: MSVC `/arch:AVX512` 환경에서 로드 시점 `__cpuidex` + `_xgetbv(0)` 기반 `zen5_cpu_features()`를 전역 캐싱(`detail::g_zen5_cpu_features`, 핫 루프 내 TLS/magic-static 가드 제거)하고, `RAON_DISABLE_ZEN5_ISA=1` A/B 토글을 추가했다. 하드웨어 RNE 변환 `_mm512_cvtneps_pbh` / `_mm512_cvtne2ps_pbh` 및 `_mm512_dpbf16_ps` 헬퍼(`dpbf16_32_v`)를 연결했다.
  2. `src/core/cpu_linear_executor.cpp`: `compute_q8_rowmajor_block_vnni()`(`_mm512_dpbusd_epi32`, `m_tokens >= 8 && cols % 64 == 0`, offset-128 uint8 활성화 양자화 + 가중치 합 보정) 및 `compute_bf16_f32_block()` 8/2/1-토큰 `_mm512_dpbf16_ps` 경로(`cols % 32 == 0`)를 추가했다.
  3. `src/core/raon_model.cpp`: `pack_q_abs_pe_to_bf16_576()` / `dot_bf16_576_avx512bf16()`를 추가하고, `run_mla_attn_step_for_layer()` 및 `run_mla_batch()`(`T == 2` Shared-KV 2-쿼리 배치 + `_mm512_dpbf16_ps` + `exp_f32_avx512()`)를 벡터화했다. (`CMakeLists.txt`는 MSVC 18 `/arch:AVX512`만으로 해당 intrinsic 선언이 포함되어 추가 플래그 변경이 불필요했다.)

- **검증 결과** (최종 바이너리 기준 CPU-only, NPU Default, 동일 바이너리 `RAON_DISABLE_ZEN5_ISA=1`, NPU `RAON_GAME_MODE=1` 모두 `ALL RAON_CORE C++ TESTS PASSED`):
  - **정합성 (CPU-only & NPU)**: `WY vs Serial L=28 cos=0.999646`, `L=512 cos=0.999956` (`top1=626`), `Absorbed MLA L=512 cos=0.999378`, `M7C 64-tok` NPU Default/GameMode/CPU-only 전 구간 **`64/64` 완전 일치** (참고: 동일 바이너리 `RAON_DISABLE_ZEN5_ISA=1`은 step 10 tie-break flip으로 `10/64`, 하드웨어 `cvtneps_pbh`/`dpbf16` 적용 시 `64/64`).

| 측정 항목 (최종 바이너리 실측) | `RAON_DISABLE_ZEN5_ISA=1` (A) | `M9B` Zen 5 ISA ON (B) | 변화 / 비고 (`M9C` 대비 포함) |
| :--- | :--- | :--- | :--- |
| **`Default` Prefill `L=512` (`ple` / 전체)** | `101.64 ms` / `519.40 ms` (`985.75 tok/s`) | **`74.39 ms` / `479.29 ms` (`1068.24 tok/s`)** | `ple` **`-26.8%`**, 전체 **`+8.4%`** |
| **`Default` Prefill `L=2048` (`ple` / 전체)** | `387.32 ms` / `2035.41 ms` (`1006.19 tok/s`) | **`290.11 ms` / `1942.61 ms` (`1054.25 tok/s`)** | `ple` **`-25.1%`**, 전체 **`+4.8%`** (`M9C` `993.08` 대비 `+6.2%`) |
| **`Default` Prefill `L=4096` (`ple` / 전체)** | `794.00 ms` / `4306.36 ms` (`951.15 tok/s`) | **`577.76 ms` / `4078.72 ms` (`1004.24 tok/s`)** | `ple` **`-27.2%`**, 전체 **`+5.6%`** (`M9C` `937.43` 대비 **`+7.1%`**, `1,004 tok/s` 돌파) |
| **`Default` Decode `32tok @ctx=512`** | `663.28 ms` (`48.25 tok/s`, `mla_attn 70.07 ms`) | **`616.46 ms` (`51.91 tok/s`, `mla_attn 62.84 ms`)** | `mla_attn` **`-10.3%`**, 전체 **`+7.6%`** (`hit=14→15`) |
| **`Default` Decode `32tok @ctx=2048`** | `739.72 ms` (`43.26 tok/s`, `mla_attn 204.51 ms`) | **`668.86 ms` (`47.84 tok/s`, `mla_attn 146.18 ms`)** | `cyc=16 hit=16` 동일 조건: `mla_attn` **`-28.5%`**, 전체 **`+10.6%`** |
| **`GameMode` Prefill `L=512` (`mhc` / `ple` / 전체)** | (`M9C`: `120.38` / `150.07` / `671.93 ms`) | **`95.19` / `92.26` / `562.41 ms` (`910.37 tok/s`)** | `M9C` (`761.99 tok/s`) 대비 **`+19.5%`** (`ple -38.5%`, `mhc -20.9%`) |
| **`GameMode` Prefill `L=2048` (`ple` / 전체)** | (`M9C`: `488.28` / `2386.98 ms`) | **`351.27` / `2214.41 ms` (`924.85 tok/s`)** | `M9C` (`857.99 tok/s`) 대비 **`+7.8%`** (`ple -28.1%`) |
| **`GameMode` Prefill `L=4096` (`ple` / 전체)** | (`M9C`: `914.73` / `4800.09 ms`) | **`687.86` / `4626.56 ms` (`885.32 tok/s`)** | `M9C` (`853.32 tok/s`) 대비 **`+3.7%`** (`ple -24.8%`) |
| **`CPU-only` Prefill `28tok` / Decode `64tok` MTP** | (`M9C`: `23.61 tok/s` `MTP=OFF`) | **`388.45 ms` (`72.08 tok/s`) / `28.98 tok/s` (`match=64/64`)** | `MTP=OFF` `26.26` → `MTP=ON` `28.98 tok/s` (`+10.4%`) |

---

## 11. `M9A` 실측 결과 (MTP 전용 3-Band Super-BPE Shortlist + Context Overlay)

### 11.1 토크나이저 구조 분석 & Gate 1 사전 검증
- **발견:** Raon `tokenizer.json`(`259,840` 어휘)은 2단계 Super-BPE 구조로, 일반 BPE가 `[0..166,291]`에, 다단어(multi-word) Super-BPE 병합 토큰이 `id=166,292`(**32행 Q4NX 블록 `5,196` = `166,272`**)부터 급증하며, `<|endoftext|>`·`<|im_start|>`·`<|im_end|>`·`<think>`·`</think>`·`<tool_call>` 등 특수/제어 토큰은 모두 단일 32행 블록 **`8,100` (`[259,200..259,232)`)**에 모여 있습니다.
- **설계 확정 (`RAON_MTP_SHORTLIST`, 기본 `98,304` = `96K`):**
  1. 데이터셋 누출(leakage) 없는 결정적 **3-Band 블록 추출**(`Band 1 [0..band1) + Band 2 [166,272..+band2) + Special [259,200..259,232)`, `model.q4nx` 포맷 변경 없이 로드 시 `memcpy`만 수행, `1,024`행 정렬).
  2. 정적 Shortlist만 쓰면 프롬프트·대화 내 고유명사/문구 때문에 `-6.48 ~ -13.69 pp` 손실이 발생하므로, **CPU Context Overlay**(`active_tokens_` + `cur_token` 중 Shortlist 밖 고유 토큰만 `lm_head_q4k_` 단일 행 스칼라 평가 `eval_q4k_single_row_f32()`, 평균 `12.5~20.8`행, `< 0.03 ms`)를 결합했습니다.
- **Gate 1 실측 ([`eval_mtp_acceptance.py`](../scripts/eval_mtp_acceptance.py), `artifacts/eval_m9a_shortlist/acceptance.json`, `n=1,900` 토큰, 기준 `75.16%`):**

| 후보 Shortlist (`K`) | Static Only 채택률 (`Δ`) | + Context Overlay 채택률 (`Δ`) | Gate 1 (`<= 1.0 pp` 하락) |
| :--- | :--- | :--- | :---: |
| `32,768` (`28,640 + 4,096 + 32`) | `61.47%` (`-13.69 pp`) | `71.16%` (`-4.00 pp`) | 미달 |
| `49,152` (`40,928 + 8,192 + 32`) | `66.16%` (`-9.00 pp`) | `72.84%` (`-2.32 pp`) | 미달 |
| `65,536` (`57,312 + 8,192 + 32`) | `68.68%` (`-6.48 pp`) | `73.42%` (`-1.74 pp`) | 선택 경량 (`RAON_MTP_SHORTLIST=65536`) |
| `81,920` (`69,600 + 12,288 + 32`) | `69.89%` (`-5.27 pp`) | `73.84%` (`-1.32 pp`) | 미달 |
| **`98,304` (`81,888 + 16,384 + 32`, 기본)** | `71.21%` (`-3.95 pp`) | **`74.21%` (`-0.95 pp`)** | **PASS (`<= 1.0 pp`)** |

### 11.2 C++ 구현 및 동일 바이너리 `A/B` 실측
- **변경 파일:** [`linear_executor.hpp`](../src/core/linear_executor.hpp), [`xrt_linear_executor.hpp`](../src/core/xrt_linear_executor.hpp), [`xrt_linear_executor.cpp`](../src/core/xrt_linear_executor.cpp) (`prepare_q4k_decode_only_weight`로 prefill BO 미할당), [`raon_model.hpp`](../src/core/raon_model.hpp), [`raon_model.cpp`](../src/core/raon_model.cpp) (`init_mtp_shortlist`, `refresh_mtp_ctx_extras`, `eval_q4k_single_row_f32`, `RAON_MTP_SHORTLIST`), [`test_raon_core.cpp`](../tests/test_raon_core.cpp) (단위 패리티 검증 추가).
- **검증 통과:** CPU-only, NPU `Default` (`0` / `65536` / `98304`), NPU `GameMode` (`0` / `98304`) 전 모드 `ALL RAON_CORE C++ TESTS PASSED`, 모든 환경 **`M7C 64/64` 완전 일치**(무손실).

| 측정 항목 (동일 바이너리 실측) | `RAON_MTP_SHORTLIST=0` (259K) | `M9A` 기본 `98,304` (96K) | 변화 / 비고 (`65,536` 참고) |
| :--- | :--- | :--- | :--- |
| **`Default` Decode `32tok @ctx=512`** (`cyc=17 hit=15`) | `602.99 ms` (`53.07 tok/s`, `mtp 85.61 ms`) | **`536.41 ms` (`59.66 tok/s`, `mtp 48.06 ms`)** | `mtp` **`-43.9%` (`-2.21 ms/cyc`)**, 전체 **`+12.4%`** (`65K`: `56.11 tok/s`, `mtp 44.55 ms`) |
| **`Default` Decode `32tok @ctx=2048`** (`cyc=16 hit=16`) | `651.74 ms` (`49.10 tok/s`, `mtp 88.42 ms`) | **`582.13 ms` (`54.97 tok/s`, `mtp 56.77 ms`)** | `mtp` **`-35.8%` (`-1.98 ms/cyc`)**, 전체 **`+12.0%`** (`65K`: `51.81 tok/s`, `mtp 48.37 ms`) |
| **`Default` `M7C 64-tok` (`MTP=ON`, `match=64/64`)** | `1413.32 ms` (`45.28 tok/s`, `23/41` hit) | **`1294.93 ms` (`49.42 tok/s`, `22/42` hit)** | **`+9.1%`** (`65K`: `41.01 tok/s`, `21/43` hit) |
| **`GameMode` Decode `32tok @ctx=512`** (`cyc=17 hit=15`) | `634.66 ms` (`50.42 tok/s`, `mtp 90.12 ms`) | **`588.20 ms` (`54.40 tok/s`, `mtp 53.92 ms`)** | `mtp` **`-40.2%`**, 전체 **`+7.9%`** |
| **`GameMode` Decode `32tok @ctx=2048`** (`cyc=16 hit=16`) | `910.59 ms` (`35.14 tok/s`, `mtp 140.06 ms`) | **`750.55 ms` (`42.64 tok/s`, `mtp 69.12 ms`)** | `mtp` **`-50.7%`**, 전체 **`+21.3%`** |
| **`CPU-only` Decode `23tok` / `M7C 64-tok`** | (`M9B`: `28.38` / `28.98 tok/s`) | **`32.54 tok/s` / `31.51 tok/s` (`match=64/64`)** | `23tok` 기준 **`+14.6%`** (`M7B/M9A` 패리티 PASS) |

---

## 12. `M10A` 실측 결과 (CPU↔NPU 비동기 오버랩 & Split-KV 더블 버퍼링)

### 12.1 구현 내역 및 설계 검증 (Ablation)
1. **비동기 실행 인터페이스 ([`linear_executor.hpp`](../src/core/linear_executor.hpp), [`xrt_linear_executor.hpp`](../src/core/xrt_linear_executor.hpp), [`xrt_linear_executor.cpp`](../src/core/xrt_linear_executor.cpp)):**
   - `NpuAsyncHandle`, `start_linear_q4k()`, `start_linear_q4k_decode_mlp()`, `start_linear_q4k_decode_mlp_m2()`, `wait_async()` 및 `RAON_DISABLE_ASYNC_OVERLAP=1` 런타임 A/B 토글을 구현했습니다. 모든 동기 NPU 진입점 및 소멸자에는 `drain_pending_async_locked()`를 배치해 공유 BO(`decode_bo_x`/`decode_bo_y`) 경합을 원천 차단했습니다.
2. **장문 Split-KV 2-슬롯 더블 버퍼링 (`mla_prefill_windows_pipelined`):**
   - `mla_bo_kv[2]`·`mla_bo_o[2]`와 슬롯별 `MlaAppRun::runs[2]` 및 슬롯-1 독립 용량 추적(`mla_slot1_t_pad`, `mla_slot1_kv_pad`)을 구축해, **`win[w]` NPU 실행 중에 `win[w+1]` KV 패킹+H2D sync 및 `win[w-1]` D2H+FP32 온라인 Softmax 병합을 동시에 중첩**합니다.
   - 초기 통합 시 단일 윈도우 경로(`kv_pad=4096`, `need_double_buf=false`) 뒤 `mla_bo_kv[1]` 용량이 구 크기(`1024`)로 남던 버그를 `mla_slot1_*_pad` 독립 추적으로 수정해 `ctx=65536 (wins=17)`·`ctx=262016 (wins=64)`까지 완전히 안정화했습니다.
3. **디코드 4개 순이득 오버랩 유지 & `mhc_premix` 분리(Pruning) 실측:**
   - **채택 사이트:** ① `ple_emb_proj || (ple_table + 4-stream copy)`(`step_token` / `step_2_tokens`), ② `rda.qkvgf_a_proj || rda.b_w_proj`(`step_token` / `step_2_tokens`), ③ `mtp_shortlist || CPU Context Overlay`(`mtp_predict_next_token`), ④ `mla_prefill_windows_pipelined`(Split-KV 더블 버퍼링).
   - **제거된 사이트 (실측 기반):** `o_proj`/`decode_mlp` 뒤에 `mhc_mix_token`을 `mhc_premix_res_token` + `wait_async` + `mhc_finish_post_token` 2-pass로 분리하는 방식도 구현·측정했으나, 원래 L1 레지스터 퓨전(1-pass `27 KB`)을 깨고 `wait_async` 이후 `39 KB` 메모리 재접근과 뮤텍스 왕복을 유발해 `mhc` 구간이 `+0.52~1.78 ms` 역행(`Default` `M7C` `-9.3%`, `GameMode @512` `-4.3%`)함이 실측으로 확인되어 제거했습니다.

### 12.2 정합성 및 동일 바이너리 `A/B` 실측
- **5개 전 구성 `ALL RAON_CORE C++ TESTS PASSED`:** CPU-only, NPU `Default` (ON/OFF), NPU `RAON_GAME_MODE=1` (ON/OFF) 모두 통과. 4개 Split-KV(`wins=2, 2, 17, 64`) **`cos >= 0.9996`**, **`M7C 64/64` 완전 일치**, **318회 연속 NPU 디스패치** PASS.

#### (A) 장문 Split-KV 더블 버퍼링 (`test_raon_core.cpp`, 동일 바이너리 `RAON_DISABLE_ASYNC_OVERLAP=1` 대조)

| Split-KV 시나리오 (`cos >= 0.9996`) | `Default` Async OFF | `Default` **Async ON** (`Δ`) | `GameMode` Async OFF | `GameMode` **Async ON** (`Δ`) |
| :--- | ---: | :--- | ---: | :--- |
| **`ctx=0, T=512, W=256 (wins=2)`** | `4.1341 ms` | **`3.5206 ms` (`-14.8%`, `1.17×`)** | `4.7103 ms` | **`3.6469 ms` (`-22.6%`, `1.29×`)** |
| **`ctx=4096, T=256, W=4096 (wins=2)`** | `12.2950 ms` | **`12.2017 ms` (`-0.8%`)** | `12.4151 ms` | `12.7416 ms` (`+2.6%`) |
| **`ctx=65536, T=128, W=4096 (wins=17)`** | `135.281 ms` | **`100.604 ms` (`-25.6%`, `1.34×`)** | `137.164 ms` | **`105.638 ms` (`-23.0%`, `1.30×`)** |
| **`ctx=262016, T=128, W=4096 (wins=64)`** | `555.098 ms` | **`418.719 ms` (`-24.6%`, `1.33×`)** | `545.744 ms` | **`403.087 ms` (`-26.1%`, `1.35×`)** |

#### (B) Prefill / Decode E2E 비교 (동일 바이너리 실측)

| 측정 항목 | Async OFF (`RAON_DISABLE_ASYNC_OVERLAP=1`) | **Async ON (기본)** | 변화 / 관찰 |
| :--- | :--- | :--- | :--- |
| **`Default` Prefill `L=512` / `L=4096`** | `1064.34` / `1022.22 tok/s` | **`1215.73` / `1072.70 tok/s`** | **`+14.2%`** / **`+4.9%`** (`3818.39 ms`) |
| **`Default` Decode `32tok @ctx=512` / `@2048`** | `58.52` / `51.45 tok/s` | **`56.20` / `54.07 tok/s`** | `@2048` **`+5.1%`** (`mhc 14.77→14.17 ms`), `@512` `ert` 편차 내 |
| **`Default` `M7C 64-tok` (`match=64/64`)** | `49.60 tok/s` (`MTP=OFF 37.80`) | **`48.31 tok/s`** (`MTP=OFF 40.17`) | Site 1·2·4는 `<0.1 ms` CPU 대비 `ert 385~398 ms` 지배 구간이라 등가 수준 |
| **`GameMode` Prefill `L=128` / `L=4096`** | `636.05` / `928.78 tok/s` | **`688.93` / `946.09 tok/s`** | **`+8.3%`** / **`+1.9%`** (`cpu_fb=0`) |
| **`GameMode` Decode `23tok` / `@2048`** | `43.72` / `43.38 tok/s` | **`43.93` / `43.28 tok/s`** | 동등 (`@2048 ert=580 ms` NPU MLA 병목은 `M10B` 대상) |
| **`CPU-only` Prefill `28tok` / `M7C 64-tok`** | — | **`70.40 tok/s` / `33.03 tok/s` (`64/64`)** | 동기 폴백 무결성 확인 |

> **요약:** 디코드 구간은 전체 시간의 `~70%`(`385~580 ms`)가 NPU GEMV·MLA 순차 실행(`ert`) 자체에 걸려 있어 미세 CPU 중첩만으로는 편차 수준이나, **장문 `Split-KV` 더블 버퍼링**은 윈도우당 KV 패킹·소프트맥스 병합 지연을 완전히 은폐해 **`64K~262K`에서 일관된 `1.30×~1.35×` (`-23%~-26%`) 가속**을 달성했습니다. 이어지는 **`M10B` (`mode 3` `M=2`/8-Head MLA v2)** 및 **`M11A` (`aie2p-launchlib`)**가 NPU 커널 실행 자체(`ert`)를 직접 절감합니다.

---

## 13. `M10B` 실측 결과 (`raon_decode_gemv.xclbin` v2.1: 8-Head / `M=2` 단일 디스패치 MLA & 연산 고속화)

### 13.1 구현 및 병목 진단 내역
1. **`mode 2` (`Q8_NPU lm_head`) 분리 & 8-Head / `M=2` 커널 통합 ([`qmm.cc`](../kernels/raon_decode_gemv/kernel/qmm.cc)):**
   - Legacy `Q8_NPU lm_head`(`mode == 2`, `_Q80_4groups_x_bf16`)을 제거하고 [`xrt_linear_executor.cpp`](../src/core/xrt_linear_executor.cpp)에서 `Q8_NPU` 모델 로드 시에만 `raon_lm_head_q8.xclbin`을 지연 등록하도록 분리했습니다.
   - 확보된 L1 SRAM으로 `mla_o_acc`를 `8 × 512` FP32(`.bss = 16,384 B`)로 확장하여 `kMlaHeadsPerPass = 8`(`M=1` `8→4` 패스, `M=2` 단일 디스패치 `8`패스, 패스당 `129` 블록 = `512 + meta(m_acc[8], l_acc[8])`)을 구현했습니다.
2. **AIE2P 코어 연산 병목 발견 및 고속화 (`v2.0 → v2.1`):**
   - `v2.0`은 패스를 절반(`8→4`)으로 줄였음에도 `kv_len=65536` 지연이 `26.18 → 26.04 ms`로 정체되었습니다. `llvm-objdump` 역어셈블 분석 결과 DRAM 대역폭이 아니라 다음 두 가지 **AIE2P 코어 연산 병목**이 지배적이었습니다:
     1. AIE2P에 네이티브 32-lane `FP32 × FP32` 벡터 곱셈기가 없어 `aie::mul(o_cur, valpha)`가 매 블록(16회 × 8헤드) multi-limb `vmul.f`/`vconv` 에뮬레이션으로 실행됨(`alpha == 1.0f`인 `>98%` 블록 및 `k == 0`에서도 실행).
     2. 헤드별 `s * softmax_scale` 및 `* kLog2E`가 스칼라 `__mulsf3` 서브루틴 호출과 `acc1..acc3` 스택 스필을 유발.
   - **해결 (`v2.1`):** 온라인 Softmax 최대값 추적을 **`log2` 공간**으로 옮겨 `s_buf[32] * v_scale_log2e` 단일 벡터 곱셈·`aie::sub` 벡터 뺄셈으로 스칼라 `__mulsf3`를 제거하고, **`!need_rescale[h]`(`alpha == 1.0f`) + `any_nonzero` 고속 경로**에서는 `aie::mul(v32float, v32float)` 없이 4개의 네이티브 `vmac.f`만으로 누적(`.LBB10_27` 6~10명령/iter)하도록 재작성했습니다.
3. **호스트 `M=2` 단일 디스패치 & 기본 임계값 최적화 ([`linear_executor.hpp`](../src/core/linear_executor.hpp), [`xrt_linear_executor.hpp`](../src/core/xrt_linear_executor.hpp), [`xrt_linear_executor.cpp`](../src/core/xrt_linear_executor.cpp), [`raon_model.cpp`](../src/core/raon_model.cpp)):**
   - `mla_decode_attention_m2()`를 추가해 [`RaonModel::step_2_tokens`](../src/core/raon_model.cpp)의 2토큰 검증 시 공유 `min(kv0, kv1) / 128` 스트라이프를 단일 디스패치(`8`패스)로 처리하고, 호스트 D2H 병합·`avx512_bf16` tail·`1/l` 정규화를 `pool.parallel_for`로 병렬화했습니다.
   - ELF 검증(`core_0_2.elf` via `readelf -S`): **`.text = 0x3a90` (`14,992 B <= 16,384 B`)**, **`.bss = 0x4000` (`16,384 B` @ `0x7a600`, 스택·IRON 버퍼 포함 `< 0x80000`)**.

### 13.2 `NPU DECODE MLA` 단위 커널 정합성 및 속도 (`v1` vs `v2.0` vs `v2.1`)

| 케이스 (`M=1` / `M=2`) | Cosine (NPU vs CPU) | `v1` (`M10A`, 4-Head) | `v2.0` (8-Head) | **`v2.1` (8-Head + Fast-Path)** | CPU 대비 / `v1`·`v2.0` 대비 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`M=1 kv=512`** | `0.999541` | `0.4714 ms` | `0.5816 ms` | **`0.3551–0.5637 ms`** | CPU `1.91–2.22 ms` |
| **`M=1 kv=2048`** | `0.999623` | `1.1508 ms` | `1.1035 ms` | **`0.5143–0.5496 ms`** | **`2.01×`** vs `v2.0`, **11.4×** vs CPU (`6.22 ms`) |
| **`M=1 kv=8237`** | `0.999732` | `3.7408 ms` | `3.5399 ms` | **`1.2701–1.2929 ms`** | **`2.74×`** vs `v2.0`, **18.7×** vs CPU (`24.12 ms`) |
| **`M=1 kv=16384`** | `0.999785` | `6.7873 ms` | `6.7645 ms` | **`2.2804–2.4793 ms`** | **`2.75×`** vs `v2.0`, **18.7×** vs CPU (`46.09 ms`) |
| **`M=1 kv=65536`** | `0.999913` | `26.1833 ms` | `26.0442 ms` | **`7.8876–7.9070 ms`** | **`3.30×`** vs `v2.0`, **24.4×** vs CPU (`193.00 ms`) |
| **`M=2 kv=512/513`** | `0.999541 / 0.999540` | *(2× M=1)* | `0.7665 ms` | **`0.5009–0.5496 ms`** | **`1.53×`** vs `v2.0` |
| **`M=2 kv=2048/2049`** | `0.999623 / 0.999615` | *(2× M=1)* | `2.1087 ms` | **`0.9256–0.9432 ms`** | **`2.25×`** vs `v2.0`, **`~2.45×`** vs `2× v1` |
| **`M=2 kv=8237/8238`** | `0.999732 / 0.999737` | *(2× M=1)* | `6.8934 ms` | **`2.3729–2.5436 ms`** | **`2.83×`** vs `v2.0` |
| **`M=2 kv=16384/16385`** | `0.999785 / 0.999792` | *(2× M=1)* | `13.4843 ms` | **`4.3349–4.4253 ms`** | **`3.08×`** vs `v2.0` |
| **`M=2 kv=65535/65536`** | `0.999913 / 0.999909` | *(2× M=1)* | `51.7484 ms` | **`15.6359–15.8456 ms`** | **`3.31×`** vs `v2.0`, **`~3.35×`** vs `2× v1` |

### 13.3 비스로틀링 `RAON_MLA_DECODE_NPU_MIN_KV` 스윕 & 기본값 상향(`32768/2048 → 1024`)
- 열·전력 스로틀링이 없는 상태(`lm = 53.4–59.9 ms`)에서 `Default`·`GameMode` 양 모드의 `RAON_MLA_DECODE_NPU_MIN_KV` 스윕 결과, `@ctx=512`는 CPU가 우세(`Default` `50.9–60.9 ms` vs NPU `75.4 ms`)하나 `@ctx=2048`에서는 `v2.1 M=2` NPU MLA가 양 모드 모두에서 CPU를 앞섭니다:

| `MIN_KV` | `Default @ctx=512` (`mla_attn`) | `Default @ctx=2048` (`mla_attn`) | `GameMode @ctx=512` (`mla_attn`) | `GameMode @ctx=2048` (`mla_attn`) |
| ---: | :--- | :--- | :--- | :--- |
| **`512`** | `55.47 tok/s` (`75.42 ms`, NPU) | `56.45 tok/s` (`99.61 ms`, NPU) | `51.98 tok/s` (`82.31 ms`, NPU) | `52.86 tok/s` (`103.90 ms`, NPU) |
| **`1024` (채택)** | **`59.89 tok/s` (`51.55 ms`, CPU)** | **`56.22 tok/s` (`105.86 ms`, NPU)** | **`55.22 tok/s` (`68.12 ms`, CPU)** | **`53.65 tok/s` (`111.52 ms`, NPU)** |
| **`2048`** | `55.80 tok/s` (`60.73 ms`, CPU) | `53.17 tok/s` (`110.13 ms`, NPU) | `52.43 tok/s` (`73.60 ms`, CPU) | `51.48 tok/s` (`114.27 ms`, NPU) |
| **`4096`** | `57.60 tok/s` (`60.90 ms`, CPU) | `54.35 tok/s` (`132.98 ms`, CPU) | `56.17 tok/s` (`66.84 ms`, CPU) | `47.60 tok/s` (`171.89 ms`, CPU) |
| **`32768`** | `56.33 tok/s` (`58.15 ms`, CPU) | `52.52 tok/s` (`124.89 ms`, CPU) | `53.81 tok/s` (`69.53 ms`, CPU) | `49.33 tok/s` (`151.03 ms`, CPU) |

- 이에 따라 [`xrt_linear_executor.hpp`](../src/core/xrt_linear_executor.hpp) 및 [`xrt_linear_executor.cpp`](../src/core/xrt_linear_executor.cpp)의 기본 `mla_decode_min_kv`를 `Default`(`32768`)·`GameMode`(`2048`) 모두 **`1024`**로 통합 갱신했습니다.

### 13.4 최종 3종 구성 전체 검증 (`MIN_KV=1024` 기본값, 비스로틀링)
- **`CPU-only` (`RAON_DISABLE_NPU=1`):** `ALL RAON_CORE C++ TESTS PASSED`, `L=28` (`78.25 tok/s`, `top1=171038 == oracle`), `M7C 64/64` (`MTP=ON 31.13` vs `OFF 28.05 tok/s`).
- **`NPU Default`:** `ALL RAON_CORE C++ TESTS PASSED`, **`M7C 64/64`** (`47.89` vs `41.37 tok/s`), 318회 연속 디스패치 PASS, Split-KV 4/4 `cos >= 0.9996` (`ctx=262016: 404.80 ms`), `Prefill L=512: 1212.08 tok/s` / `L=2048: 1124.41 tok/s` / `L=4096: 1105.41 tok/s`, **`Decode @ctx=512: 55.67 tok/s` / `@ctx=2048: 54.51 tok/s`**(`mla_attn=107.27 ms`, `disps=1472`, vs 스윕 `MIN_KV=32768` CPU `52.52 tok/s`).
- **`NPU GameMode` (`RAON_GAME_MODE=1`):** `ALL RAON_CORE C++ TESTS PASSED`, **`M7C 64/64`** (`47.12` vs `35.71 tok/s`, `1.32×`), 318회 연속 디스패치 PASS, `cpu_fb=0`, Split-KV `ctx=262016: 391.57 ms`, **`Decode @ctx=512: 55.86 tok/s` / `@ctx=2048: 52.73 tok/s`**(`mla_attn=115.82 ms`, `disps=1520` — `M10A @ctx=2048` `43.28 tok/s` 대비 **`+21.8%`**).

---

## 14. `M11A` 실측 결과 (`aie2p-launchlib` Control-Packet 스위칭)

### 14.1 구현 요약
1. **오프라인 제어 패킷 패키지 빌드 파이프라인 ([`kernels/raon_switches/make_raon_switches.cpp`](../kernels/raon_switches/make_raon_switches.cpp), [`build_switches.sh`](../kernels/raon_switches/build_switches.sh)):**
   - **프리필 단일 컨텍스트 (`raon_prefill.switches`, `291 KiB`):** `mm_rtm2_glu.xclbin` 단일 `xrt::hw_context` 위에서 `mm <-> raon_mla_prefill` 전환을 수행하는 4개 커널(`cold_mm` `108.9 µs`, `cold_mla` `111.9 µs`, `mm_then_mla` `89.1 µs`, `mla_then_mm` `86.1 µs`, `rtp_core_2_0 == 0x00076800` 일치 및 `ctrlpkt::check_kernel` 통과) 생성·번들링.
   - **디코드 Split-ELF (`raon_decode_q4k.xclbin` + `raon_decode_split.switches`, `249 KiB`, `RAON_DECODE_SPLIT_SWITCH=1` opt-in):** [`kernels/raon_decode_gemv/kernel/qmm.cc`](../kernels/raon_decode_gemv/kernel/qmm.cc)에 `RAON_DEC_Q4K_ONLY` / `RAON_DEC_MLA_ONLY` 분리를 도입하고(기본 통합 `raon_decode_gemv.xclbin` 무변경), `dec_mla`의 16 KiB `mla_o_acc`를 `.data`(`2 B @ 0x0007a5c0`) 직후 고정 DM 주소(`0x7a600u < 0x80000`)에 배치해 **양 ELF 모두 zero `.bss`**(`dec_q4k .text=0x001b80 / .data=0x000002`, `dec_mla .text=0x002170 / .data=0x000002`)와 동일 DM 플로어플랜을 확보했습니다. 이로써 `cold_dec_q4k` / `cold_dec_mla`(`109.6 µs`), full warm `dec_q4k_then_dec_mla` / `dec_mla_then_dec_q4k`(`72.0 µs`), `program_only` `_pm`(`15.0 µs`) 6종 생성 및 `ctrlpkt::check_kernel` 통과.
2. **런타임 단일 컨텍스트 스위처 ([`src/core/raon_npu_switch.hpp`](../src/core/raon_npu_switch.hpp), [`src/core/xrt_linear_executor.cpp`](../src/core/xrt_linear_executor.cpp), [`src/extension/raon_extension.cpp`](../src/extension/raon_extension.cpp)):**
   - `RaonArrayLock`(`Global\flm_d3_array` 프로세스간 뮤텍스), `RaonXclbinContext`, `RaonSwitchSet`(`RNSW1` 파서 + `aiebu_assembler_get_elf`) 구현.
   - `prefill_switch_active`(기본 활성, `RAON_NO_SWITCH=1`로 A/B 비활성) 시 `mla_prefill_ctx` 별도 `hw_context`를 열지 않고 `mm_ctx`를 공유하며, Windows 1 ms 유휴 리셋 창(`<= 800 µs` 판정) 내에서는 `mm_then_mla`, 초과 시 `cold_mla`를 선택해 `xrt::runlist` (`[enter_mla, mla_run, mla_then_mm]`)로 원자 제출합니다. Split-KV 다중 윈도우 파이프라인에서는 첫 윈도우 진입·마지막 윈도우 복귀만 스위칭해 배치당 1쌍 비용으로 축소합니다.
   - `decode_split_switch_active`(`RAON_DECODE_SPLIT_SWITCH=1`) 시 `raon_decode_q4k.xclbin` 단독 컨텍스트에서 홀수/짝수 `k_blocks` 모두 안전한 full warm 스위치(`[enter_dec_mla, mla_run, dec_mla_then_dec_q4k]`)로 실시간 추론을 수행합니다. (단, 통합 `raon_decode_gemv.xclbin`이 `14,992 B <= 16 KiB` 안에 `Q4K`/`MLP`/`MLA`를 무스위치로 모두 수용하므로 기본 디코드 경로는 통합 커널을 유지하고, Split-ELF는 `M11B` L1/코드 여유 확장용 옵션으로 제공합니다.)

### 14.2 제어 패킷 스위칭 정합성 & `1,024 + 1,024` 스트레스 실측 (`benchmark_control_packet_switches`)
- Windows `xrt::runlist` 제출·대기 왕복 오버헤드(`~75 µs`)를 포함한 실측 단일 스위치 지연:

| 구분 (`1,024` checked alternating runs) | `Default` | `GameMode` | `Decode Split-ELF` |
|---|---:|---:|---:|
| **Prefill `mm <-> mla` warm (왕복 / 편도)** | `348.16 µs` (`174.08 µs`) | `404.47 µs` (`202.23 µs`) | `321.84 µs` (`160.92 µs`) |
| **Prefill `cold_mla` (`>2 ms` 유휴 후)** | `358.86 µs` | `438.66 µs` | `354.56 µs` |
| **Decode `dec_q4k <-> dec_mla` `_pm` (편도)** | `91.27 µs` | `81.39 µs` | `74.35 µs` |
| **Decode `dec_q4k <-> dec_mla` full warm (편도)** | `161.82 µs` | `168.86 µs` | `139.98 µs` |
| **Decode `cold_dec_mla`** | `358.10 µs` | `392.36 µs` | `297.51 µs` |
| **Checked Alternating `xrt::runlist` (`PASS`)** | **`1,024 + 1,024`** | **`1,024 + 1,024`** | **`1,024 + 1,024`** |

*(참고: 초기 디코드 스트레스 테스트에서 사이클 내 `rl_q`/`rl_m` 분할 제출 간 OS 스케줄링 지터 >1 ms로 cycle 485에서 array 리셋이 1회 관측되었으며, 프리필과 동일하게 `tmp_dx_q4k`·`tmp_dx_mla` 분리 및 단일 4-entry 원자 `xrt::runlist`로 재구성한 뒤 전 모드 `1,024 + 1,024` 교대 실행 100% 무오류 통과.)*

### 14.3 프리필 A/B 비교 (`RAON_NO_SWITCH=1` vs `Switch ON`, 동일 `Default` 비스로틀링)

| 항목 (`Default`) | `RAON_NO_SWITCH=1` | **`prefill_switch=true` (기본)** | 변화 |
|---|---:|---:|---|
| **모델 로드 (`hw_context` 1개 절감)** | `871.02 ms` | **`780.71 ms`** | **`-90.31 ms` (`-10.4%`)** |
| **Prefill `L=28`** | `96.63 ms` (`289.78 tok/s`) | **`88.69 ms` (`315.70 tok/s`)** | **`+8.9%`** |
| **Prefill `L=128`** | `241.71 ms` (`529.56 tok/s`) | **`219.71 ms` (`582.60 tok/s`)** | **`+10.0%`** |
| **Prefill `L=512`** (`mla_proj+mla_attn`) | `663.32 ms` (`771.88 tok/s`, `89.15 ms`) | **`537.60 ms` (`952.38 tok/s`, `58.43 ms`)** | **`+23.4%`** (`ert 147.98 → 118.09 ms`) |
| **Prefill `L=2048`** | `2638.33 ms` (`776.25 tok/s`) | **`2253.37 ms` (`908.86 tok/s`)** | **`+17.1%`** (`ert 591.00 → 523.49 ms`) |
| **Prefill `L=4096`** | `5607.93 ms` (`730.39 tok/s`) | **`4703.10 ms` (`870.92 tok/s`)** | **`+19.2%`** (`ert 1363.81 → 1204.68 ms`) |

### 14.4 4종 구성 순차 전체 검증 결과 (`RAON_CORE C++ TESTS PASSED`)
- **`CPU-only` (`RAON_DISABLE_NPU=1`):** `ALL RAON_CORE C++ TESTS PASSED`, `L=28: 74.94 tok/s` (`top1=171038 == oracle`), `M7C 64/64` (`21.37` vs `20.45 tok/s`).
- **`NPU Default` (`prefill_switch=true`):** `ALL RAON_CORE C++ TESTS PASSED`, `M7C 64/64` (`43.59` vs `35.03 tok/s`), 318 disps PASS, Split-KV 4/4 `cos >= 0.9996`, `Prefill L=512: 952.38 tok/s` / `L=4096: 870.92 tok/s`, `Decode @ctx=512: 51.44 tok/s` / `@ctx=2048: 52.05 tok/s` (`lm=56.60 ms`).
- **`NPU GameMode` (`RAON_GAME_MODE=1`):** `ALL RAON_CORE C++ TESTS PASSED`, `M7C 64/64` (`43.40` vs `29.61 tok/s`, `1.47×`), 318 disps PASS, **`cpu_fb=0` 전 구간(`L=28..4096` & Decode)**, `Decode @ctx=512: 49.19 tok/s` / `@ctx=2048: 49.47 tok/s` (`lm=55.23 ms`).
- **`Decode Split-ELF` (`RAON_DECODE_SPLIT_SWITCH=1`):** `ALL RAON_CORE C++ TESTS PASSED`, `prefill_switch=true, decode_split_switch=true`, `load=544.84 ms`, `M7C 64/64` (`46.58` vs `37.77 tok/s`), `Prefill L=512: 1,008.48 tok/s`, `Decode @ctx=512: 54.38 tok/s` / `@ctx=2048: 48.24 tok/s` (`mla_attn=157.65 ms`, 실시간 `dec_q4k <-> dec_mla` 스위치 정상 동작 확인).

---

## 15. `M11B` 실측 결과 (Gate 1 다단계 투기 평가 & Zero-Cost `Prompt-Lookup`)

### 15.1 선행 Gate 1 오프라인 실측 (`eval_mtp_acceptance.py --eval-m11b-gate1 --device cuda`)
- **평가 범위:** RTX 5060 Laptop GPU (`cuda`, BF16 오라클 모델 + `Raon1NanoMTP`)에서 총 **`4,528`개 어시스턴트 위치**(17개 샘플: `click_korean` 8 + `rpg_npc_korean` 5 + `ifbench` 4) 대상으로 1~3단계 조건부 수락률과 사이클별 기대 확정 토큰(`E[tok/cycle]`)을 실측했습니다([`gate1_results.json`](../artifacts/eval_m11b_gate1/gate1_results.json)).
- **단계별 조건부 수락률 (`n=4,528`, 전체 `k=1` `71.39%`):**
  - `P(hit1) = 71.27%` (`96K + ctx_overlay`: `70.67%`)
  - `P(hit2 | hit1) = 45.93%` (`96K + ctx_overlay`: `45.78%`, 고신뢰도 `p1 >= 0.85` 구간에서도 `49.69%`)
  - `P(hit3 | hit1, 2) = 31.11%`
  - `Prompt-Lookup (n=3)` 단독: `trig=18.90%`, `ok1=69.28%`, `ok2=55.49%`, `ok3=47.78%`
- **전략별 `E[tok/cycle]` 및 비용-편익 시뮬레이션:**

| 전략 | `E[tok/cycle]` | `MTP` 호출/cyc | `PL` 발동률 | 추정 속도 (대비 `k=1`) | 판정 |
|---|---:|---:|---:|---:|---|
| **`mtp_k1` (현행 `M=2`)** | `1.6846` | `1.00` | `0.0%` | `46.03 tok/s` (`1.000×`) | 기준선 |
| **`mtp_k2` (재귀 `M=3`)** | `1.9479` | `2.00` | `0.0%` | `39.47 tok/s` (`0.858×`) | **Gate 1 (`2.2`) 미달** |
| **`mtp_k3` (재귀 `M=4`)** | `2.0339` | `3.00` | `0.0%` | `34.13 tok/s` (`0.741×`) | **Gate 1 (`2.2`) 미달** |
| **`mtp_k2_gated_p90`** | `1.8477` | `1.43` | `0.0%` | `43.94 tok/s` (`0.955×`) | 게이팅에도 손실 |
| **`hybrid_pl_n3_k3_else_mtp_k2`** | `1.9613` | `1.77` | `11.35%` | `39.71 tok/s` (`0.863×`) | **Gate 1 (`2.2`) 미달** |
| **`hybrid_pl_n4_k3_else_mtp_k1`** | `1.7439` | `0.92` | `7.53%` | `46.39 tok/s` (`1.008×`) | PL 구간 MTP 스킵 이득 |
| **`hybrid_mtp_k1_plus_pl_ext`** | `1.7968` | `1.00` | `13.04%` | `46.38 tok/s` (`1.008×`) | 손익분기(단 `M=4` 부담) |

- **엔지니어링 결론:** 동봉 `Raon1NanoMTP`는 SFT 단계에서 `num_nextn_predict_layers=1`로만 학습된 가중치이므로 2단계(`45.93%`)·3단계(`31.11%`) 수락률 하락 폭이 커, **재귀 `M=3..4` 커널은 `E[tok/cycle] >= 2.2` Gate 1을 넘지 못하고 오히려 `-4.5% ~ -25.9%` 속도 저하를 유발**함을 실증했습니다. 이에 §7.2 Gate 원칙에 따라 무리한 재귀 `M=3..4` 커널 구현을 중단·보류(추후 `k>=2` 네이티브 멀티헤드/EAGLE 체크포인트 확보 시 재개)하고, Gate 1에서 실효성이 입증된 **무비용 `Prompt-Lookup (n=4, k=1)` MTP 우회 하이브리드**만 기존 `M=2`(`step_2_tokens`) 경로에 편입했습니다.

### 15.2 Zero-Cost `Prompt-Lookup (n=4, k=1)` MTP 우회 구현 ([`raon_model.hpp`](../src/core/raon_model.hpp), [`raon_model.cpp`](../src/core/raon_model.cpp))
- `RaonModel::try_prompt_lookup_draft()`(최근 최대 `4,096` 토큰 윈도우에서 `pl_ngram_=4` 최근접 역방향 일치 검색, `RAON_PL_NGRAM` 환경변수로 비활성(`0`)/조절(`2..8`))를 구현했습니다.
- 적중 시 `mtp_predict_next_token()` 전체(QKV+MLA+MLP+96K `lm_head`)를 건너뛰고 `mtp_populate_kv_range(..., 1)`로 MTP KV 캐시 1슬롯만 정확히 동기화한 뒤 기존 `step_2_tokens()`로 무손실 검증을 수행합니다. `SpeculationStats`에 `pl_drafts`·`pl_hits` 카운터를 추가했습니다.

### 15.3 3종 구성 검증 및 반복 컨텍스트 A/B (`ALL RAON_CORE C++ TESTS PASSED`)
- **`CPU-only` (`RAON_DISABLE_NPU=1`):** `ALL RAON_CORE C++ TESTS PASSED`, `M7C 64/64` (`16.67` vs `15.58 tok/s`), `M11B Prompt-Lookup A/B 32-tok`: `PL=OFF 1785.68 ms (mtp=171.22 ms)` → **`PL=ON(n=4) 1693.32 ms (+5.5%, mtp=129.53 ms -24.3%, pl=4/3, match=32/32)`**.
- **`NPU Default`:** `ALL RAON_CORE C++ TESTS PASSED`, `M7C 64/64`, 318 disps PASS, `M11B Prompt-Lookup 32-tok`: `match=32/32` (`pl=4/2`, `mtp 125.29 → 96.87 ms`), `[BENCH DECODE]`에서도 `@ctx=512 pl=9/7`, `@ctx=2048 pl=11/10 (90.9% 적중)`으로 `mtp` 시간 축소 확인. *(직전 CUDA 평가 후 노트북 열·전력 제한 상태 `lm=124.25 ms`에서 측정)*
- **`NPU GameMode` (`RAON_GAME_MODE=1`):** `ALL RAON_CORE C++ TESTS PASSED`, `M7C 64/64`, `cpu_fb=0` 전 구간 유지, `M11B Prompt-Lookup 32-tok`: `PL=OFF 1338.40 ms (23.91 tok/s)` → **`PL=ON(n=4) 1186.34 ms (26.97 tok/s, +12.8%, pl=4/2, match=32/32)`**, `[BENCH DECODE]` `@ctx=512 pl=9/7`, `@ctx=2048 pl=11/10`. *(동일 열·전력 상태 `lm=130.38 ms`에서 측정)*

---

## 16. `M11C` 실측 결과 (`PLE Q4_0` 경량화 · `xrt::runlist` · `FLM_USE_HRX` · V-분할 RDA Gate)

### 16.1 `M11C-1`: `--ple-quant q4_0` 4-bit PLE 테이블 경량화 (`-898.01 MB`, `-27.9%`)
- **포맷 & 구현:**
  - [`scripts/q4nx_packing.py`](../scripts/q4nx_packing.py)에 32-원소 그룹 대칭 4-bit + MSE 스케일 정제 + split-half 니블 패킹(`quantize_q4_rowmajor`, `uint8 [..., K//2]`, `bf16 [..., K//32]` 스케일, 니블값 `8` = 0) 및 NumPy 검증 디코더 `decode_q4_rowmajor`를 추가하고 단위 라운드트립(`Q4_RM(x16) cos=0.995603~0.995659`)을 통과했습니다.
  - [`scripts/convert_q4nx.py`](../scripts/convert_q4nx.py)에 `--ple-quant {q8_0,q4_0}`(기본 `q8_0`) 옵션을 추가해 기존 `Q8_0` 모델과 하위 호환을 유지합니다.
  - C++ 로더([`raon_q4nx.hpp`](../src/core/raon_q4nx.hpp), [`raon_q4nx.cpp`](../src/core/raon_q4nx.cpp))에 `U8` dtype 및 `Q4RowMajorView`/`get_q4_rowmajor`를 추가하고, [`raon_model.cpp`](../src/core/raon_model.cpp)에 AVX-512 32-element 벡터 언팩(`decode_q4_row`)을 구현했습니다.
- **크기 절감 실측 ([`artifacts/Raon-1-nano-NPU2-v3-mtp-pleq4/model.q4nx`](../artifacts/Raon-1-nano-NPU2-v3-mtp-pleq4)):**
  - `Q8_0 PLE` (`model.q4nx`): `3,215,257,496 B` (`3,215.26 MB`, `2.994 GiB`)
  - **`Q4_0 PLE` (`model.q4nx`)**: **`2,317,250,048 B` (`2,317.25 MB`, `2.158 GiB`)** — **`-898.01 MB` (`-27.9%`, `ple_table 1,796.01 → 898.01 MB`)**
- **`CLIcK-100` CUDA 품질 A/B ([`scripts/eval_ple_q4_ab.py`](../scripts/eval_ple_q4_ab.py), [`click100_ple_ab.json`](../artifacts/eval_m11c_pleq4/click100_ple_ab.json)):**

| `PLE` 양자화 | 테이블 Cosine | `CLIcK-100` 정확도 | `BF16` 대비 선택 일치 | 어휘 Top-1 일치 | 평균 Logit Cosine | 평균 KL |
|---|---:|---:|---:|---:|---:|---:|
| **`BF16` (기준)** | `1.000000` | `51.00%` (`51/100`) | `100.0%` | `100.0%` | `1.000000` | `0.000000` |
| **`Q8_0` row-major** | `0.999985` | `51.00%` (`51/100`) | `98.0%` | `98.0%` | `0.999793` | `0.002013` |
| **`Q4_0` row-major** | `0.995317` | **`53.00%` (`53/100`, `+2.00 pp`)** | `95.0%` | `95.0%` | **`0.998991`** | `0.011300` |

- **C++ 전체 정합성 검증 (`ALL RAON_CORE C++ TESTS PASSED`):**
  - `CPU-only` (`Q4_0 PLE`): `load=45.12 ms`, `L=28` `top1=171038 == oracle`, `L=512` `top1=626`, `cos=0.999952`, `M7C` (`28.08 vs 26.05 tok/s`, step 28 tie-break `0.125`), `PL 32/32` PASS.
  - `NPU Default` (`Q4_0 PLE`): `load=510.48 ms`, `L=28` `top1=171038`, `L=512` `cos=0.999283` (`top1=626`), `M7C 64/64` (`45.73 vs 37.33 tok/s`, `1.225×`), `PL 32/32`, `318 disps` PASS, `Prefill L=512: 1,120.84 tok/s`, `L=2048: 1,084.10 tok/s`, `L=4096: 995.54 tok/s` (`lm=60.31 ms`).

### 16.2 `M11C-2`: 32타일 V-분할 `raon_rda_wy_prefill.xclbin` 타당성 Gate 판정 (`Gate 미통과 / 보류`)
- **하드웨어·수치 감사 결과:**
  1. **L1 SRAM (`64 KiB`) 초과:** `head_dim=128` FP32 `V`-2분할(`64 × 128`) 상태 `S_T`만 `32 KiB/타일`을 점유하며, WY 청크(`kChunk=16`) 공유 버퍼(`q/k/alpha/gamma/k_tilde/k_scaled/q_scaled`, `M/A[16×16]`, `v/P/O_state/u[16×64]`)가 약 `80 KiB`를 요구해 `64 KiB` L1을 초과합니다(`kChunk=8`로 축소해도 `32 + ~40 = 72 KiB > 64 KiB`로 더블 버퍼링 불가).
  2. **AIE2P FP32 에뮬레이션 연산 vs Zen 5 AVX-512:** AIE2P에는 네이티브 `v32float` FP32 MAC이 없어 소프트웨어 에뮬레이션에 의존하는 반면, Zen 5 `AVX-512`(`run_rda_batch` zero-hsum vertical FMA)는 이미 `L=512` `107.5 ms` / `L=4096` `826.1 ms`를 달성 중이며 18층 `S_T` (`18 × 16 × 128 × 128 × 4 B = 18.9 MB`, chunk당 `37.7 MB` DDR 왕복) + `36`회 컨텍스트 스위칭 비용을 추가하면 E2E 이득이 희박하거나 역전 위험이 큽니다.
  3. **판정:** 현행 프리필이 이미 `Default 1,055~1,182 tok/s`, `GameMode 912~1,097 tok/s`에 도달해 ROI 미달이므로 커널 제작을 보류합니다.

### 16.3 `M11C-3`: `xrt::runlist` 기반 프리필 융합 MLP & `FLM_USE_HRX` 이식성
- **`xrt::runlist` 프리필 융합 MLP (`linear_q4k_prefill_mlp`):**
  - [`linear_executor.hpp`](../src/core/linear_executor.hpp), [`xrt_linear_executor.hpp`](../src/core/xrt_linear_executor.hpp), [`xrt_linear_executor.cpp`](../src/core/xrt_linear_executor.cpp), [`raon_model.cpp`](../src/core/raon_model.cpp)에서 배치 `mlp_gate_up + SwiGLU`(`shared_bo_y`, `12 MiB`)와 `mlp_down`(`shared_bo_mlp_out`, `2 MiB` 비중복 출력 버퍼)을 단일 `xrt::runlist`로 온디바이스 연쇄 실행해 중간 `[512, 6144]`(`6 MiB/chunk × 24층 = 144 MiB`) D2H→H2D 왕복을 제거했습니다(`RAON_NO_PREFILL_MLP_RUNLIST=1` A/B 토글 제공).
  - **`Default` 동일 바이너리 A/B (`Q8 PLE`, 비스로틀링 `lm=58.4~67.3 ms`):**
    - `L=512`: `mlp 72.08 → 60.56 ms (-16.0%)`, `h2d 20.55 → 13.42 ms (-34.7%)`, `d2h 29.80 → 24.55 ms (-17.6%)` (`total 433.09 / 437.72 ms, 1,182.2 / 1,169.7 tok/s`)
    - `L=2048`: `mlp 283.54 → 241.38 ms (-14.9%)`, `h2d 90.00 → 65.86 ms (-26.8%)`, `d2h 124.69 → 102.49 ms (-17.8%)`
    - `L=4096`: `mlp 571.95 → 489.60 ms (-14.4%)`, `h2d 203.92 → 158.98 ms (-22.0%)`, `d2h 265.66 → 231.36 ms (-12.9%)`
  - **`GameMode` (`RAON_GAME_MODE=1`, `M11C` ON, `cpu_fb=0`, `lm=59.03 ms`):**
    - `Prefill L=512`: **`466.93 ms (1,096.52 tok/s)`** (`mlp=60.95 ms`, `M10A GameMode 910.37 tok/s` 대비 **`+20.4%`**)
    - `Prefill L=2048`: **`1,981.28 ms (1,033.68 tok/s)`** (`mlp=241.82 ms`, **`GameMode 1,000+ tok/s` 돌파**)
    - `Prefill L=4096`: `4,493.63 ms (911.51 tok/s)` (`mlp=493.31 ms`) | `Decode @2048`: **`51.46 tok/s`** (`M7C 64/64`, `PL 32/32`)
- **`FLM_USE_HRX` 빌드·런타임 추상화 (`HrxNpuLinearExecutor`):**
  - [`CMakeLists.txt`](../CMakeLists.txt)에 `option(FLM_USE_HRX)` + `find_package(hrx CONFIG REQUIRED)` 분기를 추가하고, [`raon_npu_switch.hpp`](../src/core/raon_npu_switch.hpp)·[`xrt_linear_executor.hpp`](../src/core/xrt_linear_executor.hpp)·[`xrt_linear_executor.cpp`](../src/core/xrt_linear_executor.cpp)에 `npu_rt`(`hrx`/`xrt`)·`RaonContextMgr`·`sync_bo_to_device`/`sync_bo_from_device`/`has_run`·`HrxNpuLinearExecutor` 별칭을 구현했습니다. *(현 테스트 호스트 `C:\Program Files\flm`는 XRT `2.21.0` 전용이며 `hrxConfig.cmake`/`hrx.dll`이 미설치되어 있으므로, HRX 런타임 SDK 환경에서 `-DFLM_USE_HRX=ON`으로 즉시 빌드 가능합니다.)*

### 16.4 `v0.4.x` 전체 로드맵 (`M9C ~ M11C`) 최종 요약

| 지표 | 로드맵 이전 기준선 (`v0.3.x`) | **`v0.4.x` 최종 (`M9C~M11C` 완료)** | 비고 |
|---|---|---|---|
| **Prefill `L=512` (`Default` / `GameMode`)** | `771.88` / `~762 tok/s` | **`1,169.7~1,182.2`** / **`1,096.5 tok/s`** | `M11A` 스위칭 + `M9B` + `M11C` runlist MLP |
| **Prefill `L=2048` (`Default` / `GameMode`)** | `776.25` / `~858 tok/s` | **`1,111.1~1,127.4`** / **`1,033.7 tok/s`** | `GameMode` 1,000+ tok/s 돌파 (`cpu_fb=0`) |
| **Decode `@ctx=512` (`Default` / `GameMode`)** | `51.28` / `48.59 tok/s` | **`50.15~51.81`** / **`48.87 tok/s`** | `96K` Shortlist + Async Overlap + `PL(n=4,k=1)` |
| **Decode `@ctx=2048` (`Default` / `GameMode`)** | `~44.9` / `40.06 tok/s` | **`52.68~53.47`** / **`51.46 tok/s`** (`+28.5%`) | `raon_decode_gemv` v2.1 `mode 3` MLA M=2 (`16K 7.0x`) |
| **Split-KV MLA `64K` / `256K`** | `~136` / `~530 ms` | **`~101`** / **`~399 ms`** (`~1.33×`) | 더블 버퍼링 H2D/NPU/D2H 파이프라인 |
| **배포 모델 크기 (`model.q4nx`)** | `3,215.26 MB` (`Q8 PLE`) | **`2,317.25 MB`** (`--ple-quant q4_0`) | **`-898.01 MB (-27.9%)`**, `CLIcK-100 53.0%` |
