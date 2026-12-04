# Raon-1-nano AMD XDNA 2 NPU 상세 아키텍처 설계 및 구현 로드맵

본 문서는 `KRAFTON/Raon-1-nano` 원본 소스(`modeling_raon1_nano.py`, `config.json`, `generation_config.json`, `chat_template.jinja`, `model.safetensors.index.json`)와 `ROCm/FastFlowLM`(`model_extension.h`, `flm-dev-kit`, `src/common/chat/chat_format.cpp`) 및 `ROCm/FastFlow-SDK`의 실제 구현을 직접 대조·검증하여 수립한 **실전 포팅 설계서**입니다.

---

## 1. 타깃 플랫폼 및 다중 XDNA 2 호환성 범위

### 1.1 지원 타깃 및 비대상 범위
- **주 타깃 아키텍처:** **AMD XDNA 2 (`npu2` / `aie2p`)** 계열 전체
  - Ryzen AI 300 시리즈 (Krackan Point: AI 5 340, AI 7 350 / Strix Point: AI 9 365, HX 370 등)
  - Ryzen AI Max / Max+ 300 시리즈 (Strix Halo)
  - Ryzen AI 400 시리즈 (Gorgon Point), Z2 Extreme
- **비대상 (Non-Goals):**
  - AMD XDNA 1 (`npu1`, Ryzen 7040/8040/200 시리즈): 타일 구조(5×4) 및 명령어 비호환으로 FastFlowLM 미지원
  - Intel Core Ultra NPU / Qualcomm Hexagon NPU: 별도 벤더 SDK(OpenVINO / QNN) 필요

### 1.2 다중 XDNA 2 기기 간 호환성 설계 원칙
1. **커스텀 커널 컬럼 수 파라미터화:** Phase 3 커스텀 `RDA_prefill.xclbin` 설계 시 풀 8열(32타일, `16헤드 × 2타일`) 구성을 기본 프로파일로 하되, 논리적 컬럼 수(`num_columns = 8 | 4`)를 빌드/런타임 파라미터로 분리해 축소형 XDNA 2 파생 칩에서도 안전하게 폴백할 수 있도록 합니다.
2. **메모리 계층별 컨텍스트 수용 정책:**
   - **16 GB RAM:** PLE 테이블 `read-only mmap` + 최대 8K–16K 컨텍스트 권장, Prefix Cache 슬롯 축소(2–4슬롯)
   - **32 GB RAM:** 최대 128K–262K 컨텍스트 수용 가능 (262K MLA 잠재 캐시 1.69 GiB)
   - **64 GB RAM:** 262K 초장문 + 다중 Prefix Cache 슬롯(16슬롯 ≈ 308 MiB) + 로컬 BF16/FP32 오라클 동시 운용 가능
3. **Host CPU ISA 호환성:** FastFlowLM `FLM_DLL` 기본 플래그(`-mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma`, 필요 시 AVX512-BF16)를 준수해 단일 기기에 종속(`-march=native`)되지 않도록 합니다.

---

## 2. 소스 코드 검증을 통한 모델 명세 및 정확도 불변 규칙

`modeling_raon1_nano.py`(총 1,015줄), `config.json`, `generation_config.json`, `chat_template.jinja`, `model.safetensors.index.json`(총 996개 텐서) 직접 검증을 통해 기초 조사 단계의 미확정 항목을 모두 확정했습니다.

### 2.1 확정된 PLE 및 잔차 환원 수식

1. **`Raon1NanoPerLayerInputs` (입력 단계 PLE):**
   ```python
   projected = self.projection_norm(
       F.linear(embeddings, self.embedding_projection).reshape(B, T, 24, 256)
   )
   rows = F.embedding(input_ids, self.table).reshape(B, T, 24, 256) * math.sqrt(256)  # * 16.0
   per_layer = (projected + rows) * (1.0 / math.sqrt(2.0))
   ```
   - `embeddings` 투영 측에는 `1 / sqrt(1536)` 스케일링이 **적용되지 않으며**, `table` 룩업 측에만 `sqrt(256) = 16.0`이 곱해집니다.

2. **`Raon1NanoPerLayerInputGate` (층별 말단 PLE 게이트):**
   - **적용 위치:** `Raon1NanoDecoderLayer.forward()`에서 `self_attn_raon_mhc` → `mlp_raon_mhc`(`mix()`)까지 **완료된 4-스트림 텐서 `stream [B, T, 4, 1536]` 직후**에 적용됩니다.
   ```python
   hidden = stream.float().mean(2).to(self.gate.dtype)
   gated = F.gelu(F.linear(hidden, self.gate), approximate="tanh") * layer_input
   delta = self.output_norm(F.linear(gated, self.projection))
   return stream + delta.to(stream.dtype).unsqueeze(2)
   ```
   - GELU는 반드시 **`approximate="tanh"`** 근사를 사용해야 하며, 산출된 `delta`는 4개 스트림 모두에 동일하게 브로드캐스트 가산됩니다.

3. **`Raon1NanoModel` 최종 정규화:**
   - 24개 층을 통과한 뒤 `hidden = self.norm(stream.float().mean(2).to(dtype))`으로 단순 FP32 평균 후 RMSNorm을 수행해 `lm_head`로 전달합니다.

### 2.2 구현 시 반드시 지켜야 할 수치 안정성 규칙 3가지

- **규칙 1 — RDA 쓰기/삭제 게이트 비율 (`Raon1NanoRDA`):**
  단순 나눗셈 $\sigma(\beta + \delta) / \sigma(\beta)$는 음수 포화 구간에서 `0 / 0 = NaN`을 유발하므로, 원본 코드와 동일하게 로그-시그모이드 차이의 지수 형태로 계산합니다:
  $$\text{ratio} = \exp\bigl(\text{logsigmoid}(\beta_{\text{raw}} + \delta) - \text{logsigmoid}(\beta_{\text{raw}})\bigr)$$
- **규칙 2 — `ShortConv` 상태 저장 시점 (`Raon1NanoShortConv`):**
  `conv_states[layer_idx]` (`[B, 3 * 2048, 3]`)에는 합성곱·SiLU 적용 **전**의 **RAW 입력 `q | k | v`** 마지막 3토큰만 저장해야 합니다.
- **규칙 3 — 출력 게이트 정밀도 비대칭:**
  - **RDA:** `o_norm`과 `sigmoid(g_proj(h))` 곱셈을 **모두 FP32에서 수행한 뒤 단일 BF16 라운딩** 적용.
  - **MLA:** `context * sigmoid(g_proj(h))`를 **활성 dtype(BF16)** 에서 계산.

### 2.3 서빙 설정 및 채팅 포맷 확정 (`qwen_xml` 네이티브 호환)

- **`generation_config.json` 확정값:** `do_sample=true`, `temperature=0.1`, `presence_penalty=1.5`, `eos_token_id=[259202, 259200]`, `pad_token_id=259200`.
- **`chat_template.jinja` 대조 결과:**
  - 도구 호출 구문: `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`
  - 추론 태그: `<think>\n...\n</think>\n\n` (`enable_thinking` 기본값 `true`, 비활성 시 `<think></think>\n\n`)
  - FastFlowLM `src/common/chat/chat_format.cpp`의 **`qwen_xml`** 스펙과 일치하므로, **`flm_frontend_traits_v1.chat_format = "qwen_xml"`** 설정만으로 FastFlowLM 코어 소스 수정 없이 내장 스트리밍 파서 및 `xgrammar` 문법 제약을 그대로 사용할 수 있습니다. (단, `<think>\n` 자동 프리필/스킵 동작만 `Raon1-nano` 프론트엔드 `apply_chat_template`에서 정확히 재현하면 됩니다.)

---

## 3. 개선된 NPU+CPU 하이브리드 실행 분할 및 가중치 융합 설계

### 3.1 "Zero-Custom-xclbin" MVP 전략
Phase 2 MVP에서는 신규 NPU `.xclbin` 컴파일 리스크와 모델 로직 디버깅을 분리하기 위해, **FastFlowLM에 이미 포함된 검증된 타일드 GEMM/GEMV 및 `lm_head` 커널만 재사용**합니다. 커스텀 `amd/IRON` 커널(`RDA_prefill.xclbin`, 장문 MLA 등)은 MVP 수치 검증과 병목 프로파일링이 끝난 뒤 Phase 3에서 도입합니다.

### 3.2 NPU vs CPU 역할 재분할
기초 설계에서 NPU 후보로 두었던 소형 선형층 중 **호스트 메모리의 FP32 상태와 강하게 결합되고 파라미터가 작은 연산**을 Zen 5 AVX-512 고정 스레드 풀로 이동해 호스트-NPU 디스패치 횟수를 대폭 줄입니다.

| 연산 블록 | 실행 위치 (MVP) | 실행 위치 (Phase 3 최적화) | 근거 |
| :--- | :--- | :--- | :--- |
| `embed_tokens` + `PLE table` | CPU (`read-only mmap`) | CPU (`read-only mmap`) | 259K 어휘 룩업, 메모리 절약 핵심 |
| `ple_model_projection` (`6144 × 1536`) | NPU (Prefill) / CPU or NPU (Decode) | NPU GEMM/GEMV | 단일 전역 투영 |
| `RaonMHC` (48사이트, 5.01M) | **CPU AVX-512 (FP32)** | **CPU AVX-512 (FP32)** | 출력 차원 17, 16 MB L3 상주 가능, 약 0.2 ms/토큰 |
| `Raon1NanoPerLayerInputGate` (24층, 18.9M) | **CPU AVX-512 (`Q8_0`)** | **CPU AVX-512 (`Q8_0`)** | 4-스트림 평균 직후 실행; NPU 왕복 48회 제거 |
| RDA 입력 투영 융합 (`8320 × 1536`) | **NPU GEMM/GEMV (`Q4_K`)** | **NPU GEMM/GEMV (`Q4_K`)** | `q/k/v/g/f_a` 5개 투영을 1회 NPU 호출로 융합 |
| RDA `f_b_proj`, `b_proj`, `rda_w_proj` (18층, 5.6M) | **CPU AVX-512 (`Q8_0`/`BF16`)** | **CPU AVX-512 (`Q8_0`/`BF16`)** | `f_b_proj` `in=128` 정렬 예외 및 NPU 호출 54회 제거 |
| RDA `ShortConv` + 순환 상태 $S_t$ | **CPU AVX-512 (FP32)** | Decode: CPU FP32 / Prefill: **NPU 32타일 `RDA_prefill.xclbin`** | Phase 2.5에서 WY-청크($C=64$)로 먼저 가속 |
| RDA `o_proj` (`1536 × 2048`) | **NPU GEMM/GEMV (`Q4_K`)** | **NPU GEMM/GEMV (`Q4_K`)** | 128/256 배수 완전 정렬 |
| MLA 입력 투영 융합 (`5248 × 1536`) | **NPU GEMM/GEMV (`Q4_K`)** | **NPU GEMM/GEMV (`Q4_K`)** | `q_a + kv_a + g` 결합 (+64행 제로패딩으로 128 정렬) |
| MLA `q_b_proj` (`6144 × 512`) & `o_proj` (`1536 × 4096`) | **NPU GEMM/GEMV (`Q4_K`)** | **NPU GEMM/GEMV (`Q4_K`)** | 128/256 배수 완전 정렬 |
| MLA 어텐션 + $W_{UK}, W_{UV}$ 흡수 | **CPU AVX-512 (흡수형)** | 단문: CPU / 장문(≥1.5K–4K): **NPU MLA 커널** | 잠재 캐시 6.75 KiB/토큰 유지 |
| MLP `[gate; up]` (`12288 × 1536`) + `down` (`1536 × 6144`) | **NPU GEMM/GEMV (`Q4_K`)** | **NPU GEMM/GEMV (`Q4_K`)** (SwiGLU 융합 목표) | 전체 FLOPs·가중치 트래픽 최대 비중 |
| `lm_head` (`259840 × 1536`) | **NPU `lm_head` (`Q8_0`)** | `Q8_0` 기본 + `Q4_K` 속도 옵션 | 디코드 트래픽의 26% 차지 |

### 3.3 Q4NX 패킹 시 가중치 세로 융합 및 MLA 흡수 레이아웃

Q4NX 변환 단계에서 인접한 선형 투영 행렬을 출력 행(row) 방향으로 미리 이어 붙이면, 런타임 메모리 복사 없이 단일 NPU GEMM/GEMV 호출로 여러 투영을 동시에 계산할 수 있습니다.

1. **MLP (24층):** `W_gate_up = concat([gate_proj, up_proj], dim=0)` → `[12288, 1536]` (256 배수 정렬)
2. **RDA 입력 (18층):** `W_rda_in = concat([q_proj, k_proj, v_proj, g_proj, f_a_proj], dim=0)` → `[8320, 1536]` (`8320 = 65 × 128`, 128 배수 정렬)
3. **MLA 입력 (6층):** `W_mla_in = pad_rows(concat([q_a_proj, kv_a_proj_with_mqa, g_proj], dim=0), 64)` → `[5248, 1536]` (`5184 → 5248 = 41 × 128`, 64행 제로패딩으로 128 배수 정렬)
4. **MLA 디코드 흡수용 $W_{UK}, W_{UV}$ 분리 저장 (6층):**
   - `kv_b_proj` (`[32 * (128 + 128), 512]`)를 **프리필용 `Q4_K` 행렬**과 별개로, 디코드 흡수 전용 **헤드 우선(head-major) `W_UK` `[32, 128, 512]` 및 `W_UV_T` `[32, 512, 128]`** (`Q8_0` 또는 `BF16`, 6층 합계 25.2M)로 함께 패킹하거나 로드 시 1회 변환해 캐싱합니다.

**디코드 1토큰당 NPU 디스패치 Budget 개선:**
- 비융합 구현: ~150–200회/토큰 (디스패치 지연만으로 ~11–32 ms 소모)
- **융합 적용 MVP:** RDA 18×2 + MLA 6×4 + MLP 24×2 + `lm_head` 1 = **~109회/토큰** (72 µs 기준 ~7.8 ms)
- **Phase 3 (MLP SwiGLU 융합 + 레이어 체이닝/Graph ELF):** **~25–49회/토큰** (디스패치 지연 1.8–3.5 ms 수준으로 압축)

---

## 4. 혼합 정밀도 Q4NX 텐서 맵

`model.safetensors.index.json`(총 996개 텐서)을 기준으로 모든 가중치를 Q4NX 컨테이너에 매핑합니다. 체크포인트에 포함된 물리적 복제 샤드(`lm_head.weight` in `model-tied-lm-head.safetensors`)는 중복 적재하지 않고 `model.embed_tokens.weight`에서 공유/파생합니다.

| HF 텐서 키 패턴 | 수량 | 형상 | Q4NX 저장 포맷 | 비고 |
| :--- | ---: | :--- | :--- | :--- |
| `model.embed_tokens.weight` | 1 | `[259840, 1536]` | `Q8_0` (행 단위 `mmap`) | `lm_head`와 별도 NPU 타일 패킹 사본 생성 여부 선택(`Q8_0` / `Q4_K`) |
| `model.per_layer_inputs.table` | 1 | `[259840, 6144]` | `Q8_0` (`read-only mmap`) | 디스크 1.70 GB; 룩업 행만 온디맨드 페이지 폴트 |
| `model.per_layer_inputs.embedding_projection` | 1 | `[6144, 1536]` | `Q4_K` 또는 `Q8_0` | 전역 1회 투영 |
| `model.per_layer_inputs.projection_norm.weight` | 1 | `[256]` | `BF16` | — |
| `layers.*.mlp.{gate,up}_proj.weight` | 48 | `[6144, 1536]` → 융합 `[12288, 1536]` | `Q4_K` (imatrix) | 세로 융합 저장 |
| `layers.*.mlp.down_proj.weight` | 24 | `[1536, 6144]` | `Q4_K` (imatrix) | — |
| `layers.{rda}.self_attn.{q,k,v,g,f_a}_proj.weight` | 90 | 융합 `[8320, 1536]` | `Q4_K` (imatrix) | 세로 융합 저장 |
| `layers.{rda}.self_attn.o_proj.weight` | 18 | `[1536, 2048]` | `Q4_K` (imatrix) | — |
| `layers.{rda}.self_attn.f_b_proj.weight` | 18 | `[2048, 128]` | `Q8_0` | `in_dim=128` 정렬 예외 + 감쇠 정밀도 보호 |
| `layers.{rda}.self_attn.{b,rda_w}_proj.weight` | 36 | `[16, 1536]` (각) | `BF16` 또는 `Q8_0` | 극소형(총 0.88M), 결합 `[32, 1536]` 가능 |
| `layers.{rda}.self_attn.{q,k,v}_conv1d.weight` | 54 | `[2048, 1, 4]` | `BF16` | — |
| `layers.{rda}.self_attn.{A_log,dt_bias}` | 36 | `[16]` / `[2048]` | **`FP32`** | **양자화 금지** |
| `layers.{mla}.self_attn.{q_a,kv_a,g}_proj...` | 18 | 융합+패딩 `[5248, 1536]` | `Q4_K` (또는 `q_a` `Q8_0`) | 세로 융합 + 64행 제로패딩 |
| `layers.{mla}.self_attn.{q_b,o}_proj.weight` | 12 | `[6144, 512]` / `[1536, 4096]` | `Q4_K` (imatrix) | — |
| `layers.{mla}.self_attn.kv_b_proj.weight` | 6 | `[8192, 512]` | `Q4_K` + 디코드용 `Q8_0` $W_{UK}/W_{UV}^T$ | 프리필/디코드 분리 최적화 |
| `layers.*.per_layer_input_gate.{gate,projection}` | 48 | `[256, 1536]` / `[1536, 256]` | `Q8_0` | CPU AVX-512 실행 |
| `layers.*.{self_attn,mlp}_raon_mhc.{phi_pre,phi_post,res.phi_z}` | 144 | 결합 `[17, 6144]` | `Q8_0` 또는 `BF16` | CPU AVX-512 FP32 라우팅 |
| `layers.*.{self_attn,mlp}_raon_mhc.{alpha_*,b_*,res.eta}` | 336 | 스칼라/벡터 (`[1]`–`[9]`) | **`FP32`** | **양자화 금지** |
| 모든 `*_norm.weight` / `model.norm.weight` | 85 | `[128]`/`[512]`/`[1536]` | `BF16` / `FP32` | — |

---

## 5. 런타임 중립 코어 및 `model_extension.h` ABI v1 설계

### 5.1 모듈 계층 구조

```text
+-------------------------------------------------------------------+
|           FastFlowLM Host (`flm.exe` XRT / SDK HRX)               |
+-------------------------------+-----------------------------------+
                                |  flm_model_extension_query_v1 (C ABI v1)
+-------------------------------v-----------------------------------+
|  src/extension/raon_extension.cpp                                 |
|   - Frontend (`flm_model_frontend_v1`):                           |
|       * tokenizers-cpp + minja (`chat_template.jinja`)            |
|       * chat_format = "qwen_xml", THINKING_ENABLED | TOOLS_ENABLED|
|       * eos = [259202, 259200], vocab = 259840                    |
|   - Backend (`flm_causal_lm_v1`, `flm_backend_state_v1`):         |
|       * forward(), prefill(), checkpoint(), restore()             |
+-------------------------------+-----------------------------------+
                                |
+-------------------------------v-----------------------------------+
|  src/core/raon_core (런타임 중립 추론 엔진)                         |
|   - Q4NX Read-Only Mmap Loader (PLE + Embedding + Fused Weights)  |
|   - Fixed AVX-512 Worker Pool (mHC, ShortConv, RDA, PLE Gate)     |
|   - MLA Latent KV Cache (6.75 KiB/tok) & Matrix Absorption        |
|   - State Snapshot Manager (19.27 MiB/slot)                       |
+-------------------------------+-----------------------------------+
                                |  INpuLinearExecutor (가상 인터페이스)
          +---------------------+---------------------+
          |                                           |
+---------v-----------+                     +---------v-----------+
| XrtLinearExecutor   |                     | HrxLinearExecutor   |
| (flm.exe v1.0.14+)  |                     | (FastFlow-SDK HRX)  |
+---------------------+                     +---------------------+
```

### 5.2 상태 스냅샷(`checkpoint`/`restore`) 및 Prefix Cache 설계
FastFlowLM의 멀티턴 Prefix Cache를 지원하려면 `flm_backend_state_v1`의 `checkpoint()`와 `restore()` 구현이 필수적입니다.
- **MLA 잠재 KV 캐시(6층):** 단순 시퀀스 길이(`seq_len`) 메타데이터 저장만으로 인덱스 롤백 완료 (추가 메모리 복사 0 B).
- **RDA 순환 상태(18층 × 1.00 MiB = 18.00 MiB) + ShortConv 상태(18층 × 72 KiB = 1.27 MiB):** 비가역적 순환 상태이므로 슬롯당 **19.27 MiB**를 연속 버퍼에 `memcpy`(약 0.3 ms)해 스냅샷을 저장·복원합니다.

### 5.3 필수 안전 불변 규칙 (Known Pitfall Guardrails)
1. **Shim DMA 큐 완전 드레인 (`#1172`, `#1182`):** 모든 NPU 커널 시퀀스 종료 시 출력(C) 큐뿐만 아니라 입력(A, B) DMA 완료 토큰까지 모두 소비(drain)해 255번째 호출 ERT 타임아웃을 원천 차단합니다.
2. **호스트 CPU 워커 스레드 상한 (`#882`, `#961`):** OpenMP 무제한 스핀-웨이트를 금지하고, NPU 제출 스레드와 경합하지 않는 **고정 소수 스레드 풀(예: Zen 5 코어 기준 4스레드 이하, 블로킹 대기)**만 사용합니다.
3. **C ABI 예외 경계 보호:** `flm_model_extension_v1`의 모든 C 콜백 진입점에서 C++ 예외를 `catch(...)`로 포착하고 `flm_error_sink_v1`을 통해 오류 메시지를 반환합니다.

---

## 6. Windows 11 + WSL2 하이브리드 개발 워크플로우

- **1차 실행/빌드 타깃 (Path A — XRT 기반 안정 경로):**
  - Windows 11 네이티브에서 MSVC(Visual Studio) + CMake + Ninja로 `raon_model_extension.dll`을 빌드하고, 설치된 `flm.exe` (`v1.0.14+`, NPU 드라이버 `≥ 32.0.203.311`)에 `--model-extension`으로 로드합니다.
  - Phase 3 커스텀 `.xclbin`(Peano + `mlir-aie`) 컴파일은 **WSL2 `Ubuntu-24.04`**에서 수행한 뒤 산출물(`.xclbin`)을 Windows 번들 폴더로 복사해 바로 실행합니다.
- **병행 실험 타깃 (Path B — FastFlow-SDK HRX 경로):**
  - Windows Python 3.12 가상환경에 `fastflow-sdk`를 설치하고(`$env:CXX="cl"`), `amd/IRON` Python API로 커널 프로토타이핑 및 `HrxLinearExecutor` 검증을 수행합니다.
- **오라클 검증 가속:**
  - 로컬 CUDA GPU(예: 외장/노트북 RTX GPU) 또는 CPU 환경에서 `KRAFTON/Raon-1-nano` PyTorch BF16/FP32 참조 스크립트를 구동해, 입력 고정 층별 리플레이(Layer 0 RDA, Layer 3 MLA, Layer 11 MLA, Layer 23 MLA, 최종 로짓) 골든 텐서와 `imatrix` 캘리브레이션 데이터를 고속 생성합니다.

---

## 7. 단계별 구현 로드맵 및 통과 게이트 (Exit Gates)

| 단계 | 목표 및 산출물 | 예상 기간 | 필수 통과 게이트 (Exit Criteria) |
| :--- | :--- | :---: | :--- |
| **Phase 0** | 개발 환경 완성(Python 3.12, Ninja, 참조 레포 클론), PyTorch 오라클 덤프 스크립트, 토크나이저 정합성 검증, 최소 C ABI 더미 확장 스모크 테스트 | 0.5–1일 | 1) 한국어·영어·특수 토큰(`259200`, `259202`, `<think>`)에서 `tokenizers-cpp` ≡ HF `AutoTokenizer` 100% 일치<br>2) `flm --model-extension` 로드 성공 |
| **Phase 1** | `raon1_nano` 혼합 정밀도 Q4NX 변환기 구현 (세로 융합 패킹, $W_{UK}/W_{UV}^T$ 분리, PLE `Q8_0 mmap`, imatrix 지원) | 3–4일 | 1) Q4NX 헤더/오프셋/정렬 검증 스크립트 통과<br>2) 역패킹 가중치 vs 원본 양자화 가중치 코사인 유사도 **≥ 0.9999** |
| **Phase 2** | **Zero-Custom-xclbin 하이브리드 MVP** (`raon_core` + `XrtLinearExecutor` + `qwen_xml` 프론트엔드 + 19.27 MiB `checkpoint`/`restore`) | 1.5–2주 | 1) 비양자화 경로 층별 입력 고정 리플레이 상관계수 **1.0000**<br>2) 혼합 양자화 E2E 한국어 Thinking 응답 정상 생성 및 KL 발산 검증 |
| **Phase 2.5** | **WY-표현 청크 병렬 RDA (`C=64`)** CPU/하이브리드 구현 및 구간별(DMA/디스패치/CPU) 프로파일링 | 3–5일 | 1) 직렬 루프 대비 4K–16K 프리필 출력 오차 허용치 이내 & TTFT 단축 확인<br>2) Phase 3 최적화 타깃 병목 리포트 확보 |
| **Phase 3** | 커스텀 IRON 커널 (`RDA_prefill.xclbin` 32타일 V-분할, 장문 NPU MLA, Q4_K `lm_head` 옵션) + 그래프/SwiGLU 융합 + DMA 완전 드레인 | 2–3주 | 1) 255회+ 연속 호출 시 DMA 큐 누수 0건<br>2) 1K–32K 실측 벤치마크(목표 디코드 30–45 tok/s, 262K 수용) 달성 |
| **Phase 4** *(선택)* | `Raon1NanoMTP` 투기적 디코딩(`flm_backend_speculation_v1`) 연동 및 다중 XDNA 2 기기용 `extension.json` 릴리스 패키징 | 유동적 | 멀티 XDNA 2 기기 교차 검증 및 OpenAI API E2E 테스트 통과 |
