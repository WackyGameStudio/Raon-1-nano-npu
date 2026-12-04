# KRAFTON Raon-1-nano의 AMD Ryzen AI XDNA 2 NPU (FastFlowLM) 포팅 기초 조사 보고서

> **문서 성격:** 본격적인 구현 착수 전 수행한 기초 기술 조사 정리본입니다. 본 문서에서 도출된 미확인 질문(PLE 게이트 위치, 채팅 포맷 등)의 소스 코드 레벨 확정 결과와 개선된 실행 아키텍처는 [상세 아키텍처 설계 및 로드맵 (`02-architecture-and-roadmap.md`)](02-architecture-and-roadmap.md)에 반영되어 있습니다.

---

## 요약

`KRAFTON/Raon-1-nano`를 AMD Ryzen AI XDNA 2 NPU(기준 플랫폼: Ryzen AI 7 350 / Krackan Point, `aie2p` / `npu2`)의 FastFlowLM(FLM) 환경에서 구동하는 작업은 기술적으로 타당하며 메모리·대역폭 효율 면에서 NPU에 매우 유리한 구조이다. 그러나 기존 공개 도구인 `ROCm/FLM_Q4NX_Converter`만으로 가중치를 변환해 즉시 실행할 수는 없다.

2026년 12월 기준 `ROCm/FastFlowLM`(v1.0.14–v1.0.15) 공식 카탈로그에는 `raon1_nano` 아키텍처 엔진과 NPU 커널(`.xclbin`)이 존재하지 않으며, `FLM_Q4NX_Converter`는 이미 엔진이 구현된 모델의 파인튜닝 가중치만 Q4NX 레이아웃으로 재배치하는 도구이기 때문이다. 따라서 본 프로젝트는 단순 포맷 변환이 아니라 신규 하이브리드 아키텍처의 NPU 연산자 컴파일, C++ 모델 확장(Model Extension) 엔진 구현, 혼합 정밀도 Q4NX 변환기 확장을 아우르는 풀스택 포팅 작업으로 설계해야 한다.

2026년 하반기 FastFlowLM이 AMD ROCm 조직(`ROCm/FastFlowLM`)으로 편입되면서 과거 폐쇄형 바이너리 블롭(blob) 중심이던 NPU 엔진 개발 경로가 외부 개발자에게도 개방되었다. 핵심 진입점은 `FastFlow-SDK`(`--model-extension` 플러그인 + `amd/IRON` 연산자 컴파일러 + HRX 런타임)와 저장소 내 MIT 라이선스 개발 키트(`flm-dev-kit/` 및 오픈소스화된 `gemma4e_npu` 엔진 소스)다.

Raon-1-nano는 총 3.13B(MTP 제외) 파라미터 중 절반 이상(1.60B)이 룩업 전용 **Per-Layer Embedding(PLE)** 테이블이고 매 토큰 행렬 연산에 참여하는 활성 가중치는 1.53B(연산 코어 1.13B + 공유 `lm_head` 0.40B)에 불과하다. 이에 따라 XDNA 2의 통합 메모리 대역폭과 4×8 타일 어레이에 맞춰 설계하면 1K–32K 컨텍스트에서 실용적인 디코드 속도와 262K 초장문 수용력을 동시에 확보할 수 있는 여지가 크다.

다만 Raon-1-nano는 기존 FastFlowLM 공식 엔진 중 어느 단일 모델에도 없는 4가지 비표준 연산 구조(**Raon Delta Attention**, **NoPE Gated MLA**, **4-스트림 Raon-mHC**, **Per-Layer Embeddings**)를 한 모델에 결합하고 있다. 아래에서는 모델 수식·파라미터 감사, Krackan Point XDNA 2 하드웨어 매핑 제약, FastFlowLM/FastFlow-SDK 내부 확장 구조, 혼합 정밀도 Q4NX 양자화 및 성능 루프라인 추정, 그리고 런타임 서빙 통합 요건을 정리한다.

---

## 1. Raon-1-nano 아키텍처 해부 및 포팅 핵심 제약

`KRAFTON/Raon-1-nano`는 크래프톤 AI가 자체 학습한 30B-A4B MoE 모델(Raon-1 mini preview)을 MoE-to-Dense 프루닝 및 지식 증류(arXiv:2605.28207)로 압축한 뒤, 한국어·영어 3조(3T) 토큰 추가 사전학습(CPT), 지도 미세조정(SFT)·온폴리시 증류(OPD), 강화학습(RL)을 거쳐 공개한 Apache 2.0 라이선스 온디바이스 모델이다. 상업적 활용과 수정·재배포에 라이선스 제약이 없으며, 2026년 12월 기준 메인라인 `llama.cpp`에는 상위 모델인 Raon-1-mini-preview만 병합(PR #32176)되었고 Raon-1-nano는 크래프톤 포크(`krafton-ai/llama.cpp` `raon-1-nano` 브랜치)를 참조할 수 있다.

| 항목 | 명세 (`KRAFTON/Raon-1-nano`) | 포팅 시 핵심 유의사항 |
| :--- | :--- | :--- |
| 모델 타입 / 라이선스 | `raon1_nano` / Apache 2.0 | 상업용 NPU 패키지 재배포 가능 |
| 총 레이어 수 및 배치 | 24층 = 18 RDA + 6 Gated MLA (3:1 교차) | MLA 위치(1-based): 4, 8, 12, 16, 20, 24층 |
| 히든 / FFN 차원 | `hidden_size=1536`, `intermediate_size=6144` (SiLU SwiGLU) | 1536과 6144 모두 128·256의 배수로 NPU 정렬 양호 |
| 어휘 크기 / 임베딩 | `vocab_size=259,840`, `tie_word_embeddings=True` | `259,840 = 1015 × 256`; `lm_head` 패딩 불필요 |
| 위치 인코딩 / 최대 문맥 | NoPE(`rope_parameters=null`) / 262,144 토큰 | `configuration_raon1_nano.py` 기본값은 65,536이므로 반드시 `config.json` 기준 적용 |
| RDA(선형 어텐션) 구성 | 16 헤드, `head_dim=128`, `conv_kernel_size=4`, `rda_decay_rank=128`, `gate_lower_bound=-5.0` | 고정 크기 FP32 순환 상태 `[16, 128, 128]` 유지 |
| Gated MLA 구성 | 32 헤드, `q_lora_rank=512`, `kv_lora_rank=512`, `qk_nope=128`, `qk_rope=64`(비회전), `v_dim=128`, 출력 게이트 활성 | 잠재 KV 캐시 6.75 KiB/토큰(BF16); 6층만 캐시 유지 |
| 잔차 연결 (Raon-mHC) | 4-스트림 하이퍼커넥션(`streams=4`, `post_factor=2.0`, `eps=1e-5`) | 전 층 48개 사이트, 라우팅 연산은 FP32 필수 |
| Per-Layer Embeddings | `per_layer_embedding_dim=256`, `layout_version=2` | `[259840, 24×256]` 1.60B 룩업 테이블 → 디스크 mmap 필수 |
| 특수 토큰 ID | `pad_token_id=259200`, `bos_token_id=None`, `eos_token_id=[259202, 259200]` | `generation_config.json`에서 최종 확인 완료 |
| 보조 MTP 모듈 | `Raon1NanoMTP` 1층(MLA+mHC, PLE 없음), 55M 파라미터 | `model.layers.24.*` 접두사; 기본 추론 미사용(1차 포팅 제외) |

### 파라미터 비대칭성 및 체크포인트 구조 감사

Raon-1-nano의 파라미터 구성은 일반 밀집(dense) LLM과 크게 다르다. 허깅페이스 저장소 메타데이터에는 약 3.53B로 표기되고, 모델 카드에는 3.1B(MTP 포함 3.2B) 및 유효 1.5B로 기재되어 있는데, 그 원인은 다음과 같다.

- **메인 모델 논리적 총 파라미터:** 약 **3.13B** (PLE 룩업 테이블 1.60B + 연산 코어 1.13B + 임베딩/`lm_head` 0.40B)
- **체크포인트 물리적 크기:** 별도 샤드 파일(`model-tied-lm-head.safetensors`, ~798 MB)로 공유 `lm_head`(399.11M × 2 B)가 물리 복제되어 합산 시 3.53B(체크포인트 총 ~7.06 GB)로 표기됨
- 변환기 작성 시 `model.embed_tokens.weight`와 `lm_head.weight`의 중복 적재를 방지하되, NPU 출력 투영(`lm_head`)의 양자화 정밀도를 입력 임베딩과 분리할지 여부는 의도적으로 결정해야 한다.

연산 대 메모리 비율 측면에서 24개 층 전체의 SwiGLU MLP(679.5M), 18개 RDA 선형 투영(292.3M), 6개 MLA 선형 투영(129.6M), PLE 투영·게이트(28.4M)를 모두 합쳐도 약 **1,128.7M(1.13B)** 파라미터에 그친다. 반면 어휘 크기가 259,840으로 매우 크기 때문에 공유 `lm_head`(399.1M)가 디코드 단계 단일 토큰 생성 시 읽어야 하는 전체 활성 가중치의 **26.0%**를 차지한다. 이는 FastFlowLM v1.0.15가 248K 어휘를 가진 Qwen3.5-4B에서 `lm_head`를 `Q8_0`에서 `Q4_K`로 낮춰 디코드 속도를 14–21% 끌어올린 것과 정확히 같은 병목 구조다.

### 1.1 Raon Delta Attention (RDA): Qwen3.5 Gated DeltaNet과의 결정적 차이

18개 층(1–3, 5–7, 9–11, 13–15, 17–19, 21–23층)에 배치된 RDA는 독립적인 삭제(erase)·쓰기(write) 게이트와 채널별 저랭크 감쇠(per-channel low-rank decay)를 결합한 델타 규칙(delta-rule) 순환 계층이다. FastFlowLM이 Qwen3.5의 Gated DeltaNet 커널(`GateDeltaNet_prefill.xclbin`)을 보유하고 있으나, RDA는 채널별 감쇠와 이중 게이트 구조 때문에 기존 커널을 그대로 재사용할 수 없다.

1. **선형 투영 및 단기 인과 합성곱(ShortConv):** 입력 히든 상태(`[B, T, 1536]`)에서 `q_proj`, `k_proj`, `v_proj`, `g_proj`(1536 → 2048, 16헤드 × 128차원)를 계산한 뒤, `q`, `k`, `v` 각각에 커널 크기 4, 바이어스 없는 깊이별 인과 1D 합성곱(`groups=2048`)을 FP32 누적으로 수행하고 SiLU 활성화 함수를 적용한다. 합성곱 상태 캐시는 층당 `[B, 3×2048, 3]`이며 18개 층 합산 시 FP32 기준 **1.27 MiB**다.
2. **FP32 L2 정규화 및 스케일링:** 합성곱을 거친 `q`, `k`(형상 `[B, T, 16, 128]`)를 FP32(`eps=1e-6`)에서 L2 정규화하고 `q`에 `1/√128`을 곱한다.
3. **랭크-128 채널별 감쇠($\log \alpha$):** 병목 선형층 `f_a_proj`(1536 → 128)와 `f_b_proj`(128 → 2048)로 키 차원별 감쇠 원시값을 예측한 뒤 FP32 파라미터 `dt_bias`(2048), `A_log`(16), 하한 제약(`gate_lower_bound = -5.0`)을 조합해 `(-5.0, 0)` 구간의 로그 감쇠를 구한다:

$$\text{scaled} = \exp(A_{\log}) \odot \bigl(f_b(f_a(h)) + \text{dt\_bias}\bigr), \qquad \log \alpha = -5.0 \cdot \sigma(\text{scaled})$$

4. **분리형 이중 게이트(삭제·쓰기 게이트):** `b_proj`(1536 → 16)가 삭제 게이트 $g_{\text{erase}} = \sigma(\beta_{\text{raw}})$를, 독립 투영 `rda_w_proj`(1536 → 16)가 오프셋 $\delta$를 산출해 쓰기 게이트 $g_{\text{write}} = \sigma(\beta_{\text{raw}} + \delta)$를 형성하며, 실제 구현에서는 FP32에서 값 벡터를 리스케일링해 델타 규칙 코어에 통합한다.
5. **FP32 순환 상태 업데이트 및 출력 게이팅:** 고정 크기 상태 행렬 $S \in \mathbb{R}^{B \times 16 \times 128 \times 128}$(FP32, 층당 1.00 MiB, 18층 합계 **18.00 MiB**)을 매 토큰 $t$마다 갱신한 뒤, 헤드별 RMSNorm(`o_norm`)과 시그모이드 출력 게이트 $\sigma(\text{g\_proj}(h))$를 곱해 `o_proj`(2048 → 1536)로 투영한다:

$$S_t = S_{t-1} \odot \exp(\log \alpha_t), \quad \hat{v}_t = S_t k_t, \quad e_t = v_t - \hat{v}_t, \quad S_t \leftarrow S_t + g_{\text{erase}, t} (e_t \otimes k_t), \quad o_t = S_t q_t$$

> **프리필(Prefill) 구현 분기점:** 참조 코드의 `torch_recurrent_rda`는 토큰 직렬 루프이므로 긴 프롬프트 프리필이 느리다. 실용적인 TTFT를 확보하려면 디코드($T=1$)용 순환 경로와 별도로, 프리필($T > 1$)에서는 청크 단위 행렬 곱셈(chunkwise parallel 델타 형태)으로 변환한 커널이 필요하다.

### 1.2 NoPE Gated MLA: 잠재 KV 캐시 및 행렬 흡수(Matrix Absorption) 필수성

4, 8, 12, 16, 20, 24층에 배치된 6개의 Gated MLA 층은 장문 맥락의 정밀 검색을 맡는다. 쿼리는 `q_a_proj`(1536 → 512) → `q_a_layernorm` → `q_b_proj`(512 → 32×192 = 6144)의 2단계 저랭크 투영을 거치고, 키·값은 `kv_a_proj_with_mqa`(1536 → 512+64 = 576)로 압축된 잠재 벡터 `kv_lat`(512차원)와 전 헤드 공유 채널 `k_pe`(64차원)로 분기된다. `mla_use_nope=True` 설정에 따라 64차원의 `k_pe`와 쿼리의 대응 64채널에는 RoPE 회전 연산을 적용하지 않으며(NoPE), 192차원 내적에 `1/√192` 스케일링만 수행한다. 어텐션 출력에는 `g_proj`(1536 → 4096)의 시그모이드 게이트를 원소별 곱셈한 뒤 `o_proj`(4096 → 1536)로 투영한다.

- **비압축 캐시 불가:** `kv_b_proj`(512 → 8192)로 확장한 키(192)와 값(128)을 저장하면 6개 층 합산 토큰당 **120.0 KiB**(BF16)가 소요되어 262K 문맥에서 30.00 GiB로 폭발한다.
- **잠재 KV 캐시 + 행렬 흡수(Matrix Absorption):** `kv_a_layernorm`을 통과한 512차원 잠재 벡터 $c_{KV}$와 64차원 $k_{pe}$의 결합 벡터(576차원)만 BF16으로 캐싱하면 6개 층 합산 토큰당 **6,912 B (6.75 KiB)**로 줄어 32K에서 216.0 MiB, 262K에서도 1.69 GiB에 불과하다.
- 디코드($T=1$) 시 `kv_b_proj`를 키 업프로젝션 $W_{UK}$(`[32, 128, 512]`)와 값 업프로젝션 $W_{UV}$(`[32, 128, 512]`)로 분리해 현재 쿼리의 NoPE 부분에 $W_{UK}$를 흡수($q_{\text{abs}} = q_{\text{nope}} W_{UK}$, 형상 `[32, 512]`)시켜 잠재 캐시 $C_{KV}$와 직접 내적하고, 소프트맥스 가중합 결과(`[32, 512]`)에 $W_{UV}^T$를 후적용한다.

### 1.3 Raon-mHC 4-스트림 잔차 혼합: FP32 정확도와 CPU 오프로딩의 타당성

Raon-mHC는 단일 잔차 스트림을 4개의 병렬 스트림(형상 `[N, 4, 1536]`)으로 확장해 각 어텐션·MLP 서브블록 전후(층당 2개 사이트, 총 48개 사이트)에서 동적 가중 결합과 혼합 기록을 수행한다. `RaonMHC.route()`는 4개 스트림을 평탄화(`[N, 6144]`)해 RMS 정규화한 뒤 $[\phi_{\text{pre}}; \phi_{\text{post}}; \phi_z]$ (`[17, 6144]`)로 투영하고, 4×3 정규직교 헬메르트 기저(Helmert basis) $Q$를 이용해 이중확률 근사 혼합 행렬 $H \in \mathbb{R}^{N \times 4 \times 4}$를 전 과정 FP32로 계산한다:

$$E = Q \cdot \text{reshape}(t_z, [N, 3, 3]) \cdot Q^T, \quad \rho = \max\bigl(0, \max(-E / B)\bigr), \quad \Phi = B + \frac{E}{1 + \rho}, \quad H = (1 - \sigma(\eta)) I_4 + \sigma(\eta) \Phi$$

여기서 $B = \frac{1}{2}(I_4 + \frac{1}{4}\mathbf{1}\mathbf{1}^T)$이며, 출력은 $S_{\text{out}} = H S + h_{\text{post}} \odot \text{branch\_out}$로 갱신된다.

48개 사이트 전체 파라미터가 5.01M(BF16 10.02 MB, Q8_0 5.32 MB)으로 16 MB L3 캐시 안에 수용 가능하고, 디코드 1토큰당 연산량도 약 10 MFLOPs에 불과하다. 반면 출력 차원 17은 NPU 32/64 타일 정렬과 어긋나고 FP32를 요구하므로, **Zen 5 AVX-512 CPU 스레드로 FP32 실행**(약 0.2 ms 추정)하는 설계가 정확도와 지연시간 모두에서 유리하다.

### 1.4 Per-Layer Embeddings (PLE) 및 보조 MTP 모듈

`Raon1NanoPerLayerInputs`는 입력 토큰 ID로 `[259840, 24×256]` 룩업 테이블(1.60B)에서 24개 층의 256차원 벡터를 조회하고, 메인 입력 임베딩(1536차원)을 전역 투영(1536 → 6144)과 RMSNorm에 통과시킨 뒤 두 신호를 융합한다. 이후 각 디코더 층의 MLP 출력 이후 `Raon1NanoPerLayerInputGate`가 해당 층의 256차원 벡터를 GELU 게이트로 결합해 잔차 스트림을 보정한다.

체크포인트에 포함된 55M 파라미터 규모의 보조 모듈 `Raon1NanoMTP`(MLA+mHC 1층, PLE 없음)는 기본 `from_pretrained()` 및 `generate()` 경로에서 사용되지 않으므로 1차 포팅 범위에서 제외하고, 향후 `model_extension.h`의 투기적 디코딩(`flm_backend_speculation_v1`) 훅을 통한 Phase 4 최적화 과제로 분리한다.

---

## 2. 타깃 하드웨어 분석: AMD XDNA 2 (`aie2p` / `npu2`)

기준 타깃인 Ryzen AI 7 350(코드명 Krackan Point, 4 nm)은 Zen 5 + Zen 5c CPU 코어, 16 MB 공유 L3 캐시, Radeon 860M iGPU, 그리고 XDNA 2(`aie2p` / `npu2`) NPU를 통합한 APU다. NPU의 Row 0 인터페이스 타일(shimNOC)은 CPU의 L3 캐시를 경유해 메인 통합 메모리와 통신한다.

| 하드웨어 속성 | XDNA 2 (`aie2p` / Krackan Point 기준) | 설계 및 커널 구현 함의 |
| :--- | :--- | :--- |
| 타일 어레이 토폴로지 | 8열 × 6행 = 32 Compute + 8 MemTile + 8 ShimNOC | 연산 타일은 4행 × 8열(총 32코어) 구성 |
| 연산 타일 L1 SRAM | 데이터 64 KiB + 프로그램 16 KiB / 타일 | RDA 1헤드 FP32 상태(64 KiB)가 L1을 100% 점유 → 헤드 분할 필수 |
| 메모리 타일 L2 SRAM | 512 KiB / 열 × 8열 = 총 4.0 MiB (명시적 관리) | 18층 RDA 상태(18 MiB) 상주 불가 → 층별 DDR 스트리밍 |
| 동작 클록 / 파이프라인 | 정격 1.8 GHz (Krackan 실측 1.808 GHz) | 노출 파이프라인(메모리 로드 8사이클, 스칼라 곱 3사이클) |
| SIMD / 누산기 레지스터 | 512-bit SIMD 12개(`x0–x11`), 누산기 5개 | Versal `aie2ps`(누산기 8개)보다 적어 타일링 시 레지스터 스필 주의 |
| 행렬 연산 처리량 | int8 512 MAC/cycle/tile (이론 58.98 TOPS, 표기 50 TOPS, 실측 51.0–56.28 TOPS); BF16 14.71 TOPS, BFP16-BF16 24.6–28.5 TFLOPS | FLM은 W4A16(BF16 활성) 또는 `dequant_mm_bfp`(블록 부동소수점) 커널로 프리필 가속 |
| 인터커넥트 / 디스패치 지연 | AXI4-Stream 64-bit 버스; 검증 평균 지연 72 µs (IRON 단일 디스패치 고정 오버헤드 약 160 µs) | 토큰당 100회 이상 세분화 호출 시 지연만으로 7–16 ms 소모 → 레이어/가중치 융합 필수 |
| CPU 공유 L3 | 16 MB L3 캐시 | Raon-mHC(10 MB), ShortConv, 단기 디코드 RDA는 Zen 5 AVX-512 처리 유리 |

### 행렬 차원 정렬 감사 (Matrix Dimension Alignment Audit)

FastFlowLM의 Q4NX 포맷은 XDNA 2 행렬 엔진과 Shim DMA 스트리밍에 맞춰 `parallel_size=32` 블록 패킹, Q4_1(32-가중치 블록), Q4_K(256-가중치 슈퍼블록, 32×256 타일)를 전제한다. Raon-1-nano의 모든 선형 투영 행렬(Out × In)을 32, 128, 256 배수 정렬 기준으로 감사한 결과는 아래와 같다.

| 모듈 / 텐서 | 행렬 형상 (Out × In) | `%32` | `%128` | `In % 256` (Q4_K) | FastFlowLM NPU 대응 전략 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `embed_tokens` / `lm_head` | `259840 × 1536` | O | O | O | 패딩 불필요; Q8_0 또는 Q4_K NPU `lm_head` |
| `ple_model_projection` | `6144 × 1536` | O | O | O | 표준 Q4_K / Q4_1 NPU GEMM/GEMV |
| MLP `gate`/`up` / `down` | `6144 × 1536` / `1536 × 6144` | O | O | O | 표준 Q4_K NPU GEMM/GEMV (최대 연산 비중) |
| PLE `gate` / `projection` | `256 × 1536` / `1536 × 256` | O | O | O | 18.9M 소형 → CPU AVX-512 Q8_0 (또는 NPU GEMM) |
| RDA `q,k,v,g_proj` / `o_proj` | `2048 × 1536` / `1536 × 2048` | O | O | O | 입력 투영 융합 가능; 표준 Q4_K |
| RDA `f_a_proj` | `128 × 1536` | O | O | O | 입력 투영과 결합 가능; Q4_K 또는 Q8_0 |
| RDA `f_b_proj` **(예외 1)** | `2048 × 128` | O | O | **X (128 < 256)** | Q4_K 불가(슈퍼블록 256 미달) → 감쇠 정확도 보호 겸 Q8_0/BF16 유지(18층 합계 4.72M) |
| RDA `b_proj`, `rda_w_proj` **(예외 2)** | `16 × 1536` (각) | **X** | **X** | O | 18층 합계 0.88M 극소형 → CPU Q8_0/BF16 실행 또는 결합(`32 × 1536`) |
| MLA `q_a_proj` / `q_b_proj` | `512 × 1536` / `6144 × 512` | O | O | O | 표준 Q4_K (정확도 민감 시 `q_a_proj` Q8_0 고려) |
| MLA `kv_a_proj_with_mqa` **(예외 3)** | `576 × 1536` | O | **X (`%128=64`)** | O | `q_a_proj`/`g_proj`와 결합 + 필요 시 64행 제로패딩 또는 32/64 정렬 커널 |
| MLA `kv_b_proj` | `8192 × 512` | O | O | O | 프리필 시 표준 Q4_K; 디코드 시 $W_{UK}, W_{UV}$ 분리 흡수 |
| MLA `g_proj` / `o_proj` | `4096 × 1536` / `1536 × 4096` | O | O | O | 표준 Q4_K NPU GEMM/GEMV |
| RaonMHC $[\phi_{\text{pre}};\phi_{\text{post}};\phi_z]$ **(예외 4)** | `17 × 6144` | **X** | **X** | O | 48사이트 총 5.01M; Q8_0/BF16 Zen 5 CPU 실행 |

### L1 SRAM 벽 돌파와 하이브리드 NPU+CPU 실행 분할 설계

RDA 헤드당 FP32 상태 `[128, 128]`은 정확히 **64.0 KiB**로, 단일 연산 타일의 L1 데이터 메모리(64 KiB)를 100% 점유한다. 이 상태에서는 입력 벡터, 더블 버퍼링, 스택 변수를 올릴 공간이 남지 않는다.

- **V-차원 2분할 해결책:** 각 타일에 상태의 절반인 `[64, 128]` FP32(**32.0 KiB**)만 적재하면 `16헤드 × 2타일 = 32 연산 타일`이 되어 4×8 어레이를 100% 가동하면서 각 타일에 32.0 KiB의 여유 L1 작업 공간을 확보할 수 있다. 열당 L2 SRAM(512 KiB) 중 상태 스테이징은 128 KiB(25%)만 사용한다.
- **디코드 vs 프리필 하이브리드 분할:** 디코드($T=1$) 시 18개 RDA 층의 순환 상태 업데이트 전체 연산량은 33.0 MFLOPs, 상태 트래픽은 36.0 MiB에 불과해 Zen 5 AVX-512 CPU에서 1 ms 미만(약 0.72 ms 추정)에 처리할 수 있다. 따라서 대형 선형 투영은 NPU에 배치하고, 소규모 FP32 제어·순환 연산은 CPU에 두는 하이브리드 구조가 유리하다.

---

## 3. FastFlowLM 및 FastFlow-SDK 생태계 구조 분석

### 신규 모델 포팅을 위한 두 가지 공식 개발 경로

| 개발 경로 | 핵심 저장소 및 도구 | 라이선스 / 개방 범위 | 특징 및 장단점 |
| :--- | :--- | :--- | :--- |
| **경로 A: FastFlow-SDK (`--model-extension`)** | `ROCm/FastFlow-SDK`, `amd/IRON`, HRX 런타임, `extension.json` | SDK·런타임 MIT, `amd/IRON` Apache 2.0 | 코어 포크 없이 외부 플러그인으로 로드 가능, `iron-gemma4` 템플릿 제공, Windows 네이티브에서 IRON 커널 컴파일 가능. early-access 단계로 릴리스 간 변동 가능. |
| **경로 B: FastFlowLM 코어 / `flm-dev-kit`** | `ROCm/FastFlowLM` (`flm-dev-kit/FLM_DLL`, `FLM_Xclbin`, `src/create_new_model.md`) | 오케스트레이션·`flm-dev-kit/` MIT; 사전빌드 커널 FLM 바이너리 라이선스 | 제품판 `flm`(XRT)과 안정적 통합, 네이티브 CLI/서버 UX 및 `model_extension.h` ABI v1 지원. 커스텀 `.xclbin` 빌드는 Ubuntu 24.04(또는 WSL2) Linux 툴체인 필요. |

### 기존 FastFlowLM 엔진에서의 설계 자산 재사용 감사

| 참조 엔진 / 저장소 | Raon-1-nano와의 구조적 공통점 | 재사용·참조할 핵심 구현 자산 |
| :--- | :--- | :--- |
| **Gemma 4 E2B/E4B 오픈소스 엔진** | Per-Layer Embeddings(256차원) 및 대형 어휘 룩업 테이블 병목 | 오픈소스 C++ 엔진 구조; 토큰·PLE 테이블 `model.q4nx` `read-only mmap`(프라이빗 RAM 3.2–3.9 GiB → 0.3 GiB 절감); `dequant_mm_bfp.xclbin`·`mm.xclbin`·`lm_head.xclbin`; `extension.json` 패키징 |
| **Qwen3.5-2B / 4B 엔진** | 24층, 3:1 하이브리드(18 선형 + 6 풀 어텐션), 16 선형 헤드, `head_dim=128`, FFN 6144, 248K 공유 어휘 | `GateDeltaNet_prefill.xclbin`, `conv.xclbin`, `attn.xclbin`, `layer.xclbin`, `lm_head.xclbin` 분할 구조; `Q4_K` / `Q8_0` / `BF16` 혼합 양자화 스키마 |

### 런타임 요구사항 및 알려진 FastFlowLM 함정

| 항목 | XRT 런타임 (프로덕션 안정판) | HRX 런타임 (FastFlow-SDK / Full ELF) |
| :--- | :--- | :--- |
| **Linux** | 커널 7.0+(`amdxdna`) 또는 `ppa:lemonade-team/stable`; NPU 펌웨어 ≥ 1.1.0.0; `ulimit -l unlimited` | `fastflow-sdk` 패키지; Full ELF 실행 시 NPU 펌웨어 ≥ 1.0.20.31 |
| **Windows** | AMD NPU 드라이버 ≥ 32.0.203.311 | Full ELF 실행 시 드라이버 ≥ 32.0.20101.3760 또는 ≥ 32.0.203.376 (32.0.203.329 이하는 거부) |
| **주의사항** | 안정적 프로덕션 기반 | 프리엠션(preemption) 비활성 권장; 장문 벤치마크 시 XRT와 교차 검증 필요 |

엔진 C++ 구현 시 반드시 피해야 할 내부 버그 패턴은 두 가지다.
1. **Shim DMA 큐 누수 (`#1172`, `#1182`):** `generate_seq`가 출력(C) 큐만 대기하고 입력(A, B) 완료 토큰을 남기면 누적 255번째 호출에서 60초 ERT state 8 타임아웃이 발생한다. 커스텀 시퀀스 생성기는 반드시 **A, B, C 세 개의 Shim DMA 큐를 모두 완전 드레인(drain)**해야 한다.
2. **CPU OpenMP 스레드 경합 (`#882`, `#961`):** 호스트 CPU 스레드 풀이 무제한 스핀-웨이트하면 NPU 제출 스레드와 경합해 디코드 속도가 크게 저하된다. Raon-mHC·디코드 RDA·PLE 게이트용 호스트 CPU 연산은 **소수의 고정 워커 스레드 풀**로 상한을 두고 재사용해야 한다.

---

## 4. 혼합 정밀도 Q4NX 양자화 설계 및 성능 루프라인 예측

### 민감도 기반 혼합 정밀도 Q4NX 가중치 스키마

| 가중치 그룹 | 파라미터 수 | 권장 Q4NX 포맷 | 예상 크기 (십진 MB) | 설계 근거 및 변환 주의사항 |
| :--- | ---: | :--- | ---: | :--- |
| 본체 밀집 투영 (MLP, RDA `q/k/v/g/o/f_a`, MLA `q_a/q_b/kv_a/kv_b/g/o`) | 1,105.1M | `Q4_K` (4.5 bpw, imatrix 권장) | ~621.6 MB | imatrix 적용 시 KL 발산 12–15% 감소. 초기 커널 재사용 시 `Q4_1` 대안 가능. |
| PLE 게이트/투영 (`per_layer_input_gate`, `embedding_projection`) | 28.4M | `Q8_0` 또는 `Q4_K` | ~30.2 MB (`Q8_0`) | 4-스트림 융합/게이트 정밀도 보호 목적 시 `Q8_0` 권장. |
| 공유 입력 임베딩 / `lm_head` | 399.1M | `Q8_0` (품질) / `Q4_K` (속도) | 424.1 MB / 224.5 MB | `Q4_K` 적용 시 디코드 트래픽 약 18% 추가 절감. |
| PLE 룩업 테이블 (`[259840, 24×256]`) | 1,596.5M | `Q8_0` (`read-only mmap`) | 1,696.2 MB (RAM ~0.2 GiB) | 행 단위 mmap 정렬; 디스크 절감 극대화 시 `Q4_K` 선택 가능. |
| 민감 소형 투영 (RDA `f_b_proj`, `b_proj`, `rda_w_proj`, Raon-mHC `phi`) | 10.6M | `Q8_0` 또는 `BF16` | 11.3 MB / 21.2 MB | `f_b_proj`의 `in_dim=128` `Q4_K` 비정렬 및 감쇠·라우팅 민감도 동시 해결. |
| 제어/합성곱/노름 (ShortConv, RMSNorm, mHC `α/b`) | 0.6M | `BF16` | 1.2 MB | 비선형·합성곱 안정성 보장. |
| 초민감 스칼라/상태 (`A_log`, `dt_bias`, mHC `η`, RDA 상태 `S`) | <0.04M | `FP32` (비양자화 필수) | <0.2 MB (런타임 18 MiB) | Raon-1-mini 검증 기준 `FP32` 고정 필수. |

### 성능 루프라인 및 디스패치 민감도

FastFlowLM 공개 벤치마크 기준 Ryzen AI 7 350(Krackan Point, 32 GB DRAM)에서 `Qwen3.5-2B`는 1K `28.92 tok/s`(32K `17.98 tok/s`), 프리필은 1K `626 tok/s` / 16K `1,443 tok/s`를 기록하며, 역산한 Krackan Point NPU의 지속 유효 DMA 대역폭은 **38–51 GB/s** 구간에 형성된다(Strix Halo 등 고대역폭 모델에서는 이보다 높음).

- Raon-1-nano의 1K 컨텍스트 기준 토큰당 디코드 메모리 트래픽은 **1.117 GB/토큰**(`Q8_0 lm_head`) 또는 **0.917 GB/토큰**(`Q4_K lm_head`)으로 `Qwen3.5-2B`(약 1.32 GB/토큰)보다 가볍다.
- **디스패치 민감도:** Krackan Point NPU의 호출당 고정 지연(72–160 µs)을 고려하면, 토큰당 NPU 호출을 100회 이상에서 25–50회 수준으로 압축(가중치 세로 융합 + 체이닝 + CPU 오프로딩)하는 것이 대역폭만큼 중요하다.
- **장문 컨텍스트 유지력:** 32K 컨텍스트에서도 6개 MLA 층의 잠재 KV 캐시 읽기량은 토큰당 216.0 MiB(50 GB/s 기준 약 4.32 ms 추가)에 그쳐 1K 대비 속도 하락이 완만하고, 128K(864 MiB/토큰) 및 262K(1,728 MiB/토큰)까지 수용 가능하다.

---

## 5. 런타임 서빙 통합 요소: 토크나이저, Chat Template, Thinking 및 샘플링

- **Thinking 기본 활성화:** `chat_template.jinja`는 기본적으로 `enable_thinking=true`일 때 `` `<think>\n` ``을 프리필한다. 한국어 문서 RAG 평가(bric.pe.kr, 299문항)에서 Thinking 활성화 시 60.9%를 기록한 반면 비활성화 시 36.8%로 급락했으므로, 기본 프로파일에서 Thinking 활성화와 `truncate_history_thinking=false`, 충분한 `max_tokens`(권장 ≥ 4,096)를 보장해야 한다.
- **작업 유형별 샘플링 이원화:**
  - 일반 대화·QA: `temperature=0.1`, `presence_penalty=1.5` (`generation_config.json` 기본값)
  - 공식 지식 벤치마크: `temperature=0.7`
  - 에이전트·도구 호출·코드 생성: `temperature=1.0`, `presence_penalty=0.0` (JSON·구문 토큰 손상 방지)
- **토크나이저 정합성:** FastFlowLM은 `MLC-ai/tokenizers-cpp`(HF `tokenizer.json` 직접 로드)와 `Google/minja`를 사용한다. 크래프톤이 `llama.cpp` 포크에서 CJK BPE 정규식을 별도 수정했던 전례가 있으므로 `tokenizer.json`을 `tokenizers-cpp`로 로드했을 때 한국어·영어·특수 토큰(`` `<think>` ``, `259200`, `259202`) ID가 HuggingFace `AutoTokenizer`와 100% 일치하는지 Phase 0에서 선행 검증해야 한다.
