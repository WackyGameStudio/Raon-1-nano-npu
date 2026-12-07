# v0.3.0 Optimization & Engineering Improvement Plan

본 문서는 `Raon-1-nano-npu` **v0.2.2**(`M5A`–`M5C` 완료 및 클린룸 E2E 검증 완료) 이후 실제 코드베이스, `model.q4nx` 바이너리 매니페스트, `refs/FastFlowLM` 호스트 런타임, 그리고 로컬 NPU 벤치마크(`CLIcK 100`, `IFBench 12/300`) 실측 결과를 바탕으로 재수립한 **v0.3.0 성능·품질·게임 UX 개선 계획서**입니다.

---

## 1. v0.2.2 현재 상태 및 실측 베이스라인

### 1.1 배포·기능 완료 현황 (`v0.2.2`)
- **확장 ABI / 릴리즈:** `flm.exe v1.0.14+` 호환 C ABI v1 플러그인(`raon_model_extension.dll`), GitHub Actions Windows x64 XDNA 2 자동 릴리즈 CI 및 HuggingFace 원격 `flm pull` (`file_records` SHA-256 무결성 검증 포함) 클린룸 E2E 통과.
- **커스텀 XDNA 2 비트스트림 3종:**
  - `mm_rtm2_glu.xclbin`: Prefill `Q4_K` GEMM + Fused SwiGLU MLP
  - `raon_mla_prefill.xclbin`: 패딩 없는 Raon 전용 FlashAttention (`DH_QK=192`, `DH_V=128`, 32헤드, `G=2` Window-Grouped Split-KV로 최대 `262,144` 컨텍스트 지원)
  - `raon_decode_gemv.xclbin`: 단일 `hw_context` 내 4-모드 통합 (`mode 0`: `Q4_K` GEMV, `mode 1`: 체인 Fused SwiGLU MLP, `mode 2`: `Q8_NPU` `lm_head`, `mode 3`: Zero-Switch Absorbed MLA Decode) — **디코드 컨텍스트 스위치 0회**
- **런타임 아키텍처:** 엔진 내부 멀티-엔티티 Prefix Tree 캐시(LCP + `zero_copy_mla` + LRU), Zen 5c E-코어 게임 병행 모드(`RAON_GAME_MODE=1`, `affinity=0xcccc`, `below_normal`).

### 1.2 단문/콜드 벤치마크 vs 장시간 실전 벤치마크 비교

| 측정 조건 | 지표 | 실측 결과 | 비고 |
|---|---|---:|---|
| **단문/콜드 (`Default Mode`)** | Prefill (`L = 512 / 4K / 8K / 16K`) | `884.89 / 763.01 / 734.20 / 655.19 tok/s` | `raon_mla_prefill` + `mm_rtm2_glu` |
| **단문/콜드 (`Default Mode`)** | Decode `M = 1` (`ctx = 512`) | `31.8 ~ 35.3 tok/s` | 라이브 `flm.exe serve`: 단문 `35.30 tok/s` |
| **단문/콜드 (`RAON_GAME_MODE=1`)** | Decode `M = 1` (`ctx = 512` / `8K`) | `27.8 ~ 29.1 tok/s` / `16.39 tok/s` | `decode_npu_min_mb=0`, `mla_decode(min_kv=4096)` |
| **Prefix Tree 적중** | 공유 세계관/진영 프리픽스 | `1,774 ~ 2,618 tok/s` | `4.4x ~ 8.7x` TTFT 가속 |
| **장시간 연속 (`CLIcK 100`, `Default`)** | 정확도 / 평균 Decode 속도 | **`61.00%`** (`61/100`) / **`18.20 tok/s`** | 공식 BF16 `65.2%` (`-4.20 pp`, 95% CI `[51.2, 70.0]`), `132.0분`, 평균 출력 `1,364` 토큰 |
| **장시간 연속 (`IFBench 12/300` 잠정)** | Strict Prompt / 평균 Decode 속도 | **`75.00%`** (`9/12`) / **`17.45 tok/s`** | 공식 BF16 `75.9%` (전체 300), 평균 출력 `1,696` 토큰 |

> **핵심 괴리 발견:** 단문/콜드 기준으로는 `31.8~35.3 tok/s`가 나오지만, `1.5K~3K` 컨텍스트에서 2시간 이상 연속 생성하는 실전 워크로드(`repeat_last_n=-1`, `presence_penalty=1.5`)에서는 평균 Decode 속도가 **`17.45 ~ 18.20 tok/s`**로 절반 가까이 하락했으며, `<think>` 길이 또한 `600~2,048+` 토큰까지 길어졌습니다.

---

## 2. 정밀 병목 감사 (`model.q4nx` 실측 분해 + 런타임 원인 규명)

### 2.1 `model.q4nx` 활성 디코드 가중치 실측 분해
기존 초안은 `lm_head` 트래픽 비중을 `26%`로 추정했으나, 실제 배포된 `model.q4nx` 매니페스트의 텐서별 바이트를 합산한 실측 결과는 다음과 같습니다.

| 구성 요소 | 텐서 수 | 실측 바이트 | 활성 가중치 비중 | `Default` 실행 주체 | `GameMode` 실행 주체 |
|---|---:|---:|---:|---|---|
| **`lm_head` (`Q8_NPU`, `[8120, 6, 8704]`)** | 1 | **`424.06 MB`** | **`37.63%`** | NPU (`decode_gemv` m2) | NPU (`decode_gemv` m2) |
| **Core `Q4_K >= 3 MB` (`MLP 392.82`, `RDA a_proj 132.99`, `MLA a_g/o 49.78`, `PLE proj 5.46`)** | 79 | **`581.05 MB`** | **`51.56%`** | NPU (`decode_gemv` m0/m1) | NPU (`decode_gemv` m0/m1) |
| **Core `Q4_K < 3 MB` (`RDA o_proj 32.74`, `MLA kv_b 14.55`, `MLA q_b 10.91`)** | 30 | **`58.20 MB`** | **`5.16%`** | **CPU AVX-512** | **NPU (`min_mb=0`)** |
| **소형 `I8`/`F32`/`BF16` (`PLE gate/proj`, `mHC phi`, `RDA f_b`, `ShortConv`, norm 등)** | 782 | **`63.54 MB`** | **`5.64%`** | CPU AVX-512 | CPU AVX-512 |
| **활성 디코드 가중치 총합 (Lookup 제외)** | **892** | **`1,126.85 MB` (`1.049 GiB`)** | **100.00%** | NPU + CPU 하이브리드 | NPU 비중 확대 + E-코어 |
| *(참고) Lookup 전용 (`PLE table 1,796.01 MB`, `embed_tokens 449.00 MB`)* | *4* | *2,245.01 MB* | *(토큰당 수 KB만 읽기)* | *`mmap` / 룩업* | *`mmap` / 룩업* |

### 2.2 왜 NPU가 100%로 안 보이며, 연속 부하에서 `35 → 18 tok/s`로 떨어지는가?
1. **하이브리드 구조 상의 CPU 유휴 간격:** `Gemma 4 E4B`처럼 전 층이 표준 어텐션·MLP인 모델은 FLM이 층 전체를 NPU 커널 시퀀스로 묶어 연속 실행합니다. 반면 `Raon-1-nano`는 18층 **RDA(벡터 감쇠 순환 상태 `[16, 128, 128]`)**, 전 층 **4-스트림 mHC**, 24층 **PLE 게이트**를 CPU AVX-512가 처리하므로 매 토큰 `NPU → CPU → NPU` 대기 구간이 NPU 유휴 시간(낮은 작업 관리자 NPU %)으로 잡힙니다.
2. **`Default Mode`의 중·장문 CPU MLA + 패키지 열/전력 스로틀링:** `Default Mode`는 `decode_npu_min_mb = 3` (`30`개 선형층 = `58.20 MB` CPU 처리) 및 `mla_decode_min_kv = 32768`로 설정되어 있어(`src/core/xrt_linear_executor.cpp`), 벤치마크 주 구간인 `ctx 1.5K~3K`의 6층 MLA 어텐션도 CPU에서 수행합니다. CPU AVX-512 + NPU가 장시간 동시에 전력을 소모하면서 지속 부하 시 패키지 TDP·열 스로틀링이 빠르게 걸립니다.
3. **연산 단위 동기식 XRT 왕복 오버헤드:** `raon_decode_gemv.xclbin`은 단일 `hw_context`로 컨텍스트 스위치는 0회지만, 호스트가 매 GEMV/MLP마다 `run.start() → wait_for_completion()`으로 동기 대기하므로 왕복 레이턴시가 누적됩니다.
4. **FLM 호스트 `Sampler` 비용 및 주의점:**
   - FLM은 기본적으로 `repeat_last_n = 64`만 페널티를 적용하므로(`refs/FastFlowLM/src/include/modules/sampler.hpp`), 장문 사고 루프 억제를 위해 `repeat_last_n = -1`을 쓰면 `259,840` 어휘 스파스 페널티 스캔이 매 스텝 실행됩니다.
   - `top_k = 0`을 명시적으로 전달하면 FLM이 `259,840` 어휘 전체를 정렬해 Decode 속도가 **`31.3 → 20.8 tok/s`**까지 급락하므로(실측 확인), 반드시 FLM 기본 `top_k` 제한을 유지해야 합니다.

---

## 3. v0.3.0 개선 트랙별 상세 분석 및 설계

### Track 1 [최우선 · M6A]: `Q4_K lm_head` 활성화 및 품질·속도 A/B 검증
- **핵심 교정 (코드 이미 95% 구현됨):**
  - [convert_q4nx.py](../scripts/convert_q4nx.py)는 이미 `--lm-head-quant q4_k` 변환 경로를 제공합니다.
  - [raon_model.cpp](../src/core/raon_model.cpp) 역시 `lm_head_is_q8_`, `lm_head_q4k_` 로드·준비(`prepare_q4k_weight`)·추론(`linear_q4k`) 분기를 이미 갖추고 있습니다.
  - [xrt_linear_executor.cpp](../src/core/xrt_linear_executor.cpp)의 `prepare_decode_gemv_locked`가 `mode 0`(`Q4_K` GEMV)을 통해 `dout_pad = 260,096`, `kLmHeadMPerRound = 1,024`, `rounds = 254` 구성을 처리할 수 있습니다.
- **트래픽·속도 기대 효과:**
  - `lm_head` 크기: `424.06 MB (Q8_NPU)` → **`230.97 MB` (`Q4_K`, `404.41 MiB → 220.27 MiB`)**로 **`-193.10 MB` (`-45.5%`)** 절감.
  - 토큰당 전체 활성 디코드 트래픽: **`1,126.85 MB → 933.75 MB` (`-17.14%`)**.
  - 기대 효과: `lm_head` 지연 `~6.7 ms → ~3.5–4.0 ms` 단축, 단독으로 **콜드 `~38–42 tok/s` / 지속 `~21–23 tok/s` (`+14~20%`)** 향상 기대.
- **검증·안정화 체크리스트 (필수):**
  1. `rounds = 254` 규모의 `build_decode_gemv_seq`가 XRT 명령 버퍼 한계 및 `sync_decode_y` 동기화에서 오류 없이 동작하는지 단위 테스트(`lm_head_q4k` vs CPU F32/Q4K 코사인 `>= 0.999`).
  2. **대형 어휘(`259,840`) 품질 검증:** 희귀 한국어 어휘, `<think>...</think>`, `<tool_call>` XML/JSON 구문에서 `Q8_NPU` 대비 **KL 발산**, Top-1 일치율, `CLIcK 100` 회귀 측정(목표: `61.0%` 대비 유의미한 하락 없음).

### Track 2 [단기 고ROI · M6B]: 지속 부하(`18 tok/s`) 방어 및 NPU/호스트 병목 튜닝
- **문제:** 현재 `Default Mode`는 단문 기준 임계값(`decode_npu_min_mb = 3`, `mla_decode_min_kv = 32768`)을 사용해 지속 부하 및 `1.5K~4K` 중문 추론 시 `18 tok/s`까지 하락합니다.
- **수행 과제:**
  1. **레이턴시 분해 프로파일링:** `1,000+` 토큰 지속 생성 중 1토큰 시간(`~55 ms`)을 ① `NPU GEMV/MLP`, ② `NPU lm_head`, ③ `CPU RDA`, ④ `CPU MLA`, ⑤ `mHC/PLE`, ⑥ `XRT 동기 대기`, ⑦ `FLM Sampler (repeat_last_n=-1)`로 정밀 분해 계측.
  2. **오프로드 임계값 재튜닝 매트릭스:** `RAON_DECODE_NPU_MIN_MB` (`0 / 1.5 / 3`) × `RAON_MLA_DECODE_NPU_MIN_KV` (`1024 / 2048 / 4096 / 32768`) 조합을 20~30분 연속 부하에서 측정해 열 스로틀링과 속도의 최적 균형점 도출 (`run_server.ps1` 프로파일 반영).
  3. **XRT 동기 오버헤드 점검:** 연속 NPU 호출 간 불필요한 호스트 BO 동기/패딩 및 스레드 풀 웨이크업 지연 최적화.

### Track 3 [단기 게임 UX 핵심 · M6C]: `<think>` 토큰 예산 제어 & NPC 응답 지연 단축
- **문제:** 실측 결과 `Raon-1-nano`는 쉬운 질문도 `600~700` 토큰, 복합 추론은 `2,048+` 토큰을 `<think>`에 사용합니다. 디코드 속도를 `18 → 40 tok/s`로 올려도 `1,000` 토큰을 생각하면 플레이어는 `25초`를 기다려야 합니다.
- **설계:**
  1. `CLIcK` 평가에서 1턴 절단 문항을 `think: false` 2턴으로 깔끔히 회수(`5.8초` 내 최종 답 산출)한 **2단계 예산 강제(Budget Forcing)** 패턴을 게임 NPC 런타임/샘플 클라이언트 레퍼런스로 정리.
  2. `<think>` 내 반복·과잉 사고를 줄이는 NPC 시스템 프롬프트 템플릿 + 최적 `max_tokens` / `presence_penalty=1.5` / `repeat_last_n=-1` 설정 제공.
  3. (`Default` 서버 기준) `16 tok/s → 30 tok/s` 회복 + `<think>` 예산(`256~512` 토큰) 결합 시 **실제 NPC 체감 대기 시간 `5~12초` 달성**.

### Track 4 [중장기 → 즉시 착수 · M7]: `Raon1NanoMTP` (`54.8M`, $k=1$) 투명 내부 투기적 디코딩
- **로컬 에셋 확인:** [models/Raon-1-nano/mtp/mtp_config.json](../models/Raon-1-nano/mtp/mtp_config.json)에 `num_nextn_predict_layers=1`, `weight_prefix="model.layers.24."`, `parameters=54,841,898` (1층 MLA + Raon-mHC, PLE 없음) 체크포인트가 존재합니다.
- **Gate 1 (`GO` 완료) & Gate 2 우회 해법:**
  1. **Gate 1 — SFT vs RL 모델 간 채택률 실측 (`PASS`):** `CLIcK` + RPG NPC `1,900` 토큰 실측 결과 Overall Top-1 채택률 **`75.16%`** (`<think>` `76.66%`, `<tool_call>` JSON 본문 `96.77%`)로 Gate 1 기준(`>= 60%`)을 통과했습니다.
  2. **Gate 2 우회 — `forward(x_t)` 내부 투명 1-토큰 룩어헤드 (`flm.exe` 무수정):** [automodel.cpp](../refs/FastFlowLM/src/common/AutoModel/automodel.cpp)의 `_shared_generate()`는 확장 모델에 대해 `forward(x_t)`만 1토큰씩 호출하고 `flm_backend_speculation_v1::speculate()`를 호출하지 않습니다. 그러나 `RaonModel::forward(x_t)` 내부에서 직전 정규화 hidden state `h_{t-1}`을 유지하고 있으므로 `flm.exe` 업스트림 PR 없이도 내부 투기적 디코딩이 가능합니다:
     - `forward(x_t)` 시 `Raon1NanoMTP(embed(x_t), h_{t-1})`로 초안 `d_{t+1}`을 생성하고, 24층 타깃을 **`M = 2` 마이크로 배치 `[x_t, d_{t+1}]`**로 실행하여 `logits_t`는 즉시 반환하고 `(d_{t+1}, logits_{t+1}, h_{t+1})` 및 섀도우 상태는 내부에 캐싱합니다 (`mtp_kv_len == current_ctx_len_ - 1` 불변식 유지).
     - 다음 `forward(x_{t+1})` 호출에서 FLM `Sampler`가 선택한 토큰이 `x_{t+1} == d_{t+1}`이면(`~75%` 확률), `O(1)` 포인터 스왑 후 캐싱된 `logits_{t+1}`을 `~0.01 ms`에 즉시 반환합니다. 불일치(`~25%`) 시 섀도우를 폐기하고 곧바로 새 `M = 2` 사이클을 실행합니다.
- **하드웨어 구현 설계:**
  1. **Track 1 (`Q4_K lm_head`) 선행 적용:** `Q4_K`(`~3.41 ms`)로 드래프트·검증 `lm_head` 세금을 절반으로 축소.
  2. **$M = 2$ 마이크로 배치 IRON 커널 (`raon_decode_gemv` `mode 4 / 5` 확장):** 가중치 블록을 Tile L1에 1회만 로드하여 BF16 활성 벡터 2개(`mode 4` GEMV / `mode 5` Fused SwiGLU)를 동시 계산.
  3. **RDA 18층 비가역 상태(`19.27 MiB`) L2-Hot Ping-Pong 섀도우 버퍼:** `step_2_tokens`에서 토큰 0이 `rda_states_`를 제자리 갱신한 직후, L2 캐시에 남은 상태를 읽어 토큰 1 결과를 `conv_states_shadow_` + `rda_states_shadow_`에 기록하여 `19.27 MiB memcpy` 없는 `O(1)` 스왑·롤백을 구현합니다.

### Track 5 [후속 프로파일링 · M8]: M7 이후 병목 분해 및 호스트/NPU 디스패치 최적화
- M7 완성 후 `Default` / `GameMode`에서 사이클별 시간(`MTP`, `Target M=2 NPU ERT`, `H2D/D2H`, `RDA M=2 CPU`, `MLA`, `mHC/PLE`, `<3MB CPU fallback`)을 정밀 프로파일링합니다.
- `M = 2` 기준 `decode_gemv_min_bytes` 재스윕(`0 / 1.5 / 3 MB`), 불필요한 H2D/D2H 싱크 패딩 제거, `xrt::runlist`/비동기 오버랩 여부를 실측 검증해 추가 이득을 확보합니다.

### Track 6 [장기 R&D · v4]: `RDA` 커스텀 AIE2p 커널 + 레이어 체이닝 (NPU 100% 점유 트랙)
- `Gemma 4 E4B` 수준의 작업 관리자 NPU ~100% 점유와 `55+ tok/s`를 달성하려면 18층 RDA 순환 상태(헤드당 `64 KiB` = AIE2p 타일 L1 전체 용량)와 `mHC`까지 NPU 커널로 옮기고 메가-커널로 호스트 동기 대기를 제거해야 합니다.
- L1 스필(Spill) 제어와 XRT 안정성 난이도가 매우 높아 v3에서는 제외하고 v4 장기 연구 과제로 분리합니다.

### Track 7 [보류]: `aie2p-launchlib` 프리필 스위칭 통합
- `G=2` Split-KV와 내부 Prefix Tree 캐시로 게임 NPC 델타 프리필이 이미 `1,774 ~ 2,618 tok/s` 수준이므로 체감 ROI가 낮고, Windows XRT 드라이버/펌웨어 업데이트 종속 리스크가 큽니다. `64K–256K` 초장문 콜드 프리필 반복 요구가 생길 때까지 보류합니다.

---

## 4. 종합 ROI 매트릭스 및 단계별 실행 로드맵

| 단계 | 과제 | 주 타깃 병목 | 실측 / 예상 효과 | 상태 / 판정 |
| :---: | :--- | :--- | :--- | :--- |
| **M6A** | **`Q4_K lm_head` 활성화 & A/B 검증** | 디코드 트래픽 `37.6%` (`424 MB`) | 단문 **`41.58 tok/s` (`+17.8%`)**, 지속 **`24.13 tok/s` (`+33.8%`)**, `CLIcK-25` **`17/25`** (vs `Q8` `16/25`), 용량 **`-193 MB`** | **완료 / `GO`** (배포 권장) |
| **M6B** | **지속 부하 원인 분해 & 임계값 재튜닝** | E-코어 `2.5K~4K` MLA + 호스트 샘플러 확인 | `Sampler(rln=-1)` 오버헤드 `0 ms` 확인, **`GameMode min_kv=2048`** 적용 (`+9.3~10.7%`) | **완료 / 적용** (`xrt_linear_executor.cpp`) |
| **M6C** | **`<think>` 예산 강제 & 게임 NPC 프로파일** | `600~2,048+` 토큰 장문 추론 지연 | RPG NPC **`1.06~1.63 s`** (`34 tok/s`, `<tool_call>` 100%) + 초과 시 `think: false` 회수 | **완료 / 검증됨** |
| **M7** | **`Raon1NanoMTP` ($k=1$) + $M=2$ GEMV + 섀도우 버퍼 (`forward` 투명 우회)** | $M=1$ 메모리 대역폭 천장 | C++ `@512`: **`51.44 tok/s`** (`GameMode 44.80`), `CLIcK-25` **`17/25`** (`42.23 tok/s`), NPC **`0.93~0.96s`** (`<tool_call> 50.4 tok/s`) | **완료 / `GO`** |
| **M8** | **M7 이후 정밀 프로파일링 & 호스트/NPU 디스패치 튜닝** | $M=2$ 임계값 / `mhc`·`ple` 배리어 / CPU `Q8` 재사용 | C++ 64-tok: **`46.23 tok/s`** (`GameMode 42.01`), `@512`: **`52.10`** / `48.67`, NPC **`0.88~0.95s`**, `<tool_call>` **`53.6 tok/s`** | **완료 / `GO`** |
| **보류** | `aie2p-launchlib` / `RDA` 전체 NPU화 | 초장문 콜드 프리필 / 호스트 동기 왕복 | 초장문 +10~20% / NPU 100% | **보류** (`G=2` + Prefix Cache로 현 ROI 낮음) |

---

## 5. 다음 실행 액션 (Next Actions)
1. **체크포인트 커밋:** M6A + M6B + M6C + M7 Gate 1 결과를 로컬 체크포인트로 기록하고 릴리즈 배포는 M7/M8 완주 후로 보류합니다.
2. **M7A (`M=2` IRON 커널):** `raon_decode_gemv.xclbin`에 `mode 4` (`Q4_K` $M=2$ GEMV) / `mode 5` ($M=2$ Fused SwiGLU)를 추가·빌드하고 `XrtNpuLinearExecutor`에서 단위 검증합니다.
3. **M7B & M7C (`54.8M` MTP + 투명 내부 룩어헤드):** `convert_q4nx.py --include-mtp` 변환과 `RaonModel::forward(x_t)` 1-토큰 투명 투기 디코딩 + L2-hot Ping-Pong 섀도우 버퍼를 구현·검증합니다.
4. **M8 (후속 프로파일링 & 최적화):** M7 완료 후 프로파일링을 기반으로 `M=2` 임계값·싱크·디스패치 병목을 추가 개선합니다.

---

## 6. M6A 실측 결과 (`Q4_K lm_head` 전환 A/B — `PASS / GO`)

`scripts/convert_q4nx.py --lm-head-quant q4_k`로 변환한 모델(`artifacts/Raon-1-nano-NPU2-q4k-lmhead`)은 **별도 C++/커널 수정 없이 `raon_decode_gemv.xclbin mode 0` (`rounds=254`) 경로에서 즉시 정상 동작**했습니다.

| 검증 항목 | `Q8_NPU` 기준선 | `Q4_K lm_head` 실측 | 변화 / 판정 |
|---|---:|---:|---|
| **`model.q4nx` / `lm_head` 크기** | `3,371.97 MB` / `424.06 MB` | **`3,178.65 MB` / `230.74 MB`** | **`-193.32 MB`** (`-5.7%` 파일, `-45.6%` 헤드) |
| **오라클 정합 (`verify_q4nx.py --check-e2e`)** | `cos=0.928635`, `KL=0.000047`, Top-1 일치 | `cos=0.919921`, `KL=0.000084`, **Top-1 일치** | `PASS` (KL 증가 `+0.000037` 극미) |
| **단문/중문 (`12 tok` / `256 tok`)** | `35.30` / `32.68 tok/s` | **`41.58` / `37.68 tok/s`** | **`+17.8%` / `+15.3%`** |
| **`<tool_call>` 포맷 검증** | 정상 | **`39.21 tok/s`**, XML/JSON 정확 일치 | `PASS` |
| **동일 `CLIcK-25` 품질 (`seed=42` 첫 25문항)** | `16/25` (`64.0%`, 1턴 `12/25`) | **`17/25` (`68.0%`, 1턴 `13/25`)** | **`+4.0 pp`**, `23/25` 예측 동일 (`parse_fail=0`) |
| **동일 `CLIcK-25` 지속 속도 (`avg_ct ~1,200`)** | `18.03 tok/s` (`1,759 s`) | **`24.13 tok/s` (`1,332 s`)** | **`+33.8%` 가속** (열/대역폭 부담 대폭 완화) |

* **M6A 결론 (`GO`):** 품질 손실 없이(`16/25 → 17/25`) 단문 **`41.58 tok/s`**, 지속 실전 부하 **`+33.8%` (`24.13 tok/s`)** 향상이 검증되었으므로 `Q4_K lm_head`를 v0.3.0 기본 양자화 권장 포맷으로 채택합니다. *(참고: `tests/test_raon_core.cpp`의 `lm_head.weight` 단위 테스트만 `lm_head_quant` 분기 추가 시 `raon_core_test.exe`에서도 직접 검증 가능.)*

---

## 7. M6B 실측 결과 (`lm_head` 지연 분해 · 임계값 스윕 · Sampler 계측)

### 7.1 `raon_core_test.exe --bench` C++ `lm_head` 정밀 A/B (`ctx = 512`)

| 구성 | `lm_head` NPU 단위 (`4 trials`) | 전체 32토큰 중 `lm` 합계 | 32토큰 전체 Decode | 23토큰 Decode |
|---|---:|---:|---:|---:|
| **`Default` + `Q8_NPU` (`min_mb=3`, `min_kv=32768`)** | `6.78 ~ 7.04 ms` | `215.45 ms` (`6.73 ms/tok`) | `32.56 tok/s` (`982.9 ms`) | `32.62 tok/s` |
| **`Default` + `Q4_K lm_head` (`min_mb=3`, `min_kv=32768`)** | **`3.42 ~ 3.57 ms`** (`cos>=0.999992`, `4/4` 일치) | **`109.04 ms` (`3.41 ms/tok`)** | **`35.47 tok/s`** (`902.2 ms`) | **`38.35 tok/s`** |
| **`GameMode` + `Q4_K lm_head` (`min_mb=0`, `min_kv=2048`)** | **`3.55 ~ 3.64 ms`** (`cos>=0.999992`, `4/4` 일치) | **`110.41 ms` (`3.45 ms/tok`)** | **`31.52 tok/s`** (`1,015.2 ms`) | **`32.76 tok/s`** |

### 7.2 NPU 오프로드 임계값 스윕 (`Q4_K lm_head`, 라이브 `flm.exe serve`, 128토큰 생성)

| 설정 (`RAON_DECODE_NPU_MIN_MB`, `RAON_MLA_DECODE_NPU_MIN_KV`) | `ctx = 512` | `ctx = 2500` | `ctx = 4200` | 비고 |
|---|---:|---:|---:|---|
| `Default` (`3 MB`, `32768`) | **`38.29 tok/s`** | **`31.00 tok/s`** | `25.57 tok/s` | P-코어 구간 최적 |
| `Default` (`3 MB`, `4096`) | `34.72 tok/s` | `30.06 tok/s` | **`26.39 tok/s`** | `4K+` MLA 오프로드 우위 |
| `Default` (`3 MB`, `2048`) | `34.73 tok/s` | `26.98 tok/s` | `24.38 tok/s` | P-코어에서는 `2K` 조기 오프로드 손해 |
| `Default` (`0 MB`, `32768`) | `36.31 tok/s` | `28.02 tok/s` | `25.10 tok/s` | 소형 `<3MB` 텐서는 P-코어가 더 빠름 |
| `Default` (`0 MB`, `2048`) | `37.05 tok/s` | `29.13 tok/s` | `26.39 tok/s` | 6턴 연속 평균 `29.72 tok/s` (vs `default_mb3` `31.52`) |
| `GameMode` (`0 MB`, `4096` — 기존 v0.2.2) | `32.66 tok/s` | `24.76 tok/s` | `21.82 tok/s` | Zen 5c E-코어가 `2.5K~4K` MLA 부담 |
| **`GameMode` (`0 MB`, `2048` — v0.3.0 개선 적용)** | **`34.15 tok/s`** | **`27.40 tok/s` (`+10.7%`)** | **`23.84 tok/s` (`+9.3%`)** | **E-코어 MLA 병목 해소, 6턴 연속 `26.98 tok/s`** |

### 7.3 호스트 `Sampler` & 6턴 연속 부하 검증 (`ctx ~ 1500 / 2500`)
* **호스트 `Sampler` 오버헤드 (`ctx~1500`, 192토큰):**
  * `presence_penalty=0.0, repeat_last_n=64`: `33.06 tok/s` (`30.25 ms/tok`)
  * `presence_penalty=1.5, repeat_last_n=64`: `33.68 tok/s` (`29.69 ms/tok`)
  * `presence_penalty=1.5, repeat_last_n=-1`: **`33.92 tok/s` (`29.48 ms/tok`)**
  * **결론:** FLM 스파스 페널티(`repeat_last_n=-1`)의 호스트 오버헤드는 **사실상 0 ms(오차 범위 내)**이며, 이전 `CLIcK`에서 `18 tok/s`로 떨어졌던 주 원인은 호스트 샘플러가 아니라 **`Q8_NPU lm_head`의 대역폭·전력 부담(`18.03 → 24.13 tok/s`, M6A로 `+33.8%` 회복)**과 장문 Thinking 누적 컨텍스트였습니다.
* **코드 반영 완료:** [xrt_linear_executor.cpp](../src/core/xrt_linear_executor.cpp)의 `RAON_GAME_MODE=1` `mla_decode_min_kv` 기본값을 `4096 → 2048`로 하향 적용하고 Release 재빌드 및 `raon_core_test.exe` 전수 검증을 완료했습니다(`Default Mode` 기본값은 `32768` 유지).

---

## 8. M6C 실측 결과 (게임 NPC `<think>` 예산 제어 & `-GameMode` 지연 측정)

`RAON_GAME_MODE=1` (`mla_decode=on(min_kv=2048)`) + `Q4_K lm_head` + 내부 Prefix Cache 조합으로 [npc_budget_bench.py](../scripts/npc_budget_bench.py) (`5`종 RPG NPC 턴 × `4`개 예산 구간 = `20`턴)를 실측했습니다.

| 예산 구간 (`max_tokens`) | 평균 E2E 응답 | 최대(P95) 응답 | 2턴 예산 강제(`bf`) | 평균 Decode 속도 | 비고 |
|---|---:|---:|---:|---:|---|
| `budget_128` | **`1.63 s`** | `2.37 s` | `0 / 5` | `33.8 tok/s` | 첫 캐시 미스 프리필 포함 |
| `budget_256` | **`1.14 s`** | `1.73 s` | `0 / 5` | `33.7 tok/s` | Prefix Cache 적중 (`0.88 ms`) |
| `budget_512` | **`1.16 s`** | `1.90 s` | `0 / 5` | `34.0 tok/s` | 세계관·감정 문맥 정확 |
| `unconstrained (2048)` | **`1.06 s`** | `1.72 s` | `0 / 5` | **`34.3 tok/s`** | 전투 콜아웃 **`0.52 s`**, `<tool_call>` 100% 성공 |

* **핵심 인사이트:**
  1. 명확한 RPG 세계관 + 간결성 지침("불필요한 장광설 없이 바로 행동할 수 있게")을 시스템 프롬프트에 주면, 모델이 Thinking을 끄지 않고도 `<think>`를 `3~7`토큰(`'We need Korean.'`) 수준으로 자율 절제하여 **평균 `1.06~1.16초`의 실시간 NPC 응답**이 가능했습니다.
  2. 단, 복잡한 추론이 섞일 때 `600~2,048+`토큰 사고 폭주가 재발할 수 있으므로(`CLIcK` 실측 확인), 게임 클라이언트에는 `max_tokens=256~512` 상한 + 초과 시 `think: false` 2턴 회수(Budget Forcing)를 안전장치로 결합하는 것이 최선입니다.
  3. 또한 감정 몰입형 NPC는 간결성 규칙을 너무 강하게 주면 다소 사무적인 어조가 되므로 페르소나별 프롬프트 조정이 필요합니다.

---

## 9. M7 Gate 1 실측 결과 (`SFT-MTP` vs `RL-Target` 채택률 및 Go/No-Go 판정)

[eval_mtp_acceptance.py](../scripts/eval_mtp_acceptance.py)를 통해 SFT 단계에서 학습된 `Raon1NanoMTP` (`54,841,898` 파라미터, `model.layers.24.`)가 RL 추가 학습을 거친 타깃 모델의 실제 한국어 출력(`CLIcK` 8문항 + `M6C` RPG NPC 5턴, 총 `1,900` 어시스턴트 토큰)을 $k=1$로 얼마나 정확히 예측하는지 Teacher-Forced 정밀 측정을 수행했습니다 (`artifacts/eval_m7_mtp/acceptance.json`).

### 9.1 구간별 · 도메인별 채택률 실측

| 평가 구간 | 대상 토큰 수 | Top-1 Accept (vs Target Greedy) | Top-3 Hit (vs Target) | Ground-Truth 일치 |
|---|---:|---:|---:|---:|
| **전체 평균 (`overall`)** | **1,900** | **`75.16%`** | **`87.63%`** | `72.11%` |
| **`<think>` 내부 추론 구간** | 1,534 | **`76.66%`** | `89.05%` | `74.38%` |
| **최종 한국어 응답 (`answer`)** | 366 | **`68.85%`** | `81.69%` | `62.57%` |
| **RPG `<tool_call>` 턴 (`npc:tool_quest`)** | 35 | **`94.29%`** (본문 **`96.77%`**) | - | - |
| **RPG 일반 대사 (`lore` / `faction` / `emotion`)** | 121 | `52.6% ~ 80.0%` | - | - |
| **단문 전투 콜아웃 (`combat_callout`)** | 16 | `31.25%` | - | - |

### 9.2 M6A(`Q4_K lm_head`) 실측 기반 XDNA 2 이론 순속도 계산
M6B에서 실측한 `Default Mode` + `Q4_K lm_head` 1토큰 기준(`28.19 ms/tok` = `35.47 tok/s`: 24층 백본 `24.78 ms` + `Q4_K lm_head` `3.41 ms`)과 실측 채택률 $\alpha = 0.7516$ (사이클당 기대 확정 토큰 $= 1 + \alpha = \mathbf{1.7516\text{ tokens/cycle}}$)을 대입한 결과는 다음과 같습니다.

* **MTP 1스텝 드래프트 비용 ($k=1$):** 1층 MLA/mHC(`~1.2~1.5 ms`) + `Q4_K lm_head`(`3.41 ms`) ≈ **`4.6 ~ 5.0 ms`**
* **$M=2$ 타깃 검증 비용 ($M=2$ 마이크로 배치 커널 가정, 가중치 1회 읽기):** `24.78 ms × (1.05~1.15)` + `Q4_K lm_head` ≈ **`29.5 ~ 32.5 ms`**
* **사이클 총 소요 시간:** **`~34.4 ~ 37.5 ms`** → **이론 실효 속도 `~46.7 ~ 50.9 tok/s`**
  * vs `Q4_K lm_head` 단독 (`35.47 tok/s`): **`+31.7% ~ +43.5%` 순가속**
  * vs `v0.2.2 Q8_NPU` (`32.56 tok/s`): **`+43.4% ~ +56.3%` 순가속**
  * *(참고: 만약 M6A 없이 기존 `Q8_NPU lm_head` `6.73 ms`로 MTP를 돌렸다면 드래프트+검증 양쪽 세금으로 사이클당 `+6.64 ms`가 추가되어 순속도가 `~40~42 tok/s`에 그쳤을 것입니다.)*

### 9.3 최종 판정: **M7 Gate 1 통과 (`GO`) → Gate 2 우회 방식으로 즉시 착수**
* SFT/RL 차이에도 불구하고 실제 한국어 추론과 XML `<tool_call>` JSON에서 **Top-1 `75.16%` (도구 호출 본문 `96.77%`)**를 기록해 Gate 1 기준(`>= 60%`)을 여유 있게 통과했습니다.
* **M7 Gate 1 (`GO` 완료) & Gate 2 우회 구현 완료:**
  * [eval_mtp_acceptance.py](../scripts/eval_mtp_acceptance.py) (`CLIcK` + `M6C` RPG NPC `1,900` 토큰)에서 Overall Top-1 채택률 **`75.16%`** (`<tool_call>` 본문 `96.77%`)를 달성해 Gate 1을 통과했습니다.
  * FLM `automodel.cpp` 수정 없이 `RaonModel::forward(x_t)` 내부 투명 1-토큰 투기 디코딩(Section 10)을 구현·검증 완료했습니다.

---

## 10. M7 실측 결과 (`M=2` IRON 커널 · `Raon1NanoMTP` · 투명 1-토큰 투기 디코딩)

### 10.1 M7A — $M = 2$ 통합 AIE2p IRON 커널 + `model.q4nx` 변환
* **커널 확장 ([decode_gemv_aie.py](../kernels/raon_decode_gemv/iron/decode_gemv_aie.py), [q4k_core.h](../kernels/raon_decode_gemv/kernel/q4k_core.h), [qmm.cc](../kernels/raon_decode_gemv/kernel/qmm.cc)):**
  * 단일 `hw_context` 내 `mode 4` (`Q4_K` $M=2$ GEMV) 및 `mode 5` ($M=2$ Fused SwiGLU MLP) 추가, `noinline` 공유 헬퍼 및 파이프라인 루프로 16 KiB AIE2p 프로그램 메모리 제약 준수 (`core_0_2.elf .text = 15,600 B <= 16,384 B`, 타일 L1 `49.44 KiB / 64 KiB`).
  * XDNA 2 실기 단위 검증: `lm_head_q4k` `M=2` **`3.557~3.568 ms`** (`1.016x` of `M=1`, `cos >= 0.999994`, 두 토큰 argmax 100% 일치), `Fused Decode MLP` `M=2` **`0.379~0.416 ms`** (`cos >= 0.999905`), `rda.qkvgf_a` `M=2` **`0.203~0.208 ms`**.
* **변환기 ([convert_q4nx.py](../scripts/convert_q4nx.py)):** `--include-mtp`로 `model.layers.24.*` (`Raon1NanoMTP` `36.61 MB`)를 `model.q4nx`에 통합 패킹 (`3,215.26 MB` / `2.994 GiB`, `950` 텐서 — 기존 `v0.2.2 Q8_NPU` 대비 여전히 **`-156.71 MB`** 절감).

### 10.2 M7B & M7C — C++ MTP 정합, 투명 1-토큰 룩어헤드 & 회귀 검증
* **PyTorch BF16 vs C++ `Raon1NanoMTP` 정합:** `cos = 0.937823` (동일 프롬프트에서 Q4_K 타깃 모델 자체의 PyTorch BF16 대비 `cos = 0.929379`, Q8_NPU 타깃 `0.931594`를 상회) 및 **Top-3 드래프트 토큰 `[1826, 217211, 194357]` 100% 일치**.
* **탐욕(Greedy) 64-토큰 A/B & 상태 불변식 (`tests/test_raon_core.cpp`):**
  * `step 0..10` 전 스텝 `cos = 0.999812 ~ 0.999982`, `step 10`에서의 단일 차이는 동일 로짓 값(`tie_gap = 0 ~ 0.25`)의 1-ULP BF16 반올림 타이브레이크 확인.
  * `spec_.valid == true` 상태에서의 `checkpoint()/restore()` 4스텝 비트 일치(bit-exact), Prefix Tree Cache 6턴 멀티엔티티·LRU 테스트(`cos = 1.0` / `0.99965`), `v0.2.2 Q8_NPU` 회귀 테스트(`cos = 0.9991`) 모두 `exit 0` 통과.
* **C++ `raon_core_test.exe --bench` (`@ctx=512`, 32토큰):**
  * **`Default Mode`:** **`51.44 tok/s`** (`622.13 ms`, `spec: cyc=17, hit=15, miss=1`, `mtp=88.12 ms`, `lm=58.95 ms`, `mlp=161.43 ms`, `rda_proj=109.00 ms`, `mla_attn=55.77 ms`, `cpu_fb=457`).
  * **`GameMode` (`RAON_GAME_MODE=1`):** **`44.80 tok/s`** (`714.24 ms`, `spec: cyc=17, hit=15, miss=1`, `mtp=94.60 ms`, `mla_attn=95.30 ms`, `disps=1492`, `cpu_fb=0`).

### 10.3 라이브 `flm.exe serve` A/B · `CLIcK-25` · `M6C NPC` 실측 비교

| 평가 항목 | `MTP=OFF` (`Q4_K`) | `MTP=ON` (`RAON_MTP=1`) | 향상 / 비고 |
|---|---:|---:|---|
| **`Default` 단문 (`57 tok`) / 256토큰 한국어 (`think=false`)** | `39.56` / `38.53 tok/s` | **`42.26` / `41.48 tok/s`** | `gen_256` `+7.7%` |
| **`Default` 장문 (`2,973 tok`) / `<tool_call>`** | `34.87` / `35.17 tok/s` | **`37.04` / `49.31 tok/s`** | `<tool_call>` **`+40.2%`** (`0.629 s`) |
| **`Default` `CLIcK-25` (`seed=42`, `max_tok=2048`)** | `17/25` (`24.13 tok/s`, M6A) | **`17/25 (68.00%)`, `42.23 tok/s`** | **정확도 손실 0 / 실전 지속 속도 `+75.0%`** (vs `v0.2.2 Q8` `2.34x`) |
| **`GameMode` 256토큰 / 장문 (`2,973 tok`) / `<tool_call>`** | `34.94` / `26.98` / `30.85 tok/s` | **`37.94` / `31.56` / `41.76 tok/s`** | 장문 **`+17.0%`**, `<tool_call>` **`+35.4%`** |
| **`GameMode` NPC (`budget_128 / 256 / 512 / 2048` 평균 지연)** | `1.63 / 1.14 / 1.16 / 1.06 s` (M6C) | **`1.27 / 0.94 / 0.93 / 0.96 s`** | **전 구간 `1초` 이내 응답**, `<tool_call> 50.1~50.4 tok/s`, `bf=0/20` |

> **M8 개선 타깃 도출:** M7 1사이클(`MTP` + `step_2_tokens`)이 `Default` 기준 `~36.7 ms`(`M=1` `25.4 ms` 대비 `1.44x`)를 소모하고 있으며, 프로파일상 ① `Default` `cpu_fb=457` (`M=2` 소형 선형층 `<3 MB` 임계값 재검토), ② `mtp_predict_next_token` CPU 오버헤드(`259,840` 스칼라 argmax, `run_mla_attn_step_for_layer` 힙 할당), ③ `mhc`/`ple`의 `T=2` 스레드풀 배리어(사이클당 264회) 및 `Q8` `m_tokens=2` 중복 읽기가 핵심 최적화 대상입니다.

---

## 11. M8 실측 결과 (임계값 스윕 · 호스트/CPU 벡터화 · $M=2$ 재사용 최적화)

### 11.1 M7 이후 임계값 스윕 (`Default` & `GameMode`, `--bench`)
* **`mla_decode_min_kv` 검증:**
  * `Default` `@ctx=2048`에서는 4 P-코어의 CPU `run_mla_batch(2)` (`145.47 ms`, **`46.69 tok/s`**)가 NPU 2×1 오프로드(`248.77 ms`, `38.74 tok/s`)보다 압도적으로 빠르므로 **`mla_decode_min_kv = 32768`** 유지를 확정했습니다.
  * `GameMode`는 `@ctx=512`에서는 CPU (`45.01 > 40.59 tok/s`), `@ctx>=2048`에서는 NPU MLA가 E-코어를 대체하므로 기존 **`min_kv = 2048`, `min_mb = 0`**이 전 구간 최적임을 재확인했습니다.
* **$M = 1$ vs $M = 2$ 비대칭 임계값 발견 (`m2_decode_gemv_min_bytes`):**
  * `M = 1`에서는 `3.0 MB`가 `1.5 MB`보다 빠르지만(`38.52 > 37.04 tok/s`), **$M = 2$ 마이크로 배치에서는 `1.5 MB` (`1,572,864 B`)가 `rda.o_proj`/`mla.q_b` (`1.73 MB`)를 NPU로 통합해 `Default` 64-tok 속도를 `+7.3%` 향상**시킵니다. [xrt_linear_executor.cpp](../src/core/xrt_linear_executor.cpp)에서 `m_tokens == 1` (`3 MB`)과 `m_tokens == 2` (`1.5 MB`) 임계값을 분리 적용했습니다.

### 11.2 적용된 M8 호스트/CPU/실행기 최적화 ([raon_model.cpp](../src/core/raon_model.cpp), [cpu_linear_executor.cpp](../src/core/cpu_linear_executor.cpp))
1. **초소형 `T <= 4` 스레드풀 배리어 264회/사이클 제거:** `run_mhc_route_batch`, `run_mhc_agg_norm_batch`, `run_mhc_mix_batch`, `run_ple_gate_batch`의 소규모 벡터 루프를 `T <= 4`일 때 인라인 실행하고, `step_2_tokens`의 2× `run_ple_gate`를 `run_ple_gate_batch(L, 2, ...)`로 통합.
   * **실측 절감 (`32tok @ctx=512`):** `Default` `mhc` **`47.67 → 15.11 ms (-68.3%)`**, `ple` **`23.04 → 14.83 ms (-35.6%)`** / `GameMode` `mhc` **`49.98 → 20.35 ms (-59.3%)`**, `ple` **`31.38 → 16.82 ms (-46.4%)`**.
2. **CPU `Q8`/`BF16` $M = 2$ 2-토큰 가중치 재사용 (`compute_q8_rowmajor_block`, `compute_bf16_f32_block` `t + 2 <= m_tokens`):** `mhc.phi`, `ple_gate`, `ple_proj`, `rda.f_b_proj`, `rda.b_w_proj`의 사이클당 **`~28.5 MB`** 중복 가중치 읽기·역양자화 제거.
3. **AVX-512 벡터화 & 힙 할당 제거:** `argmax_bf16_avx512`(`259,840` 로짓), `compute_normed_hidden_with_weight`, `decode_q8_row_to_bf16` AVX-512 전환, `run_mla_attn_step_for_layer`·`mtp_populate_kv_range` 재사용 스크래치 버퍼화, `step_2_tokens` NPU MLA 경로 레지스터 `W_UK`/`W_UV` 2-토큰 공유.

### 11.3 `v0.2.2 (Q8_NPU)` → `M6 (Q4_K)` → `M7 (MTP)` → `M8` 종합 실측 비교

| 워크로드 / 지표 | `v0.2.2 (Q8_NPU)` | `M6A/B/C (Q4_K)` | `M7 (MTP)` | **`M8` (최종)** | 비고 / 향상 |
|---|---:|---:|---:|---:|---|
| **C++ `Default` Decode 64-tok (`28-tok prompt`)** | - | `38.26 tok/s` (`MTP=OFF`) | `40.92 tok/s` | **`46.23 tok/s`** | vs `MTP=OFF` **`+18.3%`~`+20.8%`** |
| **C++ `Default` Decode `@ctx=512 / 2048` (`32tok`)** | `32.56 tok/s` (`@512`) | `35.47 tok/s` (`@512`) | `51.44` / `46.69 tok/s` | **`52.10` / `45.91 tok/s`** | vs `v0.2.2 @512` **`+60.0%`** |
| **C++ `GameMode` Decode 64-tok (`64/64` 일치)** | - | `33.10 tok/s` (`MTP=OFF`) | `37.77 tok/s` | **`42.01 tok/s`** | vs `MTP=OFF` **`+22.0%`~`+26.9%`** |
| **C++ `GameMode` `@ctx=512 / 2048` (`32tok`)** | `29.1 tok/s` (`@512`) | `31.52 tok/s` (`@512`) | `44.80` / `37.68 tok/s` | **`48.67` / `39.46 tok/s`** | vs `v0.2.2 @512` **`+67.3%`** |
| **라이브 `flm.exe` `Default` 단문 / 256토큰 한국어** | `35.30` / `32.68 tok/s` | `41.58` / `37.68 tok/s` | `42.26` / `41.48 tok/s` | **`42.98` / `42.55 tok/s`** | vs `v0.2.2` **`+21.8%` / `+30.2%`** |
| **라이브 `flm.exe` `Default` `<tool_call>` / `3K` 장문** | - | `39.21` / `31.00 tok/s` | **`49.31`** / `37.04 tok/s` | **`48.48` / `38.26 tok/s`** | vs M6A/M6B **`+23.6%` / `+23.4%`** |
| **라이브 `flm.exe` `GameMode` 256토큰 / `<tool_call>` / `3K`** | `-` / `-` / `21.82 tok/s` (`4K`) | `34.15` / `-` / `27.40 tok/s` | `37.94` / `41.76` / `31.56 tok/s` | **`40.87` / `46.20` / `33.74 tok/s`** | vs `MTP=OFF` **`+17% ~ +50%`** |
| **라이브 `GameMode` NPC (`budget_512` / 무제한 평균)** | - | `1.16 s` / `1.06 s` | `0.93 s` / `0.96 s` | **`0.89 s` / `0.88 s`** (`<tool_call> 53.6 tok/s`) | **모두 `1초` 미만** (`-23.3%` vs M6C) |
| **모델 용량 / 한국어 정확도 (`CLIcK-25`)** | `3,372 MB` / `16/25` | `3,179 MB` / `17/25` | `3,215 MB` / `17/25` (`42.23 tok/s`) | **`3,215 MB` (`MTP` 포함) / `Q8_NPU` 회귀 `PASS`** | **`-157 MB` / `+1문항`** (`CLIcK` M7 `+134%`) |

---

## 12. v0.3.0 GameMode 공식 공개 벤치마크 실측 및 분석 (`CLIcK-100` · `IFBench-300`)

`v0.3.0` (`Q4_K lm_head` + `Raon1NanoMTP k=1` + M8) 최종 릴리즈 빌드 + **`RAON_GAME_MODE=1`** (`affinity=0xcccc`, `below_normal`, `decode_npu_min_mb=0`, `mla_decode=on(min_kv=2048)`) + `flm.exe serve --ctx-len 65536` 환경에서 [eval_benchmarks.py](../scripts/eval_benchmarks.py) 공개 벤치마크 실측을 수행했습니다 (`artifacts/eval_v300_gamemode/`).

### 12.1 종합 점수 및 속도 비교

| 벤치마크 | 문항 수 (`N`) | 조건 (`max_tokens`) | `v0.3.0 GameMode` | 공식 `BF16` | `Delta` | 비고 / 평균 Decode 속도 |
|---|---:|---|---:|---:|---:|---|
| **`CLIcK (ko)`** | `100` (`seed=42`) | `temp=0.1`, `rln=-1`, `2048` | **`62.00%`** (`62/100`, Turn-1 `44.00%`) | `65.2%` | **`-3.20 pp`** | `95% CI [52.2, 70.9]`, `bf=54` (`25/54=46.3%` 복구), `pf=1`, **`26.52 tok/s`** (`95.5분`, `avg_comp=1,361.0`) |
| **`IFBench (en)`** | `300` (풀셋) | `temp=0.1`, `rln=-1`, `3072` | **`63.00%`** (`189/300`, Loose `66.00%`) | `75.9%` | `-12.90 pp` | Inst Strict **`63.95%`** / Loose **`67.15%`**, `trunc=101` (`bf=98`), `empty=0`, **`27.91 tok/s`** (`5.97시간`, `avg_comp=1,679.6`) |

* **`v0.2.2` 대비 `CLIcK-100` 향상 (`RAON_GAME_MODE=1` 기준):**
  * 기존 `v0.2.2` (`Default`, `Q8_NPU`): `61.00%` (`61/100`), `bf=57`, `parse_fail=1`, 평균 Decode **`18.20 tok/s`**.
  * **`v0.3.0 GameMode` (Zen 5c E-코어 격리 상태):** **`62.00%` (`+1.00 pp`)**, `bf=54` (`-3건`), 평균 Decode **`26.52 tok/s`** (**`+45.7%` 가속**).
  * `KIIP_society` (`13/14 = 92.9%`), `KIIP_geography` (`3/4 = 75.0%`) 등 한국 사회·문화 문항에서 강점을 보였으며, `CLIcK` 평균 생성 길이 `1,361` 토큰의 장시간 부하에서도 안정적으로 동작했습니다.

### 12.2 `IFBench (en)` 풀셋 상세 분석 (`1턴 완결` vs `상한 절단`)

1. **양자화/MTP 손실 vs 토큰 예산(`3,072`) 절단 분리 검증:**
   * **1턴 정상 완결 구간 (`199 / 300`, `finish_reason == "stop"`):** Prompt Strict **`76.38%` (`152/199`)**, Prompt Loose **`77.89%` (`155/199`)** → 공식 `BF16` (`75.9%`)과 동등 이상(`+0.48 pp`)으로, `Q4_K lm_head` 및 `k=1` MTP 투기 디코딩에 의한 지시 따르기 열화는 사실상 없음을 확인했습니다.
   * **1턴 상한 절단 구간 (`101 / 300`, `finish_reason == "length"` at `3,072`):** Prompt Strict **`36.63%` (`37/101`)**, Prompt Loose **`42.57%` (`43/101`)** → 음절·단어 비율 검산 중 `3,072` 토큰 한도에 걸려 `<think>`가 미완결 상태로 `think=false` 2턴 회수(`bf=98`)로 넘어가면서 `-12.90 pp` 격차가 발생했습니다.
2. **제약 유형별(`Strict`) 통과율:**
   * 강점: `count` **`84.6%`** (`55/65`), `format` **`73.5%`** (`72/98`), `sentence` **`60.7%`** (`17/28`)
   * 취약: `words` `57.3%` (`51/89`), `ratio` `50.0%` (`22/44`), `custom` `27.3%` (`3/11`), `repeat` `0.0%` (`0/9`)
   * 최다 실패 세부 제약: `ratio:overlap` (`1/12`), `words:odd_even_syllables` (`0/9`), `ratio:sentence_words` (`0/7`), `words:consonants` (`8/15`), `format:emoji` (`3/9`)




