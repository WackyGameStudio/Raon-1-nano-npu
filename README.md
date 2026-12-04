# Raon-1-nano-npu

`KRAFTON/Raon-1-nano` 모델을 AMD Ryzen AI **XDNA 2 (`npu2` / `aie2p`) NPU** 환경(**FastFlowLM** `model_extension` C ABI v1 및 **FastFlow-SDK / amd/IRON**)으로 포팅하기 위한 아키텍처 설계 및 구현 프로젝트입니다.

> **현재 상태:** 아키텍처 조사 및 소스 검증 완료, 설계 문서 확정 단계 (Phase 0 착수 예정)

---

## 프로젝트 개요

`KRAFTON/Raon-1-nano`는 총 3.13B 파라미터(보조 MTP 55M 제외) 중 절반 이상인 1.60B가 룩업 전용 **Per-Layer Embeddings(PLE)** 테이블이며, 실제 토큰당 행렬 연산에 참여하는 활성 가중치는 **1.53B**(연산 코어 1.13B + 공유 `lm_head` 0.40B)에 불과해 온디바이스 NPU 추론에 매우 유리한 구조를 가집니다.

그러나 기존 `ROCm/FLM_Q4NX_Converter`만으로는 실행할 수 없으며, 아래 4가지 비표준 하이브리드 구조를 FastFlowLM 생태계에 맞게 직접 구현해야 합니다.

- **Raon Delta Attention (RDA, 18층):** 랭크-128 채널별 저랭크 감쇠(`f_a_proj` → `f_b_proj`), 분리형 삭제/쓰기 이중 게이트(`b_proj`, `rda_w_proj`), 단기 인과 합성곱(`ShortConv`, kernel=4), FP32 순환 상태(`[16, 128, 128]`).
- **NoPE Gated MLA (6층):** 회전 위치 인코딩 없는 192차원 내적(`mla_use_nope=True`), 6.75 KiB/토큰 잠재 KV 캐시(`512 + 64` BF16), 디코드 시 행렬 흡수($W_{UK}, W_{UV}$ 분리), 시그모이드 출력 게이트.
- **Raon-mHC (전 층 48사이트):** 4-스트림 잔차 하이퍼커넥션, 헬메르트 기저(Helmert basis) 기반 FP32 라우팅·혼합.
- **Per-Layer Embeddings (PLE, 24층):** `[259840, 24×256]` 룩업 테이블(`read-only mmap`)과 `Raon1NanoPerLayerInputGate`(`gelu_tanh` + 4-스트림 브로드캐스트 가산).

또한 FastFlowLM 내장 채팅 포맷 조사 결과, `Raon-1-nano`의 도구 호출 및 `<think>...</think>` 템플릿은 FastFlowLM `src/common/chat/chat_format.cpp`에 이미 존재하는 **`qwen_xml`** 포맷과 일치하므로, FastFlowLM 코어 수정 없이 `--model-extension` 플러그인만으로 통합할 수 있습니다.

---

## 하드웨어 호환성 매트릭스

본 프로젝트의 실행 타깃은 **AMD XDNA 2 (`npu2` / `aie2p`)** 아키텍처 기반 프로세서입니다.

| 구분 | 프로세서 / 라인업 | 지원 여부 | 비고 |
| :--- | :--- | :---: | :--- |
| **AMD XDNA 2 (`npu2`)** | **Ryzen AI 300 시리즈** (Krackan Point: AI 5 340, AI 7 350 등 / Strix Point: AI 9 365, HX 370/375 등) | **지원** | 4×8 (32 연산 타일) XDNA 2 구조 기준 |
| **AMD XDNA 2 (`npu2`)** | **Ryzen AI Max / Max+ 300 시리즈** (Strix Halo) | **지원** | 고대역폭 통합 메모리로 디코드 성능 대폭 유리 |
| **AMD XDNA 2 (`npu2`)** | **Ryzen AI 400 시리즈** (Gorgon Point), **Z2 Extreme** | **지원** | FastFlowLM 공식 XDNA 2 호환 대상 |
| **AMD XDNA 1 (`npu1`)** | Ryzen 7040 (Phoenix), 8040 (Hawk Point), Ryzen 200 시리즈 | **미지원** | 5×4 타일 구조·명령어 차이로 FastFlowLM 미지원 |
| **타사 NPU** | Intel Core Ultra NPU, Qualcomm Hexagon NPU 등 | **미지원** | OpenVINO / QNN 등 별도 스택 필요 (아키텍처 설계 패턴만 참고 가능) |

> **시스템 RAM 권장 사항:** PLE 테이블 `read-only mmap` 적용 시 16 GB RAM 환경에서도 단문~중문 추론은 가능하나, 128K–262K 초장문 컨텍스트 및 다중 Prefix Cache 슬롯 운용에는 32 GB 이상(64 GB 권장)의 시스템 메모리를 권장합니다.

---

## 설계 핵심 요약

1. **런타임 중립 코어 + `model_extension.h` C ABI v1:**
   `raon_core`(모델 그래프, Q4NX mmap 로더, AVX-512 호스트 연산, 상태 스냅샷)와 얇은 NPU 실행기(`INpuLinearExecutor`: XRT / HRX)를 분리하여 Windows 제품판 `flm`(XRT)과 `fastflow-sdk`(HRX) 양쪽을 지원합니다.
2. **단계적 커널 전략 (Zero-Custom-xclbin MVP → 커스텀 IRON 커널):**
   Phase 2 MVP에서는 FastFlowLM에 이미 포함된 타일드 GEMM/GEMV 및 `lm_head` 커널만 재사용해 수치 정합성(PyTorch FP32/BF16 오라클 대비 입력 고정 리플레이)을 먼저 확보하고, Phase 2.5 WY-청크 병렬 RDA를 거쳐 Phase 3에서 32타일 V-분할(`16헤드 × 2타일`) `RDA_prefill.xclbin`을 도입합니다.
3. **가중치 세로 융합 및 NPU+CPU 하이브리드 분할:**
   MLP `[gate; up]`, RDA `[q; k; v; g; f_a]`, MLA `[q_a; kv_a; g]`를 Q4NX 패킹 시 결합하고, 소형 FP32 민감 연산(`RaonMHC`, `ShortConv`, `Raon1NanoPerLayerInputGate`, 디코드 RDA)은 스레드 상한을 둔 Zen 5 AVX-512 풀에서 실행해 호스트-NPU 디스패치 병목을 줄입니다.
4. **멀티턴 Prefix Cache 지원:**
   RDA 순환 상태(18.00 MiB) + ShortConv 상태(1.27 MiB) = 총 **19.27 MiB/슬롯** 스냅샷으로 `checkpoint()` / `restore()`를 지원합니다.

---

## 저장소 구조 및 문서

```text
Raon-1-nano-npu/
├── README.md
├── LICENSE
├── .gitignore
├── .gitattributes
└── docs/
    ├── 01-research-baseline.md          # 기초 기술 조사 보고서 (아키텍처·하드웨어·생태계·양자화·루프라인)
    └── 02-architecture-and-roadmap.md   # 소스 검증 기반 상세 설계 및 구현 로드맵
```

- [기초 기술 조사 보고서 (`docs/01-research-baseline.md`)](docs/01-research-baseline.md)
- [상세 아키텍처 설계 및 로드맵 (`docs/02-architecture-and-roadmap.md`)](docs/02-architecture-and-roadmap.md)

---

## 라이선스 및 참조 프로젝트

본 저장소의 소스 코드 및 문서는 **Apache License 2.0**([LICENSE](LICENSE))을 따릅니다.

- **원본 모델:** [KRAFTON/Raon-1-nano](https://huggingface.co/KRAFTON/Raon-1-nano) (Apache 2.0)
- **추론 런타임 & SDK:** [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM) (MIT / FLM Binary License), [ROCm/FastFlow-SDK](https://github.com/ROCm/FastFlow-SDK) (MIT)
- **NPU 컴파일러 & 연산자:** [amd/IRON](https://github.com/amd/IRON) (Apache 2.0)
- **커뮤니티/참조 구현:** [krafton-ai/llama.cpp (`raon-1-nano` 브랜치)](https://github.com/krafton-ai/llama.cpp)
