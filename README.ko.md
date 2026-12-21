# VoltaXceed-Dense (`vxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong>
</p>

[![Release](https://img.shields.io/badge/release-v0.1.2-2563EB.svg)](https://github.com/wjsghk7664/VoltaXceed-Dense/releases/tag/v0.1.2)
[![Arch](https://img.shields.io/badge/CUDA-Volta%20sm__70%20%7C%20Ampere%20sm__86-0D9488.svg)](#빠른-시작)
[![HF VTQ](https://img.shields.io/badge/HuggingFace-VTQ%203.6%20%7C%204.1%20%7C%205.1%20bpw-F59E0B.svg)](#허깅페이스-vtq-모델-다운로드)
[![Vision](https://img.shields.io/badge/Vision-50L%20Auto--Tier%20VLM-7C3AED.svg)](#멀티모달-비전-auto-tier-vramram)
[![Tests](https://img.shields.io/badge/Tests-9%2F9%20Host%20%7C%2022%2F22%20kcheck-059669.svg)](#빠른-시작)

**VoltaXceed-Dense (`vxd`)**는 단일 **16 GB NVIDIA Tesla V100 (`sm_70`)** 한 장에서 **30B급 Dense 멀티모달(VLM) + `DFlash-2` 투기 디코딩 + 50레이어 비전 인코더**를 구동하는 C++20 / CUDA 네이티브 추론 엔진입니다. Volta 네이티브 **`VTQ 1.0` Quadpair (`3.625 / 4.125 / 5.125 bpw`)** 및 **`FITQ-128`** 양자화를 지원합니다.

> [!IMPORTANT]
> **필수 권장 — Volta GPU(`sm_70`)에서는 반드시 네이티브 `VTQ` 양자화를 사용하세요!**
>
> 표준 `Q4_K`(`16.36 GiB`)는 KV 캐시를 올리기도 전에 16 GB V100 VRAM을 초과하며, 범용 `FITQ-128`은 Volta `sm_70`에서 추가 트렐리스 언팩 오버헤드가 발생합니다. 반면 **Volta 네이티브 `VTQ 1.0` Quadpair**는 V100 FP16 텐서 코어(`m8n8k4`)에 직접 맞춰 설계되어 **`FITQ-128` 대비 SQNR +0.8~1.5 dB 향상, 순수 프리필 +27~55% 가속, 디코드 +25~35% 가속**을 동시에 달성합니다. V100 실사용 시 반드시 **`VTQ`**(`3.625 / 4.125 / 5.125 bpw`) 포맷을 사용하세요.

<p align="center">
  <img src="docs/v0.1.1_v100_benchmark.png" alt="VoltaXceed-Dense v0.1.1 단일 Tesla V100-16GB 실측 벤치마크" width="760">
</p>

---

## 허깅페이스 `VTQ` 모델 다운로드

변환이 완료된 `Muse-Glimmer-1.5-30B` **`VTQ`** 모델 3종을 허깅페이스에 공개했습니다. 각 저장소에는 공식 5레이어 **`DFlash-2 VTQ_T4`** 드래프터(`1.39 GiB`)와 50레이어 비전 **`mmproj`** (`VTQ_T5 1.15 GiB`, `VTQ_T4 954 MiB`)가 함께 포함되어 있어 바로 실행할 수 있습니다.

| 양자화 티어 | 허깅페이스 저장소 | 본체 용량 | 평균 SQNR | 권장 환경 및 특징 |
|---|---|---:|---:|---|
| **`All-VTQ_T4` (`4.125 bpw`)** ⭐ | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) | **`13.39 GiB`** | **`22.33 dB`** | **V100 16GB 최적 권장** — `14.87 / 15.21 GiB` 풀-VRAM (`30B + DFlash-2 + 32K KV`, 오프로딩 `0%`, 최대 **`362.9 tok/s`**) |
| **`All-VTQ_T3P5` (`3.625 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) | **`11.77 GiB`** | **`18.93 dB`** | **V100 16GB 풀-VRAM + 비전 동시 풀적재** — `30B + DFlash-2 + 50L 비전 VTQ_T5 (50/50 FULL-VRAM) + 32K KV` (`651 MiB` 여유, **`146.9 tok/s`** VLM) |
| **`All-VTQ_T5` (`5.125 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw) | **`16.64 GiB`** | **`28.37 dB`** | **V100 32GB / 24GB+ 고정밀** — FP16에 근접한 품질(`28.37 dB`), V100 32GB에서 `30B + DFlash-2 + F16 비전` 100% 풀-VRAM 상주 |

```bash
# 권장 4.125 bpw (V100 16GB 스위트스팟: 본체 + DFlash-2 + 비전 mmproj)
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw --local-dir ./vtq_4.1bpw

# 3.625 bpw (V100 16GB: 30B + DFlash-2 + 50L 비전 VTQ_T5 전부 100% 풀-VRAM)
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw --local-dir ./vtq_3.6bpw

# 5.125 bpw (V100 32GB / 24GB+: 준무손실 28.37 dB SQNR)
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw --local-dir ./vtq_5.1bpw
```

---

## 단일 V100 16GB 풀-VRAM 메모리 배치

`embed_tokens`를 호스트 RAM에 배치(`0.00 GiB` VRAM, `O(1)` 행 조회)하고 32K KV 캐시를 대칭 `INT8`로 압축해 **`All-VTQ_T4` (`4.125 bpw`) + `DFlash-2` 전체를 14.87 / 15.21 GiB 안에 텍스트 오프로딩 0%로 상주**시킵니다. **`All-VTQ_T3P5` (`3.625 bpw`)** 사용 시에는 **50레이어 비전 인코더(`VTQ_T5`, `1.15 GiB`)까지 `50/50` 100% 풀-VRAM 동시 적재(`651 MiB` 여유)**가 가능합니다.

| 구성 요소 | **`All-VTQ_T4` (`4.125 bpw`, 권장)** | **`All-VTQ_T3P5` (`3.625 bpw`, 비전 풀적재)** | **`All-VTQ_T5` (`5.125 bpw`, 32GB용)** |
|---|---:|---:|---:|
| `embed_tokens` (`202K × 6656`) | **0.00 GiB** VRAM (`0.65 GiB` RAM) | **0.00 GiB** VRAM (`0.57 GiB` RAM) | **0.00 GiB** VRAM (`0.80 GiB` RAM) |
| 52L Gated Attention + `lm_head` + Norms | **2.78 GiB** (`22.33 dB` SQNR) | **2.44 GiB** (`18.93 dB` SQNR) | **3.45 GiB** (`28.37 dB` SQNR) |
| 52L SwiGLU FFN (`19968` dim) | **9.96 GiB** (`22.33 dB` SQNR) | **8.75 GiB** (`18.93 dB` SQNR) | **12.37 GiB** (`28.37 dB` SQNR) |
| 공식 5L `DFlash-2` + `CandidateSelector` | **1.62 GiB** (`VTQ_T4` + `Q8_0`) | **1.62 GiB** (`VTQ_T4` + `Q8_0`) | **1.62 GiB** (`VTQ_T4` + `Q8_0`) |
| 32K KV 캐시 (`39` SWA + `13` Global) + 스크래치 | **0.51 GiB** (`INT8` KV + `m8n8k4`) | **0.51 GiB** (`INT8` KV + `m8n8k4`) | **0.51 GiB** (`INT8` KV + `m8n8k4`) |
| **텍스트 + DFlash 총 VRAM** | **14.87 GiB** (`V100-16GB 오프로딩 0%`) | **13.33 GiB** (`+1.15G 비전 50/50 VRAM`) | **17.95 GiB** (`V100-32GB / 24GB+ 풀적재`) |

> 8~12 GB GPU(예: `RTX 3060 12GB`, `sm_86`)에서는 3-Way 하드웨어 오버랩 엔진(`VRAM || 비동기 PCIe DMA || Dual-NUMA AVX2`)이 자동으로 활성화됩니다.

---

## 냉각 유지 단일 V100-16GB 실측 결과 (`v0.1.1`)

**`1× Tesla V100-SXM2-16GB`** (`sm_70`, 순정 `300 W` TDP, `32K` 컨텍스트, `100%` 풀-VRAM) 환경에서 매 회차 시작 전 **`≤58°C` 냉각 대기**(`--cooldown-temp 58 --cooldown-sec 3`), 워밍업 제외 Best-of-3 기준으로 측정했습니다.

**`v0.1.2` 주요 실사용 안정화 및 기능 확장 내역**:
- **공식 Muse-Glimmer 1.5 멀티-세그먼트 추론 파서 & OpenAI ATEM 툴콜 정식 지원**: `vxd serve`와 `vxd run` 양쪽에 `MuseStreamParser`(`to=self`/`to=user`/`to=commentary`/`to=<tool>`)를 적용해 `assistant to=user` 및 사고 과정 유출을 원천 차단하고, ATEM `<atem:function_calls>` 기반 OpenAI `tools`/`tool_choice`/`role: "tool"`(스트리밍·비스트리밍 `tool_calls`, `finish_reason: "tool_calls"`)을 완전 지원합니다.
- **HTTP 서버 보안·표준 프로토콜 전면 보강**: `/chat/completions` 포함 전 경로 `--api-key` 인증 강제, HTTP 이미지 `data:` URI 전용 제한(`--allow-local-images` 옵트인) + `stbi_info_from_memory` PNG 폭탄 차단 + 로컬호스트 전용 CORS, 30초 소켓 타임아웃·최대 64동시접속·워커 스레드 안전 조인, `poll()` 루프 + IPv6/`localhost` `getaddrinfo()`, `Expect: 100-continue`, 엄격한 `Content-Length`/chunked TE 검증, `HEAD /health`·`GET /v1/models/{id}`·`POST /v1/completions`·`include_usage`, `vxd serve` 기본값 100% 무손실 전환(`0.0 / 0.0`), 전체 OpenAI 샘플링(`top_p`/`top_k`/`min_p`/페널티/`logit_bias`), 웹 플레이그라운드 업그레이드(API 키, Stop 버튼, `auto` 추론 강도).
- **토크나이저·JSON 스키마 문법·SpecInfer 개선**: `O(L log L)` BPE, RFC 3629 UTF-8 `U+FFFD` 스트리밍 디코더 및 `json_escape()`, JSON 서로게이트 페어 디코딩, `JsonSchemaGrammar` 256B+ 키·UTF-8/이스케이프·`enum`/`const`/nullable/`$ref`/`anyOf`·재귀/캐시 상한, `T > 0` 문법 SpecInfer 수정, 공유 타깃 버킷 EWMA 영속화.
- **멀티-NUMA CPU 오프로드·WDDM/NVML 플래너·엔진 안전성**: 멀티소켓/NPS4 서버에서 `num_threads < numa_nodes` 시 스트라이프가 누락되던 `CpuFfnPool` 결함 수정(실기 V100 `vxd kcheck` **22/22 PASS**, `0 failure(s)`), `FITQ_T2/T2P5/T3` AVX2 `kBiasInt <= 30` 가드 수정, WDDM `-1024 MiB` 중복 차감 제거 + NVML PCI Bus ID 매칭 + `--vram-margin-mb` + `mmproj` VRAM 예약, 컨텍스트 길이 OOB 경계 검사, 영속 DMA/프리필 슬롯 상태 및 `ev_embd_raw_copied` 동기화, Windows UTF-8 CLI 인자, 불리언 `sliding_window_pattern`, 엄격한 CLI 숫자 파싱.

**`v0.1.1` 주요 최적화 내역**:
- **전용 `k_flash_tree_attention_d128`**: SMEM `4.7 KiB` (기존 `18.5 KiB`), `o_acc[4]`, Volta SFU `__expf`, 분기 없는 SWA 링래핑 → **디코드/트리 FlashAttention `1.53~1.65×` 가속**.
- **104회 융합 `PostNorm + Residual + NextRMSNorm + FWHT-128/2×64`** (`launch_postnorm_res_and_fitq_act`): 52개 레이어 전체 + FinalNorm의 커널 런치와 HBM2 왕복 제거 (`PostNorm+Res` `0.94 ms → 0.015 ms/step`).
- **Volta `sm_70` `SPLIT_K`(`2×SM`) 튜닝 + 무나눗셈 SMEM-X `m16`**: 평균 검증 스텝 시간 **`39.68 ms → 31.63 ms/step` (-20.3%)** 단축.
- **이중 구간 과신 캘리브레이션**: 저수락 산문 구간에는 거듭제곱 보정(`p^cal_exp`) + 루트/스텝1 광폭 분기를 적용하고, 고수락 도메인의 긴 주체인은 그대로 보존(100% 무손실).

### 1. 순수 프리필 (`vxd vx-prefill`, TTFT 분리 측정)

**8-Warp XOR-Swizzled `48 KiB` Volta `m8n8k4` FlashPrefill**, **연속 패킹 `QKV+Gate` 단일 GEMM**, **연산 간 Strip-0 프리페치**, **`4096`-토큰 청킹**을 적용했습니다.

| 컨텍스트 길이 | **`All-VTQ_T4` (`4.125 bpw`)** | **`FITQ-128` (`3.73 bpw`)** | VTQ 가속폭 |
|---|---:|---:|---:|
| **`4K` (`4,096` tok)** | **`1,462.8 tok/s`** (`2.80 s`) | `1,155.4 tok/s` (`3.55 s`) | **+26.6%** |
| **`16K` (`16,384` tok)** | **`1,327.7 tok/s`** (`12.34 s`) | `926.0 tok/s` (`17.69 s`) | **+43.4%** |
| **`32K` (`32,768` tok)** | **`1,168.2 tok/s`** (`28.05 s`) | `754.4 tok/s` (`43.44 s`) | **+54.9%** |

### 2. 디코드 및 `DFlash-2` 투기 디코딩 (`sparkDash` EN + `sparkDash-KO`, `T=0.0`)

- **순수 AR (`M=1`, `--drafter none`)**: **`39.54 – 39.83 tok/s`** (`All-VTQ_T4`, `v0.1.0` `34.79~38.01 tok/s` 대비 상승).
- **자동 도메인 라우터 (`--reasoning-effort auto`, 기본값)**: 구조화·코드·자유 JSON·스키마 JSON은 직답(`to=user`), 자유 산문/Q&A는 공식 추론 경로(`to=self low`)를 자동 선택합니다. (`--reasoning-effort none|low|medium|high|xhigh`로 수동 지정 가능)
- **가변 완화 수락 (`--relax 0.30 --relax-prose 0.10`)**: 고수락 도메인에서는 자동 우회(`rel=0`)하고, 한글 JSON **`195.65 tok/s`**, 영문 산문 **`103.86 tok/s`**, 한국어 산문 **`78.26 tok/s`**까지 끌어올립니다.

| 도메인 (`All-VTQ_T4`, `--reasoning-effort auto`, `T=0.0`, `256 tok`) | 자동 라우팅 | **무손실 `T=0.0`** (`E[τ]`) | `v0.1.0` 대비 | **가변완화 `T=0.0`** (`E[τ]`, `rel`) |
|---|---|---:|---:|---:|
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`362.92 tok/s`** (`15.94`) | **+9.6%** | **`360.28 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`260.21 tok/s`** (`11.09`) | **+11.3%** | **`258.18 tok/s`** (`11.09`, `rel=0`) |
| **`sparkDash` EN — `json_c1` (자유 JSON)** | `to=user` | **`156.39 tok/s`** (`6.54`) | **+8.5%** | **`173.59 tok/s`** (`7.50`, `rel=4`) |
| **`sparkDash` EN — `json_guided_c1`** *(바이트-트라이 스키마)* | `to=user` | **`149.36 tok/s`** (`6.71`) | **+6.6%** | _(100% 무손실 문법)_ |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`96.94 tok/s`** (`3.75`) | _100% 무손실_ | **`103.86 tok/s`** (`4.40`, `rel=16`) |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`359.35 tok/s`** (`15.94`) | **+9.4%** | **`359.80 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`247.76 tok/s`** (`10.62`) | **+13.6%** | **`244.99 tok/s`** (`10.62`, `rel=2`) |
| **`sparkDash-KO` — `json_c1` (자유 JSON)** | `to=user` | **`182.70 tok/s`** (`7.73`) | **+19.0%** | **`195.65 tok/s`** (`8.50`, `rel=5`) |
| **`sparkDash-KO` — `json_guided_c1`** *(바이트-트라이 스키마)* | `to=user` | **`179.79 tok/s`** (`8.23`) | **+20.7%** | _(100% 무손실 문법)_ |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`63.53 tok/s`** (`2.43`) | **+1.0%** | **`78.26 tok/s`** (`3.15`, `rel=27`) |

---

## 멀티모달 비전 (Auto-Tier VRAM/RAM)

외부 의존성 없는 네이티브 C++/CUDA **`Muse-Glimmer-1.5` 50레이어 비전 인코더**(`stb_image` + `smart_resize` + Lanczos-3 + 2D Axial RoPE + Volta `D=96` 양방향 FlashAttention + 픽셀 셔플 + 프로젝션 + `perception_emb_norm`)를 내장해 CLI `--image` 및 OpenAI `/v1/chat/completions` `image_url` (`data:image/...;base64,...`)을 지원합니다. 멀티턴 이미지 KV 프리픽스 캐시 재사용과 `DFlash-2` 투기 디코딩이 그대로 결합됩니다.

- **자동 티어 배치 (`--vision-mode auto`, 기본값)**:
  - **`FULL-VRAM` (`50/50` 레이어 HBM2 상주)**: 여유 VRAM이 충분할 때 자동 활성화됩니다. 단일 **16 GB V100**에서 **`All-VTQ_T3P5` (`3.625 bpw`) + `DFlash-2` + 50L 비전 `VTQ_T5` (`50/50 FULL-VRAM`, `651.5 MiB` 여유, 인코딩 `239.2 ms`, VLM Q&A `146.93 tok/s`)** 동시 풀-VRAM 구동을 실측 검증했습니다.
  - **`HYBRID` / `RAM-STREAM`**: 16 GB V100에서 `4.125 bpw` 본체 + `DFlash-2` + `32K` KV를 꽉 채워 띄운 경우에도 30B 본체 가중치를 단 1바이트도 밀어내지 않고(`0%` eviction), 여유 VRAM에 비전 레이어를 최대한 고정한 뒤 나머지를 Pinned Host RAM에서 비동기 핑퐁 스트리밍합니다(`FULL-VRAM` 대비 비트 차이 `0.00e+00`).

| 비전 `mmproj` 정밀도 | 용량 | PyTorch HF 대비 코사인 (`448×336`) | 티어 일치도 (`VRAM` vs `HYBRID`/`STREAM`) | V100-16GB 실측 (`30B + DFlash-2 + 32K`) |
|---|---:|---:|---:|---|
| **`F16`** | `3.58 GiB` | **`0.999905`** (`MAE 0.0033`) | `0.00e+00` | 16GB `RAM-STREAM` / 32GB `FULL-VRAM` |
| **`VTQ_T5` (`5.125 bpw`)** ⭐ | `1.15 GiB` | **`0.937170`** (`28.36 dB` SQNR) | `0.00e+00` | **`3.6bpw` → `FULL-VRAM (50/50)`, `239ms` 인코딩, `146.9 tok/s`** \| **`4.1bpw` → `186.6 tok/s`, `381/399` KV 히트** |
| **`VTQ_T4` (`4.125 bpw`)** | `0.93 GiB` | **`0.855389`** (`22.30 dB` SQNR) | `0.00e+00` | 여유 VRAM 확보 시 자동 **`FULL-VRAM (50/50)`** (`0.48 s` 로드) |

---

## 빠른 시작

### 1. 프리빌드 릴리즈 다운로드 (`v0.1.2` Linux `x86_64` Volta `sm_70`) 또는 소스 빌드

```bash
# 방법 A: Linux x86_64 Volta sm_70 프리빌드 바이너리 (CUDA 12.x)
curl -LO https://github.com/wjsghk7664/VoltaXceed-Dense/releases/download/v0.1.2/voltaxceed-dense-v0.1.2-linux-x86_64-sm70.tar.gz
tar -xzf voltaxceed-dense-v0.1.2-linux-x86_64-sm70.tar.gz

# 방법 B: 소스에서 직접 빌드 (CUDA 12.8 / 12.9, -Werror 경고 0)
cmake -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA_ARCH=70-real -DVXD_WERROR=ON
cmake --build build-sm70 -j

# 무결성 검증 (호스트 테스트 9/9 & GPU 커널 검증 22/22)
./build-sm70/vxd-host-tests
./build-sm70/vxd kcheck --device 0
```

### 2. 허깅페이스 `VTQ` 모델 다운로드 (권장) 또는 직접 변환

```bash
# 권장: 허깅페이스에서 VTQ 변환본 바로 다운로드
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw --local-dir ./vtq_models

# 또는 원본 HF 모델에서 직접 VTQ 변환 (Volta sm_70에서는 반드시 VTQ 권장):
python3 tools/vtq128/convert_hf_muse_glimmer_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B muse_glimmer_1_5_30b_vtq_t4.gguf \
  --lib ./libvtq_encoder.so --attn-type VTQ_T4 --ffn-type VTQ_T4 --head-type VTQ_T4 --embd-type VTQ_T4 --devices 0

python3 tools/vtq128/convert_hf_dflash_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B-assistant muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --lib ./libvtq_encoder.so --type VTQ_T4 --codebook-type Q8_0 --device 0

python3 tools/vtq128/convert_hf_muse_glimmer_mmproj_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf \
  --quant VTQ_T5 --lib ./libvtq_encoder.so --device 0
```

### 3. CLI / 멀티모달 비전 / 순수 프리필 / OpenAI 서버 실행 (`Tesla V100 16GB`)

```bash
# 순수 프리필 벤치마크 (4K / 16K / 32K, 냉각 옵션 포함 Best-of-3)
./vxd vx-prefill --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf --drafter none \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 --reps 3 --cooldown-temp 58 --device 0

# 멀티모달 비전 + DFlash-2 CLI 추론 (--vision-mode auto|vram|hybrid|stream)
./vxd run --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf --vision-mode auto \
  --image photo.png --ctx 32768 --max-tokens 256 --temp 0.0 \
  --prompt "이 이미지를 간결하게 설명해 주세요."

# OpenAI 호환 비전+텍스트 HTTP/SSE 서버 + 웹 플레이그라운드 (http://localhost:8080)
./vxd serve --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf --vision-mode auto \
  --host 0.0.0.0 --port 8080 --ctx 32768 --device 0
```
