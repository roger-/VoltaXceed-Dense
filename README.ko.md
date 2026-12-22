# VoltaXceed-Dense (`vxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/VoltaXceed-Dense/releases/tag/v0.1.4"><img src="https://img.shields.io/badge/release-v0.1.4-2563EB.svg" alt="Release v0.1.4" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/CUDA-Volta%20sm__70%20%7C%20Ampere%20sm__86-0D9488.svg" alt="CUDA sm_70 | sm_86" /></a>
  <a href="#멀티-gpu-tp2--tp4-극한-콜렉티브-및-6-토폴로지-실측-벤치마크-v016"><img src="https://img.shields.io/badge/TP%3D4%20NVLink-4x%20V100%20%7C%20739%20Solo%20%C2%B7%201093%20C%3D16%20tok%2Fs-16A34A.svg" alt="4x V100 NVLink TP=4" /></a>
  <a href="#허깅페이스-vtq-모델-다운로드"><img src="https://img.shields.io/badge/HuggingFace-VTQ%203.6%20%7C%204.1%20%7C%205.1%20bpw-F59E0B.svg" alt="HF VTQ" /></a>
  <a href="#멀티모달-비전-auto-tier-vramram"><img src="https://img.shields.io/badge/Vision-50L%20Auto--Tier%20VLM-7C3AED.svg" alt="Vision" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/Tests-14%2F14%20Host%20%7C%2040%2F40%201--GPU%20%C2%B7%2051%2F51%20TP%3D2%20kcheck-059669.svg" alt="Tests" /></a>
</p>

**VoltaXceed-Dense (`vxd`)**는 **1× / 2× / 4× NVIDIA Tesla V100 (`sm_70`, 16 GB / 32 GB)** 환경의 **NVLink, PCIe P2P(`PIX`), 비-P2P PCIe(`NODE`/Host)** 전 토폴로지(`TP=1/2/4`)를 지원하는 네이티브 C++20/CUDA 추론·연속 배칭 서빙 엔진입니다.

- **30B~70B Dense LLM & VLM 풀 스택**: **30B~70B급 Dense LLM/VLM**(**`4× V100-16GB`에서 Llama-3.3-70B `VTQ_T4` `33.89 GiB` 100% 풀-VRAM** 포함), **`DFlash` / `Companion` 투기 디코딩**, **50레이어 비전**, **다중요청 연속 배칭**, **Paged KV 프리픽스 공유**, **4-bit FWHT KV**를 통합 구동합니다.
- **Volta 네이티브 양자화**: Volta 네이티브 **`VTQ 1.0` Quadpair (`3.125 / 3.625 / 4.125 / 5.125 bpw`)** 및 **`FITQ-128`** 양자화를 지원합니다.

**빠른 이동:** [허깅페이스 VTQ 모델](#허깅페이스-vtq-모델-다운로드) · [빠른 시작](#빠른-시작) · [상용 서빙 & 연속 배칭](#상용-서빙-연속-배칭-및-추론-기능) · [TP=2/4 6-토폴로지 실측 (`v0.1.6`)](#멀티-gpu-tp2--tp4-극한-콜렉티브-및-6-토폴로지-실측-벤치마크-v016) · [멀티 모델 Dense 실측 (`v0.1.5`)](#멀티-모델-dense-최적화-및-실기-벤치마크-v015) · [2× V100 NVLink 벤치마크](#냉각-유지-2-v100-16gb-nvlink-tp2-실측-벤치마크) · [1× V100 벤치마크](#냉각-유지-단일-v100-16gb-실측-벤치마크) · [VRAM 배치표](#단일-v100-16gb-풀-vram-메모리-배치) · [멀티모달 비전](#멀티모달-비전-auto-tier-vramram)

> [!IMPORTANT]
> **필수 권장 — Volta GPU(`sm_70`)에서는 반드시 네이티브 `VTQ` 양자화를 사용하세요!**
>
> - 표준 `Q4_K`(`16.36 GiB`)는 KV 캐시 적재 전에 16 GB V100 VRAM을 초과하며, 범용 `FITQ-128`은 `sm_70`에서 언팩 오버헤드가 발생합니다.
>
> - **네이티브 `VTQ 1.0` Quadpair**는 V100 FP16 텐서 코어(`m8n8k4`)에 직결됩니다.
>
> - **`FITQ-128` 대비**: **SQNR +0.8~1.5 dB**, **순수 프리필 +27~55%**, **디코드 +25~35%** 더 빠릅니다.

<p align="center">
  <img src="docs/v0.1.1_v100_benchmark.png" alt="VoltaXceed-Dense 단일 Tesla V100-16GB 실측 벤치마크" width="760" />
</p>

---

## 허깅페이스 `VTQ` 모델 다운로드

각 저장소에는 `Muse-Glimmer-1.5-30B` **`VTQ`** 메인 GGUF와 함께 투기 드래프터 및 비전 인코더가 번들되어 있습니다:

- **공식 5레이어 `DFlash-2 VTQ_T4` 드래프터** (`1.39 GiB`)
- **50레이어 비전 `mmproj`** (`VTQ_T5 1.15 GiB`, `VTQ_T4 954 MiB`)

| 양자화 티어 | 허깅페이스 저장소 | 본체 용량 | 평균 SQNR | 권장 환경 및 특징 |
| :--- | :--- | ---: | ---: | :--- |
| **`All-VTQ_T4` (`4.125 bpw`)** ⭐ | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) | **`13.39 GiB`** | **`22.33 dB`** | **V100 16GB 최적 권장** — `14.87 / 15.21 GiB` (`30B + DF2 + 32K KV`, 오프로딩 `0%`, **`362.9 tok/s`**) |
| **`All-VTQ_T3P5` (`3.625 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) | **`11.77 GiB`** | **`18.93 dB`** | **V100 16GB 풀-VRAM + 비전** — `30B + DF2 + 50L 비전 VTQ_T5` (`651 MiB` 여유, **`146.9 tok/s`** VLM) |
| **`All-VTQ_T5` (`5.125 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw) | **`16.64 GiB`** | **`28.37 dB`** | **2× V100-16GB NVLink** (`11.1 GiB/GPU`, 오프로드 `0%`, `349.0 tok/s`) & V100 32GB — 준무손실 품질 |
| **무검열 통합 (`T3P5` / `T4` / `T5`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ) | **`11.77` / `13.39` / `16.64 GiB`** | **`18.93` / `22.31` / `28.37 dB`** | **Abliterated 통합 레포** — `1× V100`: **`288.1`** · `2× NVLink TP=2`: **`478.2` (`T4`) / `382.1` (`T5`)** `tok/s` 무손실 |

- **무검열 통합 번들**: `T3P5` / `T4` / `T5` 티어와 `+ DFlash-2`, `50L 비전 mmproj`, `SHA256SUMS.txt`를 모두 포함합니다.

### 멀티 모델 Dense `VTQ` 스위트 (공식 원본 & 비검열)

- **번들 드래프터 & 체크섬**: 모든 저장소에 `VTQ_T4` `DFlash` / `Companion` 투기 드래프터와 `SHA256SUMS.txt`가 번들되어 있습니다.
- **Llama-3.3-70B Constant-RMS Norm Absorption** (`tools/vtq128/convert_hf_dense_vtq.py`):
  - 양자화 전 FP32 수학적 동치 변환(FP32 반올림 오차 범위 내)으로 Layer 0~5의 `37.48×` 프리놈 아웃라이어를 가중치에 흡수했습니다.
  - Layer 0 SQNR을 **`+36.8 dB`** 복구합니다.

| 모델군 | 변형 | 허깅페이스 저장소 | 주요 용량 및 번들 드래프터 | V100 상주 & 순수 AR (`v0.1.5`) | `v0.1.5` 실측 무손실 (`sparkDash` EN / KO) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gemma 4 12B** | 공식 원본 | [`karwin7664/VX-Gemma-4-12B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | `1× 16GB 풀-VRAM` · AR **`75.93`** · 32K 프리필 **`1,858`** (`3.30×`) | `T=0.0` EN Struct **`507.94`** (`11.24`), KO Code **`419.38`** (`9.10`) · `T=0.7` KO Struct **`407.36`**, `C=16` **`793.01 tok/s`** |
| **Gemma 4 12B** | 비검열 (Heretic) | [`karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | `1× 16GB 풀-VRAM` · AR `73.18` *(v0.1.4)* | EN Struct **`436.39`** (`10.20`) · Code **`326.27`** (`7.73`) · KO Struct **`490.60`** · JSON **`331.85 tok/s`** |
| **Gemma 4 31B** | 공식 원본 | [`karwin7664/VX-Gemma-4-31B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) | 혼합 `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | `1× 16GB` (`T3P5`) · AR **`33.10`** · 32K 프리필 **`680`** (`3.75×`) | `T=0.0` EN Struct **`253.68`** (`13.64`), KO Code **`175.33`** (`9.55`) · `T=0.7` KO Code **`159.84 tok/s`** (`2× 16GB` AR **`51.31`**) |
| **Gemma 4 31B** | 비검열 (Heretic) | [`karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) | 혼합 `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | `1× 16GB 풀-VRAM` · AR `30.52` *(v0.1.4)* | EN Struct **`235.60`** (`13.42`) · Code **`149.99`** (`8.79`) · KO Struct **`247.69`** · Code **`166.87 tok/s`** |
| **Qwen3-32B** | 공식 원본 | [`karwin7664/VX-Qwen3-32B-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | `1× 16GB` (`T3`, AR **`34.74`**) · `32GB` (`T4`) · `2× 16GB` (AR **`52.88`**) | `16GB` EN Struct **`207.73`** (`11.24`), EN Code **`156.24`**, KO Code **`157.05`** · `32GB` **`226.88`** · `2× 16GB` EN Code **`172.90 tok/s`** |
| **Qwen3-32B** | 비검열 (Abliterated) | [`karwin7664/VX-Qwen3-32B-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | `1× 16GB 풀-VRAM` (`VTQ_T3`) · AR `33.88` *(v0.1.4)* | EN Code **`184.41`** (`9.44`) · Struct **`172.92`** (`8.79`) · KO Code **`147.08 tok/s`** |
| **Llama-3.3-70B** | 공식 원본 | [`karwin7664/VX-Llama-3.3-70B-Instruct-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | `1× 32GB` (AR **`15.30`**) · `2× 16GB TP=2` 풀-VRAM (AR **`26.10`**) | `32GB` `T=0.0` EN Struct **`84.19`** (`10.05`), KO 스키마 **`65.21`**, `T=0.7` **`78.75`** · `2× 16GB` KO Struct **`84.75`**, `T=0.7` Prose **`44.67 tok/s`** |
| **Llama-3.3-70B** | 비검열 (Abliterated) | [`karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | `1× 32GB 풀-VRAM` (스필 `0%`) · AR `15.41` *(v0.1.4)* | EN Struct **`63.36`** (`6.89`) · Code **`49.44`** (`5.61`) · JSON **`61.23`** · KO JSON **`60.84 tok/s`** |

- **측정 기준**: `sparkDash` EN / KO 기준 Best-of-3 100% 무손실(`--no-relax`) 실측(괄호 안 수치는 `E[τ]`). 전 10도메인 `T=0.0`/`T=0.7`, 순수 프리필(`4K/16K/32K`), `2× V100-16GB TP=2` 결과는 [멀티 모델 Dense 실측 (`v0.1.5`)](#멀티-모델-dense-최적화-및-실기-벤치마크-v015)에 상세 수록했습니다.

---

## 빠른 시작

### 1. 프리빌드 릴리즈 (`v0.1.4` Linux `sm_70`) 또는 소스 빌드

```bash
# 방법 A: Linux x86_64 Volta sm_70 프리빌드 바이너리 (CUDA 12.x)
curl -LO \
  https://github.com/wjsghk7664/VoltaXceed-Dense/releases/download/v0.1.4/voltaxceed-dense-v0.1.4-linux-x86_64-sm70.tar.gz
tar -xzf voltaxceed-dense-v0.1.4-linux-x86_64-sm70.tar.gz
export VXD=./vxd

# 방법 B: 소스 빌드 (CUDA 12.8 / 12.9, -Werror 경고 0)
cmake -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA_ARCH=70-real -DVXD_WERROR=ON
cmake --build build-sm70 -j
export VXD=./build-sm70/vxd

# 무결성 검증: CUDA 호스트 테스트 14/14 & 단일 GPU · TP=2 · TP=4 전 토폴로지 kcheck 0 failures
./build-sm70/vxd-host-tests
"$VXD" kcheck --device 0                         # 단일 GPU (40/40)
"$VXD" kcheck --devices 0,1                      # 듀얼 GPU TP=2 (NVLink / PCIe P2P / Host)
"$VXD" kcheck --devices 0,1,2,3                  # 쿼드 GPU TP=4 (--tp-link auto|p2p|pcie|host)
```

### 2. `VTQ` 모델 다운로드 (또는 직접 변환)

```bash
# 권장 4.125 bpw (V100 16GB 스위트스팟: 본체 + DFlash-2 + 비전 mmproj)
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw --local-dir ./vtq_models

# 또는 3.625 bpw (16GB 풀-VRAM + 50L 비전) / 5.125 bpw (32GB 준무손실):
# hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw --local-dir ./vtq_3.6bpw
# hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw --local-dir ./vtq_5.1bpw
```

<details>
<summary><b>원본 HuggingFace &rarr; VTQ 직접 변환 명령어</b></summary>

```bash
python3 tools/vtq128/convert_hf_muse_glimmer_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B muse_glimmer_1_5_30b_vtq_t4.gguf \
  --lib ./libvtq_encoder.so --attn-type VTQ_T4 --ffn-type VTQ_T4 \
  --head-type VTQ_T4 --embd-type VTQ_T4 --devices 0

python3 tools/vtq128/convert_hf_dflash_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B-assistant muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --lib ./libvtq_encoder.so --type VTQ_T4 --codebook-type Q8_0 --device 0

python3 tools/vtq128/convert_hf_muse_glimmer_mmproj_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf \
  --quant VTQ_T5 --lib ./libvtq_encoder.so --device 0
```

</details>

### 3. CLI · 멀티모달 비전 · 순수 프리필 · OpenAI 서버 실행

```bash
# 1. 순수 프리필 벤치마크 (4K / 16K / 32K, 냉각 옵션 포함 Best-of-3)
"$VXD" vx-prefill \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf --drafter none \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --cooldown-temp 58 --device 0

# 2. 멀티모달 비전 + DFlash-2 CLI 추론 (--vision-mode auto|vram|hybrid|stream)
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf --vision-mode auto \
  --image photo.png --ctx 32768 --max-tokens 256 --temp 0.0 \
  --prompt "이 이미지를 간결하게 설명해 주세요."

# 3. 2-GPU / 4-GPU 텐서 병렬 (TP=2 / TP=4) + 샤딩 DFlash-2 (--tp-link auto|p2p|pcie|host)
#    무펜스 NVLink LL16 + RS-AG, PCIe P2P CTA-TORQ + 2-Step Bulk RS-AG, 비-P2P Host-TORQ 자동 선택!
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 32768 --max-tokens 256 --temp 0.0 --devices 0,1,2,3 \
  --prompt "파이썬으로 이진 탐색 함수와 단위 테스트를 작성해 주세요."

# 4. 대화형 멀티턴 터미널 REPL
#    실시간 스트리밍 + 자동 KV 프리픽스 재사용 + /help /reset /system /image /stats
"$VXD" chat \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 32768 --devices 0,1

# 5. 다중요청 연속 배칭: 배치 DFlash-2 (C=2..16) 또는 단일패스 M=32 Q4-FWHT (C=32)
#    --devices auto는 GPU·링크(NVLink > PCIe P2P > Host)를 자동 탐색해 사용 중인 GPU를 건너뜁니다.
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --devices auto --ctx 4096 --max-tokens 256 --kv-q8 --concurrency 8 \
  --prompt "파이썬으로 이진 탐색 함수와 단위 테스트를 작성해 주세요."

# 6. 상용 OpenAI 호환 HTTP/1.1 Keep-Alive + SSE 서버 + 웹 플레이그라운드 (http://localhost:8080)
#    자동 플래너: --devices auto, --max-slots auto|1..32, --dflash-slots auto|off|1..16
#    옵션: --chunked-prefill 512, --kv-q8|--kv-q4, 반복 --lora <adapter.gguf>[:scale], --allow-remote-images(SSRF 차단)
#    엔드포인트: /v1/chat/completions, /v1/completions, /v1/embeddings, /tokenize, /detokenize, /slots, /metrics
"$VXD" serve \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf \
  --vision-mode auto --host 0.0.0.0 --port 8080 --ctx 32768 \
  --devices auto --max-slots auto --dflash-slots auto --chunked-prefill 512
```

---

## 상용 서빙, 연속 배칭 및 추론 기능

- **전 구간 단조 증가 연속 배칭 (`C = 1..32`) — 단일패스 `M=32` Volta `VTQ-QP` + 멀티슬롯 배치 `DFlash-2`**:
  - **단일패스 `M = 17..32` 레지스터 재사용 텐서 코어 커널 (`k_vtq_qp_tc_m32_sm70`)**:
    - VTQ 가중치 타일을 FP16x2 레지스터에 1회 디코딩해 4개 토큰 옥텟(`32`토큰) 전체에 재사용합니다.
    - **`STACK: 0`, `REG <= 128`, `2 CTAs/SM`** (`33.5 KiB` SMEM)로 `C=32` 정체를 **`700 → 961.90 tok/s` (`+37.4%`, `33.4 ms/step`)**로 돌파했습니다.
  - **멀티슬롯 배치 `DFlash-2` + 슬롯별 `SuffixTree` (`C = 2..16`)**:
    - 활성 `B`개 슬롯을 단일 `M <= 32` CUDA Graph(`propose_batch` + `evaluate_batch_spec` + 무손실 `T=0.0`/`T=0.7` `verify_batch_spec_chain`)로 통합합니다.
    - 저동시성 역전을 완전 해소해(`C=4 code`: `228 → 545.30 tok/s`, **`+2.39×`**) 전 워크로드 **`C=1 → 2 → 4 → 8 → 16 → 32` 엄격 단조 증가**를 달성합니다.
    - 연속 유효 프리픽스 길이 `slot_df_valid_len` 추적 및 DFlash 동기화 도너 우선 `<0.1 ms` D2D KV 복사를 적용했습니다.
    - 혼합 요청에서도 `vxd serve` 전 슬롯 가속을 유지합니다(`C=4` SSE: `213 → 433.60 tok/s`, **`+2.03×`**).
- **GPU 토폴로지 & VRAM 용량 자동 플래너 (`--devices auto`, `--dflash-slots auto|off|1..16`)**:
  - 가시 GPU 전체와 페어 링크(**`NVLink P2P > PCIe P2P > Host-LL8`**)를 자동 탐색하고 사용 중인 GPU(`여유 <2.5 GiB`)를 회피합니다.
  - 모델 크기에 최적인 단일 GPU 또는 `TP=2` 페어를 자동 선택합니다.
  - 대칭 여유 VRAM에 맞춰 `max_slots`, `dflash_slots`, `batch_spec_m_cap`(Volta/Ampere NVLink·단일 GPU `32`, Host-LL8 `16`), 드래프트 길이 `K`를 산정해 `/health`·`/metrics`에 노출합니다.
- **동적 Paged KV 캐시 (`page_size = 16`) + Zero-Copy 프리픽스 블록 공유**:
  - FNV-1a 해시 체인 참조 카운팅 물리 블록 풀(`PagedKvPool`), Copy-on-Write 및 GPU D2D SWA 도너 복사를 1-GPU와 `TP=2` 양쪽에 구현했습니다.
  - `2.5K` 토큰 공통 시스템 프롬프트 TTFT를 **`5.22×` 단축**(`1,080.1 ms → 207.1 ms`)합니다.
- **Chunked Prefill 인터리빙 (`--chunked-prefill 512`) + 클라이언트 단절 즉시 취소**:
  - 512토큰 프리필 청크와 활성 `decode_batch`를 교차 스케줄링해 장문 프리필 유입 시에도 스트리밍 지연을 억제합니다.
  - `2,801`-tok `1,583 ms` 프리필 동시 수행 중 활성 디코드 `p50 ITL = 14.98 ms`, `max ITL = 267.3 ms`로 **테일 지연을 `5.92×` 감소**시킵니다.
  - `poll()`/`WSAPoll()`로 클라이언트 단절 시 `<0.6 s` 내 슬롯을 즉시 회수합니다.
- **4-bit Rademacher-FWHT Mid-Riser KV 캐시 (`--kv-q4`)**:
  - 직교 블록 Rademacher-FWHT (`R = H_128 diag(s)`) + 16단계 대칭 Mid-Riser(`2u - 15`) + RMS 최적 클리핑(`2.55×RMS`)을 적용했습니다.
  - **`INT8` 대비 KV VRAM `-49%`, `FP16` 대비 `-74%` 절감** — `131,072`토큰 32슬롯 풀을 GPU당 **`620.5 MiB`**에 적재(`FP16` 대비 `2.64 GiB` 절감)합니다.
  - 무손실 `DFlash-2` 코드 품질을 그대로 유지합니다(**`328.55 tok/s`, `E[τ]=8.50`**).
- **완전 OpenAI 표준 API, HTTP/1.1 Keep-Alive & 운영/임베딩 엔드포인트**:
  - 영구 **HTTP/1.1 Keep-Alive**(연결당 최대 128요청, 30초 유휴 타임아웃), **`n > 1`**(`1..16`), `/v1/completions` 배치 문자열 및 토큰 ID 배열을 지원합니다.
  - **`logprobs` / `top_logprobs`**(Chat `0..20` UTF-8 `bytes` 포함, Completions `0..5`) 및 **제약된 `strict` 툴 인자 + `tools`·`response_format` 동시 사용**을 지원합니다.
  - **`POST /v1/embeddings`**(`mean`/`last` 풀링, L2 정규화, `float`/`base64`), **`POST /tokenize`**, **`POST /detokenize`**, **`GET /slots`**, Prometheus **`GET /metrics`** 완비.
- **Gemma-4 Small PLE (`E2B`/`E4B`), 런타임 GGUF LoRA (`--lora`), SSRF 안전 원격 비전 & `vxd chat` REPL**:
  - **Per-Layer Embeddings (`ple_dim`)** 바인딩 및 1-GPU/`TP=2` 실행을 지원합니다.
  - 7개 전체 프로젝션 대상 반복 지정 **`--lora <path.gguf>[:scale]`** 어댑터 스택을 지원합니다.
  - 루프백·사설망·IMDS·ULA·IPv4-mapped 주소를 DNS 검증 단계에서 차단하는 옵트인 **`--allow-remote-images`**를 제공합니다.
  - 자동 멀티턴 KV 프리픽스 재사용(`2턴 히트율 93.6%`)을 지원하는 대화형 **`vxd chat`** 터미널 REPL을 내장했습니다.

<details>
<summary><b><code>v0.1.3</code> 2-GPU NVLink TP=2 &amp; 샤딩 DFlash-2 내역</b></summary>

- **2-GPU NVLink 텐서 병렬 (`TP=2`, `--devices 0,1`, `--tp-link auto|p2p|host`)**:
  - 공유 스핀-웨이크업 `DualRankExecutor` 기반 무펜스 NVLink/P2P 엔진(`Tp2Impl`) 및 비-P2P 환경 자동 `Host-LL8` 폴백 탑재.
  - `2× V100-16GB`에서 **`All-VTQ_T5` (`16.64 GiB`, `28.37 dB`) 100% 풀-VRAM 상주**(`11.1 GiB/GPU`, GPU당 4.8 GiB 이상 여유).
  - **더블버퍼 Row-Scaled FP16 프리필 + 3-Way 오버랩**: `comm_stream` 양방향 P2P 통신을 융합 `AddPeer + PostNorm + Res + Tap + NextNorm + FWHT` 및 `unpack_stream` strip-0 선행 언팩과 중첩.
  - `4K / 16K / 32K` **`2,683.4 / 2,516.7 / 2,346.8 tok/s`** 달성 (`32K`에서 `1× V100` 대비 **`2.01×` 초선형 스케일링**).
- **2-GPU NVLink 샤딩 `DFlash-2` 드래프터 + 공유 Sharded LM Head**:
  - `w_fc`, 5개 `DFlash-2` 레이어, KV 캐시, 무펜스 NVLink Top-K + LSE 병합을 **동기화된 듀얼 GPU CUDA Graph**에 100% 캡처하고 타깃 샤딩 `d_output_head` (`[101024, 101024]`) 직접 공유.
  - 드래프트 지연 **`6.33 ms → 3.62–3.97 ms/round` (`-37~43%`)** 단축 및 Rank 0 중복 full head 제거로 **GPU 0 VRAM 약 `-1.0 GiB` 절감**(`9,780 / 9,668 MiB` 대칭 분산).
- **Multi-CTA `LL16-F16` + 균형 `VTQ-QP` Split-K (`SK=2`) + 무손실 AVX2 `T=0.7` 검증**:
  - Volta 네이티브 10-bit `FP16x2` (`±65504` 클램프) Multi-CTA 융합 AllReduce + 결정적 자가 리셋 `Tp2RowBar`(`r0r1_mm=0` 랭크 간 비트 일치, `cudaMemset` 0회, CUDA Graph 안전).
  - `VoltaSplitKScratch::kMaxRows = 20480` 및 균형 `(s * nb) / S` Split-K (`SK=2` 기본화) 적용.
  - `verify_specinfer_tree_sample`에 무손실 AVX2 FMA Cephes `expf` 읽기전용 `(max, Z)` 리덕션 + 지연 확률 생성 적용.
  - `T=0.7` `DFlash-2` 최대 **`+40.2%`** 가속(EN `structured` `325.63 → 456.65`, KO `structured` `287.99 → 401.81 tok/s`).
- **Dense 아키텍처 지원 확장 & 멀티-GPU 변환기**:
  - Llama-3 smoothstep RoPE 스케일링(`rope.scaling.type="llama3"`) 및 Qwen 2.5/3·Llama-3 챗 템플릿 추가.
  - 플래너 프리셋: `gemma4-12b`, `gemma4-31b`, `qwen3-32b`, `llama3-70b`, `muse-glimmer-30b`.
  - 표준 어텐션 멀티-GPU `VTQ`/`FITQ` 변환기(`tools/vtq128/convert_hf_dense_vtq.py`) 및 네이티브 `sparkDash` `"items"[0]` JSON 로더 지원.
  - 자동 cuBLAS 탐색(`VXD_CUDATOOLKIT_LIBDIR` + `BUILD_RPATH`) 지원.
  - **`vxd-host-tests` 11/11 PASS** 및 **`vxd kcheck --devices 4,5` 45/45 PASS (`0 failures`)** 달성.

</details>

<details>
<summary><b><code>v0.1.2</code> 서빙·비전·툴콜 안정화 &amp; 멀티-NUMA 내역</b></summary>

- **Muse-Glimmer 1.5 멀티-세그먼트 추론 & OpenAI ATEM 툴콜**:
  - `vxd serve`와 `vxd run` 양쪽에 `MuseStreamParser`(`to=self`/`to=user`/`to=commentary`/`to=<tool>`) 적용해 사고 과정 및 헤더 유출 차단.
  - ATEM `<atem:function_calls>` 기반 OpenAI 툴콜(`tools`, `tool_choice`, `role: "tool"`, 스트리밍·비스트리밍 `tool_calls`, `finish_reason: "tool_calls"`) 완전 지원.
- **HTTP 서버 보안·표준 프로토콜 전면 보강**:
  - 전 경로 `--api-key` 인증 강제, HTTP 이미지 `data:` 전용 제한(`--allow-local-images` 옵트인), `stbi_info_from_memory` PNG 폭탄 차단, 로컬호스트 전용 CORS.
  - 30초 소켓 타임아웃, 최대 64 동시접속 및 안전 조인, `poll()` + IPv6 `getaddrinfo()`, `Expect: 100-continue`, 엄격한 `Content-Length`/chunked TE 적용.
  - `HEAD /health`, `GET /v1/models/{id}`, `POST /v1/completions`, `include_usage`, `vxd serve` 기본값 100% 무손실(`0.0 / 0.0`) 지원.
  - 전체 OpenAI 샘플링(`top_p`/`top_k`/`min_p`/페널티/`logit_bias`) 및 웹 플레이그라운드 업그레이드(API 키, Stop 버튼, `auto` 추론 강도).
- **토크나이저 · JSON 스키마 문법 · SpecInfer**:
  - `O(L log L)` BPE, RFC 3629 UTF-8 `U+FFFD` `StreamDecoder` 및 `json_escape()`, 서로게이트 페어 디코딩 지원.
  - `JsonSchemaGrammar`(256B+ 키, `enum`/`const`/nullable/`$ref`/`anyOf`, 재귀/캐시 상한), `T > 0` 문법 SpecInfer 수정, 공유 타깃 버킷 EWMA 영속화.
- **멀티-NUMA CPU 오프로드 · WDDM/NVML 플래너 · 엔진 안전성**:
  - 멀티소켓/NPS4 `num_threads < numa_nodes` 시 `CpuFfnPool` 스트라이프 누락 수정(`vxd kcheck` **22/22 PASS**) 및 `FITQ_T2/T2P5/T3` AVX2 `kBiasInt <= 30` 가드 보강.
  - WDDM `-1024 MiB` 중복 차감 제거, NVML PCI Bus ID 매칭, `--vram-margin-mb`, `mmproj` 예약, OOB 경계 검사, `ev_embd_raw_copied` 동기화, Windows UTF-8 CLI 인자 적용.

</details>

<details>
<summary><b><code>v0.1.1</code> 커널 최적화 내역</b></summary>

- **전용 `k_flash_tree_attention_d128`**: SMEM `4.7 KiB`(기존 `18.5 KiB`), `o_acc[4]`, Volta SFU `__expf`, 분기 없는 SWA 링래핑 → 디코드/트리 FlashAttention **`1.53~1.65×`** 가속.
- **104회 융합 `PostNorm + Residual + NextRMSNorm + FWHT-128/2×64`**: 52개 레이어 + FinalNorm `PostNorm+Res` `0.94 ms → 0.015 ms/step`.
- **Volta `sm_70` `SPLIT_K` (`2×SM`) + 무나눗셈 SMEM-X `m16`**: 평균 검증 스텝 **`39.68 ms → 31.63 ms/step` (`-20.3%`)**.
- **이중 구간 과신 캘리브레이션**: 저수락 산문에는 `p^cal_exp` + 광폭 분기, 고수락 도메인에는 긴 주체인 보존(100% 무손실).

</details>

---

## 멀티-GPU TP=2 & TP=4 극한 콜렉티브 및 6-토폴로지 실측 벤치마크 (`v0.1.6`)

`v0.1.6`에서는 텐서 병렬 런타임 전반(`DualRankExecutor`, `Tp2Impl`, `DFlashDrafter::Tp2Impl`, `DensePlanner`, `vxd serve`, `vxd kcheck`)을 **`W ∈ {2, 4}`**로 전면 일반화하고, **NVLink**, **PCIe P2P (`PIX`)**, **비-P2P PCIe (`NODE`/Host)** 링크별 물리 한계에 맞춘 전용 극한 콜렉티브(`--devices d0,d1[,d2,d3]`, `--tp-link auto|p2p|pcie|host`)를 구현했습니다.

- **무펜스 128-bit NVLink `LL16` + 패킷-파이프라인 2-Phase `RS-AG LL16` (`W ∈ {2, 4}`)**:
  - 16바이트 정렬 `st/ld.volatile.global.v4.u32`(`6× FP16 + seq` 또는 `3× FP32 + seq`)로 **`MEMBAR.SYS` 0회 · 플래그 RTT 0회**를 달성하고 `PostNorm + Residual + LayerScalar + BF16 Tap + NextRMSNorm + FWHT`까지 단일 커널로 융합(Phase 1→2 간 CTA 배리어 0회).
  - **`Muse-Glimmer-30B` `NVLink 4장`** 기준 `T=0.0` **`739.30 tok/s`**(`E[τ]=12.14`, 펜스 기반 TORQ 대비 **`+48.7%`**), 순수 AR **`96.06 tok/s`**, `4K` 프리필 **`4,576.3 tok/s`**, `C=16` **`1,093.00 tok/s`**(`DFlash-2` 드래프트 `124.2 → 58.9 ms`, `2.11×` 단축) 달성.
- **CTA-샤딩 2-Phase `RS-AG CTA-TORQ` + 2-Step Bulk `RS-AG` 프리필 (`PCIe 4장 PIX`)**:
  - 기존 All-to-All PCIe 스위치 혼잡을 2단계 Reduce-Scatter/AllGather(`owner = cta_id & 3`, PCIe 와이어 트래픽 `2.0×` 절감)로 대체하고 타깃 디코드·샤딩 `DFlash-2`·`TP=4` 벌크 프리필(**`+79.7%`**, `544 → 978.5 tok/s`) 전 경로에 적용.
  - **`PCIe 4장 PIX`** `structured_c1` 초기 `215.72 → 427.44 tok/s`(**`+98.1%`**) 및 `Llama-3.3-70B` PCIe 4장 순수 AR **`40.34 tok/s`**(`NVLink 4장` `42.61 tok/s`의 **94.7%**!) 달성.
- **Zero-CPU Cross-DMA & AVX2-F16C `HostBulkReducePool` (`비-P2P PCIe NODE / Host`)**:
  - 비-P2P PCIe `NODE` 2장 환경에서 직접 Cross-GPU Pinned DMA로 CPU 병목을 제거해 **`4K/16K/32K` 프리필 `1,662.1 / 1,593.5 / 1,470.7 tok/s`**(`PCIe 2장 PIX` `1,661.2 tok/s`와 동급!)를 달성하고, `4장 Host` 환경에는 멀티스레드 AVX2+F16C 리덕션을 적용.
- **파이프라인 토큰-링 Full-Logits D2H (`world > 2`, `T > 0` 및 JSON 스키마 문법)**:
  - TP=4에서 4장이 동일 시점에 `12.9~16.8 MB` FP32 로짓을 D2H 전송할 때 발생하는 PCIe 스위치/루트 DMA 경합 폭증(`13.6~17.3 ms` → `~1.1 ms/round`)을 해소하고, 랭크 `r`의 호스트 `std::memcpy`를 랭크 `r+1`의 D2H와 병렬 중첩(`TP=2`는 기존 병렬 유지).
  - `NVLink 4장` 전 도메인 `T=0.7` 및 `json_guided_c1`을 **`+40.1% ~ +53.2%`** 가속(`EN structured T=0.7`: `411.68 → 600.99 tok/s`, `EN json_guided T=0.0`: `235.58 → 339.90 tok/s`), `PCIe 4장 PIX`에서도 **`+18.5% ~ +29.9%`** 가속.
- **전 빌드·테스트 매트릭스 무결성 검증 완료**: Windows MSVC `/W4 /WX`(`12/12`), Linux Host-Only `-Werror`(`12/12`), Linux CUDA 12.9 `sm_70` `-Werror`(`14/14`), 6개 물리 토폴로지 `vxd kcheck` 전원 **0 failures**.

### 1. 6-토폴로지 스케일링 비교표 — `Muse-Glimmer-1.5-30B VTQ_T4` + `DFlash-2` (100% 풀-VRAM, Best-of-3, 무손실 `--no-relax`)

모든 수치는 **`sparkDash` EN + `sparkDash-KO`**, `256`토큰 생성(`--reps 3`, 워밍업 제외, `--no-relax`), `vxd vx-prefill` 순수 프리필, **`Tesla V100-SXM2-16GB` (`300 W` TDP)** 실측입니다.

| 토폴로지 · 링크 프로토콜 | 순수 프리필 (`4K / 16K / 32K`) | 순수 AR (`EN / KO`) | `DFlash-2` `T=0.0` EN (`Struct / Code / Prose / JSON / Guided`) | `DFlash-2` `T=0.7` EN (`Struct / Code / Prose / JSON / Guided`) | `DFlash-2` `T=0.0` KO (`Struct / Code / Prose / JSON / Guided`) | `C=16` 배치 `DFlash-2` (`Struct / Code`) |
| :--- | ---: | :---: | :--- | :--- | :--- | ---: |
| **`1× V100-16GB`** *(기준선)* | `1,462.8 / 1,327.7 / 1,168.2` | `39.70` | `362.92 / 260.21 / 96.94 / 156.39 / 149.36` | — | `359.35 / 247.76 / 63.53 / 182.70 / 179.79` | — |
| **`PCIe 2장 NODE`** *(비-P2P `Host-TORQ`)* | `1,662.1 / 1,593.5 / 1,470.7` | `59.75 / 56.61` | `352.20` (`12.14`) / `214.69` (`6.89`) / `125.03` (`3.75`) / `230.03` (`7.73`) / `186.73` (`6.71`) | `351.82` (`15.00`) / `184.15` (`6.71`) / `103.89` (`3.36`) / `183.21` (`7.08`) / `217.49` (`9.81`) | `300.68` (`10.20`) / `201.16` (`6.71`) / `81.86` (`2.43`) / `185.00` (`5.93`) / `215.08` (`8.50`) | `526.84 / 486.40 tok/s` |
| **`PCIe 2장 PIX`** *(`PCIe-P2P-TORQ-F16`)* | `1,661.2 / 1,589.2 / 1,518.3` | `60.71 / 60.18` | `383.50` (`12.14`) / `259.95` (`7.97`) / `138.94` (`3.81`) / `259.98` (`7.97`) / `199.52` (`6.71`) | `383.54` (`15.00`) / `206.70` (`6.89`) / `118.22` (`3.49`) / `210.21` (`7.73`) / `238.03` (`9.81`) | `337.31` (`10.20`) / `217.39` (`6.38`) / `89.37` (`2.38`) / `209.02` (`5.93`) / `233.98` (`8.23`) | `620.89 / 569.52 tok/s` |
| **`NVLink 2장`** *(`NVLink-LL16-F16`)* | `2,690.2 / 2,506.7 / 2,331.5` | `63.28 / 62.74` | `456.54` (`12.14`) / `288.75` (`7.50`) / `162.11` (`4.25`) / `290.29` (`7.73`) / `243.19` (`7.29`) | `455.73` (`15.00`) / `257.85` (`7.50`) / `145.81` (`3.70`) / `242.90` (`7.29`) / `287.51` (`10.20`) | `480.87` (`12.75`) / `241.46` (`6.07`) / `105.87` (`2.41`) / `249.98` (`6.22`) / `278.22` (`8.23`) | `783.61 / 722.72 tok/s` |
| **`PCIe 4장 Host`** *(비-P2P `Host-TORQ`)* | `247.4 / 247.2 / —` | `73.71` | `344.00` (`12.14`) / `218.15` (`6.89`) / `127.86` (`3.81`) / `230.45` (`7.73`) / `159.17` (`6.38`) | — | — | — |
| **`PCIe 4장 PIX`** *(`PCIe-P2P-TORQ-F16` + `RS-AG`)* | `978.5 / 965.8 / 953.2` | `78.85 / 78.13` | `427.44` (`12.14`) / `269.85` (`7.97`) / `150.18` (`3.75`) / `264.20` (`7.73`) / **`222.84`** (`7.08`) | **`392.59`** (`15.00`) / **`251.65`** (`9.11`) / **`131.69`** (`3.49`) / **`221.04`** (`7.50`) / **`257.81`** (`10.20`) | `377.75` (`10.20`) / `231.60` (`6.22`) / `108.20` (`2.55`) / `229.21` (`5.93`) / **`245.47`** (`7.97`) | **`648.38 / 600.81 tok/s`** |
| **`NVLink 4장`** *(`NVLink-LL16-F16` + `RS-AG`)* | **`4,576.3 / 4,294.5 / 3,607.7`** | **`96.06 / 95.06`** | **`739.30`** (`12.14`) / **`424.98`** (`7.29`) / **`220.95`** (`4.05`) / **`419.34`** (`7.50`) / **`339.90`** (`7.29`) | **`600.99`** (`15.00`) / **`298.59`** (`5.80`) / **`191.27`** (`3.45`) / **`335.80`** (`7.29`) / **`361.23`** (`9.44`) | **`665.08`** (`11.09`) / **`366.13`** (`6.54`) / **`159.21`** (`2.87`) / **`392.77`** (`7.50`) / **`352.49`** (`7.73`) | **`1,093.00 / 970.31 tok/s`** |

- **`NVLink 4장` KO `T=0.7` (`Muse-30B + DFlash-2`, 무손실)**: Struct **`533.70`** (`11.09`), Code **`410.43`** (`8.50`), Prose **`136.67`** (`2.36`), 자유 JSON **`357.48`** (`7.29`), 스키마 JSON **`413.73 tok/s`** (`11.09`).
- **`PCIe 4장 PIX` KO `T=0.7` (`Muse-30B + DFlash-2`, 무손실)**: Struct **`335.21`** (`11.09`), Code **`247.41`** (`8.23`), Prose **`93.38`** (`2.58`), 자유 JSON **`218.40`** (`7.08`), 스키마 JSON **`276.72 tok/s`** (`11.09`).
- *요약*: `1× V100` 대비 `NVLink 4장`은 `4K` 프리필 **`3.13×`**, `32K` 프리필 **`3.09×`**, 순수 AR **`2.42×`**, 단독 `DFlash-2` **`2.04×`**(`362.92 → 739.30 tok/s`) 스케일링을 달성합니다.

### 2. 멀티 모델 TP=4 / TP=2 풀-VRAM 매트릭스 — `Llama-3.3-70B`, `Qwen3-32B`, `Gemma-4-31B` (`VTQ_T4`, Best-of-3, 무손실 `--no-relax`)

`4× V100-16GB`에서는 **`Llama-3.3-70B-Instruct VTQ_T4` (`33.89 GiB`) + `Llama-3.2-1B` Companion + `16K~36K` `INT8` KV**가 CPU 오프로딩 `0%` **100% 풀-VRAM (`10.8~12.3 GiB/GPU`)**으로 상주하며, 단독 무손실 **`224.14 tok/s`**(`T=0.0`) / **`188.84 tok/s`**(`T=0.7`), `C=16` 합산 **`457.98 tok/s`**(`131K` Paged KV 풀)를 기록합니다.

| 모델 (`VTQ_T4`) · 토폴로지 · 드래프터 | 순수 프리필 (`4K / 16K / 32K`) | 순수 AR (`EN / KO`) | 온도 | EN `structured` | EN `code` | EN `prose` | EN `json` *(자유)* | EN `json_guided` *(스키마)* | KO `structured` | KO `code` | KO `prose` | KO `json` *(자유)* | KO `json_guided` *(스키마)* |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Llama-3.3-70B `VTQ_T4`**<br>`NVLink 4장` · `1B Companion` | **`1,850.9 / 1,311.9 / 897.7`** | **`42.61 / 41.16`** | `T=0.0`<br>`T=0.7` | **`224.14`** (`12.75`)<br>**`188.84`** (`12.14`) | **`158.89`** (`9.44`)<br>**`136.68`** (`8.79`) | **`111.08`** (`4.90`)<br>**`98.63`** (`4.64`) | **`164.53`** (`8.79`)<br>**`146.37`** (`9.44`) | **`142.79`** (`8.79`)<br>**`131.40`** (`8.79`) | **`154.62`** (`5.57`)<br>**`134.47`** (`5.57`) | **`173.61`** (`10.30`)<br>**`156.59`** (`10.84`) | **`74.65`** (`2.87`)<br>**`66.79`** (`2.71`) | **`167.96`** (`9.44`)<br>**`134.22`** (`8.50`) | **`166.93`** (`11.09`)<br>**`133.29`** (`9.81`) |
| **Llama-3.3-70B `VTQ_T4`**<br>`PCIe 4장 PIX` · `1B Companion` | `484.4 / 458.1 / 427.2` | `40.34 / 40.35` | `T=0.0`<br>`T=0.7` | **`164.74`** (`12.14`)<br>**`145.58`** (`12.14`) | **`119.55`** (`8.50`)<br>**`110.47`** (`9.11`) | **`87.91`** (`4.81`)<br>**`80.04`** (`4.64`) | **`116.11`** (`7.50`)<br>**`114.10`** (`8.23`) | **`108.23`** (`7.97`)<br>**`110.75`** (`9.11`) | **`111.50`** (`4.88`)<br>**`109.76`** (`5.57`) | **`128.17`** (`9.81`)<br>**`109.39`** (`7.72`) | **`62.82`** (`3.11`)<br>**`56.79`** (`3.00`) | **`122.99`** (`9.11`)<br>**`112.50`** (`8.79`) | **`117.93`** (`9.44`)<br>**`107.31`** (`9.11`) |
| **Qwen3-32B `VTQ_T4`**<br>`NVLink 4장` · `DFlash` | **`3,684.8 / 2,130.4 / 1,445.0`** | **`89.74 / 85.03`** | `T=0.0`<br>`T=0.7` | **`604.58`** (`10.62`)<br>**`495.26`** (`11.09`) | **`482.24`** (`8.50`)<br>**`380.77`** (`8.34`) | **`243.93`** (`3.75`)<br>**`181.28`** (`3.04`) | **`352.66`** (`6.22`)<br>**`328.41`** (`6.89`) | **`274.44`** (`5.54`)<br>**`242.07`** (`5.20`) | **`532.56`** (`9.44`)<br>**`514.31`** (`11.59`) | **`476.52`** (`8.50`)<br>**`319.26`** (`6.89`) | **`177.01`** (`3.11`)<br>**`136.77`** (`2.32`) | **`374.62`** (`6.71`)<br>**`308.78`** (`6.71`) | **`285.71`** (`6.07`)<br>**`324.21`** (`7.97`) |
| **Qwen3-32B `VTQ_T4`**<br>`NVLink 2장` · `DFlash` | `2,062.8 / 1,513.9 / 1,119.2` | `57.67 / 56.83` | `T=0.0`<br>`T=0.7` | `373.17` (`10.62`)<br>`330.24` (`10.62`) | `233.34` (`6.38`)<br>`219.02` (`7.08`) | `152.78` (`3.64`)<br>`116.06` (`3.00`) | `212.72` (`5.93`)<br>`223.29` (`7.08`) | `180.33` (`5.10`)<br>`161.96` (`5.00`) | — | — | — | — | — |
| **Qwen3-32B `VTQ_T4`**<br>`PCIe 4장 PIX` · `DFlash` | `969.6 / 889.2 / —` | `75.42 / 73.97` | `T=0.0`<br>`T=0.7` | `352.38` (`10.62`)<br>`297.28` (`10.20`) | `267.62` (`7.73`)<br>`213.00` (`7.08`) | `157.31` (`3.59`)<br>`118.89` (`2.97`) | `203.59` (`5.67`)<br>`182.51` (`6.07`) | `194.17` (`5.00`)<br>`149.67` (`4.64`) | — | — | — | — | — |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`NVLink 4장` · `DFlash` | **`3,715.5 / 2,925.6 / 2,105.9`** | **`84.21 / 82.67`** | `T=0.0`<br>`T=0.7` | **`650.13`** (`12.75`)<br>**`497.93`** (`13.42`) | **`365.87`** (`7.29`)<br>**`316.66`** (`8.50`) | **`213.06`** (`3.54`)<br>**`159.62`** (`3.15`) | **`330.09`** (`6.38`)<br>**`256.40`** (`6.38`) | **`312.61`** (`7.29`)<br>**`232.19`** (`6.54`) | **`719.40`** (`14.17`)<br>**`507.29`** (`14.17`) | **`486.73`** (`9.44`)<br>**`383.43`** (`10.20`) | **`132.58`** (`2.30`)<br>**`106.43`** (`1.99`) | **`347.50`** (`6.71`)<br>**`251.27`** (`6.38`) | **`301.19`** (`6.54`)<br>**`249.29`** (`7.50`) |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`NVLink 2장` · `DFlash` | `2,149.7 / 1,756.4 / 1,426.4` | `55.99 / 55.29` | `T=0.0`<br>`T=0.7` | `425.78` (`12.75`)<br>`357.63` (`13.42`) | `229.31` (`6.71`)<br>`226.63` (`8.23`) | `142.38` (`3.49`)<br>`109.78` (`3.07`) | `208.20` (`5.93`)<br>`175.68` (`6.22`) | `219.45` (`6.89`)<br>`176.86` (`6.38`) | — | — | — | — | — |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`PCIe 4장 PIX` · `DFlash` | `982.5 / 930.7 / —` | `71.39 / 70.28` | `T=0.0`<br>`T=0.7` | `397.73` (`12.75`)<br>`332.48` (`13.42`) | `236.98` (`7.73`)<br>`210.01` (`8.23`) | `147.70` (`3.59`)<br>`106.51` (`3.00`) | `211.42` (`6.22`)<br>`169.45` (`6.38`) | `209.90` (`6.54`)<br>`167.53` (`6.38`) | — | — | — | — | — |

- **`Llama-3.3-70B VTQ_T4` `C=16` 연속 배칭 (`131K` Paged `INT8` KV, 100% 풀-VRAM, `T=0.0`)**:
  - **`NVLink 4장`**: `code_c16` 합산 **`457.98 tok/s`** (`28.62/사용자`, `ITL 35.07 ms`, 순수 AR 대비 **`10.75×`**), `structured_c16` **`308.00 tok/s`** (`19.25/사용자`, `ITL 30.15 ms`).
  - **`PCIe 4장 PIX`**: `code_c16` 합산 **`309.06 tok/s`** (`19.32/사용자`, `ITL 51.97 ms`), `structured_c16` **`219.45 tok/s`** (`13.72/사용자`, `ITL 38.46 ms`).

---

## 멀티 모델 Dense 최적화 및 실기 벤치마크 (`v0.1.5`)

`v0.1.5`에서는 **Gemma-4 (`12B-it` / `31B-it`)**, **Qwen3-32B**, **Llama-3.3-70B** 모델군 전반에 Volta `sm_70` 전용 커널, 단일-슬랩 VRAM 아레나, 투기 디코딩 최적화를 일괄 적용해 `1× V100-SXM2-16GB (300 W)`, `1× V100-PCIE-32GB (250 W)`, `2× V100-SXM2-16GB (TP=2, PCIe Host-LL8)` 실기에서 전면 검증했습니다.

- **무스필 네이티브 Volta `m8n8k4` 대형 FlashPrefill (`HEAD_DIM=256/512`, `STACK: 0, LOCAL: 0`) + Gemma-4 연속 패킹 `QKV` 프리필 해금**:
  - `32K` 순수 프리필을 Gemma-4 12B **`3.30×`**(`562.1 → 1,857.5 tok/s`), Gemma-4 31B **`3.75×`**(`181.2 → 679.9 tok/s`) 가속.
- **Zero-SMEM `k_qkv_prep_fast<128/256/512>` + 레지스터 고속 트리/배치 어텐션 + 비트-동치 융합 `AttnOut → VTQ 2×64 FWHT` + 고속 `VTQ_T3/T3P5` 3비트 니블 디코더**:
  - `k_eq_v`, `v_norm`, 비례 RoPE, Llama-3 smoothstep RoPE를 단일 레지스터 경로로 통합하고 `VTQ_T3/T3P5` 순수 AR 디코드를 **`+5.2%~+8.9%`** 가속.
- **통합 DFlash v1 GPU Top-16 프로포절 (`STACK: 0`) + 한계 상관계수 바닥(Marginal-Correlation Floor) + 멀티스레드 무쓰기 AVX2 `T=0.7` 배치 검증**:
  - Gemma-4 12B/31B·Qwen3-32B 무손실 `T=0.7` DFlash를 **`+24%~+98.6%`** 끌어올리고 Gemma-4 12B `C=16 T=0.7` 연속 배칭을 `601.50 → 793.01 tok/s`(**`+31.8%`**)로 가속.
- **단일-슬랩 무파편화 `DeviceArena` / `Tp2DeviceArena` + 단계적 `d_w_full_f16` 축소 + Companion Rank-0 잔여 VRAM 플래닝 + 실측 `cudaMemGetInfo` 상한 클램프**:
  - 레이어당 CUDA 2 MiB VMM 반올림 낭비 **`524~650+ MiB`** 제거 — Gemma-4 31B·Qwen3-32B·Llama-3.3-70B `32K --kv-q8` OOM 및 Llama-70B+1B `8K --kv-q8` OOM을 완전 해소하고, **`2× V100-16GB`에서 Llama-3.3-70B `VTQ_T3` + `Llama-3.2-1B` Companion 100% 풀-VRAM (`15.8 / 14.8 GiB`)** 구동 달성.
- **Volta 타일 정렬 비편향 Ratio-of-EMAs Companion Spec (`K ∈ {5,6,7,10,12,14,15}`)**:
  - `Llama-3.3-70B + 1B`에서 옌센 하향 편향 및 `M=9` 2-패스 절벽을 제거해 무손실 Companion 디코드를 **`+51.7%` (`T=0.0`: `55.51 → 84.19 tok/s`)**, **`+68.5%` (`T=0.7`: `46.74 → 78.75 tok/s`)** 가속.
- **자동 `TP=2` 인터커넥트 안전 감지 (`NativeAtomicSupported` + 캐시된 150 ms 양방향 `LL16` 실측 프로브 + 조기 탈출 타임아웃 가드)**:
  - 비-NVLink PCIe `NODE` 멀티-GPU 호스트의 20초×80 스핀-웨이트 교착을 차단(`0 ms` 자동 `Host-LL8` 폴백)하면서 NVLink 시스템의 `NVLink/P2P-LL16` 성능은 그대로 보존.

### 1. 냉각 유지 순수 프리필 (`vxd vx-prefill`, `32K` ctx, Best-of-3, `v0.1.4` vs `v0.1.5`)

| 모델 및 양자화 | 하드웨어 및 링크 토폴로지 | KV 캐시 | `v0.1.4` (`4K / 16K / 32K`) | **`v0.1.5` (`4K / 16K / 32K`)** | 개선 / 수정 |
| :--- | :--- | :---: | ---: | ---: | :--- |
| **Gemma-4 12B-it** (`VTQ_T4`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | `1,889.3 / 970.0 / 562.1` | **`2,916.2 / 2,323.0 / 1,857.5 tok/s`** | **`+54.4% / +139.5% / +230.5%` (`3.30×`)** |
| **Gemma-4 31B-it** (`VTQ_T3P5`) | `1× V100-SXM2-16GB` (`300 W`) | `Q4-FWHT` | `643.2 / 308.2 / 181.2` | **`1,034.8 / 838.1 / 679.9 tok/s`** | **`+60.9% / +171.9% / +275.2%` (`3.75×`)** |
| **Gemma-4 31B-it** (`VTQ_T3P5`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | *OOM* | **`959.8 / 788.2 / 644.6 tok/s`** | **32K Q8 OOM 해소 + 풀 `HMMA.884`** |
| **Qwen3-32B** (`VTQ_T3`) | `1× V100-SXM2-16GB` (`300 W`) | `Q4-FWHT` | `982.5 / 695.7 / 497.9` | **`984.7 / 697.7 / 498.4 tok/s`** | **VRAM `-540 MiB` 절감 (`16,059 → 15,519 MiB`)** |
| **Qwen3-32B** (`VTQ_T3`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | *OOM* | **`764.2` (4K) / `585.0` (16K) `tok/s`** | **32K Q8 3-Way Hybrid OOM 해소** |
| **Llama-3.3-70B** (`VTQ_T3`) | `1× V100-PCIE-32GB` (`250 W`) | `Q4-FWHT` | `510.1 / 408.7 / 309.8` | **`507.4 / 409.4 / 319.2 tok/s`** | **32K `+3.0%` 개선, VRAM `-186 MiB`** |
| **Llama-3.3-70B** (`VTQ_T3`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | *OOM* | **`391.2 tok/s`** *(4K 3-Way Hybrid)* | **32K Q8 3-Way Hybrid OOM 해소** |
| **Gemma-4 31B-it** (`VTQ_T4`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | — | **`1,068.5 / 875.8 / 710.7 tok/s`** | `100%` 풀-VRAM (`20.8 / 32 GiB`) |
| **Qwen3-32B** (`VTQ_T4`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | — | **`1,031.6 / 753.0 / 555.2 tok/s`** | `100%` 풀-VRAM (`22.2 / 32 GiB`) |
| **Gemma-4 31B-it** (`VTQ_T4`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `INT8` (`Q8`) | — | **`1,165.0 / 1,031.7 / 895.2 tok/s`** | 대칭 `10.9 / 10.9 GiB`, `1× 32GB` 대비 **`+26.0%`** |
| **Qwen3-32B** (`VTQ_T4`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `INT8` (`Q8`) | — | **`1,143.1 / 941.7 / 736.8 tok/s`** | 대칭 `11.6 / 11.6 GiB`, `1× 32GB` 대비 **`+32.7%`** |
| **Llama-3.3-70B** (`VTQ_T3`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `Q4-FWHT` | — | **`540.9 / 469.2 / 397.5 tok/s`** | 대칭 `15.8 / 15.8 GiB`, `1× 32GB` 대비 **`+24.5%`** |

### 2. 무손실 투기 디코딩 A/B (`v0.1.4` → `v0.1.5`, `sparkDash` EN + `sparkDash-KO`, Best-of-3, `--no-relax`)

전 항목 **100% 무손실(`--no-relax`)**, `192`토큰 생성 기준 **`tok/s` (`E[τ]`)** 표기 (`json_c1` = 자유 JSON, `json_guided_c1` = JSON 스키마 문법 제약).

| 모델 · 하드웨어 · 드래프터 | 순수 AR (`code/prose`) | 온도 | EN `structured` | EN `code` | EN `prose` | EN `json` *(자유)* | EN `json_guided` *(스키마)* | KO `structured` | KO `code` | KO `prose` | KO `json` *(자유)* | KO `json_guided` *(스키마)* |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma-4 12B `VTQ_T4`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | **`75.54 / 75.93`**<br>*(v0.1.4: 73.6/71.0)* | `T=0.0` | **`507.94`** (`11.24`)<br>*+5.4%* | **`393.09`** (`8.68`)<br>*+2.6%* | **`177.25`** (`3.35`)<br>***+24.7%*** | **`245.57`** (`5.31`)<br>*+8.0%* | **`245.17`** (`5.62`)<br>***+39.5%*** | **`498.29`** (`11.24`)<br>*+6.5%* | **`419.38`** (`9.10`)<br>***+16.8%*** | **`124.18`** (`2.36`)<br>***+43.7%*** | **`259.90`** (`5.46`)<br>*+11.8%* | **`286.61`** (`7.64`)<br>***+41.7%*** |
| **Gemma-4 12B `VTQ_T4`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | *(동일)* | `T=0.7` | **`388.05`** (`10.61`)<br>***+39.4%*** | **`326.75`** (`9.10`)<br>***+38.9%*** | **`148.50`** (`3.18`)<br>***+79.7%*** | **`224.59`** (`5.62`)<br>***+51.8%*** | **`215.07`** (`6.16`)<br>***+80.2%*** | **`407.36`** (`11.24`)<br>***+47.2%*** | **`319.82`** (`8.30`)<br>***+38.6%*** | **`102.19`** (`2.20`)<br>***+98.6%*** | **`200.06`** (`5.16`)<br>***+42.7%*** | **`209.95`** (`6.16`)<br>***+66.3%*** |
| **Gemma-4 31B `VTQ_T3P5`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | **`33.10 / 30.61`**<br>*(v0.1.4: 30.4/28.3)* | `T=0.0` | **`253.68`** (`13.64`)<br>*+5.2%* | **`139.57`** (`7.07`)<br>*+9.3%* | **`78.61`** (`3.41`)<br>***+39.0%*** | **`114.01`** (`5.97`)<br>*-0.3%* | **`131.87`** (`6.82`)<br>***+16.9%*** | **`245.29`** (`13.64`)<br>*+5.9%* | **`175.33`** (`9.55`)<br>*-2.5%* | **`56.86`** (`2.62`)<br>***+49.8%*** | **`124.62`** (`6.59`)<br>*+11.4%* | **`124.81`** (`6.37`)<br>***+20.7%*** |
| **Gemma-4 31B `VTQ_T3P5`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | *(동일)* | `T=0.7` | **`228.29`** (`13.64`)<br>***+37.0%*** | **`125.51`** (`7.35`)<br>*-3.9%* | **`62.86`** (`2.98`)<br>***+40.2%*** | **`105.52`** (`5.97`)<br>***+15.6%*** | **`113.61`** (`6.82`)<br>***+35.2%*** | **`228.27`** (`13.64`)<br>***+23.9%*** | **`159.84`** (`10.05`)<br>*+12.1%* | **`49.28`** (`2.36`)<br>***+70.5%*** | **`108.24`** (`6.37`)<br>*+12.8%* | **`116.60`** (`7.07`)<br>***+25.5%*** |
| **Qwen3-32B `VTQ_T3`**<br>`1× V100-16GB` · `DFlash` (`4K Q8`) | **`34.74 / 32.52`**<br>*(v0.1.4: 33.0/30.8)* | `T=0.0` | **`207.73`** (`11.24`)<br>*+2.1%* | **`156.24`** (`7.35`)<br>***+22.4%*** | **`81.97`** (`3.47`)<br>***+43.3%*** | **`113.65`** (`5.62`)<br>***+19.3%*** | **`99.46`** (`4.66`)<br>***+24.0%*** | **`202.88`** (`10.61`)<br>***+23.6%*** | **`157.05`** (`7.96`)<br>***+27.1%*** | **`57.49`** (`2.65`)<br>***+41.9%*** | **`132.90`** (`6.82`)<br>*+13.4%* | **`137.22`** (`7.07`)<br>***+18.3%*** |
| **Qwen3-32B `VTQ_T3`**<br>`1× V100-16GB` · `DFlash` (`4K Q8`) | *(동일)* | `T=0.7` | **`195.12`** (`10.61`)<br>***+24.7%*** | **`137.38`** (`7.35`)<br>***+32.9%*** | **`66.96`** (`3.13`)<br>***+48.4%*** | **`111.22`** (`6.37`)<br>***+20.1%*** | **`100.12`** (`5.79`)<br>*+8.9%* | **`171.90`** (`10.05`)<br>*+10.0%* | **`145.03`** (`8.30`)<br>***+31.3%*** | **`55.86`** (`2.62`)<br>***+63.4%*** | **`121.98`** (`7.35`)<br>***+22.2%*** | **`139.93`** (`7.96`)<br>***+41.7%*** |
| **Llama-3.3-70B `VTQ_T3`**<br>`1× V100-32GB` · `1B Companion` (`4K Q4`) | **`15.30 / 13.32`**<br>*(v0.1.4: 14.9/13.1)* | `T=0.0` | **`84.19`** (`10.05`)<br>***+51.7%*** | **`58.39`** (`6.28`)<br>***+23.8%*** | **`35.90`** (`3.60`)<br>*+12.9%* | **`46.81`** (`5.79`)<br>*+11.3%* | **`59.31`** (`8.68`)<br>***+23.3%*** | **`59.71`** (`7.80`)<br>***+63.4%*** | **`47.13`** (`5.31`)<br>*+12.3%* | **`23.47`** (`2.51`)<br>***+29.0%*** | **`55.99`** (`7.96`)<br>*+8.1%* | **`65.21`** (`10.05`)<br>***+45.9%*** |
| **Llama-3.3-70B `VTQ_T3`**<br>`1× V100-32GB` · `1B Companion` (`4K Q4`) | *(동일)* | `T=0.7` | **`78.75`** (`11.94`)<br>***+68.5%*** | **`47.03`** (`6.71`)<br>***+17.9%*** | **`27.94`** (`3.54`)<br>*81°C 연속* | **`47.76`** (`6.59`)<br>*+5.1%* | **`55.38`** (`8.30`)<br>***+20.1%*** | **`45.97`** (`6.50`)<br>*+15.0%* | **`33.84`** (`4.15`)<br>*+5.6%* | **`21.91`** (`2.42`)<br>*+12.6%* | **`51.36`** (`7.64`)<br>*+7.3%* | **`48.62`** (`7.64`)<br>*+3.4%* |

- **Gemma-4 12B `C=16` 배치 DFlash (`1× V100-16GB`, `2K Q8`, 무손실)**:
  - `T=0.0`: `structured_c16` **`956.07 tok/s`** (`59.75/사용자`, `E[τ]=1.98`, `ITL 33.47 ms`), `code_c16` **`821.65 tok/s`** (`51.35/사용자`, `E[τ]=1.91`).
  - `T=0.7`: `structured_c16` **`793.01 tok/s`** (`v0.1.4` `601.50` 대비 **`+31.8%`**, `ITL 53.20 → 40.35 ms`), `code_c16` **`698.35 tok/s`** (`v0.1.4` `567.03` 대비 **`+23.2%`**).
- **Llama-3.3-70B `8K --kv-q8` + `1B Companion` OOM 해소 (`1× V100-32GB`, `code_c1`, `T=0.0`)**: `v0.1.4` *OOM* → `v0.1.5` **`68.69 tok/s`** (`E[τ]=8.47`, 무손실).

### 3. `1× V100-PCIE-32GB` & `2× V100-SXM2-16GB (TP=2, PCIe Host-LL8)` 풀-VRAM 매트릭스 (`v0.1.5`)

NVLink가 없는 AMD EPYC PCIe `NODE` 호스트에서 실측했습니다(별도 플래그 없이 `vxd`가 `0 ms` 내 `Host-LL8` 자동 선택).

PCIe `Host-LL8` 환경에서도 `2× V100-16GB`로 **Gemma-4 31B `VTQ_T4`**, **Qwen3-32B `VTQ_T4`**, **Llama-3.3-70B `VTQ_T3` + `Llama-3.2-1B` Companion** 모두 오프로딩 `0%` 풀-VRAM 구동이 가능합니다:

| 모델 · 하드웨어 및 링크 | GPU당 VRAM | AR (`code/prose`) | 온도 | EN `structured` | EN `code` | EN `prose` | EN `json` *(자유)* | EN `json_guided` *(스키마)* | KO `structured` | KO `code` | KO `prose` | KO `json` *(자유)* | KO `json_guided` *(스키마)* |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma-4 31B `VTQ_T4`**<br>`1× V100-PCIE-32GB` (`8K Q8`) | `21.2 GiB` | `31.73 / 28.31` | `T=0.0`<br>`T=0.7` | **`253.93`** (`13.64`)<br>**`211.68`** (`12.73`) | **`124.78`** (`6.59`)<br>**`113.20`** (`7.07`) | **`72.07`** (`3.98`)<br>**`58.12`** (`3.13`) | **`104.69`** (`5.79`)<br>**`94.56`** (`5.97`) | **`122.61`** (`6.59`)<br>**`106.89`** (`6.82`) | **`224.72`** (`13.64`)<br>**`209.03`** (`13.64`) | **`171.51`** (`9.55`)<br>**`180.80`** (`11.24`) | **`42.01`** (`2.17`)<br>**`41.48`** (`2.22`) | **`125.71`** (`6.82`)<br>**`118.03`** (`7.35`) | **`122.50`** (`6.82`)<br>**`114.64`** (`7.35`) |
| **Gemma-4 31B `VTQ_T4`**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8) | `12.1 / 10.8 GiB` | **`51.31 / 49.11`** | `T=0.0`<br>`T=0.7` | **`237.88`** (`13.64`)<br>**`206.27`** (`13.64`) | **`129.12`** (`6.59`)<br>**`116.13`** (`7.07`) | **`83.33`** (`3.35`)<br>**`68.18`** (`2.89`) | **`109.89`** (`5.62`)<br>**`97.65`** (`5.79`) | **`125.74`** (`5.62`)<br>**`113.02`** (`6.37`) | **`236.85`** (`13.64`)<br>**`214.28`** (`14.69`) | **`165.14`** (`8.68`)<br>**`161.00`** (`10.61`) | **`53.70`** (`2.17`)<br>**`53.21`** (`2.25`) | **`130.60`** (`6.82`)<br>**`113.23`** (`7.07`) | **`149.01`** (`7.07`)<br>**`117.97`** (`7.35`) |
| **Qwen3-32B `VTQ_T4`**<br>`1× V100-PCIE-32GB` (`8K Q8`) | `20.9 GiB` | `32.16 / 28.81` | `T=0.0`<br>`T=0.7` | **`226.88`** (`11.94`)<br>**`183.17`** (`10.61`) | **`150.13`** (`7.35`)<br>**`156.73`** (`9.10`) | **`84.08`** (`3.75`)<br>**`63.23`** (`3.29`) | **`99.15`** (`5.16`)<br>**`99.40`** (`5.97`) | **`107.28`** (`5.46`)<br>**`97.25`** (`5.46`) | **`201.15`** (`11.24`)<br>**`183.00`** (`11.24`) | **`166.02`** (`9.10`)<br>**`139.64`** (`7.96`) | **`52.69`** (`2.69`)<br>**`50.54`** (`2.65`) | **`118.39`** (`6.37`)<br>**`102.09`** (`5.97`) | **`100.16`** (`5.62`)<br>**`140.11`** (`9.10`) |
| **Qwen3-32B `VTQ_T4`**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8) | `12.1 / 10.3 GiB` | **`52.88 / 50.24`** | `T=0.0`<br>`T=0.7` | **`192.74`** (`7.64`)<br>**`174.13`** (`10.61`) | **`172.90`** (`8.68`)<br>**`153.70`** (`9.10`) | **`94.34`** (`3.75`)<br>**`73.66`** (`3.18`) | **`100.35`** (`5.03`)<br>**`101.75`** (`5.79`) | **`122.19`** (`5.16`)<br>**`87.77`** (`4.55`) | **`196.97`** (`10.05`)<br>**`171.46`** (`10.61`) | **`163.55`** (`8.30`)<br>**`148.62`** (`9.10`) | **`65.75`** (`2.69`)<br>**`60.64`** (`2.48`) | **`112.21`** (`5.62`)<br>**`108.42`** (`6.37`) | **`120.08`** (`5.31`)<br>**`115.73`** (`7.07`) |
| **Llama-3.3-70B `VTQ_T3` + 1B**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8, `4K Q4`) | **`15.8 / 14.8 GiB`** | **`26.10 / 24.23`** | `T=0.0`<br>`T=0.7` | **`84.05`** (`9.10`)<br>**`77.65`** (`8.68`) | **`59.37`** (`5.03`)<br>**`51.38`** (`4.66`) | **`43.10`** (`3.54`)<br>**`44.67`** (`3.98`) | **`53.87`** (`4.66`)<br>**`56.93`** (`5.16`) | **`61.05`** (`5.31`)<br>**`58.57`** (`5.46`) | **`84.75`** (`7.80`)<br>**`75.91`** (`6.50`) | **`50.35`** (`4.44`)<br>**`44.31`** (`4.06`) | **`35.98`** (`2.85`)<br>**`31.01`** (`2.51`) | **`59.59`** (`5.46`)<br>**`60.53`** (`5.62`) | **`63.57`** (`5.97`)<br>**`56.10`** (`5.31`) |

---

## 단일 V100 16GB 풀-VRAM 메모리 배치

`embed_tokens`를 호스트 RAM에 배치(`0.00 GiB` VRAM, `O(1)` 조회)하고 32K KV를 대칭 `INT8`로 압축해 **`All-VTQ_T4` + `DFlash-2`**를 16 GB HBM2에 오프로딩 `0%`로 상주시킵니다.

**`All-VTQ_T3P5`**는 **50레이어 비전 인코더(`VTQ_T5`, `1.15 GiB`)**까지 `50/50` 동시 풀-VRAM 적재가 가능합니다.

| 구성 요소 | **`All-VTQ_T4` (`4.125 bpw`, 권장)** | **`All-VTQ_T3P5` (`3.625 bpw`, +비전)** | **`All-VTQ_T5` (`5.125 bpw`, 32GB)** |
| :--- | ---: | ---: | ---: |
| `embed_tokens` (`202K × 6656`) | **0.00 GiB** (`0.65 GiB` RAM) | **0.00 GiB** (`0.57 GiB` RAM) | **0.00 GiB** (`0.80 GiB` RAM) |
| 52L Gated Attention + `lm_head` + Norms | **2.78 GiB** (`22.33 dB`) | **2.44 GiB** (`18.93 dB`) | **3.45 GiB** (`28.37 dB`) |
| 52L SwiGLU FFN (`19968` dim) | **9.96 GiB** (`22.33 dB`) | **8.75 GiB** (`18.93 dB`) | **12.37 GiB** (`28.37 dB`) |
| 공식 5L `DFlash-2` + `CandidateSelector` | **1.62 GiB** (`VTQ_T4`+`Q8_0`) | **1.62 GiB** (`VTQ_T4`+`Q8_0`) | **1.62 GiB** (`VTQ_T4`+`Q8_0`) |
| 32K KV 캐시 (`39` SWA + `13` Global) + 스크래치 | **0.51 GiB** (`INT8` KV) | **0.51 GiB** (`INT8` KV) | **0.51 GiB** (`INT8` KV) |
| **텍스트 + DFlash 총 VRAM** | **14.87 GiB** *(V100-16G 오프로드 `0%`)* | **13.33 GiB** *(+1.15G 비전 50/50)* | **17.95 GiB** *(V100-32G / 24G+)* |

> 8~12 GB GPU(예: `RTX 3060 12GB`, `sm_86`)에서는 3-Way 하드웨어 오버랩(`VRAM || 비동기 PCIe DMA || Dual-NUMA AVX2`)이 자동 활성화됩니다.

---

## 냉각 유지 2× V100-16GB NVLink (`TP=2`) 실측 벤치마크

**`2× Tesla V100-SXM2-16GB NVLink`**(`sm_70`, 각 순정 `300 W` TDP, `NV2` NVLink, `32K` ctx, `100%` 풀-VRAM) 기준 측정입니다.

매 회차 **`≤58°C` 냉각 대기**(`--cooldown-temp 58 --cooldown-sec 3`), 워밍업 제외 Best-of-3, 환경변수 0개 기본 실행 기준(`v0.1.3`).

### 1. `All-VTQ_T4` (`4.125 bpw`, `13.39 GiB`, `22.31 dB`) — 순수 프리필 & 순수 AR

`DFlash-2 TP=2` + `32K` KV 적재 시 양 GPU 대칭 **`9,780 / 9,668 MiB`** 사용(GPU당 `6 GiB` 이상 여유).

| 항목 | `1× V100` | `2× V100` 초기 TP=2 | **`2× V100` `v0.1.3`** | 최적화 개선 | `1× V100` 대비 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **순수 프리필 `4K`** (`vxd vx-prefill`) | `1,462.8` | `2,395.8` | **`2,683.4 tok/s`** | **+12.0%** | **1.83×** |
| **순수 프리필 `16K`** (`vxd vx-prefill`) | `1,327.7` | `2,254.3` | **`2,516.7 tok/s`** | **+11.6%** | **1.90×** |
| **순수 프리필 `32K`** (`vxd vx-prefill`) | `1,168.2` | `2,117.1` | **`2,346.8 tok/s`** | **+10.9%** | **2.01×** |
| **순수 AR `M=1`** (NVLink) | `39.70` | `63.51` | **`68.09 tok/s`** | **+7.2%** | **1.72×** |
| **순수 AR `M=1`** (Host-LL8 폴백) | — | `54.65` | **`56.07 tok/s`** | **+2.6%** | — |

### 2. `All-VTQ_T4` — 10개 도메인 `sparkDash` EN + `sparkDash-KO` `DFlash-2` 무손실 (`T=0.0` & `T=0.7`)

| 도메인 (`32K ctx`, `256 tok`, `lossless=yes`) | 라우팅 | **`T=0.0` `v0.1.3`** (`E[τ]`) | 초기 TP=2 대비 | **`T=0.7` `v0.1.3`** (`E[τ]`) | 초기 TP=2 대비 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=self` | **`478.39 tok/s`** (`12.14`) | **+13.8%** | **`456.65 tok/s`** (`15.00`) | **+40.2%** |
| **`sparkDash` EN — `code_c1`** | `to=self` | **`297.76 tok/s`** (`7.29`) | **+14.5%** | **`272.18 tok/s`** (`7.97`) | **+26.2%** |
| **`sparkDash` EN — `json_c1`** *(자유)* | `to=self` | **`314.98 tok/s`** (`7.97`) | **+11.2%** | **`257.33 tok/s`** (`7.73`) | **+36.9%** |
| **`sparkDash` EN — `json_guided_c1`** *(스키마)* | `to=user` | **`244.71 tok/s`** (`7.08`) | **+11.2%** | **`279.39 tok/s`** (`10.20`) | **+9.5%** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`171.33 tok/s`** (`3.92`) | **+16.4%** | **`145.77 tok/s`** (`3.75`) | **+23.1%** |
| **`sparkDash-KO` — `structured_c1`** | `to=self` | **`448.21 tok/s`** (`11.59`) | **+20.4%** | **`401.81 tok/s`** (`12.14`) | **+39.5%** |
| **`sparkDash-KO` — `code_c1`** | `to=self` | **`260.58 tok/s`** (`6.71`) | **+16.3%** | **`240.36 tok/s`** (`6.89`) | **+13.6%** |
| **`sparkDash-KO` — `json_c1`** *(자유)* | `to=self` | **`269.76 tok/s`** (`6.71`) | **+34.0%** | **`256.94 tok/s`** (`7.73`) | **+19.0%** |
| **`sparkDash-KO` — `json_guided_c1`** *(스키마)* | `to=user` | **`263.19 tok/s`** (`7.97`) | **+5.3%** | **`289.05 tok/s`** (`10.62`) | *라운드당 -7.0%* |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`114.35 tok/s`** (`2.52`) | **+14.7%** | **`99.63 tok/s`** (`2.41`) | **+17.8%** |

- **가변 완화 수락 (`--relax 0.30 --relax-prose 0.10`, `T=0.0`)**:
  - EN `structured` **`545.90 tok/s`** (`E[τ]=14.17`, `rel=2`) · EN `code` **`340.84 tok/s`** (`8.79`, `rel=5`).
  - EN `prose` **`188.78 tok/s`** (`4.90`, `rel=17`) · KO `prose` **`123.13 tok/s`** (`3.19`, `rel=18`).

### 3. `All-VTQ_T5` (`5.125 bpw`, `16.64 GiB`, `28.37 dB`) — `2× V100-16GB` 100% 풀-VRAM

`DFlash-2 TP=2` + `32K` KV 포함 양 GPU 대칭 **`11,344 / 11,234 MiB`** (오프로딩 `0%`, GPU당 `~4.8 GiB` 여유).

| 항목 (`All-VTQ_T5`, `32K ctx`, `lossless=yes`) | 초기 TP=2 (`E[τ]`) | **`v0.1.3` 최적화** (`E[τ]`) | 최적화 개선 |
| :--- | ---: | ---: | ---: |
| **순수 프리필 `4K / 16K / 32K`** | `2,396.9 / 2,254.3 / 2,119.7` | **`2,672.3 / 2,503.8 / 2,336.4 tok/s`** | **+11.5% / +11.1% / +10.2%** |
| **순수 AR `M=1`** (NVLink) | `39.27` (`1.00`) | **`41.22 tok/s`** (`1.00`) | **+5.0%** |
| **`DFlash-2` EN `structured_c1`** (`T=0.0`) | `307.81` (`12.14`) | **`349.02 tok/s`** (`12.14`) | **+13.4%** |
| **`DFlash-2` EN `code_c1`** (`T=0.0`) | `186.73` (`7.29`) | **`222.21 tok/s`** (`7.73`) | **+19.0%** |
| **`DFlash-2` EN `json_guided_c1`** (`T=0.0`, 스키마) | — | **`187.33 tok/s`** (`7.50`, valid-prefix) | — |
| **`DFlash-2` EN `prose_c1`** (`T=0.0`) | `106.35` (`4.18`) | **`116.77 tok/s`** (`4.05`) | **+9.8%** (라운드당 `-11.8%`) |
| **`DFlash-2` KO `prose_c1`** (`T=0.0`) | — | **`85.60 tok/s`** (`2.97`) | — |

### 4. 단조 증가 연속 배칭 (`C = 1..32`), 멀티슬롯 배치 `DFlash-2`, 단일패스 `M=32` & 실시간 `vxd serve` 실측 (`All-VTQ_T4`)

**`2× Tesla V100-SXM2-16GB NVLink`** (GPUs 4 & 5, 순정 `300 W` TDP, `ctx=4096`, `256 tok`, `T=0.0`, `--no-relax`, **`≤58°C`** 냉각 대기, 워밍업 제외 Best-of-3).

TensorFold `sparkDash` 표준 세트 기준, 전 워크로드에서 저동시성 하락 없이 **`C=1 → 2 → 4 → 8 → 16 → 32` 엄격 단조 증가**를 달성했습니다:

| 동시성 | 모드 / Spec / KV | `structured` (`E[τ]`) | `code` (`E[τ]`) | `prose` (`E[τ]`) | `ITL` (`ms/step`) | 기존 AR 배치 대비 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`C = 1`** | 단독 `DFlash-2` (`K=16`, `INT8`) | **`471.02 tok/s`** (`12.14`) | **`312.10 tok/s`** (`7.97`) | **`166.21 tok/s`** (`3.75`) | `22.7–25.9 ms` | `1.00×` *(무손실)* |
| **`C = 2`** | 배치 `DFlash-2` (`K=16, M=32`, `INT8`) | **`662.22 tok/s`** (`331/u`, `12.44`) | **`474.79 tok/s`** (`237/u`, `9.44`) | **`185.85 tok/s`** (`93/u`, `3.54`) | `34.8–36.8 ms` | **`C=1` 대비 +1.41~1.52×** |
| **`C = 4`** | 배치 `DFlash-2` (`K=8, M=32`, `INT8`) | **`753.69 tok/s`** (`188/u`, `7.08`) | **`545.30 tok/s`** (`136/u`, `5.73`) | **`347.90 tok/s`** (`87/u`, `3.29`) | `37.6–37.7 ms` | **`+2.39×`** *(기존 `228`)* |
| **`C = 8`** | 배치 `DFlash-2` (`K=4, M=32`, `INT8`) | **`816.88 tok/s`** (`102/u`, `3.88`) | **`661.50 tok/s`** (`83/u`, `3.36`) | **`558.09 tok/s`** (`70/u`, `2.69`) | `37.3–38.0 ms` | **`+1.54×`** *(기존 `429`)* |
| **`C = 16`** | 배치 `DFlash-2` (`K=2, M=32`, `INT8`) | **`824.48 tok/s`** (`51.5/u`, `1.98`) | **`748.76 tok/s`** (`46.8/u`, `1.87`) | **`727.31 tok/s`** (`45.5/u`, `1.77`) | `38.5–38.6 ms` | **`+1.17×`** *(기존 `707`)* |
| **`C = 16`** | 배치 `DFlash-2` (`K=2, M=32`, **`Q4-FWHT`**) | **`813.42 tok/s`** (`50.8/u`, `1.97`) | **`757.24 tok/s`** (`47.3/u`, `1.89`) | **`708.22 tok/s`** (`44.3/u`, `1.75`) | `38.7–39.2 ms` | **`+1.10×`** *(AR `691` 대비)* |
| **`C = 32`** | **단일패스 `m32`** (`K=1, M=32`, **`Q4-FWHT`**) | **`961.90 tok/s`** (`30.1/u`, `1.00`) | **`948.60 tok/s`** (`29.6/u`, `1.00`) | **`956.65 tok/s`** (`29.9/u`, `1.00`) | **`33.4–33.9 ms`** | **`+1.37×`** *(기존 `700`)* |

- **무손실 `T = 0.7` SpecInfer 배치 `DFlash-2` (`code`)**:
  - `C=1` `244.36 tok/s` (`E[τ]=6.89`) → `C=4` **`419.67 tok/s`** (`104.9/u`, `E[τ]=5.57`) → `C=8` **`508.15 tok/s`** (`63.5/u`, `E[τ]=3.45`, `lossless=yes`).
- **자동 토폴로지 실측 검증 (`--devices auto`, 수동 GPU 지정 0)**:
  - 6× V100-16GB 자동 탐색 후 대칭 여유 VRAM 최대인 NVLink 페어 `(2, 3)`(`15.8 GiB/GPU`) 선택 및 `dflash_slots=4, M_cap=32` 자동 구성.
  - `C=4 code`에서 **`534.87 tok/s`** (`133.7/u`, `E[τ]=5.73`) 달성.

#### 실시간 OpenAI HTTP/SSE 서버 실측 (`vxd serve --devices 4,5 --max-slots 16 --chunked-prefill 512 --kv-q8`, 16/16 E2E 통과)

| 실시간 HTTP/SSE 서빙 시나리오 (`2× V100-16GB NVLink`) | 실측 결과 | 지연 / 검증 수치 |
| :--- | :--- | :--- |
| **단독 `C=1` `DFlash-2` SSE** (`structured`, 256 tok) | **`476.36 tok/s`** | `TTFT = 188.3 ms` (무오버헤드 Slot-0 고속 경로) |
| **동시 `C=2` SSE** (`code`, 128 tok/요청, 배치 `DFlash-2`) | **`273.00 tok/s`** (`136.50/사용자`) | `wall = 0.94 s` · `TTFT = 135 ms` |
| **동시 `C=4` SSE** (`code`, 128 tok/요청, 배치 `DFlash-2`) | **`433.60 tok/s`** (`108.40/사용자`) | **기존 AR(`213.3`) 대비 `+2.03×`** · `wall = 1.18 s` · `TTFT = 144 ms` |
| **동시 `C=8` SSE** (`code`, 128 tok/요청, 배치 `DFlash-2`) | **`590.93 tok/s`** (`73.87/사용자`) | **기존 AR(`403.6`) 대비 `+1.46×`** · `wall = 1.73 s` · `TTFT = 250 ms` |
| **동시 `C=16` SSE** (`code`, 128 tok/요청, 배치 `DFlash-2`) | **`684.55 tok/s`** (`42.78/사용자`) | **기존 AR(`594.1`) 대비 `+1.15×`** · `wall = 2.99 s` · `TTFT = 482 ms` |
| **Paged 프리픽스 블록 공유** (`2,492`토큰 공통 시스템 프롬프트) | **TTFT `5.64×` 단축** | 콜드 `1,074.1 ms` → 웜 **`190.6 ms`** (`603` 히트 블록 + `<0.1 ms` DFlash-2 D2D 복사, `E[τ]=3.2~5.2`) |
| **Chunked Prefill 인터리빙** (디코드 중 `2,801`토큰 `1,676 ms` 프리필 유입) | **테일 ITL `5.64×` 감소** | 활성 디코드 `p50 ITL = 0.02 ms` · **`max ITL = 297.3 ms`** |
| **상용 API · 토폴로지 `/health` & `vxd chat` E2E 검증** | **16/16 PASS** | `/health` 토폴로지 · Keep-Alive · Embeddings · `n=2`/`logprobs` · `strict tools` · SSRF `400` · 취소 · `vxd chat` |

- **상용 API & E2E 상세 검증 (`16/16 PASS`)**:
  - `/health` `dflash_slots=16, M_cap=32, p2p=true, nvlink=true` 노출 · Keep-Alive FD 재사용 · 단절 취소 `<0.6 s`.
  - Embeddings(`dim=6656`, `norm=1.00000`) · `n=2`·`logprobs` · 동시 `strict tools`+`response_format` · SSRF `400` · `vxd chat` 2턴 `93.6%` KV 히트.

---

## 냉각 유지 단일 V100-16GB 실측 벤치마크

**`1× Tesla V100-SXM2-16GB`**(`sm_70`, 순정 `300 W` TDP, `32K` ctx, `100%` 풀-VRAM) 기준 측정입니다.

매 회차 시작 전 **`≤58°C` 냉각 대기**(`--cooldown-temp 58 --cooldown-sec 3`), 워밍업 제외 Best-of-3 기준(`v0.1.1` 기준선, `v0.1.2` 무회귀 검증).

### 1. 순수 프리필 (`vxd vx-prefill`, TTFT 분리 측정)

**8-Warp XOR-Swizzled `48 KiB` Volta `m8n8k4` FlashPrefill**, **연속 패킹 `QKV+Gate` 단일 GEMM**, **연산 간 Strip-0 프리페치**, **`4096`-토큰 청킹** 적용 결과입니다.

| 컨텍스트 길이 | **`All-VTQ_T4` (`4.125 bpw`)** | **`FITQ-128` (`3.73 bpw`)** | VTQ 가속폭 |
| :--- | ---: | ---: | ---: |
| **`4K`** (`4,096` tok) | **`1,462.8 tok/s`** (`2.80 s`) | `1,155.4 tok/s` (`3.55 s`) | **+26.6%** |
| **`16K`** (`16,384` tok) | **`1,327.7 tok/s`** (`12.34 s`) | `926.0 tok/s` (`17.69 s`) | **+43.4%** |
| **`32K`** (`32,768` tok) | **`1,168.2 tok/s`** (`28.05 s`) | `754.4 tok/s` (`43.44 s`) | **+54.9%** |

### 2. 디코드 및 `DFlash-2` 투기 디코딩 (`sparkDash` EN + `sparkDash-KO`, `T=0.0`)

- **순수 AR (`M=1`, `--drafter none`)**: **`39.54 – 39.83 tok/s`** (`All-VTQ_T4`, `v0.1.0` `34.79~38.01` 대비 상승).
- **자동 도메인 라우터 (`--reasoning-effort auto`)**: 구조화·코드·JSON은 직답(`to=user`), 산문·Q&A는 `to=self (low)` 자동 선택(`none|low|medium|high|xhigh` 수동 지정 가능).
- **가변 완화 수락 (`--relax 0.30 --relax-prose 0.10`)**: 고수락 구간 자동 우회(`rel=0`), 한글 JSON **`195.65`**, 영문 산문 **`103.86`**, 한국어 산문 **`78.26 tok/s`** 달성.

| 도메인 (`All-VTQ_T4`, `T=0.0`, `256 tok`) | 자동 라우팅 | **무손실 `T=0.0`** (`E[τ]`) | `v0.1.0` 대비 | **가변완화 `T=0.0`** (`E[τ]`, `rel`) |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`362.92 tok/s`** (`15.94`) | **+9.6%** | **`360.28 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`260.21 tok/s`** (`11.09`) | **+11.3%** | **`258.18 tok/s`** (`11.09`, `rel=0`) |
| **`sparkDash` EN — `json_c1` (자유)** | `to=user` | **`156.39 tok/s`** (`6.54`) | **+8.5%** | **`173.59 tok/s`** (`7.50`, `rel=4`) |
| **`sparkDash` EN — `json_guided_c1`** *(스키마)* | `to=user` | **`149.36 tok/s`** (`6.71`) | **+6.6%** | *(100% 무손실 문법)* |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`96.94 tok/s`** (`3.75`) | *100% 무손실* | **`103.86 tok/s`** (`4.40`, `rel=16`) |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`359.35 tok/s`** (`15.94`) | **+9.4%** | **`359.80 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`247.76 tok/s`** (`10.62`) | **+13.6%** | **`244.99 tok/s`** (`10.62`, `rel=2`) |
| **`sparkDash-KO` — `json_c1` (자유)** | `to=user` | **`182.70 tok/s`** (`7.73`) | **+19.0%** | **`195.65 tok/s`** (`8.50`, `rel=5`) |
| **`sparkDash-KO` — `json_guided_c1`** *(스키마)* | `to=user` | **`179.79 tok/s`** (`8.23`) | **+20.7%** | *(100% 무손실 문법)* |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`63.53 tok/s`** (`2.43`) | **+1.0%** | **`78.26 tok/s`** (`3.15`, `rel=27`) |

---

## 멀티모달 비전 (Auto-Tier VRAM/RAM)

외부 의존성 없는 네이티브 C++/CUDA **`Muse-Glimmer-1.5` 50레이어 비전 인코더**를 내장해 CLI `--image` 및 OpenAI `image_url` (`data:image/...;base64,...`)을 지원합니다.

- **내장 파이프라인**: `stb_image`, Lanczos-3 `smart_resize`, 2D Axial RoPE, Volta `D=96` 양방향 FlashAttention, 픽셀 셔플, `perception_emb_norm`.
- **VLM 가속**: **멀티턴 이미지 KV 프리픽스 캐시 재사용** + `DFlash-2`를 지원합니다.

- **`FULL-VRAM` (`50/50` 레이어 HBM2 상주)**:
  - 여유 VRAM이 충분하면 자동 활성화 — 단일 **16 GB V100**에서 `All-VTQ_T3P5` + `DFlash-2` + `VTQ_T5` 비전 실측 검증.
  - `651.5 MiB` 여유, 인코딩 `239.2 ms`, **`146.93 tok/s`** VLM Q&A 달성.
- **`HYBRID` / `RAM-STREAM`**:
  - 16 GB V100에서 `4.125 bpw` + DF2 + 32K KV가 꽉 찬 경우에도 여유 VRAM에 최대한 고정하고 나머지를 Pinned RAM에서 비동기 스트리밍합니다.
  - 30B 본체 가중치 축출 **`0%`**, `FULL-VRAM` 대비 비트 차이 **`0.00e+00`**을 유지합니다.

| 비전 `mmproj` | 용량 | PyTorch HF 코사인 (`448×336`) | 티어 일치도 | V100-16GB 실측 (`30B + DF2 + 32K`) |
| :--- | ---: | ---: | ---: | :--- |
| **`F16`** | `3.58 GiB` | **`0.999905`** (`MAE 0.0033`) | `0.00e+00` | 16GB `RAM-STREAM` / 32GB `FULL-VRAM` |
| **`VTQ_T5` (`5.125 bpw`)** ⭐ | `1.15 GiB` | **`0.937170`** (`28.36 dB`) | `0.00e+00` | **`3.6bpw` → `FULL-VRAM`, `239ms`, `146.9 tok/s`** \| **`4.1bpw` → `186.6 tok/s`, `381/399` KV 히트** |
| **`VTQ_T4` (`4.125 bpw`)** | `0.93 GiB` | **`0.855389`** (`22.30 dB`) | `0.00e+00` | 여유 VRAM 확보 시 자동 **`FULL-VRAM (50/50)`** (`0.48 s` 로드) |
