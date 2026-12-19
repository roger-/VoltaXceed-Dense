# VoltaXceed-Dense (`vxd`)

[![Release](https://img.shields.io/badge/release-v0.1.0-2563EB.svg)](https://github.com/wjsghk7664/VoltaXceed-Dense/releases/tag/v0.1.0)
[![Arch](https://img.shields.io/badge/CUDA-Volta%20sm__70%20%7C%20Ampere%20sm__86-0D9488.svg)](#quick-start--빠른-시작)
[![Vision](https://img.shields.io/badge/Vision-50L%20Auto--Tier%20VLM-7C3AED.svg)](#multimodal-vision--멀티모달-비전-auto-tier-vramram)
[![Tests](https://img.shields.io/badge/Tests-9%2F9%20Host%20%7C%2022%2F22%20kcheck-059669.svg)](#quick-start--빠른-시작)

**VoltaXceed-Dense (`vxd`)** is a native C++20 / CUDA inference engine engineered to run **30B-class Dense VLMs + `DFlash-2` Speculative Decoding + 50-layer Vision** on a **single 16 GB NVIDIA Tesla V100 (`sm_70`)** — powered by **Native Volta `VTQ 1.0` Quadpair (`4.125 bpw`, `22.33 dB` SQNR)** and **`FITQ-128`** trellis quantization.

**VoltaXceed-Dense (`vxd`)**는 단일 **16 GB NVIDIA Tesla V100 (`sm_70`)** 한 장에서 **30B급 Dense 멀티모달(VLM) + `DFlash-2` 투기 디코딩 + 50레이어 비전 인코더**를 구동하는 C++20 / CUDA 네이티브 추론 엔진입니다.

<p align="center">
  <img src="docs/v0.1.0_v100_benchmark.png" alt="VoltaXceed-Dense v0.1.0 Single Tesla V100-16GB Benchmark" width="760">
</p>

---

## Single V100 16GB Full-VRAM Fit / 단일 V100 16GB 풀-VRAM 배치

Standard 4-bit `Q4_K` (`16.36 GiB` before KV cache) overflows a 16 GB V100. By placing `embed_tokens` in Host RAM (`0.00 GiB` VRAM, `O(1)` lookup) and compressing 32K KV cache to symmetric `INT8`, **`All-VTQ_T4` (`4.125 bpw`) + `DFlash-2`** fits **100% inside 16 GB HBM2 (`900 GB/s`) with `0.00 GiB` text offload**.

표준 `Q4_K`(`16.36 GiB`)는 16 GB V100에 들어가지 않지만, `embed_tokens` 호스트 배치(`0.00 GiB` VRAM)와 `INT8` 32K KV 캐시를 결합해 **`All-VTQ_T4` (`4.125 bpw`) + `DFlash-2` 전체를 14.87 / 15.51 GiB 안에 텍스트 오프로딩 0%로 상주**시킵니다.

| Component / 구성 요소 | **`All-VTQ_T4` (`4.125 bpw`, 권장)** | **`FITQ-128` (`3.73 bpw`, 경량)** |
|---|---:|---:|
| `embed_tokens` (`202K × 6656`) | **0.00 GiB** VRAM (`0.65 GiB` RAM) | **0.00 GiB** VRAM (`0.57 GiB` RAM) |
| 52L Gated Attention + `lm_head` + Norms | **2.78 GiB** (`22.31 dB` SQNR) | **2.78 GiB** (`21.6 dB` SQNR) |
| 52L SwiGLU FFN (`19968` dim) | **9.96 GiB** (`22.31 dB` SQNR) | **8.75 GiB** (`18.5 dB` SQNR) |
| Official 5L `DFlash-2` + `CandidateSelector` | **1.62 GiB** (`VTQ_T4` + `Q8_0`) | **1.45 GiB** (`FITQ_T3P5` + `Q8_0`) |
| 32K KV Cache (`39` SWA + `13` Global) + Scratch | **0.51 GiB** (`INT8` KV + `m8n8k4`) | **0.51 GiB** (`INT8` KV + `m8n8k4`) |
| **Total Text + DFlash VRAM (`V100-16GB`)** | **14.87 / 15.51 GiB (`0%` Offload)** | **13.51 / 15.51 GiB (`0%` Offload)** |

> On 8–12 GB GPUs (e.g. `RTX 3060 12GB`, `sm_86`), `vxd` automatically engages its 3-Way Hardware Overlap Engine (`VRAM || Async PCIe DMA || Dual-NUMA AVX2`).

---

## Verified Cooled V100-16GB Benchmarks / 냉각 유지 단일 V100 실측 결과

Measured on **`1× Tesla V100-SXM2-16GB`** (`sm_70`, stock `300 W` TDP, `32K` ctx, `100%` Full-VRAM, actively cooled **`≤58°C`** via `--cooldown-temp 58 --cooldown-sec 3` before every rep, Best-of-3 excluding warmup).

### 1. Pure Prefill (`vxd vx-prefill`, TTFT-Separated / 순수 프리필)

Powered by **8-Warp XOR-Swizzled `48 KiB` Volta `m8n8k4` FlashPrefill**, **Packed Contiguous `QKV+Gate` Single GEMM**, **Cross-Op Strip-0 Prefetch**, and **`4096`-token chunking** (`75.4 TFLOPS` end-to-end effective incl. VTQ decompression at 4K).

| Context / 컨텍스트 | **`All-VTQ_T4` (`4.125 bpw`)** | **`FITQ-128` (`3.73 bpw`)** | Speedup |
|---|---:|---:|---:|
| **`4K` (`4,096` tok)** | **`1,470.8 tok/s`** (`2.78 s`) | `1,155.4 tok/s` (`3.55 s`) | **+27.3%** |
| **`16K` (`16,384` tok)** | **`1,351.0 tok/s`** (`12.13 s`) | `926.0 tok/s` (`17.69 s`) | **+45.9%** |
| **`32K` (`32,768` tok)** | **`1,175.6 tok/s`** (`27.87 s`) | `754.4 tok/s` (`43.44 s`) | **+55.8%** |

### 2. Decode & `DFlash-2` Speculative Decoding (`sparkDash` EN + `sparkDash-KO`, `T=0.0`)

- **Pure AR (`M=1`, `--drafter none`)**: **`34.79 – 38.01 tok/s`** (`All-VTQ_T4`), `29.05 – 30.50 tok/s` (`FITQ 3.73`).
- **Auto Domain Router (`--reasoning-effort auto`, default)**: Automatically selects direct **`to=user`** (Structured, Code, Free JSON, JSON Schema) vs official **`to=self (low)`** (Open-ended Prose / Q&A). Override with `--reasoning-effort none|low|medium|high|xhigh`.
- **Adaptive Relax (`--relax 0.30 --relax-prose 0.10`)**: Auto-bypasses on high-hit domains (`rel=0`), lifting prose to **`113.17 tok/s`** (EN) / **`75.68 tok/s`** (KO).

| Domain (`All-VTQ_T4`, `--reasoning-effort auto`, `T=0.0`, `256 tok`) | Auto Route | **Lossless `T=0.0`** (`E[τ]`) | **Adaptive Relax `T=0.0`** (`E[τ]`, `rel`) |
|---|---|---:|---:|
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`331.11 tok/s`** (`15.94`) | **`329.68 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`233.86 tok/s`** (`11.09`) | **`232.12 tok/s`** (`11.09`, `rel=0`) |
| **`sparkDash` EN — `json_c1` (Free)** | `to=user` | **`144.14 tok/s`** (`6.38`) | **`160.79 tok/s`** (`7.50`, `rel=4`) |
| **`sparkDash` EN — `json_guided_c1`** *(Byte-Trie Schema)* | `to=user` | **`140.11 tok/s`** (`6.54`) | _(100% lossless grammar)_ |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`107.56 tok/s`** (`4.25`) | **`113.17 tok/s`** (`4.72`, `rel=22`) |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`328.55 tok/s`** (`15.94`) | **`327.41 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`218.11 tok/s`** (`10.20`) | **`223.07 tok/s`** (`10.62`, `rel=2`) |
| **`sparkDash-KO` — `json_c1` (Free)** | `to=user` | **`153.57 tok/s`** (`6.89`) | **`176.43 tok/s`** (`8.23`, `rel=4`) |
| **`sparkDash-KO` — `json_guided_c1`** *(Byte-Trie Schema)* | `to=user` | **`148.97 tok/s`** (`7.08`) | _(100% lossless grammar)_ |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`62.89 tok/s`** (`2.43`) | **`75.68 tok/s`** (`3.04`, `rel=21`) |

---

## Multimodal Vision / 멀티모달 비전 (Auto-Tier VRAM/RAM)

`vxd` includes a zero-dependency C++/CUDA **`Muse-Glimmer-1.5` 50-layer Vision Encoder** (`stb_image` + `smart_resize` + Lanczos-3 + 2D Axial RoPE + Volta `D=96` Bidirectional FlashAttention + pixel shuffle + adapter/projection + `perception_emb_norm`), supporting `--image` in CLI and OpenAI `/v1/chat/completions` `image_url` (`data:image/...;base64,...`) with **multi-turn image KV prefix cache reuse** and full `DFlash-2` speculative decoding!

- **Auto-Tier Placement (`--vision-mode auto`, default)**:
  - **`FULL-VRAM` (`50/50` layers in HBM2)**: Automatically activated whenever spare VRAM fits the `mmproj` (e.g. lower-bpw text like `3.6 bpw` / `3.1 bpw`, no drafter, or 24–32 GB GPUs) — `reserved_vram_after_engine` guarantees prefill buffers never starve Vision VRAM.
  - **`HYBRID` / `RAM-STREAM`**: On a tightly packed 16 GB V100 (`4.125 bpw` 30B + DFlash-2 + 32K KV), pins as many layers as spare VRAM allows and asynchronously ping-pong streams the remainder from pinned Host RAM (**`0%` eviction of 30B text weights**, `0.00e+00` bit diff vs Full-VRAM!).

| Vision `mmproj` Precision | Size | Cosine vs PyTorch HF (`448×336`) | Tier Parity (`VRAM` vs `HYBRID` / `STREAM`) | Live V100-16GB VLM (`30B + DFlash-2 + 32K`) |
|---|---:|---:|---:|---|
| **`F16`** | `3.58 GiB` | **`0.999905`** (`MAE 0.0033`) | `0.00e+00` | `RAM-STREAM` on 16GB / `FULL-VRAM` on 32GB |
| **`VTQ_T5` (`5.125 bpw`)** | `1.15 GiB` | **`0.937170`** (`28.36 dB` SQNR) | `0.00e+00` | **Turn 1: `186.6 tok/s` (`E[τ]=7.25`)**, Turn 2: **`381/399` KV hit** |
| **`VTQ_T4` (`4.125 bpw`)** | `0.93 GiB` | **`0.855389`** (`22.30 dB` SQNR) | `0.00e+00` | Auto **`FULL-VRAM (50/50)`** with spare VRAM (`0.48 s` load) |

---

## Quick Start / 빠른 시작

### 1. Download Prebuilt Release (`v0.1.0` Linux `x86_64` Volta `sm_70`) or Build from Source

```bash
# Option A: Prebuilt Linux x86_64 Volta sm_70 binaries (CUDA 12.x)
curl -LO https://github.com/wjsghk7664/VoltaXceed-Dense/releases/download/v0.1.0/voltaxceed-dense-v0.1.0-linux-x86_64-sm70.tar.gz
tar -xzf voltaxceed-dense-v0.1.0-linux-x86_64-sm70.tar.gz

# Option B: Build from source (CUDA 12.8 / 12.9, -Werror clean)
cmake -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA_ARCH=70-real -DVXD_WERROR=ON
cmake --build build-sm70 -j

# Verify (9/9 Host Tests & 22/22 GPU Kernel Checks)
./build-sm70/vxd-host-tests
./build-sm70/vxd kcheck --device 0
```

### 2. Convert HuggingFace `Muse-Glimmer-1.5-30B` (Text + DFlash-2 + Vision `mmproj`)

```bash
# Text Backbone -> All-VTQ_T4 (4.125 bpw)
python3 tools/vtq128/convert_hf_muse_glimmer_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B muse_glimmer_1_5_30b_vtq_t4.gguf \
  --lib ./libvtq_encoder.so --attn-type VTQ_T4 --ffn-type VTQ_T4 --head-type VTQ_T4 --embd-type VTQ_T4 --devices 0

# Official DFlash-2 Drafter -> VTQ_T4 + Q8_0 Selector
python3 tools/vtq128/convert_hf_dflash_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B-assistant muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --lib ./libvtq_encoder.so --type VTQ_T4 --codebook-type Q8_0 --device 0

# Optional 50L Vision Tower -> VTQ_T5 (1.15 GiB, recommended) / VTQ_T4 (0.93 GiB) / F16 (3.58 GiB)
python3 tools/vtq128/convert_hf_muse_glimmer_mmproj_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf \
  --quant VTQ_T5 --lib ./libvtq_encoder.so --device 0
```

### 3. Run / Vision CLI / Prefill Bench / OpenAI Server (`Tesla V100 16GB`)

```bash
# Pure Prefill (4K / 16K / 32K, Best-of-3 with optional thermal cooldown)
./vxd vx-prefill --model muse_glimmer_1_5_30b_vtq_t4.gguf --drafter none \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 --reps 3 --cooldown-temp 58 --device 0

# Multimodal Vision + DFlash-2 CLI Inference (--vision-mode auto|vram|hybrid|stream)
./vxd run --model muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf --vision-mode auto \
  --image photo.png --ctx 32768 --max-tokens 256 --temp 0.0 \
  --prompt "Describe this image concisely."

# OpenAI-Compatible Vision + Text HTTP/SSE Server + Web Playground (http://localhost:8080)
./vxd serve --model muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf --vision-mode auto \
  --host 0.0.0.0 --port 8080 --ctx 32768 --device 0
```
