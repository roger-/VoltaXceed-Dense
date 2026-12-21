# VoltaXceed-Dense (`vxd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

[![Release](https://img.shields.io/badge/release-v0.1.2-2563EB.svg)](https://github.com/wjsghk7664/VoltaXceed-Dense/releases/tag/v0.1.2)
[![Arch](https://img.shields.io/badge/CUDA-Volta%20sm__70%20%7C%20Ampere%20sm__86-0D9488.svg)](#quick-start)
[![HF VTQ](https://img.shields.io/badge/HuggingFace-VTQ%203.6%20%7C%204.1%20%7C%205.1%20bpw-F59E0B.svg)](#pre-quantized-vtq-models-on-huggingface)
[![Vision](https://img.shields.io/badge/Vision-50L%20Auto--Tier%20VLM-7C3AED.svg)](#multimodal-vision-auto-tier-vramram)
[![Tests](https://img.shields.io/badge/Tests-9%2F9%20Host%20%7C%2022%2F22%20kcheck-059669.svg)](#quick-start)

**VoltaXceed-Dense (`vxd`)** is a native C++20 / CUDA inference engine engineered to run **30B-class Dense VLMs + `DFlash-2` Speculative Decoding + 50-layer Vision** on a **single 16 GB NVIDIA Tesla V100 (`sm_70`)** — powered by **Native Volta `VTQ 1.0` Quadpair (`3.625 / 4.125 / 5.125 bpw`)** and **`FITQ-128`** quantization.

> [!IMPORTANT]
> **Strongly Recommended — Always Use Native `VTQ` on Volta (`sm_70`)**
>
> Standard `Q4_K` (`16.36 GiB` before KV cache) overflows a 16 GB V100, and generic `FITQ-128` incurs extra trellis unpacking overhead on `sm_70`. **Native Volta `VTQ 1.0` Quadpair** maps directly to V100 FP16 Tensor Cores (`m8n8k4`), delivering **+0.8 to +1.5 dB higher SQNR**, **+27% to +55% faster Pure Prefill**, and **+25% to +35% faster Decode** than `FITQ-128`. Always use **`VTQ`** (`3.625 / 4.125 / 5.125 bpw`) on Volta GPUs.

<p align="center">
  <img src="docs/v0.1.1_v100_benchmark.png" alt="VoltaXceed-Dense v0.1.1 Single Tesla V100-16GB Benchmark" width="760">
</p>

---

## Pre-Quantized `VTQ` Models on HuggingFace

All pre-converted `Muse-Glimmer-1.5-30B` **`VTQ`** models are ready to download on HuggingFace Hub. Each repository also bundles the official 5-layer **`DFlash-2 VTQ_T4`** drafter (`1.39 GiB`) and 50-layer Vision **`mmproj`** (`VTQ_T5 1.15 GiB` & `VTQ_T4 954 MiB`).

| Precision | HuggingFace Repository | Main GGUF Size | Mean SQNR | Recommended Setup |
|---|---|---:|---:|---|
| **`All-VTQ_T4` (`4.125 bpw`)** ⭐ | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) | **`13.39 GiB`** | **`22.33 dB`** | **V100 16GB Sweet Spot** — `14.87 / 15.21 GiB` Full-VRAM (`30B + DFlash-2 + 32K KV`, `0%` offload, up to **`362.9 tok/s`**) |
| **`All-VTQ_T3P5` (`3.625 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) | **`11.77 GiB`** | **`18.93 dB`** | **V100 16GB Full-VRAM + Full Vision** — `30B + DFlash-2 + 50L Vision VTQ_T5 (50/50 FULL-VRAM) + 32K KV` (`651 MiB` free, **`146.9 tok/s`** VLM) |
| **`All-VTQ_T5` (`5.125 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw) | **`16.64 GiB`** | **`28.37 dB`** | **V100 32GB / 24GB+ Near-Lossless** — Near-FP16 fidelity (`28.37 dB`), fits `30B + DFlash-2 + Vision F16` 100% Full-VRAM on V100-32GB |

```bash
# Recommended 4.125 bpw (V100 16GB Sweet Spot: Text + DFlash-2 + Vision mmproj)
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw --local-dir ./vtq_4.1bpw

# 3.625 bpw (V100 16GB: 30B + DFlash-2 + 50L Vision VTQ_T5 all 100% FULL-VRAM)
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw --local-dir ./vtq_3.6bpw

# 5.125 bpw (V100 32GB / 24GB+: Near-Lossless 28.37 dB SQNR)
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw --local-dir ./vtq_5.1bpw
```

---

## Single V100 16GB Full-VRAM Ledger

By placing `embed_tokens` in Host RAM (`0.00 GiB` VRAM, `O(1)` lookup) and compressing the 32K KV cache to symmetric `INT8`, **`All-VTQ_T4` (`4.125 bpw`) + `DFlash-2`** fits **100% inside 16 GB HBM2 (`900 GB/s`) with `0.00 GiB` text offload**, while **`All-VTQ_T3P5` (`3.625 bpw`)** leaves enough headroom to pin **all 50/50 layers of the Vision Tower (`VTQ_T5`, `1.15 GiB`) in Full-VRAM simultaneously**.

| Component | **`All-VTQ_T4` (`4.125 bpw`, Rec.)** | **`All-VTQ_T3P5` (`3.625 bpw`, +Vision)** | **`All-VTQ_T5` (`5.125 bpw`, 32GB)** |
|---|---:|---:|---:|
| `embed_tokens` (`202K × 6656`) | **0.00 GiB** VRAM (`0.65 GiB` RAM) | **0.00 GiB** VRAM (`0.57 GiB` RAM) | **0.00 GiB** VRAM (`0.80 GiB` RAM) |
| 52L Gated Attention + `lm_head` + Norms | **2.78 GiB** (`22.33 dB` SQNR) | **2.44 GiB** (`18.93 dB` SQNR) | **3.45 GiB** (`28.37 dB` SQNR) |
| 52L SwiGLU FFN (`19968` dim) | **9.96 GiB** (`22.33 dB` SQNR) | **8.75 GiB** (`18.93 dB` SQNR) | **12.37 GiB** (`28.37 dB` SQNR) |
| Official 5L `DFlash-2` + `CandidateSelector` | **1.62 GiB** (`VTQ_T4` + `Q8_0`) | **1.62 GiB** (`VTQ_T4` + `Q8_0`) | **1.62 GiB** (`VTQ_T4` + `Q8_0`) |
| 32K KV Cache (`39` SWA + `13` Global) + Scratch | **0.51 GiB** (`INT8` KV + `m8n8k4`) | **0.51 GiB** (`INT8` KV + `m8n8k4`) | **0.51 GiB** (`INT8` KV + `m8n8k4`) |
| **Total Text + DFlash VRAM** | **14.87 GiB** (`V100-16GB 0% Offload`) | **13.33 GiB** (`+1.15G Vision 50/50 VRAM`) | **17.95 GiB** (`V100-32GB / 24GB+ Full`) |

> On 8–12 GB GPUs (e.g. `RTX 3060 12GB`, `sm_86`), `vxd` automatically engages its 3-Way Hardware Overlap Engine (`VRAM || Async PCIe DMA || Dual-NUMA AVX2`).

---

## Verified Cooled V100-16GB Benchmarks (`v0.1.1`)

Measured on **`1× Tesla V100-SXM2-16GB`** (`sm_70`, stock `300 W` TDP, `32K` ctx, `100%` Full-VRAM, actively cooled **`≤58°C`** via `--cooldown-temp 58 --cooldown-sec 3` before every rep, Best-of-3 excluding warmup).

**What's New in `v0.1.2` (Real-World Serving, Muse-Glimmer Reasoning/ATEM Tools, Security & Multi-NUMA Reliability)**:
- **Official Muse-Glimmer 1.5 Multi-Segment Reasoning & OpenAI Tool Calling**: Added `MuseStreamParser` (`to=self`/`to=user`/`to=commentary`/`to=<tool>`) across both `vxd serve` and `vxd run` (eliminating `assistant to=user` and thought leaks), plus full ATEM `<atem:function_calls>` OpenAI tool calling (`tools`, `tool_choice`, `role: "tool"`, streaming & non-streaming `tool_calls`, `finish_reason: "tool_calls"`).
- **HTTP Server Hardening & Full OpenAI Spec**: Enforced `--api-key` authentication across all routes (including `/chat/completions`), strict `data:`-only HTTP images (`--allow-local-images` opt-in) + `stbi_info_from_memory` PNG-bomb guard + localhost-only CORS, 30 s socket timeouts, max-64 concurrency with joined shutdown, `poll()` accept loop + IPv6/`localhost` `getaddrinfo()`, `Expect: 100-continue`, strict `Content-Length`/chunked TE, `HEAD /health`, `GET /v1/models/{id}`, `POST /v1/completions`, `include_usage` gating, lossless `vxd serve` defaults (`0.0 / 0.0`), full OpenAI sampling (`top_p`, `top_k`, `min_p`, penalties, `logit_bias`), and an upgraded Web Playground (API key, Stop button, `auto` reasoning effort).
- **Tokenizer, JSON Schema Grammar & SpecInfer**: Added `O(L log L)` BPE, RFC 3629 UTF-8 `U+FFFD` `StreamDecoder` & `json_escape()`, JSON surrogate-pair decoding, `JsonSchemaGrammar` 256B+ keys + UTF-8/escapes + `enum`/`const`/nullable/`$ref`/`anyOf` + recursion/cache caps, `T > 0` grammar SpecInfer fix, and shared target-bucket EWMA persistence.
- **Multi-NUMA CPU Offload, WDDM/NVML Planner & Engine Safety**: Fixed `CpuFfnPool` stripe clamping when `num_threads < numa_nodes` on multi-socket/NPS4 hosts (bringing live V100 `vxd kcheck` to **22/22 PASS**, `0 failure(s)`), fixed `FITQ_T2/T2P5/T3` AVX2 `kBiasInt <= 30` guard, removed duplicate WDDM `-1024 MiB` deduction + NVML PCI Bus ID matching + `--vram-margin-mb` + `mmproj` reservation, added strict context-length OOB bounds checks, persistent DMA/prefill slot busy tracking, `ev_embd_raw_copied` sync, Windows UTF-8 CLI argv, boolean `sliding_window_pattern`, and strict CLI numeric parsing.

**What's New in `v0.1.1`**:
- **Specialized `k_flash_tree_attention_d128`**: `4.7 KiB` SMEM (vs `18.5 KiB`), `o_acc[4]`, Volta SFU `__expf`, branchless SWA ring-wrap → **`1.53×–1.65×` faster Decode/Tree FlashAttention**.
- **104× Fused `PostNorm + Residual + NextRMSNorm + FWHT-128/2×64`** (`launch_postnorm_res_and_fitq_act`): Reduces `PostNorm+Res` from `0.94 ms` → **`0.015 ms/step`** across all 52 layers + FinalNorm.
- **Volta `sm_70` `SPLIT_K` (`2×SMs`) + Zero-Division SMEM-X `m16`**: Cuts average verify step from `39.68 ms` → **`31.63 ms/step` (`-20.3%`)**.
- **Dual-Regime Overconfidence Tree Calibration**: Power-law `p^cal_exp` + Root/Step-1 wide-branch packing for low-hit prose while preserving long primary chains on high-hit domains (100% lossless).

### 1. Pure Prefill (`vxd vx-prefill`, TTFT-Separated)

Powered by **8-Warp XOR-Swizzled `48 KiB` Volta `m8n8k4` FlashPrefill**, **Packed Contiguous `QKV+Gate` Single GEMM**, **Cross-Op Strip-0 Prefetch**, and **`4096`-token chunking**.

| Context Length | **`All-VTQ_T4` (`4.125 bpw`)** | **`FITQ-128` (`3.73 bpw`)** | VTQ Speedup |
|---|---:|---:|---:|
| **`4K` (`4,096` tok)** | **`1,462.8 tok/s`** (`2.80 s`) | `1,155.4 tok/s` (`3.55 s`) | **+26.6%** |
| **`16K` (`16,384` tok)** | **`1,327.7 tok/s`** (`12.34 s`) | `926.0 tok/s` (`17.69 s`) | **+43.4%** |
| **`32K` (`32,768` tok)** | **`1,168.2 tok/s`** (`28.05 s`) | `754.4 tok/s` (`43.44 s`) | **+54.9%** |

### 2. Decode & `DFlash-2` Speculative Decoding (`sparkDash` EN + `sparkDash-KO`, `T=0.0`)

- **Pure AR (`M=1`, `--drafter none`)**: **`39.54 – 39.83 tok/s`** (`All-VTQ_T4`, up from `34.79 – 38.01 tok/s` in `v0.1.0`).
- **Auto Domain Router (`--reasoning-effort auto`, default)**: Automatically selects direct **`to=user`** (Structured, Code, Free JSON, JSON Schema) vs official **`to=self (low)`** (Open-ended Prose / Q&A). Override with `--reasoning-effort none|low|medium|high|xhigh`.
- **Adaptive Relax (`--relax 0.30 --relax-prose 0.10`)**: Auto-bypasses on high-hit domains (`rel=0`), lifting KO JSON to **`195.65 tok/s`**, EN Prose to **`103.86 tok/s`**, and KO Prose to **`78.26 tok/s`**.

| Domain (`All-VTQ_T4`, `--reasoning-effort auto`, `T=0.0`, `256 tok`) | Auto Route | **Lossless `T=0.0`** (`E[τ]`) | vs `v0.1.0` | **Adaptive Relax `T=0.0`** (`E[τ]`, `rel`) |
|---|---|---:|---:|---:|
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`362.92 tok/s`** (`15.94`) | **+9.6%** | **`360.28 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`260.21 tok/s`** (`11.09`) | **+11.3%** | **`258.18 tok/s`** (`11.09`, `rel=0`) |
| **`sparkDash` EN — `json_c1` (Free)** | `to=user` | **`156.39 tok/s`** (`6.54`) | **+8.5%** | **`173.59 tok/s`** (`7.50`, `rel=4`) |
| **`sparkDash` EN — `json_guided_c1`** *(Byte-Trie Schema)* | `to=user` | **`149.36 tok/s`** (`6.71`) | **+6.6%** | _(100% lossless grammar)_ |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`96.94 tok/s`** (`3.75`) | _100% lossless_ | **`103.86 tok/s`** (`4.40`, `rel=16`) |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`359.35 tok/s`** (`15.94`) | **+9.4%** | **`359.80 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`247.76 tok/s`** (`10.62`) | **+13.6%** | **`244.99 tok/s`** (`10.62`, `rel=2`) |
| **`sparkDash-KO` — `json_c1` (Free)** | `to=user` | **`182.70 tok/s`** (`7.73`) | **+19.0%** | **`195.65 tok/s`** (`8.50`, `rel=5`) |
| **`sparkDash-KO` — `json_guided_c1`** *(Byte-Trie Schema)* | `to=user` | **`179.79 tok/s`** (`8.23`) | **+20.7%** | _(100% lossless grammar)_ |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`63.53 tok/s`** (`2.43`) | **+1.0%** | **`78.26 tok/s`** (`3.15`, `rel=27`) |

---

## Multimodal Vision (Auto-Tier VRAM/RAM)

`vxd` includes a zero-dependency C++/CUDA **`Muse-Glimmer-1.5` 50-layer Vision Encoder** (`stb_image` + `smart_resize` + Lanczos-3 + 2D Axial RoPE + Volta `D=96` Bidirectional FlashAttention + pixel shuffle + adapter/projection + `perception_emb_norm`), supporting `--image` in CLI and OpenAI `/v1/chat/completions` `image_url` (`data:image/...;base64,...`) with **multi-turn image KV prefix cache reuse** and full `DFlash-2` speculative decoding.

- **Auto-Tier Placement (`--vision-mode auto`, default)**:
  - **`FULL-VRAM` (`50/50` layers in HBM2)**: Automatically engaged whenever spare VRAM fits the `mmproj` — verified live on a single **16 GB V100** with **`All-VTQ_T3P5` (`3.625 bpw`) + `DFlash-2` + 50L Vision `VTQ_T5` (`50/50 FULL-VRAM`, `651.5 MiB` free, `239.2 ms` vision encode, `146.93 tok/s` VLM Q&A)**, or on 24–32 GB GPUs.
  - **`HYBRID` / `RAM-STREAM`**: On a tightly packed 16 GB V100 (`4.125 bpw` 30B + DFlash-2 + 32K KV), pins as many layers as spare VRAM allows and asynchronously ping-pong streams the remainder from pinned Host RAM (**`0%` eviction of 30B text weights**, `0.00e+00` bit diff vs Full-VRAM).

| Vision `mmproj` Precision | Size | Cosine vs PyTorch HF (`448×336`) | Tier Parity (`VRAM` vs `HYBRID` / `STREAM`) | Verified Live V100-16GB VLM (`30B + DFlash-2 + 32K`) |
|---|---:|---:|---:|---|
| **`F16`** | `3.58 GiB` | **`0.999905`** (`MAE 0.0033`) | `0.00e+00` | `RAM-STREAM` on 16GB / `FULL-VRAM` on 32GB |
| **`VTQ_T5` (`5.125 bpw`)** ⭐ | `1.15 GiB` | **`0.937170`** (`28.36 dB` SQNR) | `0.00e+00` | **`3.6bpw` → `FULL-VRAM (50/50)`, `239ms` enc, `146.9 tok/s`** \| **`4.1bpw` → `186.6 tok/s`, `381/399` KV hit** |
| **`VTQ_T4` (`4.125 bpw`)** | `0.93 GiB` | **`0.855389`** (`22.30 dB` SQNR) | `0.00e+00` | Auto **`FULL-VRAM (50/50)`** with spare VRAM (`0.48 s` load) |

---

## Quick Start

### 1. Download Prebuilt Release (`v0.1.2` Linux `x86_64` Volta `sm_70`) or Build from Source

```bash
# Option A: Prebuilt Linux x86_64 Volta sm_70 binaries (CUDA 12.x)
curl -LO https://github.com/wjsghk7664/VoltaXceed-Dense/releases/download/v0.1.2/voltaxceed-dense-v0.1.2-linux-x86_64-sm70.tar.gz
tar -xzf voltaxceed-dense-v0.1.2-linux-x86_64-sm70.tar.gz

# Option B: Build from source (CUDA 12.8 / 12.9, -Werror clean)
cmake -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA_ARCH=70-real -DVXD_WERROR=ON
cmake --build build-sm70 -j

# Verify (9/9 Host Tests & 22/22 GPU Kernel Checks)
./build-sm70/vxd-host-tests
./build-sm70/vxd kcheck --device 0
```

### 2. Download Pre-Quantized `VTQ` Models (Recommended) or Convert from HF

```bash
# Recommended: Download ready-to-run VTQ weights directly from HuggingFace
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw --local-dir ./vtq_models

# Or convert manually (always prefer VTQ on Volta sm_70):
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

### 3. Run / Vision CLI / Prefill Bench / OpenAI Server (`Tesla V100 16GB`)

```bash
# Pure Prefill (4K / 16K / 32K, Best-of-3 with optional thermal cooldown)
./vxd vx-prefill --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf --drafter none \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 --reps 3 --cooldown-temp 58 --device 0

# Multimodal Vision + DFlash-2 CLI Inference (--vision-mode auto|vram|hybrid|stream)
./vxd run --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf --vision-mode auto \
  --image photo.png --ctx 32768 --max-tokens 256 --temp 0.0 \
  --prompt "Describe this image concisely."

# OpenAI-Compatible Vision + Text HTTP/SSE Server + Web Playground (http://localhost:8080)
./vxd serve --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf --vision-mode auto \
  --host 0.0.0.0 --port 8080 --ctx 32768 --device 0
```
