# VoltaXceed-Dense (`vxd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/VoltaXceed-Dense/releases/tag/v0.1.4"><img src="https://img.shields.io/badge/release-v0.1.4-2563EB.svg" alt="Release v0.1.4" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Volta%20sm__70%20%7C%20Ampere%20sm__86-0D9488.svg" alt="CUDA sm_70 | sm_86" /></a>
  <a href="#multi-gpu-tp2--tp4-extreme-collectives--6-topology-benchmarks-v016"><img src="https://img.shields.io/badge/TP%3D4%20NVLink-4x%20V100%20%7C%20739%20Solo%20%C2%B7%201093%20C%3D16%20tok%2Fs-16A34A.svg" alt="4x V100 NVLink TP=4" /></a>
  <a href="#pre-quantized-vtq-models-on-huggingface"><img src="https://img.shields.io/badge/HuggingFace-VTQ%203.6%20%7C%204.1%20%7C%205.1%20bpw-F59E0B.svg" alt="HF VTQ" /></a>
  <a href="#multimodal-vision-auto-tier-vramram"><img src="https://img.shields.io/badge/Vision-50L%20Auto--Tier%20VLM-7C3AED.svg" alt="Vision" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Tests-14%2F14%20Host%20%7C%2040%2F40%201--GPU%20%C2%B7%2051%2F51%20TP%3D2%20kcheck-059669.svg" alt="Tests" /></a>
</p>

**VoltaXceed-Dense (`vxd`)** is a native C++20/CUDA inference and continuous-batching serving engine for **1× / 2× / 4× NVIDIA Tesla V100 (`sm_70`, 16 GB / 32 GB)** across **NVLink, PCIe P2P (`PIX`), and non-P2P PCIe (`NODE`/Host)** topologies (`TP=1/2/4`).

- **30B–70B Dense LLM & VLM Stack**: Runs **30B–70B-class Dense LLMs/VLMs** (including **Llama-3.3-70B `VTQ_T4` `33.89 GiB` 100% Full-VRAM on `4× V100-16GB`**), **`DFlash` / `Companion` Speculative Decoding**, **50-layer Vision**, **Paged KV Prefix Sharing**, and **4-bit FWHT KV**.
- **Volta-Native Quantization**: Powered by **Native Volta `VTQ 1.0` Quadpair (`3.125 / 3.625 / 4.125 / 5.125 bpw`)** and **`FITQ-128`**.

**Jump to:** [Pre-Quantized VTQ Models](#pre-quantized-vtq-models-on-huggingface) · [Quick Start](#quick-start) · [Commercial Serving Engine](#commercial-serving-continuous-batching--inference-features) · [TP=2/4 6-Topology Benchmarks (`v0.1.6`)](#multi-gpu-tp2--tp4-extreme-collectives--6-topology-benchmarks-v016) · [Multi-Model Dense Benchmarks (`v0.1.5`)](#multi-model-dense-optimization--real-silicon-benchmarks-v015) · [2× V100 NVLink Benchmarks](#verified-cooled-2-v100-16gb-nvlink-tp2-benchmarks) · [1× V100 Benchmarks](#verified-cooled-single-v100-16gb-benchmarks) · [VRAM Ledger](#single-v100-16gb-full-vram-ledger) · [Multimodal Vision](#multimodal-vision-auto-tier-vramram)

> [!IMPORTANT]
> **Always Use Native `VTQ` on Volta (`sm_70`)**
>
> - Standard `Q4_K` (`16.36 GiB`) overflows a 16 GB V100 before KV cache, while generic `FITQ-128` adds trellis unpacking overhead on `sm_70`.
>
> - **Native `VTQ 1.0` Quadpair** maps directly to V100 FP16 Tensor Cores (`m8n8k4`).
>
> - Versus `FITQ-128`: **+0.8 to +1.5 dB SQNR**, **+27% to +55% faster Prefill**, and **+25% to +35% faster Decode**.

<p align="center">
  <img src="docs/v0.1.1_v100_benchmark.png" alt="VoltaXceed-Dense Single Tesla V100-16GB Benchmark" width="760" />
</p>

---

## Pre-Quantized `VTQ` Models on HuggingFace

Each repository bundles the `Muse-Glimmer-1.5-30B` **`VTQ`** main GGUF alongside its speculative drafter and Vision encoder:

- **Official 5-layer `DFlash-2 VTQ_T4` drafter** (`1.39 GiB`)
- **50-layer Vision `mmproj`** (`VTQ_T5 1.15 GiB` & `VTQ_T4 954 MiB`)

| Precision | HuggingFace Repository | Main Size | Mean SQNR | Recommended Setup |
| :--- | :--- | ---: | ---: | :--- |
| **`All-VTQ_T4` (`4.125 bpw`)** ⭐ | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) | **`13.39 GiB`** | **`22.33 dB`** | **V100 16GB Sweet Spot** — `14.87 / 15.21 GiB` (`30B + DF2 + 32K KV`, `0%` offload, **`362.9 tok/s`**) |
| **`All-VTQ_T3P5` (`3.625 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) | **`11.77 GiB`** | **`18.93 dB`** | **V100 16GB Full-VRAM + Vision** — `30B + DF2 + 50L Vision VTQ_T5` (`651 MiB` free, **`146.9 tok/s`** VLM) |
| **`All-VTQ_T5` (`5.125 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw) | **`16.64 GiB`** | **`28.37 dB`** | **2× V100-16GB NVLink** (`11.1 GiB/GPU`, `0%` offload, `349.0 tok/s`) & V100 32GB — Near-FP16 fidelity |
| **Uncensored Bundle (`T3P5` / `T4` / `T5`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ) | **`11.77` / `13.39` / `16.64 GiB`** | **`18.93` / `22.31` / `28.37 dB`** | **Abliterated Unified Repo** — `1× V100`: **`288.1`** · `2× NVLink TP=2`: **`478.2` (`T4`) / `382.1` (`T5`)** `tok/s` lossless |

- **Uncensored Unified Bundle**: Includes `+ DFlash-2`, `50L Vision mmproj`, and `SHA256SUMS.txt` across `T3P5`, `T4`, and `T5`.

### Multi-Model Dense `VTQ` Suite (Official Original & Uncensored)

- **Bundled Drafters & Checksums**: All repositories include `VTQ_T4` `DFlash` / `Companion` speculative drafters and `SHA256SUMS.txt`.
- **Llama-3.3-70B Constant-RMS Norm Absorption** (`tools/vtq128/convert_hf_dense_vtq.py`):
  - Pre-quantization mathematical equivalence (within FP32 rounding) folding `37.48×` pre-norm outliers into weights.
  - Restores Layer 0 SQNR by **`+36.8 dB`** across Layer 0–5 outliers.

| Model Family | Variant | HuggingFace Repository | Main Sizes & Bundled Drafter | V100 Fit & Pure AR (`v0.1.5`) | Verified Lossless `v0.1.5` (`sparkDash` EN / KO) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gemma 4 12B** | Official Original | [`karwin7664/VX-Gemma-4-12B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | `1× 16GB Full-VRAM` · AR **`75.93`** · 32K PF **`1,858`** (`3.30×`) | `T=0.0` EN Struct **`507.94`** (`11.24`), KO Code **`419.38`** (`9.10`) · `T=0.7` KO Struct **`407.36`**, `C=16` **`793.01 tok/s`** |
| **Gemma 4 12B** | Uncensored (Heretic) | [`karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | `1× 16GB Full-VRAM` · AR `73.18` *(v0.1.4)* | EN Struct **`436.39`** (`10.20`) · Code **`326.27`** (`7.73`) · KO Struct **`490.60`** · JSON **`331.85 tok/s`** |
| **Gemma 4 31B** | Official Original | [`karwin7664/VX-Gemma-4-31B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) | Mixed `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | `1× 16GB` (`T3P5`) · AR **`33.10`** · 32K PF **`680`** (`3.75×`) | `T=0.0` EN Struct **`253.68`** (`13.64`), KO Code **`175.33`** (`9.55`) · `T=0.7` KO Code **`159.84 tok/s`** (`2× 16GB` AR **`51.31`**) |
| **Gemma 4 31B** | Uncensored (Heretic) | [`karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) | Mixed `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | `1× 16GB Full-VRAM` · AR `30.52` *(v0.1.4)* | EN Struct **`235.60`** (`13.42`) · Code **`149.99`** (`8.79`) · KO Struct **`247.69`** · Code **`166.87 tok/s`** |
| **Qwen3-32B** | Official Original | [`karwin7664/VX-Qwen3-32B-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | `1× 16GB` (`T3`, AR **`34.74`**) · `32GB` (`T4`) · `2× 16GB` (AR **`52.88`**) | `16GB` EN Struct **`207.73`** (`11.24`), EN Code **`156.24`**, KO Code **`157.05`** · `32GB` **`226.88`** · `2× 16GB` EN Code **`172.90 tok/s`** |
| **Qwen3-32B** | Uncensored (Abliterated) | [`karwin7664/VX-Qwen3-32B-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | `1× 16GB Full-VRAM` (`VTQ_T3`) · AR `33.88` *(v0.1.4)* | EN Code **`184.41`** (`9.44`) · Struct **`172.92`** (`8.79`) · KO Code **`147.08 tok/s`** |
| **Llama-3.3-70B** | Official Original | [`karwin7664/VX-Llama-3.3-70B-Instruct-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | `1× 32GB` (AR **`15.30`**) · `2× 16GB TP=2` Full-VRAM (AR **`26.10`**) | `32GB` `T=0.0` EN Struct **`84.19`** (`10.05`), KO Schema **`65.21`**, `T=0.7` **`78.75`** · `2× 16GB` KO Struct **`84.75`**, `T=0.7` Prose **`44.67 tok/s`** |
| **Llama-3.3-70B** | Uncensored (Abliterated) | [`karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | `1× 32GB Full-VRAM` (`0%` spill) · AR `15.41` *(v0.1.4)* | EN Struct **`63.36`** (`6.89`) · Code **`49.44`** (`5.61`) · JSON **`61.23`** · KO JSON **`60.84 tok/s`** |

- **Benchmark Protocol**: Verified using `sparkDash` EN / KO (Best-of-3, 100% lossless `--no-relax`); parenthesized values are `E[τ]`. Full 10-domain `T=0.0`/`T=0.7`, Pure Prefill (`4K/16K/32K`), and `2× V100-16GB TP=2` results are listed in [Multi-Model Dense Benchmarks (`v0.1.5`)](#multi-model-dense-optimization--real-silicon-benchmarks-v015).

---

## Quick Start

### 1. Download Prebuilt Release (`v0.1.4` Linux `sm_70`) or Build from Source

```bash
# Option A: Prebuilt Linux x86_64 Volta sm_70 binaries (CUDA 12.x)
curl -LO \
  https://github.com/wjsghk7664/VoltaXceed-Dense/releases/download/v0.1.4/voltaxceed-dense-v0.1.4-linux-x86_64-sm70.tar.gz
tar -xzf voltaxceed-dense-v0.1.4-linux-x86_64-sm70.tar.gz
export VXD=./vxd

# Option B: Build from source (CUDA 12.8 / 12.9, -Werror clean)
cmake -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA_ARCH=70-real -DVXD_WERROR=ON
cmake --build build-sm70 -j
export VXD=./build-sm70/vxd

# Verify: 14/14 CUDA Host Tests & 0-failure GPU Kernel Checks across 1-GPU, TP=2, and TP=4 topologies
./build-sm70/vxd-host-tests
"$VXD" kcheck --device 0                         # Single GPU (40/40)
"$VXD" kcheck --devices 0,1                      # Dual-GPU TP=2 (NVLink / PCIe P2P / Host)
"$VXD" kcheck --devices 0,1,2,3                  # Quad-GPU TP=4 (--tp-link auto|p2p|pcie|host)
```

### 2. Download `VTQ` Weights (or Convert from HF)

```bash
# Recommended 4.125 bpw (V100 16GB Sweet Spot: Text + DFlash-2 + Vision mmproj)
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw --local-dir ./vtq_models

# Or 3.625 bpw (16GB Full-VRAM + 50L Vision) / 5.125 bpw (32GB Near-Lossless):
# hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw --local-dir ./vtq_3.6bpw
# hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw --local-dir ./vtq_5.1bpw
```

<details>
<summary><b>Manual HuggingFace &rarr; VTQ Conversion Commands</b></summary>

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

### 3. Run CLI, Vision, Pure Prefill, or OpenAI Server

```bash
# 1. Pure Prefill benchmark (4K / 16K / 32K, Best-of-3 with optional thermal cooldown)
"$VXD" vx-prefill \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf --drafter none \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --cooldown-temp 58 --device 0

# 2. Multimodal Vision + DFlash-2 CLI inference (--vision-mode auto|vram|hybrid|stream)
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf --vision-mode auto \
  --image photo.png --ctx 32768 --max-tokens 256 --temp 0.0 \
  --prompt "Describe this image concisely."

# 3. 2-GPU / 4-GPU Tensor Parallelism (TP=2 / TP=4) + Sharded DFlash-2 (--tp-link auto|p2p|pcie|host)
#    Automatically engages Zero-Fence NVLink LL16 + RS-AG, PCIe P2P CTA-TORQ + 2-Step Bulk RS-AG, or Non-P2P Host-TORQ!
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 32768 --max-tokens 256 --temp 0.0 --devices 0,1,2,3 \
  --prompt "Write a fast binary search in Python with unit tests."

# 4. Interactive multi-turn terminal REPL
#    Live streaming + automatic KV prefix reuse + /help /reset /system /image /stats
"$VXD" chat \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 32768 --devices 0,1

# 5. Multi-request continuous batching: Batched DFlash-2 (C=2..16) or Single-Pass M=32 Q4-FWHT (C=32)
#    --devices auto probes GPUs, ranks NVLink > PCIe P2P > Host, skips busy GPUs, and sizes slots!
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --devices auto --ctx 4096 --max-tokens 256 --kv-q8 --concurrency 8 \
  --prompt "Write a fast binary search in Python with unit tests."

# 6. Production OpenAI-compatible HTTP/1.1 Keep-Alive + SSE server + Web Playground
#    URL: http://localhost:8080 · Auto-planner: --devices auto, --max-slots auto|1..32, --dflash-slots auto|off|1..16
#    Flags: --chunked-prefill 512, --kv-q8|--kv-q4, repeatable --lora <adapter.gguf>[:scale], --allow-remote-images
#    Routes: /v1/chat/completions, /v1/completions, /v1/embeddings, /tokenize, /detokenize, /slots, /metrics
"$VXD" serve \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf \
  --vision-mode auto --host 0.0.0.0 --port 8080 --ctx 32768 \
  --devices auto --max-slots auto --dflash-slots auto --chunked-prefill 512
```

---

## Commercial Serving, Continuous Batching & Inference Features

- **Monotonic Continuous Batching (`C = 1..32`) — Single-Pass `M=32` Volta `VTQ-QP` + Multi-Slot Batched `DFlash-2`**:
  - **Single-Pass `M = 17..32` Register-Reuse Tensor Core Kernel (`k_vtq_qp_tc_m32_sm70`)**:
    - Decodes each VTQ weight tile once into FP16x2 registers and reuses it across 4 token octets (`32` tokens).
    - Runs with **`STACK: 0`, `REG <= 128`, `2 CTAs/SM`** (`33.5 KiB` SMEM) — breaking the `C=32` plateau from `700 → 961.90 tok/s` (**`+37.4%`**, `33.4 ms/step`).
  - **Multi-Slot Batched `DFlash-2` + Per-Slot `SuffixTree` (`C = 2..16`)**:
    - Batches `B` active slots into one `M <= 32` CUDA-Graphed `propose_batch` + `evaluate_batch_spec` + lossless `verify_batch_spec_chain` wave (`T=0.0` & `T=0.7` SpecInfer).
    - Eliminates the low-concurrency dip (`C=4 code`: `228 → 545.30 tok/s`, **`+2.39×`**) for strictly monotonic **`C=1 → 2 → 4 → 8 → 16 → 32`** scaling across every workload.
    - Tracks contiguous `slot_df_valid_len` and prefers DFlash-synced donors (`<0.1 ms` D2D KV copy) across mixed traffic.
    - Keeps 100% of active `vxd serve` slots accelerated (`C=4` SSE: `213 → 433.60 tok/s`, **`+2.03×`**).
- **GPU Topology & VRAM-Capacity Auto-Planner (`--devices auto`, `--dflash-slots auto|off|1..16`)**:
  - Probes all visible GPUs and pairwise interconnects (**`NVLink P2P > PCIe P2P > Host-LL8`**), skipping busy GPUs (`<2.5 GiB` free).
  - Selects the optimal 1-GPU vs `TP=2` pair for the model's exact weight footprint.
  - Symmetrically budgets `max_slots`, `dflash_slots`, `batch_spec_m_cap` (`32` on Volta/Ampere NVLink/1-GPU, `16` on Host-LL8), and draft depth `K` (live in `/health` & `/metrics`).
- **Dynamic Paged KV Cache (`page_size = 16`) + Zero-Copy Prefix-Block Sharing**:
  - Hash-chained, ref-counted physical KV blocks (`PagedKvPool`) with automatic Copy-on-Write and GPU D2D SWA donor copy on 1-GPU and `TP=2`.
  - Cuts live `2.5K`-token shared system-prompt TTFT by **`5.22×`** (`1,080.1 ms → 207.1 ms`).
- **Chunked Prefill Interleaving (`--chunked-prefill 512`) + Instant Disconnect Cancellation**:
  - Interleaves 512-token prefill chunks with active `decode_batch` steps so long prompts never stall streaming users.
  - Delivers **`5.92×` tail-latency reduction** (`p50 ITL = 14.98 ms`, `max ITL = 267.3 ms` during a `2,801`-tok / `1,583 ms` heavy prefill).
  - `poll()`/`WSAPoll()` immediately frees aborted client slots (`<0.6 s`).
- **4-bit Rademacher-FWHT Mid-Riser KV Cache (`--kv-q4`)**:
  - Involutory blockwise Rademacher-FWHT (`R = H_128 diag(s)`) + 16-level symmetric mid-riser nibbles (`2u - 15`) + RMS-optimal clipping (`2.55×RMS`).
  - Saves **`-49%` KV VRAM vs `INT8`** (`-74%` vs `FP16`), fitting a **`131,072`-token 32-slot KV pool in `620.5 MiB/GPU`** (`2.64 GiB` saved vs FP16).
  - Matches lossless `DFlash-2` code quality (**`328.55 tok/s`, `E[τ]=8.50`**).
- **Full OpenAI Standard API, HTTP/1.1 Keep-Alive & Production Ops Endpoints**:
  - Persistent **HTTP/1.1 Keep-Alive** (up to 128 reqs/conn, 30 s idle timeout), **`n > 1`** (`1..16`), and batch string/token-ID arrays on `/v1/completions`.
  - **`logprobs` / `top_logprobs`** (`0..20` Chat with UTF-8 `bytes`, `0..5` Completions) and **constrained strict tool arguments + simultaneous `tools` & `response_format`**.
  - Full ops & embedding routes: **`POST /v1/embeddings`** (`mean`/`last` pooling, L2 norm, `float`/`base64`), **`POST /tokenize`**, **`POST /detokenize`**, **`GET /slots`**, and Prometheus **`GET /metrics`**.
- **Gemma-4 Small PLE (`E2B`/`E4B`), Runtime GGUF LoRA (`--lora`), SSRF-Safe Remote Vision & `vxd chat` REPL**:
  - Full **Per-Layer Embeddings (`ple_dim`)** binding + 1-GPU/`TP=2` execution.
  - Repeatable **`--lora <path.gguf>[:scale]`** across all 7 projections (`wq/wk/wv/wgate/wo/gate/up/down`).
  - Opt-in **`--allow-remote-images`** with strict DNS/IP SSRF blocking (loopback, private, link-local, IMDS, ULA, IPv4-mapped).
  - Interactive **`vxd chat`** terminal REPL with automatic multi-turn KV prefix reuse (`93.6%` Turn-2 hit).

<details>
<summary><b><code>v0.1.3</code> 2-GPU NVLink TP=2 &amp; Sharded DFlash-2 Highlights</b></summary>

- **2-GPU NVLink Tensor Parallelism (`TP=2`, `--devices 0,1`, `--tp-link auto|p2p|host`)**:
  - Zero-fence NVLink/P2P engine (`Tp2Impl`) with shared spin-wakeup `DualRankExecutor` and automatic `Host-LL8` fallback on non-P2P links.
  - **100% Full-VRAM `All-VTQ_T5`** (`16.64 GiB`, `28.37 dB`) on `2× V100-16GB` (`11.1 GiB/GPU`, `>4.8 GiB` free per GPU).
  - **Double-Buffered Row-Scaled FP16 Prefill + 3-Way Overlap**: Overlaps `comm_stream` P2P transfers with fused `AddPeer + PostNorm + Res + Tap + NextNorm + FWHT`.
  - Pairs with `unpack_stream` strip-0 prefetch for **`2,683.4 / 2,516.7 / 2,346.8 tok/s`** at `4K / 16K / 32K` (**`2.01×` super-linear scaling** at `32K` vs `1× V100`).
- **2-GPU NVLink Sharded `DFlash-2` Drafter + Shared Sharded LM Head**:
  - Shards `w_fc`, all 5 `DFlash-2` layers, KV caches, and zero-fence NVLink Top-K + LSE merge inside **synchronized Dual-GPU CUDA Graphs**.
  - Directly shares the target's sharded `d_output_head` (`[101024, 101024]`), cutting draft latency by **`-37% to -43%`** (`6.33 ms → 3.62–3.97 ms/round`).
  - Eliminates the duplicate Rank 0 full head (**`-1.0 GiB` VRAM** on GPU 0; symmetric `9,780 / 9,668 MiB` usage).
- **Multi-CTA `LL16-F16` + Balanced `VTQ-QP` Split-K (`SK=2`) + Lossless AVX2 `T=0.7` Verify**:
  - Volta native 10-bit `FP16x2` (`±65504` clamp) Multi-CTA fused AllReduce with deterministic self-resetting `Tp2RowBar` (`r0r1_mm=0` bit-exact, 0 `cudaMemset`, CUDA Graph safe).
  - Adds `VoltaSplitKScratch::kMaxRows = 20480` and balanced `(s * nb) / S` Split-K (`SK=2` default).
  - Lossless AVX2 FMA Cephes `expf` read-only `(max, Z)` reduction + lazy materialization in `verify_specinfer_tree_sample`.
  - Accelerates `T=0.7` `DFlash-2` by up to **`+40.2%`** (`325.63 → 456.65 tok/s` EN `structured`, `287.99 → 401.81 tok/s` KO `structured`).
- **Dense Architecture Support & Multi-GPU Converters**:
  - Adds Llama-3 smoothstep RoPE scaling (`rope.scaling.type="llama3"`) and Qwen 2.5/3 & Llama-3 chat templates.
  - Planner presets: `gemma4-12b`, `gemma4-31b`, `qwen3-32b`, `llama3-70b`, and `muse-glimmer-30b`.
  - Multi-GPU standard-attention `VTQ`/`FITQ` converter (`tools/vtq128/convert_hf_dense_vtq.py`) and native `sparkDash` `"items"[0]` JSON loading.
  - Auto-cuBLAS discovery (`VXD_CUDATOOLKIT_LIBDIR` + `BUILD_RPATH`).
  - Expanded test suites to **`vxd-host-tests` 11/11 PASS** and **`vxd kcheck --devices 4,5` 45/45 PASS (`0 failures`)**.

</details>

<details>
<summary><b><code>v0.1.2</code> Server/Tool/Vision Hardening &amp; Multi-NUMA Highlights</b></summary>

- **Muse-Glimmer 1.5 Reasoning & ATEM OpenAI Tool Calling**:
  - `MuseStreamParser` (`to=self`/`to=user`/`to=commentary`/`to=<tool>`) across both `vxd serve` and `vxd run` (eliminating thought and header leaks).
  - Full ATEM `<atem:function_calls>` OpenAI tool calling (`tools`, `tool_choice`, `role: "tool"`, streaming & non-streaming `tool_calls`, `finish_reason: "tool_calls"`).
- **HTTP Server Hardening & Full OpenAI Spec**:
  - `--api-key` auth on all routes (incl. `/chat/completions`), `data:`-only HTTP images (`--allow-local-images` opt-in), `stbi_info_from_memory` PNG-bomb guard, and localhost-only CORS.
  - 30 s socket timeouts, max-64 concurrency with joined shutdown, `poll()` + IPv6 `getaddrinfo()`, `Expect: 100-continue`, and strict `Content-Length`/chunked TE.
  - Supports `HEAD /health`, `GET /v1/models/{id}`, `POST /v1/completions`, `include_usage`, and lossless `vxd serve` defaults (`0.0 / 0.0`).
  - Full OpenAI samplers (`top_p`, `top_k`, `min_p`, penalties, `logit_bias`) and upgraded Web Playground (API key, Stop button, `auto` reasoning effort).
- **Tokenizer, JSON Schema Grammar & SpecInfer**:
  - `O(L log L)` BPE, RFC 3629 UTF-8 `U+FFFD` `StreamDecoder` & `json_escape()`, and surrogate-pair decoding.
  - `JsonSchemaGrammar` (256B+ keys, `enum`/`const`/nullable/`$ref`/`anyOf`, recursion/cache caps), fixed `T > 0` grammar SpecInfer, and shared target-bucket EWMA persistence.
- **Multi-NUMA CPU Offload, WDDM/NVML Planner & Safety**:
  - Fixed `CpuFfnPool` stripe clamping when `num_threads < numa_nodes` (`vxd kcheck` **22/22 PASS**) and `FITQ_T2/T2P5/T3` AVX2 `kBiasInt <= 30` guard.
  - Removed duplicate WDDM `-1024 MiB` deduction, added NVML PCI Bus ID matching, `--vram-margin-mb`, and `mmproj` reservation.
  - Added strict OOB bounds checks, `ev_embd_raw_copied` sync, and Windows UTF-8 CLI argv.

</details>

<details>
<summary><b><code>v0.1.1</code> Kernel Optimization Highlights</b></summary>

- **Specialized `k_flash_tree_attention_d128`**: `4.7 KiB` SMEM (vs `18.5 KiB`), `o_acc[4]`, Volta SFU `__expf`, branchless SWA ring-wrap → **`1.53×–1.65×`** faster Decode/Tree FlashAttention.
- **104× Fused `PostNorm + Residual + NextRMSNorm + FWHT-128/2×64`**: Cuts `PostNorm+Res` from `0.94 ms` → **`0.015 ms/step`** across all 52 layers + FinalNorm.
- **Volta `sm_70` `SPLIT_K` (`2×SMs`) + Zero-Division SMEM-X `m16`**: Cuts verify step from `39.68 ms` → **`31.63 ms/step` (`-20.3%`)**.
- **Dual-Regime Overconfidence Tree Calibration**: Power-law `p^cal_exp` + Root/Step-1 wide-branch packing for prose while preserving long chains on high-hit domains (100% lossless).

</details>

---

## Multi-GPU TP=2 & TP=4 Extreme Collectives & 6-Topology Benchmarks (`v0.1.6`)

`v0.1.6` generalizes the entire tensor-parallel runtime (`DualRankExecutor`, `Tp2Impl`, `DFlashDrafter::Tp2Impl`, `DensePlanner`, `vxd serve`, `vxd kcheck`) to **`W ∈ {2, 4}`** across **NVLink**, **PCIe P2P (`PIX`)**, and **non-P2P PCIe (`NODE`/Host)** fabrics (`--devices d0,d1[,d2,d3]`, `--tp-link auto|p2p|pcie|host`):

- **Zero-Fence 128-bit NVLink `LL16` + Packet-Pipelined 2-Phase `RS-AG LL16` (`W ∈ {2, 4}`)**:
  - Uses aligned 16-byte volatile writes/reads (`st/ld.volatile.global.v4.u32`, `6× FP16 + seq` or `3× FP32 + seq`) with **zero `MEMBAR.SYS` and zero flag RTT**, fused end-to-end with `PostNorm + Residual + LayerScalar + BF16 Tap + NextRMSNorm + FWHT` and packet-pipelined 2-phase Reduce-Scatter → AllGather (`0` CTA barriers between phases).
  - Drives **Muse-Glimmer-30B `NVLink 4-GPU`** to **`739.30 tok/s`** (`T=0.0`, `E[τ]=12.14`, **`+48.7%`** over fenced TORQ), **`96.06 tok/s`** Pure AR, **`4,576.3 tok/s`** `4K` Prefill, and **`1,093.00 tok/s`** at `C=16` (`DFlash-2` draft `124.2 → 58.9 ms`, `2.11×` faster).
- **CTA-Sharded 2-Phase `RS-AG CTA-TORQ` + 2-Step Bulk `RS-AG` Prefill (`PCIe 4-GPU PIX`)**:
  - Replaces `3×` All-to-All PCIe switch congestion with 2-phase CTA-sharded Reduce-Scatter/AllGather (`owner = cta_id & 3`, cutting PCIe wire volume by `2.0×`) in both target decode and sharded `DFlash-2`, plus 2-step pipelined Bulk `RS-AG` for `TP=4` prefill (**`+79.7%`** on `PCIe 4-GPU PIX`, `544 → 978.5 tok/s`).
  - Lifts **`PCIe 4-GPU PIX`** `structured_c1` from initial `215.72 → 427.44 tok/s` (**`+98.1%`**) and `Llama-3.3-70B` PCIe 4-GPU Pure AR to **`40.34 tok/s`** (**94.7%** of `NVLink 4-GPU` `42.61 tok/s`!).
- **Zero-CPU Cross-DMA & AVX2-F16C `HostBulkReducePool` (`Non-P2P PCIe NODE / Host`)**:
  - Eliminates CPU host-staging bottlenecks on non-P2P dual-GPU PCIe `NODE` systems via direct cross-GPU pinned DMA (**`1,662.1 / 1,593.5 / 1,470.7 tok/s`** `4K/16K/32K` Prefill on `2× V100-16GB NODE` — matching `PCIe 2-GPU PIX` `1,661.2 tok/s`!) and multi-thread AVX2+F16C reduction for `4-GPU Host`.
- **Pipelined Token-Ring Full-Logits D2H (`world > 2`, `T > 0` & Grammar-Guided)**:
  - Eliminates 4-way simultaneous PCIe switch/root DMA arbitration thrashing (`13.6–17.3 ms` → `~1.1 ms` per round for `12.9–16.8 MB` FP32 vocab shards) while overlapping rank `r`'s `std::memcpy` with rank `r+1`'s D2H transfer (TP=2 stays parallel).
  - Accelerates `NVLink 4-GPU` `T=0.7` & `json_guided_c1` across every domain by **`+40.1% to +53.2%`** (`EN structured T=0.7`: `411.68 → 600.99 tok/s`, `EN json_guided T=0.0`: `235.58 → 339.90 tok/s`) and `PCIe 4-GPU PIX` by **`+18.5% to +29.9%`**.
- **Verified Across All 5 Hardware Topologies**: `vxd-host-tests` (`12/12` MSVC `/W4 /WX`, `12/12` Linux Host `-Werror`, `14/14` Linux CUDA `-Werror`) and `vxd kcheck` **0 failures** across `NVLink 4-GPU`, `NVLink 2-GPU`, `PCIe 4-GPU PIX`, `PCIe 2-GPU PIX`, `PCIe 4-GPU Host`, and `PCIe 2-GPU NODE`.

### 1. 6-Topology Scaling Matrix — `Muse-Glimmer-1.5-30B VTQ_T4` + `DFlash-2` (100% Full-VRAM, Best-of-3, Lossless `--no-relax`)

All measurements use **`sparkDash` EN + `sparkDash-KO`**, `256`-token decode (`reps=3`, excl. warmup, `--no-relax`), Pure Prefill via `vxd vx-prefill`, and **`Tesla V100-SXM2-16GB` (`300 W` TDP)**.

| Topology · Link Protocol | Pure Prefill (`4K / 16K / 32K`) | Pure AR (`EN / KO`) | `DFlash-2` `T=0.0` EN (`Struct / Code / Prose / JSON / Guided`) | `DFlash-2` `T=0.7` EN (`Struct / Code / Prose / JSON / Guided`) | `DFlash-2` `T=0.0` KO (`Struct / Code / Prose / JSON / Guided`) | `C=16` Batched `DFlash-2` (`Struct / Code`) |
| :--- | ---: | :---: | :--- | :--- | :--- | ---: |
| **`1× V100-16GB`** *(Baseline)* | `1,462.8 / 1,327.7 / 1,168.2` | `39.70` | `362.92 / 260.21 / 96.94 / 156.39 / 149.36` | — | `359.35 / 247.76 / 63.53 / 182.70 / 179.79` | — |
| **`PCIe 2-GPU NODE`** *(Non-P2P `Host-TORQ`)* | `1,662.1 / 1,593.5 / 1,470.7` | `59.75 / 56.61` | `352.20` (`12.14`) / `214.69` (`6.89`) / `125.03` (`3.75`) / `230.03` (`7.73`) / `186.73` (`6.71`) | `351.82` (`15.00`) / `184.15` (`6.71`) / `103.89` (`3.36`) / `183.21` (`7.08`) / `217.49` (`9.81`) | `300.68` (`10.20`) / `201.16` (`6.71`) / `81.86` (`2.43`) / `185.00` (`5.93`) / `215.08` (`8.50`) | `526.84 / 486.40 tok/s` |
| **`PCIe 2-GPU PIX`** *(`PCIe-P2P-TORQ-F16`)* | `1,661.2 / 1,589.2 / 1,518.3` | `60.71 / 60.18` | `383.50` (`12.14`) / `259.95` (`7.97`) / `138.94` (`3.81`) / `259.98` (`7.97`) / `199.52` (`6.71`) | `383.54` (`15.00`) / `206.70` (`6.89`) / `118.22` (`3.49`) / `210.21` (`7.73`) / `238.03` (`9.81`) | `337.31` (`10.20`) / `217.39` (`6.38`) / `89.37` (`2.38`) / `209.02` (`5.93`) / `233.98` (`8.23`) | `620.89 / 569.52 tok/s` |
| **`NVLink 2-GPU`** *(`NVLink-LL16-F16`)* | `2,690.2 / 2,506.7 / 2,331.5` | `63.28 / 62.74` | `456.54` (`12.14`) / `288.75` (`7.50`) / `162.11` (`4.25`) / `290.29` (`7.73`) / `243.19` (`7.29`) | `455.73` (`15.00`) / `257.85` (`7.50`) / `145.81` (`3.70`) / `242.90` (`7.29`) / `287.51` (`10.20`) | `480.87` (`12.75`) / `241.46` (`6.07`) / `105.87` (`2.41`) / `249.98` (`6.22`) / `278.22` (`8.23`) | `783.61 / 722.72 tok/s` |
| **`PCIe 4-GPU Host`** *(Non-P2P `Host-TORQ`)* | `247.4 / 247.2 / —` | `73.71` | `344.00` (`12.14`) / `218.15` (`6.89`) / `127.86` (`3.81`) / `230.45` (`7.73`) / `159.17` (`6.38`) | — | — | — |
| **`PCIe 4-GPU PIX`** *(`PCIe-P2P-TORQ-F16` + `RS-AG`)* | `978.5 / 965.8 / 953.2` | `78.85 / 78.13` | `427.44` (`12.14`) / `269.85` (`7.97`) / `150.18` (`3.75`) / `264.20` (`7.73`) / **`222.84`** (`7.08`) | **`392.59`** (`15.00`) / **`251.65`** (`9.11`) / **`131.69`** (`3.49`) / **`221.04`** (`7.50`) / **`257.81`** (`10.20`) | `377.75` (`10.20`) / `231.60` (`6.22`) / `108.20` (`2.55`) / `229.21` (`5.93`) / **`245.47`** (`7.97`) | **`648.38 / 600.81 tok/s`** |
| **`NVLink 4-GPU`** *(`NVLink-LL16-F16` + `RS-AG`)* | **`4,576.3 / 4,294.5 / 3,607.7`** | **`96.06 / 95.06`** | **`739.30`** (`12.14`) / **`424.98`** (`7.29`) / **`220.95`** (`4.05`) / **`419.34`** (`7.50`) / **`339.90`** (`7.29`) | **`600.99`** (`15.00`) / **`298.59`** (`5.80`) / **`191.27`** (`3.45`) / **`335.80`** (`7.29`) / **`361.23`** (`9.44`) | **`665.08`** (`11.09`) / **`366.13`** (`6.54`) / **`159.21`** (`2.87`) / **`392.77`** (`7.50`) / **`352.49`** (`7.73`) | **`1,093.00 / 970.31 tok/s`** |

- **`NVLink 4-GPU` KO `T=0.7` (`Muse-30B + DFlash-2`, lossless)**: Struct **`533.70`** (`11.09`), Code **`410.43`** (`8.50`), Prose **`136.67`** (`2.36`), Free JSON **`357.48`** (`7.29`), Guided JSON **`413.73 tok/s`** (`11.09`).
- **`PCIe 4-GPU PIX` KO `T=0.7` (`Muse-30B + DFlash-2`, lossless)**: Struct **`335.21`** (`11.09`), Code **`247.41`** (`8.23`), Prose **`93.38`** (`2.58`), Free JSON **`218.40`** (`7.08`), Guided JSON **`276.72 tok/s`** (`11.09`).
- *Note*: `NVLink 4-GPU` (`1× V100` vs `4× V100`) delivers **`3.13×`** Pure Prefill (`4K`), **`3.09×`** at `32K`, **`2.42×`** Pure AR, and **`2.04×`** Solo `DFlash-2` (`362.92 → 739.30 tok/s`).

### 2. Multi-Model TP=4 / TP=2 Full-VRAM Matrix — `Llama-3.3-70B`, `Qwen3-32B`, `Gemma-4-31B` (`VTQ_T4`, Best-of-3, Lossless `--no-relax`)

On `4× V100-16GB`, **`Llama-3.3-70B-Instruct VTQ_T4` (`33.89 GiB`) + `Llama-3.2-1B` Companion + `16K–36K` `INT8` KV** fits **100% in VRAM (`10.8–12.3 GiB/GPU`, `0%` CPU offload)** — reaching **`224.14 tok/s`** (`T=0.0`) / **`188.84 tok/s`** (`T=0.7`) lossless Solo and **`457.98 tok/s`** at `C=16` (`131K` Paged KV pool)!

| Model (`VTQ_T4`) · Topology · Drafter | Pure Prefill (`4K / 16K / 32K`) | Pure AR (`EN / KO`) | Temp | EN `structured` | EN `code` | EN `prose` | EN `json` *(Free)* | EN `json_guided` *(Schema)* | KO `structured` | KO `code` | KO `prose` | KO `json` *(Free)* | KO `json_guided` *(Schema)* |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Llama-3.3-70B `VTQ_T4`**<br>`NVLink 4-GPU` · `1B Companion` | **`1,850.9 / 1,311.9 / 897.7`** | **`42.61 / 41.16`** | `T=0.0`<br>`T=0.7` | **`224.14`** (`12.75`)<br>**`188.84`** (`12.14`) | **`158.89`** (`9.44`)<br>**`136.68`** (`8.79`) | **`111.08`** (`4.90`)<br>**`98.63`** (`4.64`) | **`164.53`** (`8.79`)<br>**`146.37`** (`9.44`) | **`142.79`** (`8.79`)<br>**`131.40`** (`8.79`) | **`154.62`** (`5.57`)<br>**`134.47`** (`5.57`) | **`173.61`** (`10.30`)<br>**`156.59`** (`10.84`) | **`74.65`** (`2.87`)<br>**`66.79`** (`2.71`) | **`167.96`** (`9.44`)<br>**`134.22`** (`8.50`) | **`166.93`** (`11.09`)<br>**`133.29`** (`9.81`) |
| **Llama-3.3-70B `VTQ_T4`**<br>`PCIe 4-GPU PIX` · `1B Companion` | `484.4 / 458.1 / 427.2` | `40.34 / 40.35` | `T=0.0`<br>`T=0.7` | **`164.74`** (`12.14`)<br>**`145.58`** (`12.14`) | **`119.55`** (`8.50`)<br>**`110.47`** (`9.11`) | **`87.91`** (`4.81`)<br>**`80.04`** (`4.64`) | **`116.11`** (`7.50`)<br>**`114.10`** (`8.23`) | **`108.23`** (`7.97`)<br>**`110.75`** (`9.11`) | **`111.50`** (`4.88`)<br>**`109.76`** (`5.57`) | **`128.17`** (`9.81`)<br>**`109.39`** (`7.72`) | **`62.82`** (`3.11`)<br>**`56.79`** (`3.00`) | **`122.99`** (`9.11`)<br>**`112.50`** (`8.79`) | **`117.93`** (`9.44`)<br>**`107.31`** (`9.11`) |
| **Qwen3-32B `VTQ_T4`**<br>`NVLink 4-GPU` · `DFlash` | **`3,684.8 / 2,130.4 / 1,445.0`** | **`89.74 / 85.03`** | `T=0.0`<br>`T=0.7` | **`604.58`** (`10.62`)<br>**`495.26`** (`11.09`) | **`482.24`** (`8.50`)<br>**`380.77`** (`8.34`) | **`243.93`** (`3.75`)<br>**`181.28`** (`3.04`) | **`352.66`** (`6.22`)<br>**`328.41`** (`6.89`) | **`274.44`** (`5.54`)<br>**`242.07`** (`5.20`) | **`532.56`** (`9.44`)<br>**`514.31`** (`11.59`) | **`476.52`** (`8.50`)<br>**`319.26`** (`6.89`) | **`177.01`** (`3.11`)<br>**`136.77`** (`2.32`) | **`374.62`** (`6.71`)<br>**`308.78`** (`6.71`) | **`285.71`** (`6.07`)<br>**`324.21`** (`7.97`) |
| **Qwen3-32B `VTQ_T4`**<br>`NVLink 2-GPU` · `DFlash` | `2,062.8 / 1,513.9 / 1,119.2` | `57.67 / 56.83` | `T=0.0`<br>`T=0.7` | `373.17` (`10.62`)<br>`330.24` (`10.62`) | `233.34` (`6.38`)<br>`219.02` (`7.08`) | `152.78` (`3.64`)<br>`116.06` (`3.00`) | `212.72` (`5.93`)<br>`223.29` (`7.08`) | `180.33` (`5.10`)<br>`161.96` (`5.00`) | — | — | — | — | — |
| **Qwen3-32B `VTQ_T4`**<br>`PCIe 4-GPU PIX` · `DFlash` | `969.6 / 889.2 / —` | `75.42 / 73.97` | `T=0.0`<br>`T=0.7` | `352.38` (`10.62`)<br>`297.28` (`10.20`) | `267.62` (`7.73`)<br>`213.00` (`7.08`) | `157.31` (`3.59`)<br>`118.89` (`2.97`) | `203.59` (`5.67`)<br>`182.51` (`6.07`) | `194.17` (`5.00`)<br>`149.67` (`4.64`) | — | — | — | — | — |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`NVLink 4-GPU` · `DFlash` | **`3,715.5 / 2,925.6 / 2,105.9`** | **`84.21 / 82.67`** | `T=0.0`<br>`T=0.7` | **`650.13`** (`12.75`)<br>**`497.93`** (`13.42`) | **`365.87`** (`7.29`)<br>**`316.66`** (`8.50`) | **`213.06`** (`3.54`)<br>**`159.62`** (`3.15`) | **`330.09`** (`6.38`)<br>**`256.40`** (`6.38`) | **`312.61`** (`7.29`)<br>**`232.19`** (`6.54`) | **`719.40`** (`14.17`)<br>**`507.29`** (`14.17`) | **`486.73`** (`9.44`)<br>**`383.43`** (`10.20`) | **`132.58`** (`2.30`)<br>**`106.43`** (`1.99`) | **`347.50`** (`6.71`)<br>**`251.27`** (`6.38`) | **`301.19`** (`6.54`)<br>**`249.29`** (`7.50`) |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`NVLink 2-GPU` · `DFlash` | `2,149.7 / 1,756.4 / 1,426.4` | `55.99 / 55.29` | `T=0.0`<br>`T=0.7` | `425.78` (`12.75`)<br>`357.63` (`13.42`) | `229.31` (`6.71`)<br>`226.63` (`8.23`) | `142.38` (`3.49`)<br>`109.78` (`3.07`) | `208.20` (`5.93`)<br>`175.68` (`6.22`) | `219.45` (`6.89`)<br>`176.86` (`6.38`) | — | — | — | — | — |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`PCIe 4-GPU PIX` · `DFlash` | `982.5 / 930.7 / —` | `71.39 / 70.28` | `T=0.0`<br>`T=0.7` | `397.73` (`12.75`)<br>`332.48` (`13.42`) | `236.98` (`7.73`)<br>`210.01` (`8.23`) | `147.70` (`3.59`)<br>`106.51` (`3.00`) | `211.42` (`6.22`)<br>`169.45` (`6.38`) | `209.90` (`6.54`)<br>`167.53` (`6.38`) | — | — | — | — | — |

- **`Llama-3.3-70B VTQ_T4` `C=16` Continuous Batching (`131K` Paged `INT8` KV, `100%` Full-VRAM, `T=0.0`)**:
  - **`NVLink 4-GPU`**: `code_c16` **`457.98 tok/s`** (`28.62/user`, `ITL 35.07 ms`, **`10.75×`** Pure AR), `structured_c16` **`308.00 tok/s`** (`19.25/user`, `ITL 30.15 ms`).
  - **`PCIe 4-GPU PIX`**: `code_c16` **`309.06 tok/s`** (`19.32/user`, `ITL 51.97 ms`), `structured_c16` **`219.45 tok/s`** (`13.72/user`, `ITL 38.46 ms`).

---

## Multi-Model Dense Optimization & Real-Silicon Benchmarks (`v0.1.5`)

`v0.1.5` brings full Volta `sm_70` kernel, VRAM-arena, and speculative-decoding parity to **Gemma-4 (`12B-it` / `31B-it`)**, **Qwen3-32B**, and **Llama-3.3-70B** across `1× V100-SXM2-16GB (300 W)`, `1× V100-PCIE-32GB (250 W)`, and `2× V100-SXM2-16GB (TP=2, PCIe Host-LL8)`:

- **Zero-Spill Native Volta `m8n8k4` Large FlashPrefill (`HEAD_DIM=256/512`, `STACK: 0, LOCAL: 0`) + Unlocked Gemma-4 Packed `QKV` Prefill**:
  - Accelerates `32K` pure prefill by **`3.30×`** on Gemma-4 12B (`562.1 → 1,857.5 tok/s`) and **`3.75×`** on Gemma-4 31B (`181.2 → 679.9 tok/s`).
- **Zero-SMEM `k_qkv_prep_fast<128/256/512>` + Fast Register Tree/Batch Attention + Bit-Exact Fused `AttnOut → VTQ 2×64 FWHT` + Fast `VTQ_T3/T3P5` 3-bit Nibble Decoder**:
  - Unifies `k_eq_v`, `v_norm`, proportional RoPE, and Llama-3 smoothstep RoPE in registers and lifts `VTQ_T3/T3P5` pure AR decode by **`+5.2% to +8.9%`**.
- **Unified DFlash v1 GPU Top-16 Proposal (`STACK: 0`) + Marginal-Correlation Floor + Multi-Thread Zero-Write AVX2 `T=0.7` Batch Verify**:
  - Lifts lossless `T=0.7` DFlash throughput by **`+24% to +98.6%`** across Gemma-4 12B/31B and Qwen3-32B, and raises Gemma-4 12B `C=16 T=0.7` batched serving from `601.50 → 793.01 tok/s` (**`+31.8%`**).
- **Single-Slab Zero-VMM-Fragmentation `DeviceArena` / `Tp2DeviceArena` + Graceful `d_w_full_f16` Scratch + Companion Rank-0 VRAM Budgeting + Live `cudaMemGetInfo` Clamp**:
  - Reclaims **`524–650+ MiB`** of per-layer CUDA 2 MiB VMM rounding waste — eliminating 32K `--kv-q8` OOMs on Gemma-4 31B, Qwen3-32B, and Llama-3.3-70B, fixing Llama-70B+1B `8K --kv-q8` OOM, and fitting **Llama-3.3-70B `VTQ_T3` + `Llama-3.2-1B` Companion 100% Full-VRAM on `2× V100-16GB` (`15.8 / 14.8 GiB`)**.
- **Volta Tile-Aware Unbiased Ratio-of-EMAs Companion Spec (`K ∈ {5,6,7,10,12,14,15}`)**:
  - Eliminates Jensen downward bias and `M=9` 2-pass cliffs on `Llama-3.3-70B + 1B`, lifting lossless Companion decode by **`+51.7%` (`T=0.0`: `55.51 → 84.19 tok/s`)** and **`+68.5%` (`T=0.7`: `46.74 → 78.75 tok/s`)**.
- **Auto `TP=2` Interconnect Safety (`NativeAtomicSupported` + Cached 150 ms Bidirectional `LL16` Probe + Early-Exit Timeout Guard)**:
  - Prevents multi-SM PCIe `NODE` spin-wait deadlocks on non-NVLink dual-GPU hosts (`0 ms` automatic `Host-LL8` fallback) while preserving full `NVLink/P2P-LL16` on NVLink fabrics.

### 1. Cooled Pure Prefill (`vxd vx-prefill`, `32K` ctx, Best-of-3, `v0.1.4` vs `v0.1.5`)

| Model & Tier | Hardware & Topology | KV Cache | `v0.1.4` (`4K / 16K / 32K`) | **`v0.1.5` (`4K / 16K / 32K`)** | Gain / Fix |
| :--- | :--- | :---: | ---: | ---: | :--- |
| **Gemma-4 12B-it** (`VTQ_T4`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | `1,889.3 / 970.0 / 562.1` | **`2,916.2 / 2,323.0 / 1,857.5 tok/s`** | **`+54.4% / +139.5% / +230.5%` (`3.30×`)** |
| **Gemma-4 31B-it** (`VTQ_T3P5`) | `1× V100-SXM2-16GB` (`300 W`) | `Q4-FWHT` | `643.2 / 308.2 / 181.2` | **`1,034.8 / 838.1 / 679.9 tok/s`** | **`+60.9% / +171.9% / +275.2%` (`3.75×`)** |
| **Gemma-4 31B-it** (`VTQ_T3P5`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | *OOM* | **`959.8 / 788.2 / 644.6 tok/s`** | **32K Q8 OOM fixed + Full `HMMA.884`** |
| **Qwen3-32B** (`VTQ_T3`) | `1× V100-SXM2-16GB` (`300 W`) | `Q4-FWHT` | `982.5 / 695.7 / 497.9` | **`984.7 / 697.7 / 498.4 tok/s`** | **`-540 MiB` VRAM (`16,059 → 15,519 MiB`)** |
| **Qwen3-32B** (`VTQ_T3`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | *OOM* | **`764.2` (4K) / `585.0` (16K) `tok/s`** | **32K Q8 3-Way Hybrid OOM fixed** |
| **Llama-3.3-70B** (`VTQ_T3`) | `1× V100-PCIE-32GB` (`250 W`) | `Q4-FWHT` | `510.1 / 408.7 / 309.8` | **`507.4 / 409.4 / 319.2 tok/s`** | **`+3.0%` at 32K, `-186 MiB` VRAM** |
| **Llama-3.3-70B** (`VTQ_T3`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | *OOM* | **`391.2 tok/s`** *(4K 3-Way Hybrid)* | **32K Q8 3-Way Hybrid OOM fixed** |
| **Gemma-4 31B-it** (`VTQ_T4`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | — | **`1,068.5 / 875.8 / 710.7 tok/s`** | `100%` Full-VRAM (`20.8 / 32 GiB`) |
| **Qwen3-32B** (`VTQ_T4`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | — | **`1,031.6 / 753.0 / 555.2 tok/s`** | `100%` Full-VRAM (`22.2 / 32 GiB`) |
| **Gemma-4 31B-it** (`VTQ_T4`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `INT8` (`Q8`) | — | **`1,165.0 / 1,031.7 / 895.2 tok/s`** | Sym `10.9 / 10.9 GiB`, **`+26.0%`** vs `1× 32GB` |
| **Qwen3-32B** (`VTQ_T4`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `INT8` (`Q8`) | — | **`1,143.1 / 941.7 / 736.8 tok/s`** | Sym `11.6 / 11.6 GiB`, **`+32.7%`** vs `1× 32GB` |
| **Llama-3.3-70B** (`VTQ_T3`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `Q4-FWHT` | — | **`540.9 / 469.2 / 397.5 tok/s`** | Sym `15.8 / 15.8 GiB`, **`+24.5%`** vs `1× 32GB` |

### 2. Lossless Speculative Decoding A/B (`v0.1.4` → `v0.1.5`, `sparkDash` EN + `sparkDash-KO`, Best-of-3, `--no-relax`)

All rows are **100% lossless (`--no-relax`)**, reporting **`tok/s` (`E[τ]`)** across `192`-token generations (`json_c1` = Free JSON, `json_guided_c1` = JSON Schema Grammar-Guided).

| Model · Hardware · Drafter | AR (`M=1`, code/prose) | Temp | EN `structured` | EN `code` | EN `prose` | EN `json` *(Free)* | EN `json_guided` *(Schema)* | KO `structured` | KO `code` | KO `prose` | KO `json` *(Free)* | KO `json_guided` *(Schema)* |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma-4 12B `VTQ_T4`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | **`75.54 / 75.93`**<br>*(v0.1.4: 73.6/71.0)* | `T=0.0` | **`507.94`** (`11.24`)<br>*+5.4%* | **`393.09`** (`8.68`)<br>*+2.6%* | **`177.25`** (`3.35`)<br>***+24.7%*** | **`245.57`** (`5.31`)<br>*+8.0%* | **`245.17`** (`5.62`)<br>***+39.5%*** | **`498.29`** (`11.24`)<br>*+6.5%* | **`419.38`** (`9.10`)<br>***+16.8%*** | **`124.18`** (`2.36`)<br>***+43.7%*** | **`259.90`** (`5.46`)<br>*+11.8%* | **`286.61`** (`7.64`)<br>***+41.7%*** |
| **Gemma-4 12B `VTQ_T4`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | *(same)* | `T=0.7` | **`388.05`** (`10.61`)<br>***+39.4%*** | **`326.75`** (`9.10`)<br>***+38.9%*** | **`148.50`** (`3.18`)<br>***+79.7%*** | **`224.59`** (`5.62`)<br>***+51.8%*** | **`215.07`** (`6.16`)<br>***+80.2%*** | **`407.36`** (`11.24`)<br>***+47.2%*** | **`319.82`** (`8.30`)<br>***+38.6%*** | **`102.19`** (`2.20`)<br>***+98.6%*** | **`200.06`** (`5.16`)<br>***+42.7%*** | **`209.95`** (`6.16`)<br>***+66.3%*** |
| **Gemma-4 31B `VTQ_T3P5`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | **`33.10 / 30.61`**<br>*(v0.1.4: 30.4/28.3)* | `T=0.0` | **`253.68`** (`13.64`)<br>*+5.2%* | **`139.57`** (`7.07`)<br>*+9.3%* | **`78.61`** (`3.41`)<br>***+39.0%*** | **`114.01`** (`5.97`)<br>*-0.3%* | **`131.87`** (`6.82`)<br>***+16.9%*** | **`245.29`** (`13.64`)<br>*+5.9%* | **`175.33`** (`9.55`)<br>*-2.5%* | **`56.86`** (`2.62`)<br>***+49.8%*** | **`124.62`** (`6.59`)<br>*+11.4%* | **`124.81`** (`6.37`)<br>***+20.7%*** |
| **Gemma-4 31B `VTQ_T3P5`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | *(same)* | `T=0.7` | **`228.29`** (`13.64`)<br>***+37.0%*** | **`125.51`** (`7.35`)<br>*-3.9%* | **`62.86`** (`2.98`)<br>***+40.2%*** | **`105.52`** (`5.97`)<br>***+15.6%*** | **`113.61`** (`6.82`)<br>***+35.2%*** | **`228.27`** (`13.64`)<br>***+23.9%*** | **`159.84`** (`10.05`)<br>*+12.1%* | **`49.28`** (`2.36`)<br>***+70.5%*** | **`108.24`** (`6.37`)<br>*+12.8%* | **`116.60`** (`7.07`)<br>***+25.5%*** |
| **Qwen3-32B `VTQ_T3`**<br>`1× V100-16GB` · `DFlash` (`4K Q8`) | **`34.74 / 32.52`**<br>*(v0.1.4: 33.0/30.8)* | `T=0.0` | **`207.73`** (`11.24`)<br>*+2.1%* | **`156.24`** (`7.35`)<br>***+22.4%*** | **`81.97`** (`3.47`)<br>***+43.3%*** | **`113.65`** (`5.62`)<br>***+19.3%*** | **`99.46`** (`4.66`)<br>***+24.0%*** | **`202.88`** (`10.61`)<br>***+23.6%*** | **`157.05`** (`7.96`)<br>***+27.1%*** | **`57.49`** (`2.65`)<br>***+41.9%*** | **`132.90`** (`6.82`)<br>*+13.4%* | **`137.22`** (`7.07`)<br>***+18.3%*** |
| **Qwen3-32B `VTQ_T3`**<br>`1× V100-16GB` · `DFlash` (`4K Q8`) | *(same)* | `T=0.7` | **`195.12`** (`10.61`)<br>***+24.7%*** | **`137.38`** (`7.35`)<br>***+32.9%*** | **`66.96`** (`3.13`)<br>***+48.4%*** | **`111.22`** (`6.37`)<br>***+20.1%*** | **`100.12`** (`5.79`)<br>*+8.9%* | **`171.90`** (`10.05`)<br>*+10.0%* | **`145.03`** (`8.30`)<br>***+31.3%*** | **`55.86`** (`2.62`)<br>***+63.4%*** | **`121.98`** (`7.35`)<br>***+22.2%*** | **`139.93`** (`7.96`)<br>***+41.7%*** |
| **Llama-3.3-70B `VTQ_T3`**<br>`1× V100-32GB` · `1B Companion` (`4K Q4`) | **`15.30 / 13.32`**<br>*(v0.1.4: 14.9/13.1)* | `T=0.0` | **`84.19`** (`10.05`)<br>***+51.7%*** | **`58.39`** (`6.28`)<br>***+23.8%*** | **`35.90`** (`3.60`)<br>*+12.9%* | **`46.81`** (`5.79`)<br>*+11.3%* | **`59.31`** (`8.68`)<br>***+23.3%*** | **`59.71`** (`7.80`)<br>***+63.4%*** | **`47.13`** (`5.31`)<br>*+12.3%* | **`23.47`** (`2.51`)<br>***+29.0%*** | **`55.99`** (`7.96`)<br>*+8.1%* | **`65.21`** (`10.05`)<br>***+45.9%*** |
| **Llama-3.3-70B `VTQ_T3`**<br>`1× V100-32GB` · `1B Companion` (`4K Q4`) | *(same)* | `T=0.7` | **`78.75`** (`11.94`)<br>***+68.5%*** | **`47.03`** (`6.71`)<br>***+17.9%*** | **`27.94`** (`3.54`)<br>*81°C steady* | **`47.76`** (`6.59`)<br>*+5.1%* | **`55.38`** (`8.30`)<br>***+20.1%*** | **`45.97`** (`6.50`)<br>*+15.0%* | **`33.84`** (`4.15`)<br>*+5.6%* | **`21.91`** (`2.42`)<br>*+12.6%* | **`51.36`** (`7.64`)<br>*+7.3%* | **`48.62`** (`7.64`)<br>*+3.4%* |

- **Gemma-4 12B `C=16` Batched DFlash (`1× V100-16GB`, `2K Q8`, lossless)**:
  - `T=0.0`: `structured_c16` **`956.07 tok/s`** (`59.75/u`, `E[τ]=1.98`, `ITL 33.47 ms`), `code_c16` **`821.65 tok/s`** (`51.35/u`, `E[τ]=1.91`).
  - `T=0.7`: `structured_c16` **`793.01 tok/s`** (**`+31.8%`** vs `v0.1.4` `601.50`, `ITL 53.20 → 40.35 ms`), `code_c16` **`698.35 tok/s`** (**`+23.2%`** vs `v0.1.4` `567.03`).
- **Llama-3.3-70B `8K --kv-q8` + `1B Companion` OOM Fix (`1× V100-32GB`, `code_c1`, `T=0.0`)**: `v0.1.4` *OOM* → `v0.1.5` **`68.69 tok/s`** (`E[τ]=8.47`, lossless).

### 3. `1× V100-PCIE-32GB` & `2× V100-SXM2-16GB (TP=2, PCIe Host-LL8)` Full-VRAM Matrix (`v0.1.5`)

Measured on an AMD EPYC host with PCIe `NODE` topology (no NVLink — `vxd` auto-detects `Host-LL8` in `0 ms` with zero flags).

Even over PCIe `Host-LL8`, `2× V100-16GB` runs **Gemma-4 31B `VTQ_T4`**, **Qwen3-32B `VTQ_T4`**, and **Llama-3.3-70B `VTQ_T3` + `Llama-3.2-1B` Companion** 100% Full-VRAM (`0%` offload):

| Model · Hardware & Link | VRAM / GPU | AR (`code/prose`) | Temp | EN `structured` | EN `code` | EN `prose` | EN `json` *(Free)* | EN `json_guided` *(Schema)* | KO `structured` | KO `code` | KO `prose` | KO `json` *(Free)* | KO `json_guided` *(Schema)* |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma-4 31B `VTQ_T4`**<br>`1× V100-PCIE-32GB` (`8K Q8`) | `21.2 GiB` | `31.73 / 28.31` | `T=0.0`<br>`T=0.7` | **`253.93`** (`13.64`)<br>**`211.68`** (`12.73`) | **`124.78`** (`6.59`)<br>**`113.20`** (`7.07`) | **`72.07`** (`3.98`)<br>**`58.12`** (`3.13`) | **`104.69`** (`5.79`)<br>**`94.56`** (`5.97`) | **`122.61`** (`6.59`)<br>**`106.89`** (`6.82`) | **`224.72`** (`13.64`)<br>**`209.03`** (`13.64`) | **`171.51`** (`9.55`)<br>**`180.80`** (`11.24`) | **`42.01`** (`2.17`)<br>**`41.48`** (`2.22`) | **`125.71`** (`6.82`)<br>**`118.03`** (`7.35`) | **`122.50`** (`6.82`)<br>**`114.64`** (`7.35`) |
| **Gemma-4 31B `VTQ_T4`**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8) | `12.1 / 10.8 GiB` | **`51.31 / 49.11`** | `T=0.0`<br>`T=0.7` | **`237.88`** (`13.64`)<br>**`206.27`** (`13.64`) | **`129.12`** (`6.59`)<br>**`116.13`** (`7.07`) | **`83.33`** (`3.35`)<br>**`68.18`** (`2.89`) | **`109.89`** (`5.62`)<br>**`97.65`** (`5.79`) | **`125.74`** (`5.62`)<br>**`113.02`** (`6.37`) | **`236.85`** (`13.64`)<br>**`214.28`** (`14.69`) | **`165.14`** (`8.68`)<br>**`161.00`** (`10.61`) | **`53.70`** (`2.17`)<br>**`53.21`** (`2.25`) | **`130.60`** (`6.82`)<br>**`113.23`** (`7.07`) | **`149.01`** (`7.07`)<br>**`117.97`** (`7.35`) |
| **Qwen3-32B `VTQ_T4`**<br>`1× V100-PCIE-32GB` (`8K Q8`) | `20.9 GiB` | `32.16 / 28.81` | `T=0.0`<br>`T=0.7` | **`226.88`** (`11.94`)<br>**`183.17`** (`10.61`) | **`150.13`** (`7.35`)<br>**`156.73`** (`9.10`) | **`84.08`** (`3.75`)<br>**`63.23`** (`3.29`) | **`99.15`** (`5.16`)<br>**`99.40`** (`5.97`) | **`107.28`** (`5.46`)<br>**`97.25`** (`5.46`) | **`201.15`** (`11.24`)<br>**`183.00`** (`11.24`) | **`166.02`** (`9.10`)<br>**`139.64`** (`7.96`) | **`52.69`** (`2.69`)<br>**`50.54`** (`2.65`) | **`118.39`** (`6.37`)<br>**`102.09`** (`5.97`) | **`100.16`** (`5.62`)<br>**`140.11`** (`9.10`) |
| **Qwen3-32B `VTQ_T4`**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8) | `12.1 / 10.3 GiB` | **`52.88 / 50.24`** | `T=0.0`<br>`T=0.7` | **`192.74`** (`7.64`)<br>**`174.13`** (`10.61`) | **`172.90`** (`8.68`)<br>**`153.70`** (`9.10`) | **`94.34`** (`3.75`)<br>**`73.66`** (`3.18`) | **`100.35`** (`5.03`)<br>**`101.75`** (`5.79`) | **`122.19`** (`5.16`)<br>**`87.77`** (`4.55`) | **`196.97`** (`10.05`)<br>**`171.46`** (`10.61`) | **`163.55`** (`8.30`)<br>**`148.62`** (`9.10`) | **`65.75`** (`2.69`)<br>**`60.64`** (`2.48`) | **`112.21`** (`5.62`)<br>**`108.42`** (`6.37`) | **`120.08`** (`5.31`)<br>**`115.73`** (`7.07`) |
| **Llama-3.3-70B `VTQ_T3` + 1B**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8, `4K Q4`) | **`15.8 / 14.8 GiB`** | **`26.10 / 24.23`** | `T=0.0`<br>`T=0.7` | **`84.05`** (`9.10`)<br>**`77.65`** (`8.68`) | **`59.37`** (`5.03`)<br>**`51.38`** (`4.66`) | **`43.10`** (`3.54`)<br>**`44.67`** (`3.98`) | **`53.87`** (`4.66`)<br>**`56.93`** (`5.16`) | **`61.05`** (`5.31`)<br>**`58.57`** (`5.46`) | **`84.75`** (`7.80`)<br>**`75.91`** (`6.50`) | **`50.35`** (`4.44`)<br>**`44.31`** (`4.06`) | **`35.98`** (`2.85`)<br>**`31.01`** (`2.51`) | **`59.59`** (`5.46`)<br>**`60.53`** (`5.62`) | **`63.57`** (`5.97`)<br>**`56.10`** (`5.31`) |

---

## Single V100 16GB Full-VRAM Ledger

Placing `embed_tokens` in Host RAM (`0.00 GiB` VRAM, `O(1)` lookup) and compressing 32K KV to symmetric `INT8` fits **`All-VTQ_T4` + `DFlash-2`** 100% inside 16 GB HBM2 (`0%` offload).

**`All-VTQ_T3P5`** leaves headroom to pin all **50/50 Vision layers (`VTQ_T5`, `1.15 GiB`)** in VRAM simultaneously.

| Component | **`All-VTQ_T4` (`4.125 bpw`, Rec.)** | **`All-VTQ_T3P5` (`3.625 bpw`, +Vision)** | **`All-VTQ_T5` (`5.125 bpw`, 32GB)** |
| :--- | ---: | ---: | ---: |
| `embed_tokens` (`202K × 6656`) | **0.00 GiB** (`0.65 GiB` RAM) | **0.00 GiB** (`0.57 GiB` RAM) | **0.00 GiB** (`0.80 GiB` RAM) |
| 52L Gated Attention + `lm_head` + Norms | **2.78 GiB** (`22.33 dB`) | **2.44 GiB** (`18.93 dB`) | **3.45 GiB** (`28.37 dB`) |
| 52L SwiGLU FFN (`19968` dim) | **9.96 GiB** (`22.33 dB`) | **8.75 GiB** (`18.93 dB`) | **12.37 GiB** (`28.37 dB`) |
| Official 5L `DFlash-2` + `CandidateSelector` | **1.62 GiB** (`VTQ_T4`+`Q8_0`) | **1.62 GiB** (`VTQ_T4`+`Q8_0`) | **1.62 GiB** (`VTQ_T4`+`Q8_0`) |
| 32K KV Cache (`39` SWA + `13` Global) + Scratch | **0.51 GiB** (`INT8` KV) | **0.51 GiB** (`INT8` KV) | **0.51 GiB** (`INT8` KV) |
| **Total Text + DFlash VRAM** | **14.87 GiB** *(V100-16G `0%` offload)* | **13.33 GiB** *(+1.15G Vision 50/50)* | **17.95 GiB** *(V100-32G / 24G+)* |

> On 8–12 GB GPUs (e.g., `RTX 3060 12GB`, `sm_86`), `vxd` automatically engages 3-Way Hardware Overlap (`VRAM || Async PCIe DMA || Dual-NUMA AVX2`).

---

## Verified Cooled 2× V100-16GB NVLink (`TP=2`) Benchmarks

Measured on **`2× Tesla V100-SXM2-16GB NVLink`** (`sm_70`, stock `300 W` TDP each, `NV2` NVLink, `32K` ctx, `100%` Full-VRAM).

Cooled **`≤58°C`** via `--cooldown-temp 58 --cooldown-sec 3`, Best-of-3 excl. warmup, zero env vars (`v0.1.3`).

### 1. `All-VTQ_T4` (`4.125 bpw`, `13.39 GiB`, `22.31 dB`) — Prefill & Pure AR

Symmetric VRAM with `DFlash-2 TP=2` + `32K` KV: **`9,780 / 9,668 MiB`** (`> 6 GiB` free per V100-16GB).

| Workload | `1× V100` | `2× V100` Initial TP=2 | **`2× V100` `v0.1.3`** | Opt Gain | vs `1× V100` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Pure Prefill `4K`** (`vxd vx-prefill`) | `1,462.8` | `2,395.8` | **`2,683.4 tok/s`** | **+12.0%** | **1.83×** |
| **Pure Prefill `16K`** (`vxd vx-prefill`) | `1,327.7` | `2,254.3` | **`2,516.7 tok/s`** | **+11.6%** | **1.90×** |
| **Pure Prefill `32K`** (`vxd vx-prefill`) | `1,168.2` | `2,117.1` | **`2,346.8 tok/s`** | **+10.9%** | **2.01×** |
| **Pure AR `M=1`** (NVLink) | `39.70` | `63.51` | **`68.09 tok/s`** | **+7.2%** | **1.72×** |
| **Pure AR `M=1`** (Host-LL8 fallback) | — | `54.65` | **`56.07 tok/s`** | **+2.6%** | — |

### 2. `All-VTQ_T4` — 10-Domain `sparkDash` EN + `sparkDash-KO` `DFlash-2` Lossless (`T=0.0` & `T=0.7`)

| Domain (`32K ctx`, `256 tok`, `lossless=yes`) | Route | **`T=0.0` `v0.1.3`** (`E[τ]`) | vs Initial TP=2 | **`T=0.7` `v0.1.3`** (`E[τ]`) | vs Initial TP=2 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=self` | **`478.39 tok/s`** (`12.14`) | **+13.8%** | **`456.65 tok/s`** (`15.00`) | **+40.2%** |
| **`sparkDash` EN — `code_c1`** | `to=self` | **`297.76 tok/s`** (`7.29`) | **+14.5%** | **`272.18 tok/s`** (`7.97`) | **+26.2%** |
| **`sparkDash` EN — `json_c1`** *(Free)* | `to=self` | **`314.98 tok/s`** (`7.97`) | **+11.2%** | **`257.33 tok/s`** (`7.73`) | **+36.9%** |
| **`sparkDash` EN — `json_guided_c1`** *(Schema)* | `to=user` | **`244.71 tok/s`** (`7.08`) | **+11.2%** | **`279.39 tok/s`** (`10.20`) | **+9.5%** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`171.33 tok/s`** (`3.92`) | **+16.4%** | **`145.77 tok/s`** (`3.75`) | **+23.1%** |
| **`sparkDash-KO` — `structured_c1`** | `to=self` | **`448.21 tok/s`** (`11.59`) | **+20.4%** | **`401.81 tok/s`** (`12.14`) | **+39.5%** |
| **`sparkDash-KO` — `code_c1`** | `to=self` | **`260.58 tok/s`** (`6.71`) | **+16.3%** | **`240.36 tok/s`** (`6.89`) | **+13.6%** |
| **`sparkDash-KO` — `json_c1`** *(Free)* | `to=self` | **`269.76 tok/s`** (`6.71`) | **+34.0%** | **`256.94 tok/s`** (`7.73`) | **+19.0%** |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema)* | `to=user` | **`263.19 tok/s`** (`7.97`) | **+5.3%** | **`289.05 tok/s`** (`10.62`) | *-7.0% ms/rnd* |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`114.35 tok/s`** (`2.52`) | **+14.7%** | **`99.63 tok/s`** (`2.41`) | **+17.8%** |

- **Adaptive Relax (`--relax 0.30 --relax-prose 0.10`, `T=0.0`)**:
  - EN `structured` **`545.90 tok/s`** (`E[τ]=14.17`, `rel=2`) · EN `code` **`340.84 tok/s`** (`8.79`, `rel=5`).
  - EN `prose` **`188.78 tok/s`** (`4.90`, `rel=17`) · KO `prose` **`123.13 tok/s`** (`3.19`, `rel=18`).

### 3. `All-VTQ_T5` (`5.125 bpw`, `16.64 GiB`, `28.37 dB`) — 100% Full-VRAM on `2× V100-16GB`

Fits **100% in HBM2 (`0%` offload)** with `DFlash-2 TP=2` + `32K` KV at **`11,344 / 11,234 MiB`** (`~4.8 GiB` free per GPU).

| Workload (`All-VTQ_T5`, `32K ctx`, `lossless=yes`) | Initial TP=2 (`E[τ]`) | **`v0.1.3` Optimized** (`E[τ]`) | Opt Gain |
| :--- | ---: | ---: | ---: |
| **Pure Prefill `4K / 16K / 32K`** | `2,396.9 / 2,254.3 / 2,119.7` | **`2,672.3 / 2,503.8 / 2,336.4 tok/s`** | **+11.5% / +11.1% / +10.2%** |
| **Pure AR `M=1`** (NVLink) | `39.27` (`1.00`) | **`41.22 tok/s`** (`1.00`) | **+5.0%** |
| **`DFlash-2` EN `structured_c1`** (`T=0.0`) | `307.81` (`12.14`) | **`349.02 tok/s`** (`12.14`) | **+13.4%** |
| **`DFlash-2` EN `code_c1`** (`T=0.0`) | `186.73` (`7.29`) | **`222.21 tok/s`** (`7.73`) | **+19.0%** |
| **`DFlash-2` EN `json_guided_c1`** (`T=0.0`, Schema) | — | **`187.33 tok/s`** (`7.50`, valid-prefix) | — |
| **`DFlash-2` EN `prose_c1`** (`T=0.0`) | `106.35` (`4.18`) | **`116.77 tok/s`** (`4.05`) | **+9.8%** (`-11.8%` ms/rnd) |
| **`DFlash-2` KO `prose_c1`** (`T=0.0`) | — | **`85.60 tok/s`** (`2.97`) | — |

### 4. Monotonic Continuous Batching (`C = 1..32`), Multi-Slot Batched `DFlash-2`, Single-Pass `M=32` & Live `vxd serve` (`All-VTQ_T4`)

Measured on **`2× Tesla V100-SXM2-16GB NVLink`** (GPUs 4 & 5, stock `300 W` TDP, `ctx=4096`, `256 tok`, `T=0.0`, `--no-relax`, cooled **`≤58°C`**, Best-of-3 excl. warmup).

Using TensorFold `sparkDash` prompts, aggregate throughput scales **strictly monotonically from `C=1 → 2 → 4 → 8 → 16 → 32`** across every domain with zero dip:

| Concurrency | Mode / Spec / KV | `structured` (`E[τ]`) | `code` (`E[τ]`) | `prose` (`E[τ]`) | `ITL` (`ms/step`) | Gain vs Old AR Batch |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`C = 1`** | Solo `DFlash-2` (`K=16`, `INT8`) | **`471.02 tok/s`** (`12.14`) | **`312.10 tok/s`** (`7.97`) | **`166.21 tok/s`** (`3.75`) | `22.7–25.9 ms` | `1.00×` *(lossless)* |
| **`C = 2`** | Batched `DFlash-2` (`K=16, M=32`, `INT8`) | **`662.22 tok/s`** (`331/u`, `12.44`) | **`474.79 tok/s`** (`237/u`, `9.44`) | **`185.85 tok/s`** (`93/u`, `3.54`) | `34.8–36.8 ms` | **+1.41–1.52× vs `C=1`** |
| **`C = 4`** | Batched `DFlash-2` (`K=8, M=32`, `INT8`) | **`753.69 tok/s`** (`188/u`, `7.08`) | **`545.30 tok/s`** (`136/u`, `5.73`) | **`347.90 tok/s`** (`87/u`, `3.29`) | `37.6–37.7 ms` | **`+2.39×`** *(old `228`)* |
| **`C = 8`** | Batched `DFlash-2` (`K=4, M=32`, `INT8`) | **`816.88 tok/s`** (`102/u`, `3.88`) | **`661.50 tok/s`** (`83/u`, `3.36`) | **`558.09 tok/s`** (`70/u`, `2.69`) | `37.3–38.0 ms` | **`+1.54×`** *(old `429`)* |
| **`C = 16`** | Batched `DFlash-2` (`K=2, M=32`, `INT8`) | **`824.48 tok/s`** (`51.5/u`, `1.98`) | **`748.76 tok/s`** (`46.8/u`, `1.87`) | **`727.31 tok/s`** (`45.5/u`, `1.77`) | `38.5–38.6 ms` | **`+1.17×`** *(old `707`)* |
| **`C = 16`** | Batched `DFlash-2` (`K=2, M=32`, **`Q4-FWHT`**) | **`813.42 tok/s`** (`50.8/u`, `1.97`) | **`757.24 tok/s`** (`47.3/u`, `1.89`) | **`708.22 tok/s`** (`44.3/u`, `1.75`) | `38.7–39.2 ms` | **`+1.10×`** *(vs `691` AR)* |
| **`C = 32`** | **Single-Pass `m32`** (`K=1, M=32`, **`Q4-FWHT`**) | **`961.90 tok/s`** (`30.1/u`, `1.00`) | **`948.60 tok/s`** (`29.6/u`, `1.00`) | **`956.65 tok/s`** (`29.9/u`, `1.00`) | **`33.4–33.9 ms`** | **`+1.37×`** *(old `700`)* |

- **Lossless `T = 0.7` SpecInfer Batched `DFlash-2` (`code`)**:
  - `C=1` `244.36 tok/s` (`E[τ]=6.89`) → `C=4` **`419.67 tok/s`** (`104.9/u`, `E[τ]=5.57`) → `C=8` **`508.15 tok/s`** (`63.5/u`, `E[τ]=3.45`, `lossless=yes`).
- **Auto-Topology Live Proof (`--devices auto`, zero manual GPU flags)**:
  - Probed 6× V100-16GB, automatically picked NVLink pair `(2, 3)` (`15.8 GiB/GPU` sym free), and auto-sized `dflash_slots=4, M_cap=32`.
  - Delivered **`534.87 tok/s`** (`133.7/u`, `E[τ]=5.73`) at `C=4 code`.

#### Live OpenAI HTTP/SSE Server (`vxd serve --devices 4,5 --max-slots 16 --chunked-prefill 512 --kv-q8`, 16/16 E2E PASS)

| Live HTTP/SSE Serving Scenario (`2× V100-16GB NVLink`) | Measured Result | Latency / Proof |
| :--- | :--- | :--- |
| **Solo `C=1` `DFlash-2` SSE** (`structured`, 256 tok) | **`476.36 tok/s`** | `TTFT = 188.3 ms` (zero-overhead Slot-0 fast path) |
| **Concurrent `C=2` SSE** (`code`, 128 tok/req, Batched `DFlash-2`) | **`273.00 tok/s`** (`136.50/user`) | `wall = 0.94 s` · `TTFT = 135 ms` |
| **Concurrent `C=4` SSE** (`code`, 128 tok/req, Batched `DFlash-2`) | **`433.60 tok/s`** (`108.40/user`) | **`+2.03×` vs old AR (`213.3`)** · `wall = 1.18 s` · `TTFT = 144 ms` |
| **Concurrent `C=8` SSE** (`code`, 128 tok/req, Batched `DFlash-2`) | **`590.93 tok/s`** (`73.87/user`) | **`+1.46×` vs old AR (`403.6`)** · `wall = 1.73 s` · `TTFT = 250 ms` |
| **Concurrent `C=16` SSE** (`code`, 128 tok/req, Batched `DFlash-2`) | **`684.55 tok/s`** (`42.78/user`) | **`+1.15×` vs old AR (`594.1`)** · `wall = 2.99 s` · `TTFT = 482 ms` |
| **Paged Prefix-Block Sharing** (`2,492`-tok shared system prompt) | **`5.64×` TTFT speedup** | `1,074.1 ms` cold → **`190.6 ms`** warm (`603` hit blocks + `<0.1 ms` DFlash-2 D2D copy, `E[τ]=3.2–5.2`) |
| **Chunked Prefill Interleaving** (`2,801`-tok `1,676 ms` heavy prefill mid-decode) | **`5.64×` lower tail ITL** | Active decode `p50 ITL = 0.02 ms` · **`max ITL = 297.3 ms`** |
| **Commercial API, Topology `/health` & `vxd chat` E2E** | **16/16 PASS** | `/health` topology · Keep-Alive · Embeddings · `n=2`/`logprobs` · Strict `tools` · SSRF `400` · Cancel · `vxd chat` |

- **Commercial API & E2E Proof (`16/16 PASS`)**:
  - `/health` reports `dflash_slots=16, M_cap=32, p2p=true, nvlink=true` · Keep-Alive FD reuse · Disconnect cancel `<0.6 s`.
  - Embeddings (`dim=6656`, `norm=1.00000`) · `n=2` & `logprobs` · Strict `tools` + `response_format` · SSRF `400` · `vxd chat` `93.6%` Turn-2 KV hit.

---

## Verified Cooled Single V100-16GB Benchmarks

Measured on **`1× Tesla V100-SXM2-16GB`** (`sm_70`, stock `300 W` TDP, `32K` ctx, `100%` Full-VRAM).

Cooled **`≤58°C`** via `--cooldown-temp 58 --cooldown-sec 3`, Best-of-3 excl. warmup (`v0.1.1` baseline verified parity in `v0.1.2`).

### 1. Pure Prefill (`vxd vx-prefill`, TTFT-Separated)

Powered by **8-Warp XOR-Swizzled `48 KiB` Volta `m8n8k4` FlashPrefill**, **Packed Contiguous `QKV+Gate` Single GEMM**, **Cross-Op Strip-0 Prefetch**, and **`4096`-token chunking**.

| Context Length | **`All-VTQ_T4` (`4.125 bpw`)** | **`FITQ-128` (`3.73 bpw`)** | VTQ Speedup |
| :--- | ---: | ---: | ---: |
| **`4K`** (`4,096` tok) | **`1,462.8 tok/s`** (`2.80 s`) | `1,155.4 tok/s` (`3.55 s`) | **+26.6%** |
| **`16K`** (`16,384` tok) | **`1,327.7 tok/s`** (`12.34 s`) | `926.0 tok/s` (`17.69 s`) | **+43.4%** |
| **`32K`** (`32,768` tok) | **`1,168.2 tok/s`** (`28.05 s`) | `754.4 tok/s` (`43.44 s`) | **+54.9%** |

### 2. Decode & `DFlash-2` Speculative Decoding (`sparkDash` EN + `sparkDash-KO`, `T=0.0`)

- **Pure AR (`M=1`, `--drafter none`)**: **`39.54 – 39.83 tok/s`** (`All-VTQ_T4`, up from `34.79 – 38.01` in `v0.1.0`).
- **Auto Domain Router (`--reasoning-effort auto`)**: Selects direct `to=user` (Structured/Code/JSON) vs `to=self (low)` (Prose/Q&A); override with `none|low|medium|high|xhigh`.
- **Adaptive Relax (`--relax 0.30 --relax-prose 0.10`)**: Auto-bypasses on high-hit domains (`rel=0`), lifting KO JSON to **`195.65`**, EN Prose to **`103.86`**, and KO Prose to **`78.26 tok/s`**.

| Domain (`All-VTQ_T4`, `T=0.0`, `256 tok`) | Auto Route | **Lossless `T=0.0`** (`E[τ]`) | vs `v0.1.0` | **Adaptive Relax `T=0.0`** (`E[τ]`, `rel`) |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`362.92 tok/s`** (`15.94`) | **+9.6%** | **`360.28 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`260.21 tok/s`** (`11.09`) | **+11.3%** | **`258.18 tok/s`** (`11.09`, `rel=0`) |
| **`sparkDash` EN — `json_c1` (Free)** | `to=user` | **`156.39 tok/s`** (`6.54`) | **+8.5%** | **`173.59 tok/s`** (`7.50`, `rel=4`) |
| **`sparkDash` EN — `json_guided_c1`** *(Schema)* | `to=user` | **`149.36 tok/s`** (`6.71`) | **+6.6%** | *(100% lossless grammar)* |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`96.94 tok/s`** (`3.75`) | *100% lossless* | **`103.86 tok/s`** (`4.40`, `rel=16`) |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`359.35 tok/s`** (`15.94`) | **+9.4%** | **`359.80 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`247.76 tok/s`** (`10.62`) | **+13.6%** | **`244.99 tok/s`** (`10.62`, `rel=2`) |
| **`sparkDash-KO` — `json_c1` (Free)** | `to=user` | **`182.70 tok/s`** (`7.73`) | **+19.0%** | **`195.65 tok/s`** (`8.50`, `rel=5`) |
| **`sparkDash-KO` — `json_guided_c1`** *(Schema)* | `to=user` | **`179.79 tok/s`** (`8.23`) | **+20.7%** | *(100% lossless grammar)* |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`63.53 tok/s`** (`2.43`) | **+1.0%** | **`78.26 tok/s`** (`3.15`, `rel=27`) |

---

## Multimodal Vision (Auto-Tier VRAM/RAM)

`vxd` embeds a zero-dependency C++/CUDA **`Muse-Glimmer-1.5` 50-layer Vision Encoder** supporting `--image` and OpenAI `image_url` (`data:image/...;base64,...`).

- **Built-In Pipeline**: `stb_image`, Lanczos-3 `smart_resize`, 2D Axial RoPE, Volta `D=96` Bidirectional FlashAttention, pixel shuffle, and `perception_emb_norm`.
- **VLM Acceleration**: Supports **multi-turn image KV prefix reuse** and `DFlash-2`.

- **`FULL-VRAM` (`50/50` layers in HBM2)**:
  - Auto-engaged when spare VRAM fits — verified live on a single **16 GB V100** with `All-VTQ_T3P5` + `DFlash-2` + `VTQ_T5` Vision.
  - Leaves `651.5 MiB` free, encodes in `239.2 ms`, and reaches **`146.93 tok/s`** VLM Q&A.
- **`HYBRID` / `RAM-STREAM`**:
  - On tightly packed 16 GB V100 (`4.125 bpw` + DF2 + 32K KV), pins what fits and ping-pong streams remaining layers from pinned RAM.
  - Achieves **`0%` text eviction** and **`0.00e+00`** diff vs Full-VRAM.

| Vision `mmproj` | Size | Cosine vs HF (`448×336`) | Tier Parity | Verified Live V100-16GB VLM (`30B + DF2 + 32K`) |
| :--- | ---: | ---: | ---: | :--- |
| **`F16`** | `3.58 GiB` | **`0.999905`** (`MAE 0.0033`) | `0.00e+00` | `RAM-STREAM` on 16GB / `FULL-VRAM` on 32GB |
| **`VTQ_T5` (`5.125 bpw`)** ⭐ | `1.15 GiB` | **`0.937170`** (`28.36 dB`) | `0.00e+00` | **`3.6bpw` → `FULL-VRAM`, `239ms`, `146.9 tok/s`** \| **`4.1bpw` → `186.6 tok/s`, `381/399` KV hit** |
| **`VTQ_T4` (`4.125 bpw`)** | `0.93 GiB` | **`0.855389`** (`22.30 dB`) | `0.00e+00` | Auto **`FULL-VRAM (50/50)`** with spare VRAM (`0.48 s` load) |
