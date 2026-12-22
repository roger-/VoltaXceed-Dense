# VoltaXceed-Dense (`vxd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/VoltaXceed-Dense/releases/tag/v0.1.4"><img src="https://img.shields.io/badge/release-v0.1.4-2563EB.svg" alt="Release v0.1.4" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Volta%20sm__70%20%7C%20Ampere%20sm__86-0D9488.svg" alt="CUDA sm_70 | sm_86" /></a>
  <a href="#verified-cooled-2-v100-16gb-nvlink-tp2-benchmarks"><img src="https://img.shields.io/badge/NVLink-2x%20V100%20TP%3D2%20%7C%20482%20Solo%20%C2%B7%20962%20Batch%20tok%2Fs-16A34A.svg" alt="2x V100 NVLink TP=2" /></a>
  <a href="#pre-quantized-vtq-models-on-huggingface"><img src="https://img.shields.io/badge/HuggingFace-VTQ%203.6%20%7C%204.1%20%7C%205.1%20bpw-F59E0B.svg" alt="HF VTQ" /></a>
  <a href="#multimodal-vision-auto-tier-vramram"><img src="https://img.shields.io/badge/Vision-50L%20Auto--Tier%20VLM-7C3AED.svg" alt="Vision" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Tests-13%2F13%20Host%20%7C%2050%2F50%20kcheck-059669.svg" alt="Tests" /></a>
</p>

**VoltaXceed-Dense (`vxd`)** is a native C++20/CUDA inference and continuous-batching serving engine for a **single 16 GB NVIDIA Tesla V100 (`sm_70`)** or **2× V100-16GB NVLink (`TP=2`)**.

- **30B Dense VLM Stack**: Runs **30B-class Dense VLMs**, **`DFlash-2` Speculative Decoding**, **50-layer Vision**, **Paged KV Prefix Sharing**, and **4-bit FWHT KV**.
- **Volta-Native Quantization**: Powered by **Native Volta `VTQ 1.0` Quadpair (`3.625 / 4.125 / 5.125 bpw`)** and **`FITQ-128`**.

**Jump to:** [Pre-Quantized VTQ Models](#pre-quantized-vtq-models-on-huggingface) · [Quick Start](#quick-start) · [Commercial Serving Engine](#commercial-serving-continuous-batching--inference-features) · [2× V100 NVLink Benchmarks](#verified-cooled-2-v100-16gb-nvlink-tp2-benchmarks) · [1× V100 Benchmarks](#verified-cooled-single-v100-16gb-benchmarks) · [VRAM Ledger](#single-v100-16gb-full-vram-ledger) · [Multimodal Vision](#multimodal-vision-auto-tier-vramram)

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

| Model Family | Variant | HuggingFace Repository | Main Sizes & Bundled Drafter | V100 Fit & Pure AR | Verified `1× V100` Lossless `T=0.0` (EN / KO) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gemma 4 12B** | Official Original | [`karwin7664/VX-Gemma-4-12B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | `16GB Full-VRAM` · AR `72.51` | EN Struct **`434.05`** (`10.20`) · Code **`358.98`** (`8.50`) · KO Struct **`430.72`** · Code **`314.10 tok/s`** |
| **Gemma 4 12B** | Uncensored (Heretic) | [`karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | `16GB Full-VRAM` · AR `73.18` | EN Struct **`436.39`** (`10.20`) · Code **`326.27`** (`7.73`) · KO Struct **`490.60`** · JSON **`331.85 tok/s`** |
| **Gemma 4 31B** | Official Original | [`karwin7664/VX-Gemma-4-31B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) | Mixed `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | `16GB Full-VRAM` · AR `30.52` | EN Struct **`236.06`** (`13.42`) · Code **`128.13`** (`7.50`) · KO Code **`142.71`** (`8.50`) `tok/s` |
| **Gemma 4 31B** | Uncensored (Heretic) | [`karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) | Mixed `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | `16GB Full-VRAM` · AR `30.52` | EN Struct **`235.60`** (`13.42`) · Code **`149.99`** (`8.79`) · KO Struct **`247.69`** · Code **`166.87 tok/s`** |
| **Qwen3-32B** | Official Original | [`karwin7664/VX-Qwen3-32B-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | `32GB` (`VTQ_T4`) / `16GB` (`VTQ_T3`) · AR `32.48` | EN Struct **`221.80`** (`11.59`) · Code **`131.98`** (`VTQ_T3`: **`149.78`**) · KO Code **`146.70 tok/s`** |
| **Qwen3-32B** | Uncensored (Abliterated) | [`karwin7664/VX-Qwen3-32B-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | `16GB Full-VRAM` (`VTQ_T3`) · AR `33.88` | EN Code **`184.41`** (`9.44`) · Struct **`172.92`** (`8.79`) · KO Code **`147.08 tok/s`** |
| **Llama-3.3-70B** | Official Original | [`karwin7664/VX-Llama-3.3-70B-Instruct-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | `32GB Full-VRAM` (`0%` spill) · AR `15.46` | EN Struct **`63.35`** (`6.89`) · JSON **`62.39`** (`7.08`) · KO JSON **`61.59`** · Code **`51.99 tok/s`** |
| **Llama-3.3-70B** | Uncensored (Abliterated) | [`karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | `32GB Full-VRAM` (`0%` spill) · AR `15.41` | EN Struct **`63.36`** (`6.89`) · Code **`49.44`** (`5.61`) · JSON **`61.23`** · KO JSON **`60.84 tok/s`** |

- **Benchmark Protocol**: Verified on `1× V100` using `sparkDash` EN / KO (Best-of-3, lossless `T=0.0`); parenthesized values are `E[τ]`.
- **`Llama-3.3-70B` Lossless `T=0.7` EN Code**: **`48.50 tok/s`** (Official Original) · **`45.98 tok/s`** (Uncensored).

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

# Verify: 13/13 Host Tests & 50/50 Single/TP=2 GPU Kernel Checks
# (incl. M=32 VTQ-QP, Multi-Slot Batched Spec, Paged KV, Q4-FWHT, PLE, LoRA, Embeddings)
./build-sm70/vxd-host-tests
"$VXD" kcheck --device 0          # Single GPU
"$VXD" kcheck --devices 0,1       # Dual-GPU NVLink TP=2 (50/50)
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

# 3. 2-GPU NVLink TP=2 + Sharded DFlash-2 (100% Full-VRAM even for 16.64 GiB All-VTQ_T5!)
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 32768 --max-tokens 256 --temp 0.0 --devices 0,1 \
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
