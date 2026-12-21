# VoltaXceed-Dense (`vxd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/VoltaXceed-Dense/releases/tag/v0.1.3"><img src="https://img.shields.io/badge/release-v0.1.3-2563EB.svg" alt="Release v0.1.3" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Volta%20sm__70%20%7C%20Ampere%20sm__86-0D9488.svg" alt="CUDA sm_70 | sm_86" /></a>
  <a href="#verified-cooled-2x-v100-16gb-nvlink-tp2-benchmarks"><img src="https://img.shields.io/badge/NVLink-2x%20V100%20TP%3D2%20%7C%20478%20tok%2Fs-16A34A.svg" alt="2x V100 NVLink TP=2" /></a>
  <a href="#pre-quantized-vtq-models-on-huggingface"><img src="https://img.shields.io/badge/HuggingFace-VTQ%203.6%20%7C%204.1%20%7C%205.1%20bpw-F59E0B.svg" alt="HF VTQ" /></a>
  <a href="#multimodal-vision-auto-tier-vramram"><img src="https://img.shields.io/badge/Vision-50L%20Auto--Tier%20VLM-7C3AED.svg" alt="Vision" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Tests-11%2F11%20Host%20%7C%2029%2F29%20kcheck-059669.svg" alt="Tests" /></a>
</p>

**VoltaXceed-Dense (`vxd`)** is a native C++20/CUDA inference engine built to run **30B-class Dense VLMs + `DFlash-2` Speculative Decoding + 50-layer Vision** on a **single 16 GB NVIDIA Tesla V100 (`sm_70`)** or across **2× V100-16GB NVLink (`TP=2`)** using **Native Volta `VTQ 1.0` Quadpair (`3.625 / 4.125 / 5.125 bpw`)** and **`FITQ-128`**.

**Jump to:** [Pre-Quantized VTQ Models](#pre-quantized-vtq-models-on-huggingface) · [Quick Start](#quick-start) · [What's New (`v0.1.3`)](#whats-new-in-v013) · [2× V100 NVLink Benchmarks](#verified-cooled-2x-v100-16gb-nvlink-tp2-benchmarks) · [1× V100 Benchmarks](#verified-cooled-single-v100-16gb-benchmarks) · [VRAM Ledger](#single-v100-16gb-full-vram-ledger) · [Multimodal Vision](#multimodal-vision-auto-tier-vramram)

> [!IMPORTANT]
> **Always Use Native `VTQ` on Volta (`sm_70`)**
> Standard `Q4_K` (`16.36 GiB`) overflows a 16 GB V100 before KV cache, and generic `FITQ-128` incurs trellis unpacking overhead on `sm_70`.
> **Native `VTQ 1.0` Quadpair** maps directly to V100 FP16 Tensor Cores (`m8n8k4`) — delivering **+0.8 to +1.5 dB SQNR**, **+27% to +55% faster Prefill**, and **+25% to +35% faster Decode** than `FITQ-128`.

<p align="center">
  <img src="docs/v0.1.1_v100_benchmark.png" alt="VoltaXceed-Dense Single Tesla V100-16GB Benchmark" width="760" />
</p>

---

## Pre-Quantized `VTQ` Models on HuggingFace

Each repository includes the `Muse-Glimmer-1.5-30B` **`VTQ`** main GGUF, the official 5-layer **`DFlash-2 VTQ_T4`** drafter (`1.39 GiB`), and the 50-layer Vision **`mmproj`** (`VTQ_T5 1.15 GiB` & `VTQ_T4 954 MiB`).

| Precision | HuggingFace Repository | Main Size | Mean SQNR | Recommended Setup |
| :--- | :--- | ---: | ---: | :--- |
| **`All-VTQ_T4` (`4.125 bpw`)** ⭐ | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) | **`13.39 GiB`** | **`22.33 dB`** | **V100 16GB Sweet Spot** — `14.87 / 15.21 GiB` (`30B + DF2 + 32K KV`, `0%` offload, **`362.9 tok/s`**) |
| **`All-VTQ_T3P5` (`3.625 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) | **`11.77 GiB`** | **`18.93 dB`** | **V100 16GB Full-VRAM + Vision** — `30B + DF2 + 50L Vision VTQ_T5` (`651 MiB` free, **`146.9 tok/s`** VLM) |
| **`All-VTQ_T5` (`5.125 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw) | **`16.64 GiB`** | **`28.37 dB`** | **2× V100-16GB NVLink (`11.1 GiB/GPU`, `0%` offload, `349.0 tok/s`)** & V100 32GB — Near-FP16 fidelity |

### Multi-Model Dense `VTQ` Suite (Official Original & Uncensored)

All repositories include bundled `VTQ_T4` `DFlash` / `Companion` speculative drafters and `SHA256SUMS.txt`. Standard `Llama-3.3-70B` checkpoints use **Constant-RMS Norm Absorption** in `tools/vtq128/convert_hf_dense_vtq.py` (pre-quantization mathematical equivalence within FP32 rounding, folding `37.48×` pre-norm outliers into weights and restoring Layer 0 SQNR by `+36.8 dB`).

| Model Family | Variant | HuggingFace Repository | Main Sizes & Bundled Drafter | Verified `1× V100` Lossless `T=0.0` (`sparkDash` EN / KO, Best-of-3) |
| :--- | :--- | :--- | :--- | :--- |
| **Gemma 4 12B** | Official Original | [`karwin7664/VX-Gemma-4-12B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **V100 16GB Full-VRAM**: AR `72.51` · EN Struct **`434.05`** (`10.20`) · EN Code **`358.98`** (`8.50`) · KO Struct **`430.72`** · KO Code **`314.10 tok/s`** |
| **Gemma 4 12B** | Uncensored (Heretic) | [`karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **V100 16GB Full-VRAM**: AR `73.18` · EN Struct **`436.39`** (`10.20`) · EN Code **`326.27`** (`7.73`) · KO Struct **`490.60`** · KO JSON **`331.85 tok/s`** |
| **Gemma 4 31B** | Official Original | [`karwin7664/VX-Gemma-4-31B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) | Mixed `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | **V100 16GB Full-VRAM**: AR `30.52` · EN Struct **`236.06`** (`13.42`) · EN Code **`128.13`** (`7.50`) · KO Code **`142.71`** (`8.50`) `tok/s` |
| **Gemma 4 31B** | Uncensored (Heretic) | [`karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) | Mixed `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | **V100 16GB Full-VRAM**: AR `30.52` · EN Struct **`235.60`** (`13.42`) · EN Code **`149.99`** (`8.79`) · KO Struct **`247.69`** · KO Code **`166.87 tok/s`** |
| **Qwen3-32B** | Official Original | [`karwin7664/VX-Qwen3-32B-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **V100 32GB (`VTQ_T4`) / 16GB (`VTQ_T3`)**: AR `32.48` · EN Struct **`221.80`** (`11.59`) · EN Code **`131.98`** (`VTQ_T3`: **`149.78`**) · KO Code **`146.70 tok/s`** |
| **Qwen3-32B** | Uncensored (Abliterated) | [`karwin7664/VX-Qwen3-32B-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **V100 16GB Full-VRAM (`VTQ_T3`)**: AR `33.88` · EN Code **`184.41`** (`9.44`) · EN Struct **`172.92`** (`8.79`) · KO Code **`147.08 tok/s`** |
| **Llama-3.3-70B** | Official Original | [`karwin7664/VX-Llama-3.3-70B-Instruct-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | **V100 32GB Full-VRAM (`0%` spill)**: AR `15.46` · EN Struct **`63.35`** (`6.89`) · EN JSON **`62.39`** (`7.08`) · KO JSON **`61.59`** · KO Code **`51.99`** (`T=0.7` EN Code **`48.50 tok/s`**) |
| **Llama-3.3-70B** | Uncensored (Abliterated) | [`karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | **V100 32GB Full-VRAM (`0%` spill)**: AR `15.41` · EN Struct **`63.36`** (`6.89`) · EN Code **`49.44`** (`5.61`) · EN JSON **`61.23`** · KO JSON **`60.84`** (`T=0.7` EN Code **`45.98 tok/s`**) |

---

## Quick Start

### 1. Download Prebuilt Release (`v0.1.3` Linux `sm_70`) or Build from Source

```bash
# Option A: Prebuilt Linux x86_64 Volta sm_70 binaries (CUDA 12.x)
curl -LO https://github.com/wjsghk7664/VoltaXceed-Dense/releases/download/v0.1.3/voltaxceed-dense-v0.1.3-linux-x86_64-sm70.tar.gz
tar -xzf voltaxceed-dense-v0.1.3-linux-x86_64-sm70.tar.gz
export VXD=./vxd

# Option B: Build from source (CUDA 12.8 / 12.9, -Werror clean)
cmake -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA_ARCH=70-real -DVXD_WERROR=ON
cmake --build build-sm70 -j
export VXD=./build-sm70/vxd

# Verify (11/11 Host Tests & 29/29 Single/TP=2 GPU Kernel Checks)
./build-sm70/vxd-host-tests
"$VXD" kcheck --device 0          # Single GPU (22/22)
"$VXD" kcheck --devices 0,1       # Dual-GPU NVLink TP=2 (29/29)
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

# 4. OpenAI-compatible Vision + Text HTTP/SSE server + Web Playground (http://localhost:8080; supports --devices 0,1)
"$VXD" serve \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf --vision-mode auto \
  --host 0.0.0.0 --port 8080 --ctx 32768 --device 0
```

---

## What's New in `v0.1.3`

- **2-GPU NVLink Tensor Parallelism (`TP=2`, `--devices 0,1`, `--tp-link auto|p2p|host`)**:
  - Zero-fence NVLink/P2P engine (`Tp2Impl`) with shared spin-wakeup `DualRankExecutor`, automatic `Host-LL8` fallback on non-P2P links, and **100% Full-VRAM execution of `All-VTQ_T5` (`16.64 GiB`, `28.37 dB`)** on `2× V100-16GB` (`11.1 GiB/GPU`, `>4.8 GiB` free per GPU).
  - **Double-Buffered Row-Scaled FP16 Prefill + 3-Way Overlap**: Overlaps `comm_stream` bidirectional P2P transfers with fused `AddPeer + PostNorm + Res + Tap + NextNorm + FWHT` and `unpack_stream` strip-0 prefetch — delivering **`2,683.4 / 2,516.7 / 2,346.8 tok/s`** at `4K / 16K / 32K` (**`2.01×` super-linear scaling** at `32K` vs `1× V100`).
- **2-GPU NVLink Sharded `DFlash-2` Drafter + Shared Sharded LM Head**:
  - Shards `w_fc`, all 5 `DFlash-2` layers, KV caches, and zero-fence NVLink Top-K + LSE merge inside **synchronized Dual-GPU CUDA Graphs**, directly sharing the target's sharded `d_output_head` (`[101024, 101024]`).
  - Cuts `DFlash-2` draft latency by **`-37% to -43%`** (`6.33 ms → 3.62–3.97 ms/round`) while eliminating the duplicate Rank 0 full head (**`-1.0 GiB` VRAM** on GPU 0; symmetric `9,780 / 9,668 MiB` usage).
- **Multi-CTA `LL16-F16` + Balanced `VTQ-QP` Split-K (`SK=2`) + Lossless AVX2 `T=0.7` Verify**:
  - Volta native 10-bit `FP16x2` (`±65504` clamp) Multi-CTA fused AllReduce with deterministic self-resetting `Tp2RowBar` (`r0r1_mm=0` bit-exact across ranks, 0 `cudaMemset`, 100% CUDA Graph safe), plus `VoltaSplitKScratch::kMaxRows = 20480` and balanced `(s * nb) / S` Split-K (`SK=2` default).
  - Lossless AVX2 FMA Cephes `expf` read-only `(max, Z)` reduction + lazy materialization in `verify_specinfer_tree_sample`, accelerating `T=0.7` `DFlash-2` by up to **`+40.2%`** (`325.63 → 456.65 tok/s` EN `structured`, `287.99 → 401.81 tok/s` KO `structured`).
- **Dense Architecture Support & Multi-GPU Converters**:
  - Added Llama-3 smoothstep RoPE scaling (`rope.scaling.type="llama3"`), planner presets (`gemma4-12b`, `gemma4-31b`, `qwen3-32b`, `llama3-70b`, `muse-glimmer-30b`), Qwen 2.5/3 & Llama-3 chat templates, multi-GPU standard-attention `VTQ`/`FITQ` converters (`tools/vtq128/convert_hf_dense_vtq.py`), auto-cuBLAS discovery (`VXD_CUDATOOLKIT_LIBDIR` + `BUILD_RPATH`), and native `sparkDash` `"items"[0]` JSON prompt loading.
  - Expanded test suites to **`vxd-host-tests` 11/11 PASS** and **`vxd kcheck --devices 4,5` 29/29 PASS (`0 failures`)**.

<details>
<summary><b><code>v0.1.2</code> Server/Tool/Vision Hardening &amp; Multi-NUMA Highlights</b></summary>

- **Muse-Glimmer 1.5 Reasoning & ATEM OpenAI Tool Calling**:
  - `MuseStreamParser` (`to=self`/`to=user`/`to=commentary`/`to=<tool>`) across both `vxd serve` and `vxd run` (eliminating thought and header leaks).
  - Full ATEM `<atem:function_calls>` OpenAI tool calling (`tools`, `tool_choice`, `role: "tool"`, streaming & non-streaming `tool_calls`, `finish_reason: "tool_calls"`).
- **HTTP Server Hardening & Full OpenAI Spec**:
  - `--api-key` auth on all routes (incl. `/chat/completions`), `data:`-only HTTP images (`--allow-local-images` opt-in), `stbi_info_from_memory` PNG-bomb guard, and localhost-only CORS.
  - 30 s socket timeouts, max-64 concurrency with joined shutdown, `poll()` + IPv6 `getaddrinfo()`, `Expect: 100-continue`, strict `Content-Length`/chunked TE, `HEAD /health`, `GET /v1/models/{id}`, `POST /v1/completions`, `include_usage`.
  - Lossless `vxd serve` defaults (`0.0 / 0.0`), full OpenAI samplers (`top_p`, `top_k`, `min_p`, penalties, `logit_bias`), and upgraded Web Playground (API key, Stop button, `auto` reasoning effort).
- **Tokenizer, JSON Schema Grammar & SpecInfer**:
  - `O(L log L)` BPE, RFC 3629 UTF-8 `U+FFFD` `StreamDecoder` & `json_escape()`, surrogate-pair decoding, and `JsonSchemaGrammar` (256B+ keys, `enum`/`const`/nullable/`$ref`/`anyOf`, recursion/cache caps).
  - Fixed `T > 0` grammar SpecInfer and shared target-bucket EWMA persistence.
- **Multi-NUMA CPU Offload, WDDM/NVML Planner & Safety**:
  - Fixed `CpuFfnPool` stripe clamping when `num_threads < numa_nodes` (`vxd kcheck` **22/22 PASS**) and `FITQ_T2/T2P5/T3` AVX2 `kBiasInt <= 30` guard.
  - Removed duplicate WDDM `-1024 MiB` deduction, added NVML PCI Bus ID matching, `--vram-margin-mb`, `mmproj` reservation, strict OOB bounds checks, `ev_embd_raw_copied` sync, and Windows UTF-8 CLI argv.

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

Placing `embed_tokens` in Host RAM (`0.00 GiB` VRAM, `O(1)` lookup) and compressing 32K KV to symmetric `INT8` fits **`All-VTQ_T4` + `DFlash-2`** 100% inside 16 GB HBM2 (`0%` offload). **`All-VTQ_T3P5`** leaves headroom to pin all **50/50 Vision layers (`VTQ_T5`, `1.15 GiB`)** in VRAM simultaneously.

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

Measured on **`2× Tesla V100-SXM2-16GB NVLink`** (`sm_70`, stock `300 W` TDP each, `NV2` NVLink, `32K` ctx, `100%` Full-VRAM, cooled **`≤58°C`** via `--cooldown-temp 58 --cooldown-sec 3`, Best-of-3 excl. warmup, zero env vars, `v0.1.3`).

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

- **Adaptive Relax (`--relax 0.30 --relax-prose 0.10`, `T=0.0`)**: EN `structured` **`545.90 tok/s`** (`E[τ]=14.17`, `rel=2`), EN `code` **`340.84 tok/s`** (`8.79`, `rel=5`), EN `prose` **`188.78 tok/s`** (`4.90`, `rel=17`), KO `prose` **`123.13 tok/s`** (`3.19`, `rel=18`).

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

---

## Verified Cooled Single V100-16GB Benchmarks

Measured on **`1× Tesla V100-SXM2-16GB`** (`sm_70`, stock `300 W` TDP, `32K` ctx, `100%` Full-VRAM, cooled **`≤58°C`** via `--cooldown-temp 58 --cooldown-sec 3`, Best-of-3 excl. warmup, `v0.1.1` baseline verified parity in `v0.1.2`).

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

`vxd` embeds a zero-dependency C++/CUDA **`Muse-Glimmer-1.5` 50-layer Vision Encoder** (`stb_image`, Lanczos-3 `smart_resize`, 2D Axial RoPE, Volta `D=96` Bidirectional FlashAttention, pixel shuffle, and `perception_emb_norm`) supporting `--image` and OpenAI `image_url` (`data:image/...;base64,...`) with **multi-turn image KV prefix reuse** and `DFlash-2`.

- **`FULL-VRAM` (`50/50` layers in HBM2)**: Auto-engaged when spare VRAM fits — verified live on a single **16 GB V100** with `All-VTQ_T3P5` + `DFlash-2` + `VTQ_T5` Vision (`651.5 MiB` free, `239.2 ms` encode, **`146.93 tok/s`** VLM Q&A).
- **`HYBRID` / `RAM-STREAM`**: On tightly packed 16 GB V100 (`4.125 bpw` + DF2 + 32K KV), pins what fits and ping-pong streams remaining layers from pinned RAM (**`0%` text eviction**, `0.00e+00` diff vs Full-VRAM).

| Vision `mmproj` | Size | Cosine vs HF (`448×336`) | Tier Parity | Verified Live V100-16GB VLM (`30B + DF2 + 32K`) |
| :--- | ---: | ---: | ---: | :--- |
| **`F16`** | `3.58 GiB` | **`0.999905`** (`MAE 0.0033`) | `0.00e+00` | `RAM-STREAM` on 16GB / `FULL-VRAM` on 32GB |
| **`VTQ_T5` (`5.125 bpw`)** ⭐ | `1.15 GiB` | **`0.937170`** (`28.36 dB`) | `0.00e+00` | **`3.6bpw` → `FULL-VRAM`, `239ms`, `146.9 tok/s`** \| **`4.1bpw` → `186.6 tok/s`, `381/399` KV hit** |
| **`VTQ_T4` (`4.125 bpw`)** | `0.93 GiB` | **`0.855389`** (`22.30 dB`) | `0.00e+00` | Auto **`FULL-VRAM (50/50)`** with spare VRAM (`0.48 s` load) |
