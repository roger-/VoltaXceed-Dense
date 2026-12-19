# VoltaXceed-Dense (`vxd`)

**VoltaXceed-Dense (`vxd`)** is a native C++20 / CUDA inference engine purpose-built to run **30B-class Dense Transformers + Block-Diffusion `DFlash-2` Speculative Decoding** on **NVIDIA Volta `sm_70` (`Tesla V100 16GB / 32GB`)**, Turing `sm_75`, and Ampere `sm_80` / `sm_86` GPUs using Hadamard-rotated **`FITQ-128`** trellis quantization.

## Highlight: Meta `Muse-Glimmer-1.5-30B` + `DFlash-2` **100% Full-VRAM** on a Single **16 GB Tesla V100 (`sm_70`)**

Standard 4-bit `Q4_K` GGUF (`14.61 GiB` text + `1.75 GiB` DFlash-2 = `16.36 GiB` before KV cache & workspace) exceeds a single 16 GB V100.
With **`FITQ-128` Recipe A** (`Attn/Head FITQ_T4` `4.125 bpw` + `FFN FITQ_T3P5` `3.625 bpw` + Host `embed_tokens` + `DFlash-2 FITQ_T3P5` + `INT8 SWA-Ring/Global KV`), the entire `27.85B` Dense Text Decoder and official `2.87B` 5-layer `DFlash-2` Drafter reside **100% inside 16 GB V100 HBM2 (`980 GB/s`) with `0.00 GiB` PCIe/CPU weight offload**:

| Component | Format / Placement | VRAM (`GiB`) |
|---|---|---:|
| `embed_tokens` (`[202048, 6656]`, untied) | `FITQ_T3P5` in Host RAM (`O(1)` 13 KB/tok lookup) | **0.00** |
| 52-Layer Gated Attention (`q, k, v, gate, o`) + `lm_head` + Norms | `FITQ_T4` (`4.125 bpw`, shared zero-copy `lm_head`) | **2.78** |
| 52-Layer SwiGLU FFN (`gate, up, down`, `19968` dim) | `FITQ_T3P5` (`3.625 bpw`, ~18.6 dB SQNR) | **8.75** |
| Official 5-Layer **`DFlash-2`** Drafter + `CandidateSelector` | `FITQ_T3P5` + `Q8_0` codebooks + FP16 SWA KV | **1.45** |
| 32K Context Target KV Cache (`16:1 GQA`, `39` SWA Ring + `13` Global NoPE) | Per-head symmetric `INT8` + `FP16` scale | **0.26** |
| Activation Workspace & Volta `HMMA.884` Strip Buffer | Volta `sm_70` WMMA FP16 + DP4A scratch | **0.51** |
| **Total on Single `Tesla V100-SXM2-16GB` (`sm_70`)** | **100% HBM2 Resident (`0.00 GiB` Offload)** | **13.50 / 15.77 GiB** |

On 8 GB – 12 GB GPUs (e.g. `RTX 3060 12GB`), `vxd` automatically engages its **3-Way Hardware Overlap Engine** (`Static VRAM || Async PCIe H2D DMA || Dual-NUMA INT8-AVX2`).

---

## Verified Single `Tesla V100-SXM2-16GB` (`sm_70`) Benchmarks (`Muse-Glimmer-1.5-30B` + `DFlash-2`)

Directly measured on **`1× Tesla V100-SXM2-16GB`** (`sm_70`, factory stock `300 W` TDP, `32K` context configured, `100%` Full-VRAM, Best-of-3 excluding warmup):

### 1. Pure Prefill Throughput (`vxd vx-prefill`, TTFT-Separated, Best-of-3)

| Context Length | Best-of-3 Latency (`ms`) | Pure Prefill Throughput (`tok/s`) |
|---|---:|---:|
| **`4K` (`4,096` tokens)** | `3,798.16` | **`1,078.4 tok/s`** |
| **`16K` (`16,384` tokens)** | `20,743.27` | **`789.8 tok/s`** |
| **`32K` (`32,768` tokens)** | `46,921.34` | **`698.4 tok/s`** |

### 2. Decode & `DFlash-2` (`B = 16`) Speculative Decoding (`sparkDash` EN + `sparkDash-KO`, Best-of-3)

All `DFlash-2` runs below are **100% Lossless** (`T = 0.0` exact token-for-token greedy match against `M = 1` target; `T = 0.7` exact sparse rejection sampling with Byte-Trie JSON Schema residual renormalization on `json_guided_c1`). Pure `M = 1` AR (`--drafter none`) runs at **`20.49 tok/s`** end-to-end (`26.22 tok/s` / `38.14 ms/tok` steady kernel speedbench).

| Benchmark Suite & Domain | **`T = 0.0` Lossless** (`tok/s`) | **`T = 0.0` `E[τ]`** | **`T = 0.7` Lossless** (`tok/s`) | **`T = 0.7` `E[τ]`** | Speedup vs `M=1` AR |
|---|---:|---:|---:|---:|---:|
| **`sparkDash` EN — `structured_c1`** | **`113.03`** | `15.88` | **`103.16`** | `15.88` | **`5.52×`** |
| **`sparkDash` EN — `code_c1` (`binary_search`)** | **`103.47`** | `14.50` | **`94.96`** | `14.50` | **`5.29×`** |
| **`sparkDash` EN — `json_c1` (Free JSON)** | **`60.33`** | `8.47` | **`71.00`** | `10.58` | **`3.47×`** |
| **`sparkDash` EN — `json_guided_c1` (Schema-Guided)** | **`59.31`** | `8.47` | **`70.98`** | `10.58` | **`3.46×`** |
| **`sparkDash` EN — `prose_c1` (Hash-Map)** | **`21.20`** | `2.95` | **`22.16`** | `3.17` | **`1.14×`** |
| **`sparkDash-KO` — `structured_c1`** | **`112.11`** | `15.88` | **`102.65`** | `15.88` | **`5.47×`** |
| **`sparkDash-KO` — `code_c1` (`binary_search`)** | **`103.04`** | `14.50` | **`83.04`** | `12.57` | **`5.27×`** |
| **`sparkDash-KO` — `json_c1` (Free JSON)** | **`60.57`** | `8.47` | **`65.86`** | `9.77` | **`3.21×`** |
| **`sparkDash-KO` — `json_guided_c1` (Schema-Guided)** | **`59.53`** | `8.47` | **`71.58`** | `10.58` | **`3.49×`** |
| **`sparkDash-KO` — `prose_c1` (Hash-Map)** | **`14.07`** | `1.95` | **`17.76`** | `2.54` | **`0.91×`** |

---

## Key Volta `sm_70` & Engine Architecture Features

- **Volta `sm_70`-Specialized `HMMA.884` Tensor Core & 4-Block Coalesced `FITQ-128` Kernels**:
  - **`k_fitq_wmma_4blk_m16_sm70` (`M = 2..16` `DFlash-2` Drafting & Verification)**: `512`-thread (`16` warps/CTA, `32` warps/SM on V100 `96 KiB` SMEM, `48` regs/thread, `STACK:0`) Split-K=16 Volta `HMMA.884` kernel where all 16 warps issue simultaneous 4-block (`232–264 B`) coalesced HBM2 bursts (`stage_fitq_bytes_warp` + `decode_4steps_smem`) and execute `16×16×16` FP16→FP32 Tensor Core accumulation.
  - **4-Block Strip-Unpacked `cuBLAS` `HMMA.884` Prefill + Zero-Spill GQA FlashAttention-2**: `k_unpack_fitq_strip_f16` unpacks 512 weights/warp via 128-bit `uint4` stores into dynamic runtime-loaded `libcublas.so.12` (`cublasGemmEx` `CUDA_R_16F -> CUDA_R_32F`, seamless fallback to built-in `128×128×32` `k_wmma_gemm_f16_sm70`), paired with `STACK:0` vectorized `64×` KV-reuse Tensor Core `k_flash_prefill_wmma_gqa`.
  - **Barrier-Free `M = 1` 4-Block `dp4a.u32.s32` GEMV**: Independent 32-warp/SM execution (`40` regs/thread, `0` CTA barriers, L1 `__ldg` activation reads).
  - Zero `<cuda_bf16.h>` / `__nv_bfloat16` dependency for clean `-DVXD_CUDA_ARCH=70-real` compilation on CUDA 12.8 / 12.9 (`-Werror` clean).
- **First-Class `Muse-Glimmer-1.5-30B` & `Gemma-4-31B` Support**:
  - Exact `MuseGlimmerTextNormedEmbedding` (`embed_norm` on target while preserving raw unnormalized embeddings for `DFlash-2`), multiplicative sigmoid `attn_gate`, weightless QK-Norm (`qk_scale_factor = 3.87`), `39` SWA (`W = 2048`) + `13` Global `NoPE` layers, `post_norm_eps = 1e-8`, `output_multiplier = 0.196116` + `final_logit_softcap = 20.0`, and `o200k_base` 202K Byte-BPE tokenizer + `<|start|>...<|message|>...<|eot|>` chat template.
- **Native `DFlash-2` (`DFlash2DraftModel`) & `DFlash v1` Block-Diffusion Speculative Decoding**:
  - Exact `GroupedDynamicCausalConv` (`prepare` / `finish` around `self_attn` & `mlp`), non-causal sliding-window attention (`W = 2048`), and two-stage GPU Top-16 + trilinear `CandidateSelector` sequential walk (`T = 0.0` exact lossless greedy & `T > 0` lossless sparse rejection sampling).
- **Zero-Dependency OpenAI-Compatible HTTP/SSE Server (`vxd serve`)**:
  - `/v1/chat/completions` (streaming SSE & non-streaming JSON), built-in dark-mode Web Playground (`/`), Multi-Turn Zero-Reprefill KV Prefix Reuse, and Byte-Trie JSON Schema Structured Outputs (`response_format: json_schema`).

## Build

```bash
# Linux (Tesla V100 sm_70 with CUDA 12.8 / 12.9):
cmake -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA_ARCH=70-real -DVXD_WERROR=ON
cmake --build build-sm70 -j

# Verify host planner/tokenizer/grammar (5/5) & GPU Tensor Core kernels (12/12):
./build-sm70/vxd-host-tests
./build-sm70/vxd kcheck --device 0
```

## Convert HuggingFace Safetensors -> `FITQ-128` GGUF

```bash
# 1. Convert Muse-Glimmer-1.5-30B (Recipe A: Attn/Head FITQ_T4 + FFN FITQ_T3P5, 12.11 GiB file / 11.53 GiB VRAM weights)
python tools/fitq128/convert_hf_muse_glimmer_fitq.py \
  /path/to/Muse-Glimmer-1.5-30B \
  muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf \
  --attn-type FITQ_T4 --ffn-type FITQ_T3P5 --head-type FITQ_T4

# 2. Convert Official DFlash-2 Drafter (Muse-Glimmer-1.5-30B-assistant, 1.23 GiB)
python tools/fitq128/convert_hf_dflash_fitq.py \
  /path/to/Muse-Glimmer-1.5-30B-assistant \
  muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf \
  --type FITQ_T3P5 --codebook-type Q8_0
```

## Run, Prefill-Bench & Serve on Tesla V100 16GB

```bash
# 1. Inspect exact V100 16GB Full-VRAM allocation ledger:
./build-sm70/vxd plan --preset muse-glimmer-30b --card v100-16g --ctx 32768

# 2. Measure TTFT-separated Pure Prefill (4K / 16K / 32K, Best-of-3):
./build-sm70/vxd vx-prefill \
  --model muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf \
  --drafter none \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --device 0

# 3. Run CLI / sparkDash benchmark with DFlash-2 B=16 speculative decoding:
./build-sm70/vxd run \
  --model muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf \
  --drafter muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf \
  --ctx 32768 --max-tokens 256 --temp 0.0 \
  --prompt "Write a lock-free ring buffer in modern C++20:"

# 4. Launch OpenAI-compatible HTTP/SSE server + Web UI:
./build-sm70/vxd serve \
  --model muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf \
  --drafter muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf \
  --host 0.0.0.0 --port 8080 --ctx 32768 --device 0
```
