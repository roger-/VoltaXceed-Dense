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
| Activation Workspace & Volta `HMMA.884` Strip Buffer | Volta `sm_70` `m8n8k4` + Strip-Unpack Scratch | **0.26** |
| **Total on Single `Tesla V100-SXM2-16GB` (`sm_70`)** | **100% HBM2 Resident (`0.00 GiB` Offload)** | **13.51 / 15.51 GiB** |

On 8 GB – 12 GB GPUs (e.g. `RTX 3060 12GB`), `vxd` automatically engages its **3-Way Hardware Overlap Engine** (`Static VRAM || Async PCIe H2D DMA || Dual-NUMA INT8-AVX2`).

---

## Verified Single `Tesla V100-SXM2-16GB` (`sm_70`) Benchmarks (`Muse-Glimmer-1.5-30B` + `DFlash-2`)

Directly measured on **`1× Tesla V100-SXM2-16GB`** (`sm_70`, factory stock `300 W` TDP, `32K` context configured, `100%` Full-VRAM, Best-of-3 excluding warmup):

### 1. Pure Prefill Throughput (`vxd vx-prefill`, TTFT-Separated, Best-of-3)

| Context Length | Best-of-3 Latency (`ms`) | Pure Prefill Throughput (`tok/s`) |
|---|---:|---:|
| **`4K` (`4,096` tokens)** | `3,545.12` | **`1,155.4 tok/s`** |
| **`16K` (`16,384` tokens)** | `17,692.91` | **`926.0 tok/s`** |
| **`32K` (`32,768` tokens)** | `43,438.15` | **`754.4 tok/s`** |

### 2. Decode & `DFlash-2` (`B = 16`) Speculative Decoding (`sparkDash` EN + `sparkDash-KO`, Best-of-3)

All `DFlash-2` runs below are **100% Lossless** (`T = 0.0` exact token-for-token greedy match against `M = 1` target across multi-branch `SpecInfer` trees; `T = 0.7` exact multi-branch residual rejection sampling [`KL == 0`] with Byte-Trie JSON Schema renormalization on `json_guided_c1`). Pure `M = 1` AR (`--drafter none`, `T = 0.0`) runs at **`29.05 – 30.50 tok/s`** end-to-end.

| Benchmark Suite & Domain | **`T = 0.0` Lossless** (`tok/s`) | **`T = 0.0` `E[τ]`** | **`T = 0.7` Lossless** (`tok/s`) | **`T = 0.7` `E[τ]`** | Speedup vs `M=1` AR |
|---|---:|---:|---:|---:|---:|
| **`sparkDash` EN — `structured_c1`** | **`288.54`** | `15.88` | **`209.67`** | `15.88` | **`9.46×`** |
| **`sparkDash` EN — `code_c1` (`binary_search`)** | **`239.85`** | `14.50` | **`188.45`** | `14.50` | **`8.19×`** |
| **`sparkDash` EN — `json_c1` (Free JSON)** | **`140.38`** | `7.47` | **`146.87`** | `10.58` | **`4.82×`** |
| **`sparkDash` EN — `json_guided_c1` (Schema-Guided)** | **`136.26`** | `7.47` | **`146.80`** | `10.58` | **`4.81×`** |
| **`sparkDash` EN — `prose_c1` (Hash-Map)** | **`71.37`** | `3.34` | **`62.95`** | `3.10` | **`2.46×`** |
| **`sparkDash-KO` — `structured_c1`** | **`255.39`** | `15.88` | **`208.16`** | `15.88` | **`8.37×`** |
| **`sparkDash-KO` — `code_c1` (`binary_search`)** | **`231.98`** | `14.50` | **`170.66`** | `12.57` | **`7.92×`** |
| **`sparkDash-KO` — `json_c1` (Free JSON)** | **`152.90`** | `8.47` | **`138.16`** | `9.77` | **`5.01×`** |
| **`sparkDash-KO` — `json_guided_c1` (Schema-Guided)** | **`146.90`** | `8.47` | **`146.11`** | `10.58` | **`4.82×`** |
| **`sparkDash-KO` — `prose_c1` (Hash-Map)** | **`50.02`** | `2.31` | **`45.48`** | `2.19` | **`1.72×`** |

---

## Key Volta `sm_70` & Engine Architecture Features

- **Volta `sm_70`-Specialized `FITQ-SP8` Super-Tiles & Direct-Register `mma.sync.aligned.m8n8k4` Tensor Core Kernels**:
  - **`FITQ-SP8` `[8-Row × 1-Block]` 16B-Aligned Warp Super-Tiles (`0` Extra VRAM Bytes)**: Groups every 8 output rows × 1 128-weight block into a contiguous `8 × BB` (`272 – 656 B`) 16B-aligned super-tile (`1.00×` 32B HBM2 sector utilization, collapsing 16 scattered row streams per warp into 1 sequential stream).
  - **`k_fitq_sp_tc_sm70<FTYPE, NP>` (`M = 1..16` Decode, Drafting & Tree Verify)**: Zero-weight-SMEM, software-pipelined register prefetch ring (`kDepth = 3`), `0x6400` exact integer-to-FP16 conversion, native Volta PTX `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` (`NP = 1` for `M = 1..8` at `3` CTAs/SM, `NP = 2` for `M = 9..16` at `2` CTAs/SM, `STACK:0`), batch-invariant Split-K (`M=1` vs `M=16` diff `== 0.0f`), concatenated `QKVG` & `Gate+Up`, fused `RMSNorm/GLU/Gate + FWHT-128`, 1-launch 52-layer `commit_tree_path`, and 64-CTA parallel `float4` argmax.
  - **256B Full-Sector Coalesced Strip-Unpack `cuBLAS` `HMMA.884` Prefill + Zero-Spill GQA FlashAttention-2**: `k_unpack_fitq_sp_strip_f16` (`4` CTAs/SM, `STACK:0`) decodes `FITQ-SP8` super-tiles via XOR-swizzled SMEM into 256B full-sector HBM2 burst stores (`0` L2 Read-Modify-Write) feeding `libcublas.so.12` `cublasGemmEx` (`CUDA_R_16F -> CUDA_R_32F`, with built-in `128×128×32` `k_wmma_gemm_f16_sm70` fallback) and `STACK:0` `64×` KV-reuse `k_flash_prefill_wmma_gqa`.
  - Zero `<cuda_bf16.h>` / `__nv_bfloat16` dependency for clean `-DVXD_CUDA_ARCH=70-real` compilation on CUDA 12.8 / 12.9 (`-Werror` clean).
- **First-Class `Muse-Glimmer-1.5-30B` & `Gemma-4-31B` Support**:
  - Exact `MuseGlimmerTextNormedEmbedding` (`embed_norm` on target while preserving raw unnormalized embeddings for `DFlash-2`), multiplicative sigmoid `attn_gate`, weightless QK-Norm (`qk_scale_factor = 3.87`), `39` SWA (`W = 2048`) + `13` Global `NoPE` layers, `post_norm_eps = 1e-8`, `output_multiplier = 0.196116` + `final_logit_softcap = 20.0`, and `o200k_base` 202K Byte-BPE tokenizer + `<|start|>...<|message|>...<|eot|>` chat template.
- **Native `DFlash-2` (`DFlash2DraftModel`) + `ProseState` & Multi-Branch `SpecInfer` Lossless Tree Verification**:
  - Always executes `DFlash-2` at its native trained `B = 16` non-causal block-diffusion window (`FITQ-SP8` + Split-Q8 codebooks + full-vocab LSE `row_mass` + 512-thread parallel `k_dflash2_selector_parallel` emitting primary chain + per-position Rank-2 & root Rank-3 branches in `< 1 KiB`).
  - Live `ProseState` fence/domain detector + `TargetBucketEwma` (`R ∈ {2, 4, 8, 16}`, `NP = 1` vs `NP = 2`) chooses throughput-optimal `(B, L)` cutoffs (`gamma = 1.35` on prose, `1.12` on code/JSON) and packs unused budget slots with Rank-2/Rank-3 backup branches, verified **100% losslessly** at both `T = 0.0` (exact greedy tree walk) and `T > 0` (`SpecInfer` multi-branch residual rejection sampling, `KL == 0`).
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
