# VoltaXceed-Dense (`vxd`)

**VoltaXceed-Dense (`vxd`)** is a native C++20 / CUDA inference engine purpose-built to run **30B-class Dense Transformers + Block-Diffusion `DFlash-2` Speculative Decoding** on **NVIDIA Volta `sm_70` (`Tesla V100 16GB / 32GB`)**, Turing `sm_75`, and Ampere `sm_80` / `sm_86` GPUs using both **Native Volta `VTQ 1.0` Quadpair (`GGUF 64..69`, `2.125–5.125 bpw`)** and **`FITQ-128` (`GGUF 58..63`)** Hadamard-rotated trellis quantization.

## Highlight: Meta `Muse-Glimmer-1.5-30B` + `DFlash-2` **100% Full-VRAM** on a Single **16 GB Tesla V100 (`sm_70`)**

Standard 4-bit `Q4_K` GGUF (`14.61 GiB` text + `1.75 GiB` DFlash-2 = `16.36 GiB` before KV cache & workspace) exceeds a single 16 GB V100.
With **`vxd`**'s Host `embed_tokens` placement (`0.00 GiB` VRAM, `O(1)` 13 KB/tok lookup) + `INT8` SWA-Ring/Global KV cache (`0.26 GiB` @ 32K), BOTH **`All-VTQ_T4` (`4.125 bpw`, `22.31 dB` mean SQNR across all 731 text tensors)** and **`FITQ-128` (`3.73 bpw`)** fit **100% inside 16 GB V100 HBM2 (`900 GB/s`) with `0.00 GiB` PCIe/CPU weight offload**:

| Component | **`All-VTQ_T4` (`4.125 bpw`, Quality)** | **`FITQ-128` (`3.73 bpw`, Compact)** |
|---|---|---|
| `embed_tokens` (`[202048, 6656]`, untied) | `VTQ_T4` in Host RAM (**0.00 GiB** VRAM / `0.65 GiB` RAM) | `FITQ_T3P5` in Host RAM (**0.00 GiB** VRAM / `0.57 GiB` RAM) |
| 52L Gated Attention + `lm_head` + Norms | `VTQ_T4` (`22.31 dB` SQNR) — **2.78 GiB** | `FITQ_T4` (`21.6 dB` SQNR) — **2.78 GiB** |
| 52L SwiGLU FFN (`19968` dim) | `VTQ_T4` (**`22.31 dB`** SQNR, `+3.8 dB`!) — **9.96 GiB** | `FITQ_T3P5` (`18.5 dB` SQNR) — **8.75 GiB** |
| Official 5L **`DFlash-2`** + `CandidateSelector` | `VTQ_T4` + `Q8_0` codebooks — **1.62 GiB** | `FITQ_T3P5` + `Q8_0` codebooks — **1.45 GiB** |
| 32K Target KV Cache (`39` SWA + `13` Global) | Symmetric `INT8` + `FP16` scale — **0.26 GiB** | Symmetric `INT8` + `FP16` scale — **0.26 GiB** |
| Activation Workspace & Strip Buffer | Volta `sm_70` `m8n8k4` Scratch — **0.26 GiB** | Volta `sm_70` `m8n8k4` Scratch — **0.26 GiB** |
| **Total on Single `Tesla V100-SXM2-16GB`** | **14.87 / 15.51 GiB (`0.00 GiB` Offload)** | **13.51 / 15.51 GiB (`0.00 GiB` Offload)** |

On 8 GB – 12 GB GPUs (e.g. `RTX 3060 12GB`), `vxd` automatically engages its **3-Way Hardware Overlap Engine** (`Static VRAM || Async PCIe H2D DMA || Dual-NUMA INT8-AVX2`).

---

## Verified Single `Tesla V100-SXM2-16GB` (`sm_70`) Benchmarks (`Muse-Glimmer-1.5-30B` + `DFlash-2`)

Directly measured on **`1× Tesla V100-SXM2-16GB`** (`sm_70`, factory stock `300 W` TDP, `32K` context configured, `100%` Full-VRAM, Best-of-3 excluding warmup):

### 1. Pure Prefill Throughput (`vxd vx-prefill`, TTFT-Separated, Best-of-3)

| Context Length | **`All-VTQ_T4` (`4.125 bpw`, `22.31 dB`)** | **`FITQ-128` (`3.73 bpw`)** |
|---|---:|---:|
| **`4K` (`4,096` tokens)** | **`1,132.6 tok/s`** (`3,616.5 ms`) | **`1,155.4 tok/s`** (`3,545.1 ms`) |
| **`16K` (`16,384` tokens)** | **`871.7 tok/s`** (`18,795.6 ms`) | **`926.0 tok/s`** (`17,692.9 ms`) |
| **`32K` (`32,768` tokens)** | **`748.9 tok/s`** (`43,754.6 ms`) | **`754.4 tok/s`** (`43,438.2 ms`) |

### 2. Decode & `DFlash-2` (`B = 16`) Speculative Decoding (`sparkDash` EN + `sparkDash-KO`, Best-of-3)

All `DFlash-2` runs below are **100% Lossless** (`T = 0.0` exact greedy match; `T = 0.7` exact multi-branch `SpecInfer` residual rejection sampling [`KL == 0`] with Byte-Trie JSON Schema renormalization on `json_guided_c1`). Pure `M = 1` AR (`--drafter none`, `T = 0.0`) runs at **`26.36 – 28.52 tok/s`** (`All-VTQ_T4 4.125 bpw`, `31.82 tok/s` `speedbench`) and **`29.05 – 30.50 tok/s`** (`FITQ 3.73 bpw`).

| Benchmark Suite & Domain | **`VTQ_T4` `4.125 bpw` `T=0.0`** (`E[τ]`) | **`VTQ_T4` `4.125 bpw` `T=0.7`** (`E[τ]`) | **`FITQ` `3.73 bpw` `T=0.0`** (`E[τ]`) | **`FITQ` `3.73 bpw` `T=0.7`** (`E[τ]`) |
|---|---:|---:|---:|---:|
| **`sparkDash` EN — `structured_c1`** | **`290.31 tok/s`** (`15.88`) | **`211.50 tok/s`** (`15.88`) | `288.54 tok/s` (`15.88`) | `209.67 tok/s` (`15.88`) |
| **`sparkDash` EN — `code_c1`** | **`175.36 tok/s`** (`10.58`) | **`167.27 tok/s`** (`14.50`) | `239.85 tok/s` (`14.50`) | `188.45 tok/s` (`14.50`) |
| **`sparkDash` EN — `json_c1` (Free)** | **`120.57 tok/s`** (`6.68`) | **`127.60 tok/s`** (`9.07`) | `140.38 tok/s` (`7.47`) | `146.87 tok/s` (`10.58`) |
| **`sparkDash` EN — `json_guided_c1`** | **`107.09 tok/s`** (`6.35`) | **`129.34 tok/s`** (`9.77`) | `136.26 tok/s` (`7.47`) | `146.80 tok/s` (`10.58`) |
| **`sparkDash` EN — `prose_c1`** | **`63.26 tok/s`** (`3.02`) | **`60.29 tok/s`** (`3.17`) | `71.37 tok/s` (`3.34`) | `62.95 tok/s` (`3.10`) |
| **`sparkDash-KO` — `structured_c1`** | **`255.99 tok/s`** (`15.88`) | **`209.99 tok/s`** (`15.88`) | `255.39 tok/s` (`15.88`) | `208.16 tok/s` (`15.88`) |
| **`sparkDash-KO` — `code_c1`** | **`156.66 tok/s`** (`9.77`) | **`139.30 tok/s`** (`10.58`) | `231.98 tok/s` (`14.50`) | `170.66 tok/s` (`12.57`) |
| **`sparkDash-KO` — `json_c1` (Free)** | **`114.07 tok/s`** (`6.68`) | **`136.68 tok/s`** (`10.58`) | `152.90 tok/s` (`8.47`) | `138.16 tok/s` (`9.77`) |
| **`sparkDash-KO` — `json_guided_c1`** | **`111.19 tok/s`** (`6.68`) | **`139.31 tok/s`** (`9.77`) | `146.90 tok/s` (`8.47`) | `146.11 tok/s` (`10.58`) |
| **`sparkDash-KO` — `prose_c1`** | **`40.34 tok/s`** (`1.95`) | **`44.67 tok/s`** (`2.44`) | `50.02 tok/s` (`2.31`) | `45.48 tok/s` (`2.19`) |

---

## Key Volta `sm_70` & Engine Architecture Features

- **Native Volta `sm_70` `VTQ 1.0` Quadpair (`GGUF 64..69`) & `FITQ-SP8` (`GGUF 58..63`) Direct-`HMMA.884` Kernels**:
  - **Native `VTQ 1.0` Quadpair Super-Tiles (`[8-Row × 128-Col]`, `0` Extra VRAM Bytes)**: Coupled Companded-$E_8$ trellis (`2×R_64` 4-shuffle Hadamard, `0-IMUL`, `0x6000` zero-residual Direct-HMMA, `22.31 dB` uncalibrated SQNR at `VTQ_T4` `4.125 bpw`). Hybrid `k_vtq_qp_tc_m8_sm70` (Zero-SMEM `DirectRegBook` + `128 KiB` L1 + 2-deep HBM2 prefetch, `STACK:0`) and `k_vtq_qp_tc_m16_sm70` (SMEM-shared activations + 32-bank `VtqSmemLut` + 2-deep HBM2 prefetch, `8` `HMMA.884` ops/block/tile = `4×` fewer `HMMA` ops than non-Quadpair formats) with strict `M=1` vs `M=16` bit invariance (`diff == 0.0f`).
  - **`FITQ-SP8` `[8-Row × 1-Block]` Warp Super-Tiles & `k_fitq_sp_tc_sm70<FTYPE, NP>`**: Zero-weight-SMEM, 3-deep register prefetch ring, `0x6400` integer-to-FP16 `mma.sync.aligned.m8n8k4`, batch-invariant Split-K (`M=1` vs `M=16` diff `== 0.0f`), concatenated `QKVG` & `Gate+Up`, fused `RMSNorm/GLU/Gate + FWHT`, 1-launch 52-layer `commit_tree_path`, and 64-CTA parallel `float4` argmax.
  - **256B Full-Sector Coalesced Strip-Unpack `cuBLAS` `HMMA.884` Prefill + Zero-Spill GQA FlashAttention-2**: `k_unpack_vtq_strip_f16` & `k_unpack_fitq_sp_strip_f16` (`4` CTAs/SM, `STACK:0`) decode super-tiles via XOR-swizzled SMEM into 256B full-sector HBM2 burst stores (`0` L2 Read-Modify-Write) feeding `libcublas.so.12` `cublasGemmEx` (`CUDA_R_16F -> CUDA_R_32F`, with built-in `128×128×32` `k_wmma_gemm_f16_sm70` fallback) and `STACK:0` `64×` KV-reuse `k_flash_prefill_wmma_gqa`.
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

## Convert HuggingFace Safetensors -> `VTQ 1.0` (`4.125 bpw`) or `FITQ-128` GGUF

```bash
# Option A (Recommended Quality — All-VTQ_T4 4.125 bpw, 22.31 dB SQNR, 14.87/15.51 GiB Full-VRAM on V100 16GB):
python3 tools/vtq128/convert_hf_muse_glimmer_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B \
  muse_glimmer_1_5_30b_vtq_t4.gguf \
  --lib ./build-sm70/libvtq_encoder.so \
  --attn-type VTQ_T4 --ffn-type VTQ_T4 --head-type VTQ_T4 --embd-type VTQ_T4 --devices 0

python3 tools/vtq128/convert_hf_dflash_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B-assistant \
  muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --lib ./build-sm70/libvtq_encoder.so \
  --type VTQ_T4 --codebook-type Q8_0 --device 0

# Option B (Compact — FITQ-128 3.73 bpw, 13.51/15.51 GiB Full-VRAM on V100 16GB):
python3 tools/fitq128/convert_hf_muse_glimmer_fitq.py \
  /path/to/Muse-Glimmer-1.5-30B \
  muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf \
  --attn-type FITQ_T4 --ffn-type FITQ_T3P5 --head-type FITQ_T4

python3 tools/fitq128/convert_hf_dflash_fitq.py \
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
