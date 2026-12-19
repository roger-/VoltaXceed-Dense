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

| Context Length | **`All-VTQ_T4` (`4.125 bpw`, `22.33 dB`)** | **`FITQ-128` (`3.73 bpw`)** |
|---|---:|---:|
| **`4K` (`4,096` tokens)** | **`1,260.4 tok/s`** (`3,249.9 ms`) | **`1,155.4 tok/s`** (`3,545.1 ms`) |
| **`16K` (`16,384` tokens)** | **`1,099.7 tok/s`** (`14,898.9 ms`) | **`926.0 tok/s`** (`17,692.9 ms`) |
| **`32K` (`32,768` tokens)** | **`944.6 tok/s`** (`34,689.4 ms`) | **`754.4 tok/s`** (`43,438.2 ms`) |

### 2. Decode & `DFlash-2` (`B = 16`) Speculative Decoding (`sparkDash` EN + `sparkDash-KO`, Best-of-3)

- **Pure AR (`M = 1`, `--drafter none`, `T = 0.0`)**: **`34.79 – 38.01 tok/s`** (`All-VTQ_T4 4.125 bpw`: `structured 38.01`, `code 34.92`, `prose 34.79 tok/s`, power-cool `k_vtq_qp_m1_f16dot_sm70`) and `29.05 – 30.50 tok/s` (`FITQ 3.73 bpw`).
- **Official `Muse-Glimmer-1.5` `to=self` Reasoning Default (`--reasoning-effort low|medium|high|xhigh`, default `low` = strength `8`)**: Matches Meta's official `chat_template.jinja` (`to=self` reasoning trace -> `<|eom|>` -> `to=user` response, `max=256 tok`), automatically switching to direct `to=user` on Byte-Trie JSON Schema grammar (`json_guided_c1` / `response_format: json_schema`). Pass `--reasoning-effort none` to force direct `to=user` (`EN structured 340.30`, `EN code 227.83`, `EN prose 71.99`, `KO prose 53.96 tok/s` lossless).
- **100% Strict Lossless (`--no-relax`)**: Bit-exact greedy (`T = 0.0`, race-free sequential ascending Global-KV multi-branch commit + zero-waste Volta `m8`/`m16` Top-16 free-slot tree packing) and exact multi-branch `SpecInfer` residual rejection sampling (`T = 0.7`, `KL == 0`).
- **Default Adaptive Relaxed Acceptance (`--relax 0.30 --relax-prose 0.10`, `T = 0.0`)**: Ported 1:1 from `VoltaXceed` (`VXD_ADAPTIVE_RELAX=1` + GPU Top-20 `verify_relaxed` + Hangul-aware `ProseState`), lifting `EN Prose` to **`96.69 tok/s`** (`2.78×` AR, `E[τ]=4.47`) and `KO Prose` to **`65.32 tok/s`** (`E[τ]=3.00`). Automatically disabled under `--no-relax`, `T > 0`, or active JSON Schema grammar.

| Benchmark Suite & Domain (`All-VTQ_T4`, Official `to=self` `low`, `256 tok`) | **Lossless `T=0.0`** (`E[τ]`) | **Lossless `T=0.7`** (`E[τ]`) | **Adaptive Relax `T=0.0`** (`E[τ]`, `rel`) | **Direct `to=user` Lossless `T=0.0`** (`128 tok`) |
|---|---:|---:|---:|---:|
| **`sparkDash` EN — `structured_c1`** | **`264.27 tok/s`** (`12.14`) | **`215.72 tok/s`** (`14.17`) | **`262.22 tok/s`** (`12.75`, `rel=1`) | `340.30 tok/s` (`15.88`) |
| **`sparkDash` EN — `code_c1`** | **`155.50 tok/s`** (`6.71`) | **`135.60 tok/s`** (`8.23`) | **`192.95 tok/s`** (`9.81`, `rel=3`) | `227.83 tok/s` (`10.58`) |
| **`sparkDash` EN — `json_c1` (Free)** | **`148.90 tok/s`** (`7.29`) | **`124.70 tok/s`** (`7.50`) | **`171.48 tok/s`** (`9.11`, `rel=10`) | `134.78 tok/s` (`5.77`) |
| **`sparkDash` EN — `json_guided_c1`** *(auto `to=user`)* | **`141.01 tok/s`** (`7.29`) | **`159.13 tok/s`** (`9.81`) | _(strict lossless grammar)_ | `147.68 tok/s` (`6.68`) |
| **`sparkDash` EN — `prose_c1`** | **`89.70 tok/s`** (`3.92`) | **`76.16 tok/s`** (`3.59`) | **`96.69 tok/s`** (`4.47`, `rel=14`) | `71.99 tok/s` (`2.76`) |
| **`sparkDash-KO` — `structured_c1`** | **`199.41 tok/s`** (`9.81`) | **`204.93 tok/s`** (`13.42`) | **`235.14 tok/s`** (`12.14`, `rel=1`) | `299.43 tok/s` (`15.88`) |
| **`sparkDash-KO` — `code_c1`** | **`136.20 tok/s`** (`6.54`) | **`139.62 tok/s`** (`8.23`) | **`146.06 tok/s`** (`7.50`, `rel=5`) | `173.59 tok/s` (`9.07`) |
| **`sparkDash-KO` — `json_c1` (Free)** | **`116.26 tok/s`** (`5.43`) | **`117.79 tok/s`** (`7.08`) | **`143.71 tok/s`** (`7.50`, `rel=8`) | `139.50 tok/s` (`7.47`) |
| **`sparkDash-KO` — `json_guided_c1`** *(auto `to=user`)* | **`144.13 tok/s`** (`7.73`) | **`180.64 tok/s`** (`11.59`) | _(strict lossless grammar)_ | `135.25 tok/s` (`7.47`) |
| **`sparkDash-KO` — `prose_c1`** | **`59.33 tok/s`** (`2.60`) | **`56.37 tok/s`** (`2.60`) | **`65.32 tok/s`** (`3.00`, `rel=17`) | `53.96 tok/s` (`2.19`) |

---

## Key Volta `sm_70` & Engine Architecture Features

- **Zero-Spill Native Volta `sm_70` `VTQ 1.0` Quadpair (`GGUF 64..69`) & `FITQ-SP8` (`GGUF 58..63`) Kernels**:
  - **Native `VTQ 1.0` Quadpair Super-Tiles (`[8-Row × 128-Col]`, `0` Extra VRAM Bytes, 100% `STACK:0`)**: Coupled Companded-$E_8$ trellis (`2×R_64` 4-shuffle Hadamard, `0-IMUL`, `0x6000` zero-residual Direct-HMMA, `22.33 dB` uncalibrated SQNR at `VTQ_T4` `4.125 bpw`) with `240 B` `VtqSmemCb` (`3× LDS.128` + `PRMT` selector):
    - `M = 1` Pure AR: power-cool `k_vtq_qp_m1_f16dot_sm70` (`REG:71/76, STACK:0`, `__hfma2` -> FP32 flush, `38.01 tok/s`).
    - `M = 2..8`: zero-L1-thrash SMEM-X `k_vtq_qp_tc_m8_sm70` (`REG:63/64, STACK:0, SMEM:8576 B`, `6 CTAs/SM`, `0` bank conflicts).
    - `M = 9..16`: 2-deep pipelined `k_vtq_qp_tc_m16_sm70` (`REG:80, STACK:0`, `3 CTAs/SM`, `8` `HMMA.884` ops/block/tile = `4×` fewer `HMMA` ops than non-Quadpair formats) with `3×SM` batch-invariant Split-K (`M=2` vs `M=16` diff `== 0.0f`).
  - **2-Stream Overlapped Strip-Unpack `cuBLAS` `HMMA.884` Prefill + Native Volta `m8n8k4` FlashPrefill**: `VoltaPrefillOverlapPool` overlaps `k_unpack_vtq_strip_f16` (`REG:56, STACK:0`, 256B full-sector coalesced stores) on `unpack_stream` with `libcublas.so.12` `cublasGemmEx` (`125 TFLOPS`), paired with native Volta `m8n8k4` `k_flash_prefill_m8n8k4_d128_sm70` (`REG:128, STACK:0`, `1,259 / 1,099 / 938 tok/s` at `4K / 16K / 32K`) and `k_qkv_prep_d128_fast` (`REG:32, STACK:0`).
  - **Persistent Full-VRAM CUDA Graph Capture**: Both Target Decode (`DecodeStepMeta`) and `DFlash-2` (`DFlashStepMeta`) capture reusable CUDA Graphs that persist across requests and multi-rep runs, with GPU `VTQ` row dequantization (`launch_dequant_vtq_rows_f32`), async `commit_tree_path`, and async `ingest_indexed_taps`.
  - Zero `<cuda_bf16.h>` / `__nv_bfloat16` dependency for clean `-DVXD_CUDA_ARCH=70-real` compilation on CUDA 12.8 / 12.9 (`-Werror` clean).
- **First-Class `Muse-Glimmer-1.5-30B` & `Gemma-4-31B` Support**:
  - Exact `MuseGlimmerTextNormedEmbedding` (`embed_norm` on target while preserving raw unnormalized embeddings for `DFlash-2`), multiplicative sigmoid `attn_gate`, weightless QK-Norm (`qk_scale_factor = 3.87`), `39` SWA (`W = 2048`) + `13` Global `NoPE` layers, `post_norm_eps = 1e-8`, `output_multiplier = 0.196116` + `final_logit_softcap = 20.0`, and `o200k_base` 202K Byte-BPE tokenizer + `<|start|>...<|message|>...<|eot|>` chat template.
- **Full `VoltaXceed` Speculative Decoding Suite (`DFlash-2` + Adaptive Relax + Grammar Jump)**:
  - **Native `DFlash-2` (`B = 16`) + Wide-at-Root Zero-Waste `m8`/`m16` Tile Packing**: Always runs all 5 bidirectional layers at `q_len = 16` (100% training parity), with `STACK:0` `k_topk_stage1/2` (`REG:64`) and 512-thread `k_dflash2_selector_parallel` emitting primary chain + full Selector-ranked Root Top-16 (`root_rank_tok[0..15]`, depth-2 continuations through Rank-6), Step-1 Top-8, and Step-2 Top-4 backup branches (`n_draft_head = 8` 1-pass `m8` head on confirmed low-`E[τ]` prose), paired with gentle online overconfidence calibration, zero-waste free-slot hardware tile filling, and race-free sequential ascending Global-KV multi-branch commit (`k_commit_kv_all_layers`).
  - **Adaptive Variable Relaxed Acceptance (`VXD_ADAPTIVE_RELAX=1`)**: GPU Top-20 `k_logit_softcap_topk20_stage1/2` (zero full-vocab D2H), `verify_relaxed_from_topk20` with special/EOS protection, Hangul/CJK-aware `ProseState` (`--relax 0.30 --relax-prose 0.10`, or `--no-relax` for strict lossless).
  - **100% Lossless Accelerators**: Pre-DFlash2 CPU Suffix Bypass (`VXD_DFLASH2_PRE_SUFFIX=1`), 2-token-verified PLD Tail Stabilizer + Bucket-Aware Suffix Tail Extension (`VXD_DFLASH2_SUFFIX=1`), Free-Slot Hardware-Tile Token Recycling + Rejected-Branch Carryover (`VXD_TOKEN_RECYCLING=1`), and Lossless Byte-Trie Grammar Jump-Forward (`VXD_GRAMMAR_JUMP=1`).
- **Zero-Dependency OpenAI-Compatible HTTP/SSE Server (`vxd serve`)**:
  - `/v1/chat/completions` (streaming SSE & non-streaming JSON), built-in dark-mode Web Playground (`/`), Multi-Turn Zero-Reprefill KV Prefix Reuse, `--relax` / `--no-relax`, and Byte-Trie JSON Schema Structured Outputs (`response_format: json_schema`).

## Build

```bash
# Linux (Tesla V100 sm_70 with CUDA 12.8 / 12.9):
cmake -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA_ARCH=70-real -DVXD_WERROR=ON
cmake --build build-sm70 -j

# Verify host tests (8/8) & GPU Tensor Core / VTQ / Global-KV Commit / Top-20 kernels (22/22):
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
  --model muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter none \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --device 0

# 3. Run CLI / sparkDash benchmark with DFlash-2 B=16 (official to=self low default + Adaptive Relax; pass --no-relax for 100% strict lossless):
./build-sm70/vxd run \
  --model muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 32768 --max-tokens 256 --temp 0.0 --reasoning-effort low \
  --prompt "Write a lock-free ring buffer in modern C++20:"

# 4. Launch OpenAI-compatible HTTP/SSE server + Web UI:
./build-sm70/vxd serve \
  --model muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --host 0.0.0.0 --port 8080 --ctx 32768 --device 0
```
