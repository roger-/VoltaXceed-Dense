#pragma once
// 3-Way + VRAM-Gated GeGLU Sparse Hybrid Split Planner for AmpereXceed-Dense v0.2 (`sm_86` / `sm_80`).
//
// Major v0.2 Speed Upgrades:
//   1. Memory-Controller NUMA Node Discovery: automatically sums ONLY local-DRAM NUMA nodes (e.g. Nodes 0 + 2 = 52.0 GB/s
//      on Threadripper 2970WX, avoiding IO-less Compute Dies 1 & 3 Infinity Fabric contention!) + `vpmaddubsw` INT8 AVX2 rate.
//   2. Tight AmpereXceed-proven 512 MiB WDDM safety margin + default INT8 KV cache + exact 2-layer DMA ping-pong sizing
//      -> rescues +1.85 GiB of extra weight VRAM on a 12 GB RTX 3060!
//   3. Sensitivity-Aware Mixed-Tier Placement: pins 100% of Global full-attention layers' FFNs in VRAM first before placing
//      Local SWA FFNs, minimizing spill bytes.
//   4. Optional VRAM-Gated GeGLU Dynamic Sparsity ("Runtime MoEification"): keeps `W_gate_cpu` (`1/3` of CPU FFN) in VRAM
//      so GPU filters active GeGLU channels and CPU only reads `up + down^T` slabs for active neurons (`~30-45%`)!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "core/ggml_types.h"
#include "model/dense_model.h"
#include "probe/probe.h"
#include "vision/vision_encoder.h"

namespace axd::plan {

struct HardwareEnvelope {
  std::string gpu_name = "NVIDIA GeForce RTX 3060 (sm_86)";
  int cc_major = 8;
  int cc_minor = 6;
  bool is_wddm = true;
  uint64_t vram_total_bytes = 12ull * 1024 * 1024 * 1024;
  uint64_t vram_free_bytes = 11500ull * 1024 * 1024;
  uint64_t host_ram_avail_bytes = 46ull * 1024 * 1024 * 1024;
  double gddr_bw_gbs = 328.0;
  double pcie_h2d_bw_gbs = 13.0;
  double cpu_avx2_bw_gbs = 50.0;   // Effective Dual-Memory-Die NUMA + vpmaddubsw INT8 AVX2 BW
  int cpu_workers = 12;
  std::vector<int> active_numa_nodes;  // Memory-controller NUMA nodes selected for striping (e.g. {0, 2} on 2970WX)
};

struct PlanOptions {
  int max_context = 8192;
  int spec_window_m = 16;
  bool kv_fp8_or_q8 = true;              // v0.2 default ON: INT8 KV (+fp16 head scale) rescues ~650+ MiB VRAM!
  bool kv_q4_fwht = false;               // 4-bit FWHT-128 KV (`--kv-q4`): ~49% smaller KV VRAM than INT8 (~74% vs FP16)!
  bool unified_global_kv = true;
  uint64_t drafter_vram_bytes = 160ull * 1024 * 1024;  // Compact 1-2L DFlash2/MTP head or 0 for Suffix/Self-Spec
  bool drafter_loaded = false;                         // True when a file drafter (DFlash/Companion) is loaded in VRAM regardless of spec_window_m
  int dflash_tap_layer_count = 0;                      // Actual DFlash target_layer_ids count (> 0 reserves non-sharded TP=2 Rank-1 base tap buffer)
  uint64_t mmproj_vram_bytes = 0;                      // Mandatory pre-FFN Vision Encoder VRAM reserve
  uint64_t mmproj_optional_vram_bytes = 0;             // Optional Vision Encoder VRAM claimed from spare VRAM AFTER text FFN
  uint64_t mmproj_offload_activation_bytes = 0;        // Extra transient vision activation headroom reserved before FFN when text already offloads
  uint64_t mmproj_post_engine_reserve_bytes = 0;       // Post-engine vision VRAM reserve (matched identically in TP2 selection & validation)
  uint64_t wddm_margin_bytes = 832ull * 1024 * 1024;   // Physical GDDR6 guard above WDDM eviction watermark!
  int64_t vram_margin_mb_override = -1;                // >= 0 overrides default WDDM/TCC safety margin (MiB)
  bool enable_pcie_dma_overlap = true;
  bool enable_cpu_avx2_overlap = true;
  // Runtime GeGLU Gate-Driven Sparsity on CPU-spilled FFN neurons (`0.0` = 100% dense lossless; e.g. `0.60` = skip 60% near-zero GeGLU channels -> keep top 40% active!):
  double cpu_geglu_skip_ratio = 0.0;
  int tp_world = 1;           // Tensor-parallel GPU count (1 = single GPU, 2 or 4 = multi-GPU TP)
  bool tp_nvlink = true;      // True when TP peers communicate over NVLink P2P
  double tp_rank_share = 0.0; // Optional asymmetric TP rank share in (0, 1); 0.0 = symmetric 1 / tp_world
  int tp_rank_index = 0;      // Rank index (0 or 1) for exact TP=2 complement head/FFN splitting (P1-5)
  bool tp_keep_full_head_on_rank0 = false;  // True ONLY when Rank 0 retains full [0, n_vocab) LM head (e.g. TP=1 DFlash on TP>1 target)
  int max_slots = 1;          // Concurrent KV cache slots for multi-request continuous batching (1..32)
  int kv_pool_tokens = 0;     // Optional dynamic Global Paged KV pool token budget (0 = max_slots * max_context)
  uint64_t lora_vram_bytes = 0;  // Per-GPU FP32 VRAM bytes for loaded LoRA adapters + scratch
  int prefill_chunk_tokens = 512;  // Baseline prefill chunk size used by both planner and engines
};

// Shared per-slot SWA ring & total KV allocation token formula used identically by planner and 1-GPU / TP=2 engines.
inline int compute_swa_ring_cap_tokens(int sliding_window, int max_context, int prefill_chunk_tokens = 512) {
  const int win = std::max(1, sliding_window);
  const int chunk = std::max(1, prefill_chunk_tokens);
  const int eff_win = (max_context > 0) ? std::min(win, max_context) : win;
  const int eff_chunk = (max_context > 0) ? std::min(chunk, max_context) : chunk;
  return std::max(1, eff_win + eff_chunk);
}

inline int compute_swa_kv_alloc_tokens(int sliding_window,
                                       int max_context,
                                       int prefill_chunk_tokens = 512,
                                       int max_spec_window = 32) {
  return compute_swa_ring_cap_tokens(sliding_window, max_context, prefill_chunk_tokens) +
         std::max(16, max_spec_window) + 8;
}

struct LayerSlicePlan {
  int layer_idx = 0;
  bool attn_in_vram = true;
  bool cpu_gate_in_vram = false;  // When true, GPU computes `GELU(W_gate_cpu * x)` and sends active channel indices to CPU!
  int total_ffn_blocks128 = 0;
  int vram_ffn_blocks128 = 0;
  int dma_ffn_blocks128 = 0;
  int cpu_ffn_blocks128 = 0;

  int vram_neurons() const { return vram_ffn_blocks128 * 128; }
  int dma_neurons() const { return dma_ffn_blocks128 * 128; }
  int cpu_neurons() const { return cpu_ffn_blocks128 * 128; }
};

struct SplitPlan {
  HardwareEnvelope hw;
  PlanOptions opts;

  uint64_t usable_vram_budget = 0;
  uint64_t kv_cache_vram_bytes = 0;
  uint64_t naive_kv_cache_bytes = 0;
  uint64_t workspace_vram_bytes = 0;
  uint64_t dma_pingpong_vram_bytes = 0;
  uint64_t drafter_vram_bytes = 0;
  uint64_t mmproj_vram_bytes = 0;

  uint64_t pinned_attn_vram_bytes = 0;
  uint64_t pinned_head_vram_bytes = 0;
  uint64_t ple_lora_vram_bytes = 0;  // FP32 PLE GPU weights + loaded LoRA adapter weights/scratch
  uint64_t static_ffn_vram_bytes = 0;
  uint64_t vram_cpu_gate_router_bytes = 0;  // VRAM used to hold `W_gate` of CPU-spilled channels for GeGLU routing
  uint64_t total_vram_used_bytes = 0;

  uint64_t host_pinned_dma_bytes = 0;
  uint64_t host_avx2_ram_bytes = 0;         // Total stored CPU FFN bytes
  uint64_t host_avx2_active_bytes = 0;      // Active CPU bytes actually read per step after GeGLU cold-neuron skip!
  uint64_t host_embd_ple_bytes = 0;

  int attn_layers_in_vram = 0;
  bool head_in_vram = true;
  double ffn_vram_ratio = 0.0;
  double ffn_dma_ratio = 0.0;
  double ffn_cpu_ratio = 0.0;

  double est_gpu_compute_ms = 0.0;
  double est_pcie_dma_ms = 0.0;
  double est_cpu_avx2_ms = 0.0;
  double est_draft_ms = 0.0;
  double est_ar_step_ms = 0.0;
  double est_verify_step_ms = 0.0;
  double est_ar_tok_s = 0.0;
  double est_spec_prose_tok_s = 0.0;
  double est_spec_code_tok_s = 0.0;
  double est_prefill_tok_s = 0.0;

  int tp_world = 1;
  bool tp_nvlink = false;
  int max_slots = 1;
  int kv_pool_tokens = 0;

  std::vector<LayerSlicePlan> layers;
};

struct VisionVramBudget {
  uint64_t mandatory_vram_bytes = 0;        // Reserved BEFORE text FFN placement
  uint64_t optional_vram_bytes = 0;         // Claimed AFTER text FFN placement (auto/hybrid spare VRAM)
  uint64_t offload_activation_bytes = 0;    // Added BEFORE text FFN placement whenever text FFN already offloads
  uint64_t post_engine_reserve = 0;         // Passed to EngineConfig::reserved_vram_after_engine
};

VisionVramBudget estimate_vision_vram_budget(uint64_t mmproj_file_bytes,
                                             vision::VisionOffloadMode mode,
                                             int explicit_vram_layers = -1,
                                             int total_vision_layers = 50);

struct GpuCandidate {
  int device_id = 0;
  std::string name;
  int cc_major = 0;
  int cc_minor = 0;
  int sm_count = 0;
  uint64_t vram_total_bytes = 0;
  uint64_t vram_free_bytes = 0;
  double hbm_bw_gbs = 0.0;
  bool is_wddm = false;
};

struct GpuPairLink {
  int dev_a = 0;
  int dev_b = 0;
  bool p2p_supported = false;
  bool p2p_atomic = false;
  bool nvlink_active = false;
  int nvlink_lanes = 0;
  double p2p_bi_gbs = 0.0;
  vx::probe::PairTopo topo = vx::probe::PairTopo::Sys;
};

struct TopologySelection {
  std::vector<int> devices;                // 1, 2, or 4 selected CUDA device indices
  int tp_world = 1;
  bool tp_p2p = false;
  bool tp_nvlink = false;
  bool tp2_asym_split = false;             // True when TP=2 selected a verified asymmetric ratio via `resolve_tp2_asymmetric_split()`
  double tp2_rank0_share = 0.5;            // Verified rank-0 weight/KV share (`dec.ratio0`) propagated to final serving plan (P1-2)
  std::string link_label = "single-gpu";   // "NVLink-P2P", "PCIe-P2P", "PCIe-Host-LL8", or "single-gpu"
  std::string reason;
};

struct ServingTopologyPlan {
  int tp_world = 1;
  bool tp_p2p = false;
  bool tp_nvlink = false;
  int max_slots = 1;           // Target KV cache concurrent slots [1..32]
  int dflash_slots = 0;        // Multi-Slot Batched DFlash-2 KV slots [0..min(max_slots, 16)]
  int batch_spec_m_cap = 32;   // Max flattened verification batch size per step (32 on Full-VRAM sm_70/sm_80+, 16 on hybrid)
  bool use_batched_spec = true;
  bool prefer_q4_kv_hint = false;
  std::string summary;
};

enum class DrafterTopologyKind {
  AutoLegacy = 0,  // Infers TP=2/TP=4 shardable DFlash when 0 < drafter_vram_tpW < drafter_vram_tp1
  None = 1,
  Companion = 2,   // Rank-0 AR Companion drafter (never shards, never needs full Rank-0 target head)
  DFlashTp1 = 3,   // Unshardable or VXD_DFLASH_TP1=1 DFlash (needs Rank-0 full head in TP=2/TP=4)
  DFlashTp2 = 4,   // Shardable at TP=2 only (shards at TP=2 with P2P; needs Rank-0 full DFlash + full head at TP=4)
  DFlashTp4 = 5,   // Shardable at TP=2 and TP=4 (shards iff effective P2P is active; else Rank-0 full DFlash + full head)
};

// Single-source classifier mapping DFlash TP=2 / TP=4 sharding eligibility into `DrafterTopologyKind`.
inline constexpr DrafterTopologyKind classify_dflash_topology_kind(bool can_shard_tp2,
                                                                   bool can_shard_tp4) noexcept {
  if (can_shard_tp2 && can_shard_tp4) return DrafterTopologyKind::DFlashTp4;
  if (can_shard_tp2) return DrafterTopologyKind::DFlashTp2;
  return DrafterTopologyKind::DFlashTp1;
}

// Unified VRAM reservation for a co-resident Companion AR drafter (weights + baseline KV/M=512 workspace).
// Used identically by `--devices auto` topology selection and final SplitPlan / engine creation.
inline constexpr uint64_t kCompanionDrafterWorkspaceReserveBytes = 256ull * 1024 * 1024;
uint64_t estimate_companion_drafter_vram_bytes(const model::DenseModelSpec& drafter_spec);

// Validates explicit `--tensor-split` weights uniformly across `plan`, `run`, `serve`, `chat`, and `tp2_engine.cu`:
//   - empty split: always valid (auto/symmetric)
//   - TP=1: rejects explicit `--tensor-split`
//   - TP=2: requires 2 positive finite weights
//   - TP=4: requires 4 equal positive finite weights (symmetric sharding)
void validate_tensor_split_for_tp_world(int tp_world,
                                        const std::vector<float>& tensor_split,
                                        std::string_view cmd_name = "vxd");

// Resolves effective DFlash slot count for auto-ctx & topology sizing identically across `run` and `serve`.
// Explicitly distinguishes pinned `--max-slots 1` / single-slot `run` (`allow_auto_slots = false`)
// from `serve --max-slots auto` (`allow_auto_slots = true, requested_max_slots <= 0`) (P1-3).
inline int resolve_effective_dflash_slots(int requested_max_slots,
                                          int requested_dflash_slots,
                                          int concurrency = 1,
                                          bool allow_auto_slots = false) {
  if (requested_dflash_slots <= 0) return 1;
  if (allow_auto_slots && requested_max_slots <= 0 && concurrency <= 1) {
    return std::clamp(requested_dflash_slots, 1, 16);
  }
  const int cap = std::clamp(std::max(1, std::max(concurrency, requested_max_slots)), 1, 16);
  return std::clamp(requested_dflash_slots, 1, cap);
}

// Single-source TP=2 rank extra VRAM reserve helpers shared between GPU candidate selection,
// auto-ctx / auto-slot probing, and final TP=2 validation (eliminating selection vs validation drift, P1-2).
inline uint64_t compute_tp2_rank0_extra_vram_bytes(uint64_t drafter_vram_bytes,
                                                   uint64_t mmproj_mandatory_bytes,
                                                   uint64_t mmproj_post_engine_reserve,
                                                   uint64_t lora_vram_bytes) noexcept {
  return drafter_vram_bytes + std::max(mmproj_mandatory_bytes, mmproj_post_engine_reserve) + lora_vram_bytes;
}

// Mandatory base-chunk (`prefill_chunk_tokens`, typically 512) DFlash target tap buffer on TP=2 Rank 1
// when using a NON-SHARDED DFlash drafter (`dflash_tap_layer_count > 0 && !dflash_sharded_tp2`):
// `estimate_dflash_vram_bytes()` reserves the base tap buffer on Rank 0 (and on Rank 1 when sharded),
// while `Tp2Impl::configure_target_taps()` allocates `d_tap_bf16` on BOTH ranks unconditionally (R14 P1-2).
inline uint64_t compute_tp2_rank1_base_tap_vram_bytes(int n_embd,
                                                      int dflash_tap_layer_count,
                                                      int prefill_chunk_tokens,
                                                      bool drafter_enabled,
                                                      bool dflash_sharded_tp2) noexcept {
  if (!drafter_enabled || dflash_sharded_tp2 || n_embd <= 0 || dflash_tap_layer_count <= 0) return 0ull;
  return static_cast<uint64_t>(std::max(1, prefill_chunk_tokens)) *
         static_cast<uint64_t>(dflash_tap_layer_count) *
         static_cast<uint64_t>(n_embd) * sizeof(uint16_t);
}

inline uint64_t compute_tp2_rank1_extra_vram_bytes(uint64_t drafter_vram_bytes,
                                                   bool dflash_sharded_tp2,
                                                   uint64_t lora_vram_bytes,
                                                   uint64_t rank1_base_tap_bytes = 0ull) noexcept {
  return (dflash_sharded_tp2 ? drafter_vram_bytes : rank1_base_tap_bytes) + lora_vram_bytes;
}

// Single-source TP=2 weight alignment + integer LM-head/attention/KV/FFN split shared identically by
// `resolve_tp2_asymmetric_split()`, `build_split_plan()`, `build_tp2_rank_split_plans()`, and `tp2_engine.cu`
// (`kv0 + kv1 == n_head_kv`, `h0 + h1 == n_head`, `ff0 + ff1 == n_ff`, `v0 + v1 == n_vocab`, P1-5/P1-6).
inline constexpr bool is_trellis128_ggml_type(uint32_t t) noexcept {
  return (t >= static_cast<uint32_t>(vx::GgmlType::FITQ_T2) &&
          t <= static_cast<uint32_t>(vx::GgmlType::VTQ_T5));
}

inline constexpr int tp2_wo_align_for_type(uint32_t t) noexcept {
  return is_trellis128_ggml_type(t) ? 128 : (t == static_cast<uint32_t>(vx::GgmlType::Q8_0) ? 32 : 1);
}

inline constexpr int tp2_ffn_unit_for_type(uint32_t t) noexcept {
  return is_trellis128_ggml_type(t) ? 128 : 32;
}

// Canonical single-precision TP=2 split ratio normalization (R10 P1-2):
// Ensures `52.25,47.75`, `209,191`, and `0.5225,0.4775` all normalize ONCE to the EXACT SAME `float`
// value used across `compute_tp2_layer_head_split()`, `compute_tp2_head_vocab_split()`,
// `resolve_tp2_asymmetric_split()`, `build_split_plan()`, `EngineConfig::tensor_split`, and `tp2_engine.cu`!
inline float canonical_tp2_ratio0(double w0, double w1) noexcept {
  if (!(w0 > 0.0) || !(w1 > 0.0) || !std::isfinite(w0) || !std::isfinite(w1)) return 0.5f;
  const double raw = std::clamp(w0 / (w0 + w1), 0.10, 0.90);
  // Quantize to 1e-6 precision BEFORE `float` conversion so equivalent weight spellings
  // (e.g. `52.25,47.75` vs `209,191` vs `0.5225,0.4775` parsed as float32) map to the EXACT same `float`!
  const double q = std::round(raw * 1000000.0) / 1000000.0;
  return std::clamp(static_cast<float>(q), 0.10f, 0.90f);
}

inline float canonical_tp2_ratio0(double r0) noexcept {
  if (!std::isfinite(r0)) return 0.5f;
  const double clamped = std::clamp(r0, 0.10, 0.90);
  const double q = std::round(clamped * 1000000.0) / 1000000.0;
  return std::clamp(static_cast<float>(q), 0.10f, 0.90f);
}

// Single-source per-GPU usable VRAM margin calculation shared by `build_split_plan()`,
// `resolve_tp2_asymmetric_split()`, `resolve_tp2_verified_split()`, and `tp2_engine.cu` (R10 P1-4).
inline uint64_t compute_effective_vram_margin_bytes(const HardwareEnvelope& hw, const PlanOptions& opts) noexcept {
  return (opts.vram_margin_mb_override >= 0)
             ? (static_cast<uint64_t>(opts.vram_margin_mb_override) * 1024ull * 1024ull)
             : (hw.is_wddm ? opts.wddm_margin_bytes : (256ull * 1024 * 1024));
}

struct Tp2VocabHeadSplit {
  int v0 = 0;
  int v1 = 0;
  double f0 = 0.5;
  double f1 = 0.5;
};

inline Tp2VocabHeadSplit compute_tp2_head_vocab_split(int n_vocab, double ratio0) noexcept {
  Tp2VocabHeadSplit s{};
  if (n_vocab <= 1) {
    s.v0 = n_vocab;
    s.v1 = n_vocab;
    s.f0 = 1.0;
    s.f1 = 1.0;
    return s;
  }
  const double r0 = static_cast<double>(canonical_tp2_ratio0(ratio0));
  const int raw_v0 = static_cast<int>(std::lround(static_cast<double>(n_vocab) * r0));
  const int aligned_v0 = ((raw_v0 + 4) / 8) * 8;
  s.v0 = (n_vocab >= 16) ? std::clamp(aligned_v0, 8, n_vocab - 8) : std::clamp(raw_v0, 1, n_vocab - 1);
  s.v1 = n_vocab - s.v0;
  s.f0 = static_cast<double>(s.v0) / static_cast<double>(n_vocab);
  s.f1 = 1.0 - s.f0;
  return s;
}

struct Tp2LayerHeadSplit {
  bool kv_sharded = false;
  int h0 = 0;
  int h1 = 0;
  int kv0 = 0;
  int kv1 = 0;
  int ffn_unit = 128;
  int blk0 = 0;
  int blk1 = 0;
  int ff0 = 0;
  int ff1 = 0;
  double attn_f0 = 0.5;
  double attn_f1 = 0.5;
  double ffn_f0 = 0.5;
  double ffn_f1 = 0.5;
};

inline Tp2LayerHeadSplit compute_tp2_layer_head_split(int n_head,
                                                      int n_head_kv,
                                                      int head_dim,
                                                      int n_ff,
                                                      int wo_align,
                                                      int ffn_unit,
                                                      double ratio0) noexcept {
  Tp2LayerHeadSplit s{};
  const double r0 = static_cast<double>(canonical_tp2_ratio0(ratio0));
  const int eff_wo_align = std::max(1, wo_align);
  const int eff_hd = std::max(1, head_dim);
  bool sharded_kv = false;
  if (n_head_kv >= 2 && n_head >= n_head_kv && (n_head % n_head_kv) == 0) {
    const int gqa_group = n_head / n_head_kv;
    int kv_unit = 1;
    while (kv_unit <= n_head_kv && ((kv_unit * gqa_group * eff_hd) % eff_wo_align) != 0) ++kv_unit;
    if (n_head_kv >= 2 * kv_unit && (n_head_kv % kv_unit) == 0) {
      int kv0 = static_cast<int>(std::lround((static_cast<double>(n_head_kv) * r0) / kv_unit)) * kv_unit;
      kv0 = std::clamp(kv0, kv_unit, n_head_kv - kv_unit);
      s.kv_sharded = true;
      s.kv0 = kv0;
      s.kv1 = n_head_kv - kv0;
      s.h0 = kv0 * gqa_group;
      s.h1 = n_head - s.h0;
      s.attn_f0 = static_cast<double>(s.kv0) / static_cast<double>(n_head_kv);
      s.attn_f1 = 1.0 - s.attn_f0;
      sharded_kv = true;
    }
  }
  if (!sharded_kv) {
    s.kv_sharded = false;
    s.kv0 = n_head_kv;
    s.kv1 = n_head_kv;
    if (n_head >= 2) {
      int h_unit = 1;
      while (h_unit <= n_head && ((h_unit * eff_hd) % eff_wo_align) != 0) ++h_unit;
      if (n_head >= 2 * h_unit && (n_head % h_unit) == 0) {
        int h0 = static_cast<int>(std::lround((static_cast<double>(n_head) * r0) / h_unit)) * h_unit;
        s.h0 = std::clamp(h0, h_unit, n_head - h_unit);
      } else {
        s.h0 = std::clamp(static_cast<int>(std::lround(static_cast<double>(n_head) * r0)), 1, n_head - 1);
      }
      s.h1 = n_head - s.h0;
      s.attn_f0 = static_cast<double>(s.h0) / static_cast<double>(n_head);
      s.attn_f1 = 1.0 - s.attn_f0;
    } else {
      s.h0 = n_head;
      s.h1 = n_head;
      s.attn_f0 = 1.0;
      s.attn_f1 = 1.0;
    }
  }
  s.ffn_unit = std::max(1, ffn_unit);
  if (n_ff >= 2 * s.ffn_unit && (n_ff % s.ffn_unit) == 0) {
    const int tot_blks = n_ff / s.ffn_unit;
    s.blk0 = std::clamp(static_cast<int>(std::lround(static_cast<double>(tot_blks) * r0)), 1, tot_blks - 1);
    s.blk1 = tot_blks - s.blk0;
    s.ff0 = s.blk0 * s.ffn_unit;
    s.ff1 = s.blk1 * s.ffn_unit;
    s.ffn_f0 = static_cast<double>(s.blk0) / static_cast<double>(tot_blks);
    s.ffn_f1 = 1.0 - s.ffn_f0;
  } else if (n_ff >= 2) {
    s.ff0 = std::clamp(static_cast<int>(std::lround(static_cast<double>(n_ff) * r0)), 1, n_ff - 1);
    s.ff1 = n_ff - s.ff0;
    s.blk0 = (s.ff0 + s.ffn_unit - 1) / s.ffn_unit;
    s.blk1 = (s.ff1 + s.ffn_unit - 1) / s.ffn_unit;
    s.ffn_f0 = static_cast<double>(s.ff0) / static_cast<double>(n_ff);
    s.ffn_f1 = 1.0 - s.ffn_f0;
  } else {
    s.ff0 = n_ff;
    s.ff1 = n_ff;
    s.blk0 = (n_ff + s.ffn_unit - 1) / s.ffn_unit;
    s.blk1 = s.blk0;
    s.ffn_f0 = 1.0;
    s.ffn_f1 = 1.0;
  }
  return s;
}

inline Tp2LayerHeadSplit compute_tp2_layer_head_split(const model::LayerSpec& ls, double ratio0) noexcept {
  return compute_tp2_layer_head_split(
      ls.n_head, ls.n_head_kv, ls.head_dim, ls.n_ff,
      tp2_wo_align_for_type(ls.layer_attn_type), tp2_ffn_unit_for_type(ls.layer_ffn_type), ratio0);
}

inline Tp2LayerHeadSplit compute_tp2_layer_head_split(int n_head,
                                                      int n_head_kv,
                                                      int n_ff,
                                                      double ratio0) noexcept {
  return compute_tp2_layer_head_split(n_head, n_head_kv, 128, n_ff, 128, 128, ratio0);
}

// Formats the planner-verified TP=2 split ratio into an explicit 2-element `EngineConfig::tensor_split`
// vector so `tp2_engine.cu` preserves the exact planner-approved split without silently reverting to 50:50 (P1-8).
inline std::vector<float> make_verified_tp2_engine_tensor_split(float ratio0) {
  const float r0 = canonical_tp2_ratio0(static_cast<double>(ratio0));
  return {r0, 1.0f - r0};
}

// Single-source context candidate ladder shared across GPU candidate selection AND final `--ctx auto`
// recommendation (descending tiers from `upper` down to `128`, clamped to `[max(128, min_required_ctx), upper]`, P1-6).
std::vector<int> build_auto_ctx_probe_ladder(int max_ctx_cap, int ctx_train, int min_required_ctx = 0);

// Automatically picks the optimal 1-GPU, 2-GPU, or 4-GPU subset from visible/candidate GPUs
// based on model VRAM fit, symmetric/asymmetric `--tensor-split` VRAM capacity, and P2P/NVLink topology.
// Optional `required_tp_world` (`0` = auto, `2` or `4` = constrained by explicit `--tensor-split` count),
// `tensor_split` (actual weights used for per-rank asymmetric TP=2 VRAM fit scoring during selection),
// `auto_ctx` (when true, evaluates unified descending feasible contexts down to `max(128, min_required_ctx)`),
// `min_required_ctx` (minimum context length required by `--prefill-only`), and
// `drafter_vram_for_ctx_tp` (optional callback recomputing per-rank DFlash VRAM at each `probe_ctx`, P1-7).
TopologySelection select_optimal_gpu_topology(
    const model::DenseModelSpec& model,
    const std::vector<GpuCandidate>& gpus,
    const std::vector<GpuPairLink>& links,
    const PlanOptions& base_opts,
    uint64_t drafter_vram_tp1 = 0,
    uint64_t drafter_vram_tp2 = 0,
    bool allow_tp2 = true,
    uint64_t lora_vram_tp2 = 0,
    DrafterTopologyKind drafter_kind = DrafterTopologyKind::AutoLegacy,
    bool tp_link_force_p2p = false,
    uint64_t drafter_vram_tp4 = 0,
    uint64_t lora_vram_tp4 = 0,
    int required_tp_world = 0,
    const std::vector<float>& tensor_split = {},
    bool auto_ctx = false,
    int min_required_ctx = 0,
    const std::function<uint64_t(int /*probe_ctx*/, int /*tp_world*/)>& drafter_vram_for_ctx_tp = {});

// Automatically sizes `max_slots`, `dflash_slots`, and `batch_spec_m_cap` according to
// GPU architecture, VRAM headroom (never sacrificing FFN VRAM residency!), and TP link topology.
// Optional `extra_slot_fit_check(cand_slots, cand_dflash_slots)` enforces exact per-GPU multi-GPU
// constraints (e.g. `resolve_tp2_asymmetric_split` / TP=4 per-GPU VRAM check) per slot candidate.
ServingTopologyPlan build_serving_topology_plan(
    const model::DenseModelSpec& model,
    const HardwareEnvelope& hw,
    const PlanOptions& base_opts,
    int requested_max_slots,
    int requested_dflash_slots,
    bool has_dflash,
    uint64_t dflash_base_vram_bytes,
    uint64_t dflash_kv_per_slot_bytes,
    bool tp_p2p_active,
    const std::function<bool(int /*cand_slots*/, int /*cand_dflash_slots*/)>& extra_slot_fit_check = {},
    const std::function<double(int /*cand_slots*/, int /*cand_dflash_slots*/)>& tp2_rank0_share_for_slots = {});

// Chooses per-slot speculative chain length `K_b` (`1..block_size`) for active batch size `B >= 2`
// so aggregate throughput increases monotonically across `B = 1..32` on any topology.
int choose_batch_spec_window(int active_batch_size,
                             const ServingTopologyPlan& topo,
                             int drafter_block_size,
                             bool slot_has_dflash,
                             bool slot_has_suffix_hit);

HardwareEnvelope envelope_from_probe(const vx::probe::Result& pr, int gpu_idx = 0);
HardwareEnvelope make_preset_card(std::string_view card_slug);
// Derives the remaining Rank-0 VRAM envelope available for a co-resident Companion Drafter after the target model
// is placed (preserving the target's `drafter_vram_bytes` reservation for the companion and preventing stale
// full-card `max_batch=4096` workspace over-allocation OOMs on tight 16 GB TP=2 / 32 GB 1-GPU setups).
HardwareEnvelope remaining_vram_envelope_for_companion(const HardwareEnvelope& base_hw,
                                                       const SplitPlan& target_plan);
SplitPlan build_split_plan(const model::DenseModelSpec& model, const HardwareEnvelope& hw, const PlanOptions& opts);
// Recommends the largest clean power-of-2 context length (`--ctx auto`) that fits VRAM cleanly without OOM.
// Optional `min_required_ctx` ensures exact minimum targets (e.g. `--prefill-only 65536`) are evaluated directly.
int recommend_auto_context_length(const model::DenseModelSpec& model,
                                  const HardwareEnvelope& hw,
                                  const PlanOptions& base_opts,
                                  const std::function<uint64_t(int)>& drafter_vram_for_ctx = {},
                                  int preferred_cap = 131072,
                                  const std::function<bool(int)>& extra_fit_check = {},
                                  int min_required_ctx = 0,
                                  const std::function<double(int)>& tp2_rank0_share_for_ctx = {});

struct Tp2KvLayout {
  int page_size = 16;
  int total_global_blocks = 0;
  int global_scratch_base = 0;
  int glob_kv_cap_tokens = 0;     // Exact global KV token rows per global layer (paged blocks + spec scratch)
  int max_swa_win = 0;
  int max_swa_kv_cap_tokens = 0;  // Max per-layer SWA KV token rows across all slots
};

// Single source of truth for VoltaXceed-Dense TP=2 Paged Global KV + per-slot SWA ring capacities
// shared identically by `dense_planner.cpp`, `tp2_engine.cu`, and `axd_main.cpp`.
Tp2KvLayout compute_tp2_kv_layout(const model::DenseModelSpec& model,
                                  int max_context,
                                  int max_slots,
                                  int kv_pool_tokens = 0,
                                  int max_batch = 512,
                                  int max_spec_window = 32);

struct Tp2SplitDecision {
  float ratio0 = 0.5f;          // Exact split ratio [0.10, 0.90] for GPU0 (GPU1 gets 1 - ratio0)
  uint64_t est_gpu0_bytes = 0;  // Estimated GPU0 total VRAM (sharded weights + KV + workspace + extra)
  uint64_t est_gpu1_bytes = 0;  // Estimated GPU1 total VRAM (sharded weights + KV + workspace + extra)
  bool fits_both_gpus = true;
};

struct Tp2RankSplitPlans {
  SplitPlan rank0;
  SplitPlan rank1;
  double ratio0 = 0.5;
  bool asymmetric = false;
};

// Single-source TP=2 per-rank `SplitPlan` builder shared between `select_optimal_gpu_topology()` and
// final serving/run/chat validation (`axd_main.cpp`), ensuring both stages evaluate the EXACT verified
// `ratio0` on Rank 0 (with Rank-0 drafter/vision/head reserves) and `1 - ratio0` on Rank 1 (with Rank-1
// reserves only) rather than recomputing conflicting raw free-VRAM ratios (P1-2).
Tp2RankSplitPlans build_tp2_rank_split_plans(const model::DenseModelSpec& model,
                                             const HardwareEnvelope& hw0,
                                             const HardwareEnvelope& hw1,
                                             const PlanOptions& rank0_opts,
                                             double ratio0,
                                             bool asymmetric,
                                             bool dflash_sharded_tp2);

// Single-source TP=2 split search & dual-rank budget verifier shared across GPU candidate selection,
// `vxd plan`, `--ctx auto`, `--max-slots auto`, and final serving validation (P1-4, P1-5, P1-6, P1-7):
// evaluates candidate ratios directly through `build_tp2_rank_split_plans()` using real per-rank
// `--vram-margin-mb` / WDDM budgets and Rank-0/Rank-1 reserves (no 512 MiB-only blind spot, no 1% snap!).
struct Tp2VerifiedSplit {
  Tp2SplitDecision decision;
  Tp2RankSplitPlans plans;
  bool has_plans = false;
};

Tp2VerifiedSplit resolve_tp2_verified_split(const model::DenseModelSpec& model,
                                            const HardwareEnvelope& hw0,
                                            const HardwareEnvelope& hw1,
                                            const PlanOptions& rank0_opts,
                                            const std::vector<float>& user_split,
                                            bool dflash_sharded_tp2);

// Single source of truth for heterogeneous TP=2 asymmetric sharding shared by CLI planner and `tp2_engine.cu`.
// Uses the EXACT SAME aligned head/KV/FFN/LM-head splits, KV cache sizing, workspace formula, and per-rank
// VRAM margins (`vram_margin0_bytes`, `vram_margin1_bytes`) as `build_split_plan()` so planner and CUDA engine
// agree 100% on every split and heterogeneous GPU pair (R11 P1-1, P1-2, P1-3).
Tp2SplitDecision resolve_tp2_asymmetric_split(const model::DenseModelSpec& model,
                                              int max_context,
                                              int kv_fmt,
                                              int max_slots,
                                              uint64_t gpu0_free_bytes,
                                              double gpu0_bw_gbs,
                                              uint64_t gpu1_free_bytes,
                                              double gpu1_bw_gbs,
                                              const std::vector<float>& user_split = {},
                                              uint64_t gpu0_extra_reserve = 0,
                                              uint64_t gpu1_extra_reserve = 0,
                                              int kv_pool_tokens = 0,
                                              bool keep_r0_full_head = false,
                                              int64_t vram_margin0_bytes = -1,
                                              int64_t vram_margin1_bytes = -1,
                                              int prefill_chunk_tokens = 512,
                                              int spec_window_m = 32);

// Single-source TP=2 activation + logits + global-KV-scratch + TP-P2P + PLE workspace calculation
// shared between `build_split_plan()` and `compute_tp2_pair_vram_bytes()` (eliminates workspace formula drift, R12 P2).
inline uint64_t compute_dense_base_workspace_bytes(int n_embd,
                                                   int max_q_local,
                                                   int max_kv_local,
                                                   int max_ff_local,
                                                   bool any_attn_gate,
                                                   int vocab_local,
                                                   uint64_t glob_scratch_kv_bytes,
                                                   int tp_world,
                                                   int prefill_chunk_tokens,
                                                   int spec_window_m,
                                                   int n_layer,
                                                   int ple_dim,
                                                   uint64_t bytes_ple_vram) noexcept {
  const uint64_t mb_ws = static_cast<uint64_t>(std::max(1, prefill_chunk_tokens));
  const int max_k_local = std::max({n_embd, max_q_local, max_ff_local});
  const uint64_t max_nb128_local = static_cast<uint64_t>((max_k_local + 127) / 128);
  const uint64_t act_ws_bytes =
      mb_ws * (4ull * static_cast<uint64_t>(n_embd) * sizeof(float) +
               static_cast<uint64_t>(any_attn_gate ? 3 : 2) * static_cast<uint64_t>(max_q_local) * sizeof(float) +
               2ull * static_cast<uint64_t>(max_kv_local) * sizeof(float) +
               2ull * static_cast<uint64_t>(max_ff_local) * sizeof(float) +
               max_nb128_local * 128ull * 2ull /* d_x_rot_f16 */ +
               2ull * sizeof(int32_t));
  const uint64_t logits_ws_bytes =
      static_cast<uint64_t>(std::max(32, spec_window_m)) * static_cast<uint64_t>(vocab_local) * sizeof(float);
  const uint64_t tp_p2p_ws = (tp_world >= 4) ? (96ull * 1024 * 1024) : ((tp_world > 1) ? (64ull * 1024 * 1024) : 0ull);
  const uint64_t ple_ws_bytes =
      (ple_dim > 0 && bytes_ple_vram > 0)
          ? (mb_ws *
             (2ull * static_cast<uint64_t>(n_layer) * static_cast<uint64_t>(ple_dim) +
              static_cast<uint64_t>(ple_dim)) * sizeof(float))
          : 0ull;
  return std::max<uint64_t>(264ull * 1024 * 1024,
                            act_ws_bytes + logits_ws_bytes + glob_scratch_kv_bytes + 64ull * 1024 * 1024) +
         tp_p2p_ws + ple_ws_bytes;
}

// Single-source per-token DFlash target tap buffer size (`target_layer_ids.size() * n_embd * sizeof(bf16)`):
// `Tp2Impl::configure_target_taps()` allocates `d_tap_bf16` on ALL TP ranks regardless of `tp2_dflash_sharded`,
// so BOTH Rank 0 and Rank 1 MUST include this exact tap footprint during prefill batch promotion (R13 P1-2).
inline uint64_t compute_tp2_tap_bytes_per_tok(int n_embd,
                                              int tap_layer_count,
                                              bool drafter_enabled) noexcept {
  if (!drafter_enabled || n_embd <= 0) return 0ull;
  const uint64_t n_taps = static_cast<uint64_t>((tap_layer_count > 0) ? tap_layer_count : 8);
  return n_taps * static_cast<uint64_t>(n_embd) * sizeof(uint16_t);
}

// Single-source per-rank TP=2 prefill batch promotion calculator shared by `tp2_engine.cu` and host unit tests
// (R12 P1-3): checks EACH rank independently against THAT rank's own planned + live VRAM headroom & margin so
// an asymmetric split like `24.5:75.5` (where Rank 0 has 10.3 GiB free but Rank 1 only has 28 MiB free) NEVER
// expands `max_batch` into Rank 1 OOM!
struct Tp2PrefillBatchRankInputs {
  uint64_t planned_usable_bytes = 0;
  uint64_t planned_used_bytes = 0;
  uint64_t live_free_bytes = 0;     // 0 = unavailable / use planned headroom only
  uint64_t margin_bytes = 0;
  uint64_t extra_post_reserve_bytes = 0;
  uint64_t act_bytes_per_tok = 0;
  uint64_t tap_bytes_per_tok = 0;
  uint64_t extra_wmma_unpack_bytes = 0;
};

inline uint64_t compute_tp2_rank_prefill_spare_bytes(const Tp2PrefillBatchRankInputs& r) noexcept {
  const uint64_t plan_spare =
      (r.planned_usable_bytes > r.planned_used_bytes) ? (r.planned_usable_bytes - r.planned_used_bytes) : 0ull;
  uint64_t raw_spare = plan_spare;
  if (r.live_free_bytes > 0) {
    const uint64_t live_usable =
        (r.live_free_bytes > r.margin_bytes) ? (r.live_free_bytes - r.margin_bytes) : (r.live_free_bytes / 2);
    const uint64_t live_spare = (live_usable > r.planned_used_bytes) ? (live_usable - r.planned_used_bytes) : 0ull;
    raw_spare = (r.planned_usable_bytes > 0) ? std::min(plan_spare, live_spare) : live_spare;
  }
  return (raw_spare > r.extra_post_reserve_bytes) ? (raw_spare - r.extra_post_reserve_bytes) : 0ull;
}

inline int select_tp2_prefill_max_batch(int base_chunk,
                                        int max_batch_cap,
                                        int max_context,
                                        const Tp2PrefillBatchRankInputs& rank0,
                                        const Tp2PrefillBatchRankInputs& rank1,
                                        const std::function<std::pair<uint64_t, uint64_t>(int /*eff_cand*/)>& swa_extra_for_cand = {},
                                        uint64_t safety_cushion_bytes = 256ull * 1024 * 1024) {
  int max_batch = std::min(base_chunk, max_batch_cap);
  const uint64_t spare0 = compute_tp2_rank_prefill_spare_bytes(rank0);
  const uint64_t spare1 = compute_tp2_rank_prefill_spare_bytes(rank1);
  for (int cand : {4096, 2048, 1024}) {
    const int eff_cand = std::min({cand, max_batch_cap, std::max(base_chunk, max_context)});
    if (eff_cand <= max_batch) continue;
    const uint64_t extra_toks = static_cast<uint64_t>(eff_cand - base_chunk);
    uint64_t swa0 = 0, swa1 = 0;
    if (swa_extra_for_cand) {
      const auto p = swa_extra_for_cand(eff_cand);
      swa0 = p.first;
      swa1 = p.second;
    }
    const uint64_t need0 =
        swa0 + extra_toks * (rank0.act_bytes_per_tok + rank0.tap_bytes_per_tok) +
        rank0.extra_wmma_unpack_bytes + safety_cushion_bytes;
    const uint64_t need1 =
        swa1 + extra_toks * (rank1.act_bytes_per_tok + rank1.tap_bytes_per_tok) +
        rank1.extra_wmma_unpack_bytes + safety_cushion_bytes;
    if (spare0 >= need0 && spare1 >= need1) {
      max_batch = eff_cand;
      break;
    }
  }
  return max_batch;
}

// Shared mandatory SplitPlan residency invariant check (matches `hybrid_engine.cu` / `tp2_engine.cu` / `tp4_engine.cu`!).
// Enforces full Attention + LM-head + requested drafter residency on ALL `tp_world`, plus 100% FFN VRAM on `tp_world > 1`.
void validate_final_split_plan_or_fail(const model::DenseModelSpec& mspec,
                                       const SplitPlan& splan,
                                       const PlanOptions& popts,
                                       std::string_view cmd_name);

std::string format_split_plan(const model::DenseModelSpec& model, const SplitPlan& plan);

}  // namespace axd::plan
