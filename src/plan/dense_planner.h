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
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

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

inline uint64_t compute_tp2_rank1_extra_vram_bytes(uint64_t drafter_vram_bytes,
                                                   bool dflash_sharded_tp2,
                                                   uint64_t lora_vram_bytes) noexcept {
  return (dflash_sharded_tp2 ? drafter_vram_bytes : 0ull) + lora_vram_bytes;
}

// Single-source TP=2 integer attention/KV/FFN split shared identically by `resolve_tp2_asymmetric_split()`,
// `build_split_plan()`, `build_tp2_rank_split_plans()`, and `tp2_engine.cu` (`kv0 + kv1 == n_head_kv`, P1-5).
struct Tp2LayerHeadSplit {
  int h0 = 0;
  int h1 = 0;
  int kv0 = 0;
  int kv1 = 0;
  int blk0 = 0;
  int blk1 = 0;
};

inline Tp2LayerHeadSplit compute_tp2_layer_head_split(int n_head,
                                                      int n_head_kv,
                                                      int n_ff,
                                                      double ratio0) noexcept {
  Tp2LayerHeadSplit s{};
  const double r0 = std::clamp(ratio0, 0.10, 0.90);
  if (n_head_kv >= 2) {
    s.kv0 = std::clamp(static_cast<int>(std::lround(static_cast<double>(n_head_kv) * r0)), 1, n_head_kv - 1);
    s.kv1 = n_head_kv - s.kv0;
    const int gqa = std::max(1, n_head / n_head_kv);
    if (gqa * n_head_kv == n_head) {
      s.h0 = s.kv0 * gqa;
      s.h1 = n_head - s.h0;
    } else {
      s.h0 = std::clamp(static_cast<int>(std::lround(static_cast<double>(n_head) * r0)), 1, std::max(1, n_head - 1));
      s.h1 = std::max(1, n_head - s.h0);
    }
  } else {
    s.kv0 = n_head_kv;
    s.kv1 = n_head_kv;
    s.h0 = (n_head >= 2) ? std::clamp(static_cast<int>(std::lround(static_cast<double>(n_head) * r0)), 1, n_head - 1)
                         : n_head;
    s.h1 = std::max(1, n_head - s.h0);
  }
  const int tot_blks = (n_ff + 127) / 128;
  if (tot_blks >= 2) {
    s.blk0 = std::clamp(static_cast<int>(std::lround(static_cast<double>(tot_blks) * r0)), 1, tot_blks - 1);
    s.blk1 = tot_blks - s.blk0;
  } else {
    s.blk0 = tot_blks;
    s.blk1 = tot_blks;
  }
  return s;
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

// Single source of truth for heterogeneous TP=2 asymmetric sharding shared by CLI planner and `tp2_engine.cu`.
// Mirrors VoltaXceed-Dense's exact VTQ/FITQ/Q8_0 alignment, integer GQA sharding, 8-aligned LM head
// (with optional full Rank-0 head for TP=1 DFlash sharing), exact FP16/INT8/Q4-FWHT KV cache bytes,
// replicated norms/PLE, activation workspace, TP=2 comm buffers, and per-GPU reserves.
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
                                              bool keep_r0_full_head = false);

std::string format_split_plan(const model::DenseModelSpec& model, const SplitPlan& plan);

}  // namespace axd::plan
