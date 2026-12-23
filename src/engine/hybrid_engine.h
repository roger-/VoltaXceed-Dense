#pragma once
// 3-Way + VRAM-Gated GeGLU-Sparse Overlapped Hybrid Inference Engine for AmpereXceed-Dense v0.2 (`sm_86` / `sm_80`).
//
// Executes Gemma 4 & Multi-Family Dense Transformers across:
//   1. GPU Static VRAM (All Attention + Norms + INT8/FP16 SWA-Ring & Global KV Cache + Head + Static FFN + Optional GeGLU Router)
//   2. Stream-1 Double-Buffered Async PCIe H2D DMA (Overflow FFN DMA Slice -> Ping-Pong GPU Tensor Core Execution)
//   3. Dual-NUMA Memory-Controller Pinned `vpmaddubsw` INT8-AVX2 `CpuFfnPool` (Zero-Copy Mapped Host Join + ~80 ns Spin-Doorbell)
//
// Also natively executes:
//   - Chunked Prefill (`prefill()`) streaming ALL overflow FFN slices double-buffered over PCIe H2D into
//     `sm_86` `mma.m16n8k32` INT8 IMMA Tensor Cores (`0` CPU GEMM bottleneck during prefill!).
//   - Rollback-Free Speculative Tree Verification (`evaluate_tree()` + `commit_tree_path()`, `M = 1..32` nodes).
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "engine/paged_kv.h"
#include "lora/lora_adapter.h"
#include "model/dense_model.h"
#include "plan/dense_planner.h"
#include "ref/dense_ref.h"

namespace axd::engine {

inline constexpr int kMaxSpecWindow = 32;
inline constexpr int kMaxBatchSlots = kMaxSpecWindow;  // Up to 32 concurrent KV slots for continuous batching
inline constexpr int kPrefillChunkSize = 512;

enum class TpLinkMode : int {
  Auto = 0,     // Prefer NVLink TORQ > PCIe P2P LL8 (PIX/native) > mapped host LL8
  P2P = 1,      // Require CUDA P2P (NVLink TORQ or PCIe P2P LL8); fail closed if unavailable
  Host = 2,     // Force mapped host LL8 (for ablation / non-P2P testing)
  PcieP2P = 3,  // Require direct CUDA P2P using tear-free PCIe LL8 transport
};

enum class TpCommTransport : int {
  HostMailboxLl8 = 0,
  PcieP2pLl8 = 1,
  NvLinkTorq = 2,
};

// Probes and enables all-pairs bidirectional CUDA P2P across `devices` (`W in {2, 4}`) according to `link_mode`.
// Returns true iff all-pairs P2P (`NvLinkTorq` or `PcieP2pLl8`) is active; fails closed via vx::fail() if
// `link_mode` requires P2P (`P2P` or `PcieP2P`) and peer access cannot be enabled/verified.
bool prepare_tp_p2p(std::span<const int> devices,
                    TpLinkMode link_mode,
                    TpCommTransport* out_transport = nullptr);
bool prepare_tp2_p2p(int dev0, int dev1, TpLinkMode link_mode);

struct EngineConfig {
  int device = 0;
  std::vector<int> tp_devices;  // Empty or size 1 -> single GPU (`device`); size 2 or 4 -> TP=2 / TP=4
  std::vector<float> tensor_split;  // Optional per-GPU split weights (empty = auto BW/VRAM proportional)
  TpLinkMode tp_link_mode = TpLinkMode::Auto;
  bool tp_force_host_link = false;        // Legacy alias for `TpLinkMode::Host` (merged with `tp_link_mode`)
  bool keep_full_head_on_rank0 = false;   // Keep full [0, n_vocab) LM head on rank 0 for single-GPU DFlash sharing
  bool keep_full_head_if_no_p2p = false;  // Keep full [0, n_vocab) LM head on rank 0 if P2P falls back to Host-LL8 (for DFlash fallback)
  bool tp2_dflash_sharded = false;        // True iff DFlash drafter is actually TP=2 sharded across both ranks (P1-6)
  uint64_t tp2_rank1_extra_vram_bytes = 0;       // Exact Rank-1 extra VRAM reserve (0 for rank-0-only companion drafter, P1-6)
  bool tp2_rank1_extra_vram_explicit = false;    // When true, Tp2Impl uses `tp2_rank1_extra_vram_bytes` directly
  int64_t tp2_rank1_vram_margin_bytes = -1;      // Per-rank VRAM margin for Rank 1 (`-1` = auto / use Rank 0's margin, R11 P1-3)
  uint64_t tp2_rank1_usable_vram_budget = 0;     // Verified Rank-1 usable VRAM budget from planner (0 = live query, R12 P1-3)
  uint64_t tp2_rank1_total_vram_used_bytes = 0;  // Verified Rank-1 planned total VRAM used from planner (0 = estimator, R12 P1-3)
  int dflash_tap_layer_count = 0;                // Exact DFlash `target_layer_ids.size()` (0 = conservative default 8 when drafter reserved, R13 P1-2)
  int max_context = 4096;
  int max_slots = 1;            // Concurrent KV slots in [1, kMaxBatchSlots] for multi-request continuous batching
  int cpu_threads = 0;          // 0 = auto memory-controller NUMA physical cores
  bool exact_fp32_fitq = false; // true = exact FP32 rotated FITQ on GPU & CPU, false = fast Tensor Core / dp4a + vpmaddubsw
  bool allow_imma = true;       // true = use Volta sm_70 FP16 WMMA or Ampere sm_80+ INT8 IMMA Tensor Core for M >= 8 & Prefill
  bool force_wmma_fp16 = false; // true = force Volta sm_70 FP16 WMMA Tensor Core path even on sm_80+ (for kcheck parity)
  int kv_int8_override = -1;    // -1 = follow SplitPlan.opts.kv_fp8_or_q8, 0 = force FP16 KV, 1 = force INT8 KV
  int kv_format_override = -1;  // -1 = auto, 0 = FP16, 1 = INT8, 2 = Q4-FWHT (4-bit Hadamard KV)
  int kv_pool_tokens = 0;       // 0 = auto (`max(max_context, max_context * max_slots)` or SplitPlan.kv_pool_tokens)
  const lora::LoraAdapterStack* lora_stack = nullptr;  // Optional runtime GGUF LoRA adapters (copied to GPU on init)
  bool fast_bench_init = false; // true = skip transpose re-encoding when benchmarking synthetic full-31B footprint
  uint64_t reserved_vram_after_engine = 0;  // Optional VRAM reserved for post-init modules (e.g. VisionEncoder mmproj) so prefill max_batch doesn't starve them
};

struct TreeWindow {
  // M <= kMaxSpecWindow candidate tokens. Node 0 is always the root (last unforwarded accepted token).
  // For m > 0, `parent[m]` is in `[0, m - 1]`.
  std::vector<int32_t> tokens;
  std::vector<int32_t> parent;
};

struct BatchDecodeItem {
  int32_t slot_id = 0;   // Isolated KV slot index in [0, max_slots())
  int32_t token_id = 0;  // Next token appended and evaluated at seq_len_slot(slot_id)
};

struct BatchSpecItem {
  int32_t slot_id = 0;             // Isolated KV slot index in [0, max_slots())
  const int32_t* tokens = nullptr; // Linear causal speculative chain [0..count-1] (tokens[0] = root)
  int32_t count = 0;               // >= 1; sum(count) across batch <= kMaxSpecWindow (32)
};

struct BatchSpecCommit {
  int32_t slot_id = 0;                      // Isolated KV slot index in [0, max_slots())
  const int32_t* accepted_tokens = nullptr; // Prefix tokens[0..accepted_count-1] to commit into KV
  int32_t accepted_count = 0;               // [0, item.count]
};

struct Top20Row {
  static constexpr int kK = 20;
  float vals[kK] = {};
  int32_t ids[kK] = {};
};

struct EngineStats {
  uint64_t prefill_tokens = 0;
  double prefill_ms = 0.0;
  uint64_t decode_steps = 0;
  uint64_t decode_tokens = 0;
  double decode_ms = 0.0;
  int pf_pinned_layers = 0;
  int unpacked_i8_layers = 0;
  double last_step_cpu_ms = 0.0;
  double last_step_xwait_ms = 0.0;
};

struct SharedHeadView {
  const uint8_t* d_weight = nullptr;
  uint32_t type = 0;
  size_t row_bytes = 0;
  int n_vocab = 0;
  int n_embd = 0;
  bool fitq_sp = false;
  int vocab_offset = 0;
  int local_rows = 0;
};

class DualRankExecutor;

struct MultimodalEmbedSpan {
  int token_offset = 0;             // Start index inside `prompt_tokens`
  int num_tokens = 0;               // Number of consecutive placeholder tokens to overwrite
  const float* embeds_f32 = nullptr; // Host [num_tokens, n_embd] FP32 embeddings (already perception-normed)
};

using PrefillTapCallback = std::function<void(const uint16_t* d_taps_bf16, int start_pos, int num_tokens)>;
using MultiSlotPrefillTapCallback =
    std::function<void(int slot_id, const uint16_t* d_taps_bf16, int start_pos, int num_tokens)>;

class HybridDenseEngine {
 public:
  HybridDenseEngine(const ref::RawDenseWeights& weights,
                    const plan::SplitPlan& split_plan,
                    const EngineConfig& cfg = {});
  ~HybridDenseEngine();
  HybridDenseEngine(const HybridDenseEngine&) = delete;
  HybridDenseEngine& operator=(const HybridDenseEngine&) = delete;

  void reset_kv();
  void reset_all_kv();
  void reset_kv_slot(int slot_id);
  void truncate_kv(int new_seq_len);
  void truncate_kv_slot(int slot_id, int new_seq_len);
  bool can_reuse_kv_prefix(int prefix_len) const;
  bool can_reuse_kv_prefix_slot(int slot_id, int prefix_len) const;
  int device_id() const;
  int tp_peer_device() const;
  int tp_device(int rank) const;
  int tp_world() const;
  bool tp_p2p_active() const;
  TpCommTransport tp_transport() const;
  DualRankExecutor* tp2_executor() const;
  int max_slots() const;
  int seq_len() const;
  int seq_len_slot(int slot_id) const;
  bool uses_int8_kv() const;
  int kv_format() const;        // 0 = FP16, 1 = INT8, 2 = Q4-FWHT
  KvPoolStats kv_pool_stats() const;
  int kv_pool_available_blocks() const;
  int kv_pool_additional_blocks_needed(int slot_id, int start_pos, int count) const;
  const model::DenseModelSpec& spec() const;
  const plan::SplitPlan& split_plan() const;
  const EngineStats& stats() const;

  // Chunked prefill of `prompt_tokens[0 .. N-1]` into slot 0 (or arbitrary `slot_id` via `prefill_slot`).
  // Leaves KV cache committed for all `N` tokens and returns greedy next token
  // (and optionally copies final token's `[n_vocab]` logits to `last_logits_out` if non-null).
  // Optional `mm_spans` inject pre-encoded multimodal embeddings directly into `inputs_embeds` after text embedding.
  int32_t prefill(std::span<const int32_t> prompt_tokens,
                  float* last_logits_out = nullptr,
                  std::span<const MultimodalEmbedSpan> mm_spans = {},
                  std::span<const uint64_t> block_mm_tags = {});

  int32_t prefill_slot(int slot_id,
                       std::span<const int32_t> prompt_tokens,
                       float* last_logits_out = nullptr,
                       std::span<const MultimodalEmbedSpan> mm_spans = {},
                       std::span<const uint64_t> block_mm_tags = {});

  // Incremental single-chunk prefill into `slot_id` for Chunked Prefill Interleaving (`scheduler_loop`
  // interleaves 512-token prefill chunks with active `decode_batch` steps so SSE streams never stall!).
  // When `compute_last_logits == false`, skips the LM head and returns 0.
  int32_t prefill_slot_chunk(int slot_id,
                             std::span<const int32_t> chunk_tokens,
                             bool compute_last_logits,
                             float* last_logits_out = nullptr,
                             std::span<const MultimodalEmbedSpan> mm_spans = {},
                             std::span<const uint64_t> block_mm_tags = {});

  // Zero-copy Global Paged KV Prefix-Block Sharing (+ fast on-GPU D2D SWA window copy when sliding layers exist):
  // Searches the physical Paged KV pool for finalized 16-token blocks matching `prompt_ids` and attaches them to
  // `slot_id`. Returns the number of matched prefix tokens now resident in `slot_id` (always < prompt_ids.size()).
  int try_attach_shared_prefix_slot(int slot_id,
                                    std::span<const int32_t> prompt_ids,
                                    std::span<const uint64_t> block_mm_tags = {},
                                    int swa_donor_slot = -1,
                                    int swa_donor_match_len = 0);

  // Extracts a final hidden-state embedding vector (`[n_embd]`) after `output_norm` (skipping LM head),
  // supporting mean pooling or last-token pooling and optional L2 normalization on both 1-GPU and TP=2.
  std::vector<float> extract_embeddings(std::span<const int32_t> tokens,
                                        bool mean_pool = true,
                                        bool l2_normalize = true,
                                        int slot_id = 0);

  // Single-token decode step (`M = 1`): commits `token_id` at `seq_len()`, returns greedy argmax next token,
  // and optionally copies `[n_vocab]` logits to `logits_out`.
  int32_t decode_one(int32_t token_id, float* logits_out = nullptr);

  // Multi-request batched decode step (`1 <= items.size() <= kMaxBatchSlots`, unique slot_ids):
  // Appends each item's `token_id` to its own isolated KV slot and computes all `B` next tokens in ONE
  // Tensor-Core GPU forward pass (with CUDA Graph replay on both 1-GPU and 2-GPU NVLink TP=2!).
  // Writes `argmax_out[0..B-1]` (if non-null) and optional `[B, n_vocab]` logits to `logits_out`.
  void decode_batch(std::span<const BatchDecodeItem> items,
                    int32_t* argmax_out,
                    float* logits_out = nullptr);

  // Multi-slot batched linear-chain speculative verification (`sum(item.count) <= kMaxSpecWindow = 32`):
  // Evaluates causal chains across multiple concurrent KV slots in ONE single GPU/TP=2 forward pass without
  // advancing `slot_seq_len` yet. Call `commit_batch_spec()` immediately after verifying accepted lengths.
  void evaluate_batch_spec(std::span<const BatchSpecItem> items,
                           int32_t* argmax_out,
                           float* logits_out = nullptr,
                           Top20Row* top20_out = nullptr,
                           bool capture_taps = false);

  // Commits accepted chain prefixes from the preceding `evaluate_batch_spec()` and releases any unused tail pages.
  void commit_batch_spec(std::span<const BatchSpecCommit> commits);

  // Speculative Tree Window Verification (`M = 1..32`):
  // When `top20_out != nullptr`, computes exact GPU Top-20 `(val, id)` per node (`2.5 KB` D2H, zero full-vocab D2H!).
  void evaluate_tree(const TreeWindow& tree,
                     int32_t* argmax_per_node,
                     float* logits_out = nullptr,
                     Top20Row* top20_out = nullptr);

  // Commits the accepted chain `accepted_nodes[0 .. K-1]` from the most recent `evaluate_tree()` call into canonical KV slots.
  void commit_tree_path(std::span<const int32_t> accepted_nodes);

  // Configures 0-indexed target layer exit taps (e.g. `{1, 12, 23, 35, 46, 57}` for Gemma 4 31B DFlash).
  void configure_target_taps(std::span<const int32_t> layer_ids, PrefillTapCallback on_prefill_chunk = {});
  void configure_target_taps_multi_slot(std::span<const int32_t> layer_ids,
                                        MultiSlotPrefillTapCallback on_slot_prefill_chunk = {});

  // Device pointer to `[M, num_taps * n_embd]` BF16 (`uint16_t`) concatenated hidden states from the last step.
  const uint16_t* tap_buffer_bf16() const;
  const uint16_t* tap_buffer_bf16_rank(int rank) const;
  int tap_concat_dim() const;

  // Read-only VRAM LM head view & raw host token embedding helper for zero-duplicate DFlash sharing.
  SharedHeadView shared_output_head() const;
  SharedHeadView shared_output_head_shard(int rank) const;
  void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const;

 private:
  struct Impl;
  struct Tp2Impl;
  std::unique_ptr<Impl> impl_;
  std::unique_ptr<Tp2Impl> tp2_impl_;
};

}  // namespace axd::engine
