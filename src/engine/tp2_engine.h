#pragma once
// Internal bridge declaration for HybridDenseEngine's Multi-GPU (`W in {2, 4}`) Tensor-Parallel backend (`tp2_engine.cu`).
#include <cstddef>
#include <cstdint>
#include <span>

#include "engine/hybrid_engine.h"

namespace axd::engine {

// Single-source TP=2/4 collective ring & bulk staging layout helpers.
// Shared identically by CUDA kernel headers (`gpu_tp2_nvlink.cuh`), runtime allocation/recovery
// (`tp2_engine.cu`, `dflash_drafter.cu`), and host regression tests (`test_axd_host.cpp`).
inline constexpr int kTpCommSlots = 4;
inline constexpr int kTpCommMaxLlRows = 32;
inline constexpr int kTpCommMaxRowCtas = 16;
inline constexpr size_t kTpCommTorqFlagsPerSlot =
    static_cast<size_t>(kTpCommMaxLlRows) * static_cast<size_t>(kTpCommMaxRowCtas) * 128ull;
inline constexpr int kTpCommCtaFlagStride = 16;  // 64 B cacheline per CTA flag
inline constexpr size_t kTpCommCtaFlagsU32PerSlot =
    static_cast<size_t>(kTpCommMaxLlRows) * static_cast<size_t>(kTpCommMaxRowCtas) *
    static_cast<size_t>(kTpCommCtaFlagStride);

inline constexpr size_t tp_comm_flag_slot_stride_u32(TpCommTransport transport) noexcept {
  return (transport == TpCommTransport::NvLinkTorq) ? kTpCommTorqFlagsPerSlot : kTpCommCtaFlagsU32PerSlot;
}

inline constexpr size_t tp_comm_flag_ring_bytes(size_t flag_slot_stride_u32, size_t world_mult = 1) noexcept {
  return static_cast<size_t>(kTpCommSlots) * world_mult * flag_slot_stride_u32 * sizeof(uint32_t);
}

inline constexpr size_t tp_align64(size_t bytes) noexcept {
  return (bytes + 63ull) & ~size_t(63);
}

inline constexpr size_t tp_bulk_row_bytes(int n_embd, bool peer_fp16) noexcept {
  const size_t d = (n_embd > 0) ? static_cast<size_t>(n_embd) : size_t(0);
  return peer_fp16 ? (d * sizeof(uint16_t) + sizeof(float)) : (d * sizeof(float));
}

inline constexpr size_t tp_bulk_flat_bytes(int n_rows, int n_embd, bool peer_fp16) noexcept {
  const size_t rows = (n_rows > 0) ? static_cast<size_t>(n_rows) : size_t(0);
  return rows * tp_bulk_row_bytes(n_embd, peer_fp16);
}

inline constexpr size_t tp4_bulk_quarter_stride_bytes(int n_rows, int n_embd, bool peer_fp16) noexcept {
  const size_t max_ql = (n_rows > 0) ? static_cast<size_t>((n_rows + 3) / 4) : size_t(0);
  return tp_align64(max_ql * tp_bulk_row_bytes(n_embd, peer_fp16));
}

inline constexpr size_t tp_bulk_tx_alloc_bytes(int bulk_tile_rows, int n_embd) noexcept {
  const size_t flat_fp16 = tp_bulk_flat_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/true);
  const size_t rsag4_fp16 = size_t(4) * tp4_bulk_quarter_stride_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/true);
  const size_t rsag1_fp32 = tp4_bulk_quarter_stride_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/false);
  size_t need = size_t(64);
  if (flat_fp16 > need) need = flat_fp16;
  if (rsag4_fp16 > need) need = rsag4_fp16;
  if (rsag1_fp32 > need) need = rsag1_fp32;
  return need + size_t(64);
}

inline constexpr size_t tp_bulk_rx_buf_bytes(int bulk_tile_rows, int n_embd, bool exact_fp32) noexcept {
  const size_t flat_fp32 = tp_bulk_flat_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/false);
  const size_t flat_fp16 = tp_bulk_flat_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/true);
  const size_t q_fp32 = tp4_bulk_quarter_stride_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/false);
  const size_t q_fp16 = tp4_bulk_quarter_stride_bytes(bulk_tile_rows, n_embd, /*peer_fp16=*/true);
  size_t need = size_t(64);
  if (exact_fp32) {
    if (flat_fp32 > need) need = flat_fp32;
  } else {
    const size_t half_fp32 = (flat_fp32 + size_t(1)) / size_t(2);
    if (flat_fp16 > need) need = flat_fp16;
    if (half_fp32 > need) need = half_fp32;
  }
  if (q_fp32 > need) need = q_fp32;
  if (q_fp16 > need) need = q_fp16;
  return need;
}

struct HybridDenseEngine::Tp2Impl {
  struct State;
  std::unique_ptr<State> st;

  Tp2Impl(const ref::RawDenseWeights& weights,
          const plan::SplitPlan& split_plan,
          const EngineConfig& cfg);
  ~Tp2Impl();

  void reset_kv();
  void reset_all_kv();
  void reset_kv_slot(int slot_id);
  void truncate_kv(int new_seq_len);
  void truncate_kv_slot(int slot_id, int new_seq_len);
  bool can_reuse_kv_prefix(int prefix_len) const;
  bool can_reuse_kv_prefix_slot(int slot_id, int prefix_len) const;
  int device_id() const;
  int peer_device_id() const;
  int tp_device(int rank) const;
  int tp_world() const;
  bool p2p_active() const;
  TpCommTransport tp_transport() const;
  DualRankExecutor* executor() const;
  int max_slots() const;
  int seq_len() const;
  int seq_len_slot(int slot_id) const;
  bool uses_int8_kv() const;
  int kv_format() const;
  KvPoolStats kv_pool_stats() const;
  int kv_pool_available_blocks() const;
  int kv_pool_additional_blocks_needed(int slot_id, int start_pos, int count) const;
  const model::DenseModelSpec& spec() const;
  const plan::SplitPlan& split_plan() const;
  const EngineStats& stats() const;

  int32_t prefill(std::span<const int32_t> prompt_tokens,
                  float* last_logits_out,
                  std::span<const MultimodalEmbedSpan> mm_spans,
                  std::span<const uint64_t> block_mm_tags = {});

  int32_t prefill_slot(int slot_id,
                       std::span<const int32_t> prompt_tokens,
                       float* last_logits_out,
                       std::span<const MultimodalEmbedSpan> mm_spans,
                       std::span<const uint64_t> block_mm_tags);

  int32_t prefill_slot_chunk(int slot_id,
                             std::span<const int32_t> chunk_tokens,
                             bool compute_last_logits,
                             float* last_logits_out,
                             std::span<const MultimodalEmbedSpan> mm_spans,
                             std::span<const uint64_t> block_mm_tags);

  int try_attach_shared_prefix_slot(int slot_id,
                                    std::span<const int32_t> prompt_ids,
                                    std::span<const uint64_t> block_mm_tags,
                                    int swa_donor_slot,
                                    int swa_donor_match_len);

  std::vector<float> extract_embeddings(std::span<const int32_t> tokens,
                                        bool mean_pool,
                                        bool l2_normalize,
                                        int slot_id);

  int32_t decode_one(int32_t token_id, float* logits_out);

  void decode_batch(std::span<const BatchDecodeItem> items,
                    int32_t* argmax_out,
                    float* logits_out);

  void evaluate_batch_spec(std::span<const BatchSpecItem> items,
                           int32_t* argmax_out,
                           float* logits_out,
                           Top20Row* top20_out,
                           bool capture_taps);

  void commit_batch_spec(std::span<const BatchSpecCommit> commits);

  void evaluate_tree(const TreeWindow& tree,
                     int32_t* argmax_per_node,
                     float* logits_out,
                     Top20Row* top20_out);

  void commit_tree_path(std::span<const int32_t> accepted_nodes);

  void configure_target_taps(std::span<const int32_t> layer_ids,
                             PrefillTapCallback on_prefill_chunk);

  void configure_target_taps_multi_slot(std::span<const int32_t> layer_ids,
                                        MultiSlotPrefillTapCallback on_slot_prefill_chunk);

  const uint16_t* tap_buffer_bf16() const;
  const uint16_t* tap_buffer_bf16_rank(int rank) const;
  int tap_concat_dim() const;
  SharedHeadView shared_output_head() const;
  SharedHeadView shared_output_head_shard(int rank) const;
  void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const;
};

}  // namespace axd::engine
