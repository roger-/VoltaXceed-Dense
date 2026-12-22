#pragma once
// Internal bridge declaration for HybridDenseEngine's 2-GPU NVLink Tensor-Parallel (TP=2) backend (`tp2_engine.cu`).
#include <cstdint>
#include <span>

#include "engine/hybrid_engine.h"

namespace axd::engine {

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
