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
  void truncate_kv(int new_seq_len);
  bool can_reuse_kv_prefix(int prefix_len) const;
  int device_id() const;
  int peer_device_id() const;
  bool p2p_active() const;
  DualRankExecutor* executor() const;
  int seq_len() const;
  bool uses_int8_kv() const;
  const model::DenseModelSpec& spec() const;
  const plan::SplitPlan& split_plan() const;
  const EngineStats& stats() const;

  int32_t prefill(std::span<const int32_t> prompt_tokens,
                  float* last_logits_out,
                  std::span<const MultimodalEmbedSpan> mm_spans);

  int32_t decode_one(int32_t token_id, float* logits_out);

  void evaluate_tree(const TreeWindow& tree,
                     int32_t* argmax_per_node,
                     float* logits_out,
                     Top20Row* top20_out);

  void commit_tree_path(std::span<const int32_t> accepted_nodes);

  void configure_target_taps(std::span<const int32_t> layer_ids,
                             PrefillTapCallback on_prefill_chunk);

  const uint16_t* tap_buffer_bf16() const;
  const uint16_t* tap_buffer_bf16_rank(int rank) const;
  int tap_concat_dim() const;
  SharedHeadView shared_output_head() const;
  SharedHeadView shared_output_head_shard(int rank) const;
  void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const;
};

}  // namespace axd::engine
