#pragma once
// Native Volta `sm_70` / Turing `sm_75` / Ampere `sm_86` GPU Block-Diffusion Speculative Drafter
// (`DFlashDraftModel` & `DFlash2DraftModel`) for VoltaXceed-Dense (`vxd`).
//
// Volta `sm_70` optimizations ported from VoltaXceed:
//   - Matrix-level Split-Plane (`FITQ-SP`) + native `mma.sync.aligned.m8n8k4` (`0` weight SMEM, `0` extra VRAM)
//   - Concatenated `WKV` (`[wk; wv]`) & `GateUp` (`[ffn_gate; ffn_up]`) + fused `RMSNorm/SwiGLU + FWHT128`
//   - 16-byte aligned Split-Q8 `CandidateSelector` codebooks + 512-thread (`16`-warp) parallel trilinear scorer
//   - Full-vocab log-sum-exp `row_mass` (`Z_top16 / Z_full`) calibration + multi-branch Rank-2/Rank-3 continuations
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "engine/hybrid_engine.h"
#include "gguf/gguf.h"

namespace axd::spec {

struct DFlashSpec {
  std::string name;
  int n_layer = 5;
  int n_embd = 6656;
  int n_ff = 19968;
  int n_head = 32;
  int n_head_kv = 8;
  int head_dim = 128;
  int block_size = 16;
  int32_t mask_token_id = 201818;
  std::vector<int32_t> target_layer_ids;
  std::vector<bool> layer_is_sliding;
  std::vector<bool> layer_is_causal;
  float rms_eps = 1e-5f;
  float rope_base = 500000.0f;
  int sliding_window = 2048;
  float final_logit_softcap = 0.0f;
  float input_embedding_scale = 0.0f;
  float output_multiplier = 1.0f;

  // DFlash-2 extensions (`GroupedDynamicCausalConv` + `CandidateSelector`)
  bool is_dflash2 = false;
  int conv_kernel_size = 0;   // 2 on DFlash-2
  int conv_group_size = 0;    // 16 on DFlash-2
  int selector_rank = 0;      // 256 on DFlash-2
  int selector_top_k = 0;     // 16 on DFlash-2

  int q_dim() const { return n_head * head_dim; }
  int kv_dim() const { return n_head_kv * head_dim; }
  int concat_tap_dim() const { return static_cast<int>(target_layer_ids.size()) * n_embd; }
  int conv_groups() const { return (conv_group_size > 0) ? (n_embd / conv_group_size) : 0; }
  int conv_proj_dim() const { return 2 * conv_kernel_size * conv_groups(); }
};

// Rich calibrated multi-branch proposal emitted by the 512-thread DFlash-2 parallel CandidateSelector (< 1 KiB D2H).
struct DFlashProposal {
  static constexpr int kMaxDraft = engine::kMaxSpecWindow - 1;  // 31
  int32_t n_draft = 0;

  // Primary chain (`0 .. n_draft - 1`) + `Z_full`-calibrated confidence probabilities
  int32_t toks[kMaxDraft] = {};
  float probs[kMaxDraft] = {};

  // Per-position Rank-2 backup fork + up to 2-step trilinear-conditioned continuations
  int32_t alt_tok[kMaxDraft] = {};
  float alt_prob[kMaxDraft] = {};
  int32_t alt_cont1[kMaxDraft] = {};
  float alt_cont1_prob[kMaxDraft] = {};
  int32_t alt_cont2[kMaxDraft] = {};
  float alt_cont2_prob[kMaxDraft] = {};

  // Full Selector-ranked Root (`pos = 0`) Top-16, Step-1 (`pos = 1`) Top-8 & Step-2 (`pos = 2`) Top-4 candidates
  // plus depth-2 trilinear continuations for Root Rank-3..6 (zero-cost Volta `m8` / `m16` Prose tile packing!).
  static constexpr int kRootTopK = 16;
  static constexpr int kStep1TopK = 8;
  static constexpr int kStep2TopK = 4;
  int32_t root_rank_tok[kRootTopK] = {};
  float root_rank_prob[kRootTopK] = {};
  int32_t root_rank_cont1[8] = {};
  float root_rank_cont1_prob[8] = {};
  int32_t step1_rank_tok[kStep1TopK] = {};
  float step1_rank_prob[kStep1TopK] = {};
  int32_t step2_rank_tok[kStep2TopK] = {};
  float step2_rank_prob[kStep2TopK] = {};
};

struct BatchTapIngestItem {
  int32_t slot_id = 0;  // DFlash KV slot in [0, max_slots())
  int32_t tap_row = 0;  // Source row index inside target engine's d_tap_bf16
  int32_t pos = 0;      // Sequence position to write into DFlash KV
};

struct BatchDraftItem {
  int32_t slot_id = 0;      // DFlash KV slot in [0, max_slots())
  int32_t root_token = 0;   // Root accepted token at position committed_len_slot(slot_id)
  int32_t verify_size = 2;  // Total block length in [2, block_size()] (drafts verify_size - 1 tokens)
  float temperature = 0.0f;
  uint64_t rng_seed = 0;
};

// Single-source TP=2/4 DFlash sharding eligibility check (pure host-safe, shared by planner/CLI/runtime/tests).
inline bool can_shard_dflash_spec_tp(const DFlashSpec& s, int tp_world) noexcept {
  if (tp_world != 2 && tp_world != 4) return false;
  if (s.n_layer <= 0 || s.n_layer > 511) return false;
  if (s.n_embd <= 0 || (s.n_embd % 128) != 0) return false;
  if (s.n_head < tp_world || (s.n_head % tp_world) != 0) return false;
  if (s.n_head_kv < tp_world || (s.n_head_kv % tp_world) != 0) return false;
  if (((s.n_head / tp_world) * s.head_dim) % 128 != 0) return false;
  if (s.n_ff < tp_world * 128 || (s.n_ff % 128) != 0) return false;
  if (s.concat_tap_dim() < tp_world * 128 || (s.concat_tap_dim() % 128) != 0) return false;
  return true;
}

bool is_dflash_gguf(const vx::gguf::ModelFiles& mf);
bool is_dflash_tp1_forced();
bool can_shard_dflash_tp(const vx::gguf::ModelFiles& mf, int tp_world);
bool should_shard_dflash_tp(const vx::gguf::ModelFiles& mf, int tp_world, bool tp_p2p_active);
bool can_shard_dflash_tp2(const vx::gguf::ModelFiles& mf);
uint64_t estimate_dflash_kv_per_slot_bytes(const vx::gguf::ModelFiles& mf, int max_context, int tp_world = 1);
uint64_t estimate_dflash_vram_bytes(const vx::gguf::ModelFiles& mf, int max_context, int tp_world = 1, int max_slots = 1);

class DFlashDrafter {
 public:
  DFlashDrafter(const vx::gguf::ModelFiles& mf,
                engine::HybridDenseEngine& target,
                int device = 0,
                int max_context = 4096,
                int max_slots = 1);
  ~DFlashDrafter();
  DFlashDrafter(const DFlashDrafter&) = delete;
  DFlashDrafter& operator=(const DFlashDrafter&) = delete;

  const DFlashSpec& spec() const;
  int tp_world() const;
  int max_slots() const;
  int block_size() const;
  bool has_candidate_selector() const;
  int selector_top_k() const;
  bool has_sparse_proposal() const;
  int proposal_top_k() const;
  int committed_len() const;
  int committed_len_slot(int slot_id) const;
  double total_draft_ms() const;
  double last_propose_ms() const;
  uint64_t draft_calls() const;

  void reset_kv();
  void reset_kv_slot(int slot_id);
  void reset_all_kv();
  void truncate_kv(int new_len);
  void truncate_kv_slot(int slot_id, int new_len);
  bool can_reuse_kv_prefix(int prefix_len) const;
  void copy_kv_prefix_slot(int dst_slot, int src_slot, int num_tokens);

  void ingest_contiguous_taps(const uint16_t* d_taps_bf16, int start_pos, int num_tokens);
  void ingest_contiguous_taps_slot(int slot_id, const uint16_t* d_taps_bf16, int start_pos, int num_tokens);

  void ingest_indexed_taps(const uint16_t* d_taps_bf16,
                           std::span<const int32_t> row_indices,
                           int start_pos,
                           bool sync_after = true);

  // Ingests up to `kMaxSpecWindow` (32) verified target taps spanning multiple concurrent slots in ONE GPU/TP=2 pass.
  void ingest_batch_taps(const uint16_t* d_taps_bf16,
                         std::span<const BatchTapIngestItem> items,
                         bool sync_after = true);

  void sync_stream();

  // Runs one non-autoregressive block-diffusion pass rooted at `root_token` (at position `committed_len()`)
  // for `verify_size` (`2 <= verify_size <= block_size()`) positions, writing `verify_size - 1` drafted token IDs
  // to `draft_tokens_out[0 .. verify_size - 2]`, plus optional `DFlashProposal` multi-branch tree proposals
  // and `T > 0` Top-K candidate softmax probabilities for lossless SpecInfer rejection sampling.
  void propose_block(int32_t root_token,
                     int verify_size,
                     int32_t* draft_tokens_out,
                     float* logits_out = nullptr,
                     float temperature = 0.0f,
                     uint64_t rng_seed = 0,
                     int32_t* sparse_cand_ids_out = nullptr,
                     float* sparse_cand_probs_out = nullptr,
                     DFlashProposal* proposal_out = nullptr,
                     int max_draft_out = 0);

  // Multi-Slot Batched DFlash-2 Proposal (`sum(verify_size) <= kMaxSpecWindow = 32`):
  // Runs ALL concurrent slots in ONE single 5-layer CUDA-Graphed DFlash-2 forward pass + grid-B parallel selector!
  // Writes concatenated drafted tokens (`sum(verify_size - 1)`) to `draft_tokens_out`, and optional
  // `[sum(verify_size - 1), selector_top_k]` candidate IDs / softmax probs for lossless T > 0 verification.
  void propose_batch(std::span<const BatchDraftItem> reqs,
                     int32_t* draft_tokens_out,
                     int32_t* sparse_cand_ids_out = nullptr,
                     float* sparse_cand_probs_out = nullptr);

 private:
  struct Impl;
  struct Tp2Impl;
  std::unique_ptr<Impl> impl_;
  std::unique_ptr<Tp2Impl> tp2_impl_;
};

}  // namespace axd::spec
