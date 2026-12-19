#pragma once
// Lossless Speculative Decoding Controller (`T=0.0` Exact Greedy & `T>0` SpecInfer Multi-Branch Rejection Sampling)
// for VoltaXceed-Dense (`vxd`).
//
// Supports:
//   1. `DFlashDrafter` (`DFlash-2` / `DFlash` v1): Volta `sm_70` block-diffusion drafter with `ProseState`
//      regime detection, live EWMA hardware bucket-cost optimizer (`cutoff_mode = 2`, `R in {2, 4, 8, 16}`),
//      and multi-branch Rank-2/Rank-3 trilinear-walked tree packing.
//   2. Companion VRAM-Resident AR Draft Model (`HybridDenseEngine* companion_drafter`).
//   3. Zero-VRAM Online Suffix / N-Gram Tree Drafter (`SuffixTreeDrafter`).
#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <vector>

#include "engine/hybrid_engine.h"
#include "spec/dflash_drafter.h"
#include "spec/json_grammar.h"
#include "tokenizer/tokenizer.h"

namespace axd::spec {

struct SpecConfig {
  int window_size = 16;      // Total verification window M (root + up to M-1 drafted nodes, max 32)
  int draft_chain_len = 8;   // Depth when using a companion VRAM draft model
  float temperature = 0.0f;  // 0.0f = strict lossless greedy; > 0.0f = lossless SpecInfer rejection sampling
  uint64_t seed = 42;
  std::vector<int32_t> extra_eos_ids;          // Additional stop tokens (e.g. `<|eot|>`, `<turn|>`)
  const JsonSchemaGrammar* grammar = nullptr;  // Optional Grammar-Guided JSON Schema constraint
  const tok::Tokenizer* tokenizer = nullptr;   // Optional tokenizer enabling VoltaXceed `ProseState` detector
  int reuse_prefix_len = 0;                    // Number of prefix tokens `0 .. reuse_prefix_len - 1` already in KV cache
  bool preserve_kv_on_exit = false;            // Keep target & DFlash KV synchronized on exit for multi-turn reuse
  std::function<bool(int32_t)> on_token;       // Streaming callback for non-EOS tokens; return false to stop early
};

struct SpecResult {
  std::vector<int32_t> tokens;
  uint64_t rounds = 0;
  uint64_t total_accepted = 0;  // sum of tau across rounds (tau >= 1 every round)
  double prefill_ms = 0.0;
  double gen_ms = 0.0;
  double draft_ms = 0.0;
  int reused_prefix_tokens = 0;
  int prefilled_tokens = 0;
  int committed_kv_len = 0;
  bool hit_stop_token = false;
  bool stopped_by_callback = false;

  double mean_tau() const { return rounds > 0 ? (static_cast<double>(total_accepted) / rounds) : 1.0; }
  double tok_per_sec() const { return gen_ms > 0.0 ? (tokens.size() * 1000.0 / gen_ms) : 0.0; }
};

class SuffixTreeDrafter {
 public:
  void reset(std::span<const int32_t> prompt);
  void append(int32_t tok);

  engine::TreeWindow draft_tree(int32_t root_token, int max_nodes, bool linear_only = false) const;

 private:
  std::vector<int32_t> history_;
};

// Lossless SpecInfer Multi-Branch Tree Rejection Sampler (`T > 0`, Miao et al. ASPLOS 2024 Theorem 3.1).
// Guarantees exact target distribution (`KL == 0.0`) for arbitrary trees combining a stochastic primary child
// (`node_stoch_step[m] >= 0`) and any number of deterministic point-mass backup branches (`node_stoch_step[m] < 0`).
void verify_specinfer_tree_sample(const engine::TreeWindow& tree,
                                  const float* target_logits,
                                  int V,
                                  float temperature,
                                  const int32_t* node_stoch_step,
                                  const int32_t* sparse_ids,
                                  const float* sparse_probs,
                                  int sel_top_k,
                                  const float* dense_chain_probs,
                                  int early_reject_leaf_node,
                                  int early_reject_step,
                                  int max_accept_draft,
                                  const std::function<bool(int32_t)>& is_stop_tok,
                                  std::mt19937_64& rng,
                                  std::vector<int32_t>& accepted_nodes,
                                  int32_t& bonus_tok);

SpecResult generate_speculative(engine::HybridDenseEngine& target,
                                engine::HybridDenseEngine* companion_drafter,
                                std::span<const int32_t> prompt,
                                int max_new_tokens,
                                int32_t eos_id = -1,
                                const SpecConfig& cfg = {},
                                DFlashDrafter* dflash_drafter = nullptr);

}  // namespace axd::spec
