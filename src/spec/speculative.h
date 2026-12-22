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
#include <array>
#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "engine/hybrid_engine.h"
#include "spec/dflash_drafter.h"
#include "spec/json_grammar.h"
#include "tokenizer/tokenizer.h"

namespace axd::spec {

struct SamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;               // Nucleus threshold in (0, 1]; 1.0 = disabled
  int top_k = 0;                    // Top-K truncation; <= 0 = disabled
  float min_p = 0.0f;               // Min-P relative threshold in [0, 1]; 0.0 = disabled
  float repetition_penalty = 1.0f;  // Multiplicative penalty (> 1.0 penalizes seen tokens)
  float presence_penalty = 0.0f;    // Additive penalty for tokens appearing >= 1 time in generated output
  float frequency_penalty = 0.0f;   // Additive penalty proportional to generated occurrence count
  std::vector<std::pair<int32_t, float>> logit_bias;  // Per-token additive logit bias

  bool has_penalties_or_bias() const {
    return repetition_penalty != 1.0f || presence_penalty != 0.0f ||
           frequency_penalty != 0.0f || !logit_bias.empty();
  }
  bool has_prob_filters() const {
    return (top_k > 0) || (top_p > 0.0f && top_p < 1.0f) || (min_p > 0.0f && min_p <= 1.0f);
  }
};

// Live EWMA hardware bucket latency estimator for `HybridDenseEngine::evaluate_tree`.
struct TargetBucketEwma {
  static constexpr int kNB = 4;
  static constexpr std::array<int, kNB> kBucketRows = {2, 4, 8, 16};
  std::array<double, kNB> prior_ms = {30.0, 30.0, 30.0, 41.0};
  std::array<double, kNB> cur_ms = {30.0, 30.0, 30.0, 41.0};
  std::array<uint32_t, kNB> count = {0, 0, 0, 0};

  static int bucket_idx(int rows);
  double estimate_ms(int rows) const;
  void observe(int rows, double ms);
};

TargetBucketEwma get_target_bucket_ewma(const void* key);
void save_target_bucket_ewma(const void* key, const TargetBucketEwma& ewma);

void apply_sampling_penalties_and_bias(float* logits,
                                       int V,
                                       const SamplingParams& sp,
                                       std::span<const int32_t> history_tokens,
                                       std::span<const int32_t> generated_tokens);

void build_sampling_probs(const float* logits,
                          int V,
                          const SamplingParams& sp,
                          std::vector<float>& probs_out);

// Unified single-token logit sampler used by multi-request continuous batching (penalties + grammar + T=0/T>0).
int32_t sample_token_from_logits(float* logits,
                                 int V,
                                 const SamplingParams& sp,
                                 std::span<const int32_t> history_tokens,
                                 std::span<const int32_t> generated_tokens,
                                 const JsonSchemaGrammar* grammar,
                                 const JsonGrammarState* g_state,
                                 std::mt19937_64& rng,
                                 std::vector<float>& probs_scratch);

struct BatchSpecChainVerifyResult {
  int accepted_count = 1;  // Number of chain inputs `chain[0 .. accepted_count - 1]` to commit to KV & DFlash
  std::vector<int32_t> emitted_tokens;  // Newly accepted output tokens `[1 .. min(K, max_emit)]`
  JsonGrammarState final_g_state{};
  bool hit_stop = false;
};

// Lossless linear-chain speculative verifier shared by `vxd serve` and `vxd run --concurrency C`:
//  - `T == 0.0` (no logits needed when no grammar/penalties): exact greedy AR equivalence via `argmax_rows`.
//  - `T == 0.0` + grammar/penalties: exact masked greedy verification via `logits_rows`.
//  - `T > 0.0`: exact SpecInfer rejection sampling (`KL == 0.0`) supporting both DFlash-2 sparse Top-K and Suffix point-mass drafts.
BatchSpecChainVerifyResult verify_batch_spec_chain(
    std::span<const int32_t> chain,
    const int32_t* argmax_rows,
    float* logits_rows,
    int V,
    const SamplingParams& sp,
    std::span<const int32_t> history_tokens,
    std::span<const int32_t> generated_tokens,
    const JsonSchemaGrammar* grammar,
    const JsonGrammarState* g_state,
    const int32_t* sparse_ids,
    const float* sparse_probs,
    int sel_top_k,
    int max_emit,
    const std::function<bool(int32_t)>& is_stop_tok,
    std::mt19937_64& rng,
    std::vector<float>& probs_scratch);

struct SpecConfig {
  int window_size = 16;      // Total verification window M (root + up to M-1 drafted nodes, max 32)
  int draft_chain_len = 8;   // Depth when using a companion VRAM draft model
  float temperature = 0.0f;  // 0.0f = greedy; > 0.0f = lossless SpecInfer rejection sampling
  uint64_t seed = 42;
  float relax_r = 0.0f;       // 0.0f = 100% strict lossless; > 0.0f (e.g. 0.30) = VoltaXceed quality-gated relaxed greedy
  float relax_r_prose = 0.0f; // Prose relaxed threshold (e.g. 0.10 when ProseState detects prose)
  bool adaptive_relax = true; // VoltaXceed Adaptive Variable Relaxed Acceptance (VXD_ADAPTIVE_RELAX=1)
  std::vector<int32_t> extra_eos_ids;          // Additional stop tokens (e.g. `<|eot|>`, `<turn|>`)
  const JsonSchemaGrammar* grammar = nullptr;  // Optional Grammar-Guided JSON Schema constraint
  const tok::Tokenizer* tokenizer = nullptr;   // Optional tokenizer enabling VoltaXceed `ProseState` & special-token guard
  int reuse_prefix_len = 0;                    // Number of prefix tokens `0 .. reuse_prefix_len - 1` already in KV cache
  bool preserve_kv_on_exit = false;            // Keep target & DFlash KV synchronized on exit for multi-turn reuse
  std::vector<engine::MultimodalEmbedSpan> mm_spans;  // Optional pre-encoded vision embeddings aligned to `prompt`
  std::vector<uint64_t> block_mm_tags;                // Per-16-token-block multimodal hashes preventing cross-image KV aliasing
  std::function<bool(int32_t)> on_token;       // Streaming callback for non-EOS tokens; return false to stop early
  std::function<bool()> should_yield;          // Optional preemption check between speculative rounds (for multi-request batching handoff)
  // Standard OpenAI / HF sampling parameters:
  float top_p = 1.0f;
  int top_k = 0;
  float min_p = 0.0f;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  std::vector<std::pair<int32_t, float>> logit_bias;
  // Tokens that mark reasoning/channel boundaries (resets ProseState so reasoning doesn't bleed into answer).
  std::vector<int32_t> prose_reset_token_ids;
};

struct SpecResult {
  std::vector<int32_t> tokens;
  uint64_t rounds = 0;
  uint64_t total_accepted = 0;  // sum of tau across rounds (tau >= 1 every round)
  uint64_t relaxed_accepts = 0; // non-argmax relaxed token acceptances (0 in strict lossless / T>0 / grammar)
  uint64_t suffix_bypasses = 0; // rounds where Pre-DFlash2 CPU Suffix Bypass skipped DFlash-2
  double prefill_ms = 0.0;
  double gen_ms = 0.0;
  double draft_ms = 0.0;
  int reused_prefix_tokens = 0;
  int prefilled_tokens = 0;
  int committed_kv_len = 0;
  bool hit_stop_token = false;
  bool stopped_by_callback = false;
  bool yielded = false;
  int32_t yield_next_token = -1;
  JsonGrammarState yield_grammar_state{};

  double mean_tau() const { return rounds > 0 ? (static_cast<double>(total_accepted) / rounds) : 1.0; }
  double tok_per_sec() const { return gen_ms > 0.0 ? (tokens.size() * 1000.0 / gen_ms) : 0.0; }
};

class SuffixTreeDrafter {
 public:
  void reset(std::span<const int32_t> prompt);
  void append(int32_t tok);

  const std::vector<int32_t>& history() const { return history_; }
  engine::TreeWindow draft_tree(int32_t root_token, int max_nodes, bool linear_only = false) const;

 private:
  std::vector<int32_t> history_;
};

// Bit-exact GPU Top-20 equivalent of VoltaXceed `spec::verify_relaxed` (zero full-vocab D2H).
// Accepts exact argmax first; else accepts first child in Top-20 with `exp(z_t - z_max) >= eff_relax_r`
// (and optional `VX_MTP3_RUNNER_UP` runner-up `0.65 * R`), never overriding or emitting protected/special tokens.
int verify_relaxed_from_topk20(const engine::TreeWindow& tree,
                               const engine::Top20Row* top20,
                               double eff_relax_r,
                               int max_accept_draft,
                               const std::function<bool(int32_t)>& is_stop_tok,
                               const std::function<bool(int32_t)>& is_protected_tok,
                               std::vector<int32_t>& accepted_nodes,
                               int32_t& bonus_tok);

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
                                  int32_t& bonus_tok,
                                  const SamplingParams* sampling = nullptr);

// Returns true when DFlash sparse proposals MUST preserve the entire valid stochastic primary chain
// without probability-dependent EV truncation/pruning (`T > 0` lossless guarantee or explicit `VXD_DFLASH_FULL_CHAIN=1`).
inline bool dflash_requires_unpruned_chain(bool greedy, bool force_full_chain) {
  return force_full_chain || !greedy;
}

// Appends the full unpruned DFlash primary chain into `tree` (used for ALL `T > 0` DFlash v1 & DFlash-2 rounds
// and whenever `VXD_DFLASH_FULL_CHAIN=1`), keeping every stochastic candidate up to `cand_toks.size()` independent of
// sampled token probabilities so SpecInfer rejection sampling preserves the exact target distribution (`KL == 0.0`).
void append_unpruned_dflash_chain(std::span<const int32_t> cand_toks,
                                  std::span<const int32_t> cand_stoch,
                                  bool greedy,
                                  int grammar_blocked_step,
                                  engine::TreeWindow& tree,
                                  std::vector<int32_t>& node_stoch_step,
                                  int& out_primary_chain_len,
                                  int& out_early_reject_leaf,
                                  int& out_early_reject_step,
                                  const JsonGrammarState* g_chain = nullptr,
                                  std::vector<JsonGrammarState>* node_states = nullptr);

struct CompanionKvSyncPlan {
  int kv_match_prefix = 0;           // Accepted prefix already written into Companion KV from `drafter_base_seq`
  int accepted_primary_drafts = 0;   // Contiguous primary-chain drafts accepted (for unbiased EMA updates)
  std::vector<int32_t> tail_tokens;  // Remaining accepted tokens to append so Companion KV == Target KV exactly
};

// Reconciles Companion drafter KV cache against Target's committed `accepted_nodes`.
// Because `K` Companion `decode_one()` calls write `[root, d[1], ..., d[K-1]]` (never `d[K]`), full acceptance
// (`accepted_nodes.size() == K + 1`) requires truncating to `kv_match_prefix == K` and appending `tail_tokens = {d[K]}`.
CompanionKvSyncPlan plan_companion_kv_sync(const engine::TreeWindow& tree,
                                           std::span<const int32_t> accepted_nodes,
                                           std::span<const int32_t> companion_kv_written_tokens,
                                           int primary_chain_len,
                                           bool companion_ran);

SpecResult generate_speculative(engine::HybridDenseEngine& target,
                                engine::HybridDenseEngine* companion_drafter,
                                std::span<const int32_t> prompt,
                                int max_new_tokens,
                                int32_t eos_id = -1,
                                const SpecConfig& cfg = {},
                                DFlashDrafter* dflash_drafter = nullptr);

}  // namespace axd::spec
