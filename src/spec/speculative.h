#pragma once
// Lossless Speculative Decoding Controller (`T=0.0` Exact Greedy & `T>0` Rejection Sampling)
// for AmpereXceed-Dense.
//
// Supports TWO pluggable VRAM-friendly drafting strategies:
//   1. Companion VRAM-Resident Draft Model (`HybridDenseEngine* drafter`, e.g. Gemma 4 E2B / -it-assistant / Qwen-0.6B):
//      Runs 100% inside VRAM (`host_pinned_dma_bytes == 0, host_avx2_ram_bytes == 0`) to propose up to `B = 16` tokens
//      (chain or Top-2 branching tree), then verifies all `B` nodes in ONE 3-Way target forward pass!
//   2. Zero-VRAM Online Suffix / N-Gram Tree Drafter (`SuffixTreeDrafter`):
//      Matches context suffixes of length `3..1` against prompt + generated history to build a `B = 16` branching
//      candidate tree with `0 bytes` of VRAM and `< 20 us` draft overhead (huge wins on code, JSON, structured text!).
//   (Can also combine BOTH: primary companion draft chain + suffix tree side-branches filling remaining budget up to `M=16`!)
#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <vector>

#include "engine/hybrid_engine.h"
#include "spec/dflash_drafter.h"
#include "spec/json_grammar.h"

namespace axd::spec {

struct SpecConfig {
  int window_size = 16;      // Total verification window M (root + up to M-1 drafted nodes, max 32)
  int draft_chain_len = 8;   // Depth when using a companion VRAM draft model
  float temperature = 0.0f;  // 0.0f = strict lossless greedy; > 0.0f = lossless speculative rejection sampling
  uint64_t seed = 42;
  std::vector<int32_t> extra_eos_ids;          // Additional stop tokens (e.g. `<turn|>` = 106 on Gemma 4)
  const JsonSchemaGrammar* grammar = nullptr;  // Optional Grammar-Guided JSON Schema constraint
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

  // Builds an adaptive candidate tree of up to `max_nodes` (`<= 32`), rooted at `root_token` (index 0).
  // Matches `6-gram .. 2-gram` context suffixes (never noisy `1-gram`), sizing `M` to `NR = 4` hardware tiles
  // (`M = 1` if no >=2-gram match; `M <= 4` on 2-gram; `M <= 8` on >=3-gram; single linear chain when `linear_only`).
  engine::TreeWindow draft_tree(int32_t root_token, int max_nodes, bool linear_only = false) const;

 private:
  std::vector<int32_t> history_;
};

// Generates `max_new_tokens` losslessly using 3-Way Hybrid Target Engine + DFlash Block-Diffusion Drafter
// (or Companion AR Drafter) + Adaptive Suffix Tree!
SpecResult generate_speculative(engine::HybridDenseEngine& target,
                                engine::HybridDenseEngine* companion_drafter,
                                std::span<const int32_t> prompt,
                                int max_new_tokens,
                                int32_t eos_id = -1,
                                const SpecConfig& cfg = {},
                                DFlashDrafter* dflash_drafter = nullptr);

}  // namespace axd::spec
