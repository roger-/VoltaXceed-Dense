#include "spec/speculative.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "core/error.h"
#include "spec/prose.h"

namespace axd::spec {

void SuffixTreeDrafter::reset(std::span<const int32_t> prompt) {
  history_.assign(prompt.begin(), prompt.end());
}

void SuffixTreeDrafter::append(int32_t tok) {
  history_.push_back(tok);
}

engine::TreeWindow SuffixTreeDrafter::draft_tree(int32_t root_token, int max_nodes, bool linear_only) const {
  engine::TreeWindow tw;
  tw.tokens.push_back(root_token);
  tw.parent.push_back(-1);
  if (max_nodes <= 1 || history_.size() < 2) return tw;

  std::vector<int32_t> ctx_tail;
  ctx_tail.reserve(6);
  const size_t keep = std::min<size_t>(5, history_.size());
  for (size_t k = history_.size() - keep; k < history_.size(); ++k) {
    ctx_tail.push_back(history_[k]);
  }
  ctx_tail.push_back(root_token);

  const int min_ngram = linear_only ? 3 : 2;
  const int max_ngram = std::min(6, static_cast<int>(ctx_tail.size()));
  if (max_ngram < min_ngram) return tw;

  std::unordered_set<int32_t> root_children_used;
  const int n = static_cast<int>(history_.size());
  int eff_max_nodes = 1;
  int max_branches = 1;
  int max_chain_cap = 0;

  for (int ngram = max_ngram; ngram >= min_ngram; --ngram) {
    if (eff_max_nodes > 1 && static_cast<int>(tw.tokens.size()) >= eff_max_nodes) break;
    const int32_t* pat = ctx_tail.data() + (ctx_tail.size() - static_cast<size_t>(ngram));

    for (int pos = n - ngram - 1; pos >= 0; --pos) {
      if (eff_max_nodes > 1 && static_cast<int>(tw.tokens.size()) >= eff_max_nodes) break;
      bool match = true;
      for (int j = 0; j < ngram; ++j) {
        if (history_[static_cast<size_t>(pos + j)] != pat[j]) {
          match = false;
          break;
        }
      }
      if (!match) continue;

      const int first_cont_idx = pos + ngram;
      if (first_cont_idx >= n) continue;
      const int32_t first_tok = history_[static_cast<size_t>(first_cont_idx)];
      if (root_children_used.count(first_tok)) continue;

      if (ngram == 2) {
        bool confirmed_consistent = false;
        for (int p2 = pos - 1; p2 >= 0; --p2) {
          if (history_[static_cast<size_t>(p2)] == pat[0] &&
              history_[static_cast<size_t>(p2 + 1)] == pat[1]) {
            confirmed_consistent = (history_[static_cast<size_t>(p2 + 2)] == first_tok);
            break;
          }
        }
        if (!confirmed_consistent) break;
      }

      if (eff_max_nodes == 1) {
        if (linear_only) {
          eff_max_nodes = std::min(max_nodes, (ngram >= 4) ? 8 : 4);
          max_branches = 1;
          max_chain_cap = eff_max_nodes - 1;
        } else if (ngram >= 4) {
          eff_max_nodes = std::min(max_nodes, 8);
          max_branches = 2;
          max_chain_cap = 7;
        } else if (ngram == 3) {
          eff_max_nodes = std::min(max_nodes, 8);
          max_branches = 2;
          max_chain_cap = 5;
        } else {
          eff_max_nodes = std::min(max_nodes, 4);
          max_branches = 1;
          max_chain_cap = 3;
        }
      }

      if (static_cast<int>(root_children_used.size()) >= max_branches) break;
      if (ngram == 2 && !root_children_used.empty()) break;
      root_children_used.insert(first_tok);

      int cur_parent = 0;
      const int branch_cap = (root_children_used.size() == 1) ? max_chain_cap : std::min(2, max_chain_cap);
      const int max_chain = std::min(branch_cap, eff_max_nodes - static_cast<int>(tw.tokens.size()));
      for (int step = 0; step < max_chain && (first_cont_idx + step) < n; ++step) {
        const int node_idx = static_cast<int>(tw.tokens.size());
        tw.tokens.push_back(history_[static_cast<size_t>(first_cont_idx + step)]);
        tw.parent.push_back(cur_parent);
        cur_parent = node_idx;
      }
      if (static_cast<int>(root_children_used.size()) >= max_branches) break;
    }
    if (static_cast<int>(root_children_used.size()) >= max_branches) break;
  }
  return tw;
}

namespace {

inline double clamp_prob_d(double p) {
  return std::isfinite(p) ? std::clamp(p, 1e-6, 1.0) : 1e-6;
}

void softmax_temp(const float* logits, int V, float temp, std::vector<float>& probs) {
  probs.resize(static_cast<size_t>(V));
  const float inv_t = 1.0f / std::max(1e-5f, temp);
  float mx = -1e38f;
  for (int i = 0; i < V; ++i) {
    if (logits[i] > -1e30f) mx = std::max(mx, logits[i] * inv_t);
  }
  if (mx <= -1e30f) mx = 0.0f;
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    if (logits[i] <= -1e30f) {
      probs[static_cast<size_t>(i)] = 0.0f;
    } else {
      const float e = std::exp(logits[i] * inv_t - mx);
      probs[static_cast<size_t>(i)] = e;
      sum += e;
    }
  }
  const float inv_s = static_cast<float>(1.0 / std::max(1e-30, sum));
  for (int i = 0; i < V; ++i) probs[static_cast<size_t>(i)] *= inv_s;
}

int32_t sample_categorical(const std::vector<float>& probs, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  double r = u(rng);
  int32_t last_nonzero = 0;
  for (size_t i = 0; i < probs.size(); ++i) {
    if (probs[i] > 0.0f) last_nonzero = static_cast<int32_t>(i);
    r -= probs[i];
    if (r <= 0.0 && probs[i] > 0.0f) return static_cast<int32_t>(i);
  }
  return last_nonzero;
}

// Live EWMA hardware bucket latency estimator for `HybridDenseEngine::evaluate_tree`:
//   Buckets: `R <= 2`, `R <= 4`, `R <= 8` (`NP = 1` single-pass m8n8k4), `R <= 16` (`NP = 2` dual-pass m8n8k4).
struct TargetBucketEwma {
  static constexpr int kNB = 4;
  static constexpr std::array<int, kNB> kBucketRows = {2, 4, 8, 16};
  std::array<double, kNB> prior_ms = {19.8, 21.0, 22.8, 27.6};
  std::array<double, kNB> cur_ms = {19.8, 21.0, 22.8, 27.6};
  std::array<uint32_t, kNB> count = {0, 0, 0, 0};

  static int bucket_idx(int rows) {
    if (rows <= 2) return 0;
    if (rows <= 4) return 1;
    if (rows <= 8) return 2;
    return 3;
  }

  double estimate_ms(int rows) const {
    std::array<double, kNB> m = cur_ms;
    for (int i = 1; i < kNB; ++i) {
      if (m[static_cast<size_t>(i)] < m[static_cast<size_t>(i - 1)]) {
        m[static_cast<size_t>(i)] = m[static_cast<size_t>(i - 1)];
      }
    }
    const int idx = bucket_idx(rows);
    return m[static_cast<size_t>(idx)] + 0.04 * std::max(0, rows);
  }

  void observe(int rows, double ms) {
    if (rows < 2 || !std::isfinite(ms) || ms < 0.25 || ms > 5000.0) return;
    const size_t idx = static_cast<size_t>(bucket_idx(rows));
    if (count[idx] == 0) {
      cur_ms[idx] = ms;
    } else {
      const double x = std::min(ms, 2.0 * cur_ms[idx]);
      const double a = (count[idx] < 4) ? 0.30 : 0.16;
      cur_ms[idx] = (1.0 - a) * cur_ms[idx] + a * x;
    }
    count[idx] += 1;

    // Rescale unobserved buckets proportionally so hardware prior adapts after Round 1 on any GPU!
    double rsum = 0.0;
    int rcnt = 0;
    for (size_t i = 0; i < kNB; ++i) {
      if (count[i] > 0 && prior_ms[i] > 0.1) {
        rsum += cur_ms[i] / prior_ms[i];
        ++rcnt;
      }
    }
    if (rcnt > 0) {
      const double scale = std::clamp(rsum / rcnt, 0.15, 30.0);
      for (size_t j = 0; j < kNB; ++j) {
        if (count[j] == 0) cur_ms[j] = prior_ms[j] * scale;
      }
    }
  }
};

TargetBucketEwma get_target_bucket_ewma(const void* key) {
  static std::mutex mu;
  static std::unordered_map<const void*, TargetBucketEwma> table;
  std::lock_guard<std::mutex> lk(mu);
  return table[key];
}

void save_target_bucket_ewma(const void* key, const TargetBucketEwma& ewma) {
  static std::mutex mu;
  static std::unordered_map<const void*, TargetBucketEwma> table;
  std::lock_guard<std::mutex> lk(mu);
  if (table.size() >= 16 && table.find(key) == table.end()) table.clear();
  table[key] = ewma;
}

bool subtract_sparse_q_and_normalize(std::vector<float>& p_rem,
                                     const int32_t* sparse_ids_row,
                                     const float* sparse_probs_row,
                                     int sel_top_k,
                                     int V) {
  for (int j = 0; j < sel_top_k; ++j) {
    const int32_t cid = sparse_ids_row[j];
    if (cid >= 0 && cid < V) {
      p_rem[static_cast<size_t>(cid)] -= sparse_probs_row[j];
    }
  }
  double rsum = 0.0;
  for (float& v : p_rem) {
    v = std::max(0.0f, v);
    rsum += static_cast<double>(v);
  }
  if (rsum <= 1e-12) return false;
  const float inv_r = static_cast<float>(1.0 / rsum);
  for (float& v : p_rem) v *= inv_r;
  return true;
}

bool subtract_dense_q_and_normalize(std::vector<float>& p_rem,
                                    const float* q_row,
                                    int V) {
  double rsum = 0.0;
  for (int i = 0; i < V; ++i) {
    const float diff = std::max(0.0f, p_rem[static_cast<size_t>(i)] - q_row[i]);
    p_rem[static_cast<size_t>(i)] = diff;
    rsum += static_cast<double>(diff);
  }
  if (rsum <= 1e-12) return false;
  const float inv_r = static_cast<float>(1.0 / rsum);
  for (float& v : p_rem) v *= inv_r;
  return true;
}

bool zero_point_and_normalize(std::vector<float>& p_rem, int32_t cand, int V) {
  if (cand >= 0 && cand < V) p_rem[static_cast<size_t>(cand)] = 0.0f;
  double rsum = 0.0;
  for (float v : p_rem) rsum += static_cast<double>(v);
  if (rsum <= 1e-12) return false;
  const float inv_r = static_cast<float>(1.0 / rsum);
  for (float& v : p_rem) v *= inv_r;
  return true;
}

}  // namespace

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
                                  int32_t& bonus_tok) {
  accepted_nodes.clear();
  accepted_nodes.push_back(0);
  bonus_tok = -1;

  const int M = static_cast<int>(tree.tokens.size());
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::vector<float> p_orig;
  std::vector<float> p_rem;

  int cur_node = 0;
  while (true) {
    softmax_temp(target_logits + static_cast<size_t>(cur_node) * V, V, temperature, p_orig);
    p_rem = p_orig;

    // Collect children of `cur_node`: at most 1 stochastic child tested first, followed by deterministic children.
    int stoch_child = -1;
    std::vector<int> det_children;
    for (int c = cur_node + 1; c < M; ++c) {
      if (tree.parent[static_cast<size_t>(c)] != cur_node) continue;
      if (node_stoch_step && node_stoch_step[c] >= 0 && stoch_child < 0) {
        stoch_child = c;
      } else {
        det_children.push_back(c);
      }
    }

    int accepted_child = -1;
    bool resid_valid = true;

    if (stoch_child >= 0) {
      const int step = node_stoch_step[stoch_child];
      const int32_t cand = tree.tokens[static_cast<size_t>(stoch_child)];
      const float pt = (cand >= 0 && cand < V) ? p_rem[static_cast<size_t>(cand)] : 0.0f;
      float qd = 1.0f;
      if (sparse_ids && sparse_probs && sel_top_k > 0) {
        qd = 0.0f;
        const size_t sb = static_cast<size_t>(step) * sel_top_k;
        for (int j = 0; j < sel_top_k; ++j) {
          if (sparse_ids[sb + j] == cand) qd += sparse_probs[sb + j];
        }
      } else if (dense_chain_probs) {
        qd = std::max(1e-12f, dense_chain_probs[static_cast<size_t>(step) * V + cand]);
      }

      if (qd <= 0.0f ? (pt > 0.0f) : (u01(rng) * static_cast<double>(qd) < static_cast<double>(pt))) {
        accepted_child = stoch_child;
      } else {
        if (sparse_ids && sparse_probs && sel_top_k > 0) {
          const size_t sb = static_cast<size_t>(step) * sel_top_k;
          resid_valid = subtract_sparse_q_and_normalize(p_rem, sparse_ids + sb, sparse_probs + sb, sel_top_k, V);
        } else if (dense_chain_probs) {
          resid_valid = subtract_dense_q_and_normalize(p_rem, dense_chain_probs + static_cast<size_t>(step) * V, V);
        } else {
          resid_valid = zero_point_and_normalize(p_rem, cand, V);
        }
      }
    }

    // SpecInfer Theorem 3.1 Stage 2..B: test deterministic point-mass backup children against normalized residual `p_rem`!
    if (accepted_child < 0 && resid_valid) {
      for (int dc : det_children) {
        const int32_t cand = tree.tokens[static_cast<size_t>(dc)];
        const float pr = (cand >= 0 && cand < V) ? p_rem[static_cast<size_t>(cand)] : 0.0f;
        if (pr > 0.0f && u01(rng) < static_cast<double>(pr)) {
          accepted_child = dc;
          break;
        }
        if (!zero_point_and_normalize(p_rem, cand, V)) {
          resid_valid = false;
          break;
        }
      }
    }

    if (accepted_child >= 0) {
      const int32_t cand = tree.tokens[static_cast<size_t>(accepted_child)];
      if (is_stop_tok(cand) || static_cast<int>(accepted_nodes.size()) > max_accept_draft) {
        bonus_tok = cand;
        return;
      }
      accepted_nodes.push_back(accepted_child);
      cur_node = accepted_child;
      continue;
    }

    // Leaf or all children rejected at `cur_node`:
    if (stoch_child < 0 && det_children.empty() &&
        early_reject_leaf_node == cur_node && early_reject_step >= 0 &&
        sparse_ids && sparse_probs && sel_top_k > 0) {
      const size_t sb = static_cast<size_t>(early_reject_step) * sel_top_k;
      resid_valid = subtract_sparse_q_and_normalize(p_rem, sparse_ids + sb, sparse_probs + sb, sel_top_k, V);
    }
    bonus_tok = sample_categorical(resid_valid ? p_rem : p_orig, rng);
    return;
  }
}

SpecResult generate_speculative(engine::HybridDenseEngine& target,
                                engine::HybridDenseEngine* companion_drafter,
                                std::span<const int32_t> prompt,
                                int max_new_tokens,
                                int32_t eos_id,
                                const SpecConfig& cfg,
                                DFlashDrafter* dflash_drafter) {
  if (prompt.empty()) vx::fail("generate_speculative: empty prompt");
  SpecResult res;
  if (max_new_tokens <= 0) return res;

  int reuse_n = 0;
  if (cfg.reuse_prefix_len > 0 &&
      cfg.reuse_prefix_len < static_cast<int>(prompt.size()) &&
      target.can_reuse_kv_prefix(cfg.reuse_prefix_len) &&
      (!companion_drafter || companion_drafter->can_reuse_kv_prefix(cfg.reuse_prefix_len)) &&
      (!dflash_drafter || dflash_drafter->can_reuse_kv_prefix(cfg.reuse_prefix_len))) {
    reuse_n = cfg.reuse_prefix_len;
    target.truncate_kv(reuse_n);
    if (companion_drafter) companion_drafter->truncate_kv(reuse_n);
    if (dflash_drafter) dflash_drafter->truncate_kv(reuse_n);
  } else {
    target.reset_kv();
    if (companion_drafter) companion_drafter->reset_kv();
    if (dflash_drafter) dflash_drafter->reset_kv();
  }

  if (dflash_drafter) {
    target.configure_target_taps(
        dflash_drafter->spec().target_layer_ids,
        [dflash_drafter](const uint16_t* d_taps, int start_pos, int count) {
          dflash_drafter->ingest_contiguous_taps(d_taps, start_pos, count);
        });
  }
  struct TapCallbackCleanup {
    engine::HybridDenseEngine& tgt;
    DFlashDrafter* df;
    ~TapCallbackCleanup() {
      if (df) tgt.configure_target_taps(df->spec().target_layer_ids, {});
    }
  } tap_cleanup{target, dflash_drafter};

  const int V = target.spec().n_vocab;
  const bool greedy = (cfg.temperature <= 0.0f);
  const bool has_grammar = (cfg.grammar != nullptr);
  const bool need_host_logits = (!greedy) || has_grammar;
  const int M_cap = std::clamp(cfg.window_size, 1, engine::kMaxSpecWindow);
  std::mt19937_64 rng(cfg.seed);
  auto is_stop_tok = [&](int32_t t) -> bool {
    if (eos_id >= 0 && t == eos_id) return true;
    for (int32_t e : cfg.extra_eos_ids) if (e >= 0 && t == e) return true;
    return false;
  };

  ProseState prose_state(cfg.tokenizer ? ProseTable::from_tokenizer(*cfg.tokenizer) : nullptr);
  const bool force_full_chain = []() {
    const char* s = std::getenv("VXD_DFLASH_FULL_CHAIN");
    return s && *s && std::atoi(s) != 0;
  }();

  JsonGrammarState g_state = has_grammar ? cfg.grammar->start_state() : JsonGrammarState{};
  std::vector<float> p_buf;

  const auto tp0 = std::chrono::steady_clock::now();
  const auto pf_span = prompt.subspan(static_cast<size_t>(reuse_n));
  res.reused_prefix_tokens = reuse_n;
  res.prefilled_tokens = static_cast<int>(pf_span.size());
  std::vector<float> first_logits(need_host_logits ? static_cast<size_t>(V) : 0);
  int32_t cur_tok = target.prefill(pf_span, need_host_logits ? first_logits.data() : nullptr);
  if (has_grammar) {
    const int32_t g_top = cfg.grammar->mask_logits(g_state, first_logits.data(), V);
    if (greedy) cur_tok = g_top;
  }
  if (!greedy) {
    softmax_temp(first_logits.data(), V, cfg.temperature, p_buf);
    cur_tok = sample_categorical(p_buf, rng);
  }
  if (companion_drafter) {
    (void)companion_drafter->prefill(pf_span, nullptr);
  }
  const auto tp1 = std::chrono::steady_clock::now();
  res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  SuffixTreeDrafter suffix_drafter;
  suffix_drafter.reset(prompt);

  res.tokens.push_back(cur_tok);
  prose_state.push(cur_tok);
  if (is_stop_tok(cur_tok)) {
    res.hit_stop_token = true;
    res.committed_kv_len = target.seq_len();
    return res;
  }
  if (cfg.on_token && !cfg.on_token(cur_tok)) {
    res.stopped_by_callback = true;
    res.committed_kv_len = target.seq_len();
    return res;
  }
  if (has_grammar) {
    g_state = cfg.grammar->advance(g_state, cur_tok);
  }

  const auto tg0 = std::chrono::steady_clock::now();
  const double df_ms0 = dflash_drafter ? dflash_drafter->total_draft_ms() : 0.0;
  const int max_df_block = dflash_drafter ? dflash_drafter->block_size() : 0;
  const bool dflash2_sparse = (dflash_drafter != nullptr && dflash_drafter->has_candidate_selector());
  const int sel_top_k = dflash2_sparse ? dflash_drafter->selector_top_k() : 0;

  TargetBucketEwma bucket_ewma = get_target_bucket_ewma(&target);

  std::vector<int32_t> node_argmax(static_cast<size_t>(M_cap));
  std::vector<int32_t> node_stoch_step(static_cast<size_t>(M_cap), -1);
  std::vector<float> target_logits(need_host_logits ? static_cast<size_t>(M_cap) * V : 0);
  std::vector<float> draft_chain_probs;
  std::vector<float> dl_buf((companion_drafter && need_host_logits) ? static_cast<size_t>(V) : 0);
  std::vector<int32_t> df_toks(dflash_drafter ? static_cast<size_t>(max_df_block) : 0);
  std::vector<float> df_logits((dflash_drafter && need_host_logits && !dflash2_sparse) ? static_cast<size_t>(max_df_block) * V : 0);
  std::vector<int32_t> df_sparse_ids((dflash2_sparse && !greedy) ? static_cast<size_t>(max_df_block * sel_top_k) : 0);
  std::vector<float> df_sparse_probs((dflash2_sparse && !greedy) ? static_cast<size_t>(max_df_block * sel_top_k) : 0);
  DFlashProposal df_prop;

  while (static_cast<int>(res.tokens.size()) < max_new_tokens) {
    const int rem = max_new_tokens - static_cast<int>(res.tokens.size());
    const int win_budget = std::min(M_cap, rem + 1);

    engine::TreeWindow tree;
    std::vector<JsonGrammarState> node_states;
    std::fill(node_stoch_step.begin(), node_stoch_step.end(), -1);
    const int target_base_seq = target.seq_len();
    const int drafter_base_seq = companion_drafter ? companion_drafter->seq_len() : 0;
    bool companion_ran = false;
    int dflash2_early_reject_leaf = -1;
    int dflash2_early_reject_step = -1;

    if (win_budget > 1 && (dflash_drafter != nullptr || companion_drafter != nullptr || M_cap > 1)) {
      if (dflash_drafter && dflash2_sparse) {
        // Always run DFlash-2 at its native trained block size (`B = 16`) so non-causal bidirectional
        // attention matches training 100%, then pack the optimal `M <= win_budget` target verification tree!
        const int df_run_sz = dflash_drafter->block_size();
        dflash_drafter->propose_block(cur_tok, df_run_sz, df_toks.data(),
                                      /*logits_out=*/nullptr,
                                      cfg.temperature,
                                      (!greedy) ? rng() : 0ULL,
                                      (!greedy) ? df_sparse_ids.data() : nullptr,
                                      (!greedy) ? df_sparse_probs.data() : nullptr,
                                      &df_prop);

        tree.tokens.push_back(cur_tok);
        tree.parent.push_back(-1);
        if (has_grammar) node_states.push_back(g_state);

        const int K_cap = std::min(static_cast<int>(df_prop.n_draft), win_budget - 1);
        std::array<JsonGrammarState, engine::kMaxSpecWindow> g_chain{};
        if (has_grammar) g_chain[0] = g_state;

        int K_valid = 0;
        int grammar_blocked_step = -1;
        bool chain_ends_with_stop = false;
        for (int step = 0; step < K_cap; ++step) {
          const int32_t d_out = df_prop.toks[step];
          if (has_grammar) {
            const bool allowed = is_stop_tok(d_out) ? cfg.grammar->can_end(g_chain[static_cast<size_t>(step)])
                                                    : cfg.grammar->is_token_allowed(g_chain[static_cast<size_t>(step)], d_out);
            if (!allowed) {
              grammar_blocked_step = step;
              break;
            }
          }
          if (is_stop_tok(d_out)) {
            if (!greedy) {
              K_valid = step + 1;
              chain_ends_with_stop = true;
              if (has_grammar) g_chain[static_cast<size_t>(step + 1)] = g_chain[static_cast<size_t>(step)];
            }
            break;
          }
          K_valid = step + 1;
          if (has_grammar) {
            g_chain[static_cast<size_t>(step + 1)] = cfg.grammar->advance(g_chain[static_cast<size_t>(step)], d_out);
          }
        }

        if (K_valid == 0) {
          if (!greedy && grammar_blocked_step == 0) {
            dflash2_early_reject_step = 0;
          } else if (greedy && grammar_blocked_step == 0 && df_prop.alt_tok[0] >= 0 &&
                     !is_stop_tok(df_prop.alt_tok[0]) &&
                     cfg.grammar->is_token_allowed(g_state, df_prop.alt_tok[0])) {
            // Primary Rank-1 violated JSON grammar at pos 0, rescue immediately with grammar-valid Rank-2!
            tree.parent.push_back(0);
            tree.tokens.push_back(df_prop.alt_tok[0]);
            node_states.push_back(cfg.grammar->advance(g_state, df_prop.alt_tok[0]));
          }
        } else if (force_full_chain) {
          for (int step = 0; step < K_valid; ++step) {
            const int nid = static_cast<int>(tree.tokens.size());
            tree.parent.push_back(nid - 1);
            tree.tokens.push_back(df_prop.toks[step]);
            if (!greedy) node_stoch_step[static_cast<size_t>(nid)] = step;
            if (has_grammar) node_states.push_back(g_chain[static_cast<size_t>(step + 1)]);
          }
          if (!greedy && grammar_blocked_step == K_valid) {
            dflash2_early_reject_leaf = K_valid;
            dflash2_early_reject_step = K_valid;
          }
        } else {
          // VoltaXceed `cutoff_mode = 2` Bucket-Cost + Multi-Branch EV Optimizer:
          const bool prose_now = (!has_grammar) && prose_state.prose();
          const double gamma = prose_now ? 1.35 : 1.12;
          const double branch_scale = greedy ? 1.0 : 0.35;
          constexpr double kMinBranchEv = 0.012;

          std::array<double, engine::kMaxSpecWindow> reach{};
          reach[0] = 1.0;
          for (int s = 0; s < K_valid; ++s) {
            reach[static_cast<size_t>(s + 1)] = reach[static_cast<size_t>(s)] * clamp_prob_d(df_prop.probs[s]);
          }

          struct BranchFam {
            int parent_step = 0;  // attaches to primary chain node `parent_step` (`0` = root)
            int len = 0;
            int32_t tok[3] = {-1, -1, -1};
            double ev[3] = {0.0, 0.0, 0.0};
            JsonGrammarState gst[3] = {};
          };
          std::vector<BranchFam> fams;
          fams.reserve(10);

          auto try_build_fam = [&](int p_step, int32_t t0, float p0,
                                   int32_t t1, float p1, int32_t t2, float p2,
                                   int32_t disallow_sib1, int32_t disallow_sib2) {
            if (t0 < 0 || t0 == disallow_sib1 || t0 == disallow_sib2 || is_stop_tok(t0)) return;
            JsonGrammarState gs0 = has_grammar ? g_chain[static_cast<size_t>(p_step)] : JsonGrammarState{};
            if (has_grammar && !cfg.grammar->is_token_allowed(gs0, t0)) return;
            const double pq0 = reach[static_cast<size_t>(p_step)] * clamp_prob_d(p0 * branch_scale);
            const double ev0 = std::pow(pq0, gamma);
            if (ev0 < kMinBranchEv) return;

            BranchFam bf;
            bf.parent_step = p_step;
            bf.tok[0] = t0;
            bf.ev[0] = ev0;
            if (has_grammar) bf.gst[0] = cfg.grammar->advance(gs0, t0);
            bf.len = 1;

            if (t1 >= 0 && !is_stop_tok(t1) &&
                (!has_grammar || cfg.grammar->is_token_allowed(bf.gst[0], t1))) {
              const double pq1 = pq0 * clamp_prob_d(p1);
              const double ev1 = std::pow(pq1, gamma);
              if (ev1 >= kMinBranchEv) {
                bf.tok[1] = t1;
                bf.ev[1] = ev1;
                if (has_grammar) bf.gst[1] = cfg.grammar->advance(bf.gst[0], t1);
                bf.len = 2;

                if (t2 >= 0 && !is_stop_tok(t2) &&
                    (!has_grammar || cfg.grammar->is_token_allowed(bf.gst[1], t2))) {
                  const double pq2 = pq1 * clamp_prob_d(p2);
                  const double ev2 = std::pow(pq2, gamma);
                  if (ev2 >= kMinBranchEv) {
                    bf.tok[2] = t2;
                    bf.ev[2] = ev2;
                    if (has_grammar) bf.gst[2] = cfg.grammar->advance(bf.gst[1], t2);
                    bf.len = 3;
                  }
                }
              }
            }
            fams.push_back(bf);
          };

          const int max_fork_step = std::min(K_valid, 8);
          for (int p = 0; p < max_fork_step; ++p) {
            if (chain_ends_with_stop && p == K_valid - 1) break;
            try_build_fam(p, df_prop.alt_tok[p], df_prop.alt_prob[p],
                          df_prop.alt_cont1[p], df_prop.alt_cont1_prob[p],
                          df_prop.alt_cont2[p], df_prop.alt_cont2_prob[p],
                          df_prop.toks[p], -1);
            if (p == 0) {
              try_build_fam(0, df_prop.root_r3_tok, df_prop.root_r3_prob,
                            df_prop.root_r3_cont1, df_prop.root_r3_cont1_prob,
                            -1, 0.0f,
                            df_prop.toks[0], df_prop.alt_tok[0]);
            }
          }

          const double dms = std::max(0.5, dflash_drafter->last_propose_ms());
          int cand_buckets[4];
          int n_cb = 0;
          for (int raw_b : {2, 4, 8, 16}) {
            const int b = std::min(raw_b, win_budget);
            if (b >= 2 && (n_cb == 0 || cand_buckets[n_cb - 1] != b)) {
              cand_buckets[n_cb++] = b;
            }
          }

          double best_score = -1.0;
          int best_L = std::min(K_valid, win_budget - 1);
          std::vector<int> best_take(fams.size(), 0);
          std::vector<int> cur_take(fams.size(), 0);

          for (int bi = 0; bi < n_cb; ++bi) {
            const int B = cand_buckets[bi];
            const int L_max = std::min(K_valid, B - 1);
            for (int L = 1; L <= L_max; ++L) {
              double e_tau = 1.0;
              for (int s = 0; s < L; ++s) {
                e_tau += std::pow(reach[static_cast<size_t>(s + 1)], gamma);
              }
              std::fill(cur_take.begin(), cur_take.end(), 0);
              const int free_slots = (B - 1) - L;
              int used_extra = 0;
              for (int sl = 0; sl < free_slots; ++sl) {
                int best_f = -1;
                double best_ev = -1.0;
                for (size_t fi = 0; fi < fams.size(); ++fi) {
                  if (fams[fi].parent_step >= L) continue;
                  const int d = cur_take[fi];
                  if (d < fams[fi].len && fams[fi].ev[d] > best_ev) {
                    best_ev = fams[fi].ev[d];
                    best_f = static_cast<int>(fi);
                  }
                }
                if (best_f < 0) break;
                cur_take[static_cast<size_t>(best_f)] += 1;
                e_tau += best_ev;
                ++used_extra;
              }
              const int actual_rows = 1 + L + used_extra;
              const double cost_ms = bucket_ewma.estimate_ms(actual_rows) + dms + 0.20;
              const double score = e_tau / cost_ms;
              if (score > best_score) {
                best_score = score;
                best_L = L;
                best_take = cur_take;
              }
            }
          }

          // Emit primary chain `[1 .. best_L]`:
          for (int step = 0; step < best_L; ++step) {
            const int nid = static_cast<int>(tree.tokens.size());
            tree.parent.push_back(nid - 1);
            tree.tokens.push_back(df_prop.toks[step]);
            if (!greedy) node_stoch_step[static_cast<size_t>(nid)] = step;
            if (has_grammar) node_states.push_back(g_chain[static_cast<size_t>(step + 1)]);
          }
          if (!greedy && best_L == K_valid && grammar_blocked_step == K_valid) {
            dflash2_early_reject_leaf = best_L;
            dflash2_early_reject_step = K_valid;
          }

          // Emit selected multi-branch backup subtrees in ascending `parent_step` order:
          for (size_t fi = 0; fi < fams.size(); ++fi) {
            const int tk = best_take[fi];
            if (tk <= 0 || fams[fi].parent_step >= best_L) continue;
            int cur_p = fams[fi].parent_step;  // primary chain node index == step!
            for (int d = 0; d < tk && static_cast<int>(tree.tokens.size()) < win_budget; ++d) {
              const int nid = static_cast<int>(tree.tokens.size());
              tree.parent.push_back(cur_p);
              tree.tokens.push_back(fams[fi].tok[d]);
              node_stoch_step[static_cast<size_t>(nid)] = -1;  // deterministic point-mass backup branch
              if (has_grammar) node_states.push_back(fams[fi].gst[d]);
              cur_p = nid;
            }
          }
        }
      } else if (dflash_drafter) {
        // DFlash v1 (`!dflash2_sparse`) path:
        const int verify_sz = std::min(win_budget, dflash_drafter->block_size());
        const int K = verify_sz - 1;
        dflash_drafter->propose_block(cur_tok, verify_sz, df_toks.data(),
                                      need_host_logits ? df_logits.data() : nullptr,
                                      0.0f, 0ULL, nullptr, nullptr, nullptr);

        tree.tokens.push_back(cur_tok);
        tree.parent.push_back(-1);
        if (has_grammar) node_states.push_back(g_state);
        draft_chain_probs.assign(greedy ? 0 : static_cast<size_t>(K) * V, 0.0f);

        JsonGrammarState d_gstate = g_state;
        for (int step = 0; step < K; ++step) {
          int32_t d_out = df_toks[static_cast<size_t>(step)];
          float* step_logits = need_host_logits ? (df_logits.data() + static_cast<size_t>(step) * V) : nullptr;
          if (has_grammar) {
            const int32_t dg_top = cfg.grammar->mask_logits(d_gstate, step_logits, V);
            if (greedy) d_out = dg_top;
          }
          if (!greedy) {
            softmax_temp(step_logits, V, cfg.temperature, p_buf);
            std::copy(p_buf.begin(), p_buf.end(), draft_chain_probs.begin() + static_cast<size_t>(step) * V);
            d_out = sample_categorical(p_buf, rng);
          }
          if (is_stop_tok(d_out)) {
            if (!greedy) {
              const int nid = static_cast<int>(tree.tokens.size());
              tree.parent.push_back(nid - 1);
              tree.tokens.push_back(d_out);
              node_stoch_step[static_cast<size_t>(nid)] = step;
              if (has_grammar) node_states.push_back(d_gstate);
            }
            break;
          }
          const int nid = static_cast<int>(tree.tokens.size());
          tree.parent.push_back(nid - 1);
          tree.tokens.push_back(d_out);
          if (!greedy) node_stoch_step[static_cast<size_t>(nid)] = step;
          if (has_grammar) {
            d_gstate = cfg.grammar->advance(d_gstate, d_out);
            node_states.push_back(d_gstate);
          }
        }
      } else if (companion_drafter) {
        companion_ran = true;
        const int K = std::min(cfg.draft_chain_len, win_budget - 1);
        tree.tokens.push_back(cur_tok);
        tree.parent.push_back(-1);
        draft_chain_probs.assign(greedy ? 0 : static_cast<size_t>(K) * V, 0.0f);

        JsonGrammarState d_gstate = g_state;
        int32_t d_in = cur_tok;
        for (int step = 0; step < K; ++step) {
          int32_t d_out = companion_drafter->decode_one(d_in, need_host_logits ? dl_buf.data() : nullptr);
          if (has_grammar) {
            const int32_t dg_top = cfg.grammar->mask_logits(d_gstate, dl_buf.data(), V);
            if (greedy) d_out = dg_top;
          }
          if (!greedy) {
            softmax_temp(dl_buf.data(), V, cfg.temperature, p_buf);
            std::copy(p_buf.begin(), p_buf.end(), draft_chain_probs.begin() + static_cast<size_t>(step) * V);
            d_out = sample_categorical(p_buf, rng);
          }
          if (is_stop_tok(d_out)) break;
          if (has_grammar) d_gstate = cfg.grammar->advance(d_gstate, d_out);
          const int nid = static_cast<int>(tree.tokens.size());
          tree.parent.push_back(nid - 1);
          tree.tokens.push_back(d_out);
          if (!greedy) node_stoch_step[static_cast<size_t>(nid)] = step;
          d_in = d_out;
        }

        if (greedy && static_cast<int>(tree.tokens.size()) < win_budget) {
          const auto sfx = suffix_drafter.draft_tree(
              cur_tok, win_budget - static_cast<int>(tree.tokens.size()) + 1, /*linear_only=*/false);
          const int32_t main_child = (tree.tokens.size() > 1) ? tree.tokens[1] : -1;
          std::vector<int32_t> remap(sfx.tokens.size(), -1);
          remap[0] = 0;
          for (size_t i = 1; i < sfx.tokens.size() && static_cast<int>(tree.tokens.size()) < win_budget; ++i) {
            const int sp = sfx.parent[i];
            if (sp == 0 && sfx.tokens[i] == main_child) continue;
            if (remap[static_cast<size_t>(sp)] < 0) continue;
            remap[i] = static_cast<int32_t>(tree.tokens.size());
            tree.parent.push_back(remap[static_cast<size_t>(sp)]);
            tree.tokens.push_back(sfx.tokens[i]);
          }
        }
      } else {
        // Adaptive Zero-VRAM Suffix/N-gram Tree Drafter (multi-branch tree at BOTH T=0 and T>0 via SpecInfer!).
        tree = suffix_drafter.draft_tree(cur_tok, win_budget, /*linear_only=*/false);
      }

      if (!dflash_drafter && tree.tokens.size() > 1) {
        engine::TreeWindow clean_tree;
        std::vector<int32_t> clean_stoch(static_cast<size_t>(M_cap), -1);
        clean_tree.tokens.push_back(cur_tok);
        clean_tree.parent.push_back(-1);
        if (has_grammar) node_states.push_back(g_state);

        std::vector<int32_t> remap(tree.tokens.size(), -1);
        remap[0] = 0;
        for (size_t i = 1; i < tree.tokens.size(); ++i) {
          const int rp = remap[static_cast<size_t>(tree.parent[i])];
          if (rp < 0) continue;
          const int32_t cand = tree.tokens[i];
          if (is_stop_tok(cand)) continue;
          if (has_grammar && !cfg.grammar->is_token_allowed(node_states[static_cast<size_t>(rp)], cand)) {
            continue;
          }
          const int new_id = static_cast<int>(clean_tree.tokens.size());
          remap[i] = new_id;
          clean_tree.parent.push_back(rp);
          clean_tree.tokens.push_back(cand);
          clean_stoch[static_cast<size_t>(new_id)] = node_stoch_step[i];
          if (has_grammar) {
            node_states.push_back(cfg.grammar->advance(node_states[static_cast<size_t>(rp)], cand));
          }
        }
        tree = std::move(clean_tree);
        node_stoch_step = std::move(clean_stoch);
      }
    }

    // Fast M=1 direct decode path whenever no draft candidates survived!
    if (tree.tokens.size() <= 1) {
      int32_t nxt = target.decode_one(cur_tok, need_host_logits ? target_logits.data() : nullptr);
      if (has_grammar) {
        const int32_t g_top = cfg.grammar->mask_logits(g_state, target_logits.data(), V);
        if (greedy) nxt = g_top;
      }
      if (!greedy) {
        softmax_temp(target_logits.data(), V, cfg.temperature, p_buf);
        if (dflash2_sparse && dflash2_early_reject_step == 0) {
          std::vector<float> p_rem = p_buf;
          if (subtract_sparse_q_and_normalize(p_rem, df_sparse_ids.data(), df_sparse_probs.data(), sel_top_k, V)) {
            p_buf.swap(p_rem);
          }
        }
        nxt = sample_categorical(p_buf, rng);
      }
      if (companion_drafter) {
        if (companion_ran) {
          companion_drafter->truncate_kv(drafter_base_seq + 1);
        } else {
          (void)companion_drafter->decode_one(cur_tok, nullptr);
        }
      }
      suffix_drafter.append(cur_tok);
      cur_tok = nxt;
      res.tokens.push_back(cur_tok);
      prose_state.push(cur_tok);
      res.rounds += 1;
      res.total_accepted += 1;
      if (is_stop_tok(cur_tok)) {
        res.hit_stop_token = true;
      } else if (cfg.on_token && !cfg.on_token(cur_tok)) {
        res.stopped_by_callback = true;
      }
      const bool keep_going = (!res.hit_stop_token && !res.stopped_by_callback &&
                               static_cast<int>(res.tokens.size()) < max_new_tokens);
      if (dflash_drafter && (keep_going || cfg.preserve_kv_on_exit)) {
        dflash_drafter->ingest_contiguous_taps(target.tap_buffer_bf16(), target_base_seq, 1);
      }
      if (!keep_going) break;
      if (has_grammar) g_state = cfg.grammar->advance(g_state, cur_tok);
      continue;
    }

    const int M = static_cast<int>(tree.tokens.size());
    const auto tv0 = std::chrono::steady_clock::now();
    target.evaluate_tree(tree, node_argmax.data(), need_host_logits ? target_logits.data() : nullptr);
    const auto tv1 = std::chrono::steady_clock::now();
    bucket_ewma.observe(M, std::chrono::duration<double, std::milli>(tv1 - tv0).count());

    if (has_grammar) {
      for (int m = 0; m < M; ++m) {
        node_argmax[static_cast<size_t>(m)] = cfg.grammar->mask_logits(
            node_states[static_cast<size_t>(m)],
            target_logits.data() + static_cast<size_t>(m) * V, V);
      }
    }

    std::vector<int32_t> accepted_nodes;
    int32_t bonus_tok = -1;

    if (greedy) {
      accepted_nodes.push_back(0);
      int cur_node = 0;
      while (true) {
        const int32_t want = node_argmax[static_cast<size_t>(cur_node)];
        int matched_child = -1;
        for (int c = cur_node + 1; c < M; ++c) {
          if (tree.parent[static_cast<size_t>(c)] == cur_node && tree.tokens[static_cast<size_t>(c)] == want) {
            matched_child = c;
            break;
          }
        }
        if (matched_child >= 0 && static_cast<int>(res.tokens.size() + accepted_nodes.size()) < max_new_tokens) {
          if (is_stop_tok(want)) {
            bonus_tok = want;
            break;
          }
          accepted_nodes.push_back(matched_child);
          cur_node = matched_child;
        } else {
          bonus_tok = want;
          break;
        }
      }
    } else {
      const int max_accept_draft = std::max(0, max_new_tokens - static_cast<int>(res.tokens.size()) - 1);
      const bool use_dense_q = ((dflash_drafter != nullptr && !dflash2_sparse) || companion_drafter != nullptr);
      verify_specinfer_tree_sample(
          tree,
          target_logits.data(),
          V,
          cfg.temperature,
          node_stoch_step.data(),
          dflash2_sparse ? df_sparse_ids.data() : nullptr,
          dflash2_sparse ? df_sparse_probs.data() : nullptr,
          sel_top_k,
          use_dense_q ? draft_chain_probs.data() : nullptr,
          dflash2_early_reject_leaf,
          dflash2_early_reject_step,
          max_accept_draft,
          is_stop_tok,
          rng,
          accepted_nodes,
          bonus_tok);
    }

    bool mid_tree_stop = false;
    for (size_t i = 1; i < accepted_nodes.size(); ++i) {
      const int32_t tok_i = tree.tokens[static_cast<size_t>(accepted_nodes[i])];
      res.tokens.push_back(tok_i);
      prose_state.push(tok_i);
      if (cfg.on_token && !cfg.on_token(tok_i)) {
        res.stopped_by_callback = true;
        accepted_nodes.resize(i);
        mid_tree_stop = true;
        break;
      }
    }

    target.commit_tree_path(accepted_nodes);

    for (size_t i = 0; i < accepted_nodes.size(); ++i) {
      suffix_drafter.append(tree.tokens[static_cast<size_t>(accepted_nodes[i])]);
    }

    if (companion_drafter) {
      size_t match_prefix = 1;
      while (match_prefix < accepted_nodes.size() &&
             accepted_nodes[match_prefix] == static_cast<int32_t>(match_prefix)) {
        ++match_prefix;
      }
      companion_drafter->truncate_kv(drafter_base_seq + static_cast<int>(match_prefix));
      if (match_prefix < accepted_nodes.size()) {
        std::vector<int32_t> tail;
        tail.reserve(accepted_nodes.size() - match_prefix);
        for (size_t i = match_prefix; i < accepted_nodes.size(); ++i) {
          tail.push_back(tree.tokens[static_cast<size_t>(accepted_nodes[i])]);
        }
        (void)companion_drafter->prefill(tail, nullptr);
      }
    }

    res.rounds += 1;
    res.total_accepted += accepted_nodes.size();

    if (mid_tree_stop) {
      if (dflash_drafter && cfg.preserve_kv_on_exit) {
        dflash_drafter->ingest_indexed_taps(target.tap_buffer_bf16(), accepted_nodes, target_base_seq);
      }
      break;
    }

    cur_tok = bonus_tok;
    if (static_cast<int>(res.tokens.size()) < max_new_tokens) {
      res.tokens.push_back(cur_tok);
      prose_state.push(cur_tok);
      if (is_stop_tok(cur_tok)) {
        res.hit_stop_token = true;
      } else if (cfg.on_token && !cfg.on_token(cur_tok)) {
        res.stopped_by_callback = true;
      }
    }
    const bool keep_going = (!res.hit_stop_token && !res.stopped_by_callback &&
                             static_cast<int>(res.tokens.size()) < max_new_tokens);
    if (dflash_drafter && (keep_going || cfg.preserve_kv_on_exit)) {
      dflash_drafter->ingest_indexed_taps(target.tap_buffer_bf16(), accepted_nodes, target_base_seq);
    }
    if (!keep_going) break;
    if (has_grammar) {
      const int last_acc = accepted_nodes.back();
      g_state = cfg.grammar->advance(node_states[static_cast<size_t>(last_acc)], cur_tok);
    }
  }

  save_target_bucket_ewma(&target, bucket_ewma);
  const auto tg1 = std::chrono::steady_clock::now();
  res.gen_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
  res.committed_kv_len = target.seq_len();
  if (dflash_drafter) {
    res.draft_ms = std::max(0.0, dflash_drafter->total_draft_ms() - df_ms0);
  }
  return res;
}

}  // namespace axd::spec
