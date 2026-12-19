#include "spec/speculative.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_set>

#include "core/error.h"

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

  // Build up to a 6-token suffix (`last 5 history tokens + root_token`).
  // Never match noisy 1-grams: require >= 2-gram for greedy T=0, and >= 3-gram for T>0 linear rejection sampling.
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

      // For short 2-gram matches, require deterministic consistency: the previous 2-gram occurrence in `history_`
      // MUST exist and have the EXACT SAME continuation token `first_tok`! This completely avoids wasted M=4 rounds
      // on incrementing sequences (`" 20", " 21", " 22"`) while preserving repeated 2-token identifiers/keys!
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

      // First match determines our hardware-tile-aligned adaptive window size (`M = 4` vs `M = 8`)!
      if (eff_max_nodes == 1) {
        if (linear_only) {
          // T > 0 point-mass speculative rejection sampling: single linear chain (`M <= 4` on 3-gram, `M <= 8` on >=4-gram).
          eff_max_nodes = std::min(max_nodes, (ngram >= 4) ? 8 : 4);
          max_branches = 1;
          max_chain_cap = eff_max_nodes - 1;
        } else if (ngram >= 4) {
          // High-confidence 4..6-gram phrase/JSON/code match -> up to M=8 (`dp4a` GPU + 2 x NR=4 CPU tiles).
          eff_max_nodes = std::min(max_nodes, 8);
          max_branches = 2;
          max_chain_cap = 7;
        } else if (ngram == 3) {
          // Medium-confidence 3-gram match -> up to M=8 (primary chain <= 5 + optional 2-token backup branch).
          eff_max_nodes = std::min(max_nodes, 8);
          max_branches = 2;
          max_chain_cap = 5;
        } else {
          // 2-gram match -> single `NR = 4` hardware tile (`M <= 4`, 1 branch of up to 3 tokens -> < 9% verification cost!).
          eff_max_nodes = std::min(max_nodes, 4);
          max_branches = 1;
          max_chain_cap = 3;
        }
      }

      if (static_cast<int>(root_children_used.size()) >= max_branches) break;
      if (ngram == 2 && !root_children_used.empty()) break;  // Never add low-precision 2-gram side branches onto >=3-gram tree!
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

}  // namespace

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
  std::vector<int32_t> node_argmax(static_cast<size_t>(M_cap));
  std::vector<float> target_logits(need_host_logits ? static_cast<size_t>(M_cap) * V : 0);
  std::vector<float> draft_chain_probs;
  std::vector<float> dl_buf((companion_drafter && need_host_logits) ? static_cast<size_t>(V) : 0);
  std::vector<int32_t> df_toks(dflash_drafter ? static_cast<size_t>(max_df_block) : 0);
  std::vector<float> df_logits((dflash_drafter && need_host_logits && !dflash2_sparse) ? static_cast<size_t>(max_df_block) * V : 0);
  std::vector<int32_t> df_sparse_ids((dflash2_sparse && !greedy) ? static_cast<size_t>(max_df_block * sel_top_k) : 0);
  std::vector<float> df_sparse_probs((dflash2_sparse && !greedy) ? static_cast<size_t>(max_df_block * sel_top_k) : 0);

  while (static_cast<int>(res.tokens.size()) < max_new_tokens) {
    const int rem = max_new_tokens - static_cast<int>(res.tokens.size());
    const int win_budget = std::min(M_cap, rem + 1);

    // Build Speculative Tree rooted at `cur_tok` (node 0):
    engine::TreeWindow tree;
    std::vector<JsonGrammarState> node_states;
    const int target_base_seq = target.seq_len();
    const int drafter_base_seq = companion_drafter ? companion_drafter->seq_len() : 0;
    bool companion_ran = false;
    int dflash2_early_reject_step = -1;

    if (win_budget > 1 && (dflash_drafter != nullptr || companion_drafter != nullptr || M_cap > 1)) {
      if (dflash_drafter) {
        const int verify_sz = std::min(win_budget, dflash_drafter->block_size());
        const int K = verify_sz - 1;
        const bool pull_df_logits = need_host_logits && !dflash2_sparse;
        dflash_drafter->propose_block(cur_tok, verify_sz, df_toks.data(),
                                      pull_df_logits ? df_logits.data() : nullptr,
                                      dflash2_sparse ? cfg.temperature : 0.0f,
                                      (!greedy && dflash2_sparse) ? rng() : 0ULL,
                                      (!greedy && dflash2_sparse) ? df_sparse_ids.data() : nullptr,
                                      (!greedy && dflash2_sparse) ? df_sparse_probs.data() : nullptr);

        tree.tokens.push_back(cur_tok);
        tree.parent.push_back(-1);
        if (has_grammar) node_states.push_back(g_state);
        draft_chain_probs.assign((greedy || dflash2_sparse) ? 0 : static_cast<size_t>(K) * V, 0.0f);

        JsonGrammarState d_gstate = g_state;
        for (int step = 0; step < K; ++step) {
          int32_t d_out = df_toks[static_cast<size_t>(step)];
          float* step_logits = pull_df_logits ? (df_logits.data() + static_cast<size_t>(step) * V) : nullptr;
          if (has_grammar) {
            if (dflash2_sparse) {
              const bool allowed = is_stop_tok(d_out) ? cfg.grammar->can_end(d_gstate)
                                                      : cfg.grammar->is_token_allowed(d_gstate, d_out);
              if (!allowed) {
                if (!greedy) dflash2_early_reject_step = step;
                break;
              }
            } else {
              const int32_t dg_top = cfg.grammar->mask_logits(d_gstate, step_logits, V);
              if (greedy) d_out = dg_top;
            }
          }
          if (!greedy && !dflash2_sparse) {
            softmax_temp(step_logits, V, cfg.temperature, p_buf);
            std::copy(p_buf.begin(), p_buf.end(), draft_chain_probs.begin() + static_cast<size_t>(step) * V);
            d_out = sample_categorical(p_buf, rng);
          }
          if (is_stop_tok(d_out)) {
            if (!greedy) {
              // At T > 0, include sampled EOS as final chain node so rejection sampling remains 100% unbiased!
              tree.parent.push_back(static_cast<int32_t>(tree.tokens.size()) - 1);
              tree.tokens.push_back(d_out);
              if (has_grammar) node_states.push_back(d_gstate);
            }
            break;
          }
          tree.parent.push_back(static_cast<int32_t>(tree.tokens.size()) - 1);
          tree.tokens.push_back(d_out);
          if (has_grammar) {
            d_gstate = cfg.grammar->advance(d_gstate, d_out);
            node_states.push_back(d_gstate);
          }
        }

        // If greedy DFlash chain stopped early or `win_budget > block_size`, fill spare slots with disjoint SuffixTree branch!
        if (greedy && static_cast<int>(tree.tokens.size()) < win_budget) {
          const auto sfx = suffix_drafter.draft_tree(
              cur_tok, win_budget - static_cast<int>(tree.tokens.size()) + 1, /*linear_only=*/false);
          const int32_t main_child = (tree.tokens.size() > 1) ? tree.tokens[1] : -1;
          std::vector<int32_t> remap(sfx.tokens.size(), -1);
          remap[0] = 0;
          for (size_t i = 1; i < sfx.tokens.size() && static_cast<int>(tree.tokens.size()) < win_budget; ++i) {
            const int sp = sfx.parent[i];
            if (sp == 0 && sfx.tokens[i] == main_child) continue;
            const int rp = remap[static_cast<size_t>(sp)];
            if (rp < 0) continue;
            const int32_t cand = sfx.tokens[i];
            if (is_stop_tok(cand)) continue;
            if (has_grammar && !cfg.grammar->is_token_allowed(node_states[static_cast<size_t>(rp)], cand)) continue;
            remap[i] = static_cast<int32_t>(tree.tokens.size());
            tree.parent.push_back(rp);
            tree.tokens.push_back(cand);
            if (has_grammar) {
              node_states.push_back(cfg.grammar->advance(node_states[static_cast<size_t>(rp)], cand));
            }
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
          tree.parent.push_back(static_cast<int32_t>(tree.tokens.size()) - 1);
          tree.tokens.push_back(d_out);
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
        // Adaptive Zero-VRAM Suffix/N-gram Tree Drafter (lossless greedy tree at T=0, lossless linear chain at T>0).
        tree = suffix_drafter.draft_tree(cur_tok, win_budget, /*linear_only=*/!greedy);
      }

      // Pre-prune any drafted node that is a stop token or disallowed by `cfg.grammar` before GPU/CPU evaluation!
      if (!dflash_drafter && tree.tokens.size() > 1) {
        engine::TreeWindow clean_tree;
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
          remap[i] = static_cast<int32_t>(clean_tree.tokens.size());
          clean_tree.parent.push_back(rp);
          clean_tree.tokens.push_back(cand);
          if (has_grammar) {
            node_states.push_back(cfg.grammar->advance(node_states[static_cast<size_t>(rp)], cand));
          }
        }
        tree = std::move(clean_tree);
      }
    }

    // Fast M=1 direct decode path whenever no >=2-gram (or >=3-gram at T>0) draft candidates survived!
    if (tree.tokens.size() <= 1) {
      int32_t nxt = target.decode_one(cur_tok, need_host_logits ? target_logits.data() : nullptr);
      if (has_grammar) {
        const int32_t g_top = cfg.grammar->mask_logits(g_state, target_logits.data(), V);
        if (greedy) nxt = g_top;
      }
      if (!greedy) {
        softmax_temp(target_logits.data(), V, cfg.temperature, p_buf);
        if (dflash2_sparse && dflash2_early_reject_step == 0) {
          for (int j = 0; j < sel_top_k; ++j) {
            const int32_t cid = df_sparse_ids[static_cast<size_t>(j)];
            if (cid >= 0 && cid < V) p_buf[static_cast<size_t>(cid)] -= df_sparse_probs[static_cast<size_t>(j)];
          }
          double rsum = 0.0;
          for (float& v : p_buf) {
            v = std::max(0.0f, v);
            rsum += static_cast<double>(v);
          }
          if (rsum > 1e-12) {
            const float inv_r = static_cast<float>(1.0 / rsum);
            for (float& v : p_buf) v *= inv_r;
          } else {
            softmax_temp(target_logits.data(), V, cfg.temperature, p_buf);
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
    target.evaluate_tree(tree, node_argmax.data(), need_host_logits ? target_logits.data() : nullptr);
    if (has_grammar) {
      for (int m = 0; m < M; ++m) {
        node_argmax[static_cast<size_t>(m)] = cfg.grammar->mask_logits(
            node_states[static_cast<size_t>(m)],
            target_logits.data() + static_cast<size_t>(m) * V, V);
      }
    }

    std::vector<int32_t> accepted_nodes;
    accepted_nodes.push_back(0);
    int32_t bonus_tok = -1;

    if (greedy) {
      // Exact Greedy Tree Traversal (`T = 0.0`, 100% mathematically identical to M=1 greedy):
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
      // Lossless Speculative Rejection Sampling (`T > 0`, Leviathan et al. 2023):
      // Supports both stochastic companion drafter `q_draft` and deterministic SuffixTree point-mass `q_draft = 1[x == cand]`.
      const bool has_stochastic_q = (dflash_drafter != nullptr || companion_drafter != nullptr);
      std::uniform_real_distribution<double> u01(0.0, 1.0);
      std::vector<float> p_target;
      int cur_node = 0;
      const int K = M - 1;
      for (int step = 0; step < K; ++step) {
        const int child = step + 1;
        const int32_t cand = tree.tokens[static_cast<size_t>(child)];
        softmax_temp(target_logits.data() + static_cast<size_t>(cur_node) * V, V, cfg.temperature, p_target);
        const float pt = p_target[static_cast<size_t>(cand)];
        float qd = 1.0f;
        if (dflash2_sparse) {
          qd = 0.0f;
          const size_t sb = static_cast<size_t>(step) * sel_top_k;
          for (int j = 0; j < sel_top_k; ++j) {
            if (df_sparse_ids[sb + j] == cand) qd += df_sparse_probs[sb + j];
          }
        } else if (has_stochastic_q) {
          qd = std::max(1e-12f, draft_chain_probs[static_cast<size_t>(step) * V + cand]);
        }

        if (u01(rng) * static_cast<double>(qd) < static_cast<double>(pt)) {
          if (is_stop_tok(cand) ||
              static_cast<int>(res.tokens.size() + accepted_nodes.size()) >= max_new_tokens) {
            bonus_tok = cand;
            break;
          }
          accepted_nodes.push_back(child);
          cur_node = child;
        } else {
          if (dflash2_sparse) {
            std::vector<float> resid = p_target;
            const size_t sb = static_cast<size_t>(step) * sel_top_k;
            for (int j = 0; j < sel_top_k; ++j) {
              const int32_t cid = df_sparse_ids[sb + j];
              if (cid >= 0 && cid < V) {
                resid[static_cast<size_t>(cid)] -= df_sparse_probs[sb + j];
              }
            }
            double rsum = 0.0;
            for (float& v : resid) {
              v = std::max(0.0f, v);
              rsum += static_cast<double>(v);
            }
            if (rsum > 1e-12) {
              const float inv_r = static_cast<float>(1.0 / rsum);
              for (float& v : resid) v *= inv_r;
              bonus_tok = sample_categorical(resid, rng);
            } else {
              bonus_tok = sample_categorical(p_target, rng);
            }
          } else if (has_stochastic_q) {
            std::vector<float> resid(static_cast<size_t>(V));
            double rsum = 0.0;
            for (int i = 0; i < V; ++i) {
              const float diff = std::max(
                  0.0f, p_target[static_cast<size_t>(i)] - draft_chain_probs[static_cast<size_t>(step) * V + i]);
              resid[static_cast<size_t>(i)] = diff;
              rsum += diff;
            }
            if (rsum > 1e-12) {
              const float inv_r = static_cast<float>(1.0 / rsum);
              for (float& v : resid) v *= inv_r;
              bonus_tok = sample_categorical(resid, rng);
            } else {
              bonus_tok = sample_categorical(p_target, rng);
            }
          } else {
            // Exact residual for point-mass `q(cand) = 1, q(i != cand) = 0`: `max(0, p_target - q)` zeros `cand`!
            p_target[static_cast<size_t>(cand)] = 0.0f;
            double rsum = 0.0;
            for (int i = 0; i < V; ++i) rsum += p_target[static_cast<size_t>(i)];
            if (rsum > 1e-12) {
              const float inv_r = static_cast<float>(1.0 / rsum);
              for (float& v : p_target) v *= inv_r;
            }
            bonus_tok = sample_categorical(p_target, rng);
          }
          break;
        }
      }
      if (bonus_tok < 0) {
        softmax_temp(target_logits.data() + static_cast<size_t>(cur_node) * V, V, cfg.temperature, p_target);
        if (dflash2_sparse && dflash2_early_reject_step == K) {
          std::vector<float> resid = p_target;
          const size_t sb = static_cast<size_t>(K) * sel_top_k;
          for (int j = 0; j < sel_top_k; ++j) {
            const int32_t cid = df_sparse_ids[sb + j];
            if (cid >= 0 && cid < V) resid[static_cast<size_t>(cid)] -= df_sparse_probs[sb + j];
          }
          double rsum = 0.0;
          for (float& v : resid) {
            v = std::max(0.0f, v);
            rsum += static_cast<double>(v);
          }
          if (rsum > 1e-12) {
            const float inv_r = static_cast<float>(1.0 / rsum);
            for (float& v : resid) v *= inv_r;
            bonus_tok = sample_categorical(resid, rng);
          } else {
            bonus_tok = sample_categorical(p_target, rng);
          }
        } else {
          bonus_tok = sample_categorical(p_target, rng);
        }
      }
    }

    bool mid_tree_stop = false;
    for (size_t i = 1; i < accepted_nodes.size(); ++i) {
      const int32_t tok_i = tree.tokens[static_cast<size_t>(accepted_nodes[i])];
      res.tokens.push_back(tok_i);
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

  const auto tg1 = std::chrono::steady_clock::now();
  res.gen_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
  res.committed_kv_len = target.seq_len();
  if (dflash_drafter) {
    res.draft_ms = std::max(0.0, dflash_drafter->total_draft_ms() - df_ms0);
  }
  return res;
}

}  // namespace axd::spec
