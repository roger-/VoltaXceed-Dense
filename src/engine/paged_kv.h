#pragma once
// Dynamic Paged KV Block Pool with RefCounted Hash-Chained Prefix-Block Sharing (`kKvPageSize = 16`).
//
// Design:
//   - Physical KV memory for Global attention layers is partitioned into fixed-size pages of 16 tokens
//     (`total_phys_blocks`, dynamically shared across all concurrent slots `[0, num_slots)`).
//   - Each finalized full 16-token block carries a deterministic chained 64-bit FNV-1a hash
//     `H(prev_block_hash, tokens[0..15], mm_tag)`.
//   - Identical prompt prefixes across concurrent or sequential requests share the EXACT same physical
//     VRAM blocks (`ref_count > 1`) with zero memory duplication and zero redundant prefill compute.
//   - Trailing partial blocks (`len % 16 != 0`) are always privately owned (`ref_count == 1`); mutating
//     a shared/finalized block automatically triggers Copy-on-Write (`ensure_writable_block` reports
//     `cow_src_block_out` for a 16-token GPU D2D copy).
//   - Zero-reference finalized blocks remain cached in VRAM and are evicted LRU-first only when free
//     physical blocks are exhausted.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <vector>

#include "core/error.h"

namespace axd::engine {

inline constexpr int kKvPageSize = 16;
inline constexpr int kKvPageShift = 4;
inline constexpr int kKvPageMask = kKvPageSize - 1;

struct KvPoolStats {
  int block_size = kKvPageSize;
  int total_blocks = 0;
  int allocated_blocks = 0;    // Blocks with ref_count > 0
  int shared_blocks = 0;       // Blocks with ref_count > 1 (actively shared by multiple slots!)
  int cached_free_blocks = 0;  // Blocks with ref_count == 0 && finalized (warm prefix cache!)
  int total_token_capacity = 0;
  int active_tokens = 0;
  uint64_t prefix_hit_blocks = 0;
  uint64_t prefix_miss_blocks = 0;
};

class PagedKvPool {
 public:
  PagedKvPool() = default;

  void init(int num_slots, int max_context, int total_phys_blocks) {
    num_slots_ = std::max(1, num_slots);
    max_context_ = std::max(kKvPageSize, max_context);
    max_blocks_per_slot_ = (max_context_ + kKvPageSize - 1) / kKvPageSize;
    total_phys_blocks_ = std::max(max_blocks_per_slot_, total_phys_blocks);

    blocks_.assign(static_cast<size_t>(total_phys_blocks_), PhysBlock{});
    free_unhashed_.clear();
    free_unhashed_.reserve(static_cast<size_t>(total_phys_blocks_));
    for (int b = total_phys_blocks_ - 1; b >= 0; --b) {
      free_unhashed_.push_back(b);
    }
    hash_to_block_.clear();
    slot_blocks_.assign(static_cast<size_t>(num_slots_), {});
    slot_seq_len_.assign(static_cast<size_t>(num_slots_), 0);
    slot_tokens_.assign(static_cast<size_t>(num_slots_), {});
    slot_mm_tags_.assign(static_cast<size_t>(num_slots_), {});
    lru_clock_ = 1;
    prefix_hit_blocks_ = 0;
    prefix_miss_blocks_ = 0;
  }

  bool initialized() const { return total_phys_blocks_ > 0; }
  int num_slots() const { return num_slots_; }
  int max_context() const { return max_context_; }
  int max_blocks_per_slot() const { return max_blocks_per_slot_; }
  int total_phys_blocks() const { return total_phys_blocks_; }

  static uint64_t hash_block(uint64_t prev_hash, std::span<const int32_t> toks16, uint64_t mm_tag = 0) {
    uint64_t h = (prev_hash == 0) ? 14695981039346656037ull : (prev_hash ^ 0x9E3779B97F4A7C15ull);
    for (int32_t t : toks16) {
      uint64_t u = static_cast<uint64_t>(static_cast<uint32_t>(t));
      h ^= (u & 0xFFu); h *= 1099511628211ull;
      h ^= ((u >> 8) & 0xFFu); h *= 1099511628211ull;
      h ^= ((u >> 16) & 0xFFu); h *= 1099511628211ull;
      h ^= ((u >> 24) & 0xFFu); h *= 1099511628211ull;
    }
    if (mm_tag != 0) {
      h ^= mm_tag;
      h *= 1099511628211ull;
    }
    return (h == 0) ? 1ull : h;
  }

  // Computes per-16-token-block multimodal tag array from token offsets/hashes so vision prompts never alias.
  static std::vector<uint64_t> build_block_mm_tags(size_t prompt_len,
                                                   std::span<const uint64_t> img_hashes,
                                                   std::span<const std::pair<int, int>> span_ranges) {
    const size_t n_blk = (prompt_len + kKvPageSize - 1) / kKvPageSize;
    std::vector<uint64_t> tags(n_blk, 0ull);
    for (size_t i = 0; i < img_hashes.size() && i < span_ranges.size(); ++i) {
      const int lo = std::max(0, span_ranges[i].first);
      const int hi = std::min(static_cast<int>(prompt_len), span_ranges[i].first + span_ranges[i].second);
      if (lo >= hi) continue;
      const size_t b0 = static_cast<size_t>(lo >> kKvPageShift);
      const size_t b1 = static_cast<size_t>((hi - 1) >> kKvPageShift);
      for (size_t b = b0; b <= b1 && b < n_blk; ++b) {
        tags[b] ^= (img_hashes[i] + 0x9E3779B97F4A7C15ull * (b - b0 + 1));
      }
    }
    return tags;
  }

  // Finds the longest chain of finalized full 16-token blocks already resident in the physical pool.
  // Always leaves at least 1 token of `prompt_ids` un-matched so prefill produces the first next-token logits.
  int match_shared_prefix(std::span<const int32_t> prompt_ids,
                          std::span<const uint64_t> block_mm_tags,
                          std::vector<int32_t>& matched_phys_blocks) {
    matched_phys_blocks.clear();
    if (prompt_ids.size() <= kKvPageSize) return 0;
    const size_t max_full_blocks = (prompt_ids.size() - 1) / kKvPageSize;
    uint64_t prev_h = 0;
    for (size_t lb = 0; lb < max_full_blocks; ++lb) {
      const uint64_t tag = (lb < block_mm_tags.size()) ? block_mm_tags[lb] : 0ull;
      const uint64_t h = hash_block(prev_h, prompt_ids.subspan(lb * kKvPageSize, kKvPageSize), tag);
      auto it = hash_to_block_.find(h);
      if (it == hash_to_block_.end()) {
        ++prefix_miss_blocks_;
        break;
      }
      const int32_t pb = it->second;
      if (pb < 0 || pb >= total_phys_blocks_ || !blocks_[static_cast<size_t>(pb)].finalized ||
          blocks_[static_cast<size_t>(pb)].content_hash != h) {
        ++prefix_miss_blocks_;
        break;
      }
      matched_phys_blocks.push_back(pb);
      ++prefix_hit_blocks_;
      prev_h = h;
    }
    return static_cast<int>(matched_phys_blocks.size()) * kKvPageSize;
  }

  // Attaches `phys_blocks` (from `match_shared_prefix`) to `slot_id` with zero copy, incrementing ref_counts.
  void attach_prefix_blocks(int slot_id,
                            std::span<const int32_t> phys_blocks,
                            std::span<const int32_t> prefix_tokens,
                            std::span<const uint64_t> block_mm_tags) {
    check_slot(slot_id);
    release_slot(slot_id);
    auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    sb.reserve(phys_blocks.size());
    for (int32_t pb : phys_blocks) {
      if (pb < 0 || pb >= total_phys_blocks_) vx::fail("PagedKvPool::attach_prefix_blocks: invalid block {}", pb);
      auto& blk = blocks_[static_cast<size_t>(pb)];
      blk.ref_count += 1;
      blk.lru_stamp = ++lru_clock_;
      sb.push_back(pb);
    }
    const int n_tok = static_cast<int>(phys_blocks.size()) * kKvPageSize;
    slot_seq_len_[static_cast<size_t>(slot_id)] = n_tok;
    slot_tokens_[static_cast<size_t>(slot_id)].assign(prefix_tokens.begin(),
                                                      prefix_tokens.begin() + std::min<size_t>(prefix_tokens.size(), static_cast<size_t>(n_tok)));
    slot_mm_tags_[static_cast<size_t>(slot_id)].assign(
        block_mm_tags.begin(), block_mm_tags.begin() + std::min<size_t>(block_mm_tags.size(), phys_blocks.size()));
  }

  // Ensures logical block `lb` of `slot_id` is allocated and privately writable (`ref_count == 1 && !finalized`).
  // If Copy-on-Write is needed (mutating a shared or finalized block), allocates a fresh block and writes the
  // previous physical block ID to `*cow_src_block_out` (so the caller can D2D-copy its 16 tokens if `preserve_old`).
  int32_t ensure_writable_block(int slot_id, int lb, int32_t* cow_src_block_out = nullptr) {
    check_slot(slot_id);
    if (cow_src_block_out) *cow_src_block_out = -1;
    if (lb < 0 || lb >= max_blocks_per_slot_) {
      vx::fail("PagedKvPool::ensure_writable_block: logical block {} out of range [0, {})", lb, max_blocks_per_slot_);
    }
    auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    while (static_cast<int>(sb.size()) <= lb) {
      sb.push_back(alloc_private_block());
    }
    const int32_t cur_pb = sb[static_cast<size_t>(lb)];
    auto& blk = blocks_[static_cast<size_t>(cur_pb)];
    if (blk.ref_count == 1 && !blk.finalized) {
      blk.lru_stamp = ++lru_clock_;
      return cur_pb;
    }
    // Copy-on-Write: detach from shared/finalized block and allocate fresh private block.
    const int32_t new_pb = alloc_private_block();
    blk.ref_count = std::max(0, blk.ref_count - 1);
    blk.lru_stamp = ++lru_clock_;
    sb[static_cast<size_t>(lb)] = new_pb;
    if (cow_src_block_out) *cow_src_block_out = cur_pb;
    return new_pb;
  }

  // Ensures all logical blocks covering `[start_pos, start_pos + count)` are allocated & writable.
  // Appends `(dst_blk, src_blk)` pairs to `cow_copies_out` when a partially-filled block requires CoW.
  void prepare_write_range(int slot_id,
                           int start_pos,
                           int count,
                           std::vector<std::pair<int32_t, int32_t>>& cow_copies_out) {
    check_slot(slot_id);
    cow_copies_out.clear();
    if (count <= 0) return;
    const int b0 = start_pos >> kKvPageShift;
    const int b1 = (start_pos + count - 1) >> kKvPageShift;
    for (int lb = b0; lb <= b1; ++lb) {
      int32_t cow_src = -1;
      const int32_t dst_pb = ensure_writable_block(slot_id, lb, &cow_src);
      if (cow_src >= 0 && lb == b0 && (start_pos & kKvPageMask) != 0) {
        cow_copies_out.emplace_back(dst_pb, cow_src);
      }
    }
  }

  // Records newly written tokens at `[start_pos, start_pos + tokens.size())` and registers any newly
  // completed 16-token blocks in the shared prefix hash table (deduplicating against existing identical blocks!).
  void commit_tokens(int slot_id,
                     int start_pos,
                     std::span<const int32_t> tokens,
                     std::span<const uint64_t> block_mm_tags = {}) {
    check_slot(slot_id);
    auto& stoks = slot_tokens_[static_cast<size_t>(slot_id)];
    const size_t new_len = static_cast<size_t>(start_pos) + tokens.size();
    if (stoks.size() < new_len) stoks.resize(new_len, 0);
    for (size_t i = 0; i < tokens.size(); ++i) {
      stoks[static_cast<size_t>(start_pos) + i] = tokens[i];
    }
    slot_seq_len_[static_cast<size_t>(slot_id)] = static_cast<int>(new_len);

    auto& smm = slot_mm_tags_[static_cast<size_t>(slot_id)];
    const size_t total_full = new_len / kKvPageSize;
    const size_t total_touched = (new_len + kKvPageSize - 1) / kKvPageSize;
    if (smm.size() < total_touched) smm.resize(total_touched, 0ull);
    for (size_t i = 0; i < block_mm_tags.size() && i < total_touched; ++i) {
      if (block_mm_tags[i] != 0ull) smm[i] = block_mm_tags[i];
    }

    auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    uint64_t prev_h = 0;
    for (size_t lb = 0; lb < total_full && lb < sb.size(); ++lb) {
      const int32_t pb = sb[lb];
      auto& blk = blocks_[static_cast<size_t>(pb)];
      if (blk.finalized) {
        prev_h = blk.content_hash;
        blk.lru_stamp = ++lru_clock_;
        continue;
      }
      const uint64_t h = hash_block(prev_h, std::span<const int32_t>(stoks).subspan(lb * kKvPageSize, kKvPageSize), smm[lb]);
      auto it = hash_to_block_.find(h);
      if (it != hash_to_block_.end() && it->second != pb &&
          blocks_[static_cast<size_t>(it->second)].finalized &&
          blocks_[static_cast<size_t>(it->second)].content_hash == h) {
        // Deduplicate: switch slot to existing canonical physical block and return duplicate to free pool!
        const int32_t canon_pb = it->second;
        blocks_[static_cast<size_t>(canon_pb)].ref_count += 1;
        blocks_[static_cast<size_t>(canon_pb)].lru_stamp = ++lru_clock_;
        sb[lb] = canon_pb;
        blk.ref_count = std::max(0, blk.ref_count - 1);
        if (blk.ref_count == 0) {
          blk.content_hash = 0;
          blk.finalized = false;
          free_unhashed_.push_back(pb);
        }
      } else {
        blk.content_hash = h;
        blk.finalized = true;
        blk.lru_stamp = ++lru_clock_;
        hash_to_block_[h] = pb;
      }
      prev_h = h;
    }
  }

  // Advances `slot_seq_len` without registering hashes (e.g., synthetic/raw API calls without token IDs).
  void advance_seq_len_unhashed(int slot_id, int new_seq_len) {
    check_slot(slot_id);
    slot_seq_len_[static_cast<size_t>(slot_id)] = std::max(0, new_seq_len);
    if (slot_tokens_[static_cast<size_t>(slot_id)].size() > static_cast<size_t>(new_seq_len)) {
      slot_tokens_[static_cast<size_t>(slot_id)].resize(static_cast<size_t>(new_seq_len));
    }
  }

  void truncate_slot(int slot_id, int new_seq_len) {
    check_slot(slot_id);
    const int clamped = std::clamp(new_seq_len, 0, slot_seq_len_[static_cast<size_t>(slot_id)]);
    slot_seq_len_[static_cast<size_t>(slot_id)] = clamped;
    if (slot_tokens_[static_cast<size_t>(slot_id)].size() > static_cast<size_t>(clamped)) {
      slot_tokens_[static_cast<size_t>(slot_id)].resize(static_cast<size_t>(clamped));
    }
    const size_t keep_blocks = static_cast<size_t>((clamped + kKvPageSize - 1) / kKvPageSize);
    auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    while (sb.size() > keep_blocks) {
      const int32_t pb = sb.back();
      sb.pop_back();
      dec_ref(pb);
    }
    if (slot_mm_tags_[static_cast<size_t>(slot_id)].size() > keep_blocks) {
      slot_mm_tags_[static_cast<size_t>(slot_id)].resize(keep_blocks);
    }
  }

  void release_slot(int slot_id) {
    check_slot(slot_id);
    auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    for (int32_t pb : sb) dec_ref(pb);
    sb.clear();
    slot_seq_len_[static_cast<size_t>(slot_id)] = 0;
    slot_tokens_[static_cast<size_t>(slot_id)].clear();
    slot_mm_tags_[static_cast<size_t>(slot_id)].clear();
  }

  void reset_all() {
    for (int s = 0; s < num_slots_; ++s) {
      slot_blocks_[static_cast<size_t>(s)].clear();
      slot_seq_len_[static_cast<size_t>(s)] = 0;
      slot_tokens_[static_cast<size_t>(s)].clear();
      slot_mm_tags_[static_cast<size_t>(s)].clear();
    }
    hash_to_block_.clear();
    free_unhashed_.clear();
    for (int b = total_phys_blocks_ - 1; b >= 0; --b) {
      blocks_[static_cast<size_t>(b)] = PhysBlock{};
      free_unhashed_.push_back(b);
    }
  }

  int32_t phys_block(int slot_id, int lb) const {
    check_slot(slot_id);
    const auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    if (lb < 0 || static_cast<size_t>(lb) >= sb.size()) return -1;
    return sb[static_cast<size_t>(lb)];
  }

  int slot_seq_len(int slot_id) const {
    check_slot(slot_id);
    return slot_seq_len_[static_cast<size_t>(slot_id)];
  }

  void fill_flat_page_table(int32_t* dst, int stride) const {
    for (int s = 0; s < num_slots_; ++s) {
      int32_t* row = dst + static_cast<size_t>(s) * static_cast<size_t>(stride);
      const auto& sb = slot_blocks_[static_cast<size_t>(s)];
      const int n = std::min<int>(stride, static_cast<int>(sb.size()));
      for (int b = 0; b < n; ++b) row[b] = sb[static_cast<size_t>(b)];
      for (int b = n; b < stride; ++b) row[b] = 0;
    }
  }

  KvPoolStats stats() const {
    KvPoolStats st;
    st.block_size = kKvPageSize;
    st.total_blocks = total_phys_blocks_;
    st.total_token_capacity = total_phys_blocks_ * kKvPageSize;
    st.prefix_hit_blocks = prefix_hit_blocks_;
    st.prefix_miss_blocks = prefix_miss_blocks_;
    for (const auto& b : blocks_) {
      if (b.ref_count > 0) {
        ++st.allocated_blocks;
        if (b.ref_count > 1) ++st.shared_blocks;
      } else if (b.finalized) {
        ++st.cached_free_blocks;
      }
    }
    for (int sl : slot_seq_len_) st.active_tokens += sl;
    return st;
  }

  // Returns how many physical blocks are currently allocatable (free + evictable zero-ref cached blocks).
  int available_blocks() const {
    int avail = 0;
    for (const auto& b : blocks_) {
      if (b.ref_count == 0) ++avail;
    }
    return avail;
  }

  // Returns how many physical blocks are currently attached to `slot_id`.
  int slot_block_count(int slot_id) const {
    check_slot(slot_id);
    return static_cast<int>(slot_blocks_[static_cast<size_t>(slot_id)].size());
  }

  // Returns the EXACT number of physical blocks that `prepare_write_range(slot_id, start_pos, count)`
  // will allocate (new logical pages + CoW clones for shared/finalized pages, and 0 for private writable pages).
  int additional_blocks_needed_for_write(int slot_id, int start_pos, int count) const {
    check_slot(slot_id);
    if (count <= 0) return 0;
    const int s0 = std::max(0, start_pos);
    const int b0 = s0 >> kKvPageShift;
    const int b1 = (s0 + count - 1) >> kKvPageShift;
    const auto& sb = slot_blocks_[static_cast<size_t>(slot_id)];
    const int cur_sz = static_cast<int>(sb.size());
    int need = 0;
    if (b1 >= cur_sz) {
      need += (b1 + 1 - cur_sz);
    }
    const int check_hi = std::min(b1, cur_sz - 1);
    for (int lb = b0; lb <= check_hi; ++lb) {
      const int32_t pb = sb[static_cast<size_t>(lb)];
      const auto& blk = blocks_[static_cast<size_t>(pb)];
      if (blk.ref_count != 1 || blk.finalized) {
        need += 1;
      }
    }
    return need;
  }

 private:
  struct PhysBlock {
    int ref_count = 0;
    uint64_t content_hash = 0;
    uint64_t lru_stamp = 0;
    bool finalized = false;
  };

  void check_slot(int slot_id) const {
    if (slot_id < 0 || slot_id >= num_slots_) {
      vx::fail("PagedKvPool: invalid slot_id {} (valid [0, {}))", slot_id, num_slots_);
    }
  }

  void dec_ref(int32_t pb) {
    if (pb < 0 || pb >= total_phys_blocks_) return;
    auto& blk = blocks_[static_cast<size_t>(pb)];
    if (blk.ref_count > 0) blk.ref_count -= 1;
    blk.lru_stamp = ++lru_clock_;
    if (blk.ref_count == 0 && !blk.finalized) {
      free_unhashed_.push_back(pb);
    }
  }

  int32_t alloc_private_block() {
    while (!free_unhashed_.empty()) {
      const int32_t pb = free_unhashed_.back();
      free_unhashed_.pop_back();
      auto& blk = blocks_[static_cast<size_t>(pb)];
      if (blk.ref_count == 0 && !blk.finalized) {
        blk.ref_count = 1;
        blk.content_hash = 0;
        blk.finalized = false;
        blk.lru_stamp = ++lru_clock_;
        return pb;
      }
    }
    // Evict oldest LRU zero-ref finalized prefix cache block.
    int32_t victim = -1;
    uint64_t best_lru = std::numeric_limits<uint64_t>::max();
    for (int b = 0; b < total_phys_blocks_; ++b) {
      const auto& blk = blocks_[static_cast<size_t>(b)];
      if (blk.ref_count == 0 && blk.lru_stamp < best_lru) {
        best_lru = blk.lru_stamp;
        victim = b;
      }
    }
    if (victim < 0) {
      vx::fail("PagedKvPool: physical KV block pool exhausted ({} blocks / {} tokens all actively referenced); "
               "reduce concurrency or increase --kv-pool-tokens / --kv-q4",
               total_phys_blocks_, total_phys_blocks_ * kKvPageSize);
    }
    auto& vblk = blocks_[static_cast<size_t>(victim)];
    if (vblk.finalized && vblk.content_hash != 0) {
      auto it = hash_to_block_.find(vblk.content_hash);
      if (it != hash_to_block_.end() && it->second == victim) {
        hash_to_block_.erase(it);
      }
    }
    vblk.ref_count = 1;
    vblk.content_hash = 0;
    vblk.finalized = false;
    vblk.lru_stamp = ++lru_clock_;
    return victim;
  }

  int num_slots_ = 0;
  int max_context_ = 0;
  int max_blocks_per_slot_ = 0;
  int total_phys_blocks_ = 0;

  std::vector<PhysBlock> blocks_;
  std::vector<int32_t> free_unhashed_;
  std::unordered_map<uint64_t, int32_t> hash_to_block_;

  std::vector<std::vector<int32_t>> slot_blocks_;
  std::vector<int> slot_seq_len_;
  std::vector<std::vector<int32_t>> slot_tokens_;
  std::vector<std::vector<uint64_t>> slot_mm_tags_;

  uint64_t lru_clock_ = 1;
  uint64_t prefix_hit_blocks_ = 0;
  uint64_t prefix_miss_blocks_ = 0;
};

}  // namespace axd::engine
