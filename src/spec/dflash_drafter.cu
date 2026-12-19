#include "spec/dflash_drafter.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/error.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "quant/dequant.h"
#include "quant/fitq.h"

namespace axd::spec {

namespace {

#define AXD_DF_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("DFlash CUDA error at {}:{}: {} ({})", __FILE__, __LINE__,                        \
               cudaGetErrorString(err__), static_cast<int>(err__));                              \
    }                                                                                            \
  } while (0)

constexpr int kIngestChunk = 64;
constexpr int kTopKChunks = 128;  // 128 * 256 * 16 = supports up to 524,288 vocab in <= 16 reg/thread!
constexpr int kMaxSelTopK = 32;

void* df_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_DF_CK(cudaMalloc(&p, nbytes + 64));
  AXD_DF_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

float* df_upload_f32_tensor(const vx::gguf::ModelFiles& mf, std::string_view name, int expected_len) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("DFlash GGUF missing required float tensor '{}'", name);
  if (static_cast<int>(ti->n_elems) != expected_len) {
    vx::fail("DFlash tensor '{}' elems {} != expected {}", name, ti->n_elems, expected_len);
  }
  std::vector<float> host(static_cast<size_t>(expected_len));
  const int ncols = static_cast<int>(ti->shape[0]);
  const int nrows = static_cast<int>(expected_len / std::max(1, ncols));
  const size_t rb = vx::quant::row_bytes(ti->type, ncols);
  const uint8_t* src = mf.tensor_data(*ti);
  for (int r = 0; r < nrows; ++r) {
    vx::quant::dequant_row(ti->type, src + static_cast<size_t>(r) * rb, ncols,
                           host.data() + static_cast<size_t>(r) * ncols);
  }
  float* d = nullptr;
  AXD_DF_CK(cudaMalloc(&d, static_cast<size_t>(expected_len) * sizeof(float)));
  AXD_DF_CK(cudaMemcpy(d, host.data(), static_cast<size_t>(expected_len) * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}

struct DeviceWeight2D {
  uint8_t* d_ptr = nullptr;
  uint32_t type = 0;
  size_t row_bytes = 0;
  int nrows = 0;
  int ncols = 0;
};

DeviceWeight2D df_upload_2d_tensor(const vx::gguf::ModelFiles& mf,
                                   std::string_view name,
                                   int expected_rows,
                                   int expected_cols) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("DFlash GGUF missing required weight tensor '{}'", name);
  if (ti->shape.size() != 2 ||
      static_cast<int>(ti->shape[0]) != expected_cols ||
      static_cast<int>(ti->shape[1]) != expected_rows) {
    vx::fail("DFlash tensor '{}' shape mismatch (expected [{}, {}])", name, expected_cols, expected_rows);
  }
  DeviceWeight2D w;
  w.type = ti->type;
  w.nrows = expected_rows;
  w.ncols = expected_cols;
  w.row_bytes = vx::quant::row_bytes(w.type, w.ncols);
  const size_t total_b = static_cast<size_t>(w.nrows) * w.row_bytes;
  w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
  AXD_DF_CK(cudaMemcpy(w.d_ptr, mf.tensor_data(*ti), total_b, cudaMemcpyHostToDevice));
  return w;
}

DFlashSpec parse_dflash_spec(const vx::gguf::ModelFiles& mf) {
  DFlashSpec s;
  auto u32_or = [&](std::string_view k, int def) -> int {
    const auto* v = mf.kv(k);
    return v ? static_cast<int>(v->as_int()) : def;
  };
  auto f32_or = [&](std::string_view k, float def) -> float {
    const auto* v = mf.kv(k);
    return v ? static_cast<float>(v->as_float()) : def;
  };

  if (const auto* nm = mf.kv("general.name")) s.name = nm->s;
  s.n_layer = u32_or("dflash.block_count", 5);
  s.n_embd = u32_or("dflash.embedding_length", 6656);
  s.n_ff = u32_or("dflash.feed_forward_length", 19968);
  s.n_head = u32_or("dflash.attention.head_count", 32);
  s.n_head_kv = u32_or("dflash.attention.head_count_kv", 8);
  s.head_dim = u32_or("dflash.attention.key_length", s.n_embd / std::max(1, s.n_head));
  s.block_size = std::clamp(u32_or("dflash.block_size", 16), 2, engine::kMaxSpecWindow);
  s.mask_token_id = static_cast<int32_t>(u32_or("dflash.mask_token_id", 4));
  s.rms_eps = f32_or("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
  s.rope_base = f32_or("dflash.rope.freq_base", 1000000.0f);
  s.sliding_window = u32_or("dflash.attention.sliding_window", 2048);
  s.final_logit_softcap = f32_or("dflash.final_logit_softcapping", 0.0f);
  s.input_embedding_scale = f32_or("dflash.input_embedding_scale", 0.0f);
  s.output_multiplier = f32_or("dflash.output_multiplier", 1.0f);

  s.conv_kernel_size = u32_or("dflash.conv_kernel_size", 0);
  s.conv_group_size = u32_or("dflash.conv_group_size", 0);
  s.selector_rank = u32_or("dflash.selector_rank", 0);
  s.selector_top_k = u32_or("dflash.selector_top_k", 0);
  s.is_dflash2 = (s.conv_kernel_size > 0 && s.conv_group_size > 0) ||
                 (s.selector_rank > 0 && s.selector_top_k > 0) ||
                 (mf.tensor("selector_hidden.weight") != nullptr);

  const auto* tids = mf.kv("dflash.target_layer_ids");
  if (!tids || tids->ints.empty()) vx::fail("DFlash GGUF missing 'dflash.target_layer_ids'");
  for (int64_t id : tids->ints) s.target_layer_ids.push_back(static_cast<int32_t>(id));

  s.layer_is_sliding.assign(static_cast<size_t>(s.n_layer), false);
  if (const auto* lt = mf.kv("dflash.layer_types"); lt && !lt->strings.empty()) {
    for (int l = 0; l < s.n_layer && static_cast<size_t>(l) < lt->strings.size(); ++l) {
      s.layer_is_sliding[static_cast<size_t>(l)] = (lt->strings[static_cast<size_t>(l)] == "sliding_attention");
    }
  }

  // Matches `Qwen3DFlashAttention.__init__`:
  //   `is_causal = getattr(config, "is_causal", None)`
  //   `self.is_causal = (layer_type == "sliding_attention") if is_causal is None else bool(is_causal)`
  const auto* causal_kv = mf.kv("dflash.attention.causal");
  s.layer_is_causal.resize(static_cast<size_t>(s.n_layer));
  for (int l = 0; l < s.n_layer; ++l) {
    if (causal_kv) {
      s.layer_is_causal[static_cast<size_t>(l)] = (causal_kv->as_int() != 0);
    } else {
      s.layer_is_causal[static_cast<size_t>(l)] = s.layer_is_sliding[static_cast<size_t>(l)];
    }
  }
  return s;
}

static __global__ void __launch_bounds__(256) k_unpack_bf16_taps(
    const uint16_t* __restrict__ src_bf16,
    const int32_t* __restrict__ row_indices,
    int row_offset, int count, int D,
    float* __restrict__ dst_f32) {
  const int total = count * D;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int r = idx / D;
    const int c = idx - r * D;
    const int src_row = row_indices ? row_indices[r] : (row_offset + r);
    const uint32_t bits = static_cast<uint32_t>(src_bf16[static_cast<size_t>(src_row) * D + c]) << 16;
    dst_f32[idx] = __uint_as_float(bits);
  }
}

static __global__ void __launch_bounds__(256) k_fill_mask_embeddings(
    const float* __restrict__ d_mask_embd, int n_embd, int num_mask_rows,
    float* __restrict__ d_x_after_root) {
  const int total = num_mask_rows * n_embd;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    d_x_after_root[idx] = d_mask_embd[idx % n_embd];
  }
}

static __global__ void __launch_bounds__(256) k_scale_and_softcap_inplace(
    float* __restrict__ logits, int total, float mult, float softcap) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    float v = logits[idx] * mult;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    logits[idx] = v;
  }
}

// Exact `GroupedDynamicCausalConv` (`_grouped_dynamic_convolve`, out-of-place `x_in -> x_out`):
// `base_kernel`: `[2, kernel_size, H]`
// `dynamic`:     `[q_len, 2, kernel_size, groups]` where `groups = H / group_size`
static __global__ void __launch_bounds__(256) k_grouped_dynamic_causal_conv(
    const float* __restrict__ x_in,
    const float* __restrict__ dynamic,
    const float* __restrict__ base_kernel,
    int q_len, int H, int kernel_size, int group_size, int stage,
    float* __restrict__ x_out) {
  const int total = q_len * H;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int t = idx / H;
  const int c = idx - t * H;
  const int groups = H / group_size;
  const int g = c / group_size;

  float acc = 0.0f;
  const int lim = (kernel_size < (t + 1)) ? kernel_size : (t + 1);
  for (int off = 0; off < lim; ++off) {
    const float val = x_in[static_cast<size_t>(t - off) * H + c];
    const float bk = base_kernel[static_cast<size_t>(stage * kernel_size + off) * H + c];
    const float dk = dynamic[static_cast<size_t>((t * 2 + stage) * kernel_size + off) * groups + g];
    acc = __fmaf_rn(bk + dk, val, acc);
  }
  x_out[idx] = acc;
}

// Two-stage exact Top-K (`top_k <= 32`) over `[n_draft, n_vocab]` logits in VRAM:
// Stage 1: `grid = dim3(kTopKChunks, n_draft)`, `block = 256`. Reads `d_logits` ONCE into registers!
static __global__ void __launch_bounds__(256) k_topk_stage1(
    const float* __restrict__ logits, int n_vocab, int top_k,
    float* __restrict__ stage1_val, int32_t* __restrict__ stage1_idx) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

  const int chunk_id = static_cast<int>(blockIdx.x);
  const int pos = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<size_t>(pos) * n_vocab;
  float my_v[16];
  int32_t my_i[16];
  int my_cnt = 0;
  const int stride = kTopKChunks * 256;
  for (int i = chunk_id * 256 + tid; i < n_vocab && my_cnt < 16; i += stride) {
    my_v[my_cnt] = row[i];
    my_i[my_cnt] = i;
    ++my_cnt;
  }

  const size_t out_base = (static_cast<size_t>(pos) * kTopKChunks + chunk_id) * top_k;
  for (int pick = 0; pick < top_k; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    int best_slot = -1;
    for (int s = 0; s < my_cnt; ++s) {
      const float v = my_v[s];
      const int32_t idx = my_i[s];
      if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
        best_slot = s;
      }
    }

    float wv = best_v;
    int32_t wi = best_i;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = wv;
      s_idx[warp] = wi;
    }
    __syncthreads();

    if (warp == 0) {
      float gv = (lane < 8) ? s_val[lane] : -1e38f;
      int32_t gi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
        if (ov > gv || (ov == gv && oi < gi)) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        stage1_val[out_base + pick] = gv;
        stage1_idx[out_base + pick] = (gi == 0x7FFFFFFF) ? 0 : gi;
      }
    }
    __syncthreads();

    if (best_slot >= 0 && best_i == s_win_idx) {
      my_v[best_slot] = -1e38f;
    }
    __syncthreads();
  }
}

// Stage 2: `grid = n_draft`, `block = 256`. Reduces `kTopKChunks * top_k` (`<= 4096`) -> exact global `top_k`!
static __global__ void __launch_bounds__(256) k_topk_stage2(
    const float* __restrict__ stage1_val, const int32_t* __restrict__ stage1_idx,
    int top_k, float* __restrict__ out_val, int32_t* __restrict__ out_idx) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

  const int pos = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int total_cands = kTopKChunks * top_k;
  const size_t in_base = static_cast<size_t>(pos) * total_cands;
  float my_v[16];
  int32_t my_i[16];
  int my_cnt = 0;
  for (int c = tid; c < total_cands && my_cnt < 16; c += 256) {
    my_v[my_cnt] = stage1_val[in_base + c];
    my_i[my_cnt] = stage1_idx[in_base + c];
    ++my_cnt;
  }

  const size_t out_base = static_cast<size_t>(pos) * top_k;
  for (int pick = 0; pick < top_k; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    int best_slot = -1;
    for (int s = 0; s < my_cnt; ++s) {
      const float v = my_v[s];
      const int32_t idx = my_i[s];
      if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
        best_slot = s;
      }
    }

    float wv = best_v;
    int32_t wi = best_i;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = wv;
      s_idx[warp] = wi;
    }
    __syncthreads();

    if (warp == 0) {
      float gv = (lane < 8) ? s_val[lane] : -1e38f;
      int32_t gi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
        if (ov > gv || (ov == gv && oi < gi)) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        out_val[out_base + pick] = gv;
        out_idx[out_base + pick] = (gi == 0x7FFFFFFF) ? 0 : gi;
      }
    }
    __syncthreads();

    if (best_slot >= 0 && best_i == s_win_idx) {
      my_v[best_slot] = -1e38f;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ float dequant_cb_elem(const uint8_t* cb_base, uint32_t cb_type, size_t cb_rb,
                                                 int32_t tok_id, int r) {
  const uint8_t* row = cb_base + static_cast<size_t>(tok_id) * cb_rb;
  if (cb_type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
    const uint8_t* blk = row + static_cast<size_t>(r >> 5) * 34;
    const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
    const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[r & 31];
    return static_cast<float>(q) * d;
  }
  if (cb_type == static_cast<uint32_t>(vx::GgmlType::F16)) {
    return __half2float(reinterpret_cast<const __half*>(row)[r]);
  }
  if (cb_type == static_cast<uint32_t>(vx::GgmlType::BF16)) {
    const uint16_t u = reinterpret_cast<const uint16_t*>(row)[r];
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
  }
  return reinterpret_cast<const float*>(row)[r];
}

__device__ __forceinline__ double splitmix64_u01(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x = x ^ (x >> 31);
  return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

// DFlash-2 `CandidateSelector.select` sequential trilinear path walk (`1` CTA of `256` threads):
//   `scores[k] = unary[pos, k] + sum_{r=0}^{rank-1} (pred_cb[pred, r] * sel_h[pos, r] * succ_cb[cand[pos, k], r])`
static __global__ void __launch_bounds__(256) k_dflash2_selector_walk(
    const float* __restrict__ cand_unary,      // [n_draft, top_k]
    const int32_t* __restrict__ cand_ids,      // [n_draft, top_k]
    const float* __restrict__ sel_hidden,      // [n_draft, rank]
    const uint8_t* __restrict__ pred_cb, uint32_t pred_type, size_t pred_rb,
    const uint8_t* __restrict__ succ_cb, uint32_t succ_type, size_t succ_rb,
    int n_vocab, int n_draft, int rank, int top_k,
    int32_t root_token, float temperature, uint64_t rng_seed,
    int32_t* __restrict__ draft_tokens_out,    // [n_draft]
    float* __restrict__ cand_probs_out) {      // [n_draft, top_k] (when temperature > 0)
  __shared__ float s_wsum[8];
  __shared__ float s_scores[kMaxSelTopK];
  __shared__ int32_t s_pred;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) s_pred = (root_token >= 0 && root_token < n_vocab) ? root_token : 0;
  __syncthreads();

  for (int pos = 0; pos < n_draft; ++pos) {
    const int32_t pred = s_pred;
    float ph[2] = {0.0f, 0.0f};
    for (int u = 0; u < 2; ++u) {
      const int r = u * 256 + tid;
      if (r < rank) {
        ph[u] = dequant_cb_elem(pred_cb, pred_type, pred_rb, pred, r) *
                sel_hidden[static_cast<size_t>(pos) * rank + r];
      }
    }

    for (int k = 0; k < top_k; ++k) {
      int32_t cid = cand_ids[static_cast<size_t>(pos) * top_k + k];
      if (cid < 0 || cid >= n_vocab) cid = 0;
      float dot = 0.0f;
      for (int u = 0; u < 2; ++u) {
        const int r = u * 256 + tid;
        if (r < rank) {
          dot = __fmaf_rn(ph[u], dequant_cb_elem(succ_cb, succ_type, succ_rb, cid, r), dot);
        }
      }
      dot = kern::gpu::warp_reduce_sum(dot);
      if (lane == 0) s_wsum[warp] = dot;
      __syncthreads();

      if (warp == 0) {
        float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
        tot = kern::gpu::warp_reduce_sum(tot);
        if (lane == 0) {
          s_scores[k] = cand_unary[static_cast<size_t>(pos) * top_k + k] + tot;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      int chosen_k = 0;
      if (temperature <= 0.0f) {
        float best_s = s_scores[0];
        for (int k = 1; k < top_k; ++k) {
          if (s_scores[k] > best_s) {
            best_s = s_scores[k];
            chosen_k = k;
          }
        }
      } else {
        const float inv_t = 1.0f / fmaxf(1e-5f, temperature);
        float mx = -1e38f;
        for (int k = 0; k < top_k; ++k) mx = fmaxf(mx, s_scores[k] * inv_t);
        float q_loc[kMaxSelTopK];
        double qsum = 0.0;
        for (int k = 0; k < top_k; ++k) {
          const float e = expf(s_scores[k] * inv_t - mx);
          q_loc[k] = e;
          qsum += static_cast<double>(e);
        }
        const float inv_q = static_cast<float>(1.0 / fmax(1e-30, qsum));
        for (int k = 0; k < top_k; ++k) {
          q_loc[k] *= inv_q;
          if (cand_probs_out) cand_probs_out[static_cast<size_t>(pos) * top_k + k] = q_loc[k];
        }
        double r_u = splitmix64_u01(rng_seed + static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL);
        int last_nz = 0;
        chosen_k = -1;
        for (int k = 0; k < top_k; ++k) {
          if (q_loc[k] > 0.0f) last_nz = k;
          r_u -= static_cast<double>(q_loc[k]);
          if (r_u <= 0.0 && q_loc[k] > 0.0f) {
            chosen_k = k;
            break;
          }
        }
        if (chosen_k < 0) chosen_k = last_nz;
      }
      const int32_t next_pred = cand_ids[static_cast<size_t>(pos) * top_k + chosen_k];
      s_pred = (next_pred >= 0 && next_pred < n_vocab) ? next_pred : 0;
      draft_tokens_out[pos] = s_pred;
    }
    __syncthreads();
  }
}

static __global__ void __launch_bounds__(256) k_ctx_kv_prep_and_cache_write(
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm_w,
    int M, int n_head_kv, int head_dim,
    float rope_base, float rms_eps,
    bool is_sliding, int kv_cap_tokens, int start_pos,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache) {
  __shared__ float k_smem[8][256];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int work_items = M * n_head_kv;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / n_head_kv;
    const int hkv = item - m * n_head_kv;
    const int pos = start_pos + m;
    const int slot = is_sliding ? (pos % kv_cap_tokens) : pos;
    const size_t elem_off = (static_cast<size_t>(slot) * n_head_kv + hkv) * head_dim;

    const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
    const float* vh_in = v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
    __half* kh_dst = k_cache + elem_off;
    __half* vh_dst = v_cache + elem_off;

    const int n_per_lane = head_dim >> 5;
    float kvals[8];
    float sq = 0.0f;
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      const float kv = kh_in[d];
      kvals[u] = kv;
      sq += kv * kv;
      vh_dst[d] = __float2half_rn(vh_in[d]);
    }
    sq = kern::gpu::warp_reduce_sum(sq);
    const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      k_smem[warp][d] = kvals[u] * (inv_rms * k_norm_w[d]);
    }
    __syncwarp();

    const int half_dim = head_dim >> 1;
    const float denom = static_cast<float>(head_dim);
    for (int pair = lane; pair < half_dim; pair += 32) {
      const float freq = powf(rope_base, -static_cast<float>(2 * pair) / denom);
      const float ang = static_cast<float>(pos) * freq;
      float s, c;
      __sincosf(ang, &s, &c);
      const float x0 = k_smem[warp][pair];
      const float x1 = k_smem[warp][pair + half_dim];
      k_smem[warp][pair] = x0 * c - x1 * s;
      k_smem[warp][pair + half_dim] = x1 * c + x0 * s;
    }
    __syncwarp();

    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      kh_dst[d] = __float2half_rn(k_smem[warp][d]);
    }
  }
}

}  // namespace

bool is_dflash_gguf(const vx::gguf::ModelFiles& mf) {
  const auto* arch = mf.kv("general.architecture");
  return arch != nullptr && (arch->s == "dflash" || arch->s == "dflash2");
}

uint64_t estimate_dflash_vram_bytes(const vx::gguf::ModelFiles& mf, int max_context) {
  const auto s = parse_dflash_spec(mf);
  uint64_t weight_b = 0;
  for (const auto* ti : mf.tensors()) weight_b += ti->nbytes + 64;

  uint64_t kv_b = 0;
  for (int l = 0; l < s.n_layer; ++l) {
    const bool swa = s.layer_is_sliding[static_cast<size_t>(l)] && s.sliding_window > 0;
    const int cap = swa ? (s.sliding_window + engine::kPrefillChunkSize + engine::kMaxSpecWindow + 8)
                        : (max_context + engine::kMaxSpecWindow + 8);
    kv_b += static_cast<uint64_t>(cap) * 2ull * s.kv_dim() * sizeof(__half);
  }
  const uint64_t tap_b = static_cast<uint64_t>(engine::kPrefillChunkSize) * s.concat_tap_dim() * sizeof(uint16_t);
  const uint64_t scratch_b = 144ull * 1024 * 1024;
  return weight_b + kv_b + tap_b + scratch_b;
}

struct DFlashDrafter::Impl {
  struct LayerGpu {
    bool is_sliding = false;
    bool is_causal = true;
    int swa_ring_cap = 0;
    int kv_cap_tokens = 0;

    float* d_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;

    DeviceWeight2D wq;
    DeviceWeight2D wk;
    DeviceWeight2D wv;
    DeviceWeight2D wo;
    DeviceWeight2D ffn_gate;
    DeviceWeight2D ffn_up;
    DeviceWeight2D ffn_down;

    // Optional DFlash-2 `GroupedDynamicCausalConv`
    bool has_attn_conv = false;
    float* d_attn_conv_base = nullptr;      // [2 * kernel_size * n_embd]
    DeviceWeight2D w_attn_conv_proj;        // [2 * kernel_size * groups, n_embd]
    bool has_ffn_conv = false;
    float* d_ffn_conv_base = nullptr;       // [2 * kernel_size * n_embd]
    DeviceWeight2D w_ffn_conv_proj;         // [2 * kernel_size * groups, n_embd]

    __half* d_k_cache = nullptr;
    __half* d_v_cache = nullptr;
  };

  DFlashSpec spec;
  engine::HybridDenseEngine& target;
  int device = 0;
  int max_context = 4096;
  int committed_len = 0;
  int max_committed_since_reset = 0;
  float eff_embd_scale = 1.0f;
  bool use_wmma_fp16 = false;

  double total_ms = 0.0;
  uint64_t calls = 0;

  cudaStream_t stream = nullptr;

  DeviceWeight2D w_fc;
  float* d_hidden_norm = nullptr;
  float* d_output_norm = nullptr;
  std::vector<LayerGpu> layers;

  // Optional DFlash-2 `CandidateSelector`
  bool has_selector = false;
  DeviceWeight2D w_sel_hidden;  // [selector_rank, n_embd]
  DeviceWeight2D w_sel_pred;    // [n_vocab, selector_rank] (Q8_0 / F16 / F32)
  DeviceWeight2D w_sel_succ;    // [n_vocab, selector_rank] (Q8_0 / F16 / F32)

  float* d_mask_embd = nullptr;
  float* h_root_embd_pin = nullptr;

  // Scratch workspace
  float* d_tap_f32 = nullptr;
  float* d_fc_out = nullptr;
  float* d_ctx_feat = nullptr;
  float* d_x = nullptr;
  float* d_x_norm = nullptr;
  float* d_conv_tmp = nullptr;     // [kMaxSpecWindow, n_embd] (out-of-place conv buffer)
  float* d_conv_dyn = nullptr;     // [kMaxSpecWindow, conv_proj_dim]
  float* d_q = nullptr;
  float* d_k_raw = nullptr;
  float* d_v_raw = nullptr;
  float* d_attn_out = nullptr;
  float* d_proj_tmp = nullptr;
  float* d_gate_buf = nullptr;
  float* d_up_buf = nullptr;
  float* d_logits = nullptr;
  int32_t* d_argmax = nullptr;
  int32_t* d_row_idx = nullptr;
  int32_t* d_positions = nullptr;
  int32_t* d_slots_swa = nullptr;
  uint32_t* d_bidir_mask = nullptr;
  kern::gpu::FitqAct128* d_xq = nullptr;
  __half* d_x_rot_f16 = nullptr;

  // DFlash-2 `CandidateSelector` scratch
  float* d_topk_s1_val = nullptr;   // [kMaxSpecWindow * kTopKChunks * kMaxSelTopK]
  int32_t* d_topk_s1_idx = nullptr; // [kMaxSpecWindow * kTopKChunks * kMaxSelTopK]
  float* d_cand_unary = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  int32_t* d_cand_ids = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  float* d_cand_probs = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  float* d_sel_hidden = nullptr;    // [kMaxSpecWindow * selector_rank]

  Impl(const vx::gguf::ModelFiles& mf,
       engine::HybridDenseEngine& tgt,
       int dev,
       int max_ctx)
      : spec(parse_dflash_spec(mf)), target(tgt), device(dev), max_context(max_ctx) {
    if (spec.n_embd != target.spec().n_embd) {
      vx::fail("DFlash n_embd ({}) != target n_embd ({})", spec.n_embd, target.spec().n_embd);
    }
    if (spec.head_dim > 256 || (spec.head_dim % 32) != 0) {
      vx::fail("DFlash head_dim {} unsupported (expected multiple of 32 <= 256)", spec.head_dim);
    }

    AXD_DF_CK(cudaSetDevice(device));
    AXD_DF_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    use_wmma_fp16 = kern::gpu::device_prefers_wmma_fp16();

    eff_embd_scale = (spec.input_embedding_scale > 0.0f) ? spec.input_embedding_scale : 1.0f;
    if (const char* env_sc = std::getenv("AXD_DFLASH_EMBD_SCALE"); env_sc && env_sc[0] != '\0') {
      if (std::strcmp(env_sc, "target") == 0) {
        eff_embd_scale = target.spec().embd_scale;
      } else {
        eff_embd_scale = std::strtof(env_sc, nullptr);
      }
    }

    w_fc = df_upload_2d_tensor(mf, "fc.weight", spec.n_embd, spec.concat_tap_dim());
    d_hidden_norm = df_upload_f32_tensor(mf, "hidden_norm.weight", spec.n_embd);
    d_output_norm = df_upload_f32_tensor(mf, "output_norm.weight", spec.n_embd);

    const int n_vocab = target.spec().n_vocab;
    if (mf.tensor("selector_hidden.weight") != nullptr) {
      if (spec.selector_rank <= 0) spec.selector_rank = static_cast<int>(mf.tensor("selector_hidden.weight")->shape[1]);
      if (spec.selector_top_k <= 0) spec.selector_top_k = 16;
      if (spec.selector_rank > 512) vx::fail("DFlash-2 selector_rank={} > 512 unsupported", spec.selector_rank);
      if (spec.selector_top_k > kMaxSelTopK) {
        vx::fail("DFlash-2 selector_top_k={} > {} unsupported", spec.selector_top_k, kMaxSelTopK);
      }
      w_sel_hidden = df_upload_2d_tensor(mf, "selector_hidden.weight", spec.selector_rank, spec.n_embd);
      w_sel_pred = df_upload_2d_tensor(mf, "selector_predecessor.weight", n_vocab, spec.selector_rank);
      w_sel_succ = df_upload_2d_tensor(mf, "selector_successor.weight", n_vocab, spec.selector_rank);
      has_selector = true;
      spec.is_dflash2 = true;
    }

    layers.resize(static_cast<size_t>(spec.n_layer));
    bool any_conv = false;
    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      const std::string p = "blk." + std::to_string(l) + ".";
      lg.is_sliding = spec.layer_is_sliding[static_cast<size_t>(l)] && (spec.sliding_window > 0);
      lg.is_causal = spec.layer_is_causal[static_cast<size_t>(l)];
      lg.swa_ring_cap = lg.is_sliding ? (spec.sliding_window + engine::kPrefillChunkSize) : 0;
      lg.kv_cap_tokens = lg.is_sliding ? (lg.swa_ring_cap + engine::kMaxSpecWindow + 8)
                                       : (max_context + engine::kMaxSpecWindow + 8);

      lg.d_attn_norm = df_upload_f32_tensor(mf, p + "attn_norm.weight", spec.n_embd);
      lg.d_ffn_norm = df_upload_f32_tensor(mf, p + "ffn_norm.weight", spec.n_embd);
      lg.d_q_norm = df_upload_f32_tensor(mf, p + "attn_q_norm.weight", spec.head_dim);
      lg.d_k_norm = df_upload_f32_tensor(mf, p + "attn_k_norm.weight", spec.head_dim);

      lg.wq = df_upload_2d_tensor(mf, p + "attn_q.weight", spec.q_dim(), spec.n_embd);
      lg.wk = df_upload_2d_tensor(mf, p + "attn_k.weight", spec.kv_dim(), spec.n_embd);
      lg.wv = df_upload_2d_tensor(mf, p + "attn_v.weight", spec.kv_dim(), spec.n_embd);
      lg.wo = df_upload_2d_tensor(mf, p + "attn_output.weight", spec.n_embd, spec.q_dim());
      lg.ffn_gate = df_upload_2d_tensor(mf, p + "ffn_gate.weight", spec.n_ff, spec.n_embd);
      lg.ffn_up = df_upload_2d_tensor(mf, p + "ffn_up.weight", spec.n_ff, spec.n_embd);
      lg.ffn_down = df_upload_2d_tensor(mf, p + "ffn_down.weight", spec.n_embd, spec.n_ff);

      if (mf.tensor(p + "attn_conv_base.weight") != nullptr) {
        if (spec.conv_kernel_size <= 0) spec.conv_kernel_size = 2;
        if (spec.conv_group_size <= 0) spec.conv_group_size = 16;
        const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
        lg.d_attn_conv_base = df_upload_f32_tensor(mf, p + "attn_conv_base.weight", base_elems);
        lg.w_attn_conv_proj = df_upload_2d_tensor(mf, p + "attn_conv_proj.weight", spec.conv_proj_dim(), spec.n_embd);
        lg.has_attn_conv = true;
        any_conv = true;
      }
      if (mf.tensor(p + "ffn_conv_base.weight") != nullptr) {
        if (spec.conv_kernel_size <= 0) spec.conv_kernel_size = 2;
        if (spec.conv_group_size <= 0) spec.conv_group_size = 16;
        const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
        lg.d_ffn_conv_base = df_upload_f32_tensor(mf, p + "ffn_conv_base.weight", base_elems);
        lg.w_ffn_conv_proj = df_upload_2d_tensor(mf, p + "ffn_conv_proj.weight", spec.conv_proj_dim(), spec.n_embd);
        lg.has_ffn_conv = true;
        any_conv = true;
      }

      const size_t kv_bytes = static_cast<size_t>(lg.kv_cap_tokens) * spec.kv_dim() * sizeof(__half);
      AXD_DF_CK(cudaMalloc(&lg.d_k_cache, kv_bytes));
      AXD_DF_CK(cudaMalloc(&lg.d_v_cache, kv_bytes));
      AXD_DF_CK(cudaMemset(lg.d_k_cache, 0, kv_bytes));
      AXD_DF_CK(cudaMemset(lg.d_v_cache, 0, kv_bytes));
    }

    // Raw unnormalized token embedding lookup (`_raw_input_embeddings` — NO `embed_norm`!)
    AXD_DF_CK(cudaMallocHost(&h_root_embd_pin, static_cast<size_t>(spec.n_embd) * sizeof(float)));
    target.dequant_token_embedding(spec.mask_token_id, h_root_embd_pin, eff_embd_scale);
    AXD_DF_CK(cudaMalloc(&d_mask_embd, static_cast<size_t>(spec.n_embd) * sizeof(float)));
    AXD_DF_CK(cudaMemcpy(d_mask_embd, h_root_embd_pin,
                         static_cast<size_t>(spec.n_embd) * sizeof(float), cudaMemcpyHostToDevice));

    const size_t ic = static_cast<size_t>(kIngestChunk);
    const size_t mw = static_cast<size_t>(engine::kMaxSpecWindow);

    AXD_DF_CK(cudaMalloc(&d_tap_f32, ic * spec.concat_tap_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_fc_out, ic * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_ctx_feat, ic * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_x, mw * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_x_norm, mw * spec.n_embd * sizeof(float)));
    if (any_conv) {
      AXD_DF_CK(cudaMalloc(&d_conv_tmp, mw * spec.n_embd * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_conv_dyn, mw * spec.conv_proj_dim() * sizeof(float)));
    }
    AXD_DF_CK(cudaMalloc(&d_q, mw * spec.q_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_k_raw, ic * spec.kv_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_v_raw, ic * spec.kv_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_attn_out, mw * spec.q_dim() * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_proj_tmp, mw * spec.n_embd * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_gate_buf, mw * spec.n_ff * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_up_buf, mw * spec.n_ff * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_logits, mw * n_vocab * sizeof(float)));
    AXD_DF_CK(cudaMalloc(&d_argmax, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_row_idx, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_positions, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_slots_swa, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_bidir_mask, mw * sizeof(uint32_t)));

    if (has_selector) {
      const size_t s1_elems = mw * kTopKChunks * kMaxSelTopK;
      const size_t ck_elems = mw * kMaxSelTopK;
      AXD_DF_CK(cudaMalloc(&d_topk_s1_val, s1_elems * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_topk_s1_idx, s1_elems * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&d_cand_unary, ck_elems * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_cand_ids, ck_elems * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&d_cand_probs, ck_elems * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_sel_hidden, mw * spec.selector_rank * sizeof(float)));
    }

    const int max_k = std::max({spec.concat_tap_dim(), spec.n_embd, spec.q_dim(), spec.n_ff});
    const int max_nb128 = (max_k + 127) / 128;
    AXD_DF_CK(cudaMalloc(&d_xq, ic * max_nb128 * sizeof(kern::gpu::FitqAct128)));
    if (use_wmma_fp16) {
      AXD_DF_CK(cudaMalloc(&d_x_rot_f16, ic * max_nb128 * 128 * sizeof(__half)));
    }
  }

  ~Impl() {
    auto cf = [](void* p) { if (p) (void)cudaFree(p); };
    for (auto& lg : layers) {
      cf(lg.d_attn_norm); cf(lg.d_ffn_norm); cf(lg.d_q_norm); cf(lg.d_k_norm);
      cf(lg.wq.d_ptr); cf(lg.wk.d_ptr); cf(lg.wv.d_ptr); cf(lg.wo.d_ptr);
      cf(lg.ffn_gate.d_ptr); cf(lg.ffn_up.d_ptr); cf(lg.ffn_down.d_ptr);
      cf(lg.d_attn_conv_base); cf(lg.w_attn_conv_proj.d_ptr);
      cf(lg.d_ffn_conv_base); cf(lg.w_ffn_conv_proj.d_ptr);
      cf(lg.d_k_cache); cf(lg.d_v_cache);
    }
    cf(w_fc.d_ptr); cf(d_hidden_norm); cf(d_output_norm);
    cf(w_sel_hidden.d_ptr); cf(w_sel_pred.d_ptr); cf(w_sel_succ.d_ptr);
    cf(d_mask_embd);
    if (h_root_embd_pin) (void)cudaFreeHost(h_root_embd_pin);
    cf(d_tap_f32); cf(d_fc_out); cf(d_ctx_feat); cf(d_x); cf(d_x_norm);
    cf(d_conv_tmp); cf(d_conv_dyn);
    cf(d_q); cf(d_k_raw); cf(d_v_raw); cf(d_attn_out); cf(d_proj_tmp);
    cf(d_gate_buf); cf(d_up_buf); cf(d_logits); cf(d_argmax);
    cf(d_row_idx); cf(d_positions); cf(d_slots_swa); cf(d_bidir_mask);
    cf(d_topk_s1_val); cf(d_topk_s1_idx); cf(d_cand_unary); cf(d_cand_ids);
    cf(d_cand_probs); cf(d_sel_hidden);
    cf(d_xq); cf(d_x_rot_f16);
    if (stream) (void)cudaStreamDestroy(stream);
  }

  void quant_act(const float* d_in, int ncols, int M) {
    kern::gpu::launch_quantize_fitq_act(stream, d_in, ncols, M, ncols, d_xq, nullptr, nullptr,
                                        (use_wmma_fp16 && M >= 2) ? d_x_rot_f16 : nullptr);
  }

  void linear_prequant(const DeviceWeight2D& w, const float* d_in, int M, float* d_out) {
    kern::gpu::launch_dense_linear_cuda(stream, w.type, w.d_ptr, w.row_bytes, w.nrows, w.ncols,
                                        d_in, w.ncols, d_xq, nullptr, nullptr, M, d_out, w.nrows,
                                        /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                        (use_wmma_fp16 && M >= 2) ? d_x_rot_f16 : nullptr);
  }

  void linear_proj(const DeviceWeight2D& w, const float* d_in, int M, float* d_out) {
    if (vx::quant::fitq::is_fitq(static_cast<int>(w.type))) {
      quant_act(d_in, w.ncols, M);
    }
    linear_prequant(w, d_in, M, d_out);
  }

  void ingest_chunk_internal(const uint16_t* d_taps_bf16,
                             const int32_t* h_indices_or_null,
                             int row_offset,
                             int start_pos,
                             int chunk) {
    if (chunk <= 0) return;
    const int concat_d = spec.concat_tap_dim();
    if (h_indices_or_null) {
      AXD_DF_CK(cudaMemcpyAsync(d_row_idx, h_indices_or_null,
                                static_cast<size_t>(chunk) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream));
    }
    const int tot = chunk * concat_d;
    k_unpack_bf16_taps<<<(tot + 255) / 256, 256, 0, stream>>>(
        d_taps_bf16, h_indices_or_null ? d_row_idx : nullptr, row_offset, chunk, concat_d, d_tap_f32);

    linear_proj(w_fc, d_tap_f32, chunk, d_fc_out);
    kern::gpu::k_rmsnorm_rows<<<chunk, 256, 0, stream>>>(
        d_fc_out, spec.n_embd, d_hidden_norm, spec.n_embd, spec.rms_eps, /*add_unit_offset=*/false,
        d_ctx_feat, spec.n_embd);

    if (vx::quant::fitq::is_fitq(static_cast<int>(layers[0].wk.type))) {
      quant_act(d_ctx_feat, spec.n_embd, chunk);
    }

    const int kv_items = chunk * spec.n_head_kv;
    const int kv_grid = std::min(1024, (kv_items + 7) / 8);

    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      if (start_pos + chunk > (lg.is_sliding ? (max_context + 65536) : lg.kv_cap_tokens)) {
        vx::fail("DFlashDrafter: context overflow at pos {} (cap={})", start_pos + chunk, lg.kv_cap_tokens);
      }
      linear_prequant(lg.wk, d_ctx_feat, chunk, d_k_raw);
      linear_prequant(lg.wv, d_ctx_feat, chunk, d_v_raw);

      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      k_ctx_kv_prep_and_cache_write<<<kv_grid, 256, 0, stream>>>(
          d_k_raw, d_v_raw, lg.d_k_norm,
          chunk, spec.n_head_kv, spec.head_dim,
          spec.rope_base, spec.rms_eps,
          lg.is_sliding, ring_or_cap, start_pos,
          lg.d_k_cache, lg.d_v_cache);
    }
  }
};

DFlashDrafter::DFlashDrafter(const vx::gguf::ModelFiles& mf,
                             engine::HybridDenseEngine& target,
                             int device,
                             int max_context)
    : impl_(std::make_unique<Impl>(mf, target, device, max_context)) {}

DFlashDrafter::~DFlashDrafter() = default;

const DFlashSpec& DFlashDrafter::spec() const { return impl_->spec; }
int DFlashDrafter::block_size() const { return impl_->spec.block_size; }
bool DFlashDrafter::has_candidate_selector() const { return impl_->has_selector; }
int DFlashDrafter::selector_top_k() const { return impl_->spec.selector_top_k; }
int DFlashDrafter::committed_len() const { return impl_->committed_len; }
double DFlashDrafter::total_draft_ms() const { return impl_->total_ms; }
uint64_t DFlashDrafter::draft_calls() const { return impl_->calls; }

void DFlashDrafter::reset_kv() {
  impl_->committed_len = 0;
  impl_->max_committed_since_reset = 0;
}

void DFlashDrafter::truncate_kv(int new_len) {
  impl_->committed_len = std::clamp(new_len, 0, impl_->committed_len);
}

bool DFlashDrafter::can_reuse_kv_prefix(int prefix_len) const {
  if (prefix_len <= 0 || prefix_len > impl_->committed_len || prefix_len >= impl_->max_context) {
    return false;
  }
  for (int l = 0; l < impl_->spec.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (!lg.is_sliding) continue;
    const int overwritten_end = std::max(0, impl_->max_committed_since_reset - lg.swa_ring_cap);
    const int oldest_needed = std::max(0, prefix_len - impl_->spec.sliding_window + 1);
    if (overwritten_end > oldest_needed) return false;
  }
  return true;
}

void DFlashDrafter::ingest_contiguous_taps(const uint16_t* d_taps_bf16, int start_pos, int num_tokens) {
  if (!d_taps_bf16 || num_tokens <= 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  for (int off = 0; off < num_tokens; off += kIngestChunk) {
    const int chunk = std::min(kIngestChunk, num_tokens - off);
    impl_->ingest_chunk_internal(d_taps_bf16, nullptr, off, start_pos + off, chunk);
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->committed_len = std::max(impl_->committed_len, start_pos + num_tokens);
  impl_->max_committed_since_reset = std::max(impl_->max_committed_since_reset, impl_->committed_len);
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::ingest_indexed_taps(const uint16_t* d_taps_bf16,
                                        std::span<const int32_t> row_indices,
                                        int start_pos) {
  if (!d_taps_bf16 || row_indices.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const int total = static_cast<int>(row_indices.size());
  for (int off = 0; off < total; off += kIngestChunk) {
    const int chunk = std::min(kIngestChunk, total - off);
    impl_->ingest_chunk_internal(d_taps_bf16, row_indices.data() + off, 0, start_pos + off, chunk);
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->committed_len = start_pos + total;
  impl_->max_committed_since_reset = std::max(impl_->max_committed_since_reset, impl_->committed_len);
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::propose_block(int32_t root_token,
                                  int verify_size,
                                  int32_t* draft_tokens_out,
                                  float* logits_out,
                                  float temperature,
                                  uint64_t rng_seed,
                                  int32_t* sparse_cand_ids_out,
                                  float* sparse_cand_probs_out) {
  if (verify_size <= 1) return;
  const int q_len = std::min(verify_size, impl_->spec.block_size);
  const int n_draft = q_len - 1;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const auto& s = impl_->spec;
  const int start = impl_->committed_len;

  // 1) Build raw unnormalized noise embedding `[root_token, mask_token_id x (q_len - 1)]`:
  impl_->target.dequant_token_embedding(root_token, impl_->h_root_embd_pin, impl_->eff_embd_scale);
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_x, impl_->h_root_embd_pin,
                            static_cast<size_t>(s.n_embd) * sizeof(float),
                            cudaMemcpyHostToDevice, impl_->stream));
  const int mask_elems = n_draft * s.n_embd;
  k_fill_mask_embeddings<<<(mask_elems + 255) / 256, 256, 0, impl_->stream>>>(
      impl_->d_mask_embd, s.n_embd, n_draft, impl_->d_x + s.n_embd);

  int swa_ring = std::max(s.sliding_window, 512);
  for (const auto& lg : impl_->layers) {
    if (lg.is_sliding) {
      swa_ring = lg.swa_ring_cap;
      break;
    }
  }
  int32_t h_pos[engine::kMaxSpecWindow];
  int32_t h_swa_slots[engine::kMaxSpecWindow];
  uint32_t h_bidir[engine::kMaxSpecWindow];
  const uint32_t full_mask = (q_len >= 32) ? 0xFFFFFFFFu : ((1u << q_len) - 1u);
  for (int m = 0; m < q_len; ++m) {
    h_pos[m] = start + m;
    h_swa_slots[m] = swa_ring + m;
    h_bidir[m] = full_mask;
  }
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_positions, h_pos, q_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_slots_swa, h_swa_slots, q_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_bidir_mask, h_bidir, q_len * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, impl_->stream));

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
  const int prep_items = q_len * (s.n_head + s.n_head_kv);
  const int prep_grid = std::min(1024, (prep_items + 7) / 8);
  const dim3 attn_grid(static_cast<unsigned>(s.n_head), static_cast<unsigned>(q_len));
  const int conv_blocks = (q_len * s.n_embd + 255) / 256;

  // 2) Run 5 DFlash / DFlash-2 Decoder Layers
  for (int l = 0; l < s.n_layer; ++l) {
    auto& lg = impl_->layers[static_cast<size_t>(l)];

    // ---- Attention Sub-Layer (+ optional DFlash-2 `attention_conv` prepare/finish) ----
    kern::gpu::k_rmsnorm_rows<<<q_len, 256, 0, impl_->stream>>>(
        impl_->d_x, s.n_embd, lg.d_attn_norm, s.n_embd, s.rms_eps, /*add_unit_offset=*/false,
        impl_->d_x_norm, s.n_embd);

    const float* d_attn_in = impl_->d_x_norm;
    if (lg.has_attn_conv) {
      impl_->linear_proj(lg.w_attn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn);
      k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
          impl_->d_x_norm, impl_->d_conv_dyn, lg.d_attn_conv_base,
          q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
          impl_->d_conv_tmp);
      d_attn_in = impl_->d_conv_tmp;
    }

    if (vx::quant::fitq::is_fitq(static_cast<int>(lg.wq.type))) {
      impl_->quant_act(d_attn_in, s.n_embd, q_len);
    }
    impl_->linear_prequant(lg.wq, d_attn_in, q_len, impl_->d_q);
    impl_->linear_prequant(lg.wk, d_attn_in, q_len, impl_->d_k_raw);
    impl_->linear_prequant(lg.wv, d_attn_in, q_len, impl_->d_v_raw);

    const int32_t* d_slots = lg.is_sliding ? impl_->d_slots_swa : nullptr;
    const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;

    kern::gpu::k_qkv_prep_and_cache_write<false><<<prep_grid, 256, 0, impl_->stream>>>(
        impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
        nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
        q_len, s.n_head, s.n_head_kv, s.head_dim, /*rope_dim=*/s.head_dim,
        s.rope_base, /*rope_neox=*/true, /*rope_proportional=*/false, s.rms_eps, /*norm_add_unit=*/false,
        /*k_eq_v=*/false, /*has_v_norm=*/false, lg.is_sliding, ring_or_cap,
        impl_->d_positions, d_slots, lg.d_k_cache, lg.d_v_cache);

    // Supports BOTH `is_causal = true` (DFlash v1 SWA) AND `is_causal = false` (DFlash-2 non-causal SWA `W=2048` & full!)
    kern::gpu::k_flash_tree_attention<false><<<attn_grid, 256, 0, impl_->stream>>>(
        impl_->d_q, lg.d_k_cache, lg.d_v_cache,
        q_len, /*prefix_len=*/start, s.n_head, s.n_head_kv, s.head_dim,
        attn_scale, /*softcap=*/0.0f,
        lg.is_sliding, lg.is_sliding ? s.sliding_window : 0, ring_or_cap,
        impl_->d_positions, d_slots,
        lg.is_causal ? nullptr : impl_->d_bidir_mask,
        impl_->d_attn_out);

    impl_->linear_proj(lg.wo, impl_->d_attn_out, q_len, impl_->d_proj_tmp);
    const float* d_attn_res = impl_->d_proj_tmp;
    if (lg.has_attn_conv) {
      k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
          impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_attn_conv_base,
          q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/1,
          impl_->d_conv_tmp);
      d_attn_res = impl_->d_conv_tmp;
    }
    kern::gpu::k_sublayer_postnorm_residual<<<q_len, 256, 0, impl_->stream>>>(
        impl_->d_x, s.n_embd, d_attn_res, s.n_embd, nullptr, 0,
        nullptr, nullptr, s.n_embd, s.rms_eps, false);

    // ---- SwiGLU MLP Sub-Layer (+ optional DFlash-2 `mlp_conv` prepare/finish) ----
    kern::gpu::k_rmsnorm_rows<<<q_len, 256, 0, impl_->stream>>>(
        impl_->d_x, s.n_embd, lg.d_ffn_norm, s.n_embd, s.rms_eps, false,
        impl_->d_x_norm, s.n_embd);

    const float* d_ffn_in = impl_->d_x_norm;
    if (lg.has_ffn_conv) {
      impl_->linear_proj(lg.w_ffn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn);
      k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
          impl_->d_x_norm, impl_->d_conv_dyn, lg.d_ffn_conv_base,
          q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
          impl_->d_conv_tmp);
      d_ffn_in = impl_->d_conv_tmp;
    }

    if (vx::quant::fitq::is_fitq(static_cast<int>(lg.ffn_gate.type))) {
      impl_->quant_act(d_ffn_in, s.n_embd, q_len);
    }
    impl_->linear_prequant(lg.ffn_gate, d_ffn_in, q_len, impl_->d_gate_buf);
    impl_->linear_prequant(lg.ffn_up, d_ffn_in, q_len, impl_->d_up_buf);

    const int glu_tot = q_len * s.n_ff;
    kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, impl_->stream>>>(
        impl_->d_gate_buf, impl_->d_up_buf, glu_tot, /*is_geglu=*/false, impl_->d_gate_buf);

    impl_->linear_proj(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_proj_tmp);
    const float* d_ffn_res = impl_->d_proj_tmp;
    if (lg.has_ffn_conv) {
      k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
          impl_->d_proj_tmp, impl_->d_conv_dyn, lg.d_ffn_conv_base,
          q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/1,
          impl_->d_conv_tmp);
      d_ffn_res = impl_->d_conv_tmp;
    }
    kern::gpu::k_sublayer_postnorm_residual<<<q_len, 256, 0, impl_->stream>>>(
        impl_->d_x, s.n_embd, d_ffn_res, s.n_embd, nullptr, 0,
        nullptr, nullptr, s.n_embd, s.rms_eps, false);
  }

  // 3) Final `dflash.norm` on rows `1 .. q_len - 1` + Shared Target LM Head
  kern::gpu::k_rmsnorm_rows<<<n_draft, 256, 0, impl_->stream>>>(
      impl_->d_x + s.n_embd, s.n_embd, impl_->d_output_norm, s.n_embd, s.rms_eps, false,
      impl_->d_x_norm, s.n_embd);

  const auto head = impl_->target.shared_output_head();
  if (vx::quant::fitq::is_fitq(static_cast<int>(head.type))) {
    impl_->quant_act(impl_->d_x_norm, s.n_embd, n_draft);
  }
  kern::gpu::launch_dense_linear_cuda(impl_->stream, head.type, head.d_weight, head.row_bytes,
                                      head.n_vocab, s.n_embd, impl_->d_x_norm, s.n_embd,
                                      impl_->d_xq, nullptr, nullptr, n_draft, impl_->d_logits, head.n_vocab,
                                      false, false, true,
                                      (impl_->use_wmma_fp16 && n_draft >= 2) ? impl_->d_x_rot_f16 : nullptr);

  if (impl_->has_selector) {
    if (s.output_multiplier != 1.0f || s.final_logit_softcap > 0.0f) {
      const int ltot = n_draft * head.n_vocab;
      k_scale_and_softcap_inplace<<<(ltot + 255) / 256, 256, 0, impl_->stream>>>(
          impl_->d_logits, ltot, s.output_multiplier, s.final_logit_softcap);
    }
    const int top_k = s.selector_top_k;
    const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft));
    k_topk_stage1<<<s1_grid, 256, 0, impl_->stream>>>(
        impl_->d_logits, head.n_vocab, top_k, impl_->d_topk_s1_val, impl_->d_topk_s1_idx);
    k_topk_stage2<<<n_draft, 256, 0, impl_->stream>>>(
        impl_->d_topk_s1_val, impl_->d_topk_s1_idx, top_k, impl_->d_cand_unary, impl_->d_cand_ids);

    impl_->linear_proj(impl_->w_sel_hidden, impl_->d_x_norm, n_draft, impl_->d_sel_hidden);

    k_dflash2_selector_walk<<<1, 256, 0, impl_->stream>>>(
        impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_sel_hidden,
        impl_->w_sel_pred.d_ptr, impl_->w_sel_pred.type, impl_->w_sel_pred.row_bytes,
        impl_->w_sel_succ.d_ptr, impl_->w_sel_succ.type, impl_->w_sel_succ.row_bytes,
        head.n_vocab, n_draft, s.selector_rank, top_k,
        root_token, temperature, rng_seed,
        impl_->d_argmax,
        (temperature > 0.0f) ? impl_->d_cand_probs : nullptr);

    if (sparse_cand_ids_out) {
      AXD_DF_CK(cudaMemcpyAsync(sparse_cand_ids_out, impl_->d_cand_ids,
                                static_cast<size_t>(n_draft * top_k) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (sparse_cand_probs_out && temperature > 0.0f) {
      AXD_DF_CK(cudaMemcpyAsync(sparse_cand_probs_out, impl_->d_cand_probs,
                                static_cast<size_t>(n_draft * top_k) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->stream));
    }
  } else {
    kern::gpu::k_logit_softcap_and_argmax<<<n_draft, 256, 0, impl_->stream>>>(
        impl_->d_logits, head.n_vocab, s.final_logit_softcap, impl_->d_argmax, s.output_multiplier);
  }

  if (draft_tokens_out) {
    AXD_DF_CK(cudaMemcpyAsync(draft_tokens_out, impl_->d_argmax,
                              static_cast<size_t>(n_draft) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->stream));
  }
  if (logits_out) {
    AXD_DF_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                              static_cast<size_t>(n_draft) * head.n_vocab * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->stream));
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));

  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  impl_->calls += 1;
}

}  // namespace axd::spec
