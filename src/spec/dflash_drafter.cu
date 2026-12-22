#include "spec/dflash_drafter.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "core/error.h"
#include "engine/tp2_executor.h"
#include "kern/fitq_sp.cuh"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_tp2_nvlink.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/vtq.h"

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
  bool fitq_sp = false;
  bool split_q8_256 = false;
};

inline constexpr bool df_is_vtq(uint32_t t) {
  return vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool df_is_trellis128(uint32_t t) {
  return vx::quant::fitq::is_fitq(static_cast<int>(t)) || vx::quant::vtq::is_vtq(static_cast<int>(t));
}

DeviceWeight2D df_upload_2d_tensor(const vx::gguf::ModelFiles& mf,
                                   std::string_view name,
                                   int expected_rows,
                                   int expected_cols,
                                   bool allow_fitq_sp = true,
                                   bool allow_split_q8_256 = false) {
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
  const uint8_t* src = mf.tensor_data(*ti);

  if (allow_fitq_sp && vx::quant::fitq::is_fitq(static_cast<int>(w.type)) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> sp_buf(total_b);
    kern::fitq_sp::pack_fitq_matrix_sp(w.type, src, w.row_bytes, sp_buf.data(), w.nrows, w.ncols / 128);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (allow_fitq_sp && df_is_vtq(w.type) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> qp_buf(total_b);
    kern::vtq_gpu::pack_vtq_qp(w.type, src, w.nrows, w.row_bytes, qp_buf.data(), w.ncols / 128);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, qp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (allow_split_q8_256 &&
             w.type == static_cast<uint32_t>(vx::GgmlType::Q8_0) &&
             w.ncols == 256 &&
             w.row_bytes == 272) {
    // Repack each 272-byte Q8_0 row (8 x [2B fp16 scale + 32B int8]) in-place into 16B-aligned
    // [256B int8 qs][16B 8x fp16 scales] (`0` extra VRAM, 64-bit coalesced warp reads in CandidateSelector!).
    std::vector<uint8_t> q8_buf(total_b);
    for (int r = 0; r < w.nrows; ++r) {
      const uint8_t* srow = src + static_cast<size_t>(r) * 272;
      uint8_t* drow = q8_buf.data() + static_cast<size_t>(r) * 272;
      uint8_t* dst_qs = drow;
      uint8_t* dst_d = drow + 256;
      for (int b = 0; b < 8; ++b) {
        const uint8_t* sb = srow + static_cast<size_t>(b) * 34;
        std::memcpy(dst_d + static_cast<size_t>(b) * 2, sb, 2);
        std::memcpy(dst_qs + static_cast<size_t>(b) * 32, sb + 2, 32);
      }
    }
    AXD_DF_CK(cudaMemcpy(w.d_ptr, q8_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.split_q8_256 = true;
  } else {
    AXD_DF_CK(cudaMemcpy(w.d_ptr, src, total_b, cudaMemcpyHostToDevice));
  }
  return w;
}

bool df_try_upload_concat2_fitq_sp(const vx::gguf::ModelFiles& mf,
                                   std::string_view name0, int rows0,
                                   std::string_view name1, int rows1,
                                   int ncols,
                                   DeviceWeight2D& out_w) {
  const auto* t0 = mf.tensor(name0);
  const auto* t1 = mf.tensor(name1);
  if (!t0 || !t1) return false;
  if (t0->type != t1->type || !df_is_trellis128(t0->type) || (ncols % 128 != 0)) {
    return false;
  }
  if (t0->shape.size() != 2 || t1->shape.size() != 2 ||
      static_cast<int>(t0->shape[0]) != ncols || static_cast<int>(t0->shape[1]) != rows0 ||
      static_cast<int>(t1->shape[0]) != ncols || static_cast<int>(t1->shape[1]) != rows1) {
    return false;
  }
  out_w.type = t0->type;
  out_w.nrows = rows0 + rows1;
  out_w.ncols = ncols;
  out_w.row_bytes = vx::quant::row_bytes(out_w.type, ncols);
  out_w.fitq_sp = true;
  const size_t total_b = static_cast<size_t>(out_w.nrows) * out_w.row_bytes;
  std::vector<uint8_t> sp_buf(total_b);
  const std::array<std::pair<const uint8_t*, int>, 2> segs = {{
      {mf.tensor_data(*t0), rows0},
      {mf.tensor_data(*t1), rows1},
  }};
  if (df_is_vtq(out_w.type)) {
    kern::vtq_gpu::pack_vtq_concat_qp(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
  } else {
    kern::fitq_sp::pack_fitq_concat_sp(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
  }
  out_w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
  AXD_DF_CK(cudaMemcpy(out_w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
  return true;
}

DeviceWeight2D df_upload_2d_rows_slice(const vx::gguf::ModelFiles& mf,
                                       std::string_view name,
                                       int row_off, int local_rows, int expected_total_rows,
                                       int expected_cols) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("DFlash GGUF missing required weight tensor '{}'", name);
  if (ti->shape.size() != 2 ||
      static_cast<int>(ti->shape[0]) != expected_cols ||
      static_cast<int>(ti->shape[1]) != expected_total_rows) {
    vx::fail("DFlash tensor '{}' shape mismatch (expected [{}, {}])", name, expected_cols, expected_total_rows);
  }
  DeviceWeight2D w;
  w.type = ti->type;
  w.nrows = local_rows;
  w.ncols = expected_cols;
  w.row_bytes = vx::quant::row_bytes(w.type, w.ncols);
  const size_t total_b = static_cast<size_t>(w.nrows) * w.row_bytes;
  w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
  const uint8_t* src = mf.tensor_data(*ti) + static_cast<size_t>(row_off) * w.row_bytes;
  if (vx::quant::fitq::is_fitq(static_cast<int>(w.type)) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> sp_buf(total_b);
    kern::fitq_sp::pack_fitq_matrix_sp(w.type, src, w.row_bytes, sp_buf.data(), w.nrows, w.ncols / 128);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (df_is_vtq(w.type) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> qp_buf(total_b);
    kern::vtq_gpu::pack_vtq_qp(w.type, src, w.nrows, w.row_bytes, qp_buf.data(), w.ncols / 128);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, qp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else {
    AXD_DF_CK(cudaMemcpy(w.d_ptr, src, total_b, cudaMemcpyHostToDevice));
  }
  return w;
}

bool df_try_upload_concat2_slice_fitq_sp(const vx::gguf::ModelFiles& mf,
                                         std::string_view name0, int row_off0, int local_rows0, int total_rows0,
                                         std::string_view name1, int row_off1, int local_rows1, int total_rows1,
                                         int ncols,
                                         DeviceWeight2D& out_w) {
  const auto* t0 = mf.tensor(name0);
  const auto* t1 = mf.tensor(name1);
  if (!t0 || !t1) return false;
  if (t0->type != t1->type || !df_is_trellis128(t0->type) || (ncols % 128 != 0)) return false;
  if (t0->shape.size() != 2 || t1->shape.size() != 2 ||
      static_cast<int>(t0->shape[0]) != ncols || static_cast<int>(t0->shape[1]) != total_rows0 ||
      static_cast<int>(t1->shape[0]) != ncols || static_cast<int>(t1->shape[1]) != total_rows1) {
    return false;
  }
  out_w.type = t0->type;
  out_w.nrows = local_rows0 + local_rows1;
  out_w.ncols = ncols;
  out_w.row_bytes = vx::quant::row_bytes(out_w.type, ncols);
  out_w.fitq_sp = true;
  const size_t total_b = static_cast<size_t>(out_w.nrows) * out_w.row_bytes;
  std::vector<uint8_t> sp_buf(total_b);
  const std::array<std::pair<const uint8_t*, int>, 2> segs = {{
      {mf.tensor_data(*t0) + static_cast<size_t>(row_off0) * out_w.row_bytes, local_rows0},
      {mf.tensor_data(*t1) + static_cast<size_t>(row_off1) * out_w.row_bytes, local_rows1},
  }};
  if (df_is_vtq(out_w.type)) {
    kern::vtq_gpu::pack_vtq_concat_qp(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
  } else {
    kern::fitq_sp::pack_fitq_concat_sp(out_w.type, segs, out_w.row_bytes, sp_buf.data(), ncols / 128);
  }
  out_w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
  AXD_DF_CK(cudaMemcpy(out_w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
  return true;
}

DeviceWeight2D df_upload_2d_cols_slice(const vx::gguf::ModelFiles& mf,
                                       std::string_view name,
                                       int expected_rows,
                                       int col_off, int local_cols, int expected_total_cols) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("DFlash GGUF missing required weight tensor '{}'", name);
  if (ti->shape.size() != 2 ||
      static_cast<int>(ti->shape[0]) != expected_total_cols ||
      static_cast<int>(ti->shape[1]) != expected_rows) {
    vx::fail("DFlash tensor '{}' shape mismatch (expected [{}, {}])", name, expected_total_cols, expected_rows);
  }
  DeviceWeight2D w;
  w.type = ti->type;
  w.nrows = expected_rows;
  w.ncols = local_cols;
  const size_t full_rb = vx::quant::row_bytes(w.type, expected_total_cols);
  const size_t col_off_b = (col_off > 0) ? vx::quant::row_bytes(w.type, col_off) : 0;
  w.row_bytes = vx::quant::row_bytes(w.type, local_cols);
  const size_t total_b = static_cast<size_t>(w.nrows) * w.row_bytes;
  std::vector<uint8_t> slice_buf(total_b);
  const uint8_t* src = mf.tensor_data(*ti);
  for (int r = 0; r < w.nrows; ++r) {
    std::memcpy(slice_buf.data() + static_cast<size_t>(r) * w.row_bytes,
                src + static_cast<size_t>(r) * full_rb + col_off_b,
                w.row_bytes);
  }
  w.d_ptr = static_cast<uint8_t*>(df_alloc_padded(total_b));
  if (vx::quant::fitq::is_fitq(static_cast<int>(w.type)) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> sp_buf(total_b);
    kern::fitq_sp::pack_fitq_matrix_sp(w.type, slice_buf.data(), w.row_bytes, sp_buf.data(), w.nrows, w.ncols / 128);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, sp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else if (df_is_vtq(w.type) && (w.ncols % 128 == 0)) {
    std::vector<uint8_t> qp_buf(total_b);
    kern::vtq_gpu::pack_vtq_qp(w.type, slice_buf.data(), w.nrows, w.row_bytes, qp_buf.data(), w.ncols / 128);
    AXD_DF_CK(cudaMemcpy(w.d_ptr, qp_buf.data(), total_b, cudaMemcpyHostToDevice));
    w.fitq_sp = true;
  } else {
    AXD_DF_CK(cudaMemcpy(w.d_ptr, slice_buf.data(), total_b, cudaMemcpyHostToDevice));
  }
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

static __global__ void __launch_bounds__(256) k_unpack_bf16_taps_slice(
    const uint16_t* __restrict__ src_bf16,
    const int32_t* __restrict__ row_indices,
    int row_offset, int count, int full_D, int col_off, int local_D,
    float* __restrict__ dst_f32) {
  const int total = count * local_D;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int r = idx / local_D;
    const int c = idx - r * local_D;
    const int src_row = row_indices ? row_indices[r] : (row_offset + r);
    const uint32_t bits = static_cast<uint32_t>(src_bf16[static_cast<size_t>(src_row) * full_D + col_off + c]) << 16;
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

static __global__ void __launch_bounds__(256) k_fill_batch_embeddings(
    const float* __restrict__ d_root_embds,
    const float* __restrict__ d_mask_embd,
    const int32_t* __restrict__ d_row_root_idx,
    int M, int n_embd,
    float* __restrict__ d_x) {
  const int total = M * n_embd;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int r = idx / n_embd;
    const int c = idx - r * n_embd;
    const int ri = d_row_root_idx[r];
    d_x[idx] = (ri >= 0) ? d_root_embds[static_cast<size_t>(ri) * n_embd + c] : d_mask_embd[c];
  }
}

static __global__ void __launch_bounds__(256) k_gather_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ row_idx,
    int count, int D,
    float* __restrict__ dst) {
  const int total = count * D;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int r = idx / D;
    const int c = idx - r * D;
    dst[idx] = src[static_cast<size_t>(row_idx[r]) * D + c];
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
// When `block_starts != nullptr`, each row `t` only convolves within `[block_starts[t] .. t]` (multi-slot isolation!).
static __global__ void __launch_bounds__(256) k_grouped_dynamic_causal_conv(
    const float* __restrict__ x_in,
    const float* __restrict__ dynamic,
    const float* __restrict__ base_kernel,
    int q_len, int H, int kernel_size, int group_size, int stage,
    float* __restrict__ x_out,
    const int32_t* __restrict__ block_starts = nullptr) {
  const int total = q_len * H;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int t = idx / H;
  const int c = idx - t * H;
  const int groups = H / group_size;
  const int g = c / group_size;

  float acc = 0.0f;
  const int t_local = block_starts ? (t - block_starts[t]) : t;
  const int lim = (kernel_size < (t_local + 1)) ? kernel_size : (t_local + 1);
  for (int off = 0; off < lim; ++off) {
    const float val = x_in[static_cast<size_t>(t - off) * H + c];
    const float bk = base_kernel[static_cast<size_t>(stage * kernel_size + off) * H + c];
    const float dk = dynamic[static_cast<size_t>((t * 2 + stage) * kernel_size + off) * groups + g];
    acc = __fmaf_rn(bk + dk, val, acc);
  }
  x_out[idx] = acc;
}

// Multi-Slot FP16 Block-Diffusion FlashAttention (d=128 fast path & general d<=256):
// Each query row `m` belongs to isolated DFlash KV slot `batch_slot_ids[m]` with prefix `batch_prefix_lens[m]`
// and attends to its own slot's committed prefix + its own user's draft block via `block_mask[m]`.
// Templated for `HEAD_DIM = 128 / 256` (zero local-memory spills on Gemma-4 DFlash `d=256`)
// with optional fused in-register `AttnOut -> VTQ 2x64 FWHT` epilogue!
template <int HEAD_DIM>
static __global__ void __launch_bounds__(256) k_df_flash_batch_attn_fast(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    int M, int n_head, int n_head_kv,
    float attn_scale,
    bool is_sliding, int sliding_window, int ring_mod, int slot_kv_stride,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ block_mask,
    const int32_t* __restrict__ batch_slot_ids,
    const int32_t* __restrict__ batch_prefix_lens,
    float* __restrict__ attn_out,
    __half* __restrict__ vtq_rot_f16_out = nullptr,
    bool write_attn_out = true) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "Unsupported DFlash HEAD_DIM");
  constexpr int kWarps = 8;
  constexpr int kN = HEAD_DIM >> 5;
  constexpr int kNBlk = HEAD_DIM >> 7;
  __shared__ alignas(16) float s_q[HEAD_DIM];
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ alignas(16) float s_out[kWarps][HEAD_DIM];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * HEAD_DIM;
  if (tid < HEAD_DIM) s_q[tid] = __ldg(q_src + tid);
  __syncthreads();

  float q_reg[kN];
#pragma unroll
  for (int u = 0; u < kN; ++u) q_reg[u] = s_q[u * 32 + lane];

  const int req_slot = batch_slot_ids[m];
  const size_t slot_base = static_cast<size_t>(req_slot) * static_cast<size_t>(slot_kv_stride);
  const int eff_prefix_len = batch_prefix_lens[m];
  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);

  float o_acc[kN];
#pragma unroll
  for (int u = 0; u < kN; ++u) o_acc[u] = 0.0f;
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](size_t abs_slot) {
    const size_t elem_off = (abs_slot * static_cast<size_t>(n_head_kv) + static_cast<size_t>(hkv)) * HEAD_DIM;
    const __half* kh = k_cache + elem_off;
    const __half* vh = v_cache + elem_off;
    float dot = 0.0f;
#pragma unroll
    for (int u = 0; u < kN; ++u) dot = __fmaf_rn(q_reg[u], __half2float(__ldg(kh + u * 32 + lane)), dot);
    dot = kern::gpu::warp_reduce_sum(dot) * attn_scale;
    const float m_new = fmaxf(m_max, dot);
    const float alpha = __expf(m_max - m_new);
    const float beta = __expf(dot - m_new);
    l_sum = l_sum * alpha + beta;
#pragma unroll
    for (int u = 0; u < kN; ++u) {
      o_acc[u] = __fmaf_rn(beta, __half2float(__ldg(vh + u * 32 + lane)), o_acc[u] * alpha);
    }
    m_max = m_new;
  };

  if (hist_begin + warp < hist_end) {
    int loc = is_sliding ? ((hist_begin + warp) % ring_mod) : (hist_begin + warp);
    for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
      attend_slot(slot_base + static_cast<size_t>(loc));
      loc += kWarps;
      while (is_sliding && loc >= ring_mod) loc -= ring_mod;
    }
  }

  const uint32_t mask_m = block_mask[m];
  for (int j = warp; j < M; j += kWarps) {
    if (((mask_m >> j) & 1u) != 0u && positions[j] >= min_pos) {
      const size_t loc = kv_slots ? static_cast<size_t>(kv_slots[j]) : static_cast<size_t>(positions[j]);
      attend_slot(slot_base + loc);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
#pragma unroll
  for (int u = 0; u < kN; ++u) s_out[warp][u * 32 + lane] = o_acc[u];
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* out_h = (attn_out && write_attn_out)
                       ? (attn_out + (static_cast<size_t>(m) * n_head + h) * HEAD_DIM)
                       : nullptr;
    if (vtq_rot_f16_out) {
      const int nb_vtq = n_head * kNBlk;
      const int b_base = h * kNBlk;
#pragma unroll
      for (int blk = 0; blk < kNBlk; ++blk) {
        const int base = blk * 128 + lane * 4;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          const float4 sv = *reinterpret_cast<const float4*>(&s_out[w][base]);
          v0 = __fmaf_rn(sv.x, w_scale[w], v0);
          v1 = __fmaf_rn(sv.y, w_scale[w], v1);
          v2 = __fmaf_rn(sv.z, w_scale[w], v2);
          v3 = __fmaf_rn(sv.w, w_scale[w], v3);
        }
        v0 *= inv_sum; v1 *= inv_sum; v2 *= inv_sum; v3 *= inv_sum;
        if (out_h) *reinterpret_cast<float4*>(out_h + base) = make_float4(v0, v1, v2, v3);
        kern::gpu::store_vtq_rot128_f16_block(v0, v1, v2, v3, m, b_base + blk, nb_vtq, lane, vtq_rot_f16_out);
      }
    } else if (out_h) {
#pragma unroll
      for (int u = 0; u < kN; ++u) {
        const int d = u * 32 + lane;
        float val = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) val = __fmaf_rn(s_out[w][d], w_scale[w], val);
        out_h[d] = val * inv_sum;
      }
    }
  }
}

static __global__ void __launch_bounds__(256) k_df_flash_batch_attn(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    int M, int n_head, int n_head_kv, int head_dim,
    float attn_scale,
    bool is_sliding, int sliding_window, int ring_mod, int slot_kv_stride,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ block_mask,
    const int32_t* __restrict__ batch_slot_ids,
    const int32_t* __restrict__ batch_prefix_lens,
    float* __restrict__ attn_out) {
  constexpr int kWarps = 8;
  __shared__ float s_q[256];
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][256];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;
  const int n_per_lane = head_dim >> 5;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
  if (tid < head_dim) s_q[tid] = __ldg(q_src + tid);
  __syncthreads();

  float q_reg[8];
  for (int u = 0; u < n_per_lane; ++u) q_reg[u] = s_q[u * 32 + lane];

  const int req_slot = batch_slot_ids[m];
  const size_t slot_base = static_cast<size_t>(req_slot) * static_cast<size_t>(slot_kv_stride);
  const int eff_prefix_len = batch_prefix_lens[m];
  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);

  float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](size_t abs_slot) {
    const size_t elem_off = (abs_slot * static_cast<size_t>(n_head_kv) + static_cast<size_t>(hkv)) * head_dim;
    const __half* kh = k_cache + elem_off;
    const __half* vh = v_cache + elem_off;
    float dot = 0.0f;
    for (int u = 0; u < n_per_lane; ++u) dot = __fmaf_rn(q_reg[u], __half2float(__ldg(kh + u * 32 + lane)), dot);
    dot = kern::gpu::warp_reduce_sum(dot) * attn_scale;
    const float m_new = fmaxf(m_max, dot);
    const float alpha = __expf(m_max - m_new);
    const float beta = __expf(dot - m_new);
    l_sum = l_sum * alpha + beta;
    for (int u = 0; u < n_per_lane; ++u) {
      o_acc[u] = __fmaf_rn(beta, __half2float(__ldg(vh + u * 32 + lane)), o_acc[u] * alpha);
    }
    m_max = m_new;
  };

  if (hist_begin + warp < hist_end) {
    int loc = is_sliding ? ((hist_begin + warp) % ring_mod) : (hist_begin + warp);
    for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
      attend_slot(slot_base + static_cast<size_t>(loc));
      loc += kWarps;
      while (is_sliding && loc >= ring_mod) loc -= ring_mod;
    }
  }

  const uint32_t mask_m = block_mask[m];
  for (int j = warp; j < M; j += kWarps) {
    if (((mask_m >> j) & 1u) != 0u && positions[j] >= min_pos) {
      const size_t loc = kv_slots ? static_cast<size_t>(kv_slots[j]) : static_cast<size_t>(positions[j]);
      attend_slot(slot_base + loc);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  for (int u = 0; u < n_per_lane; ++u) s_out[warp][u * 32 + lane] = o_acc[u];
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* out_h = attn_out + (static_cast<size_t>(m) * n_head + h) * head_dim;
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      float val = 0.0f;
      for (int w = 0; w < kWarps; ++w) val = __fmaf_rn(s_out[w][d], w_scale[w], val);
      out_h[d] = val * inv_sum;
    }
  }
}

inline bool launch_df_flash_batch_attn(
    cudaStream_t stream,
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    int M, int n_head, int n_head_kv, int head_dim, float attn_scale,
    bool is_sliding, int sliding_window, int ring_mod, int slot_kv_stride,
    const int32_t* d_positions, const int32_t* d_kv_slots, const uint32_t* d_block_mask,
    const int32_t* d_batch_slot_ids, const int32_t* d_batch_prefix_lens,
    float* d_attn_out,
    __half* d_vtq_rot_f16_out = nullptr,
    bool write_attn_out = true) {
  const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  if (head_dim == 128) {
    k_df_flash_batch_attn_fast<128><<<grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, n_head, n_head_kv, attn_scale,
        is_sliding, sliding_window, ring_mod, slot_kv_stride,
        d_positions, d_kv_slots, d_block_mask, d_batch_slot_ids, d_batch_prefix_lens, d_attn_out,
        d_vtq_rot_f16_out, write_attn_out);
    return d_vtq_rot_f16_out != nullptr;
  }
  if (head_dim == 256) {
    k_df_flash_batch_attn_fast<256><<<grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, n_head, n_head_kv, attn_scale,
        is_sliding, sliding_window, ring_mod, slot_kv_stride,
        d_positions, d_kv_slots, d_block_mask, d_batch_slot_ids, d_batch_prefix_lens, d_attn_out,
        d_vtq_rot_f16_out, write_attn_out);
    return d_vtq_rot_f16_out != nullptr;
  }
  k_df_flash_batch_attn<<<grid, 256, 0, stream>>>(
      d_q, d_k_cache, d_v_cache, M, n_head, n_head_kv, head_dim, attn_scale,
      is_sliding, sliding_window, ring_mod, slot_kv_stride,
      d_positions, d_kv_slots, d_block_mask, d_batch_slot_ids, d_batch_prefix_lens, d_attn_out);
  return false;
}

// Two-stage exact Top-K (`top_k <= 32`) + Full-Vocab Log-Sum-Exp (`stage1_lse -> out_row_mass = Z_topK / Z_full`)
// over `[n_draft, n_vocab]` logits in VRAM: reads `d_logits` ONCE into registers!
static __global__ void __launch_bounds__(256) k_topk_stage1(
    const float* __restrict__ logits, int n_vocab, int top_k,
    float* __restrict__ stage1_val, int32_t* __restrict__ stage1_idx,
    float* __restrict__ stage1_lse,
    int vocab_off = 0) {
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
  float loc_max = -1e38f;
  const int stride = kTopKChunks * 256;
  const int i_base = chunk_id * 256 + tid;
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int i = i_base + s * stride;
    if (i < n_vocab) {
      const float v = row[i];
      my_v[s] = v;
      my_i[s] = vocab_off + i;
      if (v > loc_max) loc_max = v;
    } else {
      my_v[s] = -1e38f;
      my_i[s] = 0x7FFFFFFF;
    }
  }

  // Compute chunk-level log-sum-exp from the registers we just loaded (`0` extra HBM2 reads!):
  float wmax = loc_max;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, mask));
  if (lane == 0) s_val[warp] = wmax;
  __syncthreads();
  if (warp == 0) {
    float gmax = (lane < 8) ? s_val[lane] : -1e38f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, mask));
    if (lane == 0) s_val[0] = gmax;
  }
  __syncthreads();
  const float cmax = s_val[0];
  float esum = 0.0f;
  if (cmax > -1e30f) {
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      if (my_i[s] != 0x7FFFFFFF) esum += __expf(my_v[s] - cmax);
    }
  }
  esum = kern::gpu::warp_reduce_sum(esum);
  if (lane == 0) s_val[warp] = esum;
  __syncthreads();
  if (warp == 0) {
    float tot_e = (lane < 8) ? s_val[lane] : 0.0f;
    tot_e = kern::gpu::warp_reduce_sum(tot_e);
    if (lane == 0 && stage1_lse) {
      stage1_lse[static_cast<size_t>(pos) * kTopKChunks + chunk_id] =
          (cmax > -1e30f && tot_e > 0.0f) ? (cmax + __logf(tot_e)) : -1e38f;
    }
  }
  __syncthreads();

  const size_t out_base = (static_cast<size_t>(pos) * kTopKChunks + chunk_id) * top_k;
  for (int pick = 0; pick < top_k; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    int best_slot = -1;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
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
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        if (s == best_slot) my_v[s] = -1e38f;
      }
    }
    __syncthreads();
  }
}

static __global__ void __launch_bounds__(256) k_topk_stage2(
    const float* __restrict__ stage1_val, const int32_t* __restrict__ stage1_idx,
    const float* __restrict__ stage1_lse,
    int top_k, float* __restrict__ out_val, int32_t* __restrict__ out_idx,
    float* __restrict__ out_row_mass,
    float* __restrict__ out_lse = nullptr) {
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
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int c = tid + s * 256;
    if (c < total_cands) {
      my_v[s] = stage1_val[in_base + c];
      my_i[s] = stage1_idx[in_base + c];
    } else {
      my_v[s] = -1e38f;
      my_i[s] = 0x7FFFFFFF;
    }
  }

  const size_t out_base = static_cast<size_t>(pos) * top_k;
  for (int pick = 0; pick < top_k; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    int best_slot = -1;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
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
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        if (s == best_slot) my_v[s] = -1e38f;
      }
    }
    __syncthreads();
  }

  if ((out_row_mass || out_lse) && stage1_lse) {
    const float cl = (tid < kTopKChunks) ? stage1_lse[static_cast<size_t>(pos) * kTopKChunks + tid] : -1e38f;
    float wmax = cl;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, mask));
    if (lane == 0) s_val[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
      float gmax = (lane < 8) ? s_val[lane] : -1e38f;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, mask));
      if (lane == 0) s_val[0] = gmax;
    }
    __syncthreads();
    const float lmax = s_val[0];
    float psum = (tid < kTopKChunks && cl > -1e30f && lmax > -1e30f) ? __expf(cl - lmax) : 0.0f;
    psum = kern::gpu::warp_reduce_sum(psum);
    if (lane == 0) s_val[warp] = psum;
    __syncthreads();
    if (warp == 0) {
      float tot_p = (lane < 8) ? s_val[lane] : 0.0f;
      tot_p = kern::gpu::warp_reduce_sum(tot_p);
      const float l_full = (lmax > -1e30f && tot_p > 0.0f) ? (lmax + __logf(tot_p)) : -1e38f;
      if (lane == 0 && out_lse) out_lse[pos] = l_full;
      if (out_row_mass) {
        const float top0 = out_val[out_base];
        float top_e = (lane < top_k && top0 > -1e30f) ? __expf(out_val[out_base + lane] - top0) : 0.0f;
        top_e = kern::gpu::warp_reduce_sum(top_e);
        if (lane == 0) {
          const float l_top = (top0 > -1e30f && top_e > 0.0f) ? (top0 + __logf(top_e)) : -1e38f;
          const float mass = (l_full > -1e30f && l_top > -1e30f)
                                 ? fminf(1.0f, fmaxf(0.0f, __expf(l_top - l_full)))
                                 : 1.0f;
          out_row_mass[pos] = mass;
        }
      }
    }
  }
}

struct TpTopKPeers4 {
  const float* unary[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
  const int32_t* ids[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
  const float* lse[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
  const uint32_t* seq[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
};

// PTX Release-Acquire Direct-Push of a non-zero rank's `[n_draft, top_k]` Top-K + `shard_lse` (~2 KB) into Rank 0.
static __global__ void __launch_bounds__(256) k_tpn_push_topk_shard(
    const float* __restrict__ my_cand_unary,
    const int32_t* __restrict__ my_cand_ids,
    const float* __restrict__ my_lse,
    int n_draft, int top_k,
    float* __restrict__ peer_cand_unary,
    int32_t* __restrict__ peer_cand_ids,
    float* __restrict__ peer_lse,
    uint32_t* __restrict__ peer_seq_ptr,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id) {
  const int tid = static_cast<int>(threadIdx.x);
  const int tot = n_draft * top_k;
  for (int i = tid; i < tot; i += 256) {
    kern::tp2::tp2_st_u32_rlx_sys(reinterpret_cast<uint32_t*>(peer_cand_unary + i), __float_as_uint(my_cand_unary[i]));
    kern::tp2::tp2_st_u32_rlx_sys(reinterpret_cast<uint32_t*>(peer_cand_ids + i), static_cast<uint32_t>(my_cand_ids[i]));
  }
  if (tid < n_draft) {
    kern::tp2::tp2_st_u32_rlx_sys(reinterpret_cast<uint32_t*>(peer_lse + tid), __float_as_uint(my_lse[tid]));
  }
  __threadfence_system();
  __syncthreads();
  if (tid == 0) {
    const uint32_t seq = kern::tp2::tp2_make_seq(*d_epoch_ptr, sync_id);
    kern::tp2::tp2_st_u32_rel_sys(peer_seq_ptr, seq);
  }
}

// Rank 0 Exact Multi-Rank (`W in {2, 4}`) Top-K + Full-Vocab LSE Merge (`n_draft` blocks x 32 threads, bit-exact with 1-GPU!).
template <int N_PEERS>
static __global__ void __launch_bounds__(32) k_tpn_merge_topk_and_mass(
    float* __restrict__ cand_unary,
    int32_t* __restrict__ cand_ids,
    const float* __restrict__ my_lse,
    TpTopKPeers4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    int top_k,
    float* __restrict__ out_row_mass) {
  constexpr int kWorld = N_PEERS + 1;
  __shared__ float s_u[kWorld][kMaxSelTopK];
  __shared__ int32_t s_i[kWorld][kMaxSelTopK];

  const int pos = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const uint32_t seq = kern::tp2::tp2_make_seq(*d_epoch_ptr, sync_id);

  int timed_out = 0;
  if (lane == 0) {
    unsigned long long t_end = 0ull;
#pragma unroll
    for (int p = 0; p < N_PEERS; ++p) {
      uint32_t spins = 0;
      while (kern::tp2::tp2_ld_u32_acq_sys(peers.seq[p]) != seq) {
        if ((++spins & 16383u) == 0u) {
          if (d_timeout_flag && kern::tp2::tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
            timed_out = 1;
            break;
          }
          if (t_end == 0ull) t_end = kern::tp2::tp2_gtime() + kern::tp2::kTp2WaitNs;
          else if (kern::tp2::tp2_gtime() > t_end) {
            if (d_timeout_flag) kern::tp2::tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
            timed_out = 1;
            break;
          }
        }
      }
      if (timed_out) break;
    }
  }
  if (__shfl_sync(0xFFFFFFFFu, timed_out, 0) != 0) return;
  // Establish a formal PTX release-acquire synchronizes-with edge on every lane in the warp (1 cached L2 hit).
#pragma unroll
  for (int p = 0; p < N_PEERS; ++p) {
    (void)kern::tp2::tp2_ld_u32_acq_sys(peers.seq[p]);
  }
  __syncwarp();

  const size_t base = static_cast<size_t>(pos) * top_k;
  if (lane < top_k) {
    s_u[0][lane] = cand_unary[base + lane];
    s_i[0][lane] = cand_ids[base + lane];
#pragma unroll
    for (int p = 0; p < N_PEERS; ++p) {
      s_u[p + 1][lane] = __uint_as_float(
          kern::tp2::tp2_ld_u32_rlx_sys(reinterpret_cast<const uint32_t*>(peers.unary[p] + base + lane)));
      s_i[p + 1][lane] = static_cast<int32_t>(
          kern::tp2::tp2_ld_u32_rlx_sys(reinterpret_cast<const uint32_t*>(peers.ids[p] + base + lane)));
    }
  }
  __syncwarp();

  if (lane == 0) {
    int ptr[kWorld];
#pragma unroll
    for (int r = 0; r < kWorld; ++r) ptr[r] = 0;
    for (int k = 0; k < top_k; ++k) {
      int best_r = 0;
      float best_v = -1e38f;
      int32_t best_id = 0x7FFFFFFF;
      bool have = false;
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        if (ptr[r] >= top_k) continue;
        const float vr = s_u[r][ptr[r]];
        const int32_t ir = s_i[r][ptr[r]];
        if (!have || vr > best_v || (vr == best_v && ir < best_id)) {
          best_r = r;
          best_v = vr;
          best_id = ir;
          have = true;
        }
      }
      cand_unary[base + k] = best_v;
      cand_ids[base + k] = best_id;
      if (have) ++ptr[best_r];
    }
  }
  __syncwarp();

  const float top0 = cand_unary[base];
  float top_e = (lane < top_k && top0 > -1e30f) ? __expf(cand_unary[base + lane] - top0) : 0.0f;
  top_e = kern::gpu::warp_reduce_sum(top_e);
  if (lane == 0 && out_row_mass) {
    float l_full = my_lse[pos];
#pragma unroll
    for (int p = 0; p < N_PEERS; ++p) {
      const float lp = __uint_as_float(
          kern::tp2::tp2_ld_u32_rlx_sys(reinterpret_cast<const uint32_t*>(peers.lse[p] + pos)));
      if (l_full > -1e30f && lp > -1e30f) {
        const float mx = fmaxf(l_full, lp);
        l_full = mx + log1pf(__expf(-fabsf(l_full - lp)));
      } else if (lp > -1e30f) {
        l_full = lp;
      }
    }
    const float l_top = (top0 > -1e30f && top_e > 0.0f) ? (top0 + __logf(top_e)) : -1e38f;
    out_row_mass[pos] = (l_full > -1e30f && l_top > -1e30f)
                            ? fminf(1.0f, fmaxf(0.0f, __expf(l_top - l_full)))
                            : 1.0f;
  }
}

static __global__ void __launch_bounds__(32) k_tpn_push_argmax_shard(
    const float* __restrict__ my_val,
    const int32_t* __restrict__ my_idx,
    int vocab_off, int n_draft,
    float* __restrict__ peer_val,
    int32_t* __restrict__ peer_idx,
    uint32_t* __restrict__ peer_seq_ptr,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id) {
  const int lane = static_cast<int>(threadIdx.x);
  if (lane < n_draft) {
    kern::tp2::tp2_st_u32_rlx_sys(reinterpret_cast<uint32_t*>(peer_val + lane), __float_as_uint(my_val[lane]));
    kern::tp2::tp2_st_u32_rlx_sys(reinterpret_cast<uint32_t*>(peer_idx + lane),
                                  static_cast<uint32_t>(vocab_off + my_idx[lane]));
  }
  __threadfence_system();
  __syncwarp();
  if (lane == 0) {
    const uint32_t seq = kern::tp2::tp2_make_seq(*d_epoch_ptr, sync_id);
    kern::tp2::tp2_st_u32_rel_sys(peer_seq_ptr, seq);
  }
}

template <int N_PEERS>
static __global__ void __launch_bounds__(32) k_tpn_merge_argmax_shard(
    const float* __restrict__ my_val,
    int32_t* __restrict__ my_idx,
    TpTopKPeers4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    int n_draft) {
  const int lane = static_cast<int>(threadIdx.x);
  const uint32_t seq = kern::tp2::tp2_make_seq(*d_epoch_ptr, sync_id);
  int timed_out = 0;
  if (lane == 0) {
    unsigned long long t_end = 0ull;
#pragma unroll
    for (int p = 0; p < N_PEERS; ++p) {
      uint32_t spins = 0;
      while (kern::tp2::tp2_ld_u32_acq_sys(peers.seq[p]) != seq) {
        if ((++spins & 16383u) == 0u) {
          if (d_timeout_flag && kern::tp2::tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
            timed_out = 1;
            break;
          }
          if (t_end == 0ull) t_end = kern::tp2::tp2_gtime() + kern::tp2::kTp2WaitNs;
          else if (kern::tp2::tp2_gtime() > t_end) {
            if (d_timeout_flag) kern::tp2::tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
            timed_out = 1;
            break;
          }
        }
      }
      if (timed_out) break;
    }
  }
  if (__shfl_sync(0xFFFFFFFFu, timed_out, 0) != 0) return;
  // Establish a formal PTX release-acquire synchronizes-with edge on every lane in the warp.
#pragma unroll
  for (int p = 0; p < N_PEERS; ++p) {
    (void)kern::tp2::tp2_ld_u32_acq_sys(peers.seq[p]);
  }
  __syncwarp();
  if (lane < n_draft) {
    float best_v = my_val[lane];
    int32_t best_id = my_idx[lane];
#pragma unroll
    for (int p = 0; p < N_PEERS; ++p) {
      const float vp = __uint_as_float(
          kern::tp2::tp2_ld_u32_rlx_sys(reinterpret_cast<const uint32_t*>(peers.lse[p] + lane)));
      const int32_t idp = static_cast<int32_t>(
          kern::tp2::tp2_ld_u32_rlx_sys(reinterpret_cast<const uint32_t*>(peers.ids[p] + lane)));
      if (vp > best_v || (vp == best_v && idp < best_id)) {
        best_v = vp;
        best_id = idp;
      }
    }
    my_idx[lane] = best_id;
  }
}

__device__ __forceinline__ float dequant_cb_elem(const uint8_t* cb_base, uint32_t cb_type, size_t cb_rb,
                                                 bool split_q8_256, int32_t tok_id, int r) {
  const uint8_t* row = cb_base + static_cast<size_t>(tok_id) * cb_rb;
  if (split_q8_256) {
    const int8_t q = reinterpret_cast<const int8_t*>(row)[r];
    const float d = vx::quant::fitq::f16_to_f32(reinterpret_cast<const uint16_t*>(row + 256)[r >> 5]);
    return static_cast<float>(q) * d;
  }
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

struct DFlashStepMeta {
  int32_t prefix_len = 0;
  int32_t root_token = 0;
  float temperature = 0.0f;
  uint32_t tp_epoch = 0;
  uint64_t rng_seed = 0;
};

struct DFlashGraphKey {
  int q_len = 0;
  int n_draft_head = 0;
  uint8_t stochastic = 0;
  uint8_t want_proposal = 0;
  uint8_t want_logits = 0;
  bool operator==(const DFlashGraphKey& o) const {
    return q_len == o.q_len && n_draft_head == o.n_draft_head &&
           stochastic == o.stochastic && want_proposal == o.want_proposal && want_logits == o.want_logits;
  }
};

struct DFlashGraphEntry {
  DFlashGraphKey key;
  int seen = 0;
  cudaGraphExec_t exec = nullptr;
};

struct DFlashBatchSelItem {
  int32_t row_off = 0;
  int32_t n_draft = 0;
  int32_t root_token = 0;
  float temperature = 0.0f;
  uint64_t rng_seed = 0;
};

struct DFlashBatchGraphKey {
  int B = 0;
  int M_total = 0;
  int n_draft_total = 0;
  uint8_t any_stochastic = 0;
  bool operator==(const DFlashBatchGraphKey& o) const {
    return B == o.B && M_total == o.M_total && n_draft_total == o.n_draft_total &&
           any_stochastic == o.any_stochastic;
  }
};

struct DFlashBatchGraphEntry {
  DFlashBatchGraphKey key;
  int seen = 0;
  cudaGraphExec_t exec = nullptr;
};

// 512-thread (`16`-warp = 1 warp/candidate) Parallel DFlash-2 `CandidateSelector`:
//   - Scores all `top_k` (`16`) candidates at each position simultaneously in ONE barrier (`16x` fewer barriers!)
//   - Uses 64-bit coalesced Split-Q8 vector loads (`uint2` + `float4`) when `rank == 256`
//   - Computes `Z_full`-calibrated probabilities (`row_mass` + `sel_pcap = 1.35f`)
//   - Walks Rank-2 continuations (`alt_cont1`, `alt_cont2`) & Root Rank-3 continuation (`root_r3_cont1`)
static __global__ void __launch_bounds__(512) k_dflash2_selector_parallel(
    const float* __restrict__ cand_unary,      // [n_draft, top_k]
    const int32_t* __restrict__ cand_ids,      // [n_draft, top_k]
    const float* __restrict__ row_mass,        // [n_draft]
    const float* __restrict__ sel_hidden,      // [n_draft, rank]
    const uint8_t* __restrict__ pred_cb, uint32_t pred_type, size_t pred_rb, bool pred_split_q8,
    const uint8_t* __restrict__ succ_cb, uint32_t succ_type, size_t succ_rb, bool succ_split_q8,
    int n_vocab, int n_draft, int rank, int top_k,
    int32_t root_token, float temperature, uint64_t rng_seed,
    int32_t* __restrict__ draft_tokens_out,    // [n_draft]
    float* __restrict__ cand_probs_out,        // [n_draft, top_k] (when temperature > 0)
    DFlashProposal* __restrict__ prop_out,
    const DFlashStepMeta* __restrict__ meta_ptr = nullptr) {
  __shared__ alignas(16) float s_ph[512];
  __shared__ float s_scores[kMaxSelTopK];
  __shared__ float s_qloc[kMaxSelTopK];
  __shared__ int32_t s_pred;
  __shared__ int32_t s_branch_pred;
  __shared__ float s_branch_prob;

  if (meta_ptr != nullptr) {
    root_token = meta_ptr->root_token;
    temperature = meta_ptr->temperature;
    rng_seed = meta_ptr->rng_seed;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..15
  const int lane = tid & 31;   // 0..31

  if (tid == 0) {
    s_pred = (root_token >= 0 && root_token < n_vocab) ? root_token : 0;
    if (prop_out) {
      prop_out->n_draft = n_draft;
      for (int i = 0; i < DFlashProposal::kRootTopK; ++i) {
        prop_out->root_rank_tok[i] = -1;
        prop_out->root_rank_prob[i] = 0.0f;
      }
      for (int i = 0; i < 8; ++i) {
        prop_out->root_rank_cont1[i] = -1;
        prop_out->root_rank_cont1_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kStep1TopK; ++i) {
        prop_out->step1_rank_tok[i] = -1;
        prop_out->step1_rank_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kStep2TopK; ++i) {
        prop_out->step2_rank_tok[i] = -1;
        prop_out->step2_rank_prob[i] = 0.0f;
      }
      for (int i = 0; i < DFlashProposal::kMaxDraft; ++i) {
        prop_out->toks[i] = 0;
        prop_out->probs[i] = 0.0f;
        prop_out->alt_tok[i] = -1;
        prop_out->alt_prob[i] = 0.0f;
        prop_out->alt_cont1[i] = -1;
        prop_out->alt_cont1_prob[i] = 0.0f;
        prop_out->alt_cont2[i] = -1;
        prop_out->alt_cont2_prob[i] = 0.0f;
      }
    }
  }
  __syncthreads();

  auto eval_step_16warps = [&](int pos, int32_t pred_tok) {
    const int32_t pred = (pred_tok >= 0 && pred_tok < n_vocab) ? pred_tok : 0;
    if (tid < rank) {
      s_ph[tid] = dequant_cb_elem(pred_cb, pred_type, pred_rb, pred_split_q8, pred, tid) *
                  sel_hidden[static_cast<size_t>(pos) * rank + tid];
    }
    __syncthreads();

    for (int k = warp; k < top_k; k += 16) {
      const int32_t raw_cid = cand_ids[static_cast<size_t>(pos) * top_k + k];
      const float u_val = cand_unary[static_cast<size_t>(pos) * top_k + k];
      const int32_t cid = (raw_cid >= 0 && raw_cid < n_vocab) ? raw_cid : 0;
      float acc = 0.0f;
      if (succ_split_q8 && rank == 256) {
        const uint8_t* srow = succ_cb + static_cast<size_t>(cid) * 272;
        const int r0 = lane * 8;
        const uint2 sq = *reinterpret_cast<const uint2*>(srow + r0);
        const float d_s = vx::quant::fitq::f16_to_f32(
            reinterpret_cast<const uint16_t*>(srow + 256)[lane >> 2]);
        const float4 ph0 = *reinterpret_cast<const float4*>(s_ph + r0);
        const float4 ph1 = *reinterpret_cast<const float4*>(s_ph + r0 + 4);
        const float dot8 =
            ph0.x * static_cast<float>(static_cast<int8_t>(sq.x & 0xFFu)) +
            ph0.y * static_cast<float>(static_cast<int8_t>((sq.x >> 8) & 0xFFu)) +
            ph0.z * static_cast<float>(static_cast<int8_t>((sq.x >> 16) & 0xFFu)) +
            ph0.w * static_cast<float>(static_cast<int8_t>((sq.x >> 24) & 0xFFu)) +
            ph1.x * static_cast<float>(static_cast<int8_t>(sq.y & 0xFFu)) +
            ph1.y * static_cast<float>(static_cast<int8_t>((sq.y >> 8) & 0xFFu)) +
            ph1.z * static_cast<float>(static_cast<int8_t>((sq.y >> 16) & 0xFFu)) +
            ph1.w * static_cast<float>(static_cast<int8_t>((sq.y >> 24) & 0xFFu));
        acc = dot8 * d_s;
      } else {
        for (int r = lane; r < rank; r += 32) {
          acc = __fmaf_rn(s_ph[r], dequant_cb_elem(succ_cb, succ_type, succ_rb, succ_split_q8, cid, r), acc);
        }
      }
      acc = kern::gpu::warp_reduce_sum(acc);
      if (lane == 0) s_scores[k] = u_val + acc;
    }
    __syncthreads();
  };

  auto pick_greedy_best_and_prob = [&](int pos, int32_t& out_tok, float& out_prob) {
    int best_k = 0;
    float best_s = s_scores[0];
    for (int k = 1; k < top_k; ++k) {
      if (s_scores[k] > best_s) {
        best_s = s_scores[k];
        best_k = k;
      }
    }
    float esum = 0.0f;
    float max_u = -1e38f;
    for (int k = 0; k < top_k; ++k) {
      esum += __expf(s_scores[k] - best_s);
      const float uv = cand_unary[static_cast<size_t>(pos) * top_k + k];
      if (uv > max_u) max_u = uv;
    }
    float eu = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      eu += __expf(cand_unary[static_cast<size_t>(pos) * top_k + k] - max_u);
    }
    const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
    float p1 = (esum > 0.0f) ? (mass / esum) : 0.0f;
    if (eu > 0.0f) {
      const float p1_u = mass / eu;
      p1 = fminf(p1, fminf(mass, p1_u * 1.35f));
    }
    const int32_t cid = cand_ids[static_cast<size_t>(pos) * top_k + best_k];
    out_tok = (cid >= 0 && cid < n_vocab) ? cid : 0;
    out_prob = p1;
  };

  // 1) Primary sequential trilinear walk (`pos = 0 .. n_draft - 1`):
  for (int pos = 0; pos < n_draft; ++pos) {
    eval_step_16warps(pos, s_pred);

    if (tid == 0) {
      int best_g_k = 0;
      float best_g_s = s_scores[0];
      for (int k = 1; k < top_k; ++k) {
        if (s_scores[k] > best_g_s) {
          best_g_s = s_scores[k];
          best_g_k = k;
        }
      }
      float esum = 0.0f;
      float max_u = -1e38f;
      for (int k = 0; k < top_k; ++k) {
        esum += __expf(s_scores[k] - best_g_s);
        const float uv = cand_unary[static_cast<size_t>(pos) * top_k + k];
        if (uv > max_u) max_u = uv;
      }
      float eu = 0.0f;
      for (int k = 0; k < top_k; ++k) {
        eu += __expf(cand_unary[static_cast<size_t>(pos) * top_k + k] - max_u);
      }
      const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
      float p_best_cal = (esum > 0.0f) ? (mass / esum) : 0.0f;
      if (eu > 0.0f) {
        const float p1_u = mass / eu;
        p_best_cal = fminf(p_best_cal, fminf(mass, p1_u * 1.35f));
      }

      int chosen_k = best_g_k;
      float chosen_cal_prob = p_best_cal;
      if (temperature > 0.0f) {
        const float inv_t = 1.0f / fmaxf(1e-5f, temperature);
        float mx = -1e38f;
        for (int k = 0; k < top_k; ++k) mx = fmaxf(mx, s_scores[k] * inv_t);
        double qsum = 0.0;
        for (int k = 0; k < top_k; ++k) {
          const float e = expf(s_scores[k] * inv_t - mx);
          s_qloc[k] = e;
          qsum += static_cast<double>(e);
        }
        const float inv_q = static_cast<float>(1.0 / fmax(1e-30, qsum));
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_qloc[k] * inv_q;
          s_qloc[k] = qv;
          if (cand_probs_out) cand_probs_out[static_cast<size_t>(pos) * top_k + k] = qv;
        }
        double r_u = splitmix64_u01(rng_seed ^ (static_cast<uint64_t>(pos + 1) * 0xBF58476D1CE4E5B9ULL));
        int last_nz = 0;
        chosen_k = -1;
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_qloc[k];
          if (qv > 0.0f) last_nz = k;
          r_u -= static_cast<double>(qv);
          if (r_u <= 0.0 && qv > 0.0f) {
            chosen_k = k;
            break;
          }
        }
        if (chosen_k < 0) chosen_k = last_nz;
        // At T > 0, keep diagnostic `chosen_cal_prob` strictly independent of the sampled `chosen_k`!
        chosen_cal_prob = fminf(mass, 0.85f * mass);
      }

      const int32_t next_pred = cand_ids[static_cast<size_t>(pos) * top_k + chosen_k];
      s_pred = (next_pred >= 0 && next_pred < n_vocab) ? next_pred : 0;
      draft_tokens_out[pos] = s_pred;

      if (prop_out) {
        prop_out->toks[pos] = s_pred;
        prop_out->probs[pos] = chosen_cal_prob;

        int sec_k = -1;
        float sec_s = -1e38f;
        for (int k = 0; k < top_k; ++k) {
          if (k == chosen_k) continue;
          if (s_scores[k] > sec_s) {
            sec_s = s_scores[k];
            sec_k = k;
          }
        }
        if (sec_k >= 0) {
          const int32_t alt_id = cand_ids[static_cast<size_t>(pos) * top_k + sec_k];
          if (alt_id >= 0 && alt_id < n_vocab && alt_id != s_pred) {
            prop_out->alt_tok[pos] = alt_id;
            prop_out->alt_prob[pos] = p_best_cal * __expf(sec_s - best_g_s);
          }
        }
        if (pos <= 2) {
          // Sort all `top_k` candidates by trilinear score descending (`chosen_k` pinned at rank 0).
          int ord[kMaxSelTopK];
          ord[0] = chosen_k;
          int n_ord = 1;
          for (int k = 0; k < top_k; ++k) {
            if (k == chosen_k) continue;
            int ins = n_ord;
            while (ins > 1 && s_scores[k] > s_scores[ord[ins - 1]]) {
              ord[ins] = ord[ins - 1];
              --ins;
            }
            ord[ins] = k;
            ++n_ord;
          }
          const int lim = (pos == 0) ? ((n_ord < DFlashProposal::kRootTopK) ? n_ord : DFlashProposal::kRootTopK)
                        : (pos == 1) ? ((n_ord < DFlashProposal::kStep1TopK) ? n_ord : DFlashProposal::kStep1TopK)
                                     : ((n_ord < DFlashProposal::kStep2TopK) ? n_ord : DFlashProposal::kStep2TopK);
          int out_idx = 0;
          for (int j = 0; j < n_ord && out_idx < lim; ++j) {
            const int kk = ord[j];
            const int32_t cid = cand_ids[static_cast<size_t>(pos) * top_k + kk];
            if (cid < 0 || cid >= n_vocab) continue;
            bool dup = false;
            for (int u = 0; u < out_idx; ++u) {
              const int32_t prev_id = (pos == 0) ? prop_out->root_rank_tok[u]
                                    : (pos == 1) ? prop_out->step1_rank_tok[u]
                                                 : prop_out->step2_rank_tok[u];
              if (prev_id == cid) { dup = true; break; }
            }
            if (dup) continue;
            const float pr = (j == 0) ? chosen_cal_prob : (p_best_cal * __expf(s_scores[kk] - best_g_s));
            if (pos == 0) {
              prop_out->root_rank_tok[out_idx] = cid;
              prop_out->root_rank_prob[out_idx] = pr;
            } else if (pos == 1) {
              prop_out->step1_rank_tok[out_idx] = cid;
              prop_out->step1_rank_prob[out_idx] = pr;
            } else {
              prop_out->step2_rank_tok[out_idx] = cid;
              prop_out->step2_rank_prob[out_idx] = pr;
            }
            ++out_idx;
          }
        }
      }
    }
    __syncthreads();
  }

  // 2) Parallel trilinear continuations for Rank-2 (`pos = 0..7`) & Root Rank-3..6 (`pos = 0`) backup branches:
  if (prop_out) {
    const int fork_lim = (n_draft - 1 < 8) ? (n_draft - 1) : 8;
    for (int f = 0; f < fork_lim; ++f) {
      if (tid == 0) s_branch_pred = prop_out->alt_tok[f];
      __syncthreads();
      if (s_branch_pred >= 0) {
        eval_step_16warps(f + 1, s_branch_pred);
        if (tid == 0) {
          int32_t c1_tok = 0;
          float c1_prob = 0.0f;
          pick_greedy_best_and_prob(f + 1, c1_tok, c1_prob);
          prop_out->alt_cont1[f] = c1_tok;
          prop_out->alt_cont1_prob[f] = c1_prob;
          if (f == 0) {
            prop_out->root_rank_cont1[1] = c1_tok;
            prop_out->root_rank_cont1_prob[1] = c1_prob;
          }
          s_branch_pred = (f < 4 && (f + 2) < n_draft) ? c1_tok : -1;
          s_branch_prob = c1_prob;
        }
        __syncthreads();
        if (s_branch_pred >= 0 && s_branch_prob > 0.05f) {
          eval_step_16warps(f + 2, s_branch_pred);
          if (tid == 0) {
            int32_t c2_tok = 0;
            float c2_prob = 0.0f;
            pick_greedy_best_and_prob(f + 2, c2_tok, c2_prob);
            prop_out->alt_cont2[f] = c2_tok;
            prop_out->alt_cont2_prob[f] = c2_prob;
          }
          __syncthreads();
        }
      }
    }

    if (n_draft >= 2) {
      for (int rk = 2; rk < 6; ++rk) {
        if (tid == 0) s_branch_pred = prop_out->root_rank_tok[rk];
        __syncthreads();
        if (s_branch_pred >= 0) {
          eval_step_16warps(1, s_branch_pred);
          if (tid == 0) {
            int32_t rc1 = 0;
            float rp1 = 0.0f;
            pick_greedy_best_and_prob(1, rc1, rp1);
            prop_out->root_rank_cont1[rk] = rc1;
            prop_out->root_rank_cont1_prob[rk] = rp1;
          }
          __syncthreads();
        }
      }
    }
  }
}

// Grid-B Parallel Multi-Slot DFlash-2 CandidateSelector (`<<<B, 512>>>`):
// Runs all `B` concurrent slots' sequential trilinear walks in parallel across `B` SMs (< 0.15 ms)!
static __global__ void __launch_bounds__(512) k_dflash2_selector_parallel_batch(
    const float* __restrict__ cand_unary,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ sel_hidden,
    const uint8_t* __restrict__ pred_cb, uint32_t pred_type, size_t pred_rb, bool pred_split_q8,
    const uint8_t* __restrict__ succ_cb, uint32_t succ_type, size_t succ_rb, bool succ_split_q8,
    int n_vocab, int rank, int top_k,
    const DFlashBatchSelItem* __restrict__ batch_items,
    int32_t* __restrict__ draft_tokens_out,
    float* __restrict__ cand_probs_out) {
  __shared__ alignas(16) float s_ph[512];
  __shared__ float s_scores[kMaxSelTopK];
  __shared__ float s_qloc[kMaxSelTopK];
  __shared__ int32_t s_pred;

  const int b = static_cast<int>(blockIdx.x);
  const DFlashBatchSelItem item = batch_items[b];
  const int row_off = item.row_off;
  const int n_draft = item.n_draft;
  const float temperature = item.temperature;
  const uint64_t rng_seed = item.rng_seed;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    s_pred = (item.root_token >= 0 && item.root_token < n_vocab) ? item.root_token : 0;
  }
  __syncthreads();

  for (int pos = 0; pos < n_draft; ++pos) {
    const int gpos = row_off + pos;
    const int32_t pred = (s_pred >= 0 && s_pred < n_vocab) ? s_pred : 0;
    if (tid < rank) {
      s_ph[tid] = dequant_cb_elem(pred_cb, pred_type, pred_rb, pred_split_q8, pred, tid) *
                  sel_hidden[static_cast<size_t>(gpos) * rank + tid];
    }
    __syncthreads();

    for (int k = warp; k < top_k; k += 16) {
      const int32_t raw_cid = cand_ids[static_cast<size_t>(gpos) * top_k + k];
      const float u_val = cand_unary[static_cast<size_t>(gpos) * top_k + k];
      const int32_t cid = (raw_cid >= 0 && raw_cid < n_vocab) ? raw_cid : 0;
      float acc = 0.0f;
      if (succ_split_q8 && rank == 256) {
        const uint8_t* srow = succ_cb + static_cast<size_t>(cid) * 272;
        const int r0 = lane * 8;
        const uint2 sq = *reinterpret_cast<const uint2*>(srow + r0);
        const float d_s = vx::quant::fitq::f16_to_f32(
            reinterpret_cast<const uint16_t*>(srow + 256)[lane >> 2]);
        const float4 ph0 = *reinterpret_cast<const float4*>(s_ph + r0);
        const float4 ph1 = *reinterpret_cast<const float4*>(s_ph + r0 + 4);
        const float dot8 =
            ph0.x * static_cast<float>(static_cast<int8_t>(sq.x & 0xFFu)) +
            ph0.y * static_cast<float>(static_cast<int8_t>((sq.x >> 8) & 0xFFu)) +
            ph0.z * static_cast<float>(static_cast<int8_t>((sq.x >> 16) & 0xFFu)) +
            ph0.w * static_cast<float>(static_cast<int8_t>((sq.x >> 24) & 0xFFu)) +
            ph1.x * static_cast<float>(static_cast<int8_t>(sq.y & 0xFFu)) +
            ph1.y * static_cast<float>(static_cast<int8_t>((sq.y >> 8) & 0xFFu)) +
            ph1.z * static_cast<float>(static_cast<int8_t>((sq.y >> 16) & 0xFFu)) +
            ph1.w * static_cast<float>(static_cast<int8_t>((sq.y >> 24) & 0xFFu));
        acc = dot8 * d_s;
      } else {
        for (int r = lane; r < rank; r += 32) {
          acc = __fmaf_rn(s_ph[r], dequant_cb_elem(succ_cb, succ_type, succ_rb, succ_split_q8, cid, r), acc);
        }
      }
      acc = kern::gpu::warp_reduce_sum(acc);
      if (lane == 0) s_scores[k] = u_val + acc;
    }
    __syncthreads();

    if (tid == 0) {
      int chosen_k = 0;
      if (temperature > 0.0f) {
        const float inv_t = 1.0f / fmaxf(1e-5f, temperature);
        float mx = -1e38f;
        for (int k = 0; k < top_k; ++k) mx = fmaxf(mx, s_scores[k] * inv_t);
        double qsum = 0.0;
        for (int k = 0; k < top_k; ++k) {
          const float e = expf(s_scores[k] * inv_t - mx);
          s_qloc[k] = e;
          qsum += static_cast<double>(e);
        }
        const float inv_q = static_cast<float>(1.0 / fmax(1e-30, qsum));
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_qloc[k] * inv_q;
          s_qloc[k] = qv;
          if (cand_probs_out) cand_probs_out[static_cast<size_t>(gpos) * top_k + k] = qv;
        }
        double r_u = splitmix64_u01(rng_seed ^ (static_cast<uint64_t>(pos + 1) * 0xBF58476D1CE4E5B9ULL));
        int last_nz = 0;
        chosen_k = -1;
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_qloc[k];
          if (qv > 0.0f) last_nz = k;
          r_u -= static_cast<double>(qv);
          if (r_u <= 0.0 && qv > 0.0f) {
            chosen_k = k;
            break;
          }
        }
        if (chosen_k < 0) chosen_k = last_nz;
      } else {
        float best_s = s_scores[0];
        for (int k = 1; k < top_k; ++k) {
          if (s_scores[k] > best_s) {
            best_s = s_scores[k];
            chosen_k = k;
          }
        }
        if (cand_probs_out) {
          for (int k = 0; k < top_k; ++k) {
            cand_probs_out[static_cast<size_t>(gpos) * top_k + k] = (k == chosen_k) ? 1.0f : 0.0f;
          }
        }
      }
      const int32_t next_pred = cand_ids[static_cast<size_t>(gpos) * top_k + chosen_k];
      s_pred = (next_pred >= 0 && next_pred < n_vocab) ? next_pred : 0;
      draft_tokens_out[gpos] = s_pred;
    }
    __syncthreads();
  }
}

inline constexpr int kDefaultSparseTopK = 16;

inline bool dflash_v1_sparse_enabled() {
  static const bool en = []() {
    const char* e = std::getenv("VXD_DFLASH_V1_SPARSE");
    return !e || !*e || std::atoi(e) != 0;
  }();
  return en;
}

// Single-warp (`32`-thread) DFlash v1 GPU Top-K Proposal & Sparse T > 0 Sampler (`~4 us`, CUDA Graph safe!).
// Unlocks VoltaXceed's full Multi-Branch SpecTree, adaptive M=8/16 tile packing, Grammar Top-16 Rescue,
// Prose Fast-Head (`m8`), and zero-D2H lossless SpecInfer T > 0 verification on DFlash v1 models (Gemma-4, Qwen3).
static __global__ void __launch_bounds__(32) k_dflash_v1_proposal(
    const float* __restrict__ cand_unary,      // [n_draft, top_k] (sorted descending)
    const int32_t* __restrict__ cand_ids,      // [n_draft, top_k]
    const float* __restrict__ row_mass,        // [n_draft] (exact Z_top_k / Z_full)
    int n_vocab, int n_draft, int top_k,
    int32_t* __restrict__ draft_tokens_out,    // [n_draft]
    float* __restrict__ cand_probs_out,        // [n_draft, top_k] (when temperature > 0)
    DFlashProposal* __restrict__ prop_out,
    const DFlashStepMeta* __restrict__ meta_ptr) {
  __shared__ float s_u[kMaxSelTopK];
  __shared__ int32_t s_id[kMaxSelTopK];
  __shared__ float s_q[kMaxSelTopK];

  const int lane = static_cast<int>(threadIdx.x);
  const float temperature = meta_ptr ? meta_ptr->temperature : 0.0f;
  const uint64_t rng_seed = meta_ptr ? meta_ptr->rng_seed : 0ULL;

  if (prop_out) {
    if (lane == 0) prop_out->n_draft = n_draft;
    if (lane < DFlashProposal::kMaxDraft) {
      prop_out->toks[lane] = 0;
      prop_out->probs[lane] = 0.0f;
      prop_out->alt_tok[lane] = -1;
      prop_out->alt_prob[lane] = 0.0f;
      prop_out->alt_cont1[lane] = -1;
      prop_out->alt_cont1_prob[lane] = 0.0f;
      prop_out->alt_cont2[lane] = -1;
      prop_out->alt_cont2_prob[lane] = 0.0f;
    }
    if (lane < DFlashProposal::kRootTopK) {
      prop_out->root_rank_tok[lane] = -1;
      prop_out->root_rank_prob[lane] = 0.0f;
    }
    if (lane < 8) {
      prop_out->root_rank_cont1[lane] = -1;
      prop_out->root_rank_cont1_prob[lane] = 0.0f;
    }
    if (lane < DFlashProposal::kStep1TopK) {
      prop_out->step1_rank_tok[lane] = -1;
      prop_out->step1_rank_prob[lane] = 0.0f;
    }
    if (lane < DFlashProposal::kStep2TopK) {
      prop_out->step2_rank_tok[lane] = -1;
      prop_out->step2_rank_prob[lane] = 0.0f;
    }
  }
  __syncwarp();

  for (int pos = 0; pos < n_draft; ++pos) {
    const size_t base = static_cast<size_t>(pos) * top_k;
    if (lane < top_k) {
      s_u[lane] = cand_unary[base + lane];
      const int32_t raw_id = cand_ids[base + lane];
      s_id[lane] = (raw_id >= 0 && raw_id < n_vocab) ? raw_id : 0;
    }
    __syncwarp();

    if (lane == 0) {
      const float u0 = s_u[0];
      float esum = 0.0f;
      for (int k = 0; k < top_k; ++k) {
        if (s_u[k] > -1e30f && u0 > -1e30f) esum += __expf(s_u[k] - u0);
      }
      const float mass = (row_mass && isfinite(row_mass[pos])) ? fminf(1.0f, fmaxf(0.0f, row_mass[pos])) : 1.0f;
      const float p0_full = (esum > 0.0f) ? (mass / esum) : 0.0f;

      int chosen_k = 0;
      float chosen_prob = p0_full;
      if (temperature > 0.0f) {
        const float inv_t = 1.0f / fmaxf(1e-5f, temperature);
        const float mx = (u0 > -1e30f) ? (u0 * inv_t) : 0.0f;
        double qsum = 0.0;
        for (int k = 0; k < top_k; ++k) {
          const float e = (s_u[k] > -1e30f && u0 > -1e30f) ? expf(s_u[k] * inv_t - mx) : 0.0f;
          s_q[k] = e;
          qsum += static_cast<double>(e);
        }
        const float inv_q = (qsum > 1e-30) ? static_cast<float>(1.0 / qsum) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
          const float qv = (qsum > 1e-30) ? (s_q[k] * inv_q) : ((k == 0) ? 1.0f : 0.0f);
          s_q[k] = qv;
          if (cand_probs_out) cand_probs_out[base + k] = qv;
        }
        double r_u = splitmix64_u01(rng_seed ^ (static_cast<uint64_t>(pos + 1) * 0xBF58476D1CE4E5B9ULL));
        int last_nz = 0;
        chosen_k = -1;
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_q[k];
          if (qv > 0.0f) last_nz = k;
          r_u -= static_cast<double>(qv);
          if (r_u <= 0.0 && qv > 0.0f) {
            chosen_k = k;
            break;
          }
        }
        if (chosen_k < 0) chosen_k = last_nz;
        // Keep diagnostic `chosen_prob` strictly independent of the sampled `chosen_k` at T > 0!
        chosen_prob = fminf(mass, 0.85f * mass);
      }

      const int32_t chosen_id = s_id[chosen_k];
      draft_tokens_out[pos] = chosen_id;

      if (prop_out) {
        prop_out->toks[pos] = chosen_id;
        prop_out->probs[pos] = chosen_prob;

        // Second-best distinct candidate (cand_unary is already sorted descending!)
        for (int k = 0; k < top_k; ++k) {
          if (k == chosen_k || s_u[k] <= -1e30f) continue;
          const int32_t alt_id = s_id[k];
          if (alt_id != chosen_id) {
            prop_out->alt_tok[pos] = alt_id;
            prop_out->alt_prob[pos] = p0_full * __expf(s_u[k] - u0);
            break;
          }
        }

        if (pos <= 2) {
          const int lim = (pos == 0) ? ((top_k < DFlashProposal::kRootTopK) ? top_k : DFlashProposal::kRootTopK)
                        : (pos == 1) ? ((top_k < DFlashProposal::kStep1TopK) ? top_k : DFlashProposal::kStep1TopK)
                                     : ((top_k < DFlashProposal::kStep2TopK) ? top_k : DFlashProposal::kStep2TopK);
          int out_idx = 0;
          for (int step_k = 0; step_k < top_k && out_idx < lim; ++step_k) {
            const int kk = (step_k == 0) ? chosen_k : ((step_k <= chosen_k) ? (step_k - 1) : step_k);
            if (s_u[kk] <= -1e30f) continue;
            const int32_t cid = s_id[kk];
            bool dup = false;
            for (int u = 0; u < out_idx; ++u) {
              const int32_t prev_id = (pos == 0) ? prop_out->root_rank_tok[u]
                                    : (pos == 1) ? prop_out->step1_rank_tok[u]
                                                 : prop_out->step2_rank_tok[u];
              if (prev_id == cid) { dup = true; break; }
            }
            if (dup) continue;
            const float pr = (step_k == 0) ? chosen_prob : (p0_full * __expf(s_u[kk] - u0));
            if (pos == 0) {
              prop_out->root_rank_tok[out_idx] = cid;
              prop_out->root_rank_prob[out_idx] = pr;
            } else if (pos == 1) {
              prop_out->step1_rank_tok[out_idx] = cid;
              prop_out->step1_rank_prob[out_idx] = pr;
            } else {
              prop_out->step2_rank_tok[out_idx] = cid;
              prop_out->step2_rank_prob[out_idx] = pr;
            }
            ++out_idx;
          }
        }
      }
    }
    __syncwarp();
  }
}

// Grid-B Parallel Multi-Slot DFlash v1 Top-K Sampler (`<<<B, 32>>>`, ~4 us, CUDA Graph safe!).
static __global__ void __launch_bounds__(32) k_dflash_v1_proposal_batch(
    const float* __restrict__ cand_unary,
    const int32_t* __restrict__ cand_ids,
    int n_vocab, int top_k,
    const DFlashBatchSelItem* __restrict__ batch_items,
    int32_t* __restrict__ draft_tokens_out,
    float* __restrict__ cand_probs_out) {
  __shared__ float s_u[kMaxSelTopK];
  __shared__ int32_t s_id[kMaxSelTopK];
  __shared__ float s_q[kMaxSelTopK];

  const int b = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const DFlashBatchSelItem item = batch_items[b];

  for (int pos = 0; pos < item.n_draft; ++pos) {
    const int gpos = item.row_off + pos;
    const size_t base = static_cast<size_t>(gpos) * top_k;
    if (lane < top_k) {
      s_u[lane] = cand_unary[base + lane];
      const int32_t raw_id = cand_ids[base + lane];
      s_id[lane] = (raw_id >= 0 && raw_id < n_vocab) ? raw_id : 0;
    }
    __syncwarp();

    if (lane == 0) {
      int chosen_k = 0;
      if (item.temperature > 0.0f) {
        const float inv_t = 1.0f / fmaxf(1e-5f, item.temperature);
        const float u0 = s_u[0];
        const float mx = (u0 > -1e30f) ? (u0 * inv_t) : 0.0f;
        double qsum = 0.0;
        for (int k = 0; k < top_k; ++k) {
          const float e = (s_u[k] > -1e30f && u0 > -1e30f) ? expf(s_u[k] * inv_t - mx) : 0.0f;
          s_q[k] = e;
          qsum += static_cast<double>(e);
        }
        const float inv_q = (qsum > 1e-30) ? static_cast<float>(1.0 / qsum) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
          const float qv = (qsum > 1e-30) ? (s_q[k] * inv_q) : ((k == 0) ? 1.0f : 0.0f);
          s_q[k] = qv;
          if (cand_probs_out) cand_probs_out[base + k] = qv;
        }
        double r_u = splitmix64_u01(item.rng_seed ^ (static_cast<uint64_t>(pos + 1) * 0xBF58476D1CE4E5B9ULL));
        int last_nz = 0;
        chosen_k = -1;
        for (int k = 0; k < top_k; ++k) {
          const float qv = s_q[k];
          if (qv > 0.0f) last_nz = k;
          r_u -= static_cast<double>(qv);
          if (r_u <= 0.0 && qv > 0.0f) {
            chosen_k = k;
            break;
          }
        }
        if (chosen_k < 0) chosen_k = last_nz;
      } else if (cand_probs_out) {
        for (int k = 0; k < top_k; ++k) {
          cand_probs_out[base + k] = (k == 0) ? 1.0f : 0.0f;
        }
      }
      draft_tokens_out[gpos] = s_id[chosen_k];
    }
    __syncwarp();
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
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ d_slots_opt = nullptr,
    const int32_t* __restrict__ d_pos_opt = nullptr,
    int slot_kv_stride = 0) {
  __shared__ float k_smem[8][256];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int work_items = M * n_head_kv;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / n_head_kv;
    const int hkv = item - m * n_head_kv;
    const int pos = d_pos_opt ? d_pos_opt[m] : (start_pos + m);
    const int req_slot = d_slots_opt ? d_slots_opt[m] : 0;
    const size_t loc = static_cast<size_t>(is_sliding ? (pos % kv_cap_tokens) : pos);
    const size_t phys_slot = static_cast<size_t>(req_slot) * static_cast<size_t>(slot_kv_stride) + loc;
    const size_t elem_off = (phys_slot * static_cast<size_t>(n_head_kv) + static_cast<size_t>(hkv)) * head_dim;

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
    const float neg_log2_base = -log2f(rope_base) / static_cast<float>(head_dim);
    for (int pair = lane; pair < half_dim; pair += 32) {
      const float freq = exp2f(neg_log2_base * static_cast<float>(2 * pair));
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

bool is_dflash_tp1_forced() {
  const char* e = std::getenv("VXD_DFLASH_TP1");
  return e && e[0] != '\0' && std::atoi(e) != 0;
}

bool can_shard_dflash_tp(const vx::gguf::ModelFiles& mf, int tp_world) {
  if ((tp_world != 2 && tp_world != 4) || !is_dflash_gguf(mf)) return false;
  return can_shard_dflash_spec_tp(parse_dflash_spec(mf), tp_world);
}

bool should_shard_dflash_tp(const vx::gguf::ModelFiles& mf, int tp_world, bool tp_p2p_active) {
  return !is_dflash_tp1_forced() && (tp_world == 2 || tp_world == 4) && tp_p2p_active &&
         can_shard_dflash_tp(mf, tp_world);
}

bool can_shard_dflash_tp2(const vx::gguf::ModelFiles& mf) {
  return can_shard_dflash_tp(mf, 2);
}

uint64_t estimate_dflash_kv_per_slot_bytes(const vx::gguf::ModelFiles& mf, int max_context, int tp_world) {
  const auto s = parse_dflash_spec(mf);
  const int tp = (tp_world == 4) ? 4 : ((tp_world >= 2) ? 2 : 1);
  uint64_t kv_b = 0;
  for (int l = 0; l < s.n_layer; ++l) {
    const bool swa = s.layer_is_sliding[static_cast<size_t>(l)] && s.sliding_window > 0;
    const int cap = swa ? (s.sliding_window + engine::kPrefillChunkSize + engine::kMaxSpecWindow + 8)
                        : (max_context + engine::kMaxSpecWindow + 8);
    kv_b += static_cast<uint64_t>(cap) * 2ull * static_cast<uint64_t>(s.kv_dim() / tp) * sizeof(__half);
  }
  return kv_b;
}

uint64_t estimate_dflash_vram_bytes(const vx::gguf::ModelFiles& mf, int max_context, int tp_world, int max_slots) {
  const auto s = parse_dflash_spec(mf);
  const int tp = (tp_world == 4) ? 4 : ((tp_world >= 2) ? 2 : 1);
  const int slots = std::clamp(max_slots, 1, engine::kMaxBatchSlots);
  uint64_t weight_b = 0;
  for (const auto* ti : mf.tensors()) {
    uint64_t tb = ti->nbytes + 64;
    if (tp > 1 && (ti->name == "fc.weight" ||
                   ti->name.find(".attn_q.weight") != std::string::npos ||
                   ti->name.find(".attn_k.weight") != std::string::npos ||
                   ti->name.find(".attn_v.weight") != std::string::npos ||
                   ti->name.find(".attn_output.weight") != std::string::npos ||
                   ti->name.find(".ffn_gate.weight") != std::string::npos ||
                   ti->name.find(".ffn_up.weight") != std::string::npos ||
                   ti->name.find(".ffn_down.weight") != std::string::npos)) {
      tb = (tb + static_cast<uint64_t>(tp - 1)) / static_cast<uint64_t>(tp);
    }
    weight_b += tb;
  }

  const uint64_t kv_b = estimate_dflash_kv_per_slot_bytes(mf, max_context, tp) * static_cast<uint64_t>(slots);
  const uint64_t tap_b = static_cast<uint64_t>(engine::kPrefillChunkSize) * s.concat_tap_dim() * sizeof(uint16_t);
  const uint64_t scratch_b = 160ull * 1024 * 1024;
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
    DeviceWeight2D wkv;       // Concatenated `[wk; wv]` in FITQ-SP (`0` extra VRAM!)
    DeviceWeight2D wk;        // Non-FITQ fallback
    DeviceWeight2D wv;        // Non-FITQ fallback
    DeviceWeight2D wo;
    DeviceWeight2D w_gate_up; // Concatenated `[ffn_gate; ffn_up]` in FITQ-SP (`0` extra VRAM!)
    DeviceWeight2D ffn_gate;  // Non-FITQ fallback
    DeviceWeight2D ffn_up;    // Non-FITQ fallback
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
  int num_slots = 1;
  int committed_len = 0;
  int max_committed_since_reset = 0;
  std::vector<int> slot_committed_len;
  std::vector<int> slot_max_committed;
  float eff_embd_scale = 1.0f;
  bool use_wmma_fp16 = false;

  double total_ms = 0.0;
  double last_prop_ms = 0.0;
  uint64_t calls = 0;

  cudaStream_t stream = nullptr;

  DeviceWeight2D w_fc;
  float* d_hidden_norm = nullptr;
  float* d_output_norm = nullptr;
  std::vector<LayerGpu> layers;

  // Optional DFlash-2 `CandidateSelector` (+ unified GPU Top-K sparse proposal for DFlash v1!)
  bool has_selector = false;
  bool use_sparse_prop = false;
  int sparse_top_k = kDefaultSparseTopK;
  DeviceWeight2D w_sel_hidden;  // [selector_rank, n_embd] (FITQ-SP)
  DeviceWeight2D w_sel_pred;    // [n_vocab, selector_rank] (Split-Q8 / F16 / F32)
  DeviceWeight2D w_sel_succ;    // [n_vocab, selector_rank] (Split-Q8 / F16 / F32)

  float* d_mask_embd = nullptr;
  float* h_root_embd_pin = nullptr;

  // Scratch workspace
  float* d_tap_f32 = nullptr;
  float* d_fc_out = nullptr;
  float* d_ctx_feat = nullptr;
  float* d_x = nullptr;
  float* d_x_norm = nullptr;
  float* d_conv_tmp = nullptr;     // [kMaxSpecWindow, n_embd]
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
  void* d_w_unpack_scratch = nullptr;
  size_t unpack_scratch_bytes = 0;

  // DFlash-2 `CandidateSelector` scratch
  float* d_topk_s1_val = nullptr;   // [kMaxSpecWindow * kTopKChunks * kMaxSelTopK]
  int32_t* d_topk_s1_idx = nullptr; // [kMaxSpecWindow * kTopKChunks * kMaxSelTopK]
  float* d_topk_s1_lse = nullptr;   // [kMaxSpecWindow * kTopKChunks]
  float* d_cand_unary = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  int32_t* d_cand_ids = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  float* d_row_mass = nullptr;      // [kMaxSpecWindow]
  float* d_cand_probs = nullptr;    // [kMaxSpecWindow * kMaxSelTopK]
  float* d_sel_hidden = nullptr;    // [kMaxSpecWindow * selector_rank]
  DFlashProposal* d_proposal = nullptr;
  DFlashProposal* h_proposal_pin = nullptr;

  // CUDA Graph step metadata & pinned staging for zero-overhead async propose_block & ingest_indexed_taps
  DFlashStepMeta* h_step_meta_pin = nullptr;
  DFlashStepMeta* d_step_meta = nullptr;
  int32_t* h_pos_pin = nullptr;
  int32_t* h_swa_slots_pin = nullptr;
  uint32_t* h_bidir_pin = nullptr;
  int32_t* h_row_idx_pin = nullptr;
  // Multi-slot batched propose & tap-ingest staging buffers
  float* d_root_embds_batch = nullptr;
  int32_t* d_batch_slot_ids = nullptr;
  int32_t* d_batch_prefix_lens = nullptr;
  int32_t* d_batch_block_starts = nullptr;
  int32_t* d_batch_row_root_idx = nullptr;
  int32_t* d_batch_draft_src_rows = nullptr;
  int32_t* d_ingest_slots = nullptr;
  int32_t* d_ingest_pos = nullptr;
  DFlashBatchSelItem* d_batch_sel = nullptr;
  int32_t* h_batch_slot_ids_pin = nullptr;
  int32_t* h_batch_prefix_lens_pin = nullptr;
  int32_t* h_batch_block_starts_pin = nullptr;
  int32_t* h_batch_row_root_idx_pin = nullptr;
  int32_t* h_batch_draft_src_rows_pin = nullptr;
  int32_t* h_ingest_slots_pin = nullptr;
  int32_t* h_ingest_pos_pin = nullptr;
  DFlashBatchSelItem* h_batch_sel_pin = nullptr;
  int32_t* h_batch_draft_pin = nullptr;

  cudaEvent_t ev_row_idx_done = nullptr;
  bool row_idx_event_pending = false;
  bool cuda_graph_disabled = false;
  std::vector<DFlashGraphEntry> propose_graphs;
  std::vector<DFlashBatchGraphEntry> batch_propose_graphs;

  void validate_slot_id(int slot_id, const char* fn) const {
    if (slot_id < 0 || slot_id >= num_slots) {
      vx::fail("DFlashDrafter::{}: invalid slot_id {} (valid [0, {}))", fn, slot_id, num_slots);
    }
  }

  void clear_propose_graphs() {
    for (auto& g : propose_graphs) {
      if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      g.exec = nullptr;
    }
    propose_graphs.clear();
    for (auto& g : batch_propose_graphs) {
      if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      g.exec = nullptr;
    }
    batch_propose_graphs.clear();
  }

  Impl(const vx::gguf::ModelFiles& mf,
       engine::HybridDenseEngine& tgt,
       int dev,
       int max_ctx,
       int slots = 1)
      : spec(parse_dflash_spec(mf)),
        target(tgt),
        device(dev),
        max_context(max_ctx),
        num_slots(std::clamp(slots, 1, engine::kMaxBatchSlots)),
        slot_committed_len(static_cast<size_t>(std::clamp(slots, 1, engine::kMaxBatchSlots)), 0),
        slot_max_committed(static_cast<size_t>(std::clamp(slots, 1, engine::kMaxBatchSlots)), 0) {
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
      w_sel_pred = df_upload_2d_tensor(mf, "selector_predecessor.weight", n_vocab, spec.selector_rank,
                                       /*allow_fitq_sp=*/false, /*allow_split_q8_256=*/true);
      w_sel_succ = df_upload_2d_tensor(mf, "selector_successor.weight", n_vocab, spec.selector_rank,
                                       /*allow_fitq_sp=*/false, /*allow_split_q8_256=*/true);
      has_selector = true;
      spec.is_dflash2 = true;
    }
    use_sparse_prop = has_selector || dflash_v1_sparse_enabled();
    sparse_top_k = has_selector ? spec.selector_top_k : kDefaultSparseTopK;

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
      if (!df_try_upload_concat2_fitq_sp(mf, p + "attn_k.weight", spec.kv_dim(),
                                         p + "attn_v.weight", spec.kv_dim(),
                                         spec.n_embd, lg.wkv)) {
        lg.wk = df_upload_2d_tensor(mf, p + "attn_k.weight", spec.kv_dim(), spec.n_embd);
        lg.wv = df_upload_2d_tensor(mf, p + "attn_v.weight", spec.kv_dim(), spec.n_embd);
      }
      lg.wo = df_upload_2d_tensor(mf, p + "attn_output.weight", spec.n_embd, spec.q_dim());
      if (!df_try_upload_concat2_fitq_sp(mf, p + "ffn_gate.weight", spec.n_ff,
                                         p + "ffn_up.weight", spec.n_ff,
                                         spec.n_embd, lg.w_gate_up)) {
        lg.ffn_gate = df_upload_2d_tensor(mf, p + "ffn_gate.weight", spec.n_ff, spec.n_embd);
        lg.ffn_up = df_upload_2d_tensor(mf, p + "ffn_up.weight", spec.n_ff, spec.n_embd);
      }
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

      const size_t kv_bytes =
          static_cast<size_t>(num_slots) * static_cast<size_t>(lg.kv_cap_tokens) * spec.kv_dim() * sizeof(__half);
      AXD_DF_CK(cudaMalloc(&lg.d_k_cache, kv_bytes));
      AXD_DF_CK(cudaMalloc(&lg.d_v_cache, kv_bytes));
      AXD_DF_CK(cudaMemset(lg.d_k_cache, 0, kv_bytes));
      AXD_DF_CK(cudaMemset(lg.d_v_cache, 0, kv_bytes));
    }

    const size_t ic = static_cast<size_t>(kIngestChunk);
    const size_t mw = static_cast<size_t>(engine::kMaxSpecWindow);

    AXD_DF_CK(cudaMallocHost(&h_root_embd_pin, mw * static_cast<size_t>(spec.n_embd) * sizeof(float)));
    target.dequant_token_embedding(spec.mask_token_id, h_root_embd_pin, eff_embd_scale);
    AXD_DF_CK(cudaMalloc(&d_mask_embd, static_cast<size_t>(spec.n_embd) * sizeof(float)));
    AXD_DF_CK(cudaMemcpy(d_mask_embd, h_root_embd_pin,
                         static_cast<size_t>(spec.n_embd) * sizeof(float), cudaMemcpyHostToDevice));
    AXD_DF_CK(cudaMalloc(&d_root_embds_batch, mw * static_cast<size_t>(spec.n_embd) * sizeof(float)));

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
    AXD_DF_CK(cudaMalloc(&d_step_meta, sizeof(DFlashStepMeta)));
    AXD_DF_CK(cudaMallocHost(&h_step_meta_pin, sizeof(DFlashStepMeta)));
    AXD_DF_CK(cudaMallocHost(&h_pos_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_swa_slots_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_bidir_pin, mw * sizeof(uint32_t)));
    AXD_DF_CK(cudaMallocHost(&h_row_idx_pin, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_batch_slot_ids, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_batch_prefix_lens, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_batch_block_starts, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_batch_row_root_idx, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_batch_draft_src_rows, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_ingest_slots, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_ingest_pos, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMalloc(&d_batch_sel, mw * sizeof(DFlashBatchSelItem)));
    AXD_DF_CK(cudaMallocHost(&h_batch_slot_ids_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_batch_prefix_lens_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_batch_block_starts_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_batch_row_root_idx_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_batch_draft_src_rows_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_ingest_slots_pin, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_ingest_pos_pin, ic * sizeof(int32_t)));
    AXD_DF_CK(cudaMallocHost(&h_batch_sel_pin, mw * sizeof(DFlashBatchSelItem)));
    AXD_DF_CK(cudaMallocHost(&h_batch_draft_pin, mw * sizeof(int32_t)));
    AXD_DF_CK(cudaEventCreateWithFlags(&ev_row_idx_done, cudaEventDisableTiming));
    if (const char* cg = std::getenv("VXD_DISABLE_CUDA_GRAPH"); cg && *cg && std::atoi(cg) != 0) {
      cuda_graph_disabled = true;
    }

    if (use_sparse_prop) {
      const size_t s1_elems = mw * kTopKChunks * kMaxSelTopK;
      const size_t ck_elems = mw * kMaxSelTopK;
      AXD_DF_CK(cudaMalloc(&d_topk_s1_val, s1_elems * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_topk_s1_idx, s1_elems * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&d_topk_s1_lse, mw * kTopKChunks * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_cand_unary, ck_elems * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_cand_ids, ck_elems * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&d_row_mass, mw * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&d_cand_probs, ck_elems * sizeof(float)));
      if (has_selector) {
        AXD_DF_CK(cudaMalloc(&d_sel_hidden, mw * spec.selector_rank * sizeof(float)));
      }
      AXD_DF_CK(cudaMalloc(&d_proposal, sizeof(DFlashProposal)));
      AXD_DF_CK(cudaMallocHost(&h_proposal_pin, sizeof(DFlashProposal)));
    }

    const int max_k = std::max({spec.concat_tap_dim(), spec.n_embd, spec.q_dim(), spec.n_ff});
    const int max_nb128 = (max_k + 127) / 128;
    if (!use_wmma_fp16) {
      AXD_DF_CK(cudaMalloc(&d_xq, ic * max_nb128 * sizeof(kern::gpu::FitqAct128)));
    }
    if (use_wmma_fp16) {
      AXD_DF_CK(cudaMalloc(&d_x_rot_f16, ic * max_nb128 * 128 * sizeof(__half)));
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const size_t want_b = 256ull * static_cast<size_t>(max_k) * sizeof(__half);
        if (free_b > want_b + (64ull << 20)) {
          if (cudaMalloc(&d_w_unpack_scratch, want_b) == cudaSuccess) {
            unpack_scratch_bytes = want_b;
          } else {
            (void)cudaGetLastError();
          }
        }
      }
    }
  }

  ~Impl() {
    (void)cudaSetDevice(device);
    clear_propose_graphs();
    auto cf = [](void* p) { if (p) (void)cudaFree(p); };
    for (auto& lg : layers) {
      cf(lg.d_attn_norm); cf(lg.d_ffn_norm); cf(lg.d_q_norm); cf(lg.d_k_norm);
      cf(lg.wq.d_ptr); cf(lg.wkv.d_ptr); cf(lg.wk.d_ptr); cf(lg.wv.d_ptr); cf(lg.wo.d_ptr);
      cf(lg.w_gate_up.d_ptr); cf(lg.ffn_gate.d_ptr); cf(lg.ffn_up.d_ptr); cf(lg.ffn_down.d_ptr);
      cf(lg.d_attn_conv_base); cf(lg.w_attn_conv_proj.d_ptr);
      cf(lg.d_ffn_conv_base); cf(lg.w_ffn_conv_proj.d_ptr);
      cf(lg.d_k_cache); cf(lg.d_v_cache);
    }
    cf(w_fc.d_ptr); cf(d_hidden_norm); cf(d_output_norm);
    cf(w_sel_hidden.d_ptr); cf(w_sel_pred.d_ptr); cf(w_sel_succ.d_ptr);
    cf(d_mask_embd);
    if (h_root_embd_pin) (void)cudaFreeHost(h_root_embd_pin);
    if (h_proposal_pin) (void)cudaFreeHost(h_proposal_pin);
    if (h_step_meta_pin) (void)cudaFreeHost(h_step_meta_pin);
    if (h_pos_pin) (void)cudaFreeHost(h_pos_pin);
    if (h_swa_slots_pin) (void)cudaFreeHost(h_swa_slots_pin);
    if (h_bidir_pin) (void)cudaFreeHost(h_bidir_pin);
    if (h_row_idx_pin) (void)cudaFreeHost(h_row_idx_pin);
    if (h_batch_slot_ids_pin) (void)cudaFreeHost(h_batch_slot_ids_pin);
    if (h_batch_prefix_lens_pin) (void)cudaFreeHost(h_batch_prefix_lens_pin);
    if (h_batch_block_starts_pin) (void)cudaFreeHost(h_batch_block_starts_pin);
    if (h_batch_row_root_idx_pin) (void)cudaFreeHost(h_batch_row_root_idx_pin);
    if (h_batch_draft_src_rows_pin) (void)cudaFreeHost(h_batch_draft_src_rows_pin);
    if (h_ingest_slots_pin) (void)cudaFreeHost(h_ingest_slots_pin);
    if (h_ingest_pos_pin) (void)cudaFreeHost(h_ingest_pos_pin);
    if (h_batch_sel_pin) (void)cudaFreeHost(h_batch_sel_pin);
    if (h_batch_draft_pin) (void)cudaFreeHost(h_batch_draft_pin);
    if (ev_row_idx_done) (void)cudaEventDestroy(ev_row_idx_done);
    cf(d_root_embds_batch);
    cf(d_batch_slot_ids); cf(d_batch_prefix_lens); cf(d_batch_block_starts);
    cf(d_batch_row_root_idx); cf(d_batch_draft_src_rows);
    cf(d_ingest_slots); cf(d_ingest_pos); cf(d_batch_sel);
    cf(d_step_meta);
    cf(d_tap_f32); cf(d_fc_out); cf(d_ctx_feat); cf(d_x); cf(d_x_norm);
    cf(d_conv_tmp); cf(d_conv_dyn);
    cf(d_q); cf(d_k_raw); cf(d_v_raw); cf(d_attn_out); cf(d_proj_tmp);
    cf(d_gate_buf); cf(d_up_buf); cf(d_logits); cf(d_argmax);
    cf(d_row_idx); cf(d_positions); cf(d_slots_swa); cf(d_bidir_mask);
    cf(d_topk_s1_val); cf(d_topk_s1_idx); cf(d_topk_s1_lse);
    cf(d_cand_unary); cf(d_cand_ids); cf(d_row_mass);
    cf(d_cand_probs); cf(d_sel_hidden); cf(d_proposal);
    cf(d_xq); cf(d_x_rot_f16); cf(d_w_unpack_scratch);
    if (stream) (void)cudaStreamDestroy(stream);
  }

  void quant_act(const float* d_in, int ncols, int M, bool vtq_r64 = false) {
    kern::gpu::launch_quantize_fitq_act(stream, d_in, ncols, M, ncols,
                                        use_wmma_fp16 ? nullptr : d_xq,
                                        nullptr, nullptr,
                                        use_wmma_fp16 ? d_x_rot_f16 : nullptr,
                                        vtq_r64);
  }

  void rmsnorm_and_quant(const float* d_in, const float* d_norm_w, int D, int M, float* d_out,
                         bool need_fitq_act, bool vtq_r64 = false) {
    if (need_fitq_act && (D % 128 == 0)) {
      kern::gpu::launch_rmsnorm_and_fitq_act(stream, d_in, D, d_norm_w, D, M, spec.rms_eps,
                                             /*add_unit_offset=*/false, d_out, D, nullptr, 0,
                                             use_wmma_fp16 ? nullptr : d_xq,
                                             nullptr, nullptr,
                                             use_wmma_fp16 ? d_x_rot_f16 : nullptr,
                                             vtq_r64);
    } else {
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, stream>>>(
          d_in, D, d_norm_w, D, spec.rms_eps, /*add_unit_offset=*/false, d_out, D);
      if (need_fitq_act) quant_act(d_out, D, M, vtq_r64);
    }
  }

  void linear_prequant(const DeviceWeight2D& w, const float* d_in, int M, float* d_out) {
    kern::gpu::launch_dense_linear_cuda(stream, w.type, w.d_ptr, w.row_bytes, w.nrows, w.ncols,
                                        d_in, w.ncols,
                                        use_wmma_fp16 ? nullptr : d_xq,
                                        nullptr, nullptr, M, d_out, w.nrows,
                                        /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                        use_wmma_fp16 ? d_x_rot_f16 : nullptr, /*force_wmma_fp16=*/false,
                                        d_w_unpack_scratch, unpack_scratch_bytes, w.fitq_sp);
  }

  void linear_prequant_2seg(const DeviceWeight2D& w, const float* d_in, int M,
                            float* d_out0, int rows0,
                            float* d_out1, int rows1) {
    kern::gpu::OutSeg4 segs;
    segs.y[0] = d_out0; segs.end_row[0] = rows0;         segs.ldy[0] = rows0;
    segs.y[1] = d_out1; segs.end_row[1] = rows0 + rows1; segs.ldy[1] = rows1;
    segs.nseg = 2;
    kern::gpu::launch_dense_linear_segs_cuda(stream, w.type, w.d_ptr, w.row_bytes, w.nrows, w.ncols,
                                             d_in, w.ncols,
                                             use_wmma_fp16 ? nullptr : d_xq,
                                             nullptr, nullptr, M, segs,
                                             /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                             use_wmma_fp16 ? d_x_rot_f16 : nullptr, /*force_wmma_fp16=*/false,
                                             d_w_unpack_scratch, unpack_scratch_bytes, w.fitq_sp);
  }

  void linear_proj(const DeviceWeight2D& w, const float* d_in, int M, float* d_out) {
    if (df_is_trellis128(w.type)) {
      quant_act(d_in, w.ncols, M, df_is_vtq(w.type));
    }
    linear_prequant(w, d_in, M, d_out);
  }

  void ingest_chunk_internal(const uint16_t* d_taps_bf16,
                             const int32_t* h_indices_or_null,
                             int row_offset,
                             int start_pos,
                             int chunk,
                             int slot_id = 0,
                             const int32_t* h_slots_opt = nullptr,
                             const int32_t* h_pos_opt = nullptr) {
    if (chunk <= 0) return;
    const int concat_d = spec.concat_tap_dim();
    if (h_indices_or_null || h_slots_opt) {
      if (row_idx_event_pending) {
        AXD_DF_CK(cudaEventSynchronize(ev_row_idx_done));
        row_idx_event_pending = false;
      }
      if (h_indices_or_null) {
        std::memcpy(h_row_idx_pin, h_indices_or_null, static_cast<size_t>(chunk) * sizeof(int32_t));
        AXD_DF_CK(cudaMemcpyAsync(d_row_idx, h_row_idx_pin,
                                  static_cast<size_t>(chunk) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream));
      }
      if (h_slots_opt && h_pos_opt) {
        std::memcpy(h_ingest_slots_pin, h_slots_opt, static_cast<size_t>(chunk) * sizeof(int32_t));
        std::memcpy(h_ingest_pos_pin, h_pos_opt, static_cast<size_t>(chunk) * sizeof(int32_t));
        AXD_DF_CK(cudaMemcpyAsync(d_ingest_slots, h_ingest_slots_pin,
                                  static_cast<size_t>(chunk) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream));
        AXD_DF_CK(cudaMemcpyAsync(d_ingest_pos, h_ingest_pos_pin,
                                  static_cast<size_t>(chunk) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream));
      }
      AXD_DF_CK(cudaEventRecord(ev_row_idx_done, stream));
      row_idx_event_pending = true;
    }
    const int tot = chunk * concat_d;
    k_unpack_bf16_taps<<<(tot + 255) / 256, 256, 0, stream>>>(
        d_taps_bf16, h_indices_or_null ? d_row_idx : nullptr, row_offset, chunk, concat_d, d_tap_f32);

    linear_proj(w_fc, d_tap_f32, chunk, d_fc_out);

    const uint32_t kv_t = layers[0].wkv.d_ptr ? layers[0].wkv.type : layers[0].wk.type;
    const bool kv_is_tr = df_is_trellis128(kv_t);
    rmsnorm_and_quant(d_fc_out, d_hidden_norm, spec.n_embd, chunk, d_ctx_feat, kv_is_tr, df_is_vtq(kv_t));

    const int kv_items = chunk * spec.n_head_kv;
    const int kv_grid = std::min(1024, (kv_items + 7) / 8);

    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      if (!h_pos_opt) {
        if (start_pos < 0 || start_pos + chunk > (lg.is_sliding ? (max_context + 65536) : lg.kv_cap_tokens)) {
          vx::fail("DFlashDrafter: context overflow at pos {} (cap={})", start_pos + chunk, lg.kv_cap_tokens);
        }
      }
      if (lg.wkv.d_ptr != nullptr) {
        linear_prequant_2seg(lg.wkv, d_ctx_feat, chunk, d_k_raw, spec.kv_dim(), d_v_raw, spec.kv_dim());
      } else {
        linear_prequant(lg.wk, d_ctx_feat, chunk, d_k_raw);
        linear_prequant(lg.wv, d_ctx_feat, chunk, d_v_raw);
      }

      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      if (h_slots_opt && h_pos_opt) {
        k_ctx_kv_prep_and_cache_write<<<kv_grid, 256, 0, stream>>>(
            d_k_raw, d_v_raw, lg.d_k_norm,
            chunk, spec.n_head_kv, spec.head_dim,
            spec.rope_base, spec.rms_eps,
            lg.is_sliding, ring_or_cap, 0,
            lg.d_k_cache, lg.d_v_cache,
            d_ingest_slots, d_ingest_pos, lg.kv_cap_tokens);
      } else {
        const size_t slot_elem_off =
            static_cast<size_t>(slot_id) * static_cast<size_t>(lg.kv_cap_tokens) * static_cast<size_t>(spec.kv_dim());
        k_ctx_kv_prep_and_cache_write<<<kv_grid, 256, 0, stream>>>(
            d_k_raw, d_v_raw, lg.d_k_norm,
            chunk, spec.n_head_kv, spec.head_dim,
            spec.rope_base, spec.rms_eps,
            lg.is_sliding, ring_or_cap, start_pos,
            lg.d_k_cache + slot_elem_off, lg.d_v_cache + slot_elem_off);
      }
    }
  }

  void copy_kv_prefix_slot(int dst_slot, int src_slot, int num_tokens) {
    validate_slot_id(dst_slot, "copy_kv_prefix_slot");
    validate_slot_id(src_slot, "copy_kv_prefix_slot");
    if (dst_slot == src_slot || num_tokens <= 0) {
      slot_committed_len[static_cast<size_t>(dst_slot)] = num_tokens;
      slot_max_committed[static_cast<size_t>(dst_slot)] = num_tokens;
      if (dst_slot == 0) {
        committed_len = num_tokens;
        max_committed_since_reset = num_tokens;
      }
      return;
    }
    AXD_DF_CK(cudaSetDevice(device));
    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      const int n_copy = lg.is_sliding ? std::min(num_tokens, lg.swa_ring_cap)
                                       : std::min(num_tokens, lg.kv_cap_tokens);
      if (n_copy <= 0) continue;
      const size_t row_elems = static_cast<size_t>(spec.kv_dim());
      const size_t dst_off = static_cast<size_t>(dst_slot) * static_cast<size_t>(lg.kv_cap_tokens) * row_elems;
      const size_t src_off = static_cast<size_t>(src_slot) * static_cast<size_t>(lg.kv_cap_tokens) * row_elems;
      const size_t bytes = static_cast<size_t>(n_copy) * row_elems * sizeof(__half);
      AXD_DF_CK(cudaMemcpyAsync(lg.d_k_cache + dst_off, lg.d_k_cache + src_off, bytes,
                                cudaMemcpyDeviceToDevice, stream));
      AXD_DF_CK(cudaMemcpyAsync(lg.d_v_cache + dst_off, lg.d_v_cache + src_off, bytes,
                                cudaMemcpyDeviceToDevice, stream));
    }
    AXD_DF_CK(cudaStreamSynchronize(stream));
    slot_committed_len[static_cast<size_t>(dst_slot)] = num_tokens;
    slot_max_committed[static_cast<size_t>(dst_slot)] = num_tokens;
    if (dst_slot == 0) {
      committed_len = num_tokens;
      max_committed_since_reset = num_tokens;
    }
  }

  void propose_batch(std::span<const BatchDraftItem> reqs,
                     int32_t* draft_tokens_out,
                     int32_t* sparse_cand_ids_out,
                     float* sparse_cand_probs_out) {
    const int B = static_cast<int>(reqs.size());
    if (B <= 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    AXD_DF_CK(cudaSetDevice(device));

    int swa_ring = std::max(spec.sliding_window, 512);
    for (const auto& lg : layers) {
      if (lg.is_sliding) { swa_ring = lg.swa_ring_cap; break; }
    }

    int M_total = 0;
    int n_draft_total = 0;
    bool any_stochastic = false;
    uint64_t seen_slots = 0ull;
    for (int b = 0; b < B; ++b) {
      const auto& rq = reqs[static_cast<size_t>(b)];
      validate_slot_id(rq.slot_id, "propose_batch");
      const uint64_t bit = 1ull << static_cast<unsigned>(rq.slot_id);
      if ((seen_slots & bit) != 0ull) {
        vx::fail("DFlashDrafter::propose_batch: duplicate slot_id {}", rq.slot_id);
      }
      seen_slots |= bit;
      const int q_len = std::clamp(rq.verify_size, 2, spec.block_size);
      if (M_total + q_len > engine::kMaxSpecWindow) {
        vx::fail("DFlashDrafter::propose_batch: total window {} exceeds kMaxSpecWindow={}",
                 M_total + q_len, engine::kMaxSpecWindow);
      }
      const int start = slot_committed_len[static_cast<size_t>(rq.slot_id)];
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& lg = layers[static_cast<size_t>(l)];
        if (!lg.is_sliding && (start < 0 || start + q_len > lg.kv_cap_tokens)) {
          vx::fail("DFlashDrafter::propose_batch: context overflow on slot {} layer {} ({}+{} > {})",
                   rq.slot_id, l, start, q_len, lg.kv_cap_tokens);
        }
      }
      target.dequant_token_embedding(
          rq.root_token, h_root_embd_pin + static_cast<size_t>(b) * static_cast<size_t>(spec.n_embd), eff_embd_scale);

      const uint32_t user_bidir = (((1u << q_len) - 1u) << M_total);
      h_batch_sel_pin[b] = DFlashBatchSelItem{n_draft_total, q_len - 1, rq.root_token, rq.temperature, rq.rng_seed};
      if (rq.temperature > 0.0f) any_stochastic = true;

      for (int j = 0; j < q_len; ++j) {
        const int row = M_total + j;
        h_pos_pin[row] = start + j;
        h_swa_slots_pin[row] = swa_ring + j;
        h_bidir_pin[row] = user_bidir;
        h_batch_slot_ids_pin[row] = rq.slot_id;
        h_batch_prefix_lens_pin[row] = start;
        h_batch_block_starts_pin[row] = M_total;
        h_batch_row_root_idx_pin[row] = (j == 0) ? b : -1;
        if (j > 0) {
          h_batch_draft_src_rows_pin[n_draft_total++] = row;
        }
      }
      M_total += q_len;
    }

    AXD_DF_CK(cudaMemcpyAsync(d_root_embds_batch, h_root_embd_pin,
                              static_cast<size_t>(B) * static_cast<size_t>(spec.n_embd) * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaMemcpyAsync(d_positions, h_pos_pin, static_cast<size_t>(M_total) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaMemcpyAsync(d_slots_swa, h_swa_slots_pin, static_cast<size_t>(M_total) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaMemcpyAsync(d_bidir_mask, h_bidir_pin, static_cast<size_t>(M_total) * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaMemcpyAsync(d_batch_slot_ids, h_batch_slot_ids_pin, static_cast<size_t>(M_total) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaMemcpyAsync(d_batch_prefix_lens, h_batch_prefix_lens_pin, static_cast<size_t>(M_total) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaMemcpyAsync(d_batch_block_starts, h_batch_block_starts_pin, static_cast<size_t>(M_total) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaMemcpyAsync(d_batch_row_root_idx, h_batch_row_root_idx_pin, static_cast<size_t>(M_total) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaMemcpyAsync(d_batch_draft_src_rows, h_batch_draft_src_rows_pin,
                              static_cast<size_t>(n_draft_total) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream));
    AXD_DF_CK(cudaMemcpyAsync(d_batch_sel, h_batch_sel_pin, static_cast<size_t>(B) * sizeof(DFlashBatchSelItem),
                              cudaMemcpyHostToDevice, stream));

    // Also build causal mask per row in case any layer has `is_causal == true`:
    // Notice `h_bidir_pin` holds full per-user block mask; for causal layers, we simply pass `h_bidir_pin` masked
    // per row on-the-fly? Even cleaner: check if any layer is causal; if not (DFlash-2 is bidirectional!), zero extra buffer.
    // If any layer IS causal, build a causal mask array in `d_row_idx` (`<= 32` ints, unused during propose!).
    bool any_causal = false;
    for (const auto& lg : layers) if (lg.is_causal) { any_causal = true; break; }
    if (any_causal) {
      for (int row = 0; row < M_total; ++row) {
        const int bs = h_batch_block_starts_pin[row];
        const int local_j = row - bs;
        const uint32_t cm = (((1u << (local_j + 1)) - 1u) << bs);
        h_row_idx_pin[row] = static_cast<int32_t>(cm);
      }
      AXD_DF_CK(cudaMemcpyAsync(d_row_idx, h_row_idx_pin, static_cast<size_t>(M_total) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream));
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(spec.head_dim));
    const int conv_blocks = (M_total * spec.n_embd + 255) / 256;
    const auto head = target.shared_output_head();

    auto emit_batch_gpu = [&]() {
      const int emb_elems = M_total * spec.n_embd;
      k_fill_batch_embeddings<<<(emb_elems + 255) / 256, 256, 0, stream>>>(
          d_root_embds_batch, d_mask_embd, d_batch_row_root_idx, M_total, spec.n_embd, d_x);

      for (int l = 0; l < spec.n_layer; ++l) {
        auto& lg = layers[static_cast<size_t>(l)];

        const float* d_attn_in = d_x_norm;
        const bool q_is_tr = df_is_trellis128(lg.wq.type);
        const bool q_is_vtq = df_is_vtq(lg.wq.type);
        if (lg.has_attn_conv) {
          const bool cproj_tr = df_is_trellis128(lg.w_attn_conv_proj.type);
          const bool cproj_vtq = df_is_vtq(lg.w_attn_conv_proj.type);
          rmsnorm_and_quant(d_x, lg.d_attn_norm, spec.n_embd, M_total, d_x_norm, cproj_tr, cproj_vtq);
          linear_prequant(lg.w_attn_conv_proj, d_x_norm, M_total, d_conv_dyn);
          k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, stream>>>(
              d_x_norm, d_conv_dyn, lg.d_attn_conv_base,
              M_total, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/0,
              d_conv_tmp, d_batch_block_starts);
          d_attn_in = d_conv_tmp;
          if (q_is_tr) quant_act(d_attn_in, spec.n_embd, M_total, q_is_vtq);
        } else {
          rmsnorm_and_quant(d_x, lg.d_attn_norm, spec.n_embd, M_total, d_x_norm, q_is_tr, q_is_vtq);
        }

        linear_prequant(lg.wq, d_attn_in, M_total, d_q);
        if (lg.wkv.d_ptr != nullptr) {
          linear_prequant_2seg(lg.wkv, d_attn_in, M_total, d_k_raw, spec.kv_dim(), d_v_raw, spec.kv_dim());
        } else {
          linear_prequant(lg.wk, d_attn_in, M_total, d_k_raw);
          linear_prequant(lg.wv, d_attn_in, M_total, d_v_raw);
        }

        const int32_t* d_slots = lg.is_sliding ? d_slots_swa : nullptr;
        const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
        const int prep_items = M_total * (spec.n_head + spec.n_head_kv);
        const int prep_grid = std::min(1024, (prep_items + 7) / 8);
        kern::gpu::launch_qkv_prep_and_cache_write<false>(
            stream, prep_grid,
            d_q, d_k_raw, d_v_raw,
            nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
            M_total, spec.n_head, spec.n_head_kv, spec.head_dim, /*rope_dim=*/spec.head_dim,
            spec.rope_base, /*rope_neox=*/true, /*rope_proportional=*/false, spec.rms_eps, /*norm_add_unit=*/false,
            /*k_eq_v=*/false, /*has_v_norm=*/false, lg.is_sliding, ring_or_cap,
            d_positions, d_slots, lg.d_k_cache, lg.d_v_cache,
            nullptr, nullptr, nullptr, 0, 0,
            1.0f, 1.0f, 4.0f, 8192,
            d_batch_slot_ids, lg.kv_cap_tokens);

        const uint32_t* layer_mask = lg.is_causal ? reinterpret_cast<const uint32_t*>(d_row_idx) : d_bidir_mask;
        const bool wo_fuse_vtq = df_is_vtq(lg.wo.type) && lg.wo.fitq_sp && use_wmma_fp16 && (d_x_rot_f16 != nullptr) &&
                                 (spec.head_dim == 128 || spec.head_dim == 256);
        const bool wo_fused = launch_df_flash_batch_attn(
            stream, d_q, lg.d_k_cache, lg.d_v_cache,
            M_total, spec.n_head, spec.n_head_kv, spec.head_dim, attn_scale,
            lg.is_sliding, lg.is_sliding ? spec.sliding_window : 0, ring_or_cap, lg.kv_cap_tokens,
            d_positions, d_slots, layer_mask, d_batch_slot_ids, d_batch_prefix_lens, d_attn_out,
            wo_fuse_vtq ? d_x_rot_f16 : nullptr, /*write_attn_out=*/!wo_fuse_vtq);

        if (wo_fused) {
          linear_prequant(lg.wo, d_attn_out, M_total, d_proj_tmp);
        } else {
          linear_proj(lg.wo, d_attn_out, M_total, d_proj_tmp);
        }
        const float* d_attn_res = d_proj_tmp;
        if (lg.has_attn_conv) {
          k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, stream>>>(
              d_proj_tmp, d_conv_dyn, lg.d_attn_conv_base,
              M_total, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/1,
              d_conv_tmp, d_batch_block_starts);
          d_attn_res = d_conv_tmp;
        }
        kern::gpu::k_sublayer_postnorm_residual<<<M_total, 256, 0, stream>>>(
            d_x, spec.n_embd, d_attn_res, spec.n_embd, nullptr, 0,
            nullptr, nullptr, spec.n_embd, spec.rms_eps, false);

        const float* d_ffn_in = d_x_norm;
        const uint32_t gu_t = lg.w_gate_up.d_ptr ? lg.w_gate_up.type : lg.ffn_gate.type;
        const bool gu_is_tr = df_is_trellis128(gu_t);
        const bool gu_is_vtq = df_is_vtq(gu_t);
        if (lg.has_ffn_conv) {
          const bool fproj_tr = df_is_trellis128(lg.w_ffn_conv_proj.type);
          const bool fproj_vtq = df_is_vtq(lg.w_ffn_conv_proj.type);
          rmsnorm_and_quant(d_x, lg.d_ffn_norm, spec.n_embd, M_total, d_x_norm, fproj_tr, fproj_vtq);
          linear_prequant(lg.w_ffn_conv_proj, d_x_norm, M_total, d_conv_dyn);
          k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, stream>>>(
              d_x_norm, d_conv_dyn, lg.d_ffn_conv_base,
              M_total, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/0,
              d_conv_tmp, d_batch_block_starts);
          d_ffn_in = d_conv_tmp;
          if (gu_is_tr) quant_act(d_ffn_in, spec.n_embd, M_total, gu_is_vtq);
        } else {
          rmsnorm_and_quant(d_x, lg.d_ffn_norm, spec.n_embd, M_total, d_x_norm, gu_is_tr, gu_is_vtq);
        }

        if (lg.w_gate_up.d_ptr != nullptr) {
          linear_prequant_2seg(lg.w_gate_up, d_ffn_in, M_total, d_gate_buf, spec.n_ff, d_up_buf, spec.n_ff);
        } else {
          linear_prequant(lg.ffn_gate, d_ffn_in, M_total, d_gate_buf);
          linear_prequant(lg.ffn_up, d_ffn_in, M_total, d_up_buf);
        }

        const bool down_is_tr = df_is_trellis128(lg.ffn_down.type);
        const bool down_is_vtq = df_is_vtq(lg.ffn_down.type);
        if (down_is_tr && (spec.n_ff % 128 == 0)) {
          kern::gpu::launch_glu_and_fitq_act(stream, d_gate_buf, d_up_buf,
                                             M_total, spec.n_ff, /*is_geglu=*/false,
                                             /*d_h_opt=*/nullptr,
                                             use_wmma_fp16 ? nullptr : d_xq,
                                             nullptr, nullptr,
                                             use_wmma_fp16 ? d_x_rot_f16 : nullptr,
                                             down_is_vtq);
          linear_prequant(lg.ffn_down, d_gate_buf, M_total, d_proj_tmp);
        } else {
          const int glu_tot = M_total * spec.n_ff;
          kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, stream>>>(
              d_gate_buf, d_up_buf, glu_tot, /*is_geglu=*/false, d_gate_buf);
          linear_proj(lg.ffn_down, d_gate_buf, M_total, d_proj_tmp);
        }

        const float* d_ffn_res = d_proj_tmp;
        if (lg.has_ffn_conv) {
          k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, stream>>>(
              d_proj_tmp, d_conv_dyn, lg.d_ffn_conv_base,
              M_total, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/1,
              d_conv_tmp, d_batch_block_starts);
          d_ffn_res = d_conv_tmp;
        }
        kern::gpu::k_sublayer_postnorm_residual<<<M_total, 256, 0, stream>>>(
            d_x, spec.n_embd, d_ffn_res, spec.n_embd, nullptr, 0,
            nullptr, nullptr, spec.n_embd, spec.rms_eps, false);
      }

      // Gather `n_draft_total` non-root hidden rows -> Final Norm -> Shared LM Head -> Grid-B Selector!
      const int g_elems = n_draft_total * spec.n_embd;
      k_gather_rows_f32<<<(g_elems + 255) / 256, 256, 0, stream>>>(
          d_x, d_batch_draft_src_rows, n_draft_total, spec.n_embd, d_proj_tmp);

      const bool head_tr = df_is_trellis128(head.type);
      const bool head_vtq = df_is_vtq(head.type);
      const bool sel_tr = has_selector && df_is_trellis128(w_sel_hidden.type);
      const bool sel_vtq = has_selector && df_is_vtq(w_sel_hidden.type);
      rmsnorm_and_quant(d_proj_tmp, d_output_norm, spec.n_embd, n_draft_total,
                        d_x_norm, head_tr || sel_tr, head_tr ? head_vtq : sel_vtq);

      kern::gpu::launch_dense_linear_cuda(stream, head.type, head.d_weight, head.row_bytes,
                                          head.n_vocab, spec.n_embd, d_x_norm, spec.n_embd,
                                          use_wmma_fp16 ? nullptr : d_xq,
                                          nullptr, nullptr, n_draft_total, d_logits, head.n_vocab,
                                          /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          use_wmma_fp16 ? d_x_rot_f16 : nullptr,
                                          /*force_wmma_fp16=*/false,
                                          d_w_unpack_scratch, unpack_scratch_bytes,
                                          head.fitq_sp);

      if (use_sparse_prop) {
        if (has_selector) {
          if (sel_tr && (!head_tr || head_vtq == sel_vtq)) {
            linear_prequant(w_sel_hidden, d_x_norm, n_draft_total, d_sel_hidden);
          } else {
            linear_proj(w_sel_hidden, d_x_norm, n_draft_total, d_sel_hidden);
          }
        }
        if (spec.output_multiplier != 1.0f || spec.final_logit_softcap > 0.0f) {
          const int ltot = n_draft_total * head.n_vocab;
          k_scale_and_softcap_inplace<<<(ltot + 255) / 256, 256, 0, stream>>>(
              d_logits, ltot, spec.output_multiplier, spec.final_logit_softcap);
        }
        const int top_k = sparse_top_k;
        const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft_total));
        k_topk_stage1<<<s1_grid, 256, 0, stream>>>(
            d_logits, head.n_vocab, top_k, d_topk_s1_val, d_topk_s1_idx, d_topk_s1_lse);
        k_topk_stage2<<<n_draft_total, 256, 0, stream>>>(
            d_topk_s1_val, d_topk_s1_idx, d_topk_s1_lse, top_k, d_cand_unary, d_cand_ids, d_row_mass);
        if (has_selector) {
          k_dflash2_selector_parallel_batch<<<B, 512, 0, stream>>>(
              d_cand_unary, d_cand_ids, d_sel_hidden,
              w_sel_pred.d_ptr, w_sel_pred.type, w_sel_pred.row_bytes, w_sel_pred.split_q8_256,
              w_sel_succ.d_ptr, w_sel_succ.type, w_sel_succ.row_bytes, w_sel_succ.split_q8_256,
              head.n_vocab, spec.selector_rank, top_k,
              d_batch_sel, d_argmax, any_stochastic ? d_cand_probs : nullptr);
        } else {
          k_dflash_v1_proposal_batch<<<B, 32, 0, stream>>>(
              d_cand_unary, d_cand_ids, head.n_vocab, top_k,
              d_batch_sel, d_argmax, any_stochastic ? d_cand_probs : nullptr);
        }
      } else {
        kern::gpu::launch_logit_softcap_and_argmax(stream, d_logits, n_draft_total, head.n_vocab,
                                                   spec.final_logit_softcap, d_argmax,
                                                   spec.output_multiplier, /*need_scaled_logits=*/false);
      }
    };

    bool launched_graph = false;
    if (!cuda_graph_disabled) {
      DFlashBatchGraphKey key{B, M_total, n_draft_total, static_cast<uint8_t>(any_stochastic ? 1 : 0)};
      DFlashBatchGraphEntry* entry = nullptr;
      for (auto& g : batch_propose_graphs) {
        if (g.key == key) { entry = &g; break; }
      }
      if (!entry && batch_propose_graphs.size() < 24) {
        batch_propose_graphs.push_back(DFlashBatchGraphEntry{key, 0, nullptr});
        entry = &batch_propose_graphs.back();
      }
      if (entry) {
        if (entry->exec) {
          AXD_DF_CK(cudaGraphLaunch(entry->exec, stream));
          launched_graph = true;
        } else if (entry->seen == 0) {
          entry->seen = 1;
          emit_batch_gpu();
          launched_graph = true;
        } else {
          cudaGraph_t graph = nullptr;
          if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            emit_batch_gpu();
            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
              cudaGraphExec_t exec = nullptr;
              if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                entry->exec = exec;
                (void)cudaGraphDestroy(graph);
                AXD_DF_CK(cudaGraphLaunch(entry->exec, stream));
                launched_graph = true;
              } else {
                (void)cudaGraphDestroy(graph);
              }
            }
          }
          if (!launched_graph) {
            (void)cudaGetLastError();
            cuda_graph_disabled = true;
          }
        }
      }
    }
    if (!launched_graph) emit_batch_gpu();

    if (draft_tokens_out) {
      AXD_DF_CK(cudaMemcpyAsync(h_batch_draft_pin, d_argmax,
                                static_cast<size_t>(n_draft_total) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream));
    }
    if (use_sparse_prop && sparse_cand_ids_out) {
      AXD_DF_CK(cudaMemcpyAsync(sparse_cand_ids_out, d_cand_ids,
                                static_cast<size_t>(n_draft_total * sparse_top_k) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream));
    }
    if (use_sparse_prop && sparse_cand_probs_out && any_stochastic) {
      AXD_DF_CK(cudaMemcpyAsync(sparse_cand_probs_out, d_cand_probs,
                                static_cast<size_t>(n_draft_total * sparse_top_k) * sizeof(float),
                                cudaMemcpyDeviceToHost, stream));
    }
    AXD_DF_CK(cudaStreamSynchronize(stream));
    row_idx_event_pending = false;
    if (draft_tokens_out) {
      std::memcpy(draft_tokens_out, h_batch_draft_pin, static_cast<size_t>(n_draft_total) * sizeof(int32_t));
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    last_prop_ms = ms;
    total_ms += ms;
    calls += 1;
  }
};

struct DFlashDrafter::Tp2Impl {
  struct LayerGpu {
    bool is_sliding = false;
    bool is_causal = true;
    int swa_ring_cap = 0;
    int kv_cap_tokens = 0;
    int n_head_local = 0;
    int n_head_kv_local = 0;
    int q_local = 0;
    int kv_local = 0;
    int ff_local = 0;

    float* d_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;

    DeviceWeight2D wq;
    DeviceWeight2D wkv;
    DeviceWeight2D wk;
    DeviceWeight2D wv;
    DeviceWeight2D wo;
    DeviceWeight2D w_gate_up;
    DeviceWeight2D ffn_gate;
    DeviceWeight2D ffn_up;
    DeviceWeight2D ffn_down;

    bool has_attn_conv = false;
    float* d_attn_conv_base = nullptr;
    DeviceWeight2D w_attn_conv_proj;
    bool has_ffn_conv = false;
    float* d_ffn_conv_base = nullptr;
    DeviceWeight2D w_ffn_conv_proj;

    __half* d_k_cache = nullptr;
    __half* d_v_cache = nullptr;
  };

  struct RankState {
    int rank = 0;
    int dev = 0;
    int sm_count = 80;
    bool use_wmma_fp16 = false;

    cudaStream_t stream = nullptr;
    cudaEvent_t ev_row_idx_done = nullptr;
    cudaEvent_t ev_bulk_push[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev_bulk_rx_free = nullptr;
    bool row_idx_event_pending = false;
    bool bulk_rx_busy = false;

    int fc_col_off = 0;
    int fc_cols_local = 0;
    int n_head_local = 0;
    int n_head_kv_local = 0;
    int q_local = 0;
    int kv_local = 0;
    int ff_local = 0;

    DeviceWeight2D w_fc;
    float* d_hidden_norm = nullptr;
    float* d_output_norm = nullptr;
    std::vector<LayerGpu> layers;

    // Selector weights (Rank 0 only)
    DeviceWeight2D w_sel_hidden;
    DeviceWeight2D w_sel_pred;
    DeviceWeight2D w_sel_succ;

    float* d_mask_embd = nullptr;
    float* h_root_embd_pin = nullptr;

    // Scratch workspace
    float* d_tap_f32 = nullptr;
    float* d_fc_out = nullptr;
    float* d_ctx_feat = nullptr;
    float* d_x = nullptr;
    float* d_x_norm = nullptr;
    float* d_conv_tmp = nullptr;
    float* d_conv_dyn = nullptr;
    float* d_q = nullptr;
    float* d_k_raw = nullptr;
    float* d_v_raw = nullptr;
    float* d_attn_out = nullptr;
    float* d_proj_tmp = nullptr;
    float* d_gate_buf = nullptr;
    float* d_up_buf = nullptr;
    float* d_logits = nullptr;
    int32_t* d_argmax = nullptr;
    float* d_argmax_val = nullptr;
    float* d_argmax_pval = nullptr;
    int32_t* d_argmax_pidx = nullptr;
    int32_t* d_row_idx = nullptr;
    int32_t* d_positions = nullptr;
    int32_t* d_slots_swa = nullptr;
    uint32_t* d_bidir_mask = nullptr;
    kern::gpu::FitqAct128* d_xq = nullptr;
    __half* d_x_rot_f16 = nullptr;
    void* d_w_unpack_scratch = nullptr;
    size_t unpack_scratch_bytes = 0;

    // NVLink TORQ / PCIe P2P LL8 + bulk prefill ingest P2P receive buffers (`W in {2, 4}`)
    uint64_t* d_comm_data[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    uint32_t* d_comm_flag[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    float* d_bulk_peer_rx[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    uint32_t* d_timeout_flag = nullptr;
    uint32_t* h_timeout_pin = nullptr;

    // Sharded Top-K + LSE + Peer Push Buffers (Rank 0 receives all `W-1` peers' ~2 KB Top-K/argmax directly over P2P!)
    float* d_topk_s1_val = nullptr;
    int32_t* d_topk_s1_idx = nullptr;
    float* d_topk_s1_lse = nullptr;
    float* d_cand_unary = nullptr;
    int32_t* d_cand_ids = nullptr;
    float* d_shard_lse = nullptr;
    float* d_peer_cand_unary[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    int32_t* d_peer_cand_ids[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    float* d_peer_lse[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    uint32_t* d_peer_topk_seq[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    float* d_row_mass = nullptr;
    float* d_cand_probs = nullptr;
    float* d_sel_hidden = nullptr;
    DFlashProposal* d_proposal = nullptr;
    DFlashProposal* h_proposal_pin = nullptr;

    // Pinned step metadata & ingest staging
    DFlashStepMeta* h_step_meta_pin = nullptr;
    DFlashStepMeta* d_step_meta = nullptr;
    uint32_t* h_ingest_epoch_pin = nullptr;
    uint32_t* d_ingest_epoch = nullptr;
    int32_t* h_pos_pin = nullptr;
    int32_t* h_swa_slots_pin = nullptr;
    uint32_t* h_bidir_pin = nullptr;
    int32_t* h_row_idx_pin = nullptr;
    float* h_logits_pin = nullptr;

    // Multi-slot batched propose & tap-ingest staging buffers
    float* d_root_embds_batch = nullptr;
    int32_t* d_batch_slot_ids = nullptr;
    int32_t* d_batch_prefix_lens = nullptr;
    int32_t* d_batch_block_starts = nullptr;
    int32_t* d_batch_row_root_idx = nullptr;
    int32_t* d_batch_draft_src_rows = nullptr;
    int32_t* d_ingest_slots = nullptr;
    int32_t* d_ingest_pos = nullptr;
    DFlashBatchSelItem* d_batch_sel = nullptr;
    int32_t* h_batch_slot_ids_pin = nullptr;
    int32_t* h_batch_prefix_lens_pin = nullptr;
    int32_t* h_batch_block_starts_pin = nullptr;
    int32_t* h_batch_row_root_idx_pin = nullptr;
    int32_t* h_batch_draft_src_rows_pin = nullptr;
    int32_t* h_ingest_slots_pin = nullptr;
    int32_t* h_ingest_pos_pin = nullptr;
    DFlashBatchSelItem* h_batch_sel_pin = nullptr;
    int32_t* h_batch_draft_pin = nullptr;

    std::vector<DFlashGraphEntry> propose_graphs;
    std::vector<DFlashBatchGraphEntry> batch_propose_graphs;
  };

  DFlashSpec spec;
  engine::HybridDenseEngine& target;
  engine::DualRankExecutor* exec = nullptr;
  int world = 2;
  engine::TpCommTransport transport = engine::TpCommTransport::NvLinkTorq;
  int max_context = 4096;
  int num_slots = 1;
  int committed_len = 0;
  int max_committed_since_reset = 0;
  std::vector<int> slot_committed_len;
  std::vector<int> slot_max_committed;
  float eff_embd_scale = 1.0f;
  bool has_selector = false;
  bool use_sparse_prop = false;
  int sparse_top_k = kDefaultSparseTopK;
  bool cuda_graph_disabled = false;
  bool ll16_fp32 = false;
  int common_sm_count = 80;
  uint32_t df_epoch = 0;
  size_t comm_data_slot_stride_u64 = 0;
  size_t comm_flag_slot_stride_u32 = kern::tp2::kTpTorqFlagsPerSlot;

  size_t comm_data_bytes() const noexcept {
    return static_cast<size_t>(kern::tp2::kTp2Slots) * comm_data_slot_stride_u64 * sizeof(uint64_t);
  }
  size_t comm_flag_bytes() const noexcept {
    return engine::tp_comm_flag_ring_bytes(comm_flag_slot_stride_u32);
  }

  double total_ms = 0.0;
  double last_prop_ms = 0.0;
  uint64_t calls = 0;

  RankState rk[engine::kMaxTpWorld];

  inline int peer_global_rank(int r, int peer_idx) const {
    return (peer_idx < r) ? peer_idx : (peer_idx + 1);
  }
  inline int slot_on_peer(int sender_r, int receiver_r) const {
    return (sender_r < receiver_r) ? sender_r : (sender_r - 1);
  }

  kern::tp2::TpPeerPtrs4 build_ll_peers(int r, int slot) const {
    kern::tp2::TpPeerPtrs4 pp;
    const int n_peers = world - 1;
    const size_t data_off = static_cast<size_t>(slot) * comm_data_slot_stride_u64;
    const size_t flag_off = static_cast<size_t>(slot) * comm_flag_slot_stride_u32;
    for (int p = 0; p < n_peers; ++p) {
      const int pr = peer_global_rank(r, p);
      const int my_on_pr = slot_on_peer(r, pr);
      pp.peer_data[p] = rk[pr].d_comm_data[my_on_pr] + data_off;
      pp.my_data[p] = rk[r].d_comm_data[p] + data_off;
      if (rk[r].d_comm_flag[p] != nullptr && rk[pr].d_comm_flag[my_on_pr] != nullptr) {
        pp.peer_flag[p] = rk[pr].d_comm_flag[my_on_pr] + flag_off;
        pp.my_flag[p] = rk[r].d_comm_flag[p] + flag_off;
      }
    }
    return pp;
  }

  TpTopKPeers4 build_topk_peers_r0() const {
    TpTopKPeers4 tp;
    const int n_peers = world - 1;
    for (int p = 0; p < n_peers; ++p) {
      tp.unary[p] = rk[0].d_peer_cand_unary[p];
      tp.ids[p] = rk[0].d_peer_cand_ids[p];
      tp.lse[p] = rk[0].d_peer_lse[p];
      tp.seq[p] = rk[0].d_peer_topk_seq[p];
    }
    return tp;
  }

  void validate_slot_id(int slot_id, const char* fn) const {
    if (slot_id < 0 || slot_id >= num_slots) {
      vx::fail("DFlashDrafter(TP={})::{}: invalid slot_id {} (valid [0, {}))", world, fn, slot_id, num_slots);
    }
  }

  Tp2Impl(const vx::gguf::ModelFiles& mf, engine::HybridDenseEngine& tgt, int max_ctx, int slots = 1)
      : spec(parse_dflash_spec(mf)),
        target(tgt),
        exec(tgt.tp2_executor()),
        world(tgt.tp_world()),
        transport(tgt.tp_transport()),
        max_context(max_ctx),
        num_slots(std::clamp(slots, 1, engine::kMaxBatchSlots)),
        slot_committed_len(static_cast<size_t>(std::clamp(slots, 1, engine::kMaxBatchSlots)), 0),
        slot_max_committed(static_cast<size_t>(std::clamp(slots, 1, engine::kMaxBatchSlots)), 0) {
    if (world != 2 && world != 4) {
      vx::fail("DFlash(TP): unsupported tp_world={} (expected 2 or 4)", world);
    }
    if (spec.n_embd != target.spec().n_embd) {
      vx::fail("DFlash(TP={}) n_embd ({}) != target n_embd ({})", world, spec.n_embd, target.spec().n_embd);
    }
    if (spec.head_dim > 256 || (spec.head_dim % 32) != 0) {
      vx::fail("DFlash(TP={}) head_dim {} unsupported (expected multiple of 32 <= 256)", world, spec.head_dim);
    }
    if (!exec) vx::fail("DFlash(TP={}): target engine missing DualRankExecutor", world);

    for (int r = 0; r < world; ++r) {
      rk[r].rank = r;
      rk[r].dev = target.tp_device(r);
    }

    eff_embd_scale = (spec.input_embedding_scale > 0.0f) ? spec.input_embedding_scale : 1.0f;
    if (const char* env_sc = std::getenv("AXD_DFLASH_EMBD_SCALE"); env_sc && env_sc[0] != '\0') {
      if (std::strcmp(env_sc, "target") == 0) eff_embd_scale = target.spec().embd_scale;
      else eff_embd_scale = std::strtof(env_sc, nullptr);
    }
    if (const char* cg = std::getenv("VXD_DISABLE_CUDA_GRAPH"); cg && *cg && std::atoi(cg) != 0) {
      cuda_graph_disabled = true;
    }
    if (const char* fp = std::getenv("VXD_DFLASH_LL16_FP32"); fp && *fp && std::atoi(fp) != 0) {
      ll16_fp32 = true;
    }

    const int n_vocab = target.spec().n_vocab;
    if (mf.tensor("selector_hidden.weight") != nullptr) {
      if (spec.selector_rank <= 0) spec.selector_rank = static_cast<int>(mf.tensor("selector_hidden.weight")->shape[1]);
      if (spec.selector_top_k <= 0) spec.selector_top_k = 16;
      if (spec.selector_rank > 512) vx::fail("DFlash-2 selector_rank={} > 512 unsupported", spec.selector_rank);
      if (spec.selector_top_k > kMaxSelTopK) {
        vx::fail("DFlash-2 selector_top_k={} > {} unsupported", spec.selector_top_k, kMaxSelTopK);
      }
      has_selector = true;
      spec.is_dflash2 = true;
    }
    use_sparse_prop = has_selector || dflash_v1_sparse_enabled();
    sparse_top_k = has_selector ? spec.selector_top_k : kDefaultSparseTopK;
    for (int l = 0; l < spec.n_layer; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      if (mf.tensor(p + "attn_conv_base.weight") != nullptr || mf.tensor(p + "ffn_conv_base.weight") != nullptr) {
        if (spec.conv_kernel_size <= 0) spec.conv_kernel_size = 2;
        if (spec.conv_group_size <= 0) spec.conv_group_size = 16;
      }
    }

    const size_t max_ll_elems = static_cast<size_t>(engine::kMaxSpecWindow) * static_cast<size_t>(spec.n_embd);
    const size_t ll16_u64 = (ll16_fp32 ? ((max_ll_elems + 2ull) / 3ull) : ((max_ll_elems + 5ull) / 6ull)) * 2ull;
    const size_t torq_u64 = ll16_fp32 ? ((max_ll_elems + 1ull) / 2ull) : ((max_ll_elems + 3ull) / 4ull);
    const size_t ll8_u64 = ll16_fp32 ? max_ll_elems : ((max_ll_elems + 1ull) / 2ull);
    comm_data_slot_stride_u64 = (std::max({ll16_u64, ll8_u64, torq_u64}) + 31ull) & ~size_t(15);

    std::vector<float> h_mask_embd(static_cast<size_t>(spec.n_embd));
    target.dequant_token_embedding(spec.mask_token_id, h_mask_embd.data(), eff_embd_scale);

    // Compute exact 128-block-aligned sharding splits for `w_fc` and `FFN` across `world` ranks
    const auto* fc_ti = mf.tensor("fc.weight");
    if (!fc_ti) vx::fail("DFlash(TP={}) GGUF missing 'fc.weight'", world);
    const int fc_unit = df_is_trellis128(fc_ti->type) ? 128 : 32;
    const int fc_tot_blks = spec.concat_tap_dim() / fc_unit;
    const int n_peers = world - 1;

    exec->run_all([&](int r) {
      auto& rs = rk[r];
      AXD_DF_CK(cudaDeviceGetAttribute(&rs.sm_count, cudaDevAttrMultiProcessorCount, rs.dev));
      if (rs.sm_count <= 0) rs.sm_count = 80;
      AXD_DF_CK(cudaStreamCreateWithFlags(&rs.stream, cudaStreamNonBlocking));
      AXD_DF_CK(cudaEventCreateWithFlags(&rs.ev_row_idx_done, cudaEventDisableTiming));
      for (int p = 0; p < n_peers; ++p) {
        AXD_DF_CK(cudaEventCreateWithFlags(&rs.ev_bulk_push[p], cudaEventDisableTiming));
      }
      AXD_DF_CK(cudaEventCreateWithFlags(&rs.ev_bulk_rx_free, cudaEventDisableTiming));
      rs.use_wmma_fp16 = kern::gpu::device_prefers_wmma_fp16();

      const int fc_b0 = (r * fc_tot_blks) / world;
      const int fc_b1 = ((r + 1) * fc_tot_blks) / world;
      rs.fc_col_off = fc_b0 * fc_unit;
      rs.fc_cols_local = (fc_b1 - fc_b0) * fc_unit;
      rs.n_head_local = spec.n_head / world;
      rs.n_head_kv_local = spec.n_head_kv / world;
      rs.q_local = rs.n_head_local * spec.head_dim;
      rs.kv_local = rs.n_head_kv_local * spec.head_dim;

      rs.w_fc = df_upload_2d_cols_slice(mf, "fc.weight", spec.n_embd,
                                        rs.fc_col_off, rs.fc_cols_local, spec.concat_tap_dim());
      rs.d_hidden_norm = df_upload_f32_tensor(mf, "hidden_norm.weight", spec.n_embd);
      rs.d_output_norm = df_upload_f32_tensor(mf, "output_norm.weight", spec.n_embd);

      if (has_selector && r == 0) {
        rs.w_sel_hidden = df_upload_2d_tensor(mf, "selector_hidden.weight", spec.selector_rank, spec.n_embd);
        rs.w_sel_pred = df_upload_2d_tensor(mf, "selector_predecessor.weight", n_vocab, spec.selector_rank,
                                            /*allow_fitq_sp=*/false, /*allow_split_q8_256=*/true);
        rs.w_sel_succ = df_upload_2d_tensor(mf, "selector_successor.weight", n_vocab, spec.selector_rank,
                                            /*allow_fitq_sp=*/false, /*allow_split_q8_256=*/true);
      }

      rs.layers.resize(static_cast<size_t>(spec.n_layer));
      bool any_conv = false;
      for (int l = 0; l < spec.n_layer; ++l) {
        auto& lg = rs.layers[static_cast<size_t>(l)];
        const std::string p = "blk." + std::to_string(l) + ".";
        lg.is_sliding = spec.layer_is_sliding[static_cast<size_t>(l)] && (spec.sliding_window > 0);
        lg.is_causal = spec.layer_is_causal[static_cast<size_t>(l)];
        lg.swa_ring_cap = lg.is_sliding ? (spec.sliding_window + engine::kPrefillChunkSize) : 0;
        lg.kv_cap_tokens = lg.is_sliding ? (lg.swa_ring_cap + engine::kMaxSpecWindow + 8)
                                         : (max_context + engine::kMaxSpecWindow + 8);
        lg.n_head_local = rs.n_head_local;
        lg.n_head_kv_local = rs.n_head_kv_local;
        lg.q_local = rs.q_local;
        lg.kv_local = rs.kv_local;
        const int q_off = r * lg.q_local;
        const int kv_off = r * lg.kv_local;

        lg.d_attn_norm = df_upload_f32_tensor(mf, p + "attn_norm.weight", spec.n_embd);
        lg.d_ffn_norm = df_upload_f32_tensor(mf, p + "ffn_norm.weight", spec.n_embd);
        lg.d_q_norm = df_upload_f32_tensor(mf, p + "attn_q_norm.weight", spec.head_dim);
        lg.d_k_norm = df_upload_f32_tensor(mf, p + "attn_k_norm.weight", spec.head_dim);

        lg.wq = df_upload_2d_rows_slice(mf, p + "attn_q.weight", q_off, lg.q_local, spec.q_dim(), spec.n_embd);
        if (!df_try_upload_concat2_slice_fitq_sp(mf,
                                                 p + "attn_k.weight", kv_off, lg.kv_local, spec.kv_dim(),
                                                 p + "attn_v.weight", kv_off, lg.kv_local, spec.kv_dim(),
                                                 spec.n_embd, lg.wkv)) {
          lg.wk = df_upload_2d_rows_slice(mf, p + "attn_k.weight", kv_off, lg.kv_local, spec.kv_dim(), spec.n_embd);
          lg.wv = df_upload_2d_rows_slice(mf, p + "attn_v.weight", kv_off, lg.kv_local, spec.kv_dim(), spec.n_embd);
        }
        lg.wo = df_upload_2d_cols_slice(mf, p + "attn_output.weight", spec.n_embd, q_off, lg.q_local, spec.q_dim());

        const auto* dn_ti = mf.tensor(p + "ffn_down.weight");
        if (!dn_ti) vx::fail("DFlash(TP={}) missing '{}ffn_down.weight'", world, p);
        const int ffn_unit = df_is_trellis128(dn_ti->type) ? 128 : 32;
        const int tot_fb = spec.n_ff / ffn_unit;
        const int fb0 = (r * tot_fb) / world;
        const int fb1 = ((r + 1) * tot_fb) / world;
        const int ff_off = fb0 * ffn_unit;
        lg.ff_local = (fb1 - fb0) * ffn_unit;
        rs.ff_local = std::max(rs.ff_local, lg.ff_local);

        if (!df_try_upload_concat2_slice_fitq_sp(mf,
                                                 p + "ffn_gate.weight", ff_off, lg.ff_local, spec.n_ff,
                                                 p + "ffn_up.weight", ff_off, lg.ff_local, spec.n_ff,
                                                 spec.n_embd, lg.w_gate_up)) {
          lg.ffn_gate = df_upload_2d_rows_slice(mf, p + "ffn_gate.weight", ff_off, lg.ff_local, spec.n_ff, spec.n_embd);
          lg.ffn_up = df_upload_2d_rows_slice(mf, p + "ffn_up.weight", ff_off, lg.ff_local, spec.n_ff, spec.n_embd);
        }
        lg.ffn_down = df_upload_2d_cols_slice(mf, p + "ffn_down.weight", spec.n_embd, ff_off, lg.ff_local, spec.n_ff);

        if (mf.tensor(p + "attn_conv_base.weight") != nullptr) {
          const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
          lg.d_attn_conv_base = df_upload_f32_tensor(mf, p + "attn_conv_base.weight", base_elems);
          lg.w_attn_conv_proj = df_upload_2d_tensor(mf, p + "attn_conv_proj.weight", spec.conv_proj_dim(), spec.n_embd);
          lg.has_attn_conv = true;
          any_conv = true;
        }
        if (mf.tensor(p + "ffn_conv_base.weight") != nullptr) {
          const int base_elems = 2 * spec.conv_kernel_size * spec.n_embd;
          lg.d_ffn_conv_base = df_upload_f32_tensor(mf, p + "ffn_conv_base.weight", base_elems);
          lg.w_ffn_conv_proj = df_upload_2d_tensor(mf, p + "ffn_conv_proj.weight", spec.conv_proj_dim(), spec.n_embd);
          lg.has_ffn_conv = true;
          any_conv = true;
        }

        const size_t kv_bytes =
            static_cast<size_t>(num_slots) * static_cast<size_t>(lg.kv_cap_tokens) * lg.kv_local * sizeof(__half);
        AXD_DF_CK(cudaMalloc(&lg.d_k_cache, kv_bytes));
        AXD_DF_CK(cudaMalloc(&lg.d_v_cache, kv_bytes));
        AXD_DF_CK(cudaMemset(lg.d_k_cache, 0, kv_bytes));
        AXD_DF_CK(cudaMemset(lg.d_v_cache, 0, kv_bytes));
      }

      const size_t ic = static_cast<size_t>(kIngestChunk);
      const size_t mw = static_cast<size_t>(engine::kMaxSpecWindow);
      AXD_DF_CK(cudaMallocHost(&rs.h_root_embd_pin, mw * static_cast<size_t>(spec.n_embd) * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_mask_embd, static_cast<size_t>(spec.n_embd) * sizeof(float)));
      AXD_DF_CK(cudaMemcpy(rs.d_mask_embd, h_mask_embd.data(),
                           static_cast<size_t>(spec.n_embd) * sizeof(float), cudaMemcpyHostToDevice));
      AXD_DF_CK(cudaMalloc(&rs.d_root_embds_batch, mw * static_cast<size_t>(spec.n_embd) * sizeof(float)));

      const auto head_sh = target.shared_output_head_shard(r);
      const int local_vocab = std::max(1, head_sh.local_rows);

      AXD_DF_CK(cudaMalloc(&rs.d_tap_f32, ic * rs.fc_cols_local * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_fc_out, ic * spec.n_embd * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_ctx_feat, ic * spec.n_embd * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_x, mw * spec.n_embd * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_x_norm, mw * spec.n_embd * sizeof(float)));
      if (any_conv) {
        AXD_DF_CK(cudaMalloc(&rs.d_conv_tmp, mw * spec.n_embd * sizeof(float)));
        AXD_DF_CK(cudaMalloc(&rs.d_conv_dyn, mw * spec.conv_proj_dim() * sizeof(float)));
      }
      AXD_DF_CK(cudaMalloc(&rs.d_q, mw * rs.q_local * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_k_raw, ic * rs.kv_local * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_v_raw, ic * rs.kv_local * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_attn_out, mw * rs.q_local * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_proj_tmp, mw * spec.n_embd * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_gate_buf, mw * rs.ff_local * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_up_buf, mw * rs.ff_local * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_logits, mw * local_vocab * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_argmax, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_argmax_val, mw * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_argmax_pval, mw * kern::gpu::kFastArgmaxChunks * sizeof(float)));
      AXD_DF_CK(cudaMalloc(&rs.d_argmax_pidx, mw * kern::gpu::kFastArgmaxChunks * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_row_idx, ic * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_positions, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_slots_swa, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_bidir_mask, mw * sizeof(uint32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_step_meta, sizeof(DFlashStepMeta)));
      AXD_DF_CK(cudaMalloc(&rs.d_ingest_epoch, sizeof(uint32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_step_meta_pin, sizeof(DFlashStepMeta)));
      AXD_DF_CK(cudaMallocHost(&rs.h_ingest_epoch_pin, sizeof(uint32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_pos_pin, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_swa_slots_pin, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_bidir_pin, mw * sizeof(uint32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_row_idx_pin, ic * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_batch_slot_ids, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_batch_prefix_lens, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_batch_block_starts, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_batch_row_root_idx, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_batch_draft_src_rows, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_ingest_slots, ic * sizeof(int32_t)));
      AXD_DF_CK(cudaMalloc(&rs.d_ingest_pos, ic * sizeof(int32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_batch_slot_ids_pin, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_batch_prefix_lens_pin, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_batch_block_starts_pin, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_batch_row_root_idx_pin, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_batch_draft_src_rows_pin, mw * sizeof(int32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_ingest_slots_pin, ic * sizeof(int32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_ingest_pos_pin, ic * sizeof(int32_t)));
      if (r == 0) {
        AXD_DF_CK(cudaMalloc(&rs.d_batch_sel, mw * sizeof(DFlashBatchSelItem)));
        AXD_DF_CK(cudaMallocHost(&rs.h_batch_sel_pin, mw * sizeof(DFlashBatchSelItem)));
        AXD_DF_CK(cudaMallocHost(&rs.h_batch_draft_pin, mw * sizeof(int32_t)));
      }

      const size_t data_bytes = comm_data_bytes();
      const size_t flag_bytes = comm_flag_bytes();
      for (int p = 0; p < n_peers; ++p) {
        AXD_DF_CK(cudaMalloc(&rs.d_comm_data[p], data_bytes));
        AXD_DF_CK(cudaMemset(rs.d_comm_data[p], 0, data_bytes));
        AXD_DF_CK(cudaMalloc(&rs.d_comm_flag[p], flag_bytes));
        AXD_DF_CK(cudaMemset(rs.d_comm_flag[p], 0, flag_bytes));
        AXD_DF_CK(cudaMalloc(&rs.d_bulk_peer_rx[p], ic * spec.n_embd * sizeof(float)));
      }
      AXD_DF_CK(cudaMalloc(&rs.d_timeout_flag, sizeof(uint32_t)));
      AXD_DF_CK(cudaMemset(rs.d_timeout_flag, 0, sizeof(uint32_t)));
      AXD_DF_CK(cudaMallocHost(&rs.h_timeout_pin, sizeof(uint32_t)));
      *rs.h_timeout_pin = 0u;

      const size_t s1_elems = mw * kTopKChunks * kMaxSelTopK;
      const size_t ck_elems = mw * kMaxSelTopK;
      if (use_sparse_prop) {
        AXD_DF_CK(cudaMalloc(&rs.d_topk_s1_val, s1_elems * sizeof(float)));
        AXD_DF_CK(cudaMalloc(&rs.d_topk_s1_idx, s1_elems * sizeof(int32_t)));
        AXD_DF_CK(cudaMalloc(&rs.d_topk_s1_lse, mw * kTopKChunks * sizeof(float)));
        AXD_DF_CK(cudaMalloc(&rs.d_cand_unary, ck_elems * sizeof(float)));
        AXD_DF_CK(cudaMalloc(&rs.d_cand_ids, ck_elems * sizeof(int32_t)));
        AXD_DF_CK(cudaMalloc(&rs.d_shard_lse, mw * sizeof(float)));
      }
      if (r == 0) {
        for (int p = 0; p < n_peers; ++p) {
          AXD_DF_CK(cudaMalloc(&rs.d_peer_cand_unary[p], ck_elems * sizeof(float)));
          AXD_DF_CK(cudaMalloc(&rs.d_peer_cand_ids[p], ck_elems * sizeof(int32_t)));
          AXD_DF_CK(cudaMalloc(&rs.d_peer_lse[p], mw * sizeof(float)));
          AXD_DF_CK(cudaMalloc(&rs.d_peer_topk_seq[p], sizeof(uint32_t)));
          AXD_DF_CK(cudaMemset(rs.d_peer_topk_seq[p], 0, sizeof(uint32_t)));
        }
        if (use_sparse_prop) {
          AXD_DF_CK(cudaMalloc(&rs.d_row_mass, mw * sizeof(float)));
          AXD_DF_CK(cudaMalloc(&rs.d_cand_probs, ck_elems * sizeof(float)));
          if (has_selector) {
            AXD_DF_CK(cudaMalloc(&rs.d_sel_hidden, mw * spec.selector_rank * sizeof(float)));
          }
          AXD_DF_CK(cudaMalloc(&rs.d_proposal, sizeof(DFlashProposal)));
          AXD_DF_CK(cudaMallocHost(&rs.h_proposal_pin, sizeof(DFlashProposal)));
        }
      }
      if (!has_selector) {
        AXD_DF_CK(cudaMallocHost(&rs.h_logits_pin, mw * local_vocab * sizeof(float)));
      }

      const int max_k = std::max({rs.fc_cols_local, spec.n_embd, rs.q_local, rs.ff_local});
      const int max_nb128 = (max_k + 127) / 128;
      if (!rs.use_wmma_fp16) {
        AXD_DF_CK(cudaMalloc(&rs.d_xq, ic * max_nb128 * sizeof(kern::gpu::FitqAct128)));
      } else {
        AXD_DF_CK(cudaMalloc(&rs.d_x_rot_f16, ic * max_nb128 * 128 * sizeof(__half)));
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
          const size_t want_b = 256ull * static_cast<size_t>(max_k) * sizeof(__half);
          if (free_b > want_b + (64ull << 20)) {
            if (cudaMalloc(&rs.d_w_unpack_scratch, want_b) == cudaSuccess) {
              rs.unpack_scratch_bytes = want_b;
            } else {
              (void)cudaGetLastError();
            }
          }
        }
      }
    });
    common_sm_count = rk[0].sm_count;
    for (int r = 1; r < world; ++r) common_sm_count = std::min(common_sm_count, rk[r].sm_count);
    common_sm_count = std::max(1, common_sm_count);
  }

  ~Tp2Impl() {
    // Clean up all devices directly without touching `target`'s `DualRankExecutor`, so destruction
    // stays 100% safe regardless of member/local teardown order between `DFlashDrafter` and `HybridDenseEngine`.
    for (int r = 0; r < world; ++r) {
      auto& rs = rk[r];
      (void)cudaSetDevice(rs.dev);
      if (rs.stream) (void)cudaStreamSynchronize(rs.stream);
      for (auto& g : rs.propose_graphs) {
        if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      }
      rs.propose_graphs.clear();
      for (auto& g : rs.batch_propose_graphs) {
        if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      }
      rs.batch_propose_graphs.clear();
      auto cf = [](void* p) { if (p) (void)cudaFree(p); };
      auto chf = [](void* p) { if (p) (void)cudaFreeHost(p); };
      for (auto& lg : rs.layers) {
        cf(lg.d_attn_norm); cf(lg.d_ffn_norm); cf(lg.d_q_norm); cf(lg.d_k_norm);
        cf(lg.wq.d_ptr); cf(lg.wkv.d_ptr); cf(lg.wk.d_ptr); cf(lg.wv.d_ptr); cf(lg.wo.d_ptr);
        cf(lg.w_gate_up.d_ptr); cf(lg.ffn_gate.d_ptr); cf(lg.ffn_up.d_ptr); cf(lg.ffn_down.d_ptr);
        cf(lg.d_attn_conv_base); cf(lg.w_attn_conv_proj.d_ptr);
        cf(lg.d_ffn_conv_base); cf(lg.w_ffn_conv_proj.d_ptr);
        cf(lg.d_k_cache); cf(lg.d_v_cache);
      }
      cf(rs.w_fc.d_ptr); cf(rs.d_hidden_norm); cf(rs.d_output_norm);
      cf(rs.w_sel_hidden.d_ptr); cf(rs.w_sel_pred.d_ptr); cf(rs.w_sel_succ.d_ptr);
      cf(rs.d_mask_embd);
      cf(rs.d_tap_f32); cf(rs.d_fc_out); cf(rs.d_ctx_feat); cf(rs.d_x); cf(rs.d_x_norm);
      cf(rs.d_conv_tmp); cf(rs.d_conv_dyn);
      cf(rs.d_q); cf(rs.d_k_raw); cf(rs.d_v_raw); cf(rs.d_attn_out); cf(rs.d_proj_tmp);
      cf(rs.d_gate_buf); cf(rs.d_up_buf); cf(rs.d_logits); cf(rs.d_argmax);
      cf(rs.d_argmax_val); cf(rs.d_argmax_pval); cf(rs.d_argmax_pidx);
      cf(rs.d_row_idx); cf(rs.d_positions); cf(rs.d_slots_swa); cf(rs.d_bidir_mask);
      cf(rs.d_step_meta); cf(rs.d_ingest_epoch);
      for (int p = 0; p < kern::tp2::kMaxTpPeers; ++p) {
        cf(rs.d_comm_data[p]);
        cf(rs.d_comm_flag[p]);
        cf(rs.d_bulk_peer_rx[p]);
        cf(rs.d_peer_cand_unary[p]);
        cf(rs.d_peer_cand_ids[p]);
        cf(rs.d_peer_lse[p]);
        cf(rs.d_peer_topk_seq[p]);
      }
      cf(rs.d_timeout_flag);
      cf(rs.d_topk_s1_val); cf(rs.d_topk_s1_idx); cf(rs.d_topk_s1_lse);
      cf(rs.d_cand_unary); cf(rs.d_cand_ids); cf(rs.d_shard_lse);
      cf(rs.d_row_mass); cf(rs.d_cand_probs); cf(rs.d_sel_hidden); cf(rs.d_proposal);
      cf(rs.d_xq); cf(rs.d_x_rot_f16); cf(rs.d_w_unpack_scratch);
      cf(rs.d_root_embds_batch);
      cf(rs.d_batch_slot_ids); cf(rs.d_batch_prefix_lens); cf(rs.d_batch_block_starts);
      cf(rs.d_batch_row_root_idx); cf(rs.d_batch_draft_src_rows);
      cf(rs.d_ingest_slots); cf(rs.d_ingest_pos); cf(rs.d_batch_sel);
      chf(rs.h_root_embd_pin); chf(rs.h_proposal_pin); chf(rs.h_step_meta_pin); chf(rs.h_ingest_epoch_pin);
      chf(rs.h_pos_pin); chf(rs.h_swa_slots_pin); chf(rs.h_bidir_pin); chf(rs.h_row_idx_pin); chf(rs.h_logits_pin); chf(rs.h_timeout_pin);
      chf(rs.h_batch_slot_ids_pin); chf(rs.h_batch_prefix_lens_pin); chf(rs.h_batch_block_starts_pin);
      chf(rs.h_batch_row_root_idx_pin); chf(rs.h_batch_draft_src_rows_pin);
      chf(rs.h_ingest_slots_pin); chf(rs.h_ingest_pos_pin); chf(rs.h_batch_sel_pin); chf(rs.h_batch_draft_pin);
      if (rs.ev_row_idx_done) (void)cudaEventDestroy(rs.ev_row_idx_done);
      for (int p = 0; p < kern::tp2::kMaxTpPeers; ++p) {
        if (rs.ev_bulk_push[p]) (void)cudaEventDestroy(rs.ev_bulk_push[p]);
      }
      if (rs.ev_bulk_rx_free) (void)cudaEventDestroy(rs.ev_bulk_rx_free);
      if (rs.stream) (void)cudaStreamDestroy(rs.stream);
    }
    (void)cudaSetDevice(rk[0].dev);
  }

  uint32_t next_epoch() {
    ++df_epoch;
    if ((df_epoch & 0x3FFFFFu) == 0u) df_epoch = 1u;
    return df_epoch;
  }

  void quant_act(int r, const float* d_in, int ncols, int M, bool vtq_r64 = false) {
    auto& rs = rk[r];
    kern::gpu::launch_quantize_fitq_act(rs.stream, d_in, ncols, M, ncols,
                                        rs.use_wmma_fp16 ? nullptr : rs.d_xq,
                                        nullptr, nullptr,
                                        rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                                        vtq_r64);
  }

  void rmsnorm_and_quant(int r, const float* d_in, const float* d_norm_w, int D, int M, float* d_out,
                         bool need_fitq_act, bool vtq_r64 = false) {
    auto& rs = rk[r];
    if (need_fitq_act && (D % 128 == 0)) {
      kern::gpu::launch_rmsnorm_and_fitq_act(rs.stream, d_in, D, d_norm_w, D, M, spec.rms_eps,
                                             /*add_unit_offset=*/false, d_out, D, nullptr, 0,
                                             rs.use_wmma_fp16 ? nullptr : rs.d_xq,
                                             nullptr, nullptr,
                                             rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                                             vtq_r64);
    } else {
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rs.stream>>>(
          d_in, D, d_norm_w, D, spec.rms_eps, /*add_unit_offset=*/false, d_out, D);
      if (need_fitq_act) quant_act(r, d_out, D, M, vtq_r64);
    }
  }

  void linear_prequant(int r, const DeviceWeight2D& w, const float* d_in, int M, float* d_out) {
    auto& rs = rk[r];
    kern::gpu::launch_dense_linear_cuda(rs.stream, w.type, w.d_ptr, w.row_bytes, w.nrows, w.ncols,
                                        d_in, w.ncols,
                                        rs.use_wmma_fp16 ? nullptr : rs.d_xq,
                                        nullptr, nullptr, M, d_out, w.nrows,
                                        /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                        rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr, /*force_wmma_fp16=*/false,
                                        rs.d_w_unpack_scratch, rs.unpack_scratch_bytes, w.fitq_sp);
  }

  void linear_prequant_2seg(int r, const DeviceWeight2D& w, const float* d_in, int M,
                            float* d_out0, int rows0,
                            float* d_out1, int rows1) {
    auto& rs = rk[r];
    kern::gpu::OutSeg4 segs;
    segs.y[0] = d_out0; segs.end_row[0] = rows0;         segs.ldy[0] = rows0;
    segs.y[1] = d_out1; segs.end_row[1] = rows0 + rows1; segs.ldy[1] = rows1;
    segs.nseg = 2;
    kern::gpu::launch_dense_linear_segs_cuda(rs.stream, w.type, w.d_ptr, w.row_bytes, w.nrows, w.ncols,
                                             d_in, w.ncols,
                                             rs.use_wmma_fp16 ? nullptr : rs.d_xq,
                                             nullptr, nullptr, M, segs,
                                             /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                             rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr, /*force_wmma_fp16=*/false,
                                             rs.d_w_unpack_scratch, rs.unpack_scratch_bytes, w.fitq_sp);
  }

  void linear_proj(int r, const DeviceWeight2D& w, const float* d_in, int M, float* d_out) {
    if (df_is_trellis128(w.type)) {
      quant_act(r, d_in, w.ncols, M, df_is_vtq(w.type));
    }
    linear_prequant(r, w, d_in, M, d_out);
  }

  void allreduce_ll16(int r, float* d_buf, float* d_res_x_opt, int M, const uint32_t* d_epoch_ptr, int sync_id) {
    auto& rs = rk[r];
    const int total = M * spec.n_embd;
    const int slot = sync_id & (kern::tp2::kTp2Slots - 1);
    const auto peers = build_ll_peers(r, slot);
    const bool use_f16 = !ll16_fp32;
    if (transport == engine::TpCommTransport::NvLinkTorq) {
      if (kern::tp2::tp_env_flag("VXD_TP_NVLINK_CTA_TORQ")) {
        kern::tp2::launch_tpn_cta_torq_allreduce(
            rs.stream, use_f16, /*is_host=*/false, world, r,
            d_buf, d_res_x_opt, total, nullptr, nullptr, peers,
            d_epoch_ptr, sync_id, common_sm_count, rs.d_timeout_flag, /*is_nvlink=*/true);
      } else if (kern::tp2::tp_env_flag("VXD_TP_NVLINK_THREAD_TORQ")) {
        kern::tp2::launch_tpn_torq_allreduce(
            rs.stream, use_f16, world, r,
            d_buf, d_res_x_opt, total, peers,
            d_epoch_ptr, sync_id, common_sm_count, rs.d_timeout_flag);
      } else {
        kern::tp2::launch_tpn_ll16_allreduce(
            rs.stream, use_f16, world, r,
            d_buf, d_res_x_opt, total, peers,
            d_epoch_ptr, sync_id, common_sm_count, rs.d_timeout_flag);
      }
    } else if (!kern::tp2::tp_env_flag("VXD_TP_PCIE_LL8")) {
      const char* rsag_env = std::getenv("VXD_TP4_RSAG");
      const bool allow_rsag = (!rsag_env || rsag_env[0] == '\0' || rsag_env[0] == '1');
      if (world == 4 && allow_rsag && total >= 4096) {
        kern::tp2::launch_tp4_rsag_cta_torq_allreduce(
            rs.stream, use_f16, r, d_buf, d_res_x_opt, total, peers,
            d_epoch_ptr, sync_id, common_sm_count, rs.d_timeout_flag);
      } else {
        kern::tp2::launch_tpn_cta_torq_allreduce(
            rs.stream, use_f16, /*is_host=*/false, world, r,
            d_buf, d_res_x_opt, total, nullptr, nullptr, peers,
            d_epoch_ptr, sync_id, common_sm_count, rs.d_timeout_flag, /*is_nvlink=*/false);
      }
    } else {
      kern::tp2::launch_tpn_ll8_allreduce(
          rs.stream, use_f16, /*is_host=*/false, world, r,
          d_buf, d_res_x_opt, total, nullptr, peers,
          d_epoch_ptr, sync_id, common_sm_count, rs.d_timeout_flag);
    }
  }

  void clear_propose_graphs() {
    for (int r = 0; r < world; ++r) {
      (void)cudaSetDevice(rk[r].dev);
      for (auto& g : rk[r].propose_graphs) {
        if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      }
      rk[r].propose_graphs.clear();
      for (auto& g : rk[r].batch_propose_graphs) {
        if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      }
      rk[r].batch_propose_graphs.clear();
    }
    (void)cudaSetDevice(rk[0].dev);
  }

  void check_and_handle_timeout(const char* caller) {
    bool any_timeout = false;
    std::string flags_str;
    for (int r = 0; r < world; ++r) {
      const uint32_t tr = rk[r].h_timeout_pin ? *rk[r].h_timeout_pin : 0u;
      if (tr != 0u) any_timeout = true;
      if (r > 0) flags_str += ", ";
      flags_str += "r" + std::to_string(r) + "=" + std::to_string(tr);
    }
    if (!any_timeout) return;
    const int n_peers = world - 1;
    std::array<cudaError_t, engine::kMaxTpWorld> rank_err = {};
    rank_err.fill(cudaSuccess);
    auto record_err = [](cudaError_t& slot, cudaError_t e) {
      if (e != cudaSuccess && slot == cudaSuccess) slot = e;
    };
    exec->run_all([&](int r) {
      if (rk[r].stream) record_err(rank_err[r], cudaStreamSynchronize(rk[r].stream));
    });
    clear_propose_graphs();
    exec->run_all([&](int r) {
      auto& rs = rk[r];
      for (int p = 0; p < n_peers; ++p) {
        if (rs.d_comm_data[p]) {
          record_err(rank_err[r], cudaMemsetAsync(rs.d_comm_data[p], 0, comm_data_bytes(), rs.stream));
        }
        if (rs.d_comm_flag[p]) {
          record_err(rank_err[r], cudaMemsetAsync(rs.d_comm_flag[p], 0, comm_flag_bytes(), rs.stream));
        }
        if (rs.d_peer_topk_seq[p]) {
          record_err(rank_err[r], cudaMemsetAsync(rs.d_peer_topk_seq[p], 0, sizeof(uint32_t), rs.stream));
        }
      }
      if (rs.d_timeout_flag) {
        record_err(rank_err[r], cudaMemsetAsync(rs.d_timeout_flag, 0, sizeof(uint32_t), rs.stream));
      }
      if (rs.stream) record_err(rank_err[r], cudaStreamSynchronize(rs.stream));
      if (rs.h_timeout_pin) *rs.h_timeout_pin = 0u;
      rs.row_idx_event_pending = false;
    });
    std::string cleanup_err;
    for (int r = 0; r < world; ++r) {
      if (rank_err[r] != cudaSuccess) {
        if (!cleanup_err.empty()) cleanup_err += ", ";
        cleanup_err += "r" + std::to_string(r) + "=" + cudaGetErrorString(rank_err[r]);
      }
    }
    committed_len = 0;
    max_committed_since_reset = 0;
    if (!cleanup_err.empty()) {
      vx::fail("DFlashDrafter(TP={})::{}: peer wait timed out ({}); recovery CUDA error(s): {}",
               world, caller, flags_str, cleanup_err);
    }
    vx::fail("DFlashDrafter(TP={})::{}: peer wait timed out ({}); inboxes, graphs, and drafter KV reset",
             world, caller, flags_str);
  }

  void sync_stream_and_check_timeout(const char* caller) {
    exec->run_all([&](int r) {
      auto& rs = rk[r];
      if (rs.d_timeout_flag && rs.h_timeout_pin) {
        AXD_DF_CK(cudaMemcpyAsync(rs.h_timeout_pin, rs.d_timeout_flag, sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, rs.stream));
      }
      AXD_DF_CK(cudaStreamSynchronize(rs.stream));
      rs.row_idx_event_pending = false;
    });
    check_and_handle_timeout(caller);
  }

  void resolve_rank_taps(const uint16_t* d_taps_bf16_rank0, const uint16_t* out_taps[engine::kMaxTpWorld]) const {
    const uint16_t* base0 = target.tap_buffer_bf16_rank(0);
    if (!base0) vx::fail("DFlash(TP={}): target engine missing rank-0 tap buffer", world);
    const ptrdiff_t elem_off = (d_taps_bf16_rank0 >= base0) ? (d_taps_bf16_rank0 - base0) : 0;
    out_taps[0] = d_taps_bf16_rank0;
    for (int r = 1; r < world; ++r) {
      const uint16_t* baser = target.tap_buffer_bf16_rank(r);
      if (!baser) vx::fail("DFlash(TP={}): target engine missing rank-{} tap buffer", world, r);
      out_taps[r] = baser + elem_off;
    }
  }

  void ingest_chunk_rank(int r, const uint16_t* d_taps_bf16_r,
                         const int32_t* h_indices_or_null,
                         int row_offset, int start_pos, int chunk,
                         uint32_t ep,
                         int slot_id = 0,
                         const int32_t* h_slots_opt = nullptr,
                         const int32_t* h_pos_opt = nullptr) {
    auto& rs = rk[r];
    const int n_peers = world - 1;
    const int concat_d = spec.concat_tap_dim();
    const bool use_ll16 = (chunk <= engine::kMaxSpecWindow);
    if (h_indices_or_null || h_slots_opt || use_ll16) {
      if (rs.row_idx_event_pending) {
        AXD_DF_CK(cudaEventSynchronize(rs.ev_row_idx_done));
        rs.row_idx_event_pending = false;
      }
      if (h_indices_or_null) {
        std::memcpy(rs.h_row_idx_pin, h_indices_or_null, static_cast<size_t>(chunk) * sizeof(int32_t));
        AXD_DF_CK(cudaMemcpyAsync(rs.d_row_idx, rs.h_row_idx_pin,
                                  static_cast<size_t>(chunk) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, rs.stream));
      }
      if (h_slots_opt && h_pos_opt) {
        std::memcpy(rs.h_ingest_slots_pin, h_slots_opt, static_cast<size_t>(chunk) * sizeof(int32_t));
        std::memcpy(rs.h_ingest_pos_pin, h_pos_opt, static_cast<size_t>(chunk) * sizeof(int32_t));
        AXD_DF_CK(cudaMemcpyAsync(rs.d_ingest_slots, rs.h_ingest_slots_pin,
                                  static_cast<size_t>(chunk) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, rs.stream));
        AXD_DF_CK(cudaMemcpyAsync(rs.d_ingest_pos, rs.h_ingest_pos_pin,
                                  static_cast<size_t>(chunk) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, rs.stream));
      }
      if (use_ll16) {
        *rs.h_ingest_epoch_pin = ep;
        AXD_DF_CK(cudaMemcpyAsync(rs.d_ingest_epoch, rs.h_ingest_epoch_pin,
                                  sizeof(uint32_t), cudaMemcpyHostToDevice, rs.stream));
      }
      AXD_DF_CK(cudaEventRecord(rs.ev_row_idx_done, rs.stream));
      rs.row_idx_event_pending = true;
    }

    const int tot = chunk * rs.fc_cols_local;
    k_unpack_bf16_taps_slice<<<(tot + 255) / 256, 256, 0, rs.stream>>>(
        d_taps_bf16_r, h_indices_or_null ? rs.d_row_idx : nullptr,
        row_offset, chunk, concat_d, rs.fc_col_off, rs.fc_cols_local, rs.d_tap_f32);

    linear_proj(r, rs.w_fc, rs.d_tap_f32, chunk, rs.d_fc_out);

    if (use_ll16) {
      allreduce_ll16(r, rs.d_fc_out, nullptr, chunk, rs.d_ingest_epoch, /*sync_id=*/0);
    } else {
      const size_t bytes = static_cast<size_t>(chunk) * static_cast<size_t>(spec.n_embd) * sizeof(float);
      for (int p = 0; p < n_peers; ++p) {
        auto& pr = rk[peer_global_rank(r, p)];
        const int my_on_pr = slot_on_peer(r, pr.rank);
        if (pr.bulk_rx_busy) {
          AXD_DF_CK(cudaStreamWaitEvent(rs.stream, pr.ev_bulk_rx_free, 0));
        }
        AXD_DF_CK(cudaMemcpyPeerAsync(pr.d_bulk_peer_rx[my_on_pr], pr.dev, rs.d_fc_out, rs.dev, bytes, rs.stream));
        AXD_DF_CK(cudaEventRecord(rs.ev_bulk_push[p], rs.stream));
      }
      exec->host_barrier(r);
      kern::tp2::TpPeerPtrs4 peers_bulk;
      for (int p = 0; p < n_peers; ++p) {
        auto& pr = rk[peer_global_rank(r, p)];
        const int pr_stream_for_me = slot_on_peer(r, pr.rank);
        AXD_DF_CK(cudaStreamWaitEvent(rs.stream, pr.ev_bulk_push[pr_stream_for_me], 0));
        peers_bulk.peer_bulk[p] = rs.d_bulk_peer_rx[p];
      }
      kern::tp2::launch_tpn_vec_add_f32(rs.stream, world, r, rs.d_fc_out, peers_bulk, nullptr, chunk * spec.n_embd);
      AXD_DF_CK(cudaEventRecord(rs.ev_bulk_rx_free, rs.stream));
      rs.bulk_rx_busy = true;
      exec->host_barrier(r);
    }

    const uint32_t kv_t = rs.layers[0].wkv.d_ptr ? rs.layers[0].wkv.type : rs.layers[0].wk.type;
    const bool kv_is_tr = df_is_trellis128(kv_t);
    rmsnorm_and_quant(r, rs.d_fc_out, rs.d_hidden_norm, spec.n_embd, chunk, rs.d_ctx_feat, kv_is_tr, df_is_vtq(kv_t));

    const int kv_items = chunk * rs.n_head_kv_local;
    const int kv_grid = std::min(1024, (kv_items + 7) / 8);

    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = rs.layers[static_cast<size_t>(l)];
      if (!h_pos_opt) {
        if (start_pos < 0 || start_pos + chunk > (lg.is_sliding ? (max_context + 65536) : lg.kv_cap_tokens)) {
          vx::fail("DFlashDrafter(TP=2): context overflow at pos {} (cap={})", start_pos + chunk, lg.kv_cap_tokens);
        }
      }
      if (lg.wkv.d_ptr != nullptr) {
        linear_prequant_2seg(r, lg.wkv, rs.d_ctx_feat, chunk, rs.d_k_raw, lg.kv_local, rs.d_v_raw, lg.kv_local);
      } else {
        linear_prequant(r, lg.wk, rs.d_ctx_feat, chunk, rs.d_k_raw);
        linear_prequant(r, lg.wv, rs.d_ctx_feat, chunk, rs.d_v_raw);
      }
      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
      if (h_slots_opt && h_pos_opt) {
        k_ctx_kv_prep_and_cache_write<<<kv_grid, 256, 0, rs.stream>>>(
            rs.d_k_raw, rs.d_v_raw, lg.d_k_norm,
            chunk, lg.n_head_kv_local, spec.head_dim,
            spec.rope_base, spec.rms_eps,
            lg.is_sliding, ring_or_cap, 0,
            lg.d_k_cache, lg.d_v_cache,
            rs.d_ingest_slots, rs.d_ingest_pos, lg.kv_cap_tokens);
      } else {
        const size_t slot_elem_off =
            static_cast<size_t>(slot_id) * static_cast<size_t>(lg.kv_cap_tokens) * static_cast<size_t>(lg.kv_local);
        k_ctx_kv_prep_and_cache_write<<<kv_grid, 256, 0, rs.stream>>>(
            rs.d_k_raw, rs.d_v_raw, lg.d_k_norm,
            chunk, lg.n_head_kv_local, spec.head_dim,
            spec.rope_base, spec.rms_eps,
            lg.is_sliding, ring_or_cap, start_pos,
            lg.d_k_cache + slot_elem_off, lg.d_v_cache + slot_elem_off);
      }
    }
  }

  void ingest_contiguous_taps_slot(int slot_id, const uint16_t* d_taps_bf16, int start_pos, int num_tokens) {
    validate_slot_id(slot_id, "ingest_contiguous_taps_slot");
    if (!d_taps_bf16 || num_tokens <= 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    const uint16_t* taps_r[engine::kMaxTpWorld] = {nullptr, nullptr, nullptr, nullptr};
    resolve_rank_taps(d_taps_bf16, taps_r);

    for (int off = 0; off < num_tokens; off += kIngestChunk) {
      const int chunk = std::min(kIngestChunk, num_tokens - off);
      const uint32_t ep = next_epoch();
      exec->run_all([&](int r) {
        ingest_chunk_rank(r, taps_r[r], nullptr, off, start_pos + off, chunk, ep, slot_id);
      });
    }
    sync_stream_and_check_timeout("ingest_contiguous_taps_slot");
    const int new_len = std::max(slot_committed_len[static_cast<size_t>(slot_id)], start_pos + num_tokens);
    slot_committed_len[static_cast<size_t>(slot_id)] = new_len;
    slot_max_committed[static_cast<size_t>(slot_id)] = std::max(slot_max_committed[static_cast<size_t>(slot_id)], new_len);
    if (slot_id == 0) {
      committed_len = new_len;
      max_committed_since_reset = slot_max_committed[0];
    }
    const auto t1 = std::chrono::steady_clock::now();
    total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void ingest_contiguous_taps(const uint16_t* d_taps_bf16, int start_pos, int num_tokens) {
    ingest_contiguous_taps_slot(0, d_taps_bf16, start_pos, num_tokens);
  }

  void ingest_indexed_taps(const uint16_t* d_taps_bf16, std::span<const int32_t> row_indices,
                           int start_pos, bool sync_after) {
    if (!d_taps_bf16 || row_indices.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const uint16_t* taps_r[engine::kMaxTpWorld] = {nullptr, nullptr, nullptr, nullptr};
    resolve_rank_taps(d_taps_bf16, taps_r);

    const int total = static_cast<int>(row_indices.size());
    for (int off = 0; off < total; off += kIngestChunk) {
      const int chunk = std::min(kIngestChunk, total - off);
      const uint32_t ep = next_epoch();
      exec->run_all([&](int r) {
        ingest_chunk_rank(r, taps_r[r], row_indices.data() + off, 0, start_pos + off, chunk, ep, 0);
      });
    }
    if (sync_after) sync_stream_and_check_timeout("ingest_indexed_taps");
    committed_len = start_pos + total;
    max_committed_since_reset = std::max(max_committed_since_reset, committed_len);
    slot_committed_len[0] = committed_len;
    slot_max_committed[0] = max_committed_since_reset;
    const auto t1 = std::chrono::steady_clock::now();
    total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void ingest_batch_taps(const uint16_t* d_taps_bf16, std::span<const BatchTapIngestItem> items, bool sync_after) {
    if (!d_taps_bf16 || items.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const uint16_t* taps_r[engine::kMaxTpWorld] = {nullptr, nullptr, nullptr, nullptr};
    resolve_rank_taps(d_taps_bf16, taps_r);

    const int total = static_cast<int>(items.size());
    std::vector<int32_t> row_idx(static_cast<size_t>(total));
    std::vector<int32_t> slot_arr(static_cast<size_t>(total));
    std::vector<int32_t> pos_arr(static_cast<size_t>(total));
    for (int i = 0; i < total; ++i) {
      validate_slot_id(items[static_cast<size_t>(i)].slot_id, "ingest_batch_taps");
      row_idx[static_cast<size_t>(i)] = items[static_cast<size_t>(i)].tap_row;
      slot_arr[static_cast<size_t>(i)] = items[static_cast<size_t>(i)].slot_id;
      pos_arr[static_cast<size_t>(i)] = items[static_cast<size_t>(i)].pos;
    }
    for (int off = 0; off < total; off += kIngestChunk) {
      const int chunk = std::min(kIngestChunk, total - off);
      const uint32_t ep = next_epoch();
      exec->run_all([&](int r) {
        ingest_chunk_rank(r, taps_r[r], row_idx.data() + off, 0, 0, chunk, ep, 0,
                          slot_arr.data() + off, pos_arr.data() + off);
      });
    }
    if (sync_after) sync_stream_and_check_timeout("ingest_batch_taps");
    for (int i = 0; i < total; ++i) {
      const int sid = slot_arr[static_cast<size_t>(i)];
      const int nlen = pos_arr[static_cast<size_t>(i)] + 1;
      if (nlen > slot_committed_len[static_cast<size_t>(sid)]) {
        slot_committed_len[static_cast<size_t>(sid)] = nlen;
      }
      slot_max_committed[static_cast<size_t>(sid)] =
          std::max(slot_max_committed[static_cast<size_t>(sid)], slot_committed_len[static_cast<size_t>(sid)]);
    }
    committed_len = slot_committed_len[0];
    max_committed_since_reset = slot_max_committed[0];
    const auto t1 = std::chrono::steady_clock::now();
    total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void copy_kv_prefix_slot(int dst_slot, int src_slot, int num_tokens) {
    validate_slot_id(dst_slot, "copy_kv_prefix_slot");
    validate_slot_id(src_slot, "copy_kv_prefix_slot");
    if (dst_slot == src_slot || num_tokens <= 0) {
      slot_committed_len[static_cast<size_t>(dst_slot)] = num_tokens;
      slot_max_committed[static_cast<size_t>(dst_slot)] = num_tokens;
      if (dst_slot == 0) {
        committed_len = num_tokens;
        max_committed_since_reset = num_tokens;
      }
      return;
    }
    exec->run_all([&](int r) {
      auto& rs = rk[r];
      for (int l = 0; l < spec.n_layer; ++l) {
        auto& lg = rs.layers[static_cast<size_t>(l)];
        const int n_copy = lg.is_sliding ? std::min(num_tokens, lg.swa_ring_cap)
                                         : std::min(num_tokens, lg.kv_cap_tokens);
        if (n_copy <= 0) continue;
        const size_t row_elems = static_cast<size_t>(lg.kv_local);
        const size_t dst_off = static_cast<size_t>(dst_slot) * static_cast<size_t>(lg.kv_cap_tokens) * row_elems;
        const size_t src_off = static_cast<size_t>(src_slot) * static_cast<size_t>(lg.kv_cap_tokens) * row_elems;
        const size_t bytes = static_cast<size_t>(n_copy) * row_elems * sizeof(__half);
        AXD_DF_CK(cudaMemcpyAsync(lg.d_k_cache + dst_off, lg.d_k_cache + src_off, bytes,
                                  cudaMemcpyDeviceToDevice, rs.stream));
        AXD_DF_CK(cudaMemcpyAsync(lg.d_v_cache + dst_off, lg.d_v_cache + src_off, bytes,
                                  cudaMemcpyDeviceToDevice, rs.stream));
      }
      AXD_DF_CK(cudaStreamSynchronize(rs.stream));
    });
    slot_committed_len[static_cast<size_t>(dst_slot)] = num_tokens;
    slot_max_committed[static_cast<size_t>(dst_slot)] = num_tokens;
    if (dst_slot == 0) {
      committed_len = num_tokens;
      max_committed_since_reset = num_tokens;
    }
  }

  void sync_stream() {
    sync_stream_and_check_timeout("sync_stream");
  }

  void propose_block(int32_t root_token, int verify_size,
                     int32_t* draft_tokens_out, float* logits_out,
                     float temperature, uint64_t rng_seed,
                     int32_t* sparse_cand_ids_out, float* sparse_cand_probs_out,
                     DFlashProposal* proposal_out, int max_draft_out) {
    if (proposal_out && !use_sparse_prop) {
      vx::fail("DFlashDrafter(TP={})::propose_block: proposal_out requires sparse proposal mode", world);
    }
    if (verify_size <= 1) return;
    const int q_len = std::min(verify_size, spec.block_size);
    const int n_draft_body = q_len - 1;
    const int n_draft = (max_draft_out > 0 && max_draft_out < n_draft_body) ? max_draft_out : n_draft_body;
    const auto t0 = std::chrono::steady_clock::now();

    if (q_len > engine::kMaxSpecWindow) {
      vx::fail("DFlashDrafter(TP={})::propose_block: q_len={} exceeds kMaxSpecWindow={}", world, q_len, engine::kMaxSpecWindow);
    }
    const int start = committed_len;
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& lg = rk[0].layers[static_cast<size_t>(l)];
      if (!lg.is_sliding) {
        if (start < 0 || start + q_len > lg.kv_cap_tokens) {
          vx::fail("DFlashDrafter(TP={})::propose_block: context overflow on layer {} (committed_len={} + q_len={} > kv_cap_tokens={})",
                   world, l, start, q_len, lg.kv_cap_tokens);
        }
      } else if (lg.swa_ring_cap + q_len > lg.kv_cap_tokens) {
        vx::fail("DFlashDrafter(TP={})::propose_block: SWA scratch overflow on layer {}", world, l);
      }
    }

    int swa_ring = std::max(spec.sliding_window, 512);
    for (const auto& lg : rk[0].layers) {
      if (lg.is_sliding) { swa_ring = lg.swa_ring_cap; break; }
    }

    target.dequant_token_embedding(root_token, rk[0].h_root_embd_pin, eff_embd_scale);
    for (int r = 1; r < world; ++r) {
      std::memcpy(rk[r].h_root_embd_pin, rk[0].h_root_embd_pin, static_cast<size_t>(spec.n_embd) * sizeof(float));
    }

    const uint32_t cur_epoch = next_epoch();
    const uint32_t full_mask = (q_len >= 32) ? 0xFFFFFFFFu : ((1u << q_len) - 1u);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(spec.head_dim));
    const int conv_blocks = (q_len * spec.n_embd + 255) / 256;
    const bool stochastic = (temperature > 0.0f);
    const bool want_prop = (proposal_out != nullptr);
    const bool want_logits = (logits_out != nullptr);
    engine::SharedHeadView heads[engine::kMaxTpWorld]{};
    bool all_v_mult4 = true;
    int active_head_ranks = 0;
    for (int r = 0; r < world; ++r) {
      heads[r] = target.shared_output_head_shard(r);
      if ((heads[r].local_rows & 3) != 0) all_v_mult4 = false;
      if (heads[r].local_rows > 0) ++active_head_ranks;
    }
    const bool need_scaled_v1 = want_logits || !all_v_mult4;
    const bool serial_logits_d2h = want_logits && (active_head_ranks > 2);
    const TpTopKPeers4 topk_peers = build_topk_peers_r0();

    DFlashGraphKey key{q_len, n_draft, static_cast<uint8_t>(stochastic ? 1 : 0),
                       static_cast<uint8_t>(want_prop ? 1 : 0),
                       static_cast<uint8_t>(need_scaled_v1 ? 1 : 0)};

    enum class GraphAction { Eager, Replay, CaptureAndLaunch };
    GraphAction action = GraphAction::Eager;
    int graph_idx = -1;
    if (!cuda_graph_disabled) {
      for (size_t i = 0; i < rk[0].propose_graphs.size(); ++i) {
        if (rk[0].propose_graphs[i].key == key) { graph_idx = static_cast<int>(i); break; }
      }
      if (graph_idx < 0 && rk[0].propose_graphs.size() < 16) {
        for (int r = 0; r < world; ++r) {
          rk[r].propose_graphs.push_back(DFlashGraphEntry{key, 0, nullptr});
        }
        graph_idx = static_cast<int>(rk[0].propose_graphs.size() - 1);
      }
      if (graph_idx >= 0) {
        bool all_exec = true;
        for (int r = 0; r < world; ++r) {
          if (!rk[r].propose_graphs[static_cast<size_t>(graph_idx)].exec) { all_exec = false; break; }
        }
        if (all_exec) {
          action = GraphAction::Replay;
        } else if (rk[0].propose_graphs[static_cast<size_t>(graph_idx)].seen == 0) {
          for (int r = 0; r < world; ++r) {
            rk[r].propose_graphs[static_cast<size_t>(graph_idx)].seen = 1;
          }
          action = GraphAction::Eager;
        } else {
          action = GraphAction::CaptureAndLaunch;
        }
      }
    }

    std::atomic<bool> capture_failed{false};
    std::atomic<int> logits_d2h_turn{0};
    std::atomic<bool> logits_d2h_abort{false};

    exec->run_all([&](int r) {
      auto& rs = rk[r];
      const auto& head = heads[r];

      for (int m = 0; m < q_len; ++m) {
        rs.h_pos_pin[m] = start + m;
        rs.h_swa_slots_pin[m] = swa_ring + m;
        rs.h_bidir_pin[m] = full_mask;
      }
      rs.h_step_meta_pin->prefix_len = start;
      rs.h_step_meta_pin->root_token = root_token;
      rs.h_step_meta_pin->temperature = temperature;
      rs.h_step_meta_pin->tp_epoch = cur_epoch;
      rs.h_step_meta_pin->rng_seed = rng_seed;

      AXD_DF_CK(cudaMemcpyAsync(rs.d_x, rs.h_root_embd_pin,
                                static_cast<size_t>(spec.n_embd) * sizeof(float),
                                cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_positions, rs.h_pos_pin, q_len * sizeof(int32_t),
                                cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_slots_swa, rs.h_swa_slots_pin, q_len * sizeof(int32_t),
                                cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_bidir_mask, rs.h_bidir_pin, q_len * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_step_meta, rs.h_step_meta_pin, sizeof(DFlashStepMeta),
                                cudaMemcpyHostToDevice, rs.stream));

      auto emit_propose_gpu = [&]() {
        const int mask_elems = n_draft_body * spec.n_embd;
        k_fill_mask_embeddings<<<(mask_elems + 255) / 256, 256, 0, rs.stream>>>(
            rs.d_mask_embd, spec.n_embd, n_draft_body, rs.d_x + spec.n_embd);

        for (int l = 0; l < spec.n_layer; ++l) {
          auto& lg = rs.layers[static_cast<size_t>(l)];

          // ---- Attention Sub-Layer (Sharded Q/KV + Fast d128 FlashAttn + Row-Parallel Wo + LL16 AR) ----
          const float* d_attn_in = rs.d_x_norm;
          const bool q_is_tr = df_is_trellis128(lg.wq.type);
          const bool q_is_vtq = df_is_vtq(lg.wq.type);
          if (lg.has_attn_conv) {
            const bool cproj_tr = df_is_trellis128(lg.w_attn_conv_proj.type);
            const bool cproj_vtq = df_is_vtq(lg.w_attn_conv_proj.type);
            rmsnorm_and_quant(r, rs.d_x, lg.d_attn_norm, spec.n_embd, q_len, rs.d_x_norm, cproj_tr, cproj_vtq);
            linear_prequant(r, lg.w_attn_conv_proj, rs.d_x_norm, q_len, rs.d_conv_dyn);
            k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, rs.stream>>>(
                rs.d_x_norm, rs.d_conv_dyn, lg.d_attn_conv_base,
                q_len, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/0,
                rs.d_conv_tmp);
            d_attn_in = rs.d_conv_tmp;
            if (q_is_tr) quant_act(r, d_attn_in, spec.n_embd, q_len, q_is_vtq);
          } else {
            rmsnorm_and_quant(r, rs.d_x, lg.d_attn_norm, spec.n_embd, q_len, rs.d_x_norm, q_is_tr, q_is_vtq);
          }

          linear_prequant(r, lg.wq, d_attn_in, q_len, rs.d_q);
          if (lg.wkv.d_ptr != nullptr) {
            linear_prequant_2seg(r, lg.wkv, d_attn_in, q_len, rs.d_k_raw, lg.kv_local, rs.d_v_raw, lg.kv_local);
          } else {
            linear_prequant(r, lg.wk, d_attn_in, q_len, rs.d_k_raw);
            linear_prequant(r, lg.wv, d_attn_in, q_len, rs.d_v_raw);
          }

          const int32_t* d_slots = lg.is_sliding ? rs.d_slots_swa : nullptr;
          const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
          const int prep_items = q_len * (lg.n_head_local + lg.n_head_kv_local);
          const int prep_grid = std::min(1024, (prep_items + 7) / 8);
          kern::gpu::launch_qkv_prep_and_cache_write<false>(
              rs.stream, prep_grid,
              rs.d_q, rs.d_k_raw, rs.d_v_raw,
              nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
              q_len, lg.n_head_local, lg.n_head_kv_local, spec.head_dim, /*rope_dim=*/spec.head_dim,
              spec.rope_base, /*rope_neox=*/true, /*rope_proportional=*/false, spec.rms_eps, /*norm_add_unit=*/false,
              /*k_eq_v=*/false, /*has_v_norm=*/false, lg.is_sliding, ring_or_cap,
              rs.d_positions, d_slots, lg.d_k_cache, lg.d_v_cache);

          const bool wo_fuse_vtq = df_is_vtq(lg.wo.type) && lg.wo.fitq_sp && rs.use_wmma_fp16 &&
                                   (rs.d_x_rot_f16 != nullptr) && (spec.head_dim == 128 || spec.head_dim == 256);
          const bool wo_fused = kern::gpu::launch_flash_attention<false>(
              rs.stream,
              rs.d_q, lg.d_k_cache, lg.d_v_cache,
              q_len, /*prefix_len=*/0, lg.n_head_local, lg.n_head_kv_local, spec.head_dim,
              attn_scale, /*softcap=*/0.0f,
              lg.is_sliding, lg.is_sliding ? spec.sliding_window : 0, ring_or_cap,
              rs.d_positions, d_slots,
              lg.is_causal ? nullptr : rs.d_bidir_mask,
              rs.d_attn_out,
              nullptr, nullptr,
              &rs.d_step_meta->prefix_len,
              nullptr, 0, 0,
              wo_fuse_vtq ? rs.d_x_rot_f16 : nullptr, /*write_attn_out=*/!wo_fuse_vtq);

          if (wo_fused) {
            linear_prequant(r, lg.wo, rs.d_attn_out, q_len, rs.d_proj_tmp);
          } else {
            linear_proj(r, lg.wo, rs.d_attn_out, q_len, rs.d_proj_tmp);
          }
          if (lg.has_attn_conv) {
            allreduce_ll16(r, rs.d_proj_tmp, nullptr, q_len, &rs.d_step_meta->tp_epoch, 2 * l);
            k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, rs.stream>>>(
                rs.d_proj_tmp, rs.d_conv_dyn, lg.d_attn_conv_base,
                q_len, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/1,
                rs.d_conv_tmp);
            kern::gpu::k_sublayer_postnorm_residual<<<q_len, 256, 0, rs.stream>>>(
                rs.d_x, spec.n_embd, rs.d_conv_tmp, spec.n_embd, nullptr, 0,
                nullptr, nullptr, spec.n_embd, spec.rms_eps, false);
          } else {
            allreduce_ll16(r, rs.d_proj_tmp, rs.d_x, q_len, &rs.d_step_meta->tp_epoch, 2 * l);
          }

          // ---- SwiGLU MLP Sub-Layer (Col-Parallel GateUp + Local GLU + Row-Parallel Down + LL16 AR) ----
          const float* d_ffn_in = rs.d_x_norm;
          const uint32_t gu_t = lg.w_gate_up.d_ptr ? lg.w_gate_up.type : lg.ffn_gate.type;
          const bool gu_is_tr = df_is_trellis128(gu_t);
          const bool gu_is_vtq = df_is_vtq(gu_t);
          if (lg.has_ffn_conv) {
            const bool fproj_tr = df_is_trellis128(lg.w_ffn_conv_proj.type);
            const bool fproj_vtq = df_is_vtq(lg.w_ffn_conv_proj.type);
            rmsnorm_and_quant(r, rs.d_x, lg.d_ffn_norm, spec.n_embd, q_len, rs.d_x_norm, fproj_tr, fproj_vtq);
            linear_prequant(r, lg.w_ffn_conv_proj, rs.d_x_norm, q_len, rs.d_conv_dyn);
            k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, rs.stream>>>(
                rs.d_x_norm, rs.d_conv_dyn, lg.d_ffn_conv_base,
                q_len, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/0,
                rs.d_conv_tmp);
            d_ffn_in = rs.d_conv_tmp;
            if (gu_is_tr) quant_act(r, d_ffn_in, spec.n_embd, q_len, gu_is_vtq);
          } else {
            rmsnorm_and_quant(r, rs.d_x, lg.d_ffn_norm, spec.n_embd, q_len, rs.d_x_norm, gu_is_tr, gu_is_vtq);
          }

          if (lg.w_gate_up.d_ptr != nullptr) {
            linear_prequant_2seg(r, lg.w_gate_up, d_ffn_in, q_len, rs.d_gate_buf, lg.ff_local, rs.d_up_buf, lg.ff_local);
          } else {
            linear_prequant(r, lg.ffn_gate, d_ffn_in, q_len, rs.d_gate_buf);
            linear_prequant(r, lg.ffn_up, d_ffn_in, q_len, rs.d_up_buf);
          }

          const bool down_is_tr = df_is_trellis128(lg.ffn_down.type);
          const bool down_is_vtq = df_is_vtq(lg.ffn_down.type);
          if (down_is_tr && (lg.ff_local % 128 == 0)) {
            kern::gpu::launch_glu_and_fitq_act(rs.stream, rs.d_gate_buf, rs.d_up_buf,
                                               q_len, lg.ff_local, /*is_geglu=*/false,
                                               /*d_h_opt=*/nullptr,
                                               rs.use_wmma_fp16 ? nullptr : rs.d_xq,
                                               nullptr, nullptr,
                                               rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                                               down_is_vtq);
            linear_prequant(r, lg.ffn_down, rs.d_gate_buf, q_len, rs.d_proj_tmp);
          } else {
            const int glu_tot = q_len * lg.ff_local;
            kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, rs.stream>>>(
                rs.d_gate_buf, rs.d_up_buf, glu_tot, /*is_geglu=*/false, rs.d_gate_buf);
            linear_proj(r, lg.ffn_down, rs.d_gate_buf, q_len, rs.d_proj_tmp);
          }

          if (lg.has_ffn_conv) {
            allreduce_ll16(r, rs.d_proj_tmp, nullptr, q_len, &rs.d_step_meta->tp_epoch, 2 * l + 1);
            k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, rs.stream>>>(
                rs.d_proj_tmp, rs.d_conv_dyn, lg.d_ffn_conv_base,
                q_len, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/1,
                rs.d_conv_tmp);
            kern::gpu::k_sublayer_postnorm_residual<<<q_len, 256, 0, rs.stream>>>(
                rs.d_x, spec.n_embd, rs.d_conv_tmp, spec.n_embd, nullptr, 0,
                nullptr, nullptr, spec.n_embd, spec.rms_eps, false);
          } else {
            allreduce_ll16(r, rs.d_proj_tmp, rs.d_x, q_len, &rs.d_step_meta->tp_epoch, 2 * l + 1);
          }
        }

        // ---- 3) Final Norm + Vocab-Sharded Target LM Head + Zero-Fence NVLink TopK/LSE Merge ----
        const bool head_tr = df_is_trellis128(head.type);
        const bool head_vtq = df_is_vtq(head.type);
        const bool sel_tr = (r == 0) && has_selector && df_is_trellis128(rs.w_sel_hidden.type);
        const bool sel_vtq = (r == 0) && has_selector && df_is_vtq(rs.w_sel_hidden.type);
        rmsnorm_and_quant(r, rs.d_x + spec.n_embd, rs.d_output_norm, spec.n_embd, n_draft,
                          rs.d_x_norm, head_tr || sel_tr, head_tr ? head_vtq : sel_vtq);

        if (head.local_rows > 0) {
          kern::gpu::launch_dense_linear_cuda(rs.stream, head.type, head.d_weight, head.row_bytes,
                                              head.local_rows, spec.n_embd, rs.d_x_norm, spec.n_embd,
                                              rs.use_wmma_fp16 ? nullptr : rs.d_xq,
                                              nullptr, nullptr, n_draft, rs.d_logits, head.local_rows,
                                              /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                              rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                                              /*force_wmma_fp16=*/false,
                                              rs.d_w_unpack_scratch, rs.unpack_scratch_bytes,
                                              head.fitq_sp);
        }

        const int head_sync_id = 2 * spec.n_layer;
        if (use_sparse_prop) {
          if (head.local_rows > 0 && (spec.output_multiplier != 1.0f || spec.final_logit_softcap > 0.0f)) {
            const int ltot = n_draft * head.local_rows;
            k_scale_and_softcap_inplace<<<(ltot + 255) / 256, 256, 0, rs.stream>>>(
                rs.d_logits, ltot, spec.output_multiplier, spec.final_logit_softcap);
          }
          const int top_k = sparse_top_k;
          const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft));
          k_topk_stage1<<<s1_grid, 256, 0, rs.stream>>>(
              rs.d_logits, head.local_rows, top_k,
              rs.d_topk_s1_val, rs.d_topk_s1_idx, rs.d_topk_s1_lse, head.vocab_offset);
          k_topk_stage2<<<n_draft, 256, 0, rs.stream>>>(
              rs.d_topk_s1_val, rs.d_topk_s1_idx, rs.d_topk_s1_lse,
              top_k, rs.d_cand_unary, rs.d_cand_ids, /*out_row_mass=*/nullptr, rs.d_shard_lse);

          if (r > 0) {
            const int slot_r0 = r - 1;
            k_tpn_push_topk_shard<<<1, 256, 0, rs.stream>>>(
                rs.d_cand_unary, rs.d_cand_ids, rs.d_shard_lse,
                n_draft, top_k,
                rk[0].d_peer_cand_unary[slot_r0], rk[0].d_peer_cand_ids[slot_r0],
                rk[0].d_peer_lse[slot_r0], rk[0].d_peer_topk_seq[slot_r0],
                &rs.d_step_meta->tp_epoch, head_sync_id);
          } else {
            if (has_selector) {
              // Overlap `w_sel_hidden` projection with peers' ~2 KB P2P Top-K push!
              if (sel_tr && (!head_tr || head_vtq == sel_vtq)) {
                linear_prequant(0, rs.w_sel_hidden, rs.d_x_norm, n_draft, rs.d_sel_hidden);
              } else {
                linear_proj(0, rs.w_sel_hidden, rs.d_x_norm, n_draft, rs.d_sel_hidden);
              }
            }
            if (world == 4) {
              k_tpn_merge_topk_and_mass<3><<<n_draft, 32, 0, rs.stream>>>(
                  rs.d_cand_unary, rs.d_cand_ids, rs.d_shard_lse,
                  topk_peers, &rs.d_step_meta->tp_epoch, head_sync_id, rs.d_timeout_flag,
                  top_k, rs.d_row_mass);
            } else {
              k_tpn_merge_topk_and_mass<1><<<n_draft, 32, 0, rs.stream>>>(
                  rs.d_cand_unary, rs.d_cand_ids, rs.d_shard_lse,
                  topk_peers, &rs.d_step_meta->tp_epoch, head_sync_id, rs.d_timeout_flag,
                  top_k, rs.d_row_mass);
            }
            if (has_selector) {
              k_dflash2_selector_parallel<<<1, 512, 0, rs.stream>>>(
                  rs.d_cand_unary, rs.d_cand_ids, rs.d_row_mass, rs.d_sel_hidden,
                  rs.w_sel_pred.d_ptr, rs.w_sel_pred.type, rs.w_sel_pred.row_bytes, rs.w_sel_pred.split_q8_256,
                  rs.w_sel_succ.d_ptr, rs.w_sel_succ.type, rs.w_sel_succ.row_bytes, rs.w_sel_succ.split_q8_256,
                  head.n_vocab, n_draft, spec.selector_rank, top_k,
                  0, 0.0f, 0ULL,
                  rs.d_argmax,
                  stochastic ? rs.d_cand_probs : nullptr,
                  want_prop ? rs.d_proposal : nullptr,
                  rs.d_step_meta);
            } else {
              k_dflash_v1_proposal<<<1, 32, 0, rs.stream>>>(
                  rs.d_cand_unary, rs.d_cand_ids, rs.d_row_mass,
                  head.n_vocab, n_draft, top_k,
                  rs.d_argmax,
                  stochastic ? rs.d_cand_probs : nullptr,
                  want_prop ? rs.d_proposal : nullptr,
                  rs.d_step_meta);
            }
          }
        } else {
          kern::gpu::launch_logit_softcap_and_argmax(
              rs.stream, rs.d_logits, n_draft, head.local_rows,
              spec.final_logit_softcap, rs.d_argmax,
              spec.output_multiplier, need_scaled_v1,
              rs.d_argmax_pval, rs.d_argmax_pidx, rs.d_argmax_val);
          if (r > 0) {
            const int slot_r0 = r - 1;
            k_tpn_push_argmax_shard<<<1, 32, 0, rs.stream>>>(
                rs.d_argmax_val, rs.d_argmax, head.vocab_offset, n_draft,
                rk[0].d_peer_lse[slot_r0], rk[0].d_peer_cand_ids[slot_r0], rk[0].d_peer_topk_seq[slot_r0],
                &rs.d_step_meta->tp_epoch, head_sync_id);
          } else {
            if (world == 4) {
              k_tpn_merge_argmax_shard<3><<<1, 32, 0, rs.stream>>>(
                  rs.d_argmax_val, rs.d_argmax,
                  topk_peers, &rs.d_step_meta->tp_epoch, head_sync_id, rs.d_timeout_flag,
                  n_draft);
            } else {
              k_tpn_merge_argmax_shard<1><<<1, 32, 0, rs.stream>>>(
                  rs.d_argmax_val, rs.d_argmax,
                  topk_peers, &rs.d_step_meta->tp_epoch, head_sync_id, rs.d_timeout_flag,
                  n_draft);
            }
          }
        }
      };

      if (action == GraphAction::Replay) {
        AXD_DF_CK(cudaGraphLaunch(rs.propose_graphs[static_cast<size_t>(graph_idx)].exec, rs.stream));
      } else if (action == GraphAction::CaptureAndLaunch) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        if (cudaStreamBeginCapture(rs.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
          emit_propose_gpu();
          if (cudaStreamEndCapture(rs.stream, &graph) == cudaSuccess && graph != nullptr) {
            if (cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0) != cudaSuccess) gexec = nullptr;
            (void)cudaGraphDestroy(graph);
          }
        }
        if (!gexec) {
          (void)cudaGetLastError();
          capture_failed.store(true, std::memory_order_release);
        }
        exec->host_barrier(r);
        if (!capture_failed.load(std::memory_order_acquire)) {
          rs.propose_graphs[static_cast<size_t>(graph_idx)].exec = gexec;
          AXD_DF_CK(cudaGraphLaunch(gexec, rs.stream));
        } else {
          if (gexec) (void)cudaGraphExecDestroy(gexec);
          if (r == 0) cuda_graph_disabled = true;
          emit_propose_gpu();
        }
      } else {
        emit_propose_gpu();
      }

      // 1-Trip D2H + StreamSync on both GPUs!
      if (r == 0) {
        if (use_sparse_prop) {
          const int top_k = sparse_top_k;
          if (proposal_out) {
            AXD_DF_CK(cudaMemcpyAsync(rs.h_proposal_pin, rs.d_proposal,
                                      sizeof(DFlashProposal), cudaMemcpyDeviceToHost, rs.stream));
          }
          if (sparse_cand_ids_out) {
            AXD_DF_CK(cudaMemcpyAsync(sparse_cand_ids_out, rs.d_cand_ids,
                                      static_cast<size_t>(n_draft * top_k) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, rs.stream));
          }
          if (sparse_cand_probs_out && stochastic) {
            AXD_DF_CK(cudaMemcpyAsync(sparse_cand_probs_out, rs.d_cand_probs,
                                      static_cast<size_t>(n_draft * top_k) * sizeof(float),
                                      cudaMemcpyDeviceToHost, rs.stream));
          }
        }
        if (draft_tokens_out && !proposal_out) {
          AXD_DF_CK(cudaMemcpyAsync(draft_tokens_out, rs.d_argmax,
                                    static_cast<size_t>(n_draft) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, rs.stream));
        }
      }
      if (!serial_logits_d2h && logits_out && rs.h_logits_pin && head.local_rows > 0) {
        AXD_DF_CK(cudaMemcpyAsync(rs.h_logits_pin, rs.d_logits,
                                  static_cast<size_t>(n_draft) * head.local_rows * sizeof(float),
                                  cudaMemcpyDeviceToHost, rs.stream));
      }
      if (rs.d_timeout_flag && rs.h_timeout_pin) {
        AXD_DF_CK(cudaMemcpyAsync(rs.h_timeout_pin, rs.d_timeout_flag, sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, rs.stream));
      }
      AXD_DF_CK(cudaStreamSynchronize(rs.stream));
      rs.row_idx_event_pending = false;
      const bool timed_out_r = (rs.h_timeout_pin && *rs.h_timeout_pin != 0u);
      if (serial_logits_d2h) {
        struct TurnGuard {
          std::atomic<int>& turn;
          std::atomic<bool>& abort;
          int my_rank;
          bool released = false;
          void release() {
            if (!released) {
              released = true;
              turn.store(my_rank + 1, std::memory_order_release);
            }
          }
          ~TurnGuard() {
            if (!released) {
              abort.store(true, std::memory_order_release);
              turn.store(my_rank + 1, std::memory_order_release);
            }
          }
        } turn_guard{logits_d2h_turn, logits_d2h_abort, r};

        while (logits_d2h_turn.load(std::memory_order_acquire) < r) {
          if (logits_d2h_abort.load(std::memory_order_acquire) || exec->aborted()) break;
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
          _mm_pause();
#endif
        }
        if (!logits_d2h_abort.load(std::memory_order_acquire) && !exec->aborted() &&
            !timed_out_r && rs.h_logits_pin && head.local_rows > 0) {
          AXD_DF_CK(cudaMemcpyAsync(rs.h_logits_pin, rs.d_logits,
                                    static_cast<size_t>(n_draft) * head.local_rows * sizeof(float),
                                    cudaMemcpyDeviceToHost, rs.stream));
          AXD_DF_CK(cudaStreamSynchronize(rs.stream));
        }
        turn_guard.release();
      }
      if (!timed_out_r && !logits_d2h_abort.load(std::memory_order_acquire) && !exec->aborted() &&
          logits_out && rs.h_logits_pin && head.local_rows > 0) {
        const size_t row_b = static_cast<size_t>(head.local_rows) * sizeof(float);
        for (int m = 0; m < n_draft; ++m) {
          std::memcpy(logits_out + static_cast<size_t>(m) * head.n_vocab + head.vocab_offset,
                      rs.h_logits_pin + static_cast<size_t>(m) * head.local_rows,
                      row_b);
        }
      }
    });

    check_and_handle_timeout("propose_block");

    if (proposal_out && rk[0].h_proposal_pin) {
      *proposal_out = *rk[0].h_proposal_pin;
      if (draft_tokens_out) {
        std::memcpy(draft_tokens_out, proposal_out->toks, static_cast<size_t>(n_draft) * sizeof(int32_t));
      }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    last_prop_ms = ms;
    total_ms += ms;
    calls += 1;
  }

  void propose_batch(std::span<const BatchDraftItem> reqs,
                     int32_t* draft_tokens_out,
                     int32_t* sparse_cand_ids_out,
                     float* sparse_cand_probs_out) {
    const int B = static_cast<int>(reqs.size());
    if (B <= 0) return;
    const auto t0 = std::chrono::steady_clock::now();

    int swa_ring = std::max(spec.sliding_window, 512);
    for (const auto& lg : rk[0].layers) {
      if (lg.is_sliding) { swa_ring = lg.swa_ring_cap; break; }
    }

    int M_total = 0;
    int n_draft_total = 0;
    bool any_stochastic = false;
    uint64_t seen_slots = 0ull;
    int32_t h_pos[engine::kMaxSpecWindow];
    int32_t h_swa[engine::kMaxSpecWindow];
    uint32_t h_bidir[engine::kMaxSpecWindow];
    int32_t h_slots[engine::kMaxSpecWindow];
    int32_t h_pref[engine::kMaxSpecWindow];
    int32_t h_bstart[engine::kMaxSpecWindow];
    int32_t h_rroot[engine::kMaxSpecWindow];
    int32_t h_dsrc[engine::kMaxSpecWindow];
    int32_t h_causal[engine::kMaxSpecWindow];

    for (int b = 0; b < B; ++b) {
      const auto& rq = reqs[static_cast<size_t>(b)];
      validate_slot_id(rq.slot_id, "propose_batch");
      const uint64_t bit = 1ull << static_cast<unsigned>(rq.slot_id);
      if ((seen_slots & bit) != 0ull) {
        vx::fail("DFlashDrafter(TP=2)::propose_batch: duplicate slot_id {}", rq.slot_id);
      }
      seen_slots |= bit;
      const int q_len = std::clamp(rq.verify_size, 2, spec.block_size);
      if (M_total + q_len > engine::kMaxSpecWindow) {
        vx::fail("DFlashDrafter(TP=2)::propose_batch: total window {} exceeds kMaxSpecWindow={}",
                 M_total + q_len, engine::kMaxSpecWindow);
      }
      const int start = slot_committed_len[static_cast<size_t>(rq.slot_id)];
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& lg = rk[0].layers[static_cast<size_t>(l)];
        if (!lg.is_sliding && (start < 0 || start + q_len > lg.kv_cap_tokens)) {
          vx::fail("DFlashDrafter(TP=2)::propose_batch: context overflow on slot {} layer {} ({}+{} > {})",
                   rq.slot_id, l, start, q_len, lg.kv_cap_tokens);
        }
      }
      target.dequant_token_embedding(
          rq.root_token,
          rk[0].h_root_embd_pin + static_cast<size_t>(b) * static_cast<size_t>(spec.n_embd),
          eff_embd_scale);

      const uint32_t user_bidir = (((1u << q_len) - 1u) << M_total);
      if (rk[0].h_batch_sel_pin) {
        rk[0].h_batch_sel_pin[b] =
            DFlashBatchSelItem{n_draft_total, q_len - 1, rq.root_token, rq.temperature, rq.rng_seed};
      }
      if (rq.temperature > 0.0f) any_stochastic = true;

      for (int j = 0; j < q_len; ++j) {
        const int row = M_total + j;
        h_pos[row] = start + j;
        h_swa[row] = swa_ring + j;
        h_bidir[row] = user_bidir;
        h_causal[row] = static_cast<int32_t>((((1u << (j + 1)) - 1u) << M_total));
        h_slots[row] = rq.slot_id;
        h_pref[row] = start;
        h_bstart[row] = M_total;
        h_rroot[row] = (j == 0) ? b : -1;
        if (j > 0) h_dsrc[n_draft_total++] = row;
      }
      M_total += q_len;
    }
    for (int r = 1; r < world; ++r) {
      std::memcpy(rk[r].h_root_embd_pin, rk[0].h_root_embd_pin,
                  static_cast<size_t>(B) * static_cast<size_t>(spec.n_embd) * sizeof(float));
    }

    bool any_causal = false;
    for (const auto& lg : rk[0].layers) if (lg.is_causal) { any_causal = true; break; }

    const uint32_t cur_epoch = next_epoch();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(spec.head_dim));
    const int conv_blocks = (M_total * spec.n_embd + 255) / 256;
    engine::SharedHeadView heads[engine::kMaxTpWorld]{};
    bool all_v_mult4 = true;
    for (int r = 0; r < world; ++r) {
      heads[r] = target.shared_output_head_shard(r);
      if ((heads[r].local_rows & 3) != 0) all_v_mult4 = false;
    }
    const bool need_scaled_v1 = !all_v_mult4;
    const TpTopKPeers4 topk_peers = build_topk_peers_r0();

    DFlashBatchGraphKey key{B, M_total, n_draft_total, static_cast<uint8_t>(any_stochastic ? 1 : 0)};
    enum class GraphAction { Eager, Replay, CaptureAndLaunch };
    GraphAction action = GraphAction::Eager;
    int graph_idx = -1;
    if (!cuda_graph_disabled) {
      for (size_t i = 0; i < rk[0].batch_propose_graphs.size(); ++i) {
        if (rk[0].batch_propose_graphs[i].key == key) { graph_idx = static_cast<int>(i); break; }
      }
      if (graph_idx < 0 && rk[0].batch_propose_graphs.size() < 24) {
        for (int r = 0; r < world; ++r) {
          rk[r].batch_propose_graphs.push_back(DFlashBatchGraphEntry{key, 0, nullptr});
        }
        graph_idx = static_cast<int>(rk[0].batch_propose_graphs.size() - 1);
      }
      if (graph_idx >= 0) {
        bool all_exec = true;
        for (int r = 0; r < world; ++r) {
          if (!rk[r].batch_propose_graphs[static_cast<size_t>(graph_idx)].exec) { all_exec = false; break; }
        }
        if (all_exec) {
          action = GraphAction::Replay;
        } else if (rk[0].batch_propose_graphs[static_cast<size_t>(graph_idx)].seen == 0) {
          for (int r = 0; r < world; ++r) {
            rk[r].batch_propose_graphs[static_cast<size_t>(graph_idx)].seen = 1;
          }
          action = GraphAction::Eager;
        } else {
          action = GraphAction::CaptureAndLaunch;
        }
      }
    }

    std::atomic<bool> capture_failed{false};

    exec->run_all([&](int r) {
      auto& rs = rk[r];
      const auto& head = heads[r];

      std::memcpy(rs.h_pos_pin, h_pos, static_cast<size_t>(M_total) * sizeof(int32_t));
      std::memcpy(rs.h_swa_slots_pin, h_swa, static_cast<size_t>(M_total) * sizeof(int32_t));
      std::memcpy(rs.h_bidir_pin, h_bidir, static_cast<size_t>(M_total) * sizeof(uint32_t));
      std::memcpy(rs.h_batch_slot_ids_pin, h_slots, static_cast<size_t>(M_total) * sizeof(int32_t));
      std::memcpy(rs.h_batch_prefix_lens_pin, h_pref, static_cast<size_t>(M_total) * sizeof(int32_t));
      std::memcpy(rs.h_batch_block_starts_pin, h_bstart, static_cast<size_t>(M_total) * sizeof(int32_t));
      std::memcpy(rs.h_batch_row_root_idx_pin, h_rroot, static_cast<size_t>(M_total) * sizeof(int32_t));
      std::memcpy(rs.h_batch_draft_src_rows_pin, h_dsrc, static_cast<size_t>(n_draft_total) * sizeof(int32_t));
      rs.h_step_meta_pin->tp_epoch = cur_epoch;

      AXD_DF_CK(cudaMemcpyAsync(rs.d_root_embds_batch, rs.h_root_embd_pin,
                                static_cast<size_t>(B) * static_cast<size_t>(spec.n_embd) * sizeof(float),
                                cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_positions, rs.h_pos_pin, static_cast<size_t>(M_total) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_slots_swa, rs.h_swa_slots_pin, static_cast<size_t>(M_total) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_bidir_mask, rs.h_bidir_pin, static_cast<size_t>(M_total) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_batch_slot_ids, rs.h_batch_slot_ids_pin,
                                static_cast<size_t>(M_total) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_batch_prefix_lens, rs.h_batch_prefix_lens_pin,
                                static_cast<size_t>(M_total) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_batch_block_starts, rs.h_batch_block_starts_pin,
                                static_cast<size_t>(M_total) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_batch_row_root_idx, rs.h_batch_row_root_idx_pin,
                                static_cast<size_t>(M_total) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_batch_draft_src_rows, rs.h_batch_draft_src_rows_pin,
                                static_cast<size_t>(n_draft_total) * sizeof(int32_t), cudaMemcpyHostToDevice, rs.stream));
      AXD_DF_CK(cudaMemcpyAsync(rs.d_step_meta, rs.h_step_meta_pin, sizeof(DFlashStepMeta),
                                cudaMemcpyHostToDevice, rs.stream));
      if (any_causal) {
        std::memcpy(rs.h_row_idx_pin, h_causal, static_cast<size_t>(M_total) * sizeof(int32_t));
        AXD_DF_CK(cudaMemcpyAsync(rs.d_row_idx, rs.h_row_idx_pin, static_cast<size_t>(M_total) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, rs.stream));
      }
      if (r == 0 && rs.d_batch_sel && rs.h_batch_sel_pin) {
        AXD_DF_CK(cudaMemcpyAsync(rs.d_batch_sel, rs.h_batch_sel_pin,
                                  static_cast<size_t>(B) * sizeof(DFlashBatchSelItem),
                                  cudaMemcpyHostToDevice, rs.stream));
      }

      auto emit_batch_gpu = [&]() {
        const int emb_elems = M_total * spec.n_embd;
        k_fill_batch_embeddings<<<(emb_elems + 255) / 256, 256, 0, rs.stream>>>(
            rs.d_root_embds_batch, rs.d_mask_embd, rs.d_batch_row_root_idx, M_total, spec.n_embd, rs.d_x);

        for (int l = 0; l < spec.n_layer; ++l) {
          auto& lg = rs.layers[static_cast<size_t>(l)];

          const float* d_attn_in = rs.d_x_norm;
          const bool q_is_tr = df_is_trellis128(lg.wq.type);
          const bool q_is_vtq = df_is_vtq(lg.wq.type);
          if (lg.has_attn_conv) {
            const bool cproj_tr = df_is_trellis128(lg.w_attn_conv_proj.type);
            const bool cproj_vtq = df_is_vtq(lg.w_attn_conv_proj.type);
            rmsnorm_and_quant(r, rs.d_x, lg.d_attn_norm, spec.n_embd, M_total, rs.d_x_norm, cproj_tr, cproj_vtq);
            linear_prequant(r, lg.w_attn_conv_proj, rs.d_x_norm, M_total, rs.d_conv_dyn);
            k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, rs.stream>>>(
                rs.d_x_norm, rs.d_conv_dyn, lg.d_attn_conv_base,
                M_total, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/0,
                rs.d_conv_tmp, rs.d_batch_block_starts);
            d_attn_in = rs.d_conv_tmp;
            if (q_is_tr) quant_act(r, d_attn_in, spec.n_embd, M_total, q_is_vtq);
          } else {
            rmsnorm_and_quant(r, rs.d_x, lg.d_attn_norm, spec.n_embd, M_total, rs.d_x_norm, q_is_tr, q_is_vtq);
          }

          linear_prequant(r, lg.wq, d_attn_in, M_total, rs.d_q);
          if (lg.wkv.d_ptr != nullptr) {
            linear_prequant_2seg(r, lg.wkv, d_attn_in, M_total, rs.d_k_raw, lg.kv_local, rs.d_v_raw, lg.kv_local);
          } else {
            linear_prequant(r, lg.wk, d_attn_in, M_total, rs.d_k_raw);
            linear_prequant(r, lg.wv, d_attn_in, M_total, rs.d_v_raw);
          }

          const int32_t* d_slots = lg.is_sliding ? rs.d_slots_swa : nullptr;
          const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;
          const int prep_items = M_total * (lg.n_head_local + lg.n_head_kv_local);
          const int prep_grid = std::min(1024, (prep_items + 7) / 8);
          kern::gpu::launch_qkv_prep_and_cache_write<false>(
              rs.stream, prep_grid,
              rs.d_q, rs.d_k_raw, rs.d_v_raw,
              nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
              M_total, lg.n_head_local, lg.n_head_kv_local, spec.head_dim, /*rope_dim=*/spec.head_dim,
              spec.rope_base, /*rope_neox=*/true, /*rope_proportional=*/false, spec.rms_eps, /*norm_add_unit=*/false,
              /*k_eq_v=*/false, /*has_v_norm=*/false, lg.is_sliding, ring_or_cap,
              rs.d_positions, d_slots, lg.d_k_cache, lg.d_v_cache,
              nullptr, nullptr, nullptr, 0, 0,
              1.0f, 1.0f, 4.0f, 8192,
              rs.d_batch_slot_ids, lg.kv_cap_tokens);

          const uint32_t* layer_mask = lg.is_causal ? reinterpret_cast<const uint32_t*>(rs.d_row_idx) : rs.d_bidir_mask;
          const bool wo_fuse_vtq = df_is_vtq(lg.wo.type) && lg.wo.fitq_sp && rs.use_wmma_fp16 &&
                                   (rs.d_x_rot_f16 != nullptr) && (spec.head_dim == 128 || spec.head_dim == 256);
          const bool wo_fused = launch_df_flash_batch_attn(
              rs.stream, rs.d_q, lg.d_k_cache, lg.d_v_cache,
              M_total, lg.n_head_local, lg.n_head_kv_local, spec.head_dim, attn_scale,
              lg.is_sliding, lg.is_sliding ? spec.sliding_window : 0, ring_or_cap, lg.kv_cap_tokens,
              rs.d_positions, d_slots, layer_mask, rs.d_batch_slot_ids, rs.d_batch_prefix_lens, rs.d_attn_out,
              wo_fuse_vtq ? rs.d_x_rot_f16 : nullptr, /*write_attn_out=*/!wo_fuse_vtq);

          if (wo_fused) {
            linear_prequant(r, lg.wo, rs.d_attn_out, M_total, rs.d_proj_tmp);
          } else {
            linear_proj(r, lg.wo, rs.d_attn_out, M_total, rs.d_proj_tmp);
          }
          if (lg.has_attn_conv) {
            allreduce_ll16(r, rs.d_proj_tmp, nullptr, M_total, &rs.d_step_meta->tp_epoch, 2 * l);
            k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, rs.stream>>>(
                rs.d_proj_tmp, rs.d_conv_dyn, lg.d_attn_conv_base,
                M_total, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/1,
                rs.d_conv_tmp, rs.d_batch_block_starts);
            kern::gpu::k_sublayer_postnorm_residual<<<M_total, 256, 0, rs.stream>>>(
                rs.d_x, spec.n_embd, rs.d_conv_tmp, spec.n_embd, nullptr, 0,
                nullptr, nullptr, spec.n_embd, spec.rms_eps, false);
          } else {
            allreduce_ll16(r, rs.d_proj_tmp, rs.d_x, M_total, &rs.d_step_meta->tp_epoch, 2 * l);
          }

          const float* d_ffn_in = rs.d_x_norm;
          const uint32_t gu_t = lg.w_gate_up.d_ptr ? lg.w_gate_up.type : lg.ffn_gate.type;
          const bool gu_is_tr = df_is_trellis128(gu_t);
          const bool gu_is_vtq = df_is_vtq(gu_t);
          if (lg.has_ffn_conv) {
            const bool fproj_tr = df_is_trellis128(lg.w_ffn_conv_proj.type);
            const bool fproj_vtq = df_is_vtq(lg.w_ffn_conv_proj.type);
            rmsnorm_and_quant(r, rs.d_x, lg.d_ffn_norm, spec.n_embd, M_total, rs.d_x_norm, fproj_tr, fproj_vtq);
            linear_prequant(r, lg.w_ffn_conv_proj, rs.d_x_norm, M_total, rs.d_conv_dyn);
            k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, rs.stream>>>(
                rs.d_x_norm, rs.d_conv_dyn, lg.d_ffn_conv_base,
                M_total, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/0,
                rs.d_conv_tmp, rs.d_batch_block_starts);
            d_ffn_in = rs.d_conv_tmp;
            if (gu_is_tr) quant_act(r, d_ffn_in, spec.n_embd, M_total, gu_is_vtq);
          } else {
            rmsnorm_and_quant(r, rs.d_x, lg.d_ffn_norm, spec.n_embd, M_total, rs.d_x_norm, gu_is_tr, gu_is_vtq);
          }

          if (lg.w_gate_up.d_ptr != nullptr) {
            linear_prequant_2seg(r, lg.w_gate_up, d_ffn_in, M_total, rs.d_gate_buf, lg.ff_local, rs.d_up_buf, lg.ff_local);
          } else {
            linear_prequant(r, lg.ffn_gate, d_ffn_in, M_total, rs.d_gate_buf);
            linear_prequant(r, lg.ffn_up, d_ffn_in, M_total, rs.d_up_buf);
          }

          const bool down_is_tr = df_is_trellis128(lg.ffn_down.type);
          const bool down_is_vtq = df_is_vtq(lg.ffn_down.type);
          if (down_is_tr && (lg.ff_local % 128 == 0)) {
            kern::gpu::launch_glu_and_fitq_act(rs.stream, rs.d_gate_buf, rs.d_up_buf,
                                               M_total, lg.ff_local, /*is_geglu=*/false,
                                               /*d_h_opt=*/nullptr,
                                               rs.use_wmma_fp16 ? nullptr : rs.d_xq,
                                               nullptr, nullptr,
                                               rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                                               down_is_vtq);
            linear_prequant(r, lg.ffn_down, rs.d_gate_buf, M_total, rs.d_proj_tmp);
          } else {
            const int glu_tot = M_total * lg.ff_local;
            kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, rs.stream>>>(
                rs.d_gate_buf, rs.d_up_buf, glu_tot, /*is_geglu=*/false, rs.d_gate_buf);
            linear_proj(r, lg.ffn_down, rs.d_gate_buf, M_total, rs.d_proj_tmp);
          }

          if (lg.has_ffn_conv) {
            allreduce_ll16(r, rs.d_proj_tmp, nullptr, M_total, &rs.d_step_meta->tp_epoch, 2 * l + 1);
            k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, rs.stream>>>(
                rs.d_proj_tmp, rs.d_conv_dyn, lg.d_ffn_conv_base,
                M_total, spec.n_embd, spec.conv_kernel_size, spec.conv_group_size, /*stage=*/1,
                rs.d_conv_tmp, rs.d_batch_block_starts);
            kern::gpu::k_sublayer_postnorm_residual<<<M_total, 256, 0, rs.stream>>>(
                rs.d_x, spec.n_embd, rs.d_conv_tmp, spec.n_embd, nullptr, 0,
                nullptr, nullptr, spec.n_embd, spec.rms_eps, false);
          } else {
            allreduce_ll16(r, rs.d_proj_tmp, rs.d_x, M_total, &rs.d_step_meta->tp_epoch, 2 * l + 1);
          }
        }

        // Gather `n_draft_total` non-root rows -> Final Norm -> Sharded Target LM Head -> Zero-Fence NVLink TopK -> Grid-B Selector!
        const int g_elems = n_draft_total * spec.n_embd;
        k_gather_rows_f32<<<(g_elems + 255) / 256, 256, 0, rs.stream>>>(
            rs.d_x, rs.d_batch_draft_src_rows, n_draft_total, spec.n_embd, rs.d_proj_tmp);

        const bool head_tr = df_is_trellis128(head.type);
        const bool head_vtq = df_is_vtq(head.type);
        const bool sel_tr = (r == 0) && has_selector && df_is_trellis128(rs.w_sel_hidden.type);
        const bool sel_vtq = (r == 0) && has_selector && df_is_vtq(rs.w_sel_hidden.type);
        rmsnorm_and_quant(r, rs.d_proj_tmp, rs.d_output_norm, spec.n_embd, n_draft_total,
                          rs.d_x_norm, head_tr || sel_tr, head_tr ? head_vtq : sel_vtq);

        if (head.local_rows > 0) {
          kern::gpu::launch_dense_linear_cuda(rs.stream, head.type, head.d_weight, head.row_bytes,
                                              head.local_rows, spec.n_embd, rs.d_x_norm, spec.n_embd,
                                              rs.use_wmma_fp16 ? nullptr : rs.d_xq,
                                              nullptr, nullptr, n_draft_total, rs.d_logits, head.local_rows,
                                              /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                              rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                                              /*force_wmma_fp16=*/false,
                                              rs.d_w_unpack_scratch, rs.unpack_scratch_bytes,
                                              head.fitq_sp);
        }

        const int head_sync_id = 2 * spec.n_layer;
        if (use_sparse_prop) {
          if (head.local_rows > 0 && (spec.output_multiplier != 1.0f || spec.final_logit_softcap > 0.0f)) {
            const int ltot = n_draft_total * head.local_rows;
            k_scale_and_softcap_inplace<<<(ltot + 255) / 256, 256, 0, rs.stream>>>(
                rs.d_logits, ltot, spec.output_multiplier, spec.final_logit_softcap);
          }
          const int top_k = sparse_top_k;
          const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft_total));
          k_topk_stage1<<<s1_grid, 256, 0, rs.stream>>>(
              rs.d_logits, head.local_rows, top_k,
              rs.d_topk_s1_val, rs.d_topk_s1_idx, rs.d_topk_s1_lse, head.vocab_offset);
          k_topk_stage2<<<n_draft_total, 256, 0, rs.stream>>>(
              rs.d_topk_s1_val, rs.d_topk_s1_idx, rs.d_topk_s1_lse,
              top_k, rs.d_cand_unary, rs.d_cand_ids, /*out_row_mass=*/nullptr, rs.d_shard_lse);

          if (r > 0) {
            const int slot_r0 = r - 1;
            k_tpn_push_topk_shard<<<1, 256, 0, rs.stream>>>(
                rs.d_cand_unary, rs.d_cand_ids, rs.d_shard_lse,
                n_draft_total, top_k,
                rk[0].d_peer_cand_unary[slot_r0], rk[0].d_peer_cand_ids[slot_r0],
                rk[0].d_peer_lse[slot_r0], rk[0].d_peer_topk_seq[slot_r0],
                &rs.d_step_meta->tp_epoch, head_sync_id);
          } else {
            if (has_selector) {
              if (sel_tr && (!head_tr || head_vtq == sel_vtq)) {
                linear_prequant(0, rs.w_sel_hidden, rs.d_x_norm, n_draft_total, rs.d_sel_hidden);
              } else {
                linear_proj(0, rs.w_sel_hidden, rs.d_x_norm, n_draft_total, rs.d_sel_hidden);
              }
            }
            if (world == 4) {
              k_tpn_merge_topk_and_mass<3><<<n_draft_total, 32, 0, rs.stream>>>(
                  rs.d_cand_unary, rs.d_cand_ids, rs.d_shard_lse,
                  topk_peers, &rs.d_step_meta->tp_epoch, head_sync_id, rs.d_timeout_flag,
                  top_k, rs.d_row_mass);
            } else {
              k_tpn_merge_topk_and_mass<1><<<n_draft_total, 32, 0, rs.stream>>>(
                  rs.d_cand_unary, rs.d_cand_ids, rs.d_shard_lse,
                  topk_peers, &rs.d_step_meta->tp_epoch, head_sync_id, rs.d_timeout_flag,
                  top_k, rs.d_row_mass);
            }
            if (has_selector) {
              k_dflash2_selector_parallel_batch<<<B, 512, 0, rs.stream>>>(
                  rs.d_cand_unary, rs.d_cand_ids, rs.d_sel_hidden,
                  rs.w_sel_pred.d_ptr, rs.w_sel_pred.type, rs.w_sel_pred.row_bytes, rs.w_sel_pred.split_q8_256,
                  rs.w_sel_succ.d_ptr, rs.w_sel_succ.type, rs.w_sel_succ.row_bytes, rs.w_sel_succ.split_q8_256,
                  head.n_vocab, spec.selector_rank, top_k,
                  rs.d_batch_sel, rs.d_argmax, any_stochastic ? rs.d_cand_probs : nullptr);
            } else {
              k_dflash_v1_proposal_batch<<<B, 32, 0, rs.stream>>>(
                  rs.d_cand_unary, rs.d_cand_ids, head.n_vocab, top_k,
                  rs.d_batch_sel, rs.d_argmax, any_stochastic ? rs.d_cand_probs : nullptr);
            }
          }
        } else {
          kern::gpu::launch_logit_softcap_and_argmax(
              rs.stream, rs.d_logits, n_draft_total, head.local_rows,
              spec.final_logit_softcap, rs.d_argmax,
              spec.output_multiplier, need_scaled_v1,
              rs.d_argmax_pval, rs.d_argmax_pidx, rs.d_argmax_val);
          if (r > 0) {
            const int slot_r0 = r - 1;
            k_tpn_push_argmax_shard<<<1, 32, 0, rs.stream>>>(
                rs.d_argmax_val, rs.d_argmax, head.vocab_offset, n_draft_total,
                rk[0].d_peer_lse[slot_r0], rk[0].d_peer_cand_ids[slot_r0], rk[0].d_peer_topk_seq[slot_r0],
                &rs.d_step_meta->tp_epoch, head_sync_id);
          } else {
            if (world == 4) {
              k_tpn_merge_argmax_shard<3><<<1, 32, 0, rs.stream>>>(
                  rs.d_argmax_val, rs.d_argmax,
                  topk_peers, &rs.d_step_meta->tp_epoch, head_sync_id, rs.d_timeout_flag,
                  n_draft_total);
            } else {
              k_tpn_merge_argmax_shard<1><<<1, 32, 0, rs.stream>>>(
                  rs.d_argmax_val, rs.d_argmax,
                  topk_peers, &rs.d_step_meta->tp_epoch, head_sync_id, rs.d_timeout_flag,
                  n_draft_total);
            }
          }
        }
      };

      if (action == GraphAction::Replay) {
        AXD_DF_CK(cudaGraphLaunch(rs.batch_propose_graphs[static_cast<size_t>(graph_idx)].exec, rs.stream));
      } else if (action == GraphAction::CaptureAndLaunch) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        if (cudaStreamBeginCapture(rs.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
          emit_batch_gpu();
          if (cudaStreamEndCapture(rs.stream, &graph) == cudaSuccess && graph != nullptr) {
            if (cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0) != cudaSuccess) gexec = nullptr;
            (void)cudaGraphDestroy(graph);
          }
        }
        if (!gexec) {
          (void)cudaGetLastError();
          capture_failed.store(true, std::memory_order_release);
        }
        exec->host_barrier(r);
        if (!capture_failed.load(std::memory_order_acquire)) {
          rs.batch_propose_graphs[static_cast<size_t>(graph_idx)].exec = gexec;
          AXD_DF_CK(cudaGraphLaunch(gexec, rs.stream));
        } else {
          if (gexec) (void)cudaGraphExecDestroy(gexec);
          if (r == 0) cuda_graph_disabled = true;
          emit_batch_gpu();
        }
      } else {
        emit_batch_gpu();
      }

      if (r == 0) {
        if (draft_tokens_out) {
          AXD_DF_CK(cudaMemcpyAsync(rs.h_batch_draft_pin, rs.d_argmax,
                                    static_cast<size_t>(n_draft_total) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, rs.stream));
        }
        if (use_sparse_prop && sparse_cand_ids_out) {
          AXD_DF_CK(cudaMemcpyAsync(sparse_cand_ids_out, rs.d_cand_ids,
                                    static_cast<size_t>(n_draft_total * sparse_top_k) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, rs.stream));
        }
        if (use_sparse_prop && sparse_cand_probs_out && any_stochastic) {
          AXD_DF_CK(cudaMemcpyAsync(sparse_cand_probs_out, rs.d_cand_probs,
                                    static_cast<size_t>(n_draft_total * sparse_top_k) * sizeof(float),
                                    cudaMemcpyDeviceToHost, rs.stream));
        }
      }
      if (rs.d_timeout_flag && rs.h_timeout_pin) {
        AXD_DF_CK(cudaMemcpyAsync(rs.h_timeout_pin, rs.d_timeout_flag, sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, rs.stream));
      }
      AXD_DF_CK(cudaStreamSynchronize(rs.stream));
      rs.row_idx_event_pending = false;
    });

    check_and_handle_timeout("propose_batch");
    if (draft_tokens_out && rk[0].h_batch_draft_pin) {
      std::memcpy(draft_tokens_out, rk[0].h_batch_draft_pin, static_cast<size_t>(n_draft_total) * sizeof(int32_t));
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    last_prop_ms = ms;
    total_ms += ms;
    calls += 1;
  }
};

DFlashDrafter::DFlashDrafter(const vx::gguf::ModelFiles& mf,
                             engine::HybridDenseEngine& target,
                             int device,
                             int max_context,
                             int max_slots) {
  if (should_shard_dflash_tp(mf, target.tp_world(), target.tp_p2p_active()) &&
      target.tp_peer_device() >= 0 &&
      target.tp2_executor() != nullptr) {
    tp2_impl_ = std::make_unique<Tp2Impl>(mf, target, max_context, max_slots);
  } else {
    impl_ = std::make_unique<Impl>(mf, target, device, max_context, max_slots);
  }
}

DFlashDrafter::~DFlashDrafter() = default;

const DFlashSpec& DFlashDrafter::spec() const { return tp2_impl_ ? tp2_impl_->spec : impl_->spec; }
int DFlashDrafter::tp_world() const { return tp2_impl_ ? tp2_impl_->world : 1; }
int DFlashDrafter::max_slots() const { return tp2_impl_ ? tp2_impl_->num_slots : impl_->num_slots; }
int DFlashDrafter::block_size() const { return spec().block_size; }
bool DFlashDrafter::has_candidate_selector() const { return tp2_impl_ ? tp2_impl_->has_selector : impl_->has_selector; }
int DFlashDrafter::selector_top_k() const { return spec().selector_top_k; }
bool DFlashDrafter::has_sparse_proposal() const {
  return tp2_impl_ ? tp2_impl_->use_sparse_prop : impl_->use_sparse_prop;
}
int DFlashDrafter::proposal_top_k() const {
  if (!has_sparse_proposal()) return 0;
  return tp2_impl_ ? tp2_impl_->sparse_top_k : impl_->sparse_top_k;
}
int DFlashDrafter::committed_len() const { return tp2_impl_ ? tp2_impl_->committed_len : impl_->committed_len; }
int DFlashDrafter::committed_len_slot(int slot_id) const {
  if (tp2_impl_) {
    tp2_impl_->validate_slot_id(slot_id, "committed_len_slot");
    return tp2_impl_->slot_committed_len[static_cast<size_t>(slot_id)];
  }
  impl_->validate_slot_id(slot_id, "committed_len_slot");
  return impl_->slot_committed_len[static_cast<size_t>(slot_id)];
}
double DFlashDrafter::total_draft_ms() const { return tp2_impl_ ? tp2_impl_->total_ms : impl_->total_ms; }
double DFlashDrafter::last_propose_ms() const { return tp2_impl_ ? tp2_impl_->last_prop_ms : impl_->last_prop_ms; }
uint64_t DFlashDrafter::draft_calls() const { return tp2_impl_ ? tp2_impl_->calls : impl_->calls; }

void DFlashDrafter::reset_kv() {
  reset_kv_slot(0);
}

void DFlashDrafter::reset_kv_slot(int slot_id) {
  if (tp2_impl_) {
    tp2_impl_->validate_slot_id(slot_id, "reset_kv_slot");
    tp2_impl_->slot_committed_len[static_cast<size_t>(slot_id)] = 0;
    tp2_impl_->slot_max_committed[static_cast<size_t>(slot_id)] = 0;
    if (slot_id == 0) {
      tp2_impl_->committed_len = 0;
      tp2_impl_->max_committed_since_reset = 0;
    }
    return;
  }
  impl_->validate_slot_id(slot_id, "reset_kv_slot");
  impl_->slot_committed_len[static_cast<size_t>(slot_id)] = 0;
  impl_->slot_max_committed[static_cast<size_t>(slot_id)] = 0;
  if (slot_id == 0) {
    impl_->committed_len = 0;
    impl_->max_committed_since_reset = 0;
  }
}

void DFlashDrafter::reset_all_kv() {
  const int ns = max_slots();
  for (int s = 0; s < ns; ++s) reset_kv_slot(s);
}

void DFlashDrafter::truncate_kv(int new_len) {
  truncate_kv_slot(0, new_len);
}

void DFlashDrafter::truncate_kv_slot(int slot_id, int new_len) {
  if (tp2_impl_) {
    tp2_impl_->validate_slot_id(slot_id, "truncate_kv_slot");
    auto& cl = tp2_impl_->slot_committed_len[static_cast<size_t>(slot_id)];
    cl = std::clamp(new_len, 0, cl);
    if (slot_id == 0) tp2_impl_->committed_len = cl;
    return;
  }
  impl_->validate_slot_id(slot_id, "truncate_kv_slot");
  auto& cl = impl_->slot_committed_len[static_cast<size_t>(slot_id)];
  cl = std::clamp(new_len, 0, cl);
  if (slot_id == 0) impl_->committed_len = cl;
}

void DFlashDrafter::copy_kv_prefix_slot(int dst_slot, int src_slot, int num_tokens) {
  if (tp2_impl_) { tp2_impl_->copy_kv_prefix_slot(dst_slot, src_slot, num_tokens); return; }
  impl_->copy_kv_prefix_slot(dst_slot, src_slot, num_tokens);
}

bool DFlashDrafter::can_reuse_kv_prefix(int prefix_len) const {
  if (tp2_impl_) {
    if (prefix_len <= 0 || prefix_len > tp2_impl_->committed_len || prefix_len >= tp2_impl_->max_context) {
      return false;
    }
    for (int l = 0; l < tp2_impl_->spec.n_layer; ++l) {
      const auto& lg = tp2_impl_->rk[0].layers[static_cast<size_t>(l)];
      if (!lg.is_sliding) continue;
      const int overwritten_end = std::max(0, tp2_impl_->max_committed_since_reset - lg.swa_ring_cap);
      const int oldest_needed = std::max(0, prefix_len - tp2_impl_->spec.sliding_window + 1);
      if (overwritten_end > oldest_needed) return false;
    }
    return true;
  }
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
  ingest_contiguous_taps_slot(0, d_taps_bf16, start_pos, num_tokens);
}

void DFlashDrafter::ingest_contiguous_taps_slot(int slot_id, const uint16_t* d_taps_bf16, int start_pos, int num_tokens) {
  if (tp2_impl_) { tp2_impl_->ingest_contiguous_taps_slot(slot_id, d_taps_bf16, start_pos, num_tokens); return; }
  impl_->validate_slot_id(slot_id, "ingest_contiguous_taps_slot");
  if (!d_taps_bf16 || num_tokens <= 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  for (int off = 0; off < num_tokens; off += kIngestChunk) {
    const int chunk = std::min(kIngestChunk, num_tokens - off);
    impl_->ingest_chunk_internal(d_taps_bf16, nullptr, off, start_pos + off, chunk, slot_id);
  }
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  const int new_len = std::max(impl_->slot_committed_len[static_cast<size_t>(slot_id)], start_pos + num_tokens);
  impl_->slot_committed_len[static_cast<size_t>(slot_id)] = new_len;
  impl_->slot_max_committed[static_cast<size_t>(slot_id)] =
      std::max(impl_->slot_max_committed[static_cast<size_t>(slot_id)], new_len);
  if (slot_id == 0) {
    impl_->committed_len = new_len;
    impl_->max_committed_since_reset = impl_->slot_max_committed[0];
  }
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::ingest_indexed_taps(const uint16_t* d_taps_bf16,
                                        std::span<const int32_t> row_indices,
                                        int start_pos,
                                        bool sync_after) {
  if (tp2_impl_) { tp2_impl_->ingest_indexed_taps(d_taps_bf16, row_indices, start_pos, sync_after); return; }
  if (!d_taps_bf16 || row_indices.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const int total = static_cast<int>(row_indices.size());
  for (int off = 0; off < total; off += kIngestChunk) {
    const int chunk = std::min(kIngestChunk, total - off);
    impl_->ingest_chunk_internal(d_taps_bf16, row_indices.data() + off, 0, start_pos + off, chunk, 0);
  }
  if (sync_after) {
    AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
    impl_->row_idx_event_pending = false;
  }
  impl_->committed_len = start_pos + total;
  impl_->max_committed_since_reset = std::max(impl_->max_committed_since_reset, impl_->committed_len);
  impl_->slot_committed_len[0] = impl_->committed_len;
  impl_->slot_max_committed[0] = impl_->max_committed_since_reset;
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::ingest_batch_taps(const uint16_t* d_taps_bf16,
                                      std::span<const BatchTapIngestItem> items,
                                      bool sync_after) {
  if (tp2_impl_) { tp2_impl_->ingest_batch_taps(d_taps_bf16, items, sync_after); return; }
  if (!d_taps_bf16 || items.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const int total = static_cast<int>(items.size());
  std::vector<int32_t> row_idx(static_cast<size_t>(total));
  std::vector<int32_t> slot_arr(static_cast<size_t>(total));
  std::vector<int32_t> pos_arr(static_cast<size_t>(total));
  for (int i = 0; i < total; ++i) {
    impl_->validate_slot_id(items[static_cast<size_t>(i)].slot_id, "ingest_batch_taps");
    row_idx[static_cast<size_t>(i)] = items[static_cast<size_t>(i)].tap_row;
    slot_arr[static_cast<size_t>(i)] = items[static_cast<size_t>(i)].slot_id;
    pos_arr[static_cast<size_t>(i)] = items[static_cast<size_t>(i)].pos;
  }
  for (int off = 0; off < total; off += kIngestChunk) {
    const int chunk = std::min(kIngestChunk, total - off);
    impl_->ingest_chunk_internal(d_taps_bf16, row_idx.data() + off, 0, 0, chunk, 0,
                                 slot_arr.data() + off, pos_arr.data() + off);
  }
  if (sync_after) {
    AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
    impl_->row_idx_event_pending = false;
  }
  for (int i = 0; i < total; ++i) {
    const int sid = slot_arr[static_cast<size_t>(i)];
    const int nlen = pos_arr[static_cast<size_t>(i)] + 1;
    if (nlen > impl_->slot_committed_len[static_cast<size_t>(sid)]) {
      impl_->slot_committed_len[static_cast<size_t>(sid)] = nlen;
    }
    impl_->slot_max_committed[static_cast<size_t>(sid)] =
        std::max(impl_->slot_max_committed[static_cast<size_t>(sid)], impl_->slot_committed_len[static_cast<size_t>(sid)]);
  }
  impl_->committed_len = impl_->slot_committed_len[0];
  impl_->max_committed_since_reset = impl_->slot_max_committed[0];
  const auto t1 = std::chrono::steady_clock::now();
  impl_->total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void DFlashDrafter::propose_batch(std::span<const BatchDraftItem> reqs,
                                  int32_t* draft_tokens_out,
                                  int32_t* sparse_cand_ids_out,
                                  float* sparse_cand_probs_out) {
  if (tp2_impl_) {
    tp2_impl_->propose_batch(reqs, draft_tokens_out, sparse_cand_ids_out, sparse_cand_probs_out);
    return;
  }
  impl_->propose_batch(reqs, draft_tokens_out, sparse_cand_ids_out, sparse_cand_probs_out);
}

void DFlashDrafter::sync_stream() {
  if (tp2_impl_) { tp2_impl_->sync_stream(); return; }
  AXD_DF_CK(cudaSetDevice(impl_->device));
  AXD_DF_CK(cudaStreamSynchronize(impl_->stream));
  impl_->row_idx_event_pending = false;
}

void DFlashDrafter::propose_block(int32_t root_token,
                                  int verify_size,
                                  int32_t* draft_tokens_out,
                                  float* logits_out,
                                  float temperature,
                                  uint64_t rng_seed,
                                  int32_t* sparse_cand_ids_out,
                                  float* sparse_cand_probs_out,
                                  DFlashProposal* proposal_out,
                                  int max_draft_out) {
  if (tp2_impl_) {
    tp2_impl_->propose_block(root_token, verify_size, draft_tokens_out, logits_out,
                             temperature, rng_seed, sparse_cand_ids_out, sparse_cand_probs_out,
                             proposal_out, max_draft_out);
    return;
  }
  if (verify_size <= 1) return;
  const int q_len = std::min(verify_size, impl_->spec.block_size);
  const int n_draft_body = q_len - 1;
  const int n_draft = (max_draft_out > 0 && max_draft_out < n_draft_body) ? max_draft_out : n_draft_body;
  if (proposal_out && !impl_->use_sparse_prop) {
    vx::fail("DFlashDrafter::propose_block: proposal_out requires sparse proposal mode");
  }
  const auto t0 = std::chrono::steady_clock::now();
  AXD_DF_CK(cudaSetDevice(impl_->device));

  const auto& s = impl_->spec;
  if (q_len > engine::kMaxSpecWindow) {
    vx::fail("DFlashDrafter::propose_block: q_len={} exceeds kMaxSpecWindow={}", q_len, engine::kMaxSpecWindow);
  }
  const int start = impl_->committed_len;
  for (int l = 0; l < s.n_layer; ++l) {
    const auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (!lg.is_sliding) {
      if (start < 0 || start + q_len > lg.kv_cap_tokens) {
        vx::fail("DFlashDrafter::propose_block: context overflow on layer {} (committed_len={} + q_len={} > kv_cap_tokens={})",
                 l, start, q_len, lg.kv_cap_tokens);
      }
    } else if (lg.swa_ring_cap + q_len > lg.kv_cap_tokens) {
      vx::fail("DFlashDrafter::propose_block: SWA scratch overflow on layer {} (swa_ring_cap={} + q_len={} > kv_cap_tokens={})",
               l, lg.swa_ring_cap, q_len, lg.kv_cap_tokens);
    }
  }

  // 1) Stage root token embedding & dynamic step metadata into pinned buffers BEFORE CUDA Graph launch:
  impl_->target.dequant_token_embedding(root_token, impl_->h_root_embd_pin, impl_->eff_embd_scale);
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_x, impl_->h_root_embd_pin,
                            static_cast<size_t>(s.n_embd) * sizeof(float),
                            cudaMemcpyHostToDevice, impl_->stream));

  int swa_ring = std::max(s.sliding_window, 512);
  for (const auto& lg : impl_->layers) {
    if (lg.is_sliding) {
      swa_ring = lg.swa_ring_cap;
      break;
    }
  }
  const uint32_t full_mask = (q_len >= 32) ? 0xFFFFFFFFu : ((1u << q_len) - 1u);
  for (int m = 0; m < q_len; ++m) {
    impl_->h_pos_pin[m] = start + m;
    impl_->h_swa_slots_pin[m] = swa_ring + m;
    impl_->h_bidir_pin[m] = full_mask;
  }
  impl_->h_step_meta_pin->prefix_len = start;
  impl_->h_step_meta_pin->root_token = root_token;
  impl_->h_step_meta_pin->temperature = temperature;
  impl_->h_step_meta_pin->rng_seed = rng_seed;

  AXD_DF_CK(cudaMemcpyAsync(impl_->d_positions, impl_->h_pos_pin, q_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_slots_swa, impl_->h_swa_slots_pin, q_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_bidir_mask, impl_->h_bidir_pin, q_len * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, impl_->stream));
  AXD_DF_CK(cudaMemcpyAsync(impl_->d_step_meta, impl_->h_step_meta_pin, sizeof(DFlashStepMeta),
                            cudaMemcpyHostToDevice, impl_->stream));

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
  const int conv_blocks = (q_len * s.n_embd + 255) / 256;
  const bool stochastic = (temperature > 0.0f);
  const bool want_prop = (proposal_out != nullptr);
  const bool want_logits = (logits_out != nullptr);
  const auto head = impl_->target.shared_output_head();

  auto emit_propose_gpu = [&]() {
    const int mask_elems = n_draft_body * s.n_embd;
    k_fill_mask_embeddings<<<(mask_elems + 255) / 256, 256, 0, impl_->stream>>>(
        impl_->d_mask_embd, s.n_embd, n_draft_body, impl_->d_x + s.n_embd);

    // 2) Run 5 DFlash / DFlash-2 Decoder Layers
    for (int l = 0; l < s.n_layer; ++l) {
      auto& lg = impl_->layers[static_cast<size_t>(l)];

      // ---- Attention Sub-Layer (+ optional DFlash-2 `attention_conv` prepare/finish) ----
      const float* d_attn_in = impl_->d_x_norm;
      const bool q_is_tr = df_is_trellis128(lg.wq.type);
      const bool q_is_vtq = df_is_vtq(lg.wq.type);
      if (lg.has_attn_conv) {
        const bool cproj_tr = df_is_trellis128(lg.w_attn_conv_proj.type);
        const bool cproj_vtq = df_is_vtq(lg.w_attn_conv_proj.type);
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_attn_norm, s.n_embd, q_len, impl_->d_x_norm, cproj_tr, cproj_vtq);
        impl_->linear_prequant(lg.w_attn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn);
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_attn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
            impl_->d_conv_tmp);
        d_attn_in = impl_->d_conv_tmp;
        if (q_is_tr) impl_->quant_act(d_attn_in, s.n_embd, q_len, q_is_vtq);
      } else {
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_attn_norm, s.n_embd, q_len, impl_->d_x_norm, q_is_tr, q_is_vtq);
      }

      impl_->linear_prequant(lg.wq, d_attn_in, q_len, impl_->d_q);
      if (lg.wkv.d_ptr != nullptr) {
        impl_->linear_prequant_2seg(lg.wkv, d_attn_in, q_len, impl_->d_k_raw, s.kv_dim(), impl_->d_v_raw, s.kv_dim());
      } else {
        impl_->linear_prequant(lg.wk, d_attn_in, q_len, impl_->d_k_raw);
        impl_->linear_prequant(lg.wv, d_attn_in, q_len, impl_->d_v_raw);
      }

      const int32_t* d_slots = lg.is_sliding ? impl_->d_slots_swa : nullptr;
      const int ring_or_cap = lg.is_sliding ? lg.swa_ring_cap : lg.kv_cap_tokens;

      const int prep_items = q_len * (s.n_head + s.n_head_kv);
      const int prep_grid = std::min(1024, (prep_items + 7) / 8);
      kern::gpu::launch_qkv_prep_and_cache_write<false>(
          impl_->stream, prep_grid,
          impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
          nullptr, nullptr, nullptr, lg.d_q_norm, lg.d_k_norm,
          q_len, s.n_head, s.n_head_kv, s.head_dim, /*rope_dim=*/s.head_dim,
          s.rope_base, /*rope_neox=*/true, /*rope_proportional=*/false, s.rms_eps, /*norm_add_unit=*/false,
          /*k_eq_v=*/false, /*has_v_norm=*/false, lg.is_sliding, ring_or_cap,
          impl_->d_positions, d_slots, lg.d_k_cache, lg.d_v_cache);

      const bool wo_fuse_vtq = df_is_vtq(lg.wo.type) && lg.wo.fitq_sp && impl_->use_wmma_fp16 &&
                               (impl_->d_x_rot_f16 != nullptr) && (s.head_dim == 128 || s.head_dim == 256);
      const bool wo_fused = kern::gpu::launch_flash_attention<false>(
          impl_->stream,
          impl_->d_q, lg.d_k_cache, lg.d_v_cache,
          q_len, /*prefix_len=*/0, s.n_head, s.n_head_kv, s.head_dim,
          attn_scale, /*softcap=*/0.0f,
          lg.is_sliding, lg.is_sliding ? s.sliding_window : 0, ring_or_cap,
          impl_->d_positions, d_slots,
          lg.is_causal ? nullptr : impl_->d_bidir_mask,
          impl_->d_attn_out,
          nullptr, nullptr,
          &impl_->d_step_meta->prefix_len,
          nullptr, 0, 0,
          wo_fuse_vtq ? impl_->d_x_rot_f16 : nullptr, /*write_attn_out=*/!wo_fuse_vtq);

      if (wo_fused) {
        impl_->linear_prequant(lg.wo, impl_->d_attn_out, q_len, impl_->d_proj_tmp);
      } else {
        impl_->linear_proj(lg.wo, impl_->d_attn_out, q_len, impl_->d_proj_tmp);
      }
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
      const float* d_ffn_in = impl_->d_x_norm;
      const uint32_t gu_t = lg.w_gate_up.d_ptr ? lg.w_gate_up.type : lg.ffn_gate.type;
      const bool gu_is_tr = df_is_trellis128(gu_t);
      const bool gu_is_vtq = df_is_vtq(gu_t);
      if (lg.has_ffn_conv) {
        const bool fproj_tr = df_is_trellis128(lg.w_ffn_conv_proj.type);
        const bool fproj_vtq = df_is_vtq(lg.w_ffn_conv_proj.type);
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_ffn_norm, s.n_embd, q_len, impl_->d_x_norm, fproj_tr, fproj_vtq);
        impl_->linear_prequant(lg.w_ffn_conv_proj, impl_->d_x_norm, q_len, impl_->d_conv_dyn);
        k_grouped_dynamic_causal_conv<<<conv_blocks, 256, 0, impl_->stream>>>(
            impl_->d_x_norm, impl_->d_conv_dyn, lg.d_ffn_conv_base,
            q_len, s.n_embd, s.conv_kernel_size, s.conv_group_size, /*stage=*/0,
            impl_->d_conv_tmp);
        d_ffn_in = impl_->d_conv_tmp;
        if (gu_is_tr) impl_->quant_act(d_ffn_in, s.n_embd, q_len, gu_is_vtq);
      } else {
        impl_->rmsnorm_and_quant(impl_->d_x, lg.d_ffn_norm, s.n_embd, q_len, impl_->d_x_norm, gu_is_tr, gu_is_vtq);
      }

      if (lg.w_gate_up.d_ptr != nullptr) {
        impl_->linear_prequant_2seg(lg.w_gate_up, d_ffn_in, q_len, impl_->d_gate_buf, s.n_ff, impl_->d_up_buf, s.n_ff);
      } else {
        impl_->linear_prequant(lg.ffn_gate, d_ffn_in, q_len, impl_->d_gate_buf);
        impl_->linear_prequant(lg.ffn_up, d_ffn_in, q_len, impl_->d_up_buf);
      }

      const bool down_is_tr = df_is_trellis128(lg.ffn_down.type);
      const bool down_is_vtq = df_is_vtq(lg.ffn_down.type);
      if (down_is_tr && (s.n_ff % 128 == 0)) {
        kern::gpu::launch_glu_and_fitq_act(impl_->stream, impl_->d_gate_buf, impl_->d_up_buf,
                                           q_len, s.n_ff, /*is_geglu=*/false,
                                           /*d_h_opt=*/nullptr,
                                           impl_->use_wmma_fp16 ? nullptr : impl_->d_xq,
                                           nullptr, nullptr,
                                           impl_->use_wmma_fp16 ? impl_->d_x_rot_f16 : nullptr,
                                           down_is_vtq);
        impl_->linear_prequant(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_proj_tmp);
      } else {
        const int glu_tot = q_len * s.n_ff;
        kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, impl_->stream>>>(
            impl_->d_gate_buf, impl_->d_up_buf, glu_tot, /*is_geglu=*/false, impl_->d_gate_buf);
        impl_->linear_proj(lg.ffn_down, impl_->d_gate_buf, q_len, impl_->d_proj_tmp);
      }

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

    // 3) Final `dflash.norm` + FWHT128/2x64 on rows `1 .. q_len - 1` -> Shared Target LM Head (+ `w_sel_hidden`)
    const bool head_tr = df_is_trellis128(head.type);
    const bool head_vtq = df_is_vtq(head.type);
    const bool sel_tr = impl_->has_selector && df_is_trellis128(impl_->w_sel_hidden.type);
    const bool sel_vtq = impl_->has_selector && df_is_vtq(impl_->w_sel_hidden.type);
    impl_->rmsnorm_and_quant(impl_->d_x + s.n_embd, impl_->d_output_norm, s.n_embd, n_draft,
                             impl_->d_x_norm, head_tr || sel_tr, head_tr ? head_vtq : sel_vtq);

    kern::gpu::launch_dense_linear_cuda(impl_->stream, head.type, head.d_weight, head.row_bytes,
                                        head.n_vocab, s.n_embd, impl_->d_x_norm, s.n_embd,
                                        impl_->use_wmma_fp16 ? nullptr : impl_->d_xq,
                                        nullptr, nullptr, n_draft, impl_->d_logits, head.n_vocab,
                                        /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                        impl_->use_wmma_fp16 ? impl_->d_x_rot_f16 : nullptr,
                                        /*force_wmma_fp16=*/false,
                                        impl_->d_w_unpack_scratch, impl_->unpack_scratch_bytes,
                                        head.fitq_sp);

    if (impl_->use_sparse_prop) {
      if (impl_->has_selector) {
        if (sel_tr && (!head_tr || head_vtq == sel_vtq)) {
          impl_->linear_prequant(impl_->w_sel_hidden, impl_->d_x_norm, n_draft, impl_->d_sel_hidden);
        } else {
          impl_->linear_proj(impl_->w_sel_hidden, impl_->d_x_norm, n_draft, impl_->d_sel_hidden);
        }
      }

      if (s.output_multiplier != 1.0f || s.final_logit_softcap > 0.0f) {
        const int ltot = n_draft * head.n_vocab;
        k_scale_and_softcap_inplace<<<(ltot + 255) / 256, 256, 0, impl_->stream>>>(
            impl_->d_logits, ltot, s.output_multiplier, s.final_logit_softcap);
      }
      const int top_k = impl_->sparse_top_k;
      const dim3 s1_grid(static_cast<unsigned>(kTopKChunks), static_cast<unsigned>(n_draft));
      k_topk_stage1<<<s1_grid, 256, 0, impl_->stream>>>(
          impl_->d_logits, head.n_vocab, top_k,
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse);
      k_topk_stage2<<<n_draft, 256, 0, impl_->stream>>>(
          impl_->d_topk_s1_val, impl_->d_topk_s1_idx, impl_->d_topk_s1_lse,
          top_k, impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass);

      if (impl_->has_selector) {
        k_dflash2_selector_parallel<<<1, 512, 0, impl_->stream>>>(
            impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass, impl_->d_sel_hidden,
            impl_->w_sel_pred.d_ptr, impl_->w_sel_pred.type, impl_->w_sel_pred.row_bytes, impl_->w_sel_pred.split_q8_256,
            impl_->w_sel_succ.d_ptr, impl_->w_sel_succ.type, impl_->w_sel_succ.row_bytes, impl_->w_sel_succ.split_q8_256,
            head.n_vocab, n_draft, s.selector_rank, top_k,
            0, 0.0f, 0ULL,
            impl_->d_argmax,
            stochastic ? impl_->d_cand_probs : nullptr,
            want_prop ? impl_->d_proposal : nullptr,
            impl_->d_step_meta);
      } else {
        k_dflash_v1_proposal<<<1, 32, 0, impl_->stream>>>(
            impl_->d_cand_unary, impl_->d_cand_ids, impl_->d_row_mass,
            head.n_vocab, n_draft, top_k,
            impl_->d_argmax,
            stochastic ? impl_->d_cand_probs : nullptr,
            want_prop ? impl_->d_proposal : nullptr,
            impl_->d_step_meta);
      }
    } else {
      kern::gpu::launch_logit_softcap_and_argmax(impl_->stream, impl_->d_logits, n_draft, head.n_vocab,
                                                 s.final_logit_softcap, impl_->d_argmax,
                                                 s.output_multiplier, /*need_scaled_logits=*/want_logits);
    }
  };

  bool launched_graph = false;
  if (!impl_->cuda_graph_disabled) {
    DFlashGraphKey key{q_len, n_draft, static_cast<uint8_t>(stochastic ? 1 : 0),
                       static_cast<uint8_t>(want_prop ? 1 : 0),
                       static_cast<uint8_t>(want_logits ? 1 : 0)};
    DFlashGraphEntry* entry = nullptr;
    for (auto& g : impl_->propose_graphs) {
      if (g.key == key) { entry = &g; break; }
    }
    if (!entry && impl_->propose_graphs.size() < 16) {
      impl_->propose_graphs.push_back(DFlashGraphEntry{key, 0, nullptr});
      entry = &impl_->propose_graphs.back();
    }
    if (entry) {
      if (entry->exec) {
        AXD_DF_CK(cudaGraphLaunch(entry->exec, impl_->stream));
        launched_graph = true;
      } else if (entry->seen == 0) {
        entry->seen = 1;
        emit_propose_gpu();
        launched_graph = true;
      } else {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(impl_->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
          emit_propose_gpu();
          if (cudaStreamEndCapture(impl_->stream, &graph) == cudaSuccess && graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
              entry->exec = exec;
              (void)cudaGraphDestroy(graph);
              AXD_DF_CK(cudaGraphLaunch(entry->exec, impl_->stream));
              launched_graph = true;
            } else {
              (void)cudaGraphDestroy(graph);
            }
          }
        }
        if (!launched_graph) {
          (void)cudaGetLastError();
          impl_->cuda_graph_disabled = true;
        }
      }
    }
  }
  if (!launched_graph) emit_propose_gpu();

  if (impl_->use_sparse_prop) {
    const int top_k = impl_->sparse_top_k;
    if (proposal_out) {
      AXD_DF_CK(cudaMemcpyAsync(impl_->h_proposal_pin, impl_->d_proposal,
                                sizeof(DFlashProposal), cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (sparse_cand_ids_out) {
      AXD_DF_CK(cudaMemcpyAsync(sparse_cand_ids_out, impl_->d_cand_ids,
                                static_cast<size_t>(n_draft * top_k) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (sparse_cand_probs_out && stochastic) {
      AXD_DF_CK(cudaMemcpyAsync(sparse_cand_probs_out, impl_->d_cand_probs,
                                static_cast<size_t>(n_draft * top_k) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->stream));
    }
  }

  if (draft_tokens_out && !proposal_out) {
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
  impl_->row_idx_event_pending = false;

  if (proposal_out) {
    *proposal_out = *impl_->h_proposal_pin;
    if (draft_tokens_out) {
      std::memcpy(draft_tokens_out, proposal_out->toks, static_cast<size_t>(n_draft) * sizeof(int32_t));
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  impl_->last_prop_ms = ms;
  impl_->total_ms += ms;
  impl_->calls += 1;
}

}  // namespace axd::spec
