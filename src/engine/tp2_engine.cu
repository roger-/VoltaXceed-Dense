#include "engine/tp2_engine.h"
#include "engine/tp2_executor.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/error.h"
#include "kern/fitq_sp.cuh"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_tp2_nvlink.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "probe/probe.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/vtq.h"

namespace axd::engine {

namespace {

#define AXD_TP2_CK(call)                                                                         \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("TP2 CUDA error at {}:{}: {} ({})", __FILE__, __LINE__, cudaGetErrorString(err__),\
               static_cast<int>(err__));                                                         \
    }                                                                                            \
  } while (0)

inline constexpr bool is_vtq_type(uint32_t t) {
  return vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool is_trellis128_type(uint32_t t) {
  return vx::quant::fitq::is_fitq(static_cast<int>(t)) || vx::quant::vtq::is_vtq(static_cast<int>(t));
}

struct Tp2DeviceArena {
  uint8_t* base = nullptr;
  size_t total = 0;
  size_t cursor = 0;
  int dev = -1;

  Tp2DeviceArena() = default;
  ~Tp2DeviceArena() { free_all(); }
  Tp2DeviceArena(const Tp2DeviceArena&) = delete;
  Tp2DeviceArena& operator=(const Tp2DeviceArena&) = delete;

  static inline size_t align256(size_t n) { return (n + 255ull) & ~size_t(255); }
  void reserve(size_t n) {
    if (n > 0) total += align256(n);
  }
  void alloc(bool zero_all) {
    if (total == 0) return;
    (void)cudaGetDevice(&dev);
    AXD_TP2_CK(cudaMalloc(&base, total));
    if (zero_all) AXD_TP2_CK(cudaMemset(base, 0, total));
    cursor = 0;
  }
  uint8_t* take(size_t n) {
    if (n == 0) return nullptr;
    const size_t step = align256(n);
    if (cursor + step > total) {
      vx::fail("Tp2DenseEngine DeviceArena overflow ({} + {} > {})", cursor, step, total);
    }
    uint8_t* p = base + cursor;
    cursor += step;
    return p;
  }
  void free_all() {
    if (base) {
      int prev_dev = -1;
      if (dev >= 0) {
        (void)cudaGetDevice(&prev_dev);
        if (prev_dev != dev) (void)cudaSetDevice(dev);
      }
      (void)cudaFree(base);
      if (dev >= 0 && prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);
      base = nullptr;
    }
    total = cursor = 0;
    dev = -1;
  }
};

void* cuda_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_TP2_CK(cudaMalloc(&p, nbytes + 64));
  AXD_TP2_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

float* upload_fp32_slice(const std::vector<float>& v, size_t off = 0, size_t len = 0, Tp2DeviceArena* arena = nullptr) {
  if (v.empty()) return nullptr;
  const size_t n = (len > 0) ? len : (v.size() - off);
  if (n == 0 || off + n > v.size()) return nullptr;
  const size_t bytes = n * sizeof(float);
  void* d = nullptr;
  if (arena) {
    d = arena->take(bytes);
  } else {
    AXD_TP2_CK(cudaMalloc(&d, bytes));
  }
  AXD_TP2_CK(cudaMemcpy(d, v.data() + off, bytes, cudaMemcpyHostToDevice));
  return static_cast<float*>(d);
}

uint8_t* upload_raw_rows(const uint8_t* src, size_t bytes, Tp2DeviceArena* arena = nullptr) {
  if (!src || bytes == 0) return nullptr;
  uint8_t* d = nullptr;
  if (arena) {
    d = arena->take(bytes + 64);
    AXD_TP2_CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
    AXD_TP2_CK(cudaMemset(d + bytes, 0, 64));
  } else {
    d = static_cast<uint8_t*>(cuda_alloc_padded(bytes));
    AXD_TP2_CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
  }
  return d;
}

uint8_t* upload_fitq_sp_concat(uint32_t type,
                               std::span<const std::pair<const uint8_t*, int>> segs,
                               size_t src_rb,
                               int ncols,
                               bool& out_is_sp,
                               Tp2DeviceArena* arena = nullptr) {
  int total_rows = 0;
  for (const auto& sg : segs) total_rows += sg.second;
  if (total_rows <= 0 || src_rb == 0) {
    out_is_sp = false;
    return nullptr;
  }
  const size_t total_bytes = static_cast<size_t>(total_rows) * src_rb;
  std::vector<uint8_t> host_buf(total_bytes);
  if (vx::quant::fitq::is_fitq(static_cast<int>(type)) && (ncols % 128 == 0)) {
    kern::fitq_sp::pack_fitq_concat_sp(type, segs, src_rb, host_buf.data(), ncols / 128);
    out_is_sp = true;
  } else if (is_vtq_type(type) && (ncols % 128 == 0)) {
    kern::vtq_gpu::pack_vtq_concat_qp(type, segs, src_rb, host_buf.data(), ncols / 128);
    out_is_sp = true;
  } else {
    size_t off = 0;
    for (const auto& sg : segs) {
      if (sg.first && sg.second > 0) {
        const size_t nb = static_cast<size_t>(sg.second) * src_rb;
        std::memcpy(host_buf.data() + off, sg.first, nb);
        off += nb;
      }
    }
    out_is_sp = false;
  }
  return upload_raw_rows(host_buf.data(), total_bytes, arena);
}

uint8_t* upload_fitq_sp_matrix(uint32_t type,
                               const uint8_t* src,
                               int nrows,
                               size_t src_rb,
                               int ncols,
                               bool& out_is_sp,
                               Tp2DeviceArena* arena = nullptr) {
  const std::pair<const uint8_t*, int> one{src, nrows};
  return upload_fitq_sp_concat(type, std::span<const std::pair<const uint8_t*, int>>(&one, 1), src_rb, ncols, out_is_sp, arena);
}

struct alignas(16) Tp2StepMeta {
  int32_t prefix_before;
  uint32_t tp_epoch;
  int32_t pad[2];
  int32_t positions[kMaxSpecWindow];
  int32_t slots_glob[kMaxSpecWindow];
  uint32_t tree_mask[kMaxSpecWindow];
  int32_t batch_slot_ids[kMaxSpecWindow];
};

struct Tp2GraphKey {
  int M = 0;
  uint8_t has_slots_swa = 0;
  uint8_t has_slots_glob = 0;
  uint8_t has_tree_mask = 0;
  uint8_t is_batch_decode = 0;
  uint8_t last_token_logits_only = 0;
  uint8_t need_host_logits = 0;
  uint8_t want_top20 = 0;
  uint8_t has_taps = 0;
  uint8_t vtq_gpu_embd = 0;
  uint8_t skip_lm_head = 0;
  bool operator==(const Tp2GraphKey& o) const = default;
};

struct Tp2GraphEntry {
  Tp2GraphKey key;
  int seen = 0;
  cudaGraphExec_t exec = nullptr;
};

struct Tp2LayerKvCommitDesc {
  void* d_k = nullptr;
  void* d_v = nullptr;
  __half* d_ks = nullptr;
  __half* d_vs = nullptr;
  int kv_dim = 0;
  int n_head_kv = 0;
  int swa_ring_cap = 0;
  int is_sliding = 0;
};

struct Tp2TreeCommitPlan32 {
  int32_t src_swa_node[kMaxSpecWindow];
  int32_t src_glob[kMaxSpecWindow];
  int32_t dst_glob[kMaxSpecWindow];
  int seq_base = 0;
};

struct Tp2LoraGpuPair {
  float* d_a = nullptr;  // [rank, local_in_dim]
  float* d_b = nullptr;  // [local_out_dim, rank]
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 1.0f;
};

inline size_t tp2_kv_row_bytes(int kv_dim, int kv_fmt) {
  if (kv_fmt == kern::gpu::kKvFmtQ4Fwht) return static_cast<size_t>(kv_dim >> 1);
  if (kv_fmt == kern::gpu::kKvFmtInt8) return static_cast<size_t>(kv_dim);
  return static_cast<size_t>(kv_dim) * sizeof(__half);
}

static float* upload_fp32_raw(const float* src, size_t n) {
  if (!src || n == 0) return nullptr;
  void* d = nullptr;
  AXD_TP2_CK(cudaMalloc(&d, n * sizeof(float)));
  AXD_TP2_CK(cudaMemcpy(d, src, n * sizeof(float), cudaMemcpyHostToDevice));
  return static_cast<float*>(d);
}

template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_tp2_commit_kv_all_layers(
    const Tp2LayerKvCommitDesc* __restrict__ layers,
    Tp2TreeCommitPlan32 plan,
    int K) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const Tp2LayerKvCommitDesc d = layers[l];

  if constexpr (KV_FMT == kern::gpu::kKvFmtQ4Fwht) {
    const int kv_bytes = d.kv_dim >> 1;
    uint8_t* kc = static_cast<uint8_t*>(d.d_k);
    uint8_t* vc = static_cast<uint8_t*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? (d.swa_ring_cap + plan.src_swa_node[step]) : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : plan.dst_glob[step];
      if (src_slot == dst_slot) continue;
      if (idx < kv_bytes) {
        kc[static_cast<size_t>(dst_slot) * kv_bytes + idx] = kc[static_cast<size_t>(src_slot) * kv_bytes + idx];
        vc[static_cast<size_t>(dst_slot) * kv_bytes + idx] = vc[static_cast<size_t>(src_slot) * kv_bytes + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_ks[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] =
            d.d_ks[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
        d.d_vs[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] =
            d.d_vs[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
      }
    }
  } else if constexpr (KV_FMT == kern::gpu::kKvFmtInt8) {
    int8_t* kc = static_cast<int8_t*>(d.d_k);
    int8_t* vc = static_cast<int8_t*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? (d.swa_ring_cap + plan.src_swa_node[step]) : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : plan.dst_glob[step];
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
        vc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_ks[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] =
            d.d_ks[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
        d.d_vs[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] =
            d.d_vs[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
      }
    }
  } else {
    __half* kc = static_cast<__half*>(d.d_k);
    __half* vc = static_cast<__half*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? (d.swa_ring_cap + plan.src_swa_node[step]) : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : plan.dst_glob[step];
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
        vc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
      }
    }
  }
}

static __global__ void __launch_bounds__(256) k_tp2_pack_layer_tap_bf16(
    const float* __restrict__ d_x, int n_embd, int M,
    int tap_slot, int num_taps, uint16_t* __restrict__ d_tap_bf16) {
  const int total = M * n_embd;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int m = idx / n_embd;
    const int c = idx - m * n_embd;
    const uint32_t u = __float_as_uint(d_x[idx]);
    const uint16_t bf = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                            ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                            : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    const size_t dst_off = (static_cast<size_t>(m) * num_taps + tap_slot) * n_embd + c;
    d_tap_bf16[dst_off] = bf;
  }
}

// Multi-CTA (8 x 256 = 2048 threads) bidirectional 64-bit scalar `.relaxed.sys.u64` P2P link stress probe.
// Catches cross-root-complex BAR1 credit deadlocks cleanly within 150 ms while verifying NVLink & PIX switch P2P in <0.5 ms!
static __global__ void __launch_bounds__(256) k_tpn_u64_link_probe(
    uint64_t* __restrict__ peer_inbox,
    const uint64_t* __restrict__ my_inbox,
    uint32_t send_payload,
    uint32_t send_seq,
    uint32_t expect_payload,
    uint32_t expect_seq,
    uint32_t* __restrict__ out_ok_count) {
  const uint32_t tid = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
  kern::tp2::tp2_st_u64_rlx_sys(peer_inbox + tid, kern::tp2::tp2_pack_u64(send_payload ^ tid, send_seq));
  const unsigned long long t_end = kern::tp2::tp2_gtime() + 150ull * 1000 * 1000;  // 150 ms max probe timeout
  uint64_t rv = 0ull;
  uint32_t spins = 0;
  while (static_cast<uint32_t>((rv = kern::tp2::tp2_ld_u64_rlx_sys(my_inbox + tid)) >> 32) != expect_seq) {
    kern::tp2::tp2_nanosleep(16);
    if ((++spins & 4095u) == 0u && kern::tp2::tp2_gtime() > t_end) {
      return;
    }
  }
  if (static_cast<uint32_t>(rv) == (expect_payload ^ tid)) {
    atomicAdd(out_ok_count, 1u);
  }
}

// Parallel AVX2 + F16C canonical host bulk reducer for non-P2P `HostMailboxLl8` prefill (`W in {2, 4}`).
// Each rank reduces its disjoint row slice `[row_lo, row_hi)` in canonical global rank order `0..world-1`.
inline void host_reduce_bulk_rows_fp16(
    const void* const* src_tx_pins,
    int world,
    int n_rows,
    int D,
    int row_lo,
    int row_hi,
    void* dst_sum_pin,
    float* row_tmp) {
  auto* dst_h16 = static_cast<uint16_t*>(dst_sum_pin);
  auto* dst_sc = reinterpret_cast<float*>(dst_h16 + static_cast<size_t>(n_rows) * static_cast<size_t>(D));
  const uint16_t* src_h16[kMaxTpWorld] = {};
  const float* src_sc[kMaxTpWorld] = {};
  for (int sr = 0; sr < world; ++sr) {
    src_h16[sr] = static_cast<const uint16_t*>(src_tx_pins[sr]);
    src_sc[sr] = reinterpret_cast<const float*>(src_h16[sr] + static_cast<size_t>(n_rows) * static_cast<size_t>(D));
  }

  for (int row = row_lo; row < row_hi; ++row) {
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    float sc_r[kMaxTpWorld] = {};
    bool all_unit_sc = true;
    for (int sr = 0; sr < world; ++sr) {
      sc_r[sr] = src_sc[sr][row];
      if (sc_r[sr] != 1.0f) all_unit_sc = false;
    }
    float amax = 0.0f;
    int c = 0;
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    if (all_unit_sc) {
      for (; c + 8 <= D; c += 8) {
        __m256 acc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_h16[0] + row_off + c)));
        for (int sr = 1; sr < world; ++sr) {
          const __m256 v =
              _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_h16[sr] + row_off + c)));
          acc = _mm256_add_ps(acc, v);
        }
        _mm256_storeu_ps(row_tmp + c, acc);
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, acc));
      }
    } else {
      __m256 vsc[kMaxTpWorld];
      for (int sr = 0; sr < world; ++sr) vsc[sr] = _mm256_set1_ps(sc_r[sr]);
      for (; c + 8 <= D; c += 8) {
        __m256 acc = _mm256_mul_ps(
            _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_h16[0] + row_off + c))),
            vsc[0]);
        for (int sr = 1; sr < world; ++sr) {
          const __m256 v = _mm256_mul_ps(
              _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_h16[sr] + row_off + c))),
              vsc[sr]);
          acc = _mm256_add_ps(acc, v);
        }
        _mm256_storeu_ps(row_tmp + c, acc);
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, acc));
      }
    }
    alignas(32) float max8[8];
    _mm256_store_ps(max8, vmax);
    for (int k = 0; k < 8; ++k) amax = std::max(amax, max8[k]);
#endif
    for (; c < D; ++c) {
      float acc = vx::quant::fitq::f16_to_f32(src_h16[0][row_off + c]) * sc_r[0];
      for (int sr = 1; sr < world; ++sr) {
        acc += vx::quant::fitq::f16_to_f32(src_h16[sr][row_off + c]) * sc_r[sr];
      }
      row_tmp[c] = acc;
      amax = std::max(amax, std::fabs(acc));
    }

    const float sc = (amax > 32768.0f || (amax > 0.0f && amax < 1e-2f)) ? (amax * (1.0f / 60000.0f)) : 1.0f;
    const float inv_sc = (sc == 1.0f) ? 1.0f : (1.0f / sc);
    dst_sc[row] = sc;
    uint16_t* out_row = dst_h16 + row_off;
    int k = 0;
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    if (inv_sc == 1.0f) {
      for (; k + 8 <= D; k += 8) {
        const __m256 v = _mm256_loadu_ps(row_tmp + k);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_row + k),
                         _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      }
    } else {
      const __m256 vinv = _mm256_set1_ps(inv_sc);
      for (; k + 8 <= D; k += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(row_tmp + k), vinv);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_row + k),
                         _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      }
    }
#endif
    for (; k < D; ++k) {
      const __half hv = __float2half(row_tmp[k] * inv_sc);
      uint16_t bits = 0;
      std::memcpy(&bits, &hv, sizeof(bits));
      out_row[k] = bits;
    }
  }
}

inline void host_reduce_bulk_rows_fp32(
    const void* const* src_tx_pins,
    int world,
    int D,
    int row_lo,
    int row_hi,
    void* dst_sum_pin) {
  auto* dst = static_cast<float*>(dst_sum_pin);
  const float* src[kMaxTpWorld] = {};
  for (int sr = 0; sr < world; ++sr) src[sr] = static_cast<const float*>(src_tx_pins[sr]);

  for (int row = row_lo; row < row_hi; ++row) {
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    int c = 0;
#if defined(__AVX2__)
    for (; c + 8 <= D; c += 8) {
      __m256 acc = _mm256_loadu_ps(src[0] + row_off + c);
      for (int sr = 1; sr < world; ++sr) {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(src[sr] + row_off + c));
      }
      _mm256_storeu_ps(dst + row_off + c, acc);
    }
#endif
    for (; c < D; ++c) {
      float acc = src[0][row_off + c];
      for (int sr = 1; sr < world; ++sr) acc += src[sr][row_off + c];
      dst[row_off + c] = acc;
    }
  }
}

// Persistent multi-core worker pool for TP=4 Non-P2P Host Bulk Prefill AVX2-F16C reduction.
// Unlocks 8-16 EPYC CCD cores (~80-120 GB/s DRAM bandwidth) so CPU reduction is 100% hidden behind PCIe DMA!
struct HostBulkReducePool {
  std::vector<std::thread> workers;
  std::vector<std::vector<float>> row_tmps;
  std::mutex mtx;
  std::condition_variable cv_go;
  std::condition_variable cv_done;
  std::atomic<bool> stop{false};
  uint64_t epoch = 0;
  int active_done = 0;
  int n_threads = 1;

  // Current job parameters
  const void* const* src_pins = nullptr;
  void* dst_sum = nullptr;
  int world = 0;
  int n_rows = 0;
  int D = 0;
  bool is_fp16 = true;

  void init(int num_threads, int D_embd) {
    n_threads = std::clamp(num_threads, 1, 16);
    row_tmps.resize(static_cast<size_t>(n_threads));
    for (auto& v : row_tmps) v.resize(static_cast<size_t>(D_embd));
    if (n_threads <= 1) return;
    workers.reserve(static_cast<size_t>(n_threads - 1));
    for (int tid = 1; tid < n_threads; ++tid) {
      workers.emplace_back([this, tid]() {
        uint64_t seen = 0;
        for (;;) {
          {
            std::unique_lock<std::mutex> lk(mtx);
            cv_go.wait(lk, [&]() { return epoch != seen || stop.load(std::memory_order_acquire); });
            if (stop.load(std::memory_order_acquire)) return;
            seen = epoch;
          }
          run_slice(tid);
          {
            std::lock_guard<std::mutex> lk(mtx);
            if (++active_done == n_threads - 1) cv_done.notify_one();
          }
        }
      });
    }
  }

  void run_slice(int tid) {
    const int r_lo = (tid * n_rows) / n_threads;
    const int r_hi = ((tid + 1) * n_rows) / n_threads;
    if (r_lo >= r_hi) return;
    if (is_fp16) {
      host_reduce_bulk_rows_fp16(src_pins, world, n_rows, D, r_lo, r_hi, dst_sum,
                                 row_tmps[static_cast<size_t>(tid)].data());
    } else {
      host_reduce_bulk_rows_fp32(src_pins, world, D, r_lo, r_hi, dst_sum);
    }
  }

  void reduce(const void* const* srcs, int w, int rows, int d, bool fp16, void* dst) {
    src_pins = srcs;
    dst_sum = dst;
    world = w;
    n_rows = rows;
    D = d;
    is_fp16 = fp16;
    if (n_threads <= 1 || rows < 8) {
      if (fp16) {
        host_reduce_bulk_rows_fp16(srcs, w, rows, d, 0, rows, dst, row_tmps[0].data());
      } else {
        host_reduce_bulk_rows_fp32(srcs, w, d, 0, rows, dst);
      }
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mtx);
      active_done = 0;
      ++epoch;
    }
    cv_go.notify_all();
    run_slice(0);
    {
      std::unique_lock<std::mutex> lk(mtx);
      cv_done.wait(lk, [&]() { return active_done == n_threads - 1; });
    }
  }

  ~HostBulkReducePool() {
    stop.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mtx);
      ++epoch;
    }
    cv_go.notify_all();
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
  }
};

inline const char* tp_transport_label(TpCommTransport t, bool use_f16, bool use_cta_torq, bool use_nvlink_ll16) {
  switch (t) {
    case TpCommTransport::NvLinkTorq:
      if (use_nvlink_ll16) return use_f16 ? "NVLink-LL16-F16" : "NVLink-LL16-FP32";
      if (use_cta_torq) return use_f16 ? "NVLink-CTA-TORQ-F16" : "NVLink-CTA-TORQ-FP32";
      return use_f16 ? "NVLink-TORQ-F16" : "NVLink-TORQ-FP32";
    case TpCommTransport::PcieP2pLl8:
      if (use_cta_torq) return use_f16 ? "PCIe-P2P-TORQ-F16" : "PCIe-P2P-TORQ-FP32";
      return use_f16 ? "PCIe-P2P-LL8-F16" : "PCIe-P2P-LL8-FP32";
    case TpCommTransport::HostMailboxLl8:
    default:
      if (use_cta_torq) return use_f16 ? "Host-TORQ-F16" : "Host-TORQ-FP32";
      return use_f16 ? "Host-LL8-F16" : "Host-LL8-FP32";
  }
}

}  // namespace

struct HybridDenseEngine::Tp2Impl::State {
  struct LayerRuntime {
    float* d_attn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    float* d_post_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_post_ffn_norm = nullptr;
    float* d_layer_scalar = nullptr;
    float* d_bq = nullptr;
    float* d_bk = nullptr;
    float* d_bv = nullptr;

    uint32_t attn_type = 0;
    size_t rb_qkv_in = 0;
    size_t rb_wo_local = 0;
    int n_head_local = 0;
    int n_head_kv_local = 0;
    int q_local = 0;
    int kv_local = 0;
    int qkvg_rows_local = 0;
    bool qkvg_is_sp = false;
    bool wo_is_sp = false;
    uint8_t* d_qkvg = nullptr;
    uint8_t* d_wo = nullptr;

    int swa_ring_cap = 0;
    int kv_cap_tokens = 0;
    int32_t* d_tree_slots_swa = nullptr;
    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    __half* d_k_scale = nullptr;
    __half* d_v_scale = nullptr;

    uint32_t ffn_type = 0;
    int ff_local = 0;
    size_t rb_gu = 0;
    size_t rb_down_local = 0;
    bool gu_is_sp = false;
    bool down_is_sp = false;
    uint8_t* d_gate_up = nullptr;
    uint8_t* d_down = nullptr;

    // Gemma-4 Small (E2B / E4B) PLE per-layer GPU weights (replicated on both ranks):
    float* d_ple_inp_gate = nullptr;
    float* d_ple_proj = nullptr;
    float* d_ple_post_norm = nullptr;

    // Sharded Runtime GGUF LoRA adapters (col-sharded B for QKV/GateUp, row-sharded A for Wo/Down):
    std::vector<Tp2LoraGpuPair> lora_wq;
    std::vector<Tp2LoraGpuPair> lora_wk;
    std::vector<Tp2LoraGpuPair> lora_wv;
    std::vector<Tp2LoraGpuPair> lora_wgate;
    std::vector<Tp2LoraGpuPair> lora_wo;
    std::vector<Tp2LoraGpuPair> lora_ffn_gate;
    std::vector<Tp2LoraGpuPair> lora_ffn_up;
    std::vector<Tp2LoraGpuPair> lora_ffn_down;

    bool has_attn_lora() const {
      return !lora_wq.empty() || !lora_wk.empty() || !lora_wv.empty() || !lora_wgate.empty() || !lora_wo.empty();
    }
    bool has_ffn_lora() const {
      return !lora_ffn_gate.empty() || !lora_ffn_up.empty() || !lora_ffn_down.empty();
    }
  };

  struct RankState {
    int rank = 0;
    int dev = 0;
    int sm_count = 80;
    bool use_wmma_fp16 = false;

    cudaStream_t compute_stream = nullptr;
    cudaStream_t comm_streams[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev_embd_raw_copied = nullptr;
    bool embd_raw_copy_pending = false;
    cudaEvent_t ev_pack_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_reduce_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_push_done[2][kern::tp2::kMaxTpPeers] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
    cudaEvent_t ev_push2_done[2][kern::tp2::kMaxTpPeers] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
    cudaEvent_t ev_h2d_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_rx_free[2] = {nullptr, nullptr};
    bool rx_busy[2] = {false, false};
    bool tx_busy[2] = {false, false};
    bool tx2_busy[2] = {false, false};
    bool h2d_sum_busy[2] = {false, false};

    float* d_output_norm = nullptr;
    uint32_t head_type = 0;
    size_t head_rb = 0;
    bool head_is_sp = false;
    int head_vocab_off = 0;
    int head_local_rows = 0;
    int head_alloc_rows = 0;
    uint8_t* d_output_head = nullptr;

    std::vector<LayerRuntime> layers;
    Tp2DeviceArena kv_arena;
    Tp2DeviceArena w_arena;
    Tp2LayerKvCommitDesc* d_kv_commit_descs = nullptr;
    int32_t* d_all_tree_slots_swa = nullptr;

    int max_q_local = 0;
    int max_kv_local = 0;
    int max_ff_local = 0;

    float* d_x = nullptr;
    float* d_x_norm = nullptr;
    float* d_q = nullptr;
    float* d_attn_out = nullptr;
    float* d_k_raw = nullptr;
    float* d_v_raw = nullptr;
    float* d_attn_gate = nullptr;
    float* d_proj_tmp = nullptr;
    float* d_gate_buf = nullptr;
    float* d_up_buf = nullptr;
    float* d_h_buf = nullptr;
    float* d_ffn_accum = nullptr;
    float* d_logits = nullptr;
    int32_t* d_argmax = nullptr;
    float* d_argmax_val = nullptr;
    float* d_argmax_pval = nullptr;
    int32_t* d_argmax_pidx = nullptr;
    float* d_top20_s1_val = nullptr;
    int32_t* d_top20_s1_idx = nullptr;
    float* d_top20_val = nullptr;
    int32_t* d_top20_idx = nullptr;
    int32_t* d_positions = nullptr;
    int32_t* d_slots_glob = nullptr;
    uint32_t* d_tree_mask = nullptr;
    int32_t* d_batch_slot_ids = nullptr;
    int32_t* d_page_tables = nullptr;

    // Gemma-4 PLE per-rank workspace (zero VRAM when unused):
    float* d_ple_model_proj = nullptr;
    float* d_ple_proj_norm = nullptr;
    float* d_ple_tok = nullptr;
    float* d_ple_all = nullptr;
    float* d_ple_gate = nullptr;
    float* h_ple_tok_pin = nullptr;
    std::vector<float> h_ple_tok_stage;

    // Runtime GGUF LoRA per-rank scratch (zero VRAM when unused):
    float* d_lora_tmp = nullptr;

    kern::gpu::FitqAct128* d_xq = nullptr;
    float* d_x_rot = nullptr;
    float* d_x_sum = nullptr;
    __half* d_x_rot_f16 = nullptr;
    void* d_w_full_f16 = nullptr;
    size_t w_full_f16_bytes = 0;
    size_t q_attn_slab_bytes = 0;
    size_t gate_up_slab_bytes = 0;

    // Multi-GPU (`W in {2, 4}`) Collective Inboxes, Deterministic Row Barriers, & Double-Buffered Bulk Prefill buffers
    uint64_t* d_comm_data[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    uint32_t* d_comm_flag[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    kern::tp2::Tp2RowBar* d_row_bars = nullptr;
    uint64_t* d_ll8_host_mapped = nullptr;
    uint32_t* d_torq_flag_host_mapped = nullptr;
    void* d_bulk_tx[2] = {nullptr, nullptr};
    void* d_bulk_rx[2][kern::tp2::kMaxTpPeers] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
    void* h_bulk_tx_pin[2] = {nullptr, nullptr};
    std::vector<float> h_bulk_row_tmp;
    uint32_t* d_timeout_flag = nullptr;
    uint32_t* h_timeout_pin = nullptr;

    // Pinned host staging
    uint8_t* h_embd_raw_pin = nullptr;
    uint8_t* d_embd_raw_stage = nullptr;
    float* h_embd_stage_pin = nullptr;
    std::vector<float> h_embd_stage;
    int32_t* h_argmax_pin = nullptr;
    float* h_argmax_val_pin = nullptr;
    float* h_top20_val_pin = nullptr;
    int32_t* h_top20_idx_pin = nullptr;
    float* h_logits_pin = nullptr;
    Tp2StepMeta* h_step_meta_pin = nullptr;
    Tp2StepMeta* d_step_meta = nullptr;

    // Optional DFlash taps (replicated on BOTH Rank 0 & Rank 1 inside fused AllReduce at 0 extra NVLink cost!)
    uint16_t* d_tap_bf16 = nullptr;
    size_t d_tap_alloc_bytes = 0;

    std::vector<Tp2GraphEntry> decode_graphs;

    // Profiling events
    cudaEvent_t pf_ev0 = nullptr;
    cudaEvent_t pf_ev1 = nullptr;
    double pf_prof_ms[17] = {};
    double dec_prof_ms[17] = {};
  };

  model::DenseModelSpec spec;
  plan::SplitPlan plan;
  EngineConfig cfg;
  EngineStats stats;
  int world = 2;
  int kv_fmt = kern::gpu::kKvFmtInt8;  // 0 = FP16, 1 = INT8, 2 = Q4-FWHT
  bool kv_int8 = true;
  bool p2p_active = false;
  TpCommTransport transport = TpCommTransport::HostMailboxLl8;
  bool use_ll_f16 = true;
  bool use_nvlink_ll16 = false;
  bool use_cta_torq = false;
  bool use_host_cross_dma = false;
  bool force_host_torq_m1 = false;
  bool force_pcie_torq_m1 = false;
  bool use_tp4_rsag = false;
  bool use_tp4_bulk_rsag = false;
  bool keep_r0_full_head = false;
  int common_sm_count = 80;
  int max_batch = kPrefillChunkSize;
  int bulk_tile_rows = kern::tp2::kTp2BulkTileRows;
  size_t bulk_buf_bytes = 0;
  size_t comm_data_slot_stride_u64 = 0;
  size_t comm_flag_slot_stride_u32 = 0;
  size_t ll8_slot_stride_u64 = 0;
  uint64_t* h_ll8_shared = nullptr;
  uint32_t* h_torq_flag_shared = nullptr;
  void* h_bulk_sum_pin[2] = {nullptr, nullptr};
  HostBulkReducePool host_reduce_pool;

  static_assert(sizeof(__half) == sizeof(uint16_t), "tp_bulk_row_bytes assumes 16-bit __half");
  size_t row_bar_bytes() const noexcept {
    return static_cast<size_t>(kMaxSpecWindow) * sizeof(kern::tp2::Tp2RowBar);
  }
  size_t comm_data_bytes() const noexcept {
    return static_cast<size_t>(kern::tp2::kTp2Slots) * comm_data_slot_stride_u64 * sizeof(uint64_t);
  }
  size_t comm_flag_bytes() const noexcept {
    return tp_comm_flag_ring_bytes(comm_flag_slot_stride_u32);
  }
  size_t host_ll8_bytes() const noexcept {
    return static_cast<size_t>(kern::tp2::kTp2Slots) * static_cast<size_t>(world) * ll8_slot_stride_u64 *
           sizeof(uint64_t);
  }
  size_t host_flag_bytes() const noexcept {
    return tp_comm_flag_ring_bytes(comm_flag_slot_stride_u32, static_cast<size_t>(world));
  }

  int num_slots = 1;
  bool any_sliding_layers = false;
  std::vector<int> slot_seq_len;
  std::vector<int> slot_max_seq_since_reset;
  std::vector<int> slot_swa_valid_from;
  int last_tree_m = 0;
  std::vector<int32_t> last_slots_glob;
  std::vector<int32_t> last_tree_tokens;
  uint32_t tp_epoch = 0;

  // Dynamic Paged KV Pool (Global layers, shared across both ranks in lockstep):
  PagedKvPool kv_pool;
  int total_global_blocks = 0;
  int global_scratch_base = 0;
  int page_table_stride = 0;
  int32_t* h_page_tables_pin = nullptr;
  bool page_table_dirty = true;
  std::vector<std::pair<int32_t, int32_t>> cow_scratch;

  // Gemma-4 PLE host embedding table & LoRA flags:
  bool has_ple = false;
  uint32_t ple_table_type = 0;
  size_t ple_table_rb = 0;
  std::vector<uint8_t> h_ple_table;
  bool has_lora = false;
  int max_lora_rank = 0;

  uint32_t embd_type = 0;
  size_t embd_rb = 0;
  std::vector<uint8_t> h_token_embd;

  std::vector<int32_t> tap_layer_ids;
  PrefillTapCallback on_prefill_tap_chunk;
  MultiSlotPrefillTapCallback on_slot_prefill_tap_chunk;

  bool cuda_graph_disabled = false;
  bool pf_prof_enabled = false;
  bool dec_prof_enabled = false;
  int pf_prof_chunks = 0;
  int pf_prof_tokens = 0;
  int dec_prof_steps = 0;
  int dec_prof_last_m = 0;

  RankState rk[kMaxTpWorld];
  std::unique_ptr<DualRankExecutor> exec;

  // Exact GQA KV head slice `[kv_h0, kv_h0 + nhkv_local)` required by Rank `r`'s global Q heads
  // `[r * (n_head / world), (r + 1) * (n_head / world))` for any `world in {2, 4}` (including `n_head_kv < world`!).
  static inline void tp_kv_head_slice(int n_head, int n_head_kv, int world, int r, int& kv_h0, int& nhkv_local) {
    const int nh_l = n_head / world;
    const int gqa = std::max(1, n_head / std::max(1, n_head_kv));
    if (n_head_kv >= world && (n_head_kv % world) == 0) {
      nhkv_local = n_head_kv / world;
      kv_h0 = r * nhkv_local;
    } else {
      const int q0 = r * nh_l;
      const int q1 = q0 + nh_l - 1;
      kv_h0 = q0 / gqa;
      nhkv_local = (q1 / gqa) - kv_h0 + 1;
    }
  }

  inline int peer_global_rank(int r, int peer_idx) const {
    return (peer_idx < r) ? peer_idx : (peer_idx + 1);
  }
  inline int slot_on_peer(int sender_r, int receiver_r) const {
    return (sender_r < receiver_r) ? sender_r : (sender_r - 1);
  }

  kern::tp2::TpPeerPtrs4 build_ll_peers(int r, int slot) const {
    kern::tp2::TpPeerPtrs4 pp;
    const int n_peers = world - 1;
    if (transport == TpCommTransport::HostMailboxLl8) {
      const size_t slot_base = static_cast<size_t>(slot) * static_cast<size_t>(world);
      for (int p = 0; p < n_peers; ++p) {
        const int pr = peer_global_rank(r, p);
        pp.my_data[p] = rk[r].d_ll8_host_mapped + (slot_base + static_cast<size_t>(pr)) * ll8_slot_stride_u64;
        if (rk[r].d_torq_flag_host_mapped) {
          pp.my_flag[p] =
              rk[r].d_torq_flag_host_mapped + (slot_base + static_cast<size_t>(pr)) * comm_flag_slot_stride_u32;
        }
      }
    } else {
      const size_t data_off = static_cast<size_t>(slot) * comm_data_slot_stride_u64;
      const size_t flag_off = static_cast<size_t>(slot) * comm_flag_slot_stride_u32;
      for (int p = 0; p < n_peers; ++p) {
        const int pr = peer_global_rank(r, p);
        const int my_on_pr = slot_on_peer(r, pr);
        pp.peer_data[p] = rk[pr].d_comm_data[my_on_pr] + data_off;
        pp.my_data[p] = rk[r].d_comm_data[p] + data_off;
        if (rk[pr].d_comm_flag[my_on_pr] && rk[r].d_comm_flag[p]) {
          pp.peer_flag[p] = rk[pr].d_comm_flag[my_on_pr] + flag_off;
          pp.my_flag[p] = rk[r].d_comm_flag[p] + flag_off;
        }
      }
    }
    return pp;
  }

  State(const ref::RawDenseWeights& rw, const plan::SplitPlan& sp, const EngineConfig& c)
      : spec(rw.spec), plan(sp), cfg(c) {
    world = static_cast<int>(cfg.tp_devices.size());
    if (world != 2 && world != 4) {
      vx::fail("Tp2Impl: expected 2 or 4 devices in EngineConfig::tp_devices (got {})", world);
    }
    for (int r = 0; r < world; ++r) {
      for (int j = 0; j < r; ++j) {
        if (cfg.tp_devices[static_cast<size_t>(j)] == cfg.tp_devices[static_cast<size_t>(r)]) {
          vx::fail("Tp2Impl: duplicate device {} in tp_devices", cfg.tp_devices[static_cast<size_t>(r)]);
        }
      }
    }
    if (spec.n_layer > 511) {
      vx::fail("Tp2Impl: n_layer={} exceeds collective sync_id limit (511)", spec.n_layer);
    }

    for (int r = 0; r < world; ++r) {
      rk[r].rank = r;
      rk[r].dev = cfg.tp_devices[static_cast<size_t>(r)];
    }
    num_slots = std::clamp(std::max(cfg.max_slots, 1), 1, kMaxBatchSlots);
    slot_seq_len.assign(static_cast<size_t>(num_slots), 0);
    slot_max_seq_since_reset.assign(static_cast<size_t>(num_slots), 0);
    slot_swa_valid_from.assign(static_cast<size_t>(num_slots), 0);
    for (const auto& ls : spec.layers) {
      if (ls.is_sliding) { any_sliding_layers = true; break; }
    }

    if (cfg.kv_format_override >= 0) {
      kv_fmt = std::clamp(cfg.kv_format_override, 0, 2);
    } else if (cfg.kv_int8_override >= 0) {
      kv_fmt = (cfg.kv_int8_override != 0) ? kern::gpu::kKvFmtInt8 : kern::gpu::kKvFmtFp16;
    } else if (!cfg.exact_fp32_fitq && plan.opts.kv_q4_fwht) {
      kv_fmt = kern::gpu::kKvFmtQ4Fwht;
    } else if (!cfg.exact_fp32_fitq && plan.opts.kv_fp8_or_q8) {
      kv_fmt = kern::gpu::kKvFmtInt8;
    } else {
      kv_fmt = kern::gpu::kKvFmtFp16;
    }
    if (kv_fmt == kern::gpu::kKvFmtQ4Fwht) {
      for (const auto& ls : spec.layers) {
        if ((ls.head_dim % 32) != 0) {
          vx::fail("Tp2Impl: --kv-q4 (FWHT) requires head_dim divisible by 32 (layer {} has head_dim={})",
                   ls.layer_idx, ls.head_dim);
        }
      }
    }
    kv_int8 = (kv_fmt == kern::gpu::kKvFmtInt8);

    // Initialize Dynamic Paged KV Pool for Global layers (`page_size = 16`) via shared `compute_tp2_kv_layout`:
    const int eff_kv_pool_tokens = (cfg.kv_pool_tokens > 0) ? cfg.kv_pool_tokens : plan.kv_pool_tokens;
    {
      const auto kv_ly = plan::compute_tp2_kv_layout(
          spec, cfg.max_context, num_slots, eff_kv_pool_tokens, kPrefillChunkSize, kMaxSpecWindow);
      total_global_blocks = kv_ly.total_global_blocks;
      global_scratch_base = kv_ly.global_scratch_base;
      kv_pool.init(num_slots, cfg.max_context, total_global_blocks);
      page_table_stride = kv_pool.max_blocks_per_slot();
      AXD_TP2_CK(cudaSetDevice(rk[0].dev));
      const size_t pt_bytes = static_cast<size_t>(num_slots) * static_cast<size_t>(page_table_stride) * sizeof(int32_t);
      AXD_TP2_CK(cudaHostAlloc(&h_page_tables_pin, pt_bytes, cudaHostAllocPortable));
      std::memset(h_page_tables_pin, 0, pt_bytes);
      page_table_dirty = true;
    }

    has_ple = (spec.ple_dim > 0) && (rw.ple_table.ptr() != nullptr) && !rw.ple_model_proj.empty();
    if (has_ple) {
      ple_table_type = rw.ple_table.type;
      ple_table_rb = rw.ple_table.row_bytes();
      const size_t ple_tot = static_cast<size_t>(spec.n_vocab) * ple_table_rb;
      h_ple_table.resize(ple_tot);
      std::memcpy(h_ple_table.data(), rw.ple_table.ptr(), ple_tot);
    }
    if (cfg.lora_stack && !cfg.lora_stack->empty()) {
      has_lora = true;
      max_lora_rank = std::max(1, cfg.lora_stack->max_rank);
    }

    // Validate TP=W Full-VRAM plan & tensor uniformity/bounds BEFORE touching GPU memory.
    if (plan.attn_layers_in_vram < spec.n_layer || plan.host_pinned_dma_bytes > 0 || plan.host_avx2_ram_bytes > 0) {
      vx::fail("Tp2Impl: TP={} requires 100% Full-VRAM per GPU, but split plan requested host offload "
               "(attn_in_vram={}/{}, dma={:.2f} GiB, cpu={:.2f} GiB)",
               world, plan.attn_layers_in_vram, spec.n_layer,
               plan.host_pinned_dma_bytes / 1073741824.0,
               plan.host_avx2_ram_bytes / 1073741824.0);
    }
    if (!rw.output_head.ptr() || rw.output_head.nrows < spec.n_vocab || rw.output_head.ncols != spec.n_embd ||
        (!rw.output_head.data && rw.output_head.owned.size() < static_cast<size_t>(spec.n_vocab) * rw.output_head.row_bytes())) {
      vx::fail("Tp2Impl: output_head tensor missing or shape mismatch (nrows={} vs {}, ncols={} vs {})",
               rw.output_head.nrows, spec.n_vocab, rw.output_head.ncols, spec.n_embd);
    }

    // Resolve effective TP link mode & activate all-pairs bidirectional P2P (`NvLinkTorq` / `PcieP2pLl8` / `HostMailboxLl8`)
    // BEFORE asymmetric split resolution so `keep_r0_full_head` is exact!
    TpLinkMode eff_link = cfg.tp_link_mode;
    if (cfg.tp_force_host_link) {
      eff_link = TpLinkMode::Host;
    }
    p2p_active = prepare_tp_p2p(cfg.tp_devices, eff_link, &transport);
    keep_r0_full_head = cfg.keep_full_head_on_rank0 || (cfg.keep_full_head_if_no_p2p && !p2p_active);

    const bool force_ll_fp32 =
        kern::tp2::tp_env_flag("VXD_TP_LL16_FP32") || kern::tp2::tp_env_flag("VXD_TP_LL8_FP32");
    use_ll_f16 = (!cfg.exact_fp32_fitq) && (!force_ll_fp32);
    if (transport == TpCommTransport::HostMailboxLl8) {
      use_cta_torq = !kern::tp2::tp_env_flag("VXD_TP_HOST_LL8");
      force_host_torq_m1 = kern::tp2::tp_env_flag("VXD_TP_HOST_FORCE_TORQ");
      use_host_cross_dma = (world == 2) && !kern::tp2::tp_env_flag("VXD_TP_HOST_CPU_REDUCE");
    } else if (transport == TpCommTransport::PcieP2pLl8) {
      use_cta_torq = !kern::tp2::tp_env_flag("VXD_TP_PCIE_LL8");
      force_pcie_torq_m1 = kern::tp2::tp_env_flag("VXD_TP_PCIE_FORCE_TORQ");
    } else {
      if (kern::tp2::tp_env_flag("VXD_TP_NVLINK_CTA_TORQ")) {
        use_nvlink_ll16 = false;
        use_cta_torq = true;
      } else if (kern::tp2::tp_env_flag("VXD_TP_NVLINK_THREAD_TORQ")) {
        use_nvlink_ll16 = false;
        use_cta_torq = false;
      } else {
        use_nvlink_ll16 = true;
        use_cta_torq = false;
      }
    }
    if (world == 4) {
      const char* rsag_env = std::getenv("VXD_TP4_RSAG");
      if (rsag_env && rsag_env[0] != '\0') {
        use_tp4_rsag = (rsag_env[0] == '1');
      } else {
        use_tp4_rsag = true;
      }
      const char* brsag_env = std::getenv("VXD_TP4_BULK_RSAG");
      if (brsag_env && brsag_env[0] != '\0') {
        use_tp4_bulk_rsag = p2p_active && (brsag_env[0] == '1');
      } else {
        use_tp4_bulk_rsag = (transport == TpCommTransport::PcieP2pLl8);
      }
      plan::validate_tensor_split_for_tp_world(world, cfg.tensor_split, "Tp2Impl");
    }

    // Resolve symmetric or heterogeneous asymmetric TP=2 split ratio `split_r0` via shared `resolve_tp2_asymmetric_split`
    // using the EXACT same per-rank extra VRAM reserves, workspace/KV formula, and PER-RANK VRAM margins as the
    // planner (`compute_effective_vram_margin_bytes`, R8 P1-6, R10 P1-4, R11 P1-1 & P1-3):
    const uint64_t lora_res =
        cfg.lora_stack ? cfg.lora_stack->estimate_vram_bytes(world, 512, &spec) : 0ull;
    const uint64_t gpu0_extra_res = plan::compute_tp2_rank0_extra_vram_bytes(
        plan.drafter_vram_bytes, plan.mmproj_vram_bytes, cfg.reserved_vram_after_engine, lora_res);
    const uint64_t r1_base_tap = plan::compute_tp2_rank1_base_tap_vram_bytes(
        spec.n_embd, cfg.dflash_tap_layer_count, plan.opts.prefill_chunk_tokens,
        plan.drafter_vram_bytes > 0, cfg.tp2_dflash_sharded);
    const uint64_t gpu1_extra_res =
        cfg.tp2_rank1_extra_vram_explicit
            ? std::max(cfg.tp2_rank1_extra_vram_bytes, r1_base_tap + lora_res)
            : plan::compute_tp2_rank1_extra_vram_bytes(
                  plan.drafter_vram_bytes, cfg.tp2_dflash_sharded, lora_res, r1_base_tap);
    const int64_t margin0_b =
        static_cast<int64_t>(plan::compute_effective_vram_margin_bytes(plan.hw, plan.opts));
    const int64_t margin1_b =
        (cfg.tp2_rank1_vram_margin_bytes >= 0) ? cfg.tp2_rank1_vram_margin_bytes : margin0_b;
    const int eff_prefill_chunk = std::max(1, plan.opts.prefill_chunk_tokens);
    const int eff_spec_window = std::max(32, plan.opts.spec_window_m);
    float split_r0 = 0.5f;
    int64_t eff_margin1_b = margin1_b;
    uint64_t tp2_dec_est_gpu0_bytes = 0;
    uint64_t tp2_dec_est_gpu1_bytes = 0;
    if (world == 2) {
      const bool same_dev = (rk[0].dev == rk[1].dev);
      if (same_dev) {
        const auto dec = plan::resolve_tp2_asymmetric_split(
            spec, cfg.max_context, kv_fmt, num_slots, 0, 0.0, 0, 0.0, cfg.tensor_split,
            gpu0_extra_res, gpu1_extra_res, eff_kv_pool_tokens, keep_r0_full_head,
            margin0_b, margin1_b, eff_prefill_chunk, eff_spec_window);
        if (!cfg.tensor_split.empty()) {
          split_r0 = dec.ratio0;
        }
        tp2_dec_est_gpu0_bytes = dec.est_gpu0_bytes;
        tp2_dec_est_gpu1_bytes = dec.est_gpu1_bytes;
      } else {
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        int clk0 = 0, bus0 = 0, clk1 = 0, bus1 = 0;
        int tcc1 = -1;
        if (cudaSetDevice(rk[0].dev) == cudaSuccess) {
          (void)cudaMemGetInfo(&free0, &tot0);
          (void)cudaDeviceGetAttribute(&clk0, cudaDevAttrMemoryClockRate, rk[0].dev);
          (void)cudaDeviceGetAttribute(&bus0, cudaDevAttrGlobalMemoryBusWidth, rk[0].dev);
        }
        if (cudaSetDevice(rk[1].dev) == cudaSuccess) {
          (void)cudaMemGetInfo(&free1, &tot1);
          (void)cudaDeviceGetAttribute(&clk1, cudaDevAttrMemoryClockRate, rk[1].dev);
          (void)cudaDeviceGetAttribute(&bus1, cudaDevAttrGlobalMemoryBusWidth, rk[1].dev);
          (void)cudaDeviceGetAttribute(&tcc1, cudaDevAttrTccDriver, rk[1].dev);
        }
        (void)cudaGetLastError();

        // If caller did not explicitly pass `tp2_rank1_vram_margin_bytes` and no `--vram-margin-mb` override
        // was set, derive Rank 1's own WDDM vs TCC margin directly from CUDA device attribute `cudaDevAttrTccDriver`!
        if (cfg.tp2_rank1_vram_margin_bytes < 0 && plan.opts.vram_margin_mb_override < 0 && tcc1 >= 0) {
          plan::HardwareEnvelope hw1_probe = plan.hw;
          hw1_probe.is_wddm = (tcc1 == 0);
#if !defined(_WIN32)
          hw1_probe.is_wddm = false;
#endif
          eff_margin1_b = static_cast<int64_t>(plan::compute_effective_vram_margin_bytes(hw1_probe, plan.opts));
        }

        const double bw0 = (clk0 > 0 && bus0 > 0) ? (2.0 * static_cast<double>(clk0) * (static_cast<double>(bus0) / 8.0) / 1e6) : 0.0;
        const double bw1 = (clk1 > 0 && bus1 > 0) ? (2.0 * static_cast<double>(clk1) * (static_cast<double>(bus1) / 8.0) / 1e6) : 0.0;
        const auto dec = plan::resolve_tp2_asymmetric_split(
            spec, cfg.max_context, kv_fmt, num_slots, static_cast<uint64_t>(free0), bw0,
            static_cast<uint64_t>(free1), bw1, cfg.tensor_split, gpu0_extra_res, gpu1_extra_res,
            eff_kv_pool_tokens, keep_r0_full_head, margin0_b, eff_margin1_b, eff_prefill_chunk, eff_spec_window);
        if (!dec.fits_both_gpus) {
          const double g = 1073741824.0;
          const char* kv_lbl = (kv_fmt == 2) ? "q4_fwht" : ((kv_fmt == 1) ? "int8" : "fp16");
          vx::fail("Tp2Impl: model + KV (ctx={}, slots={}, kv={}, split={:.1f}:{:.1f}) exceeds per-GPU free VRAM "
                   "(GPU{}: est {:.2f} GiB / free {:.2f} GiB, GPU{}: est {:.2f} GiB / free {:.2f} GiB); "
                   "try --kv-q4, smaller --ctx, or --tensor-split auto",
                   cfg.max_context, num_slots, kv_lbl, dec.ratio0 * 100.0f, (1.0f - dec.ratio0) * 100.0f,
                   rk[0].dev, static_cast<double>(dec.est_gpu0_bytes) / g, static_cast<double>(free0) / g,
                   rk[1].dev, static_cast<double>(dec.est_gpu1_bytes) / g, static_cast<double>(free1) / g);
        }
        split_r0 = plan::canonical_tp2_ratio0(static_cast<double>(dec.ratio0));
        tp2_dec_est_gpu0_bytes = dec.est_gpu0_bytes;
        tp2_dec_est_gpu1_bytes = dec.est_gpu1_bytes;
      }
      if (std::abs(split_r0 - 0.5f) > 1e-4f || !cfg.tensor_split.empty()) {
        std::printf("[TP2] Asymmetric heterogeneous split: GPU%d=%.1f%% / GPU%d=%.1f%% (%s)\n",
                    rk[0].dev, static_cast<double>(split_r0) * 100.0,
                    rk[1].dev, static_cast<double>(1.0f - split_r0) * 100.0,
                    cfg.tensor_split.empty() ? "auto BW+VRAM" : "explicit/planned --tensor-split");
      }
    }

    struct LayerSplitGeom {
      int h0 = 0;
      int h1 = 0;
      bool kv_sharded = false;
      int kv0 = 0;
      int kv1 = 0;
      int ffn_unit = 128;
      int blk0 = 0;
      int blk1 = 0;
    };
    std::vector<LayerSplitGeom> layer_splits(static_cast<size_t>(spec.n_layer));

    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      const auto& lw = rw.layers[l];
      if (world == 2) {
        auto& sg = layer_splits[static_cast<size_t>(l)];
        if (ls.n_head < 2) {
          vx::fail("Tp2Impl: layer {} n_head={} must be >= 2 for TP=2", l, ls.n_head);
        }
        if (ls.n_head_kv > 1 && (ls.n_head % ls.n_head_kv) != 0) {
          vx::fail("Tp2Impl: layer {} n_head={} must be divisible by n_head_kv={}", l, ls.n_head, ls.n_head_kv);
        }
        const int wo_align = plan::tp2_wo_align_for_type(lw.wo.type);
        const int ffn_unit = plan::tp2_ffn_unit_for_type(lw.ffn_down.type);
        if (ls.n_ff < 2 * ffn_unit || (ls.n_ff % ffn_unit) != 0) {
          vx::fail("Tp2Impl: layer {} n_ff={} must be >= {} and divisible by {} for TP=2",
                   l, ls.n_ff, 2 * ffn_unit, ffn_unit);
        }
        // P1-6: Single-source aligned head/KV/FFN split shared identically with `dense_planner.cpp`!
        const auto hs = plan::compute_tp2_layer_head_split(
            ls.n_head, ls.n_head_kv, ls.head_dim, ls.n_ff, wo_align, ffn_unit, static_cast<double>(split_r0));
        if (!hs.kv_sharded) {
          int h_unit = 1;
          while (h_unit <= ls.n_head && ((h_unit * ls.head_dim) % wo_align) != 0) ++h_unit;
          if (ls.n_head < 2 * h_unit || (ls.n_head % h_unit) != 0) {
            vx::fail("Tp2Impl: layer {} n_head={} * head_dim={} cannot be split cleanly with alignment {}",
                     l, ls.n_head, ls.head_dim, wo_align);
          }
        }
        sg.kv_sharded = hs.kv_sharded;
        sg.kv0 = hs.kv0;
        sg.kv1 = hs.kv1;
        sg.h0 = hs.h0;
        sg.h1 = hs.h1;
        const int q0 = sg.h0 * ls.head_dim;
        const int q1 = sg.h1 * ls.head_dim;
        if (is_trellis128_type(lw.wo.type) && ((q0 % 128) != 0 || (q1 % 128) != 0)) {
          vx::fail("Tp2Impl: layer {} q_local=({}, {}) must be multiples of 128 for VTQ/FITQ Wo sharding", l, q0, q1);
        }
        sg.ffn_unit = hs.ffn_unit;
        sg.blk0 = hs.blk0;
        sg.blk1 = hs.blk1;
      } else {
        if (ls.n_head < world || (ls.n_head % world) != 0) {
          vx::fail("Tp2Impl: layer {} n_head={} must be divisible by TP={}", l, ls.n_head, world);
        }
        {
          const int nh_l = ls.n_head / world;
          const int gqa = (ls.n_head_kv > 0) ? (ls.n_head / ls.n_head_kv) : 0;
          const bool kv_even = (ls.n_head_kv >= world) && ((ls.n_head_kv % world) == 0);
          if (ls.n_head_kv < 1 || (ls.n_head % ls.n_head_kv) != 0 ||
              (!kv_even && (nh_l % gqa) != 0 && (gqa % nh_l) != 0)) {
            vx::fail("Tp2Impl: layer {} unsupported GQA KV sharding (n_head={}, n_head_kv={}, TP={})",
                     l, ls.n_head, ls.n_head_kv, world);
          }
        }
        const int q_local = (ls.n_head / world) * ls.head_dim;
        if (is_trellis128_type(lw.wo.type) && (q_local % 128) != 0) {
          vx::fail("Tp2Impl: layer {} q_local={} must be multiple of 128 for VTQ/FITQ Wo sharding (TP={})",
                   l, q_local, world);
        }
        const int ffn_unit = is_trellis128_type(lw.ffn_down.type) ? 128 : 32;
        if (ls.n_ff < world * ffn_unit || (ls.n_ff % ffn_unit) != 0) {
          vx::fail("Tp2Impl: layer {} n_ff={} must be >= {} and divisible by {} for TP={}",
                   l, ls.n_ff, world * ffn_unit, ffn_unit, world);
        }
      }
      const uint32_t at = lw.wq.type;
      auto check_mat = [&](const char* tname, const ref::RawTensor& t, uint32_t exp_t, int exp_rows, int exp_cols) {
        const size_t exp_rb = vx::quant::row_bytes(exp_t, exp_cols);
        const size_t exp_b = static_cast<size_t>(exp_rows) * exp_rb;
        if (!t.ptr()) {
          vx::fail("Tp2Impl: layer {} missing required tensor '{}'", l, tname);
        }
        if (t.type != exp_t) {
          vx::fail("Tp2Impl: layer {} mixed quantization types are not supported in TP={} ('{}' is {} != expected {})",
                   l, world, tname, vx::ggml_type_name(t.type), vx::ggml_type_name(exp_t));
        }
        if (t.nrows != exp_rows || t.ncols != exp_cols || t.row_bytes() != exp_rb ||
            (!t.data && t.owned.size() < exp_b)) {
          vx::fail("Tp2Impl: layer {} tensor '{}' shape/size mismatch (shape={}x{} vs {}x{}, row_bytes={} vs {})",
                   l, tname, t.nrows, t.ncols, exp_rows, exp_cols, t.row_bytes(), exp_rb);
        }
      };
      check_mat("attn_q", lw.wq, at, ls.q_dim(), spec.n_embd);
      check_mat("attn_k", lw.wk, at, ls.kv_dim(), spec.n_embd);
      if (!ls.k_eq_v) {
        check_mat("attn_v", lw.wv, at, ls.kv_dim(), spec.n_embd);
      }
      if (ls.has_attn_gate && lw.wgate.ptr()) {
        check_mat("attn_gate", lw.wgate, at, ls.q_dim(), spec.n_embd);
      }
      check_mat("attn_output", lw.wo, at, spec.n_embd, ls.q_dim());

      const uint32_t ft = lw.ffn_gate.type;
      check_mat("ffn_gate", lw.ffn_gate, ft, ls.n_ff, spec.n_embd);
      check_mat("ffn_up", lw.ffn_up, ft, ls.n_ff, spec.n_embd);
      check_mat("ffn_down", lw.ffn_down, ft, spec.n_embd, ls.n_ff);
    }
    if (const char* pfe = std::getenv("VXD_PROFILE_PREFILL"); pfe && pfe[0] == '1') {
      pf_prof_enabled = true;
    }
    if (const char* dpe = std::getenv("VXD_PROFILE_DECODE"); dpe && dpe[0] == '1') {
      dec_prof_enabled = true;
      cuda_graph_disabled = true;
    }
    if (const char* dg = std::getenv("VXD_DISABLE_CUDA_GRAPH"); dg && dg[0] == '1') {
      cuda_graph_disabled = true;
    }

    // Copy host token embedding table once (shared by both ranks).
    embd_type = rw.token_embd.type;
    embd_rb = rw.token_embd.row_bytes();
    const size_t embd_total = static_cast<size_t>(spec.n_vocab) * embd_rb;
    h_token_embd.resize(embd_total);
    std::memcpy(h_token_embd.data(), rw.token_embd.ptr(), embd_total);

    // Choose prefill chunk size `max_batch` from the tighter GPU's spare VRAM (respecting VXD_MAX_BATCH).
    int max_batch_cap = 4096;
    const char* mb_env = std::getenv("VXD_MAX_BATCH");
    if (!mb_env || mb_env[0] == '\0') mb_env = std::getenv("AXD_MAX_BATCH");
    if (mb_env && mb_env[0] != '\0') {
      errno = 0;
      char* endp = nullptr;
      const long v = std::strtol(mb_env, &endp, 10);
      if (errno != ERANGE && endp && endp != mb_env && *endp == '\0' && v > 0) {
        max_batch_cap = static_cast<int>(std::clamp<long>(v, 256, 4096));
      }
    }
    max_batch = std::min(kPrefillChunkSize, max_batch_cap);
    // R13 P1-2: `configure_target_taps()` allocates `d_tap_bf16` on ALL ranks via `run_both()` regardless of
    // `tp2_dflash_sharded`, so BOTH Rank 0 and Rank 1 MUST account for `tap_bytes_per_tok`!
    const uint64_t tap_bytes_per_tok =
        plan::compute_tp2_tap_bytes_per_tok(spec.n_embd, cfg.dflash_tap_layer_count, plan.drafter_vram_bytes > 0);
    {
      const uint64_t extra_post_reserve0 =
          (cfg.reserved_vram_after_engine > plan.mmproj_vram_bytes)
              ? (cfg.reserved_vram_after_engine - plan.mmproj_vram_bytes)
              : 0ull;
      bool pre_any_gate = false;
      int pre_max_q[2] = {0, 0};
      int pre_max_kv[2] = {0, 0};
      int pre_max_ff[2] = {0, 0};
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        if (ls.has_attn_gate) pre_any_gate = true;
        if (world == 2) {
          const auto& sg = layer_splits[static_cast<size_t>(l)];
          pre_max_q[0] = std::max(pre_max_q[0], sg.h0 * ls.head_dim);
          pre_max_q[1] = std::max(pre_max_q[1], sg.h1 * ls.head_dim);
          pre_max_kv[0] = std::max(pre_max_kv[0], sg.kv0 * ls.head_dim);
          pre_max_kv[1] = std::max(pre_max_kv[1], sg.kv1 * ls.head_dim);
          pre_max_ff[0] = std::max(pre_max_ff[0], sg.blk0 * sg.ffn_unit);
          pre_max_ff[1] = std::max(pre_max_ff[1], sg.blk1 * sg.ffn_unit);
        } else {
          const int ql = (ls.n_head / world) * ls.head_dim;
          int kv_h0_tmp = 0, nhkv_l = 0;
          tp_kv_head_slice(ls.n_head, ls.n_head_kv, world, 0, kv_h0_tmp, nhkv_l);
          const int ffl = (((ls.n_ff / 128) + world - 1) / world) * 128;
          pre_max_q[0] = pre_max_q[1] = std::max(pre_max_q[0], ql);
          pre_max_kv[0] = pre_max_kv[1] = std::max(pre_max_kv[0], nhkv_l * ls.head_dim);
          pre_max_ff[0] = pre_max_ff[1] = std::max(pre_max_ff[0], ffl);
        }
      }
      auto build_rank_act_bytes = [&](int r_idx, bool wmma_r, uint64_t& out_act_per_tok,
                                      uint64_t& out_wmma_unpack) {
        const int mq = pre_max_q[r_idx];
        const int mkv = pre_max_kv[r_idx];
        const int mff = pre_max_ff[r_idx];
        const int mk = std::max({spec.n_embd, mq, mff});
        const uint64_t mnb128 = static_cast<uint64_t>((mk + 127) / 128);
        uint64_t ab =
            4ull * static_cast<uint64_t>(spec.n_embd) * sizeof(float) +
            2ull * static_cast<uint64_t>(mq) * sizeof(float) +
            2ull * static_cast<uint64_t>(mkv) * sizeof(float) +
            (pre_any_gate ? (static_cast<uint64_t>(mq) * sizeof(float)) : 0ull) +
            2ull * static_cast<uint64_t>(mff) * sizeof(float) +
            2ull * sizeof(int32_t);
        if (!(wmma_r && !cfg.exact_fp32_fitq)) ab += mnb128 * sizeof(kern::gpu::FitqAct128);
        if (cfg.exact_fp32_fitq) ab += mnb128 * (128ull + 1ull) * sizeof(float);
        if (wmma_r) ab += mnb128 * 128ull * sizeof(__half);
        if (is_vtq_type(embd_type) && (spec.n_embd % 128 == 0)) ab += embd_rb;
        if (spec.ple_dim > 0 && rw.ple_table.ptr() != nullptr && !rw.ple_model_proj.empty()) {
          ab += (2ull * static_cast<uint64_t>(spec.n_layer) * static_cast<uint64_t>(spec.ple_dim) +
                 static_cast<uint64_t>(spec.ple_dim)) * sizeof(float);
        }
        if (cfg.lora_stack && !cfg.lora_stack->empty()) {
          ab += static_cast<uint64_t>(std::max(1, cfg.lora_stack->max_rank)) * sizeof(float);
        }
        out_act_per_tok = ab;
        out_wmma_unpack =
            wmma_r ? (static_cast<uint64_t>(mff) * static_cast<uint64_t>(spec.n_embd) * sizeof(__half)) : 0ull;
      };
      // `OPT-7` Tp2DeviceArena eliminates per-layer 2 MiB VMM rounding; 256 MiB cushion preserves full 4096 promotion.
      constexpr uint64_t kPromoteSafetyCushion = 256ull * 1024 * 1024;

      if (world == 2) {
        size_t live_free_r[2] = {0, 0};
        bool wmma_r[2] = {false, false};
        for (int r = 0; r < 2; ++r) {
          AXD_TP2_CK(cudaSetDevice(rk[r].dev));
          size_t lf = 0, lt = 0;
          if (cudaMemGetInfo(&lf, &lt) == cudaSuccess) live_free_r[r] = lf;
          wmma_r[r] = (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
                      (cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16());
        }
        AXD_TP2_CK(cudaSetDevice(rk[0].dev));

        // R12 P1-3 + R13 P1-2: Evaluate Rank 0 AND Rank 1 INDEPENDENTLY using each rank's OWN verified VRAM budget,
        // planned usage, live free VRAM, per-rank margin, activation width, SWA expansion, AND actual `d_tap_bf16`
        // allocation on BOTH ranks (including base `kPrefillChunkSize` tap reserve on Rank 1 when non-sharded)!
        plan::Tp2PrefillBatchRankInputs r0_in{};
        r0_in.planned_usable_bytes = plan.usable_vram_budget;
        r0_in.planned_used_bytes =
            (plan.total_vram_used_bytes > 0) ? plan.total_vram_used_bytes : tp2_dec_est_gpu0_bytes;
        r0_in.live_free_bytes = static_cast<uint64_t>(live_free_r[0]);
        r0_in.margin_bytes = static_cast<uint64_t>(std::max<int64_t>(0, margin0_b));
        r0_in.extra_post_reserve_bytes = extra_post_reserve0;
        r0_in.tap_bytes_per_tok = tap_bytes_per_tok;
        build_rank_act_bytes(0, wmma_r[0], r0_in.act_bytes_per_tok, r0_in.extra_wmma_unpack_bytes);

        plan::Tp2PrefillBatchRankInputs r1_in{};
        r1_in.planned_usable_bytes = cfg.tp2_rank1_usable_vram_budget;
        r1_in.planned_used_bytes =
            (cfg.tp2_rank1_total_vram_used_bytes > 0)
                ? std::max(cfg.tp2_rank1_total_vram_used_bytes, tp2_dec_est_gpu1_bytes)
                : ((tp2_dec_est_gpu1_bytes > 0) ? tp2_dec_est_gpu1_bytes : plan.total_vram_used_bytes);
        r1_in.live_free_bytes = static_cast<uint64_t>(live_free_r[1]);
        r1_in.margin_bytes = static_cast<uint64_t>(std::max<int64_t>(0, eff_margin1_b));
        // R14 P1-2: When `cfg.dflash_tap_layer_count > 0` (real DFlash), the base `kPrefillChunkSize`
        // tap buffer is ALREADY included in Rank 1's mandatory `planned_used_bytes` / `gpu1_extra_res`;
        // deduct ONLY the incremental `(cand - base_chunk) * tap_bytes_per_tok` during promotion (zero double-counting!).
        const bool r1_base_tap_already_reserved =
            cfg.tp2_dflash_sharded || (cfg.dflash_tap_layer_count > 0);
        r1_in.extra_post_reserve_bytes =
            r1_base_tap_already_reserved ? 0ull : (static_cast<uint64_t>(kPrefillChunkSize) * tap_bytes_per_tok);
        r1_in.tap_bytes_per_tok = tap_bytes_per_tok;
        build_rank_act_bytes(1, wmma_r[1], r1_in.act_bytes_per_tok, r1_in.extra_wmma_unpack_bytes);

        if (rk[0].dev == rk[1].dev) {
          // Single-GPU simulated TP=2 (`same_dev`): both ranks allocate on one physical GPU.
          r0_in.live_free_bytes /= 2;
          r1_in.live_free_bytes /= 2;
        }
        auto swa_extra_for_cand = [&](int eff_cand) -> std::pair<uint64_t, uint64_t> {
          uint64_t swa0 = 0, swa1 = 0;
          for (int l = 0; l < spec.n_layer; ++l) {
            const auto& ls = spec.layers[l];
            if (!ls.is_sliding) continue;
            const int cur_alloc = plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, kPrefillChunkSize, kMaxSpecWindow);
            const int new_alloc = plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, eff_cand, kMaxSpecWindow);
            if (new_alloc > cur_alloc) {
              const auto& sg = layer_splits[static_cast<size_t>(l)];
              const uint64_t delta_rows = static_cast<uint64_t>(new_alloc - cur_alloc) * static_cast<uint64_t>(num_slots) * 2ull;
              const size_t row0 = tp2_kv_row_bytes(sg.kv0 * ls.head_dim, kv_fmt);
              const size_t sc0 = (kv_fmt == kern::gpu::kKvFmtFp16) ? 0ull : (static_cast<size_t>(sg.kv0) * sizeof(__half));
              const size_t row1 = tp2_kv_row_bytes(sg.kv1 * ls.head_dim, kv_fmt);
              const size_t sc1 = (kv_fmt == kern::gpu::kKvFmtFp16) ? 0ull : (static_cast<size_t>(sg.kv1) * sizeof(__half));
              swa0 += delta_rows * static_cast<uint64_t>(row0 + sc0);
              swa1 += delta_rows * static_cast<uint64_t>(row1 + sc1);
            }
          }
          return {swa0, swa1};
        };
        max_batch = plan::select_tp2_prefill_max_batch(
            kPrefillChunkSize, max_batch_cap, cfg.max_context, r0_in, r1_in,
            swa_extra_for_cand, kPromoteSafetyCushion);
      } else {
        // Symmetric TP=4: take minimum margin-adjusted live free VRAM across all 4 ranks.
        uint64_t min_live_free = UINT64_MAX;
        bool wmma_sym = false;
        for (int r = 0; r < world; ++r) {
          AXD_TP2_CK(cudaSetDevice(rk[r].dev));
          size_t lf = 0, lt = 0;
          if (cudaMemGetInfo(&lf, &lt) == cudaSuccess) {
            min_live_free = std::min(min_live_free, static_cast<uint64_t>(lf));
          }
          if (r == 0) {
            wmma_sym = (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
                       (cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16());
          }
        }
        AXD_TP2_CK(cudaSetDevice(rk[0].dev));
        plan::Tp2PrefillBatchRankInputs sym_in{};
        sym_in.planned_usable_bytes = plan.usable_vram_budget;
        sym_in.planned_used_bytes = plan.total_vram_used_bytes;
        sym_in.live_free_bytes = (min_live_free == UINT64_MAX) ? 0ull : min_live_free;
        sym_in.margin_bytes = static_cast<uint64_t>(std::max<int64_t>(0, margin0_b));
        sym_in.extra_post_reserve_bytes = extra_post_reserve0;
        sym_in.tap_bytes_per_tok = tap_bytes_per_tok;
        build_rank_act_bytes(0, wmma_sym, sym_in.act_bytes_per_tok, sym_in.extra_wmma_unpack_bytes);
        auto swa_extra_sym = [&](int eff_cand) -> std::pair<uint64_t, uint64_t> {
          uint64_t swa = 0;
          for (int l = 0; l < spec.n_layer; ++l) {
            const auto& ls = spec.layers[l];
            if (!ls.is_sliding) continue;
            const int cur_alloc = plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, kPrefillChunkSize, kMaxSpecWindow);
            const int new_alloc = plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, eff_cand, kMaxSpecWindow);
            if (new_alloc > cur_alloc) {
              int kv_h0_tmp = 0, nhkv_l = 0;
              tp_kv_head_slice(ls.n_head, ls.n_head_kv, world, 0, kv_h0_tmp, nhkv_l);
              const size_t row_b = tp2_kv_row_bytes(nhkv_l * ls.head_dim, kv_fmt);
              const size_t sc_b = (kv_fmt == kern::gpu::kKvFmtFp16) ? 0ull : (static_cast<size_t>(nhkv_l) * sizeof(__half));
              swa += static_cast<uint64_t>(new_alloc - cur_alloc) * static_cast<uint64_t>(num_slots) * 2ull * (row_b + sc_b);
            }
          }
          return {swa, swa};
        };
        max_batch = plan::select_tp2_prefill_max_batch(
            kPrefillChunkSize, max_batch_cap, cfg.max_context, sym_in, sym_in,
            swa_extra_sym, kPromoteSafetyCushion);
      }
    }
    const int def_host_tile = (max_batch >= 1024) ? 512 : 256;
    const int host_bulk_tile = kern::tp2::tp_env_int("VXD_TP_HOST_BULK_TILE", def_host_tile, 32, kern::tp2::kTp2BulkTileRows);
    const int p2p_bulk_tile = kern::tp2::tp_env_int("VXD_TP_P2P_BULK_TILE", 256, 64, kern::tp2::kTp2BulkTileRows);
    bulk_tile_rows = std::min(max_batch, (transport == TpCommTransport::HostMailboxLl8) ? host_bulk_tile : p2p_bulk_tile);
    const size_t bulk_fp32_bytes = tp_bulk_flat_bytes(bulk_tile_rows, spec.n_embd, /*peer_fp16=*/false);
    const size_t bulk_fp16_bytes = tp_bulk_flat_bytes(bulk_tile_rows, spec.n_embd, /*peer_fp16=*/true);
    const size_t bulk_tx_bytes = tp_bulk_tx_alloc_bytes(bulk_tile_rows, spec.n_embd);
    bulk_buf_bytes = tp_bulk_rx_buf_bytes(bulk_tile_rows, spec.n_embd, cfg.exact_fp32_fitq);

    // Size per-slot communication rings (`NvLink-LL16/TORQ`, `PcieP2p-TORQ/LL8`, or `Host-TORQ/LL8`).
    const size_t max_ll_elems = static_cast<size_t>(kMaxSpecWindow) * static_cast<size_t>(spec.n_embd);
    const size_t nb128_ll = static_cast<size_t>((spec.n_embd + 127) / 128);
    const size_t ll16_pkts_blk = use_ll_f16 ? static_cast<size_t>(kern::tp2::kTp2Ll16Bf16PktsPerBlk128)
                                            : static_cast<size_t>(kern::tp2::kTp2Ll16Fp32PktsPerBlk128);
    const size_t ll16_u64 = static_cast<size_t>(kMaxSpecWindow) * nb128_ll * ll16_pkts_blk * 2ull;
    const size_t torq_u64 = use_ll_f16 ? ((max_ll_elems + 3ull) / 4ull) : ((max_ll_elems + 1ull) / 2ull);
    const size_t ll8_u64 = use_ll_f16 ? ((max_ll_elems + 1ull) / 2ull) : max_ll_elems;
    comm_data_slot_stride_u64 =
        (std::max({ll16_u64, ll8_u64, torq_u64}) + 31ull) & ~size_t(15);
    comm_flag_slot_stride_u32 = tp_comm_flag_slot_stride_u32(transport);
    ll8_slot_stride_u64 = (ll8_u64 + 31ull) & ~size_t(15);
    if (transport == TpCommTransport::HostMailboxLl8) {
      const size_t ll8_bytes = host_ll8_bytes();
      const size_t flag_bytes = host_flag_bytes();
      const unsigned int host_map_flags =
          cudaHostAllocMapped | cudaHostAllocPortable |
          (kern::tp2::tp_env_flag("VXD_TP_HOST_WC") ? cudaHostAllocWriteCombined : 0u);
      AXD_TP2_CK(cudaSetDevice(rk[0].dev));
      AXD_TP2_CK(cudaHostAlloc(&h_ll8_shared, ll8_bytes, host_map_flags));
      std::memset(h_ll8_shared, 0, ll8_bytes);
      AXD_TP2_CK(cudaHostAlloc(&h_torq_flag_shared, flag_bytes, host_map_flags));
      std::memset(h_torq_flag_shared, 0, flag_bytes);
      for (int b = 0; b < 2; ++b) {
        AXD_TP2_CK(cudaHostAlloc(&h_bulk_sum_pin[b], std::max(bulk_fp32_bytes, bulk_fp16_bytes) + 64,
                                 cudaHostAllocPortable));
      }
      if (!use_host_cross_dma) {
        const int hw_t = static_cast<int>(std::thread::hardware_concurrency());
        const int def_pool = std::clamp(hw_t > 0 ? (hw_t / 2) : 8, 4, 16);
        const int n_pool = kern::tp2::tp_env_int("VXD_TP_HOST_REDUCE_THREADS", def_pool, 1, 16);
        host_reduce_pool.init(n_pool, spec.n_embd);
      }
    }

    exec = std::make_unique<DualRankExecutor>(cfg.tp_devices);

    // Parallel initialization & weight upload across all `world` GPUs!
    auto vocab_shard = [&](int r, int& out_off, int& out_rows) {
      if (world == 2) {
        // R10 maintenance: share single-source 8-aligned LM-head split with `dense_planner.h`!
        const auto vs = plan::compute_tp2_head_vocab_split(spec.n_vocab, static_cast<double>(split_r0));
        out_off = (r == 0) ? 0 : vs.v0;
        out_rows = (r == 0) ? vs.v0 : vs.v1;
        return;
      }
      if (spec.n_vocab < 8 * world) {
        const int o0 = (r * spec.n_vocab) / world;
        const int o1 = ((r + 1) * spec.n_vocab) / world;
        out_off = o0;
        out_rows = o1 - o0;
      } else {
        auto bound = [&](int k) {
          if (k == 0) return 0;
          if (k == world) return spec.n_vocab;
          return std::min(spec.n_vocab, (((k * spec.n_vocab) / world) + 7) & ~7);
        };
        out_off = bound(r);
        out_rows = std::max(0, bound(r + 1) - out_off);
      }
    };

    struct RankLayerSlice {
      int nh_l = 0;
      int nhkv_l = 0;
      int q_off = 0;
      int kv_off = 0;
      int ff_off = 0;
      int ff_l = 0;
    };
    auto layer_rank_slice = [&](int l, int r) -> RankLayerSlice {
      const auto& ls = spec.layers[l];
      const auto& lw = rw.layers[l];
      RankLayerSlice s{};
      if (world == 2) {
        const auto& sg = layer_splits[static_cast<size_t>(l)];
        s.nh_l = (r == 0) ? sg.h0 : sg.h1;
        s.nhkv_l = (r == 0) ? sg.kv0 : sg.kv1;
        s.q_off = (r == 0) ? 0 : (sg.h0 * ls.head_dim);
        s.kv_off = sg.kv_sharded ? ((r == 0) ? 0 : (sg.kv0 * ls.head_dim)) : 0;
        s.ff_off = (r == 0) ? 0 : (sg.blk0 * sg.ffn_unit);
        s.ff_l = (r == 0) ? (sg.blk0 * sg.ffn_unit) : (sg.blk1 * sg.ffn_unit);
      } else {
        s.nh_l = ls.n_head / world;
        int kv_h0 = 0;
        tp_kv_head_slice(ls.n_head, ls.n_head_kv, world, r, kv_h0, s.nhkv_l);
        s.q_off = r * s.nh_l * ls.head_dim;
        s.kv_off = kv_h0 * ls.head_dim;
        const int ffn_unit = is_trellis128_type(lw.ffn_gate.type) ? 128 : 32;
        const int tot_blks = ls.n_ff / ffn_unit;
        const int fb0 = (r * tot_blks) / world;
        const int fb1 = ((r + 1) * tot_blks) / world;
        s.ff_off = fb0 * ffn_unit;
        s.ff_l = (fb1 - fb0) * ffn_unit;
      }
      return s;
    };

    const int n_peers = world - 1;
    exec->run_all([&](int r) {
      auto& rs = rk[r];
      AXD_TP2_CK(cudaDeviceGetAttribute(&rs.sm_count, cudaDevAttrMultiProcessorCount, rs.dev));
      if (rs.sm_count <= 0) rs.sm_count = 80;
      AXD_TP2_CK(cudaStreamCreateWithFlags(&rs.compute_stream, cudaStreamNonBlocking));
      const int n_comm_streams = std::max(n_peers, 2);  // >= 2 so Host Full-Duplex has dedicated D2H + H2D streams!
      for (int p = 0; p < n_comm_streams; ++p) {
        AXD_TP2_CK(cudaStreamCreateWithFlags(&rs.comm_streams[p], cudaStreamNonBlocking));
      }
      AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_embd_raw_copied, cudaEventDisableTiming));
      for (int b = 0; b < 2; ++b) {
        AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_pack_done[b], cudaEventDisableTiming));
        AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_reduce_done[b], cudaEventDisableTiming));
        AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_h2d_done[b], cudaEventDisableTiming));
        AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_rx_free[b], cudaEventDisableTiming));
        for (int p = 0; p < n_peers; ++p) {
          AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_push_done[b][p], cudaEventDisableTiming));
          AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_push2_done[b][p], cudaEventDisableTiming));
        }
      }
      if (pf_prof_enabled || dec_prof_enabled) {
        AXD_TP2_CK(cudaEventCreate(&rs.pf_ev0));
        AXD_TP2_CK(cudaEventCreate(&rs.pf_ev1));
      }

      rs.use_wmma_fp16 = (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
                         (cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16());

      // Output norm & vocab-sharded LM head (`Rank 0` keeps full head when needed for single-GPU DFlash sharing!)
      rs.d_output_norm = upload_fp32_slice(rw.output_norm);
      rs.head_type = rw.output_head.type;
      rs.head_rb = rw.output_head.row_bytes();
      vocab_shard(r, rs.head_vocab_off, rs.head_local_rows);
      rs.head_alloc_rows = (r == 0 && keep_r0_full_head) ? spec.n_vocab : rs.head_local_rows;
      if (rs.head_alloc_rows > 0) {
        rs.d_output_head = upload_fitq_sp_matrix(
            rs.head_type,
            rw.output_head.ptr() + static_cast<size_t>(rs.head_vocab_off) * rs.head_rb,
            rs.head_alloc_rows, rs.head_rb, spec.n_embd, rs.head_is_sp);
      }

      // Single-Slab Zero-VMM-Fragmentation Pre-Pass (`OPT-7`) per TP rank:
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        const auto& lw = rw.layers[l];
        const auto rsl = layer_rank_slice(l, r);
        const int nh_l = rsl.nh_l;
        const int nhkv_l = rsl.nhkv_l;
        const int ql = nh_l * ls.head_dim;
        const int kvl = nhkv_l * ls.head_dim;

        auto res_f32 = [&](const std::vector<float>& v, size_t off = 0, size_t len = 0) {
          if (v.empty()) return;
          const size_t n = (len > 0) ? len : (v.size() - off);
          if (n > 0 && off + n <= v.size()) rs.w_arena.reserve(n * sizeof(float));
        };
        res_f32(lw.attn_norm);
        res_f32(lw.q_norm);
        res_f32(lw.k_norm);
        res_f32(lw.post_attn_norm);
        res_f32(lw.ffn_norm);
        res_f32(lw.post_ffn_norm);
        if (lw.has_layer_scalar) rs.w_arena.reserve(sizeof(float));
        const size_t q_off_s = static_cast<size_t>(rsl.q_off);
        const size_t kv_off_s = static_cast<size_t>(rsl.kv_off);
        if (!lw.bq.empty()) res_f32(lw.bq, q_off_s, static_cast<size_t>(ql));
        if (!lw.bk.empty()) res_f32(lw.bk, kv_off_s, static_cast<size_t>(kvl));
        if (!lw.bv.empty()) res_f32(lw.bv, kv_off_s, static_cast<size_t>(kvl));

        int qkvg_r = ql + kvl;
        if (!ls.k_eq_v) qkvg_r += kvl;
        if (ls.has_attn_gate && lw.wgate.ptr()) qkvg_r += ql;
        if (qkvg_r > 0 && lw.wq.row_bytes() > 0) {
          rs.w_arena.reserve(static_cast<size_t>(qkvg_r) * lw.wq.row_bytes() + 64);
        }
        const size_t rb_wo_l = vx::quant::row_bytes(lw.wq.type, ql);
        if (spec.n_embd > 0 && rb_wo_l > 0) {
          rs.w_arena.reserve(static_cast<size_t>(spec.n_embd) * rb_wo_l + 64);
        }

        const int kv_cap_l = ls.is_sliding
                                 ? plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, max_batch, kMaxSpecWindow)
                                 : (global_scratch_base + kMaxSpecWindow + 8);
        const size_t total_kv_toks = ls.is_sliding
                                         ? (static_cast<size_t>(kv_cap_l) * static_cast<size_t>(num_slots))
                                         : static_cast<size_t>(kv_cap_l);
        const size_t kv_bytes = total_kv_toks * tp2_kv_row_bytes(kvl, kv_fmt);
        rs.kv_arena.reserve(kv_bytes);
        rs.kv_arena.reserve(kv_bytes);
        if (kv_fmt != kern::gpu::kKvFmtFp16) {
          const size_t sc_bytes = total_kv_toks * static_cast<size_t>(nhkv_l) * sizeof(__half);
          rs.kv_arena.reserve(sc_bytes);
          rs.kv_arena.reserve(sc_bytes);
        }

        const uint32_t ft = lw.ffn_gate.type;
        const int ff_l = rsl.ff_l;
        if (ff_l > 0 && lw.ffn_gate.row_bytes() > 0) {
          rs.w_arena.reserve(static_cast<size_t>(2 * ff_l) * lw.ffn_gate.row_bytes() + 64);
        }
        const size_t rb_dn_l = vx::quant::row_bytes(ft, ff_l);
        if (spec.n_embd > 0 && rb_dn_l > 0) {
          rs.w_arena.reserve(static_cast<size_t>(spec.n_embd) * rb_dn_l + 64);
        }
      }
      rs.kv_arena.alloc(/*zero_all=*/true);
      rs.w_arena.alloc(/*zero_all=*/false);

      // Shard and upload all transformer layers
      rs.layers.resize(static_cast<size_t>(spec.n_layer));
      bool any_attn_gate = false;
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        const auto& lw = rw.layers[l];
        const auto rsl = layer_rank_slice(l, r);
        auto& rt = rs.layers[static_cast<size_t>(l)];

        rt.n_head_local = rsl.nh_l;
        rt.n_head_kv_local = rsl.nhkv_l;
        rt.q_local = rt.n_head_local * ls.head_dim;
        rt.kv_local = rt.n_head_kv_local * ls.head_dim;
        const int q_off = rsl.q_off;
        const int kv_off = rsl.kv_off;

        rs.max_q_local = std::max(rs.max_q_local, rt.q_local);
        rs.max_kv_local = std::max(rs.max_kv_local, rt.kv_local);
        if (ls.has_attn_gate) any_attn_gate = true;

        rt.d_attn_norm = upload_fp32_slice(lw.attn_norm, 0, 0, &rs.w_arena);
        rt.d_q_norm = upload_fp32_slice(lw.q_norm, 0, 0, &rs.w_arena);
        rt.d_k_norm = upload_fp32_slice(lw.k_norm, 0, 0, &rs.w_arena);
        rt.d_post_attn_norm = upload_fp32_slice(lw.post_attn_norm, 0, 0, &rs.w_arena);
        rt.d_ffn_norm = upload_fp32_slice(lw.ffn_norm, 0, 0, &rs.w_arena);
        rt.d_post_ffn_norm = upload_fp32_slice(lw.post_ffn_norm, 0, 0, &rs.w_arena);
        if (lw.has_layer_scalar) {
          rt.d_layer_scalar = upload_fp32_slice({lw.layer_scalar}, 0, 0, &rs.w_arena);
        }
        if (!lw.bq.empty()) rt.d_bq = upload_fp32_slice(lw.bq, static_cast<size_t>(q_off), static_cast<size_t>(rt.q_local), &rs.w_arena);
        if (!lw.bk.empty()) rt.d_bk = upload_fp32_slice(lw.bk, static_cast<size_t>(kv_off), static_cast<size_t>(rt.kv_local), &rs.w_arena);
        if (!lw.bv.empty()) rt.d_bv = upload_fp32_slice(lw.bv, static_cast<size_t>(kv_off), static_cast<size_t>(rt.kv_local), &rs.w_arena);

        rt.attn_type = lw.wq.type;
        rt.rb_qkv_in = lw.wq.row_bytes();
        {
          std::vector<std::pair<const uint8_t*, int>> qkvg_segs;
          qkvg_segs.emplace_back(lw.wq.ptr() + static_cast<size_t>(q_off) * rt.rb_qkv_in, rt.q_local);
          qkvg_segs.emplace_back(lw.wk.ptr() + static_cast<size_t>(kv_off) * rt.rb_qkv_in, rt.kv_local);
          if (!ls.k_eq_v) {
            qkvg_segs.emplace_back(lw.wv.ptr() + static_cast<size_t>(kv_off) * rt.rb_qkv_in, rt.kv_local);
          }
          if (ls.has_attn_gate && lw.wgate.ptr()) {
            qkvg_segs.emplace_back(lw.wgate.ptr() + static_cast<size_t>(q_off) * rt.rb_qkv_in, rt.q_local);
          }
          rt.qkvg_rows_local = 0;
          for (const auto& sg : qkvg_segs) rt.qkvg_rows_local += sg.second;
          rt.d_qkvg = upload_fitq_sp_concat(rt.attn_type, qkvg_segs, rt.rb_qkv_in, spec.n_embd, rt.qkvg_is_sp, &rs.w_arena);
        }

        // Row-parallel Wo column slice `[q_off, q_off + q_local)`
        const size_t full_wo_rb = lw.wo.row_bytes();
        const size_t wo_col_off_b = (q_off > 0) ? vx::quant::row_bytes(rt.attn_type, q_off) : 0;
        rt.rb_wo_local = vx::quant::row_bytes(rt.attn_type, rt.q_local);
        {
          std::vector<uint8_t> wo_tmp(static_cast<size_t>(spec.n_embd) * rt.rb_wo_local);
          for (int i = 0; i < spec.n_embd; ++i) {
            std::memcpy(wo_tmp.data() + static_cast<size_t>(i) * rt.rb_wo_local,
                        lw.wo.ptr() + static_cast<size_t>(i) * full_wo_rb + wo_col_off_b,
                        rt.rb_wo_local);
          }
          rt.d_wo = upload_fitq_sp_matrix(rt.attn_type, wo_tmp.data(), spec.n_embd, rt.rb_wo_local, rt.q_local, rt.wo_is_sp, &rs.w_arena);
        }

        // Slice pre-zeroed `rs.kv_arena` for per-slot SWA rings + unified Paged Global KV Pool:
        rt.swa_ring_cap = ls.is_sliding
                              ? plan::compute_swa_ring_cap_tokens(ls.sliding_window, cfg.max_context, max_batch)
                              : 0;
        rt.kv_cap_tokens = ls.is_sliding
                               ? plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, max_batch, kMaxSpecWindow)
                               : (global_scratch_base + kMaxSpecWindow + 8);
        const size_t total_kv_toks = ls.is_sliding
                                         ? (static_cast<size_t>(rt.kv_cap_tokens) * static_cast<size_t>(num_slots))
                                         : static_cast<size_t>(rt.kv_cap_tokens);
        const size_t kv_bytes = total_kv_toks * tp2_kv_row_bytes(rt.kv_local, kv_fmt);
        rt.d_k_cache = rs.kv_arena.take(kv_bytes);
        rt.d_v_cache = rs.kv_arena.take(kv_bytes);
        if (kv_fmt != kern::gpu::kKvFmtFp16) {
          const size_t sc_bytes = total_kv_toks * static_cast<size_t>(rt.n_head_kv_local) * sizeof(__half);
          rt.d_k_scale = reinterpret_cast<__half*>(rs.kv_arena.take(sc_bytes));
          rt.d_v_scale = reinterpret_cast<__half*>(rs.kv_arena.take(sc_bytes));
        }

        // Column-parallel Gate+Up & Row-parallel Down FFN sharding (`W in {2, 4}`)
        rt.ffn_type = lw.ffn_gate.type;
        const int ff_off = rsl.ff_off;
        rt.ff_local = rsl.ff_l;
        rs.max_ff_local = std::max(rs.max_ff_local, rt.ff_local);

        rt.rb_gu = lw.ffn_gate.row_bytes();
        const std::pair<const uint8_t*, int> gu_segs[2] = {
            {lw.ffn_gate.ptr() + static_cast<size_t>(ff_off) * rt.rb_gu, rt.ff_local},
            {lw.ffn_up.ptr() + static_cast<size_t>(ff_off) * rt.rb_gu, rt.ff_local},
        };
        rt.d_gate_up = upload_fitq_sp_concat(
            rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(gu_segs, 2),
            rt.rb_gu, spec.n_embd, rt.gu_is_sp, &rs.w_arena);

        const size_t full_down_rb = lw.ffn_down.row_bytes();
        const size_t dn_col_off_b = (ff_off > 0) ? vx::quant::row_bytes(rt.ffn_type, ff_off) : 0;
        rt.rb_down_local = vx::quant::row_bytes(rt.ffn_type, rt.ff_local);
        {
          std::vector<uint8_t> down_tmp(static_cast<size_t>(spec.n_embd) * rt.rb_down_local);
          for (int i = 0; i < spec.n_embd; ++i) {
            std::memcpy(down_tmp.data() + static_cast<size_t>(i) * rt.rb_down_local,
                        lw.ffn_down.ptr() + static_cast<size_t>(i) * full_down_rb + dn_col_off_b,
                        rt.rb_down_local);
          }
          rt.d_down = upload_fitq_sp_matrix(
              rt.ffn_type, down_tmp.data(), spec.n_embd, rt.rb_down_local, rt.ff_local, rt.down_is_sp, &rs.w_arena);
        }

        // Gemma-4 PLE per-layer weights (replicated on both ranks):
        if (has_ple && !lw.ple_inp_gate.empty() && !lw.ple_proj.empty()) {
          rt.d_ple_inp_gate = upload_fp32_slice(lw.ple_inp_gate);
          rt.d_ple_proj = upload_fp32_slice(lw.ple_proj);
          rt.d_ple_post_norm = upload_fp32_slice(lw.ple_post_norm);
        }

        // Runtime GGUF LoRA TP=2 sharded upload:
        //   - Col-parallel (`wq`, `wk`, `wv`, `wgate`, `ffn_gate`, `ffn_up`): full `A`, row-sliced `B[off..off+local)`.
        //   - Row-parallel (`wo`, `ffn_down`): col-sliced `A[:, off..off+local)`, full `B` -> exact sum via existing AllReduce!
        if (has_lora && l < static_cast<int>(cfg.lora_stack->layers.size())) {
          const auto& ll = cfg.lora_stack->layers[static_cast<size_t>(l)];
          auto upload_col_par = [](const std::vector<lora::LoraPair>& src, int out_off, int local_out,
                                   std::vector<Tp2LoraGpuPair>& dst) {
            dst.reserve(src.size());
            for (const auto& p : src) {
              Tp2LoraGpuPair gp;
              gp.rank = p.rank;
              gp.in_dim = p.in_dim;
              gp.out_dim = local_out;
              gp.scale = p.scale;
              gp.d_a = upload_fp32_raw(p.a_f32.data(), p.a_f32.size());
              gp.d_b = upload_fp32_raw(p.b_f32.data() + static_cast<size_t>(out_off) * static_cast<size_t>(p.rank),
                                       static_cast<size_t>(local_out) * static_cast<size_t>(p.rank));
              dst.push_back(gp);
            }
          };
          auto upload_row_par = [](const std::vector<lora::LoraPair>& src, int in_off, int local_in,
                                   std::vector<Tp2LoraGpuPair>& dst) {
            dst.reserve(src.size());
            for (const auto& p : src) {
              std::vector<float> a_slice(static_cast<size_t>(p.rank) * static_cast<size_t>(local_in));
              for (int rr = 0; rr < p.rank; ++rr) {
                std::memcpy(a_slice.data() + static_cast<size_t>(rr) * static_cast<size_t>(local_in),
                            p.a_f32.data() + static_cast<size_t>(rr) * static_cast<size_t>(p.in_dim) + static_cast<size_t>(in_off),
                            static_cast<size_t>(local_in) * sizeof(float));
              }
              Tp2LoraGpuPair gp;
              gp.rank = p.rank;
              gp.in_dim = local_in;
              gp.out_dim = p.out_dim;
              gp.scale = p.scale;
              gp.d_a = upload_fp32_raw(a_slice.data(), a_slice.size());
              gp.d_b = upload_fp32_raw(p.b_f32.data(), p.b_f32.size());
              dst.push_back(gp);
            }
          };
          upload_col_par(ll.wq, q_off, rt.q_local, rt.lora_wq);
          upload_col_par(ll.wk, kv_off, rt.kv_local, rt.lora_wk);
          if (!ls.k_eq_v) upload_col_par(ll.wv, kv_off, rt.kv_local, rt.lora_wv);
          if (ls.has_attn_gate) upload_col_par(ll.wgate, q_off, rt.q_local, rt.lora_wgate);
          upload_row_par(ll.wo, q_off, rt.q_local, rt.lora_wo);
          upload_col_par(ll.ffn_gate, ff_off, rt.ff_local, rt.lora_ffn_gate);
          upload_col_par(ll.ffn_up, ff_off, rt.ff_local, rt.lora_ffn_up);
          upload_row_par(ll.ffn_down, ff_off, rt.ff_local, rt.lora_ffn_down);
        }
      }
      if (rs.kv_arena.cursor != rs.kv_arena.total || rs.w_arena.cursor != rs.w_arena.total) {
        vx::fail("Tp2DenseEngine: rank {} DeviceArena size mismatch (kv {}/{}, w {}/{})",
                 r, rs.kv_arena.cursor, rs.kv_arena.total, rs.w_arena.cursor, rs.w_arena.total);
      }

      // Per-layer KV commit descriptors & SWA tree scratch slots
      {
        std::vector<Tp2LayerKvCommitDesc> h_kvd(static_cast<size_t>(spec.n_layer));
        std::vector<int32_t> h_tree_swa(static_cast<size_t>(spec.n_layer) * kMaxSpecWindow, 0);
        for (int l = 0; l < spec.n_layer; ++l) {
          const auto& rt = rs.layers[static_cast<size_t>(l)];
          h_kvd[static_cast<size_t>(l)].d_k = rt.d_k_cache;
          h_kvd[static_cast<size_t>(l)].d_v = rt.d_v_cache;
          h_kvd[static_cast<size_t>(l)].d_ks = rt.d_k_scale;
          h_kvd[static_cast<size_t>(l)].d_vs = rt.d_v_scale;
          h_kvd[static_cast<size_t>(l)].kv_dim = rt.kv_local;
          h_kvd[static_cast<size_t>(l)].n_head_kv = rt.n_head_kv_local;
          h_kvd[static_cast<size_t>(l)].swa_ring_cap = rt.swa_ring_cap;
          h_kvd[static_cast<size_t>(l)].is_sliding = spec.layers[l].is_sliding ? 1 : 0;
          if (spec.layers[l].is_sliding) {
            for (int m = 0; m < kMaxSpecWindow; ++m) {
              h_tree_swa[static_cast<size_t>(l) * kMaxSpecWindow + static_cast<size_t>(m)] = rt.swa_ring_cap + m;
            }
          }
        }
        AXD_TP2_CK(cudaMalloc(&rs.d_kv_commit_descs, h_kvd.size() * sizeof(Tp2LayerKvCommitDesc)));
        AXD_TP2_CK(cudaMemcpy(rs.d_kv_commit_descs, h_kvd.data(),
                              h_kvd.size() * sizeof(Tp2LayerKvCommitDesc), cudaMemcpyHostToDevice));
        AXD_TP2_CK(cudaMalloc(&rs.d_all_tree_slots_swa, h_tree_swa.size() * sizeof(int32_t)));
        AXD_TP2_CK(cudaMemcpy(rs.d_all_tree_slots_swa, h_tree_swa.data(),
                              h_tree_swa.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        for (int l = 0; l < spec.n_layer; ++l) {
          if (spec.layers[l].is_sliding) {
            rs.layers[static_cast<size_t>(l)].d_tree_slots_swa =
                rs.d_all_tree_slots_swa + static_cast<size_t>(l) * kMaxSpecWindow;
          }
        }
      }

      // Activation workspace
      const size_t mb = static_cast<size_t>(max_batch);
      const int max_k_dim = std::max({spec.n_embd, rs.max_q_local, rs.max_ff_local});
      AXD_TP2_CK(cudaMalloc(&rs.d_x, mb * spec.n_embd * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_x_norm, mb * spec.n_embd * sizeof(float)));
      rs.q_attn_slab_bytes = 2ull * mb * rs.max_q_local * sizeof(float);
      AXD_TP2_CK(cudaMalloc(&rs.d_q, rs.q_attn_slab_bytes));
      rs.d_attn_out = rs.d_q + mb * rs.max_q_local;
      AXD_TP2_CK(cudaMalloc(&rs.d_k_raw, mb * rs.max_kv_local * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_v_raw, mb * rs.max_kv_local * sizeof(float)));
      if (any_attn_gate) {
        AXD_TP2_CK(cudaMalloc(&rs.d_attn_gate, mb * rs.max_q_local * sizeof(float)));
      }
      AXD_TP2_CK(cudaMalloc(&rs.d_proj_tmp, mb * spec.n_embd * sizeof(float)));
      rs.gate_up_slab_bytes = 2ull * mb * rs.max_ff_local * sizeof(float);
      AXD_TP2_CK(cudaMalloc(&rs.d_gate_buf, rs.gate_up_slab_bytes));
      rs.d_up_buf = rs.d_gate_buf + mb * rs.max_ff_local;
      rs.d_h_buf = rs.d_gate_buf;
      AXD_TP2_CK(cudaMalloc(&rs.d_ffn_accum, mb * spec.n_embd * sizeof(float)));

      const int logit_cols = std::max(1, rs.head_local_rows);
      AXD_TP2_CK(cudaMalloc(&rs.d_logits, static_cast<size_t>(kMaxSpecWindow) * logit_cols * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_argmax, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_argmax_val, static_cast<size_t>(kMaxSpecWindow) * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_argmax_pval,
                            static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_argmax_pidx,
                            static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_top20_s1_val,
                            static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_top20_s1_idx,
                            static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_top20_val, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_top20_idx, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_positions, mb * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_slots_glob, mb * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_tree_mask, static_cast<size_t>(kMaxSpecWindow) * sizeof(uint32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_batch_slot_ids, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));
      {
        const size_t pt_bytes = static_cast<size_t>(num_slots) * static_cast<size_t>(page_table_stride) * sizeof(int32_t);
        AXD_TP2_CK(cudaMalloc(&rs.d_page_tables, pt_bytes));
        AXD_TP2_CK(cudaMemset(rs.d_page_tables, 0, pt_bytes));
      }
      if (has_ple) {
        rs.d_ple_model_proj = upload_fp32_slice(rw.ple_model_proj);
        rs.d_ple_proj_norm = upload_fp32_slice(rw.ple_proj_norm);
        const size_t ple_row = static_cast<size_t>(spec.n_layer) * static_cast<size_t>(spec.ple_dim);
        AXD_TP2_CK(cudaMalloc(&rs.d_ple_tok, mb * ple_row * sizeof(float)));
        AXD_TP2_CK(cudaMalloc(&rs.d_ple_all, mb * ple_row * sizeof(float)));
        AXD_TP2_CK(cudaMalloc(&rs.d_ple_gate, mb * static_cast<size_t>(spec.ple_dim) * sizeof(float)));
        AXD_TP2_CK(cudaMallocHost(&rs.h_ple_tok_pin, static_cast<size_t>(kMaxSpecWindow) * ple_row * sizeof(float)));
        rs.h_ple_tok_stage.resize(mb * ple_row);
      }
      if (has_lora) {
        AXD_TP2_CK(cudaMalloc(&rs.d_lora_tmp, mb * static_cast<size_t>(max_lora_rank) * sizeof(float)));
      }

      // Multi-GPU collective inboxes, deterministic row barriers (used by ALL 3 fused transports!),
      // and double-buffered bulk prefill staging buffers.
      {
        const size_t bar_bytes = row_bar_bytes();
        AXD_TP2_CK(cudaMalloc(&rs.d_row_bars, bar_bytes));
        AXD_TP2_CK(cudaMemset(rs.d_row_bars, 0, bar_bytes));
      }
      if (transport != TpCommTransport::HostMailboxLl8) {
        const size_t data_bytes = comm_data_bytes();
        const size_t flag_bytes = comm_flag_bytes();
        for (int p = 0; p < n_peers; ++p) {
          AXD_TP2_CK(cudaMalloc(&rs.d_comm_data[p], data_bytes));
          AXD_TP2_CK(cudaMemset(rs.d_comm_data[p], 0, data_bytes));
          AXD_TP2_CK(cudaMalloc(&rs.d_comm_flag[p], flag_bytes));
          AXD_TP2_CK(cudaMemset(rs.d_comm_flag[p], 0, flag_bytes));
        }
      } else {
        AXD_TP2_CK(cudaHostGetDevicePointer(&rs.d_ll8_host_mapped, h_ll8_shared, 0));
        AXD_TP2_CK(cudaHostGetDevicePointer(&rs.d_torq_flag_host_mapped, h_torq_flag_shared, 0));
      }
      for (int b = 0; b < 2; ++b) {
        AXD_TP2_CK(cudaMalloc(&rs.d_bulk_tx[b], bulk_tx_bytes));
        const int rx_cnt = (transport == TpCommTransport::HostMailboxLl8) ? 1 : n_peers;
        for (int p = 0; p < rx_cnt; ++p) {
          AXD_TP2_CK(cudaMalloc(&rs.d_bulk_rx[b][p], bulk_buf_bytes + 64));
        }
      }
      if (transport == TpCommTransport::HostMailboxLl8) {
        for (int b = 0; b < 2; ++b) {
          AXD_TP2_CK(cudaMallocHost(&rs.h_bulk_tx_pin[b], std::max(bulk_fp32_bytes, bulk_fp16_bytes) + 64));
        }
        rs.h_bulk_row_tmp.resize(static_cast<size_t>(spec.n_embd));
      }
      AXD_TP2_CK(cudaMalloc(&rs.d_timeout_flag, sizeof(uint32_t)));
      AXD_TP2_CK(cudaMemset(rs.d_timeout_flag, 0, sizeof(uint32_t)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_timeout_pin, sizeof(uint32_t)));
      *rs.h_timeout_pin = 0u;

      const int max_nb128 = (max_k_dim + 127) / 128;
      if (!(rs.use_wmma_fp16 && !cfg.exact_fp32_fitq)) {
        AXD_TP2_CK(cudaMalloc(&rs.d_xq, mb * max_nb128 * sizeof(kern::gpu::FitqAct128)));
      }
      if (cfg.exact_fp32_fitq) {
        AXD_TP2_CK(cudaMalloc(&rs.d_x_rot, mb * max_nb128 * 128 * sizeof(float)));
        AXD_TP2_CK(cudaMalloc(&rs.d_x_sum, mb * max_nb128 * sizeof(float)));
      }
      if (rs.use_wmma_fp16) {
        AXD_TP2_CK(cudaMalloc(&rs.d_x_rot_f16, mb * max_nb128 * 128 * sizeof(__half)));
        if (rs.max_ff_local > 0) {
          size_t free_b = 0, total_b = 0;
          if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const uint64_t rank_tap_total = static_cast<uint64_t>(max_batch) * tap_bytes_per_tok;
            const uint64_t post_init_reserve =
                (r == 0) ? (plan.drafter_vram_bytes + rank_tap_total + std::max(plan.mmproj_vram_bytes, cfg.reserved_vram_after_engine))
                         : ((cfg.tp2_dflash_sharded ? plan.drafter_vram_bytes : 0ull) + rank_tap_total);
            const uint64_t avail_after = (static_cast<uint64_t>(free_b) > post_init_reserve)
                                             ? (static_cast<uint64_t>(free_b) - post_init_reserve)
                                             : 0ull;
            // Prefer 2x max_ff_local scratch (~254 MiB) when ample VRAM is free so Gate+Up runs in 2 strips
            // and Down runs in 1 single cuBLAS HMMA.884 GEMM during Prefill!
            const size_t full_2x = 2ull * static_cast<size_t>(rs.max_ff_local) * spec.n_embd * sizeof(__half);
            const size_t full_1x = static_cast<size_t>(rs.max_ff_local) * spec.n_embd * sizeof(__half);
            const size_t cap_b = (max_batch >= 1024 && avail_after > static_cast<uint64_t>(full_2x) + (256ull << 20))
                                     ? full_2x
                                     : ((max_batch >= 1024) ? full_1x : std::min<size_t>(full_1x, 160ull << 20));
            constexpr uint64_t kHeadroom = 64ull << 20;
            const size_t min_scratch = std::min<size_t>(cap_b, 32ull << 20);
            if (min_scratch > 0 && avail_after > kHeadroom + min_scratch) {
              const uint64_t avail_net = avail_after - kHeadroom;
              const uint64_t max_safe =
                  (avail_net >= (16ull << 20)) ? (avail_net & ~((16ull << 20) - 1ull)) : avail_net;
              size_t try_b = std::min<size_t>(cap_b, static_cast<size_t>(max_safe));
              while (try_b >= min_scratch) {
                if (cudaMalloc(&rs.d_w_full_f16, try_b) == cudaSuccess) {
                  rs.w_full_f16_bytes = try_b;
                  break;
                }
                (void)cudaGetLastError();
                rs.d_w_full_f16 = nullptr;
                rs.w_full_f16_bytes = 0;
                const size_t next_b = (try_b >= (32ull << 20)) ? ((try_b / 2) & ~((16ull << 20) - 1ull)) : 0;
                if (next_b >= try_b) break;
                try_b = next_b;
              }
            }
          }
        }
      }

      rs.h_embd_stage.resize(mb * spec.n_embd);
      AXD_TP2_CK(cudaMallocHost(&rs.h_embd_stage_pin, static_cast<size_t>(kMaxSpecWindow) * spec.n_embd * sizeof(float)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_argmax_pin, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_argmax_val_pin, static_cast<size_t>(kMaxSpecWindow) * sizeof(float)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_top20_val_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_top20_idx_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
      if (rs.head_local_rows > 0) {
        AXD_TP2_CK(cudaMallocHost(&rs.h_logits_pin,
                                  static_cast<size_t>(kMaxSpecWindow) * rs.head_local_rows * sizeof(float)));
      }
      AXD_TP2_CK(cudaMallocHost(&rs.h_step_meta_pin, sizeof(Tp2StepMeta)));
      AXD_TP2_CK(cudaMalloc(&rs.d_step_meta, sizeof(Tp2StepMeta)));
      if (is_vtq_type(embd_type) && (spec.n_embd % 128 == 0) && embd_rb > 0) {
        const size_t raw_stage_b = mb * embd_rb;
        AXD_TP2_CK(cudaMallocHost(&rs.h_embd_raw_pin, raw_stage_b));
        AXD_TP2_CK(cudaMalloc(&rs.d_embd_raw_stage, raw_stage_b + 64));
      }
    });

    common_sm_count = rk[0].sm_count;
    for (int r = 1; r < world; ++r) common_sm_count = std::min(common_sm_count, rk[r].sm_count);
    common_sm_count = std::max(1, common_sm_count);

    cudaDeviceProp p0{};
    (void)cudaGetDeviceProperties(&p0, rk[0].dev);
    std::string dev_list, head_list;
    for (int r = 0; r < world; ++r) {
      if (r > 0) { dev_list += ","; head_list += ", "; }
      dev_list += std::to_string(rk[r].dev);
      head_list += std::to_string(rk[r].head_local_rows);
    }
    const char* kv_str = (kv_fmt == kern::gpu::kKvFmtQ4Fwht) ? "Q4-FWHT" : (kv_int8 ? "INT8" : "FP16");
    std::printf("[TP=%d] devs=[%s] (%s) | link=%s | max_batch=%d (tile=%d%s) | slots=%d | kv=%s (paged pool=%d tok) | head_shard=[%s]%s%s%s\n",
                world, dev_list.c_str(), p0.name,
                tp_transport_label(transport, use_ll_f16, use_cta_torq, use_nvlink_ll16),
                max_batch, bulk_tile_rows,
                (transport == TpCommTransport::HostMailboxLl8) ? (use_host_cross_dma ? ",cross-dma" : ",cpu-pool") : "",
                num_slots, kv_str, total_global_blocks * kKvPageSize,
                head_list.c_str(),
                keep_r0_full_head ? " (rank0 full head for DFlash)" : "",
                has_ple ? " | PLE" : "",
                has_lora ? " | LoRA" : "");
  }

  void clear_decode_graphs() {
    exec->run_all([&](int r) {
      for (auto& g : rk[r].decode_graphs) {
        if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      }
      rk[r].decode_graphs.clear();
    });
  }

  ~State() {
    if (dec_prof_enabled && dec_prof_steps > 0) {
      const char* names[17] = {
          "Embed", "AttnNorm+Rot", "QKV+Gate_Lin", "QKVPrep+KVWr",
          "FlashAttn_SWA", "FlashAttn_Glob", "AttnGate+Rot", "Wo_Lin",
          "TP_AR_Attn", "PostNorm+Res", "FFNNorm+Rot", "GateUp_Lin",
          "SwiGLU+Rot", "Down_Lin", "TP_AR_FFN", "LMHead_Lin", "Argmax/Top20"};
      double sum_ms = 0.0;
      for (int i = 0; i < 17; ++i) sum_ms += rk[0].dec_prof_ms[i];
      std::fprintf(stderr, "[TP%d-DEC-PROF] steps=%d last_M=%d rank0_avg=%.3f ms/step (sum=%.1f ms):\n",
                   world, dec_prof_steps, dec_prof_last_m, sum_ms / dec_prof_steps, sum_ms);
      for (int i = 0; i < 17; ++i) {
        std::fprintf(stderr, "  %-15s %7.3f ms/step (%5.1f%%)\n", names[i],
                     rk[0].dec_prof_ms[i] / dec_prof_steps,
                     sum_ms > 0.0 ? (100.0 * rk[0].dec_prof_ms[i] / sum_ms) : 0.0);
      }
    }

    if (exec) {
      clear_decode_graphs();
      exec->run_all([&](int r) {
        auto& rs = rk[r];
        if (rs.compute_stream) (void)cudaStreamSynchronize(rs.compute_stream);
        for (int p = 0; p < kern::tp2::kMaxTpPeers; ++p) {
          if (rs.comm_streams[p]) (void)cudaStreamSynchronize(rs.comm_streams[p]);
        }
        auto cf = [](void* p) { if (p) (void)cudaFree(p); };
        auto chf = [](void* p) { if (p) (void)cudaFreeHost(p); };
        for (auto& rt : rs.layers) {
          cf(rt.d_ple_inp_gate); cf(rt.d_ple_proj); cf(rt.d_ple_post_norm);
          auto free_lora = [&](std::vector<Tp2LoraGpuPair>& vec) {
            for (auto& gp : vec) { cf(gp.d_a); cf(gp.d_b); }
          };
          free_lora(rt.lora_wq); free_lora(rt.lora_wk); free_lora(rt.lora_wv);
          free_lora(rt.lora_wgate); free_lora(rt.lora_wo);
          free_lora(rt.lora_ffn_gate); free_lora(rt.lora_ffn_up); free_lora(rt.lora_ffn_down);
        }
        rs.kv_arena.free_all();
        rs.w_arena.free_all();
        cf(rs.d_output_norm); cf(rs.d_output_head);
        cf(rs.d_kv_commit_descs); cf(rs.d_all_tree_slots_swa);
        cf(rs.d_x); cf(rs.d_x_norm); cf(rs.d_q); cf(rs.d_k_raw); cf(rs.d_v_raw); cf(rs.d_attn_gate);
        cf(rs.d_proj_tmp); cf(rs.d_gate_buf); cf(rs.d_ffn_accum); cf(rs.d_logits);
        cf(rs.d_argmax); cf(rs.d_argmax_val); cf(rs.d_argmax_pval); cf(rs.d_argmax_pidx);
        cf(rs.d_top20_s1_val); cf(rs.d_top20_s1_idx); cf(rs.d_top20_val); cf(rs.d_top20_idx);
        cf(rs.d_positions); cf(rs.d_slots_glob); cf(rs.d_tree_mask); cf(rs.d_batch_slot_ids); cf(rs.d_page_tables);
        cf(rs.d_ple_model_proj); cf(rs.d_ple_proj_norm); cf(rs.d_ple_tok); cf(rs.d_ple_all); cf(rs.d_ple_gate);
        chf(rs.h_ple_tok_pin);
        cf(rs.d_lora_tmp);
        cf(rs.d_xq); cf(rs.d_x_rot); cf(rs.d_x_sum); cf(rs.d_x_rot_f16); cf(rs.d_w_full_f16);
        for (int p = 0; p < kern::tp2::kMaxTpPeers; ++p) {
          cf(rs.d_comm_data[p]);
          cf(rs.d_comm_flag[p]);
          cf(rs.d_bulk_rx[0][p]);
          cf(rs.d_bulk_rx[1][p]);
        }
        cf(rs.d_row_bars); cf(rs.d_bulk_tx[0]); cf(rs.d_bulk_tx[1]); cf(rs.d_timeout_flag);
        cf(rs.d_tap_bf16); cf(rs.d_embd_raw_stage); cf(rs.d_step_meta);
        chf(rs.h_bulk_tx_pin[0]); chf(rs.h_bulk_tx_pin[1]);
        chf(rs.h_timeout_pin); chf(rs.h_embd_raw_pin); chf(rs.h_embd_stage_pin);
        chf(rs.h_argmax_pin); chf(rs.h_argmax_val_pin);
        chf(rs.h_top20_val_pin); chf(rs.h_top20_idx_pin); chf(rs.h_logits_pin); chf(rs.h_step_meta_pin);
        if (rs.ev_embd_raw_copied) (void)cudaEventDestroy(rs.ev_embd_raw_copied);
        for (int b = 0; b < 2; ++b) {
          if (rs.ev_pack_done[b]) (void)cudaEventDestroy(rs.ev_pack_done[b]);
          if (rs.ev_reduce_done[b]) (void)cudaEventDestroy(rs.ev_reduce_done[b]);
          if (rs.ev_h2d_done[b]) (void)cudaEventDestroy(rs.ev_h2d_done[b]);
          if (rs.ev_rx_free[b]) (void)cudaEventDestroy(rs.ev_rx_free[b]);
          for (int p = 0; p < kern::tp2::kMaxTpPeers; ++p) {
            if (rs.ev_push_done[b][p]) (void)cudaEventDestroy(rs.ev_push_done[b][p]);
            if (rs.ev_push2_done[b][p]) (void)cudaEventDestroy(rs.ev_push2_done[b][p]);
          }
        }
        if (rs.pf_ev0) (void)cudaEventDestroy(rs.pf_ev0);
        if (rs.pf_ev1) (void)cudaEventDestroy(rs.pf_ev1);
        for (int p = 0; p < kern::tp2::kMaxTpPeers; ++p) {
          if (rs.comm_streams[p]) (void)cudaStreamDestroy(rs.comm_streams[p]);
        }
        if (rs.compute_stream) (void)cudaStreamDestroy(rs.compute_stream);
      });
      exec.reset();
    }
    if (h_page_tables_pin) {
      (void)cudaSetDevice(rk[0].dev);
      (void)cudaFreeHost(h_page_tables_pin);
      h_page_tables_pin = nullptr;
    }
    for (int b = 0; b < 2; ++b) {
      if (h_bulk_sum_pin[b]) {
        (void)cudaSetDevice(rk[0].dev);
        (void)cudaFreeHost(h_bulk_sum_pin[b]);
        h_bulk_sum_pin[b] = nullptr;
      }
    }
    if (h_torq_flag_shared) {
      (void)cudaSetDevice(rk[0].dev);
      (void)cudaFreeHost(h_torq_flag_shared);
      h_torq_flag_shared = nullptr;
    }
    if (h_ll8_shared) {
      (void)cudaSetDevice(rk[0].dev);
      (void)cudaFreeHost(h_ll8_shared);
      h_ll8_shared = nullptr;
    }
  }

  void stage_ple_tokens_h2d(int r, const int32_t* tokens, int M) {
    if (!has_ple) return;
    auto& rs = rk[r];
    const int total_ple = spec.n_layer * spec.ple_dim;
    const float tok_sc = std::sqrt(static_cast<float>(spec.ple_dim));
    const bool use_pinned = (M <= kMaxSpecWindow && rs.h_ple_tok_pin != nullptr);
    float* dst_base = use_pinned ? rs.h_ple_tok_pin : rs.h_ple_tok_stage.data();
    for (int m = 0; m < M; ++m) {
      const int32_t tid = tokens[m];
      float* dst = dst_base + static_cast<size_t>(m) * static_cast<size_t>(total_ple);
      vx::quant::dequant_row(ple_table_type, h_ple_table.data() + static_cast<size_t>(tid) * ple_table_rb,
                             total_ple, dst);
      for (int i = 0; i < total_ple; ++i) dst[i] *= tok_sc;
    }
    AXD_TP2_CK(cudaMemcpyAsync(rs.d_ple_tok, dst_base,
                               static_cast<size_t>(M) * static_cast<size_t>(total_ple) * sizeof(float),
                               cudaMemcpyHostToDevice, rs.compute_stream));
  }

  void apply_lora_gpu(int r, const std::vector<Tp2LoraGpuPair>& pairs,
                      const float* d_in, int ldin,
                      float* d_out, int ldout, int M) const {
    const auto& rs = rk[r];
    if (pairs.empty() || !rs.d_lora_tmp) return;
    for (const auto& gp : pairs) {
      kern::gpu::launch_fp32_gemm_nt(rs.compute_stream, d_in, ldin, gp.d_a, gp.in_dim,
                                     rs.d_lora_tmp, gp.rank, M, gp.rank, gp.in_dim, 1.0f, /*accumulate=*/false);
      kern::gpu::launch_fp32_gemm_nt(rs.compute_stream, rs.d_lora_tmp, gp.rank, gp.d_b, gp.rank,
                                     d_out, ldout, M, gp.out_dim, gp.rank, gp.scale, /*accumulate=*/true);
    }
  }

  void exec_cow_copies_both(const std::vector<std::pair<int32_t, int32_t>>& copies) {
    if (copies.empty()) return;
    exec->run_both([&](int r) {
      auto& rs = rk[r];
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        if (ls.is_sliding) continue;
        const auto& rt = rs.layers[static_cast<size_t>(l)];
        const size_t row_b = tp2_kv_row_bytes(rt.kv_local, kv_fmt);
        const size_t tot_b = static_cast<size_t>(kKvPageSize) * row_b;
        const int grid = std::max(1, std::min(256, static_cast<int>((tot_b + 255) / 256)));
        for (const auto& [dst_pb, src_pb] : copies) {
          kern::gpu::k_copy_kv_tokens_raw<<<grid, 256, 0, rs.compute_stream>>>(
              rt.d_k_cache, rt.d_v_cache, rt.d_k_scale, rt.d_v_scale,
              row_b, rt.n_head_kv_local,
              static_cast<size_t>(src_pb) << kKvPageShift,
              static_cast<size_t>(dst_pb) << kKvPageShift,
              kKvPageSize);
        }
      }
    });
  }

  void copy_swa_window_from_donor_both(int donor_slot, int dst_slot, int prefix_len, int& out_valid_from) {
    out_valid_from = 0;
    if (donor_slot == dst_slot || prefix_len <= 0 || !any_sliding_layers) return;
    int max_copy_start = 0;
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      if (!ls.is_sliding) continue;
      max_copy_start = std::max(max_copy_start, std::max(0, prefix_len - ls.sliding_window));
    }
    exec->run_both([&](int r) {
      auto& rs = rk[r];
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        if (!ls.is_sliding) continue;
        const auto& rt = rs.layers[static_cast<size_t>(l)];
        const int copy_start = std::max(0, prefix_len - ls.sliding_window);
        const int count = prefix_len - copy_start;
        if (count <= 0) continue;
        const size_t row_b = tp2_kv_row_bytes(rt.kv_local, kv_fmt);
        const size_t donor_base = static_cast<size_t>(donor_slot) * static_cast<size_t>(rt.kv_cap_tokens);
        const size_t dst_base = static_cast<size_t>(dst_slot) * static_cast<size_t>(rt.kv_cap_tokens);
        const int r0 = copy_start % rt.swa_ring_cap;
        const int n1 = std::min(count, rt.swa_ring_cap - r0);
        const int n2 = count - n1;
        auto launch_copy = [&](int ring_off, int n_tok) {
          if (n_tok <= 0) return;
          const size_t tot_b = static_cast<size_t>(n_tok) * row_b;
          const int grid = std::max(1, std::min(512, static_cast<int>((tot_b + 255) / 256)));
          kern::gpu::k_copy_kv_tokens_raw<<<grid, 256, 0, rs.compute_stream>>>(
              rt.d_k_cache, rt.d_v_cache, rt.d_k_scale, rt.d_v_scale,
              row_b, rt.n_head_kv_local,
              donor_base + static_cast<size_t>(ring_off),
              dst_base + static_cast<size_t>(ring_off),
              n_tok);
        };
        launch_copy(r0, n1);
        if (n2 > 0) launch_copy(0, n2);
      }
    });
    out_valid_from = max_copy_start;
  }

  bool can_gpu_dequant_vtq_embd(int r) const {
    return is_vtq_type(embd_type) && (spec.n_embd % 128 == 0) &&
           rk[r].h_embd_raw_pin != nullptr && rk[r].d_embd_raw_stage != nullptr;
  }

  void stage_embeddings_h2d_only(int r, const int32_t* tokens, int M, bool& out_gpu_vtq_deq) {
    auto& rs = rk[r];
    out_gpu_vtq_deq = can_gpu_dequant_vtq_embd(r);
    if (out_gpu_vtq_deq) {
      if (rs.embd_raw_copy_pending) {
        AXD_TP2_CK(cudaEventSynchronize(rs.ev_embd_raw_copied));
        rs.embd_raw_copy_pending = false;
      }
      for (int m = 0; m < M; ++m) {
        const int32_t tid = tokens[m];
        if (tid < 0 || tid >= spec.n_vocab) vx::fail("Tp2Impl: token_id {} out of range [0, {})", tid, spec.n_vocab);
        std::memcpy(rs.h_embd_raw_pin + static_cast<size_t>(m) * embd_rb,
                    h_token_embd.data() + static_cast<size_t>(tid) * embd_rb,
                    embd_rb);
      }
      AXD_TP2_CK(cudaMemcpyAsync(rs.d_embd_raw_stage, rs.h_embd_raw_pin,
                                 static_cast<size_t>(M) * embd_rb,
                                 cudaMemcpyHostToDevice, rs.compute_stream));
      stage_ple_tokens_h2d(r, tokens, M);
      AXD_TP2_CK(cudaEventRecord(rs.ev_embd_raw_copied, rs.compute_stream));
      rs.embd_raw_copy_pending = true;
      return;
    }
    const bool use_pinned = (M <= kMaxSpecWindow && rs.h_embd_stage_pin != nullptr);
    if (use_pinned && rs.embd_raw_copy_pending) {
      AXD_TP2_CK(cudaEventSynchronize(rs.ev_embd_raw_copied));
      rs.embd_raw_copy_pending = false;
    }
    float* dst_base = use_pinned ? rs.h_embd_stage_pin : rs.h_embd_stage.data();
    for (int m = 0; m < M; ++m) {
      const int32_t tid = tokens[m];
      if (tid < 0 || tid >= spec.n_vocab) vx::fail("Tp2Impl: token_id {} out of range [0, {})", tid, spec.n_vocab);
      float* dst = dst_base + static_cast<size_t>(m) * spec.n_embd;
      vx::quant::dequant_row(embd_type, h_token_embd.data() + static_cast<size_t>(tid) * embd_rb, spec.n_embd, dst);
      if (spec.embd_scale != 1.0f) {
        for (int i = 0; i < spec.n_embd; ++i) dst[i] *= spec.embd_scale;
      }
    }
    AXD_TP2_CK(cudaMemcpyAsync(rs.d_x, dst_base,
                               static_cast<size_t>(M) * spec.n_embd * sizeof(float),
                               cudaMemcpyHostToDevice, rs.compute_stream));
    stage_ple_tokens_h2d(r, tokens, M);
    if (use_pinned) {
      AXD_TP2_CK(cudaEventRecord(rs.ev_embd_raw_copied, rs.compute_stream));
      rs.embd_raw_copy_pending = true;
    }
  }

  void run_embedding_gpu_ops(int r, int M, bool gpu_vtq_deq) {
    auto& rs = rk[r];
    if (gpu_vtq_deq) {
      (void)kern::vtq_gpu::launch_dequant_vtq_rows_f32(
          rs.compute_stream, embd_type, rs.d_embd_raw_stage, M, spec.n_embd, spec.embd_scale, rs.d_x);
    }
    if (spec.has_embed_norm) {
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rs.compute_stream>>>(
          rs.d_x, spec.n_embd, nullptr, spec.n_embd, spec.rms_eps, /*add_unit_offset=*/false,
          rs.d_x, spec.n_embd);
    }
  }

  bool skip_int8_xq(int r) const {
    return rk[r].use_wmma_fp16 && !cfg.exact_fp32_fitq;
  }

  void quant_fitq_act(int r, const float* d_in, int ld, int M, int K, bool vtq_r64 = false) {
    auto& rs = rk[r];
    const bool f16_rot = rs.use_wmma_fp16;
    const bool skip_i8 = skip_int8_xq(r);
    kern::gpu::launch_quantize_fitq_act(rs.compute_stream, d_in, ld, M, K,
                                        skip_i8 ? nullptr : rs.d_xq,
                                        cfg.exact_fp32_fitq ? rs.d_x_rot : nullptr,
                                        cfg.exact_fp32_fitq ? rs.d_x_sum : nullptr,
                                        f16_rot ? rs.d_x_rot_f16 : nullptr,
                                        vtq_r64);
  }

  void resolve_unpack_scratch(int r, bool in_ffn_phase, void*& scratch_ptr, size_t& scratch_b) const {
    const auto& rs = rk[r];
    scratch_ptr = nullptr;
    scratch_b = 0;
    if (!cfg.exact_fp32_fitq && cfg.allow_imma) {
      if (rs.d_w_full_f16 != nullptr && rs.w_full_f16_bytes > 0) {
        scratch_ptr = rs.d_w_full_f16;
        scratch_b = rs.w_full_f16_bytes;
      } else {
        scratch_ptr = in_ffn_phase ? static_cast<void*>(rs.d_q) : static_cast<void*>(rs.d_gate_buf);
        scratch_b = in_ffn_phase ? rs.q_attn_slab_bytes : rs.gate_up_slab_bytes;
      }
    }
  }

  void linear_gpu_segs(int r, uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                       const float* d_in, int ld, int M, const kern::gpu::OutSeg4& out_segs,
                       bool accumulate, bool in_ffn_phase, bool fitq_sp) {
    auto& rs = rk[r];
    void* scratch_ptr = nullptr;
    size_t scratch_b = 0;
    resolve_unpack_scratch(r, in_ffn_phase, scratch_ptr, scratch_b);
    kern::gpu::launch_dense_linear_segs_cuda(
        rs.compute_stream, type, d_w, rb, N, K,
        d_in, ld, rs.d_xq, rs.d_x_rot, rs.d_x_sum, M, out_segs,
        accumulate, cfg.exact_fp32_fitq, cfg.allow_imma,
        rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
        cfg.force_wmma_fp16, scratch_ptr, scratch_b, fitq_sp);
  }

  void linear_gpu(int r, uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                  const float* d_in, int ld, int M, float* d_out, int ldy, bool accumulate,
                  bool in_ffn_phase = false, bool fitq_sp = false) {
    linear_gpu_segs(r, type, d_w, rb, N, K, d_in, ld, M, kern::gpu::OutSeg4::single(d_out, N, ldy),
                    accumulate, in_ffn_phase, fitq_sp);
  }

  void maybe_prefetch_vtq_strip0(int r, uint32_t type, const uint8_t* d_w, int N_total, int K,
                                 int first_seg_rows, bool is_qp, bool is_prefill_chunk, int M) {
    const auto& rs = rk[r];
    if (!is_prefill_chunk || M < 32 || !is_vtq_type(type) || !rs.use_wmma_fp16 || cfg.exact_fp32_fitq || !cfg.allow_imma) return;
    if (rs.d_w_full_f16 == nullptr || rs.w_full_f16_bytes == 0) return;
    kern::gpu::prefetch_vtq_strip0_cuda(rs.compute_stream, type, d_w, N_total, K, first_seg_rows,
                                        rs.d_w_full_f16, rs.w_full_f16_bytes, is_qp);
  }

  // Symmetric W-GPU (`W in {2, 4}`) AllReduce called from inside `exec->run_all`:
  //   - Decode / SpecTree (`M <= kMaxSpecWindow` & `use_ll`): NVLink TORQ, PCIe P2P LL8, or Mapped Host LL8 (100% CUDA Graph safe!)
  //   - Bulk Prefill (`M > kMaxSpecWindow` or `!use_ll`): Multi-stream P2P DMA or parallel AVX2 host reduction.
  void allreduce_tp2(int r, float* d_buf, float* d_res_x_opt, int M, int sync_id, bool use_ll) {
    auto& rs = rk[r];
    const int n_peers = world - 1;
    const int total = M * spec.n_embd;
    if (use_ll) {
      const int slot = sync_id & (kern::tp2::kTp2Slots - 1);
      const auto peers = build_ll_peers(r, slot);
      const bool eff_cta_torq =
          use_cta_torq &&
          (transport == TpCommTransport::NvLinkTorq ||
           (transport == TpCommTransport::HostMailboxLl8 && (M >= 2 || force_host_torq_m1)) ||
           (transport == TpCommTransport::PcieP2pLl8 && (M >= 2 || force_pcie_torq_m1)));
      if (transport == TpCommTransport::NvLinkTorq && use_nvlink_ll16) {
        kern::tp2::launch_tpn_ll16_allreduce(
            rs.compute_stream, use_ll_f16, world, r,
            d_buf, d_res_x_opt, total, peers,
            &rs.d_step_meta->tp_epoch, sync_id, common_sm_count, rs.d_timeout_flag);
      } else if (transport == TpCommTransport::NvLinkTorq && !eff_cta_torq) {
        kern::tp2::launch_tpn_torq_allreduce(
            rs.compute_stream, use_ll_f16, world, r,
            d_buf, d_res_x_opt, total, peers,
            &rs.d_step_meta->tp_epoch, sync_id, common_sm_count, rs.d_timeout_flag);
      } else if (eff_cta_torq) {
        const bool is_host = (transport == TpCommTransport::HostMailboxLl8);
        const bool is_nvlink = (transport == TpCommTransport::NvLinkTorq);
        const size_t my_idx = static_cast<size_t>(slot) * static_cast<size_t>(world) + static_cast<size_t>(r);
        uint64_t* my_tx = is_host ? (rs.d_ll8_host_mapped + my_idx * ll8_slot_stride_u64) : nullptr;
        uint32_t* my_tx_flag = is_host ? (rs.d_torq_flag_host_mapped + my_idx * comm_flag_slot_stride_u32) : nullptr;
        kern::tp2::launch_tpn_cta_torq_allreduce(
            rs.compute_stream, use_ll_f16, is_host, world, r,
            d_buf, d_res_x_opt, total, my_tx, my_tx_flag, peers,
            &rs.d_step_meta->tp_epoch, sync_id, common_sm_count, rs.d_timeout_flag, is_nvlink);
      } else {
        const bool is_host = (transport == TpCommTransport::HostMailboxLl8);
        uint64_t* my_tx = is_host
                              ? (rs.d_ll8_host_mapped +
                                 (static_cast<size_t>(slot) * static_cast<size_t>(world) + static_cast<size_t>(r)) *
                                     ll8_slot_stride_u64)
                              : nullptr;
        kern::tp2::launch_tpn_ll8_allreduce(
            rs.compute_stream, use_ll_f16, is_host, world, r,
            d_buf, d_res_x_opt, total, my_tx, peers,
            &rs.d_step_meta->tp_epoch, sync_id, common_sm_count, rs.d_timeout_flag);
      }
      return;
    }

    const int fp32_tile_rows = std::max(
        1, std::min(bulk_tile_rows, static_cast<int>(bulk_buf_bytes / (static_cast<size_t>(spec.n_embd) * sizeof(float)))));
    if (transport == TpCommTransport::HostMailboxLl8) {
      for (int b = 0; b < 2; ++b) {
        if (rs.h2d_sum_busy[b]) {
          AXD_TP2_CK(cudaEventSynchronize(rs.ev_h2d_done[b]));
          rs.h2d_sum_busy[b] = false;
        }
      }
      exec->host_barrier(r);
      for (int row0 = 0; row0 < M; row0 += fp32_tile_rows) {
        const int n_rows = std::min(fp32_tile_rows, M - row0);
        const size_t elem_off = static_cast<size_t>(row0) * static_cast<size_t>(spec.n_embd);
        const int elems = n_rows * spec.n_embd;
        const size_t bytes = static_cast<size_t>(elems) * sizeof(float);
        AXD_TP2_CK(cudaMemcpyAsync(rs.h_bulk_tx_pin[0], d_buf + elem_off, bytes, cudaMemcpyDeviceToHost, rs.compute_stream));
        AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
        exec->host_barrier(r);

        const void* src_pins[kMaxTpWorld] = {};
        for (int sr = 0; sr < world; ++sr) src_pins[sr] = rk[sr].h_bulk_tx_pin[0];
        const int r_lo = (r * n_rows) / world;
        const int r_hi = ((r + 1) * n_rows) / world;
        host_reduce_bulk_rows_fp32(src_pins, world, spec.n_embd, r_lo, r_hi, h_bulk_sum_pin[0]);
        exec->host_barrier(r);

        if (d_res_x_opt != nullptr) {
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_bulk_rx[0][0], h_bulk_sum_pin[0], bytes, cudaMemcpyHostToDevice, rs.compute_stream));
          kern::tp2::launch_tpn_vec_add_single_f32(
              rs.compute_stream, d_res_x_opt + elem_off, static_cast<const float*>(rs.d_bulk_rx[0][0]), elems);
        } else {
          AXD_TP2_CK(cudaMemcpyAsync(d_buf + elem_off, h_bulk_sum_pin[0], bytes, cudaMemcpyHostToDevice, rs.compute_stream));
        }
        AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
        exec->host_barrier(r);
      }
      return;
    }

    // P2P unfused bulk fallback: race-free multi-peer push protocol using slot 0.
    for (int row0 = 0; row0 < M; row0 += fp32_tile_rows) {
      const int n_rows = std::min(fp32_tile_rows, M - row0);
      const size_t elem_off = static_cast<size_t>(row0) * static_cast<size_t>(spec.n_embd);
      const int elems = n_rows * spec.n_embd;
      const size_t bytes = static_cast<size_t>(elems) * sizeof(float);

      AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[0], rs.compute_stream));
      for (int p = 0; p < n_peers; ++p) {
        auto& pr = rk[peer_global_rank(r, p)];
        const int my_on_pr = slot_on_peer(r, pr.rank);
        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], rs.ev_pack_done[0], 0));
        if (pr.rx_busy[0]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], pr.ev_rx_free[0], 0));
        }
        AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[0][my_on_pr], pr.dev, d_buf + elem_off, rs.dev, bytes, rs.comm_streams[p]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[0][p], rs.comm_streams[p]));
      }
      exec->host_barrier(r);

      kern::tp2::TpPeerPtrs4 peers_bulk;
      for (int p = 0; p < n_peers; ++p) {
        auto& pr = rk[peer_global_rank(r, p)];
        const int pr_stream_for_me = slot_on_peer(r, pr.rank);
        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push_done[0][pr_stream_for_me], 0));
        peers_bulk.peer_bulk[p] = rs.d_bulk_rx[0][p];
      }
      // Wait for OUR outbound peer pushes reading `d_buf + elem_off` to complete BEFORE any
      // in-place reduction write (`d_res_x_opt == nullptr`) or subsequent caller reuse of `d_buf`.
      for (int p = 0; p < n_peers; ++p) {
        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[0][p], 0));
      }
      kern::tp2::launch_tpn_vec_add_f32(
          rs.compute_stream, world, r, d_buf + elem_off, peers_bulk,
          d_res_x_opt ? (d_res_x_opt + elem_off) : nullptr, elems);
      AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[0], rs.compute_stream));
      rs.rx_busy[0] = true;
      exec->host_barrier(r);
    }
  }

  // FUSED W-GPU (`W in {2, 4}`) AllReduce + PostNorm + Residual + Optional BF16 Tap + NextRMSNorm + FWHT-128/2x64
  // across ALL 3 transports (`NvLinkTorq`, `PcieP2pLl8`, AND `HostMailboxLl8`) for both Decode/Verify & Bulk Prefill!
  bool can_fuse_allreduce(int /*r*/, int M, bool use_ll) const {
    if ((spec.n_embd % 128 != 0) || spec.n_embd > kern::tp2::kTp2MaxFusedSmemDim) return false;
    if (use_ll && M > common_sm_count) return false;
    return true;
  }

  void allreduce_fused_tp2(int r, const float* d_sub, int M, int sync_id, bool use_ll,
                           const float* post_w, float post_eps, const float* layer_scalar,
                           bool do_next_rot, const float* next_w, float next_eps, bool next_vtq_r64,
                           uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
    auto& rs = rk[r];
    const int n_peers = world - 1;
    const int D = spec.n_embd;
    const bool need_xq = !skip_int8_xq(r);
    auto* xq_ptr = need_xq ? rs.d_xq : nullptr;
    auto* xrot_ptr = cfg.exact_fp32_fitq ? rs.d_x_rot : nullptr;
    auto* xsum_ptr = cfg.exact_fp32_fitq ? rs.d_x_sum : nullptr;
    auto* xf16_ptr = rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr;

    if (use_ll) {
      const int slot = sync_id & (kern::tp2::kTp2Slots - 1);
      const auto peers = build_ll_peers(r, slot);
      // Hybrid PCIe P2P / Host dispatch: 1-hop scalar-u64 LL8 wins at M==1 (zero MEMBAR.SYS + flag RTT on 10 KB),
      // while Zero-Tag CTA-TORQ dominates at M>=2 (+17% to +40% on DFlash-2!), and Row-Sharded 2-Phase RS-AG
      // cuts TP=4 wire traffic by 2.0x for M>=4!
      const bool eff_cta_torq =
          use_cta_torq &&
          (transport == TpCommTransport::NvLinkTorq ||
           (transport == TpCommTransport::HostMailboxLl8 && (M >= 2 || force_host_torq_m1)) ||
           (transport == TpCommTransport::PcieP2pLl8 && (M >= 2 || force_pcie_torq_m1)));
      if (transport == TpCommTransport::NvLinkTorq && use_nvlink_ll16) {
        if (world == 4 && use_tp4_rsag && M >= 4) {
          kern::tp2::launch_tp4_rsag_ll16_fused_norm_rot128(
              rs.compute_stream, use_ll_f16, r,
              d_sub, rs.d_x, M, D, common_sm_count, peers, rs.d_row_bars,
              &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
              post_w, post_eps, layer_scalar,
              do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
              xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
              d_tap_bf16_opt, tap_slot, num_taps);
        } else {
          kern::tp2::launch_tpn_ll16_multi_cta_fused_norm_rot128(
              rs.compute_stream, use_ll_f16, world, r,
              d_sub, rs.d_x, M, D, common_sm_count, peers, rs.d_row_bars,
              &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
              post_w, post_eps, layer_scalar,
              do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
              xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
              d_tap_bf16_opt, tap_slot, num_taps);
        }
      } else if (transport == TpCommTransport::NvLinkTorq && !eff_cta_torq) {
        kern::tp2::launch_tpn_torq_multi_cta_fused_norm_rot128(
            rs.compute_stream, use_ll_f16, world, r,
            d_sub, rs.d_x, M, D, common_sm_count, peers, rs.d_row_bars,
            &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps);
      } else if (eff_cta_torq) {
        const bool is_host = (transport == TpCommTransport::HostMailboxLl8);
        const bool is_nvlink = (transport == TpCommTransport::NvLinkTorq);
        const size_t my_idx = static_cast<size_t>(slot) * static_cast<size_t>(world) + static_cast<size_t>(r);
        uint64_t* my_tx = is_host ? (rs.d_ll8_host_mapped + my_idx * ll8_slot_stride_u64) : nullptr;
        uint32_t* my_tx_flag = is_host ? (rs.d_torq_flag_host_mapped + my_idx * comm_flag_slot_stride_u32) : nullptr;
        if (world == 4 && use_tp4_rsag && M >= 4) {
          kern::tp2::launch_tp4_rsag_cta_torq_fused_norm_rot128(
              rs.compute_stream, use_ll_f16, is_host, r,
              d_sub, rs.d_x, M, D, common_sm_count, my_tx, my_tx_flag, peers, rs.d_row_bars,
              &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
              post_w, post_eps, layer_scalar,
              do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
              xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
              d_tap_bf16_opt, tap_slot, num_taps, is_nvlink);
        } else {
          kern::tp2::launch_tpn_cta_torq_fused_norm_rot128(
              rs.compute_stream, use_ll_f16, is_host, world, r,
              d_sub, rs.d_x, M, D, common_sm_count, my_tx, my_tx_flag, peers, rs.d_row_bars,
              &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
              post_w, post_eps, layer_scalar,
              do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
              xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
              d_tap_bf16_opt, tap_slot, num_taps, is_nvlink);
        }
      } else {
        const bool is_host = (transport == TpCommTransport::HostMailboxLl8);
        uint64_t* my_tx = is_host
                              ? (rs.d_ll8_host_mapped +
                                 (static_cast<size_t>(slot) * static_cast<size_t>(world) + static_cast<size_t>(r)) *
                                     ll8_slot_stride_u64)
                              : nullptr;
        kern::tp2::launch_tpn_ll8_fused_norm_rot128(
            rs.compute_stream, use_ll_f16, is_host, world, r,
            d_sub, rs.d_x, M, D, common_sm_count, my_tx, peers, rs.d_row_bars,
            &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps);
      }
      return;
    }

    // Bulk Prefill (`M > 32`):
    const bool peer_fp16 = !cfg.exact_fp32_fitq;
    const int n_tiles = (M + bulk_tile_rows - 1) / bulk_tile_rows;

    if (transport == TpCommTransport::HostMailboxLl8 && use_host_cross_dma) {
      // TP=2 ZERO-CPU Full-Duplex Async Cross-DMA Prefill (`0` CPU reduction, `0` cudaEventSynchronize!):
      //   - `compute_stream`: Pack(t) & Fused Multi-Peer Add+Norm+Res+Tap+NextNorm+FWHT(t) at 900 GB/s HBM2!
      //   - `comm_streams[0]` (CE0): D2H(t) -> `rk[r].h_bulk_tx_pin[t&1]`
      //   - `comm_streams[1]` (CE1): waits `rk[1-r].ev_push_done[t&1][0]` (cross-GPU GPU-side wait!) ->
      //                              H2D(t) <- `rk[1-r].h_bulk_tx_pin[t&1]` (TRUE 100% Full-Duplex PCIe!)
      const int pr = 1 - r;
      auto enqueue_cross_pack_d2h = [&](int t) {
        const int pp = t & 1;
        const int row0 = t * bulk_tile_rows;
        const int n_rows = std::min(bulk_tile_rows, M - row0);
        const float* sub_tile = d_sub + static_cast<size_t>(row0) * D;
        const size_t copy_bytes = peer_fp16
                                      ? (static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float)))
                                      : (static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float));
        const void* d_src = sub_tile;
        if (peer_fp16) {
          if (rs.tx_busy[pp]) {
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][0], 0));
          }
          __half* tx_h16 = static_cast<__half*>(rs.d_bulk_tx[pp]);
          float* tx_sc = reinterpret_cast<float*>(tx_h16 + static_cast<size_t>(n_rows) * D);
          kern::tp2::launch_tp2_pack_row_fp16(rs.compute_stream, sub_tile, n_rows, D, tx_h16, tx_sc);
          d_src = rs.d_bulk_tx[pp];
        }
        AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));
        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[0], rs.ev_pack_done[pp], 0));
        if (rk[pr].h2d_sum_busy[pp]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[0], rk[pr].ev_h2d_done[pp], 0));
        }
        AXD_TP2_CK(cudaMemcpyAsync(rs.h_bulk_tx_pin[pp], d_src, copy_bytes, cudaMemcpyDeviceToHost, rs.comm_streams[0]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp][0], rs.comm_streams[0]));
        rs.tx_busy[pp] = true;
      };

      enqueue_cross_pack_d2h(0);
      exec->host_barrier(r);

      for (int t = 0; t < n_tiles; ++t) {
        const int pp = t & 1;
        const int row0 = t * bulk_tile_rows;
        const int n_rows = std::min(bulk_tile_rows, M - row0);
        const size_t copy_bytes = peer_fp16
                                      ? (static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float)))
                                      : (static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float));

        if (t + 1 < n_tiles) {
          enqueue_cross_pack_d2h(t + 1);
        }

        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[1], rk[pr].ev_push_done[pp][0], 0));
        if (rs.rx_busy[pp]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[1], rs.ev_rx_free[pp], 0));
        }
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_bulk_rx[pp][0], rk[pr].h_bulk_tx_pin[pp], copy_bytes, cudaMemcpyHostToDevice,
                                   rs.comm_streams[1]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_h2d_done[pp], rs.comm_streams[1]));
        rs.h2d_sum_busy[pp] = true;

        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_h2d_done[pp], 0));
        kern::tp2::TpPeerPtrs4 peers_bulk;
        peers_bulk.peer_bulk[0] = rs.d_bulk_rx[pp][0];
        if (peer_fp16) {
          peers_bulk.peer_bulk_scales[0] = reinterpret_cast<const float*>(
              static_cast<const __half*>(rs.d_bulk_rx[pp][0]) + static_cast<size_t>(n_rows) * D);
        }
        const void* local_tile = peer_fp16
                                     ? rs.d_bulk_tx[pp]
                                     : static_cast<const void*>(d_sub + static_cast<size_t>(row0) * D);
        const float* local_sc = peer_fp16
                                    ? reinterpret_cast<const float*>(
                                          static_cast<const __half*>(rs.d_bulk_tx[pp]) + static_cast<size_t>(n_rows) * D)
                                    : nullptr;
        kern::tp2::launch_tpn_bulk_add_fused_norm_rot128(
            rs.compute_stream, peer_fp16, 2, r,
            local_tile, local_sc, peers_bulk,
            rs.d_x + static_cast<size_t>(row0) * D, row0, n_rows, D,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps);
        AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[pp], rs.compute_stream));
        rs.rx_busy[pp] = true;
        if (!peer_fp16) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][0], 0));
        }
        exec->host_barrier(r);
      }
      return;
    }

    if (transport == TpCommTransport::HostMailboxLl8) {
      // TP=4 Multi-Core (`HostBulkReducePool`) Full-Duplex 3-Stage Pipelined Host Bulk Prefill:
      //   - 3x LESS H2D PCIe traffic than cross-DMA on TP=4 (`1x D2H + 1x H2D` broadcast)!
      //   - 8-16 EPYC CCD cores run AVX2-F16C canonical sum 100% hidden behind Full-Duplex D2H/H2D!
      auto enqueue_host_pack_d2h = [&](int t) {
        const int pp = t & 1;
        const int row0 = t * bulk_tile_rows;
        const int n_rows = std::min(bulk_tile_rows, M - row0);
        const float* sub_tile = d_sub + static_cast<size_t>(row0) * D;
        const size_t copy_bytes = peer_fp16
                                      ? (static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float)))
                                      : (static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float));
        const void* d_src = sub_tile;
        if (peer_fp16) {
          __half* tx_h16 = static_cast<__half*>(rs.d_bulk_tx[pp]);
          float* tx_sc = reinterpret_cast<float*>(tx_h16 + static_cast<size_t>(n_rows) * D);
          kern::tp2::launch_tp2_pack_row_fp16(rs.compute_stream, sub_tile, n_rows, D, tx_h16, tx_sc);
          d_src = rs.d_bulk_tx[pp];
        }
        AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));
        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[0], rs.ev_pack_done[pp], 0));
        AXD_TP2_CK(cudaMemcpyAsync(rs.h_bulk_tx_pin[pp], d_src, copy_bytes, cudaMemcpyDeviceToHost, rs.comm_streams[0]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp][0], rs.comm_streams[0]));
      };

      enqueue_host_pack_d2h(0);
      if (n_tiles > 1) enqueue_host_pack_d2h(1);

      for (int t = 0; t < n_tiles; ++t) {
        const int pp = t & 1;
        const int row0 = t * bulk_tile_rows;
        const int n_rows = std::min(bulk_tile_rows, M - row0);
        const size_t copy_bytes = peer_fp16
                                      ? (static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float)))
                                      : (static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float));

        AXD_TP2_CK(cudaEventSynchronize(rs.ev_push_done[pp][0]));
        if (rs.h2d_sum_busy[pp]) {
          AXD_TP2_CK(cudaEventSynchronize(rs.ev_h2d_done[pp]));
          rs.h2d_sum_busy[pp] = false;
        }
        exec->host_barrier(r);

        if (r == 0) {
          const void* src_pins[kMaxTpWorld] = {};
          for (int sr = 0; sr < world; ++sr) src_pins[sr] = rk[sr].h_bulk_tx_pin[pp];
          host_reduce_pool.reduce(src_pins, world, n_rows, D, peer_fp16, h_bulk_sum_pin[pp]);
        }
        exec->host_barrier(r);

        if (rs.rx_busy[pp]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[1], rs.ev_rx_free[pp], 0));
        }
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_bulk_rx[pp][0], h_bulk_sum_pin[pp], copy_bytes, cudaMemcpyHostToDevice,
                                   rs.comm_streams[1]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_h2d_done[pp], rs.comm_streams[1]));
        rs.h2d_sum_busy[pp] = true;

        if (t + 2 < n_tiles) {
          enqueue_host_pack_d2h(t + 2);
        }

        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_h2d_done[pp], 0));
        const float* sum_sc = peer_fp16
                                  ? reinterpret_cast<const float*>(
                                        static_cast<const __half*>(rs.d_bulk_rx[pp][0]) + static_cast<size_t>(n_rows) * D)
                                  : nullptr;
        kern::tp2::launch_tpn_bulk_unpack_fused_norm_rot128(
            rs.compute_stream, peer_fp16,
            rs.d_bulk_rx[pp][0], sum_sc,
            rs.d_x + static_cast<size_t>(row0) * D, row0, n_rows, D,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps);
        AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[pp], rs.compute_stream));
        rs.rx_busy[pp] = true;
      }
      return;
    }

    // TP=4 P2P 2-Step Reduce-Scatter + All-Gather Bulk Prefill (`2.0x` LESS NVLink / PCIe P2P bytes!):
    if (world == 4 && use_tp4_bulk_rsag && M >= 4) {
      for (int t = 0; t < n_tiles; ++t) {
        const int pp = t & 1;
        const int row0 = t * bulk_tile_rows;
        const int n_rows = std::min(bulk_tile_rows, M - row0);
        if (n_rows < 4) {
          // Rare tail tile < 4 rows: fall back to direct All-to-All peer push below by breaking? Handle inline cleanly!
          const float* sub_tile = d_sub + static_cast<size_t>(row0) * D;
          const void* tx_src = sub_tile;
          size_t bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float);
          if (peer_fp16) {
            if (rs.tx_busy[pp]) {
              for (int p = 0; p < 3; ++p) AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
            }
            if (rs.tx2_busy[pp]) {
              for (int p = 0; p < 3; ++p) AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push2_done[pp][p], 0));
            }
            __half* tx_h16 = static_cast<__half*>(rs.d_bulk_tx[pp]);
            float* tx_sc = reinterpret_cast<float*>(tx_h16 + static_cast<size_t>(n_rows) * D);
            kern::tp2::launch_tp2_pack_row_fp16(rs.compute_stream, sub_tile, n_rows, D, tx_h16, tx_sc);
            tx_src = rs.d_bulk_tx[pp];
            bytes = static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float));
          }
          AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));
          for (int p = 0; p < 3; ++p) {
            auto& pr = rk[peer_global_rank(r, p)];
            const int my_on_pr = slot_on_peer(r, pr.rank);
            AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], rs.ev_pack_done[pp], 0));
            if (pr.rx_busy[pp]) AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], pr.ev_rx_free[pp], 0));
            AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[pp][my_on_pr], pr.dev, tx_src, rs.dev, bytes, rs.comm_streams[p]));
            AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp][p], rs.comm_streams[p]));
          }
          rs.tx_busy[pp] = true;
          exec->host_barrier(r);
          kern::tp2::TpPeerPtrs4 peers_bulk;
          for (int p = 0; p < 3; ++p) {
            auto& pr = rk[peer_global_rank(r, p)];
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push_done[pp][slot_on_peer(r, pr.rank)], 0));
            peers_bulk.peer_bulk[p] = rs.d_bulk_rx[pp][p];
            if (peer_fp16) {
              peers_bulk.peer_bulk_scales[p] = reinterpret_cast<const float*>(
                  static_cast<const __half*>(rs.d_bulk_rx[pp][p]) + static_cast<size_t>(n_rows) * D);
            }
          }
          const void* local_tile = peer_fp16 ? rs.d_bulk_tx[pp] : static_cast<const void*>(sub_tile);
          const float* local_sc = peer_fp16 ? reinterpret_cast<const float*>(
                                                  static_cast<const __half*>(rs.d_bulk_tx[pp]) + static_cast<size_t>(n_rows) * D)
                                            : nullptr;
          kern::tp2::launch_tpn_bulk_add_fused_norm_rot128(
              rs.compute_stream, peer_fp16, 4, r, local_tile, local_sc, peers_bulk,
              rs.d_x + static_cast<size_t>(row0) * D, row0, n_rows, D,
              post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
              xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
          AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[pp], rs.compute_stream));
          rs.rx_busy[pp] = true;
          if (!peer_fp16) {
            for (int p = 0; p < 3; ++p) AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
          }
          exec->host_barrier(r);
          continue;
        }

        int q_off[5];
        for (int k = 0; k <= 4; ++k) q_off[k] = (k * n_rows) / 4;
        int q_len[4];
        for (int k = 0; k < 4; ++k) {
          q_len[k] = q_off[k + 1] - q_off[k];
        }
        const size_t q_stride_bytes = tp4_bulk_quarter_stride_bytes(n_rows, D, peer_fp16);
        auto q_bytes_for = [&](int k) -> size_t {
          return tp_bulk_flat_bytes(q_len[k], D, peer_fp16);
        };

        const float* sub_tile = d_sub + static_cast<size_t>(row0) * D;
        if (rs.tx_busy[pp]) {
          for (int p = 0; p < 3; ++p) AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
        }
        if (rs.tx2_busy[pp]) {
          for (int p = 0; p < 3; ++p) AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push2_done[pp][p], 0));
        }
        if (peer_fp16) {
          kern::tp2::launch_tp4_pack_row_fp16_4q(rs.compute_stream, sub_tile, n_rows, D, rs.d_bulk_tx[pp], q_stride_bytes);
        }
        AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));

        // Phase 1 (Reduce-Scatter): Push ONLY quarter `pr.rank` (1/4 of tile!) to each peer `pr`.
        for (int p = 0; p < 3; ++p) {
          auto& pr = rk[peer_global_rank(r, p)];
          const int my_on_pr = slot_on_peer(r, pr.rank);
          const void* src_q = peer_fp16
                                  ? static_cast<const void*>(static_cast<const uint8_t*>(rs.d_bulk_tx[pp]) +
                                                             static_cast<size_t>(pr.rank) * q_stride_bytes)
                                  : static_cast<const void*>(sub_tile + static_cast<size_t>(q_off[pr.rank]) * D);
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], rs.ev_pack_done[pp], 0));
          if (pr.rx_busy[pp]) {
            AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], pr.ev_rx_free[pp], 0));
          }
          AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[pp][my_on_pr], pr.dev, src_q, rs.dev, q_bytes_for(pr.rank),
                                         rs.comm_streams[p]));
          AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp][p], rs.comm_streams[p]));
        }
        rs.tx_busy[pp] = true;
        exec->host_barrier(r);

        // Owner Reduce: Rank `r` sums ONLY its own `1/4` quarter `r` in canonical `0->1->2->3` order!
        kern::tp2::TpPeerPtrs4 peers_q;
        for (int p = 0; p < 3; ++p) {
          auto& pr = rk[peer_global_rank(r, p)];
          AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push_done[pp][slot_on_peer(r, pr.rank)], 0));
          peers_q.peer_bulk[p] = rs.d_bulk_rx[pp][p];
        }
        const void* loc_q_in = peer_fp16
                                   ? static_cast<const void*>(static_cast<const uint8_t*>(rs.d_bulk_tx[pp]) +
                                                              static_cast<size_t>(r) * q_stride_bytes)
                                   : static_cast<const void*>(sub_tile + static_cast<size_t>(q_off[r]) * D);
        void* loc_q_out = peer_fp16
                              ? static_cast<void*>(static_cast<uint8_t*>(rs.d_bulk_tx[pp]) +
                                                   static_cast<size_t>(r) * q_stride_bytes)
                              : rs.d_bulk_tx[pp];
        kern::tp2::launch_tp4_bulk_reduce_slice(rs.compute_stream, peer_fp16, r, loc_q_in, peers_q, q_len[r], D, loc_q_out);
        AXD_TP2_CK(cudaEventRecord(rs.ev_reduce_done[pp], rs.compute_stream));
        exec->host_barrier(r);

        // Phase 2 (All-Gather): Broadcast ONLY own reduced `1/4` quarter `r` to the 3 peers!
        for (int p = 0; p < 3; ++p) {
          auto& pr = rk[peer_global_rank(r, p)];
          const int my_on_pr = slot_on_peer(r, pr.rank);
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], rs.ev_reduce_done[pp], 0));
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], pr.ev_reduce_done[pp], 0));
          AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[pp][my_on_pr], pr.dev, loc_q_out, rs.dev, q_bytes_for(r),
                                         rs.comm_streams[p]));
          AXD_TP2_CK(cudaEventRecord(rs.ev_push2_done[pp][p], rs.comm_streams[p]));
        }
        rs.tx2_busy[pp] = true;
        exec->host_barrier(r);

        // Fused Consumer: Unpack all 4 assembled quarters -> PostNorm -> Res -> Tap -> NextNorm -> FWHT!
        kern::tp2::Tp4QuarterLayout qlay{};
        for (int k = 0; k < 4; ++k) {
          qlay.q_off[k] = q_off[k];
          qlay.q_len[k] = q_len[k];
        }
        qlay.q_ptr[r] = loc_q_out;
        for (int p = 0; p < 3; ++p) {
          auto& pr = rk[peer_global_rank(r, p)];
          AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push2_done[pp][slot_on_peer(r, pr.rank)], 0));
          qlay.q_ptr[pr.rank] = rs.d_bulk_rx[pp][p];
        }
        kern::tp2::launch_tp4_bulk_unpack_4q_fused_norm_rot128(
            rs.compute_stream, peer_fp16, qlay,
            rs.d_x + static_cast<size_t>(row0) * D, row0, n_rows, D,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps);
        AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[pp], rs.compute_stream));
        rs.rx_busy[pp] = true;
        if (!peer_fp16) {
          for (int p = 0; p < 3; ++p) {
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push2_done[pp][p], 0));
          }
        }
        exec->host_barrier(r);
      }
      return;
    }

    // P2P (`NvLinkTorq` / `PcieP2pLl8`) Multi-Stream Double-Buffered Parallel Peer Push + Fused Multi-Peer Consumer:
    auto enqueue_pack_and_push = [&](int t) {
      const int pp = t & 1;
      const int row0 = t * bulk_tile_rows;
      const int n_rows = std::min(bulk_tile_rows, M - row0);
      const float* sub_tile = d_sub + static_cast<size_t>(row0) * D;
      const void* tx_src = nullptr;
      size_t bytes = 0;
      if (peer_fp16) {
        if (rs.tx_busy[pp]) {
          for (int p = 0; p < n_peers; ++p) {
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
          }
        }
        if (rs.tx2_busy[pp]) {
          for (int p = 0; p < n_peers; ++p) {
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push2_done[pp][p], 0));
          }
        }
        __half* tx_h16 = static_cast<__half*>(rs.d_bulk_tx[pp]);
        float* tx_sc = reinterpret_cast<float*>(tx_h16 + static_cast<size_t>(n_rows) * D);
        kern::tp2::launch_tp2_pack_row_fp16(rs.compute_stream, sub_tile, n_rows, D, tx_h16, tx_sc);
        tx_src = rs.d_bulk_tx[pp];
        bytes = static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float));
      } else {
        tx_src = sub_tile;
        bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float);
      }
      AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));
      for (int p = 0; p < n_peers; ++p) {
        auto& pr = rk[peer_global_rank(r, p)];
        const int my_on_pr = slot_on_peer(r, pr.rank);
        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], rs.ev_pack_done[pp], 0));
        if (pr.rx_busy[pp]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], pr.ev_rx_free[pp], 0));
        }
        AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[pp][my_on_pr], pr.dev, tx_src, rs.dev, bytes, rs.comm_streams[p]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp][p], rs.comm_streams[p]));
      }
      rs.tx_busy[pp] = true;
    };

    enqueue_pack_and_push(0);

    for (int t = 0; t < n_tiles; ++t) {
      const int pp = t & 1;
      const int row0 = t * bulk_tile_rows;
      const int n_rows = std::min(bulk_tile_rows, M - row0);

      exec->host_barrier(r);
      if (t + 1 < n_tiles) {
        enqueue_pack_and_push(t + 1);
      }

      kern::tp2::TpPeerPtrs4 peers_bulk;
      for (int p = 0; p < n_peers; ++p) {
        auto& pr = rk[peer_global_rank(r, p)];
        const int pr_stream_for_me = slot_on_peer(r, pr.rank);
        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push_done[pp][pr_stream_for_me], 0));
        peers_bulk.peer_bulk[p] = rs.d_bulk_rx[pp][p];
        if (peer_fp16) {
          peers_bulk.peer_bulk_scales[p] = reinterpret_cast<const float*>(
              static_cast<const __half*>(rs.d_bulk_rx[pp][p]) + static_cast<size_t>(n_rows) * D);
        }
      }
      const void* local_tile = peer_fp16
                                   ? rs.d_bulk_tx[pp]
                                   : static_cast<const void*>(d_sub + static_cast<size_t>(row0) * D);
      const float* local_sc = peer_fp16
                                  ? reinterpret_cast<const float*>(
                                        static_cast<const __half*>(rs.d_bulk_tx[pp]) + static_cast<size_t>(n_rows) * D)
                                  : nullptr;
      kern::tp2::launch_tpn_bulk_add_fused_norm_rot128(
          rs.compute_stream, peer_fp16, world, r,
          local_tile, local_sc, peers_bulk,
          rs.d_x + static_cast<size_t>(row0) * D, row0, n_rows, D,
          post_w, post_eps, layer_scalar,
          do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
          xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
          d_tap_bf16_opt, tap_slot, num_taps);
      AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[pp], rs.compute_stream));
      rs.rx_busy[pp] = true;
      if (!peer_fp16) {
        for (int p = 0; p < n_peers; ++p) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
        }
      }
      exec->host_barrier(r);
    }
  }

  struct Tp2FetchOut {
    bool sync = false;
    bool fetch_argmax = false;
    bool fetch_top20 = false;
    float* logits_out = nullptr;
    int logit_rows = 0;
  };

  void check_kv_capacity(int needed_end_seq, const char* caller) const {
    if (needed_end_seq < 0) {
      vx::fail("Tp2Impl::{}: invalid target seq_len {}", caller, needed_end_seq);
    }
    if (needed_end_seq > cfg.max_context) {
      vx::fail("Tp2Impl::{}: context overflow (need {} > max_context={}; increase --ctx)",
               caller, needed_end_seq, cfg.max_context);
    }
  }

  void validate_slot_id(int slot_id, const char* caller) const {
    if (slot_id < 0 || slot_id >= num_slots) {
      vx::fail("Tp2Impl::{}: slot_id {} out of [0, {})", caller, slot_id, num_slots);
    }
  }

  void forward_body(const int32_t* tokens, int M, int prefix_before,
                    const int32_t* h_positions,
                    bool use_tree_swa_slots,
                    const int32_t* h_slots_glob,
                    const uint32_t* h_tree_mask,
                    bool is_prefill_chunk,
                    bool last_token_logits_only,
                    bool need_host_logits,
                    bool want_top20,
                    bool skip_lm_head,
                    std::span<const MultimodalEmbedSpan> chunk_mm_spans,
                    const Tp2FetchOut& fetch,
                    const int32_t* h_batch_slot_ids = nullptr,
                    int kv_slot_id = 0,
                    bool force_capture_taps = false) {
    const bool is_batch_decode = (h_batch_slot_ids != nullptr);
    const bool allow_taps = (force_capture_taps || (!is_batch_decode && kv_slot_id == 0)) &&
                            (rk[0].d_tap_bf16 != nullptr) && (!tap_layer_ids.empty());
    const bool use_ll16 = (!is_prefill_chunk) && chunk_mm_spans.empty() &&
                          (M >= 1 && M <= kMaxSpecWindow);
    const bool can_graph = use_ll16 && (!cuda_graph_disabled) && (kv_slot_id == 0);

    // Ensure all sharded argmax ranks compute values in the exact same scale (raw vs scaled/softcapped).
    bool all_v_mult4 = true;
    for (int r = 0; r < world; ++r) {
      if ((rk[r].head_local_rows & 3) != 0) all_v_mult4 = false;
    }
    const bool need_scaled_logits = need_host_logits || !all_v_mult4;

    ++tp_epoch;
    if ((tp_epoch & 0x3FFFFFu) == 0u) tp_epoch = 1u;
    const uint32_t cur_epoch = tp_epoch;

    bool gpu_vtq_deq_global = true;
    for (int r = 0; r < world; ++r) {
      if (!can_gpu_dequant_vtq_embd(r)) gpu_vtq_deq_global = false;
    }

    Tp2GraphKey gkey{};
    gkey.M = M;
    gkey.has_slots_swa = use_tree_swa_slots ? 1 : 0;
    gkey.has_slots_glob = h_slots_glob ? 1 : 0;
    gkey.has_tree_mask = h_tree_mask ? 1 : 0;
    gkey.is_batch_decode = is_batch_decode ? 1 : 0;
    gkey.last_token_logits_only = last_token_logits_only ? 1 : 0;
    gkey.need_host_logits = need_scaled_logits ? 1 : 0;
    gkey.want_top20 = want_top20 ? 1 : 0;
    gkey.has_taps = allow_taps ? 1 : 0;
    gkey.vtq_gpu_embd = gpu_vtq_deq_global ? 1 : 0;
    gkey.skip_lm_head = skip_lm_head ? 1 : 0;

    // Decide graph action ONCE before parallel launch so ALL `world` ranks ALWAYS take the identical path!
    enum class GraphAction { Eager, Replay, CaptureAndLaunch };
    GraphAction action = GraphAction::Eager;
    int graph_idx = -1;
    if (can_graph) {
      for (size_t i = 0; i < rk[0].decode_graphs.size(); ++i) {
        if (rk[0].decode_graphs[i].key == gkey) {
          graph_idx = static_cast<int>(i);
          break;
        }
      }
      if (graph_idx < 0 && rk[0].decode_graphs.size() < 64) {
        for (int r = 0; r < world; ++r) rk[r].decode_graphs.push_back(Tp2GraphEntry{gkey, 0, nullptr});
        graph_idx = static_cast<int>(rk[0].decode_graphs.size() - 1);
      }
      if (graph_idx >= 0) {
        bool all_exec = true;
        for (int r = 0; r < world; ++r) {
          if (rk[r].decode_graphs[static_cast<size_t>(graph_idx)].exec == nullptr) all_exec = false;
        }
        if (all_exec) {
          action = GraphAction::Replay;
        } else if (rk[0].decode_graphs[static_cast<size_t>(graph_idx)].seen == 0) {
          for (int r = 0; r < world; ++r) rk[r].decode_graphs[static_cast<size_t>(graph_idx)].seen = 1;
          action = GraphAction::Eager;
        } else {
          action = GraphAction::CaptureAndLaunch;
        }
      }
    }

    std::atomic<bool> capture_failed{false};
    // Pipelined Token-Ring D2H for 4-GPU sharded full-vocab logits (`T > 0` / Grammar-Guided):
    // Prevents 4-way simultaneous PCIe switch/root DMA arbitration thrashing (`13.6-17.3 ms` -> `~1.1 ms` on 4x V100)
    // while overlapping rank `r`'s host `std::memcpy` with rank `r+1`'s PCIe D2H transfer (TP=2 stays parallel, faster by ~2.5%).
    const bool serial_logits_d2h =
        fetch.sync && !skip_lm_head && (fetch.logits_out != nullptr) && !keep_r0_full_head && (world > 2);
    std::atomic<int> logits_d2h_turn{0};
    std::atomic<bool> logits_d2h_abort{false};

    // Prepare flat Paged KV table ONCE on host before launching both GPU ranks in parallel!
    const bool need_pt_sync = page_table_dirty && (h_page_tables_pin != nullptr);
    const size_t pt_bytes =
        static_cast<size_t>(num_slots) * static_cast<size_t>(page_table_stride) * sizeof(int32_t);
    if (need_pt_sync) {
      kv_pool.fill_flat_page_table(h_page_tables_pin, page_table_stride);
      page_table_dirty = false;
    }

    exec->run_both([&](int r) {
      auto& rs = rk[r];
      bool gpu_vtq_deq = false;
      stage_embeddings_h2d_only(r, tokens, M, gpu_vtq_deq);
      if (need_pt_sync && rs.d_page_tables != nullptr) {
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_page_tables, h_page_tables_pin, pt_bytes,
                                   cudaMemcpyHostToDevice, rs.compute_stream));
      }

      const int32_t* eff_d_positions = rs.d_positions;
      const int32_t* eff_d_slots_glob = h_slots_glob ? rs.d_slots_glob : nullptr;
      const uint32_t* eff_d_tree_mask = h_tree_mask ? rs.d_tree_mask : nullptr;
      const int32_t* eff_d_batch_slots = is_batch_decode ? rs.d_batch_slot_ids : nullptr;
      const int32_t* eff_d_prefix_ptr = nullptr;

      if (use_ll16) {
        rs.h_step_meta_pin->prefix_before = prefix_before;
        rs.h_step_meta_pin->tp_epoch = cur_epoch;
        std::memcpy(rs.h_step_meta_pin->positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t));
        if (h_slots_glob) std::memcpy(rs.h_step_meta_pin->slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t));
        if (h_tree_mask) std::memcpy(rs.h_step_meta_pin->tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t));
        if (is_batch_decode) std::memcpy(rs.h_step_meta_pin->batch_slot_ids, h_batch_slot_ids, static_cast<size_t>(M) * sizeof(int32_t));
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_step_meta, rs.h_step_meta_pin, sizeof(Tp2StepMeta),
                                   cudaMemcpyHostToDevice, rs.compute_stream));
        eff_d_positions = rs.d_step_meta->positions;
        eff_d_slots_glob = h_slots_glob ? rs.d_step_meta->slots_glob : nullptr;
        eff_d_tree_mask = h_tree_mask ? rs.d_step_meta->tree_mask : nullptr;
        eff_d_batch_slots = is_batch_decode ? rs.d_step_meta->batch_slot_ids : nullptr;
        eff_d_prefix_ptr = &rs.d_step_meta->prefix_before;
      } else {
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rs.compute_stream));
        if (h_slots_glob) {
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, rs.compute_stream));
        }
        if (h_tree_mask) {
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t),
                                     cudaMemcpyHostToDevice, rs.compute_stream));
        }
        if (is_batch_decode) {
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_batch_slot_ids, h_batch_slot_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, rs.compute_stream));
        }
      }

      auto emit_gpu_forward = [&]() {
        const bool prof_now = ((pf_prof_enabled && is_prefill_chunk) || (dec_prof_enabled && !is_prefill_chunk));
        auto pt0 = [&]() {
          if (prof_now && r == 0) AXD_TP2_CK(cudaEventRecord(rs.pf_ev0, rs.compute_stream));
        };
        auto pt1 = [&](int bucket) {
          if (prof_now && r == 0) {
            AXD_TP2_CK(cudaEventRecord(rs.pf_ev1, rs.compute_stream));
            AXD_TP2_CK(cudaEventSynchronize(rs.pf_ev1));
            float dt = 0.0f;
            (void)cudaEventElapsedTime(&dt, rs.pf_ev0, rs.pf_ev1);
            if (is_prefill_chunk) rs.pf_prof_ms[bucket] += static_cast<double>(dt);
            else rs.dec_prof_ms[bucket] += static_cast<double>(dt);
          }
        };

        pt0();
        run_embedding_gpu_ops(r, M, gpu_vtq_deq);
        for (const auto& sp : chunk_mm_spans) {
          if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr &&
              sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
            AXD_TP2_CK(cudaMemcpyAsync(
                rs.d_x + static_cast<size_t>(sp.token_offset) * spec.n_embd,
                sp.embeds_f32,
                static_cast<size_t>(sp.num_tokens) * spec.n_embd * sizeof(float),
                cudaMemcpyHostToDevice, rs.compute_stream));
          }
        }
        if (has_ple) {
          const int total_ple = spec.n_layer * spec.ple_dim;
          const float proj_inv_sc = 1.0f / std::sqrt(static_cast<float>(spec.n_embd));
          kern::gpu::launch_fp32_gemm_nt(rs.compute_stream, rs.d_x, spec.n_embd, rs.d_ple_model_proj, spec.n_embd,
                                         rs.d_ple_all, total_ple, M, total_ple, spec.n_embd, proj_inv_sc, false);
          const int total_slices = M * spec.n_layer;
          kern::gpu::k_ple_proj_norm_combine<<<(total_slices + 7) / 8, 256, 0, rs.compute_stream>>>(
              rs.d_ple_all, rs.d_ple_tok, rs.d_ple_proj_norm, rs.d_ple_all, total_slices, spec.ple_dim,
              spec.rms_eps, spec.norm_add_unit_offset);
        }
        pt1(0);  // Embed + PLE precompute

        bool next_attn_pre_rotated = false;
        bool final_pre_rotated = false;

        for (int l = 0; l < spec.n_layer; ++l) {
          const auto& ls = spec.layers[l];
          const auto& rt = rs.layers[static_cast<size_t>(l)];
          const bool layer_attn_lora = rt.has_attn_lora();
          const bool layer_ffn_lora = rt.has_ffn_lora();
          const bool layer_has_ple = has_ple && rt.d_ple_inp_gate != nullptr && rt.d_ple_proj != nullptr;

          // ---- 1. Attention Sub-Layer (Sharded Q/K/V/Gate + Local FlashAttn + Row-Parallel Wo) ----
          const bool packed_qkvg = is_prefill_chunk && (M >= 32) && (rs.d_w_full_f16 != nullptr) &&
                                   (rs.d_gate_buf != nullptr) && (rt.qkvg_rows_local <= 2 * rs.max_ff_local) &&
                                   !layer_attn_lora &&
                                   (!ls.has_attn_gate || (is_trellis128_type(rt.attn_type) && (rt.q_local % 128 == 0)));
          if (l == 0) {
            maybe_prefetch_vtq_strip0(r, rt.attn_type, rt.d_qkvg, rt.qkvg_rows_local, spec.n_embd,
                                      packed_qkvg ? rt.qkvg_rows_local : rt.q_local,
                                      rt.qkvg_is_sp, is_prefill_chunk, M);
          }

          const bool attn_fq = is_trellis128_type(rt.attn_type);
          const bool attn_vtq = is_vtq_type(rt.attn_type);
          if (!next_attn_pre_rotated) {
            pt0();
            if (attn_fq && (spec.n_embd % 128 == 0)) {
              const bool need_xq = !skip_int8_xq(r);
              kern::gpu::launch_rmsnorm_and_fitq_act(
                  rs.compute_stream, rs.d_x, spec.n_embd, rt.d_attn_norm, spec.n_embd, M,
                  spec.rms_eps, spec.norm_add_unit_offset,
                  layer_attn_lora ? rs.d_x_norm : nullptr, spec.n_embd, nullptr, 0,
                  need_xq ? rs.d_xq : nullptr,
                  cfg.exact_fp32_fitq ? rs.d_x_rot : nullptr,
                  cfg.exact_fp32_fitq ? rs.d_x_sum : nullptr,
                  rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                  attn_vtq);
            } else {
              kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rs.compute_stream>>>(
                  rs.d_x, spec.n_embd, rt.d_attn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                  rs.d_x_norm, spec.n_embd);
              if (attn_fq) quant_fitq_act(r, rs.d_x_norm, spec.n_embd, M, spec.n_embd, attn_vtq);
            }
            pt1(1);  // AttnNorm+Rot
          }
          next_attn_pre_rotated = false;

          pt0();
          if (packed_qkvg) {
            linear_gpu(r, rt.attn_type, rt.d_qkvg, rt.rb_qkv_in, rt.qkvg_rows_local, spec.n_embd,
                       rs.d_x_norm, spec.n_embd, M, rs.d_gate_buf, rt.qkvg_rows_local, false, false, rt.qkvg_is_sp);
          } else {
            kern::gpu::OutSeg4 qkvg_segs;
            int cur_end = 0;
            int si = 0;
            qkvg_segs.y[si] = rs.d_q;
            cur_end += rt.q_local;
            qkvg_segs.end_row[si] = cur_end;
            qkvg_segs.ldy[si] = rt.q_local;
            ++si;

            qkvg_segs.y[si] = rs.d_k_raw;
            cur_end += rt.kv_local;
            qkvg_segs.end_row[si] = cur_end;
            qkvg_segs.ldy[si] = rt.kv_local;
            ++si;

            if (!ls.k_eq_v) {
              qkvg_segs.y[si] = rs.d_v_raw;
              cur_end += rt.kv_local;
              qkvg_segs.end_row[si] = cur_end;
              qkvg_segs.ldy[si] = rt.kv_local;
              ++si;
            }
            if (ls.has_attn_gate) {
              qkvg_segs.y[si] = rs.d_attn_gate;
              cur_end += rt.q_local;
              qkvg_segs.end_row[si] = cur_end;
              qkvg_segs.ldy[si] = rt.q_local;
              ++si;
            }
            qkvg_segs.nseg = si;
            linear_gpu_segs(r, rt.attn_type, rt.d_qkvg, rt.rb_qkv_in, rt.qkvg_rows_local, spec.n_embd,
                            rs.d_x_norm, spec.n_embd, M, qkvg_segs, false, false, rt.qkvg_is_sp);
            if (layer_attn_lora) {
              apply_lora_gpu(r, rt.lora_wq, rs.d_x_norm, spec.n_embd, rs.d_q, rt.q_local, M);
              apply_lora_gpu(r, rt.lora_wk, rs.d_x_norm, spec.n_embd, rs.d_k_raw, rt.kv_local, M);
              if (!ls.k_eq_v) apply_lora_gpu(r, rt.lora_wv, rs.d_x_norm, spec.n_embd, rs.d_v_raw, rt.kv_local, M);
              if (ls.has_attn_gate) apply_lora_gpu(r, rt.lora_wgate, rs.d_x_norm, spec.n_embd, rs.d_attn_gate, rt.q_local, M);
            }
          }
          pt1(2);  // QKV+Gate_Lin

          maybe_prefetch_vtq_strip0(r, rt.attn_type, rt.d_wo, spec.n_embd, rt.q_local,
                                    spec.n_embd, rt.wo_is_sp, is_prefill_chunk, M);

          const float* q_prep_in = packed_qkvg ? rs.d_gate_buf : nullptr;
          const float* k_prep_in = packed_qkvg ? (rs.d_gate_buf + rt.q_local) : rs.d_k_raw;
          const float* v_prep_in =
              ls.k_eq_v ? nullptr : (packed_qkvg ? (rs.d_gate_buf + rt.q_local + rt.kv_local) : rs.d_v_raw);
          const int ld_qkv_in = packed_qkvg ? rt.qkvg_rows_local : 0;

          const int32_t* d_layer_slots =
              is_batch_decode ? nullptr
                              : (ls.is_sliding ? (use_tree_swa_slots ? rt.d_tree_slots_swa : nullptr) : eff_d_slots_glob);
          const int ring_or_cap = ls.is_sliding ? rt.swa_ring_cap : rt.kv_cap_tokens;
          const bool use_paged_layer = !ls.is_sliding;
          const int32_t* layer_pt = use_paged_layer ? rs.d_page_tables : nullptr;
          const int layer_pt_stride = use_paged_layer ? page_table_stride : 0;
          const int layer_kv_slot_id = use_paged_layer ? kv_slot_id : 0;
          const int layer_slot_stride = (ls.is_sliding && is_batch_decode) ? rt.kv_cap_tokens : 0;
          const size_t slot_tok_off = (ls.is_sliding && !is_batch_decode && kv_slot_id > 0)
                                          ? (static_cast<size_t>(kv_slot_id) * static_cast<size_t>(rt.kv_cap_tokens))
                                          : 0ull;
          const size_t kv_row_b = tp2_kv_row_bytes(rt.kv_local, kv_fmt);
          void* layer_k_cache = (slot_tok_off == 0ull)
                                    ? rt.d_k_cache
                                    : static_cast<void*>(static_cast<uint8_t*>(rt.d_k_cache) + slot_tok_off * kv_row_b);
          void* layer_v_cache = (slot_tok_off == 0ull)
                                    ? rt.d_v_cache
                                    : static_cast<void*>(static_cast<uint8_t*>(rt.d_v_cache) + slot_tok_off * kv_row_b);
          __half* layer_k_scale = (rt.d_k_scale && slot_tok_off > 0ull)
                                      ? (rt.d_k_scale + slot_tok_off * static_cast<size_t>(rt.n_head_kv_local))
                                      : rt.d_k_scale;
          __half* layer_v_scale = (rt.d_v_scale && slot_tok_off > 0ull)
                                      ? (rt.d_v_scale + slot_tok_off * static_cast<size_t>(rt.n_head_kv_local))
                                      : rt.d_v_scale;
          const int prep_items = M * (rt.n_head_local + rt.n_head_kv_local);
          const int prep_grid = std::min(1024, (prep_items + 7) / 8);

          const bool need_attn_out_for_lora = !rt.lora_wo.empty();
          const bool can_fuse_attn_vtq =
              (!ls.has_attn_gate) && attn_vtq && rt.wo_is_sp &&
              (!need_attn_out_for_lora) && (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
              rs.use_wmma_fp16 && (rs.d_x_rot_f16 != nullptr) &&
              (ls.head_dim == 128 || ls.head_dim == 256 || ls.head_dim == 512);
          __half* attn_vtq_rot_dst = can_fuse_attn_vtq ? rs.d_x_rot_f16 : nullptr;
          bool attn_vtq_fused = false;

          auto dispatch_attn_kv = [&]<int KVF>() {
            pt0();
            kern::gpu::launch_qkv_prep_and_cache_write<KVF>(
                rs.compute_stream, prep_grid,
                rs.d_q, k_prep_in, v_prep_in,
                rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
                M, rt.n_head_local, rt.n_head_kv_local, ls.head_dim, ls.rope_dim,
                ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
                ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
                eff_d_positions, d_layer_slots, layer_k_cache, layer_v_cache, layer_k_scale, layer_v_scale,
                q_prep_in, ld_qkv_in, ld_qkv_in,
                ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
                eff_d_batch_slots, layer_slot_stride,
                layer_pt, layer_pt_stride, layer_kv_slot_id);
            pt1(3);  // QKVPrep+KVWr

            pt0();
            if (is_batch_decode) {
              attn_vtq_fused = kern::gpu::launch_flash_batch_decode<KVF>(
                  rs.compute_stream, rs.d_q, rt.d_k_cache, rt.d_v_cache,
                  M, rt.n_head_local, rt.n_head_kv_local, ls.head_dim,
                  ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap, rt.kv_cap_tokens,
                  eff_d_positions, eff_d_batch_slots, rs.d_attn_out, rt.d_k_scale, rt.d_v_scale,
                  layer_pt, layer_pt_stride, attn_vtq_rot_dst, /*write_attn_out=*/!can_fuse_attn_vtq);
            } else {
              attn_vtq_fused = kern::gpu::launch_flash_attention<KVF>(
                  rs.compute_stream, rs.d_q, layer_k_cache, layer_v_cache,
                  M, prefix_before, rt.n_head_local, rt.n_head_kv_local, ls.head_dim,
                  ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                  eff_d_positions, d_layer_slots, eff_d_tree_mask,
                  rs.d_attn_out, layer_k_scale, layer_v_scale, eff_d_prefix_ptr,
                  layer_pt, layer_pt_stride, layer_kv_slot_id,
                  attn_vtq_rot_dst, /*write_attn_out=*/!can_fuse_attn_vtq);
            }
            pt1(ls.is_sliding ? 4 : 5);
          };
          if (kv_fmt == kern::gpu::kKvFmtQ4Fwht) {
            dispatch_attn_kv.template operator()<kern::gpu::kKvFmtQ4Fwht>();
          } else if (kv_fmt == kern::gpu::kKvFmtInt8) {
            dispatch_attn_kv.template operator()<kern::gpu::kKvFmtInt8>();
          } else {
            dispatch_attn_kv.template operator()<kern::gpu::kKvFmtFp16>();
          }

          pt0();
          if (ls.has_attn_gate) {
            const float* gate_src =
                packed_qkvg ? (rs.d_gate_buf + rt.q_local + (ls.k_eq_v ? 1 : 2) * rt.kv_local) : rs.d_attn_gate;
            const int gate_ld = packed_qkvg ? rt.qkvg_rows_local : 0;
            if (attn_fq && (rt.q_local % 128 == 0)) {
              const bool need_xq = !skip_int8_xq(r);
              kern::gpu::launch_sigmoid_gate_and_fitq_act(
                  rs.compute_stream, rs.d_attn_out, gate_src, M, rt.q_local, /*write_attn_out=*/need_attn_out_for_lora,
                  need_xq ? rs.d_xq : nullptr,
                  cfg.exact_fp32_fitq ? rs.d_x_rot : nullptr,
                  cfg.exact_fp32_fitq ? rs.d_x_sum : nullptr,
                  rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                  attn_vtq, gate_ld);
            } else {
              const int gtot = M * rt.q_local;
              kern::gpu::k_sigmoid_gate_mul_inplace<<<(gtot + 255) / 256, 256, 0, rs.compute_stream>>>(
                  rs.d_attn_out, rs.d_attn_gate, gtot);
              if (attn_fq) quant_fitq_act(r, rs.d_attn_out, rt.q_local, M, rt.q_local, attn_vtq);
            }
          } else if (attn_fq && !attn_vtq_fused) {
            quant_fitq_act(r, rs.d_attn_out, rt.q_local, M, rt.q_local, attn_vtq);
          }
          pt1(6);  // AttnGate+Rot

          // Row-parallel Wo partial -> d_proj_tmp (+ local row-parallel LoRA partial before NVLink AllReduce!)
          pt0();
          linear_gpu(r, rt.attn_type, rt.d_wo, rt.rb_wo_local, spec.n_embd, rt.q_local,
                     rs.d_attn_out, rt.q_local, M, rs.d_proj_tmp, spec.n_embd,
                     /*accumulate=*/false, false, rt.wo_is_sp);
          if (need_attn_out_for_lora) {
            apply_lora_gpu(r, rt.lora_wo, rs.d_attn_out, rt.q_local, rs.d_proj_tmp, spec.n_embd, M);
          }
          pt1(7);  // Wo_Lin

          // Prefetch Gate+Up strip-0 on `unpack_stream` BEFORE AllReduce+Norm so it overlaps with BOTH NVLink DMA & Norm+Rot!
          maybe_prefetch_vtq_strip0(r, rt.ffn_type, rt.d_gate_up, 2 * rt.ff_local, spec.n_embd,
                                    rt.ff_local, rt.gu_is_sp, is_prefill_chunk, M);

          const float post_eps = spec.effective_post_rms_eps();
          const bool ffn_fq = is_trellis128_type(rt.ffn_type);
          const bool ffn_vtq = is_vtq_type(rt.ffn_type);
          bool ffn_pre_rotated = false;

          // NVLink AllReduce #1: fuse PostAttnNorm + Residual + FFNNorm + FWHT-128/2x64 directly into 1 kernel!
          if (can_fuse_allreduce(r, M, use_ll16) && ffn_fq && !layer_ffn_lora) {
            pt0();
            allreduce_fused_tp2(r, rs.d_proj_tmp, M, 2 * l, use_ll16,
                                ls.has_post_attn_norm ? rt.d_post_attn_norm : nullptr, post_eps,
                                /*layer_scalar=*/nullptr,
                                /*do_next_rot=*/true, rt.d_ffn_norm, spec.rms_eps, ffn_vtq);
            ffn_pre_rotated = true;
            pt1(8);  // Fused NVLink_AR_Attn + PostAttnNorm + Res + FFNNorm + Rot
          } else {
            const bool direct_attn_res = !ls.has_post_attn_norm;
            pt0();
            allreduce_tp2(r, rs.d_proj_tmp, direct_attn_res ? rs.d_x : nullptr, M, 2 * l, use_ll16);
            pt1(8);  // NVLink_AR_Attn

            if (!direct_attn_res && ffn_fq && (spec.n_embd % 128 == 0)) {
              pt0();
              const bool need_xq = !skip_int8_xq(r);
              kern::gpu::launch_postnorm_res_and_fitq_act(
                  rs.compute_stream, rs.d_x, spec.n_embd, rs.d_proj_tmp, spec.n_embd,
                  rt.d_post_attn_norm, post_eps, /*d_layer_scalar=*/nullptr,
                  rt.d_ffn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                  layer_ffn_lora ? rs.d_x_norm : nullptr, spec.n_embd,
                  need_xq ? rs.d_xq : nullptr,
                  cfg.exact_fp32_fitq ? rs.d_x_rot : nullptr,
                  cfg.exact_fp32_fitq ? rs.d_x_sum : nullptr,
                  rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                  ffn_vtq);
              ffn_pre_rotated = true;
              pt1(10);  // Fused PostAttnNorm+Res+FFNNorm+Rot
            } else {
              if (!direct_attn_res) {
                pt0();
                kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, rs.compute_stream>>>(
                    rs.d_x, spec.n_embd, rs.d_proj_tmp, spec.n_embd, nullptr, 0,
                    rt.d_post_attn_norm, nullptr, spec.n_embd, post_eps, spec.norm_add_unit_offset);
                pt1(9);  // PostNorm+Res
              }
              pt0();
              if (ffn_fq && (spec.n_embd % 128 == 0)) {
                const bool need_xq = !skip_int8_xq(r);
                kern::gpu::launch_rmsnorm_and_fitq_act(
                    rs.compute_stream, rs.d_x, spec.n_embd, rt.d_ffn_norm, spec.n_embd, M,
                    spec.rms_eps, spec.norm_add_unit_offset,
                    layer_ffn_lora ? rs.d_x_norm : nullptr, spec.n_embd, nullptr, 0,
                    need_xq ? rs.d_xq : nullptr,
                    cfg.exact_fp32_fitq ? rs.d_x_rot : nullptr,
                    cfg.exact_fp32_fitq ? rs.d_x_sum : nullptr,
                    rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                    ffn_vtq);
                ffn_pre_rotated = true;
              } else {
                kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rs.compute_stream>>>(
                    rs.d_x, spec.n_embd, rt.d_ffn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                    rs.d_x_norm, spec.n_embd);
              }
              pt1(10);  // FFNNorm+Rot
            }
          }

          // ---- 2. FFN Sub-Layer (Column-Parallel Gate+Up + Local GLU + Row-Parallel Down) ----
          if (ffn_fq && !ffn_pre_rotated) {
            quant_fitq_act(r, rs.d_x_norm, spec.n_embd, M, spec.n_embd, ffn_vtq);
          }
          pt0();
          {
            kern::gpu::OutSeg4 gu_segs;
            gu_segs.y[0] = rs.d_gate_buf; gu_segs.end_row[0] = rt.ff_local; gu_segs.ldy[0] = rt.ff_local;
            gu_segs.y[1] = rs.d_up_buf;   gu_segs.end_row[1] = 2 * rt.ff_local; gu_segs.ldy[1] = rt.ff_local;
            gu_segs.nseg = 2;
            linear_gpu_segs(r, rt.ffn_type, rt.d_gate_up, rt.rb_gu, 2 * rt.ff_local, spec.n_embd,
                            rs.d_x_norm, spec.n_embd, M, gu_segs, false, true, rt.gu_is_sp);
            if (layer_ffn_lora) {
              apply_lora_gpu(r, rt.lora_ffn_gate, rs.d_x_norm, spec.n_embd, rs.d_gate_buf, rt.ff_local, M);
              apply_lora_gpu(r, rt.lora_ffn_up, rs.d_x_norm, spec.n_embd, rs.d_up_buf, rt.ff_local, M);
            }
          }
          pt1(11);  // GateUp_Lin

          maybe_prefetch_vtq_strip0(r, rt.ffn_type, rt.d_down, spec.n_embd, rt.ff_local,
                                    spec.n_embd, rt.down_is_sp, is_prefill_chunk, M);

          pt0();
          const bool need_h_for_lora = !rt.lora_ffn_down.empty();
          if (ffn_fq && (rt.ff_local % 128 == 0) && !need_h_for_lora) {
            const bool need_xq = !skip_int8_xq(r);
            kern::gpu::launch_glu_and_fitq_act(
                rs.compute_stream, rs.d_gate_buf, rs.d_up_buf, M, rt.ff_local, spec.act == model::ActKind::GeGLU,
                nullptr, need_xq ? rs.d_xq : nullptr,
                cfg.exact_fp32_fitq ? rs.d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? rs.d_x_sum : nullptr,
                rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                ffn_vtq);
          } else {
            const int tot = M * rt.ff_local;
            kern::gpu::k_glu_activate<<<(tot + 255) / 256, 256, 0, rs.compute_stream>>>(
                rs.d_gate_buf, rs.d_up_buf, tot, spec.act == model::ActKind::GeGLU, rs.d_h_buf);
            if (ffn_fq) quant_fitq_act(r, rs.d_h_buf, rt.ff_local, M, rt.ff_local, ffn_vtq);
          }
          pt1(12);  // SwiGLU+Rot

          pt0();
          linear_gpu(r, rt.ffn_type, rt.d_down, rt.rb_down_local, spec.n_embd, rt.ff_local,
                     rs.d_h_buf, rt.ff_local, M, rs.d_ffn_accum, spec.n_embd,
                     /*accumulate=*/false, true, rt.down_is_sp);
          if (need_h_for_lora) {
            apply_lora_gpu(r, rt.lora_ffn_down, rs.d_h_buf, rt.ff_local, rs.d_ffn_accum, spec.n_embd, M);
          }
          pt1(13);  // Down_Lin

          // Prefetch next layer's QKV+Gate strip-0 on `unpack_stream` BEFORE AllReduce+Norm for triple overlap!
          if (l + 1 < spec.n_layer) {
            const auto& nxt = rs.layers[static_cast<size_t>(l + 1)];
            const auto& nls = spec.layers[l + 1];
            const bool nxt_packed = is_prefill_chunk && (M >= 32) && (rs.d_w_full_f16 != nullptr) &&
                                    (rs.d_gate_buf != nullptr) && (nxt.qkvg_rows_local <= 2 * rs.max_ff_local) &&
                                    !nxt.has_attn_lora() &&
                                    (!nls.has_attn_gate || (is_trellis128_type(nxt.attn_type) && (nxt.q_local % 128 == 0)));
            maybe_prefetch_vtq_strip0(r, nxt.attn_type, nxt.d_qkvg, nxt.qkvg_rows_local, spec.n_embd,
                                      nxt_packed ? nxt.qkvg_rows_local : nxt.q_local,
                                      nxt.qkvg_is_sp, is_prefill_chunk, M);
          }

          int fused_tap_slot = -1;
          int num_taps = 0;
          if (allow_taps) {
            num_taps = static_cast<int>(tap_layer_ids.size());
            for (int ts = 0; ts < num_taps; ++ts) {
              if (tap_layer_ids[static_cast<size_t>(ts)] == l) {
                fused_tap_slot = ts;
                break;
              }
            }
          }

          const bool nxt_has_attn_lora = (l + 1 < spec.n_layer) && rs.layers[static_cast<size_t>(l + 1)].has_attn_lora();
          const bool can_fuse_next_attn =
              (!layer_has_ple) && (!nxt_has_attn_lora) && (l + 1 < spec.n_layer) &&
              is_trellis128_type(rs.layers[static_cast<size_t>(l + 1)].attn_type) &&
              (spec.n_embd % 128 == 0);
          const bool can_fuse_final =
              (!layer_has_ple) && (l + 1 == spec.n_layer) && (!skip_lm_head) && (!last_token_logits_only) &&
              is_trellis128_type(rs.head_type) && (spec.n_embd % 128 == 0);
          bool tap_already_captured = false;

          // NVLink AllReduce #2: fuse PostFFNNorm + Residual + LayerScalar + BF16 Tap + NextAttn/Final RMSNorm + FWHT!
          if (can_fuse_allreduce(r, M, use_ll16)) {
            const bool do_rot = can_fuse_next_attn || can_fuse_final;
            const float* next_w = can_fuse_next_attn ? rs.layers[static_cast<size_t>(l + 1)].d_attn_norm
                                                     : (can_fuse_final ? rs.d_output_norm : nullptr);
            const bool next_vtq = can_fuse_next_attn ? is_vtq_type(rs.layers[static_cast<size_t>(l + 1)].attn_type)
                                                     : (can_fuse_final ? is_vtq_type(rs.head_type) : false);
            pt0();
            allreduce_fused_tp2(r, rs.d_ffn_accum, M, 2 * l + 1, use_ll16,
                                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps,
                                layer_has_ple ? nullptr : rt.d_layer_scalar,
                                do_rot, next_w, spec.rms_eps, next_vtq,
                                (!layer_has_ple && fused_tap_slot >= 0) ? rs.d_tap_bf16 : nullptr,
                                layer_has_ple ? -1 : fused_tap_slot, num_taps);
            if (can_fuse_next_attn) next_attn_pre_rotated = true;
            if (can_fuse_final) final_pre_rotated = true;
            if (!layer_has_ple && fused_tap_slot >= 0) tap_already_captured = true;
            pt1(14);  // Fused NVLink_AR_FFN + PostFFNNorm + Res + Tap + NextAttnNorm + Rot
          } else {
            const bool direct_ffn_res = (!ls.has_post_ffn_norm) && (rt.d_layer_scalar == nullptr || layer_has_ple);
            pt0();
            allreduce_tp2(r, rs.d_ffn_accum, direct_ffn_res ? rs.d_x : nullptr, M, 2 * l + 1, use_ll16);
            pt1(14);  // NVLink_AR_FFN

            if (!direct_ffn_res) {
              if (can_fuse_next_attn) {
                pt0();
                const bool need_xq = !skip_int8_xq(r);
                kern::gpu::launch_postnorm_res_and_fitq_act(
                    rs.compute_stream, rs.d_x, spec.n_embd, rs.d_ffn_accum, spec.n_embd,
                    ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                    rs.layers[static_cast<size_t>(l + 1)].d_attn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                    nullptr, spec.n_embd,
                    need_xq ? rs.d_xq : nullptr,
                    cfg.exact_fp32_fitq ? rs.d_x_rot : nullptr,
                    cfg.exact_fp32_fitq ? rs.d_x_sum : nullptr,
                    rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                    is_vtq_type(rs.layers[static_cast<size_t>(l + 1)].attn_type));
                next_attn_pre_rotated = true;
                pt1(1);  // Fused PostFFNNorm+Res+NextAttnNorm+Rot
              } else if (can_fuse_final) {
                pt0();
                const bool need_xq = !skip_int8_xq(r);
                kern::gpu::launch_postnorm_res_and_fitq_act(
                    rs.compute_stream, rs.d_x, spec.n_embd, rs.d_ffn_accum, spec.n_embd,
                    ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                    rs.d_output_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                    nullptr, spec.n_embd,
                    need_xq ? rs.d_xq : nullptr,
                    cfg.exact_fp32_fitq ? rs.d_x_rot : nullptr,
                    cfg.exact_fp32_fitq ? rs.d_x_sum : nullptr,
                    rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                    is_vtq_type(rs.head_type));
                final_pre_rotated = true;
                pt1(9);
              } else {
                pt0();
                kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, rs.compute_stream>>>(
                    rs.d_x, spec.n_embd, rs.d_ffn_accum, spec.n_embd, nullptr, 0,
                    ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                    layer_has_ple ? nullptr : rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
                pt1(9);
              }
            }
          }

          // Gemma-4 Small (E2B / E4B) Per-Layer Embedding Injection (replicated on both ranks, 0 extra NVLink comm!):
          if (layer_has_ple) {
            kern::gpu::launch_fp32_gemm_nt(rs.compute_stream, rs.d_x, spec.n_embd, rt.d_ple_inp_gate, spec.n_embd,
                                           rs.d_ple_gate, spec.ple_dim, M, spec.ple_dim, spec.n_embd, 1.0f, false);
            const int ptot = M * spec.ple_dim;
            kern::gpu::k_ple_gelu_mul<<<(ptot + 255) / 256, 256, 0, rs.compute_stream>>>(
                rs.d_ple_gate, rs.d_ple_all, rs.d_ple_gate, M, spec.n_layer, l, spec.ple_dim);
            kern::gpu::launch_fp32_gemm_nt(rs.compute_stream, rs.d_ple_gate, spec.ple_dim, rt.d_ple_proj, spec.ple_dim,
                                           rs.d_proj_tmp, spec.n_embd, M, spec.n_embd, spec.ple_dim, 1.0f, false);
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, rs.compute_stream>>>(
                rs.d_x, spec.n_embd, rs.d_proj_tmp, spec.n_embd, nullptr, 0,
                rt.d_ple_post_norm, rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
          }

          // Capture any unfused target taps on BOTH ranks (e.g. non-P2P host link or duplicate tap slots)
          if (allow_taps) {
            const int tap_tot = M * spec.n_embd;
            for (int ts = 0; ts < num_taps; ++ts) {
              if (tap_layer_ids[static_cast<size_t>(ts)] == l) {
                if (tap_already_captured && ts == fused_tap_slot) continue;
                k_tp2_pack_layer_tap_bf16<<<(tap_tot + 255) / 256, 256, 0, rs.compute_stream>>>(
                    rs.d_x, spec.n_embd, M, ts, num_taps, rs.d_tap_bf16);
              }
            }
          }
        }

        // ---- 3. Final Norm + Vocab-Sharded LM Head ----
        pt0();
        if (!skip_lm_head && rs.head_local_rows > 0) {
          const int logit_rows = last_token_logits_only ? 1 : M;
          const float* d_final_in = last_token_logits_only ? (rs.d_x + static_cast<size_t>(M - 1) * spec.n_embd) : rs.d_x;
          const bool head_fq = is_trellis128_type(rs.head_type);
          const bool head_vtq = is_vtq_type(rs.head_type);
          if (!final_pre_rotated) {
            if (head_fq && (spec.n_embd % 128 == 0)) {
              const bool need_xq = !skip_int8_xq(r);
              kern::gpu::launch_rmsnorm_and_fitq_act(
                  rs.compute_stream, d_final_in, spec.n_embd, rs.d_output_norm, spec.n_embd, logit_rows,
                  spec.rms_eps, spec.norm_add_unit_offset,
                  nullptr, spec.n_embd, nullptr, 0,
                  need_xq ? rs.d_xq : nullptr,
                  cfg.exact_fp32_fitq ? rs.d_x_rot : nullptr,
                  cfg.exact_fp32_fitq ? rs.d_x_sum : nullptr,
                  rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                  head_vtq);
            } else {
              kern::gpu::k_rmsnorm_rows<<<logit_rows, 256, 0, rs.compute_stream>>>(
                  d_final_in, spec.n_embd, rs.d_output_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                  rs.d_x_norm, spec.n_embd);
              if (head_fq) quant_fitq_act(r, rs.d_x_norm, spec.n_embd, logit_rows, spec.n_embd, head_vtq);
            }
          }
          linear_gpu(r, rs.head_type, rs.d_output_head, rs.head_rb, rs.head_local_rows, spec.n_embd,
                     rs.d_x_norm, spec.n_embd, logit_rows, rs.d_logits, rs.head_local_rows, false, false, rs.head_is_sp);
          pt1(15);  // LMHead_Lin

          pt0();
          if (want_top20) {
            kern::gpu::launch_logit_softcap_and_topk20(
                rs.compute_stream, rs.d_logits, logit_rows, rs.head_local_rows,
                spec.final_logit_softcap, spec.output_multiplier,
                need_host_logits, rs.d_top20_s1_val, rs.d_top20_s1_idx,
                rs.d_top20_val, rs.d_top20_idx, rs.d_argmax);
          } else {
            kern::gpu::launch_logit_softcap_and_argmax(
                rs.compute_stream, rs.d_logits, logit_rows, rs.head_local_rows,
                spec.final_logit_softcap, rs.d_argmax, spec.output_multiplier,
                need_scaled_logits, rs.d_argmax_pval, rs.d_argmax_pidx, rs.d_argmax_val);
          }
          pt1(16);  // Argmax/Top20
        } else {
          pt1(15);
        }

        if (r == 0) {
          if (!is_prefill_chunk) {
            if (prof_now) {
              dec_prof_steps += 1;
              dec_prof_last_m = M;
            }
          } else if (prof_now) {
            pf_prof_chunks += 1;
            pf_prof_tokens += M;
          }
        }
      };

      if (action == GraphAction::Replay) {
        AXD_TP2_CK(cudaGraphLaunch(rs.decode_graphs[static_cast<size_t>(graph_idx)].exec, rs.compute_stream));
      } else if (action == GraphAction::CaptureAndLaunch) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        if (cudaStreamBeginCapture(rs.compute_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
          emit_gpu_forward();
          if (cudaStreamEndCapture(rs.compute_stream, &graph) == cudaSuccess && graph != nullptr) {
            if (cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0) != cudaSuccess) {
              gexec = nullptr;
            }
            (void)cudaGraphDestroy(graph);
          }
        }
        if (!gexec) {
          (void)cudaGetLastError();
          capture_failed.store(true, std::memory_order_release);
        }
        exec->host_barrier(r);
        if (!capture_failed.load(std::memory_order_acquire)) {
          rs.decode_graphs[static_cast<size_t>(graph_idx)].exec = gexec;
          AXD_TP2_CK(cudaGraphLaunch(gexec, rs.compute_stream));
        } else {
          if (gexec) (void)cudaGraphExecDestroy(gexec);
          if (r == 0) cuda_graph_disabled = true;
          emit_gpu_forward();
        }
      } else {
        emit_gpu_forward();
      }

      // 1-Trip fused D2H + StreamSync + parallel pinned-to-host logits copy (eliminates extra run_both & pageable D2H!)
      if (fetch.sync) {
        if (!skip_lm_head && rs.head_local_rows > 0) {
          const int lr = (fetch.logit_rows > 0) ? fetch.logit_rows : (last_token_logits_only ? 1 : M);
          if (fetch.fetch_top20) {
            const size_t k_cnt = static_cast<size_t>(lr) * kern::gpu::kTopK20;
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_top20_val_pin, rs.d_top20_val,
                                       k_cnt * sizeof(float), cudaMemcpyDeviceToHost, rs.compute_stream));
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_top20_idx_pin, rs.d_top20_idx,
                                       k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, rs.compute_stream));
          } else if (fetch.fetch_argmax) {
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_argmax_pin, rs.d_argmax,
                                       static_cast<size_t>(lr) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, rs.compute_stream));
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_argmax_val_pin, rs.d_argmax_val,
                                       static_cast<size_t>(lr) * sizeof(float),
                                       cudaMemcpyDeviceToHost, rs.compute_stream));
          }
          if (!serial_logits_d2h && fetch.logits_out && rs.h_logits_pin) {
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_logits_pin, rs.d_logits,
                                       static_cast<size_t>(lr) * static_cast<size_t>(rs.head_local_rows) * sizeof(float),
                                       cudaMemcpyDeviceToHost, rs.compute_stream));
          }
        }
        if (rs.d_timeout_flag && rs.h_timeout_pin) {
          AXD_TP2_CK(cudaMemcpyAsync(rs.h_timeout_pin, rs.d_timeout_flag, sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, rs.compute_stream));
        }
        AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
        rs.embd_raw_copy_pending = false;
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
              !timed_out_r && rs.h_logits_pin && rs.head_local_rows > 0) {
            const int lr = (fetch.logit_rows > 0) ? fetch.logit_rows : (last_token_logits_only ? 1 : M);
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_logits_pin, rs.d_logits,
                                       static_cast<size_t>(lr) * static_cast<size_t>(rs.head_local_rows) * sizeof(float),
                                       cudaMemcpyDeviceToHost, rs.compute_stream));
            AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
          }
          turn_guard.release();
        }
        if (!timed_out_r && !logits_d2h_abort.load(std::memory_order_acquire) && !exec->aborted() &&
            !skip_lm_head && fetch.logits_out && rs.h_logits_pin && rs.head_local_rows > 0) {
          const int lr = (fetch.logit_rows > 0) ? fetch.logit_rows : (last_token_logits_only ? 1 : M);
          const size_t row_b = static_cast<size_t>(rs.head_local_rows) * sizeof(float);
          for (int m = 0; m < lr; ++m) {
            std::memcpy(fetch.logits_out + static_cast<size_t>(m) * spec.n_vocab + rs.head_vocab_off,
                        rs.h_logits_pin + static_cast<size_t>(m) * rs.head_local_rows,
                        row_b);
          }
        }
      }
    });

    if (fetch.sync) {
      check_and_handle_timeout("forward_body");
    }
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
    std::array<cudaError_t, kMaxTpWorld> rank_err = {};
    rank_err.fill(cudaSuccess);
    auto record_err = [](cudaError_t& slot, cudaError_t e) {
      if (e != cudaSuccess && slot == cudaSuccess) slot = e;
    };
    exec->run_all([&](int r) {
      if (rk[r].compute_stream) record_err(rank_err[r], cudaStreamSynchronize(rk[r].compute_stream));
      for (int p = 0; p < n_peers; ++p) {
        if (rk[r].comm_streams[p]) record_err(rank_err[r], cudaStreamSynchronize(rk[r].comm_streams[p]));
      }
    });
    clear_decode_graphs();
    if (h_ll8_shared != nullptr) {
      std::memset(h_ll8_shared, 0, host_ll8_bytes());
    }
    if (h_torq_flag_shared != nullptr) {
      std::memset(h_torq_flag_shared, 0, host_flag_bytes());
    }
    exec->run_all([&](int r) {
      auto& rs = rk[r];
      if (rs.d_row_bars) {
        record_err(rank_err[r], cudaMemsetAsync(rs.d_row_bars, 0, row_bar_bytes(), rs.compute_stream));
      }
      for (int p = 0; p < n_peers; ++p) {
        if (rs.d_comm_data[p]) {
          record_err(rank_err[r], cudaMemsetAsync(rs.d_comm_data[p], 0, comm_data_bytes(), rs.compute_stream));
        }
        if (rs.d_comm_flag[p]) {
          record_err(rank_err[r], cudaMemsetAsync(rs.d_comm_flag[p], 0, comm_flag_bytes(), rs.compute_stream));
        }
      }
      if (rs.d_timeout_flag) {
        record_err(rank_err[r], cudaMemsetAsync(rs.d_timeout_flag, 0, sizeof(uint32_t), rs.compute_stream));
      }
      if (rs.compute_stream) record_err(rank_err[r], cudaStreamSynchronize(rs.compute_stream));
      if (rs.h_timeout_pin) *rs.h_timeout_pin = 0u;
      rs.embd_raw_copy_pending = false;
    });
    std::string cleanup_err;
    for (int r = 0; r < world; ++r) {
      if (rank_err[r] != cudaSuccess) {
        if (!cleanup_err.empty()) cleanup_err += ", ";
        cleanup_err += "r" + std::to_string(r) + "=" + cudaGetErrorString(rank_err[r]);
      }
    }
    std::fill(slot_seq_len.begin(), slot_seq_len.end(), 0);
    std::fill(slot_max_seq_since_reset.begin(), slot_max_seq_since_reset.end(), 0);
    std::fill(slot_swa_valid_from.begin(), slot_swa_valid_from.end(), 0);
    kv_pool.reset_all();
    page_table_dirty = true;
    last_tree_m = 0;
    if (!cleanup_err.empty()) {
      vx::fail("Tp2Impl::{}: TP={} collective peer wait timed out ({}); "
               "recovery CUDA error(s): {}",
               caller, world, flags_str, cleanup_err);
    }
    vx::fail("Tp2Impl::{}: TP={} collective peer wait timed out ({}); "
             "row barriers, inboxes, KV state, and decode graphs reset",
             caller, world, flags_str);
  }

  void merge_sharded_argmax(int M, int32_t* out_argmax) const {
    for (int m = 0; m < M; ++m) {
      float best_val = -std::numeric_limits<float>::infinity();
      int32_t best_id = 0;
      bool have = false;
      for (int r = 0; r < world; ++r) {
        if (rk[r].head_local_rows <= 0) continue;
        const float vr = rk[r].h_argmax_val_pin[m];
        const int32_t idr = rk[r].head_vocab_off + rk[r].h_argmax_pin[m];
        if (!have || vr > best_val || (vr == best_val && idr < best_id)) {
          best_val = vr;
          best_id = idr;
          have = true;
        }
      }
      out_argmax[m] = best_id;
    }
  }

  void merge_sharded_top20(int M, Top20Row* top20_out, int32_t* argmax_out) const {
    constexpr int K = Top20Row::kK;
    for (int m = 0; m < M; ++m) {
      int ptr[kMaxTpWorld] = {0, 0, 0, 0};
      for (int k = 0; k < K; ++k) {
        int best_r = -1;
        float best_val = -1e38f;
        int32_t best_id = -1;
        for (int r = 0; r < world; ++r) {
          if (rk[r].head_local_rows <= 0 || ptr[r] >= K) continue;
          const int32_t loc_id = rk[r].h_top20_idx_pin[static_cast<size_t>(m) * K + ptr[r]];
          if (loc_id < 0) continue;
          const float vr = rk[r].h_top20_val_pin[static_cast<size_t>(m) * K + ptr[r]];
          const int32_t gid = rk[r].head_vocab_off + loc_id;
          if (best_r < 0 || vr > best_val || (vr == best_val && gid < best_id)) {
            best_r = r;
            best_val = vr;
            best_id = gid;
          }
        }
        if (best_r >= 0) {
          top20_out[m].vals[k] = best_val;
          top20_out[m].ids[k] = best_id;
          ++ptr[best_r];
        } else {
          top20_out[m].vals[k] = -1e38f;
          top20_out[m].ids[k] = -1;
        }
      }
      if (argmax_out) {
        argmax_out[m] = (top20_out[m].ids[0] >= 0) ? top20_out[m].ids[0] : 0;
      }
    }
  }
};

HybridDenseEngine::Tp2Impl::Tp2Impl(const ref::RawDenseWeights& weights,
                                    const plan::SplitPlan& split_plan,
                                    const EngineConfig& cfg)
    : st(std::make_unique<State>(weights, split_plan, cfg)) {}

HybridDenseEngine::Tp2Impl::~Tp2Impl() = default;

void HybridDenseEngine::Tp2Impl::reset_kv() {
  reset_kv_slot(0);
}

void HybridDenseEngine::Tp2Impl::reset_all_kv() {
  std::fill(st->slot_seq_len.begin(), st->slot_seq_len.end(), 0);
  std::fill(st->slot_max_seq_since_reset.begin(), st->slot_max_seq_since_reset.end(), 0);
  std::fill(st->slot_swa_valid_from.begin(), st->slot_swa_valid_from.end(), 0);
  st->kv_pool.reset_all();
  st->page_table_dirty = true;
  st->last_tree_m = 0;
}

void HybridDenseEngine::Tp2Impl::reset_kv_slot(int slot_id) {
  st->validate_slot_id(slot_id, "reset_kv_slot");
  st->slot_seq_len[static_cast<size_t>(slot_id)] = 0;
  st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = 0;
  st->slot_swa_valid_from[static_cast<size_t>(slot_id)] = 0;
  st->kv_pool.release_slot(slot_id);
  st->page_table_dirty = true;
  if (slot_id == 0) st->last_tree_m = 0;
}

void HybridDenseEngine::Tp2Impl::truncate_kv(int new_seq_len) {
  truncate_kv_slot(0, new_seq_len);
}

void HybridDenseEngine::Tp2Impl::truncate_kv_slot(int slot_id, int new_seq_len) {
  st->validate_slot_id(slot_id, "truncate_kv_slot");
  int& sl = st->slot_seq_len[static_cast<size_t>(slot_id)];
  sl = std::clamp(new_seq_len, 0, sl);
  st->kv_pool.truncate_slot(slot_id, sl);
  st->page_table_dirty = true;
  if (slot_id == 0) st->last_tree_m = 0;
}

bool HybridDenseEngine::Tp2Impl::can_reuse_kv_prefix(int prefix_len) const {
  return can_reuse_kv_prefix_slot(0, prefix_len);
}

bool HybridDenseEngine::Tp2Impl::can_reuse_kv_prefix_slot(int slot_id, int prefix_len) const {
  st->validate_slot_id(slot_id, "can_reuse_kv_prefix_slot");
  const int cur_len = st->slot_seq_len[static_cast<size_t>(slot_id)];
  const int max_seen = st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)];
  const int swa_valid_from = st->slot_swa_valid_from[static_cast<size_t>(slot_id)];
  if (prefix_len <= 0 || prefix_len > cur_len || prefix_len >= st->cfg.max_context) {
    return false;
  }
  for (int l = 0; l < st->spec.n_layer; ++l) {
    const auto& ls = st->spec.layers[l];
    if (!ls.is_sliding) continue;
    const auto& rt = st->rk[0].layers[static_cast<size_t>(l)];
    const int overwritten_end = std::max(swa_valid_from, max_seen - rt.swa_ring_cap);
    const int oldest_needed = std::max(0, prefix_len - ls.sliding_window + 1);
    if (overwritten_end > oldest_needed) return false;
  }
  return true;
}

int HybridDenseEngine::Tp2Impl::device_id() const { return st->rk[0].dev; }
int HybridDenseEngine::Tp2Impl::peer_device_id() const { return (st->world > 1) ? st->rk[1].dev : -1; }
int HybridDenseEngine::Tp2Impl::tp_device(int rank) const {
  return (rank >= 0 && rank < st->world) ? st->rk[rank].dev : -1;
}
int HybridDenseEngine::Tp2Impl::tp_world() const { return st->world; }
bool HybridDenseEngine::Tp2Impl::p2p_active() const { return st->p2p_active; }
TpCommTransport HybridDenseEngine::Tp2Impl::tp_transport() const { return st->transport; }
DualRankExecutor* HybridDenseEngine::Tp2Impl::executor() const { return st->exec.get(); }
int HybridDenseEngine::Tp2Impl::max_slots() const { return st->num_slots; }
int HybridDenseEngine::Tp2Impl::seq_len() const { return seq_len_slot(0); }
int HybridDenseEngine::Tp2Impl::seq_len_slot(int slot_id) const {
  st->validate_slot_id(slot_id, "seq_len_slot");
  return st->slot_seq_len[static_cast<size_t>(slot_id)];
}
bool HybridDenseEngine::Tp2Impl::uses_int8_kv() const { return st->kv_int8; }
int HybridDenseEngine::Tp2Impl::kv_format() const { return st->kv_fmt; }
KvPoolStats HybridDenseEngine::Tp2Impl::kv_pool_stats() const { return st->kv_pool.stats(); }
int HybridDenseEngine::Tp2Impl::kv_pool_available_blocks() const { return st->kv_pool.available_blocks(); }
int HybridDenseEngine::Tp2Impl::kv_pool_additional_blocks_needed(int slot_id, int start_pos, int count) const {
  st->validate_slot_id(slot_id, "kv_pool_additional_blocks_needed");
  return st->kv_pool.additional_blocks_needed_for_write(slot_id, start_pos, count);
}
const model::DenseModelSpec& HybridDenseEngine::Tp2Impl::spec() const { return st->spec; }
const plan::SplitPlan& HybridDenseEngine::Tp2Impl::split_plan() const { return st->plan; }
const EngineStats& HybridDenseEngine::Tp2Impl::stats() const { return st->stats; }

int32_t HybridDenseEngine::Tp2Impl::prefill(std::span<const int32_t> prompt_tokens,
                                            float* last_logits_out,
                                            std::span<const MultimodalEmbedSpan> mm_spans,
                                            std::span<const uint64_t> block_mm_tags) {
  return prefill_slot(0, prompt_tokens, last_logits_out, mm_spans, block_mm_tags);
}

int32_t HybridDenseEngine::Tp2Impl::prefill_slot(int slot_id,
                                                 std::span<const int32_t> prompt_tokens,
                                                 float* last_logits_out,
                                                 std::span<const MultimodalEmbedSpan> mm_spans,
                                                 std::span<const uint64_t> block_mm_tags) {
  return prefill_slot_chunk(slot_id, prompt_tokens, /*compute_last_logits=*/true,
                            last_logits_out, mm_spans, block_mm_tags);
}

int32_t HybridDenseEngine::Tp2Impl::prefill_slot_chunk(int slot_id,
                                                       std::span<const int32_t> chunk_tokens,
                                                       bool compute_last_logits,
                                                       float* last_logits_out,
                                                       std::span<const MultimodalEmbedSpan> mm_spans,
                                                       std::span<const uint64_t> block_mm_tags) {
  st->validate_slot_id(slot_id, "prefill_slot_chunk");
  if (chunk_tokens.empty()) vx::fail("Tp2Impl::prefill_slot_chunk: empty chunk");
  const auto t0 = std::chrono::steady_clock::now();
  if (st->pf_prof_enabled) {
    for (int i = 0; i < 17; ++i) st->rk[0].pf_prof_ms[i] = 0.0;
    st->pf_prof_chunks = 0;
    st->pf_prof_tokens = 0;
  }

  int& cur_seq = st->slot_seq_len[static_cast<size_t>(slot_id)];
  int& cur_max_seq = st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)];
  const size_t total = chunk_tokens.size();
  if (total > static_cast<size_t>(std::numeric_limits<int>::max() - cur_seq)) {
    vx::fail("Tp2Impl::prefill_slot_chunk: chunk length {} overflows int32 sequence position", total);
  }
  st->check_kv_capacity(cur_seq + static_cast<int>(total), "prefill_slot_chunk");

  const size_t pf_chunk_cap = static_cast<size_t>(st->max_batch);
  std::vector<MultimodalEmbedSpan> chunk_spans;
  for (size_t off = 0; off < total; off += pf_chunk_cap) {
    const int chunk = static_cast<int>(std::min<size_t>(pf_chunk_cap, total - off));
    st->check_kv_capacity(cur_seq + chunk, "prefill_slot_chunk");
    const bool is_last = compute_last_logits && (off + chunk == total);
    const bool is_final_iter = (off + chunk == total);
    std::vector<int32_t> pos(static_cast<size_t>(chunk));
    for (int i = 0; i < chunk; ++i) pos[static_cast<size_t>(i)] = cur_seq + i;

    st->kv_pool.prepare_write_range(slot_id, cur_seq, chunk, st->cow_scratch);
    st->exec_cow_copies_both(st->cow_scratch);
    st->page_table_dirty = true;

    chunk_spans.clear();
    const int c_lo = static_cast<int>(off);
    const int c_hi = c_lo + chunk;
    for (const auto& sp : mm_spans) {
      if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
      const int s_lo = std::max(c_lo, sp.token_offset);
      const int s_hi = std::min(c_hi, sp.token_offset + sp.num_tokens);
      if (s_lo < s_hi) {
        const size_t row_skip = static_cast<size_t>(s_lo - sp.token_offset);
        chunk_spans.push_back(MultimodalEmbedSpan{
            s_lo - c_lo,
            s_hi - s_lo,
            sp.embeds_f32 + row_skip * static_cast<size_t>(st->spec.n_embd),
        });
      }
    }

    const int chunk_start_pos = cur_seq;
    const bool want_slot_taps =
        (st->rk[0].d_tap_bf16 != nullptr) &&
        ((st->on_slot_prefill_tap_chunk != nullptr) || (slot_id == 0 && st->on_prefill_tap_chunk != nullptr));
    State::Tp2FetchOut fetch{};
    if (is_last) {
      fetch.sync = true;
      fetch.fetch_argmax = true;
      fetch.logits_out = last_logits_out;
      fetch.logit_rows = 1;
    } else if (is_final_iter) {
      fetch.sync = true;
    }
    st->forward_body(chunk_tokens.data() + off, chunk, cur_seq,
                     pos.data(), /*use_tree_swa_slots=*/false, nullptr, nullptr,
                     /*is_prefill_chunk=*/(chunk > 16),
                     /*last_token_logits_only=*/true,
                     /*need_host_logits=*/(is_last && last_logits_out != nullptr),
                     /*want_top20=*/false,
                     /*skip_lm_head=*/(!is_last),
                     chunk_spans, fetch,
                     /*h_batch_slot_ids=*/nullptr,
                     /*kv_slot_id=*/slot_id,
                     /*force_capture_taps=*/want_slot_taps);
    st->kv_pool.commit_tokens(slot_id, chunk_start_pos, chunk_tokens.subspan(off, static_cast<size_t>(chunk)),
                              block_mm_tags);
    st->page_table_dirty = true;
    cur_seq += chunk;
    cur_max_seq = std::max(cur_max_seq, cur_seq);

    if (want_slot_taps) {
      if (!fetch.sync) {
        st->exec->run_both([&](int r) {
          auto& rs = st->rk[r];
          if (rs.d_timeout_flag && rs.h_timeout_pin) {
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_timeout_pin, rs.d_timeout_flag, sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, rs.compute_stream));
          }
          AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
          rs.embd_raw_copy_pending = false;
        });
        st->check_and_handle_timeout("prefill_chunk");
      }
      const size_t tap_row_elems = st->tap_layer_ids.size() * static_cast<size_t>(st->spec.n_embd);
      for (int sub = 0; sub < chunk; sub += kPrefillChunkSize) {
        const int n_sub = std::min(kPrefillChunkSize, chunk - sub);
        if (st->on_slot_prefill_tap_chunk) {
          st->on_slot_prefill_tap_chunk(slot_id, st->rk[0].d_tap_bf16 + static_cast<size_t>(sub) * tap_row_elems,
                                        chunk_start_pos + sub, n_sub);
        } else if (slot_id == 0 && st->on_prefill_tap_chunk) {
          st->on_prefill_tap_chunk(st->rk[0].d_tap_bf16 + static_cast<size_t>(sub) * tap_row_elems,
                                   chunk_start_pos + sub, n_sub);
        }
      }
    }
  }

  int32_t next_tok = 0;
  if (compute_last_logits) {
    st->merge_sharded_argmax(1, &next_tok);
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  st->stats.prefill_tokens += total;
  st->stats.prefill_ms += wall_ms;

  if (st->pf_prof_enabled && st->pf_prof_chunks > 0) {
    const char* names[17] = {
        "Embed", "AttnNorm+Rot", "QKV+Gate_Lin", "QKVPrep+KVWr",
        "FlashAttn_SWA", "FlashAttn_Glob", "AttnGate+Rot", "Wo_Lin",
        "NVLink_AR_Attn", "PostNorm+Res", "FFNNorm+Rot", "GateUp_Lin",
        "SwiGLU+Rot", "Down_Lin", "NVLink_AR_FFN", "LMHead_Lin", "Argmax/Top20"};
    double sum_ms = 0.0;
    for (int i = 0; i < 17; ++i) sum_ms += st->rk[0].pf_prof_ms[i];
    std::printf("[TP2-PF-PROF] total=%zu tok (%d chunks, max_batch=%d, scratch=%.1f MiB/GPU) wall=%.1f ms (%.1f tok/s) sum=%.1f ms:\n",
                total, st->pf_prof_chunks, st->max_batch, st->rk[0].w_full_f16_bytes / 1048576.0,
                wall_ms, total * 1000.0 / wall_ms, sum_ms);
    for (int i = 0; i < 17; ++i) {
      std::printf("  %-15s %8.2f ms (%5.1f%%)\n", names[i], st->rk[0].pf_prof_ms[i],
                  sum_ms > 0.0 ? (100.0 * st->rk[0].pf_prof_ms[i] / sum_ms) : 0.0);
    }
  }
  return next_tok;
}

int HybridDenseEngine::Tp2Impl::try_attach_shared_prefix_slot(int slot_id,
                                                              std::span<const int32_t> prompt_ids,
                                                              std::span<const uint64_t> block_mm_tags,
                                                              int swa_donor_slot,
                                                              int swa_donor_match_len) {
  st->validate_slot_id(slot_id, "try_attach_shared_prefix_slot");
  if (prompt_ids.size() <= static_cast<size_t>(kKvPageSize)) return 0;
  std::vector<int32_t> matched_blocks;
  int matched_toks = st->kv_pool.match_shared_prefix(prompt_ids, block_mm_tags, matched_blocks);
  if (matched_toks <= 0) return 0;

  if (st->any_sliding_layers) {
    if (swa_donor_slot < 0 || swa_donor_slot >= st->num_slots) return 0;
    const int capped = std::min(matched_toks, swa_donor_match_len) & ~kKvPageMask;
    if (capped <= 0 || !can_reuse_kv_prefix_slot(swa_donor_slot, capped)) return 0;
    matched_toks = capped;
    matched_blocks.resize(static_cast<size_t>(matched_toks / kKvPageSize));
    int valid_from = 0;
    st->copy_swa_window_from_donor_both(swa_donor_slot, slot_id, matched_toks, valid_from);
    st->slot_swa_valid_from[static_cast<size_t>(slot_id)] = valid_from;
  } else {
    st->slot_swa_valid_from[static_cast<size_t>(slot_id)] = 0;
  }

  st->kv_pool.attach_prefix_blocks(slot_id, matched_blocks, prompt_ids, block_mm_tags);
  st->slot_seq_len[static_cast<size_t>(slot_id)] = matched_toks;
  st->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = matched_toks;
  st->page_table_dirty = true;
  if (slot_id == 0) st->last_tree_m = 0;
  return matched_toks;
}

std::vector<float> HybridDenseEngine::Tp2Impl::extract_embeddings(std::span<const int32_t> tokens,
                                                                  bool mean_pool,
                                                                  bool l2_normalize,
                                                                  int slot_id) {
  st->validate_slot_id(slot_id, "extract_embeddings");
  if (tokens.empty()) vx::fail("Tp2Impl::extract_embeddings: empty tokens");
  reset_kv_slot(slot_id);

  const int D = st->spec.n_embd;
  std::vector<float> accum(static_cast<size_t>(D), 0.0f);
  std::vector<float> chunk_buf(static_cast<size_t>(D), 0.0f);
  const size_t total = tokens.size();
  st->check_kv_capacity(static_cast<int>(total), "extract_embeddings");
  const size_t cap = static_cast<size_t>(st->max_batch);

  int cur_seq = 0;
  for (size_t off = 0; off < total; off += cap) {
    const int chunk = static_cast<int>(std::min<size_t>(cap, total - off));
    const bool is_last = (off + chunk == total);
    std::vector<int32_t> pos(static_cast<size_t>(chunk));
    for (int i = 0; i < chunk; ++i) pos[static_cast<size_t>(i)] = cur_seq + i;

    st->kv_pool.prepare_write_range(slot_id, cur_seq, chunk, st->cow_scratch);
    st->exec_cow_copies_both(st->cow_scratch);
    st->page_table_dirty = true;

    State::Tp2FetchOut fetch{};
    fetch.sync = true;
    st->forward_body(tokens.data() + off, chunk, cur_seq,
                     pos.data(), /*use_tree_swa_slots=*/false, nullptr, nullptr,
                     /*is_prefill_chunk=*/(chunk > 16),
                     /*last_token_logits_only=*/false,
                     /*need_host_logits=*/false,
                     /*want_top20=*/false,
                     /*skip_lm_head=*/true,
                     {}, fetch, nullptr, slot_id);
    st->kv_pool.advance_seq_len_unhashed(slot_id, cur_seq + chunk);
    cur_seq += chunk;

    // After final layer AllReduce #2, `rk[0].d_x` holds the exact full `[chunk, D]` hidden states!
    if (mean_pool || is_last) {
      AXD_TP2_CK(cudaSetDevice(st->rk[0].dev));
      auto& r0 = st->rk[0];
      if (mean_pool) {
        kern::gpu::k_rmsnorm_rows<<<chunk, 256, 0, r0.compute_stream>>>(
            r0.d_x, D, r0.d_output_norm, D, st->spec.rms_eps, st->spec.norm_add_unit_offset,
            r0.d_x_norm, D);
        kern::gpu::k_mean_pool_rows<<<(D + 255) / 256, 256, 0, r0.compute_stream>>>(
            r0.d_x_norm, chunk, D, r0.d_proj_tmp);
        AXD_TP2_CK(cudaMemcpyAsync(chunk_buf.data(), r0.d_proj_tmp,
                                   static_cast<size_t>(D) * sizeof(float),
                                   cudaMemcpyDeviceToHost, r0.compute_stream));
        AXD_TP2_CK(cudaStreamSynchronize(r0.compute_stream));
        const float w = static_cast<float>(chunk) / static_cast<float>(total);
        for (int i = 0; i < D; ++i) accum[static_cast<size_t>(i)] += chunk_buf[static_cast<size_t>(i)] * w;
      } else {
        const float* last_row = r0.d_x + static_cast<size_t>(chunk - 1) * static_cast<size_t>(D);
        kern::gpu::k_rmsnorm_rows<<<1, 256, 0, r0.compute_stream>>>(
            last_row, D, r0.d_output_norm, D, st->spec.rms_eps, st->spec.norm_add_unit_offset,
            r0.d_x_norm, D);
        AXD_TP2_CK(cudaMemcpyAsync(accum.data(), r0.d_x_norm,
                                   static_cast<size_t>(D) * sizeof(float),
                                   cudaMemcpyDeviceToHost, r0.compute_stream));
        AXD_TP2_CK(cudaStreamSynchronize(r0.compute_stream));
      }
    }
  }

  reset_kv_slot(slot_id);
  if (l2_normalize) {
    double sq = 0.0;
    for (float v : accum) sq += static_cast<double>(v) * static_cast<double>(v);
    const float inv = (sq > 1e-24) ? static_cast<float>(1.0 / std::sqrt(sq)) : 0.0f;
    for (float& v : accum) v *= inv;
  }
  return accum;
}

int32_t HybridDenseEngine::Tp2Impl::decode_one(int32_t token_id, float* logits_out) {
  int& cur_seq = st->slot_seq_len[0];
  st->check_kv_capacity(cur_seq + 1, "decode_one");
  const auto t0 = std::chrono::steady_clock::now();
  st->kv_pool.prepare_write_range(0, cur_seq, 1, st->cow_scratch);
  st->exec_cow_copies_both(st->cow_scratch);
  st->page_table_dirty = true;

  const int32_t pos = cur_seq;
  State::Tp2FetchOut fetch{};
  fetch.sync = true;
  fetch.fetch_argmax = true;
  fetch.logits_out = logits_out;
  fetch.logit_rows = 1;
  st->forward_body(&token_id, 1, cur_seq, &pos, /*use_tree_swa_slots=*/false, nullptr, nullptr,
                   /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                   /*need_host_logits=*/(logits_out != nullptr),
                   /*want_top20=*/false, /*skip_lm_head=*/false, {}, fetch);

  int32_t next_tok = 0;
  st->merge_sharded_argmax(1, &next_tok);
  st->kv_pool.commit_tokens(0, cur_seq, std::span<const int32_t>(&token_id, 1));
  st->page_table_dirty = true;
  cur_seq += 1;
  st->slot_max_seq_since_reset[0] = std::max(st->slot_max_seq_since_reset[0], cur_seq);

  const auto t1 = std::chrono::steady_clock::now();
  st->stats.decode_steps += 1;
  st->stats.decode_tokens += 1;
  st->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  return next_tok;
}

void HybridDenseEngine::Tp2Impl::decode_batch(std::span<const BatchDecodeItem> items,
                                              int32_t* argmax_out,
                                              float* logits_out) {
  const int B = static_cast<int>(items.size());
  if (B <= 0 || B > kMaxBatchSlots) {
    vx::fail("Tp2Impl::decode_batch: batch size {} out of [1, {}]", B, kMaxBatchSlots);
  }
  int32_t tokens[kMaxBatchSlots];
  int32_t positions[kMaxBatchSlots];
  int32_t slot_ids[kMaxBatchSlots];
  uint64_t seen_mask = 0ull;
  std::vector<std::pair<int32_t, int32_t>> all_cows;
  for (int i = 0; i < B; ++i) {
    const int sid = items[static_cast<size_t>(i)].slot_id;
    st->validate_slot_id(sid, "decode_batch");
    const uint64_t bit = 1ull << static_cast<unsigned>(sid);
    if ((seen_mask & bit) != 0ull) {
      vx::fail("Tp2Impl::decode_batch: duplicate slot_id {} in batch", sid);
    }
    seen_mask |= bit;
    const int pos = st->slot_seq_len[static_cast<size_t>(sid)];
    st->check_kv_capacity(pos + 1, "decode_batch");
    st->kv_pool.prepare_write_range(sid, pos, 1, st->cow_scratch);
    for (const auto& c : st->cow_scratch) all_cows.push_back(c);
    tokens[i] = items[static_cast<size_t>(i)].token_id;
    positions[i] = pos;
    slot_ids[i] = sid;
  }
  st->exec_cow_copies_both(all_cows);
  st->page_table_dirty = true;

  const auto t0 = std::chrono::steady_clock::now();
  State::Tp2FetchOut fetch{};
  fetch.sync = true;
  fetch.fetch_argmax = (argmax_out != nullptr);
  fetch.logits_out = logits_out;
  fetch.logit_rows = B;
  st->forward_body(tokens, B, /*prefix_before=*/0,
                   positions, /*use_tree_swa_slots=*/false, nullptr, nullptr,
                   /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                   /*need_host_logits=*/(logits_out != nullptr),
                   /*want_top20=*/false, /*skip_lm_head=*/false, {}, fetch,
                   slot_ids, /*kv_slot_id=*/0);

  if (argmax_out) {
    st->merge_sharded_argmax(B, argmax_out);
  }
  for (int i = 0; i < B; ++i) {
    const int sid = slot_ids[i];
    st->kv_pool.commit_tokens(sid, positions[i], std::span<const int32_t>(&tokens[i], 1));
    st->slot_seq_len[static_cast<size_t>(sid)] += 1;
    st->slot_max_seq_since_reset[static_cast<size_t>(sid)] =
        std::max(st->slot_max_seq_since_reset[static_cast<size_t>(sid)],
                 st->slot_seq_len[static_cast<size_t>(sid)]);
  }
  st->page_table_dirty = true;
  const auto t1 = std::chrono::steady_clock::now();
  st->stats.decode_steps += 1;
  st->stats.decode_tokens += static_cast<uint64_t>(B);
  st->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void HybridDenseEngine::Tp2Impl::evaluate_batch_spec(std::span<const BatchSpecItem> items,
                                                     int32_t* argmax_out,
                                                     float* logits_out,
                                                     Top20Row* top20_out,
                                                     bool capture_taps) {
  if (items.empty()) vx::fail("Tp2Impl::evaluate_batch_spec: empty items");

  int32_t tokens[kMaxSpecWindow];
  int32_t positions[kMaxSpecWindow];
  int32_t slot_ids[kMaxSpecWindow];
  uint64_t seen_mask = 0ull;
  std::vector<std::pair<int32_t, int32_t>> all_cows;
  int M = 0;
  for (const auto& it : items) {
    st->validate_slot_id(it.slot_id, "evaluate_batch_spec");
    if (it.count <= 0 || !it.tokens) {
      vx::fail("Tp2Impl::evaluate_batch_spec: invalid item count={} for slot {}", it.count, it.slot_id);
    }
    if (M + it.count > kMaxSpecWindow) {
      vx::fail("Tp2Impl::evaluate_batch_spec: total tokens {} exceeds kMaxSpecWindow={}",
               M + it.count, kMaxSpecWindow);
    }
    const uint64_t bit = 1ull << static_cast<unsigned>(it.slot_id);
    if ((seen_mask & bit) != 0ull) {
      vx::fail("Tp2Impl::evaluate_batch_spec: duplicate slot_id {} in batch", it.slot_id);
    }
    seen_mask |= bit;
    const int base_pos = st->slot_seq_len[static_cast<size_t>(it.slot_id)];
    st->check_kv_capacity(base_pos + it.count, "evaluate_batch_spec");
    st->kv_pool.prepare_write_range(it.slot_id, base_pos, it.count, st->cow_scratch);
    for (const auto& c : st->cow_scratch) all_cows.push_back(c);
    for (int j = 0; j < it.count; ++j) {
      tokens[M] = it.tokens[j];
      positions[M] = base_pos + j;
      slot_ids[M] = it.slot_id;
      ++M;
    }
    st->slot_max_seq_since_reset[static_cast<size_t>(it.slot_id)] =
        std::max(st->slot_max_seq_since_reset[static_cast<size_t>(it.slot_id)], base_pos + it.count);
  }
  st->exec_cow_copies_both(all_cows);
  st->page_table_dirty = true;

  const auto t0 = std::chrono::steady_clock::now();
  const bool want_top20 = (top20_out != nullptr);
  State::Tp2FetchOut fetch{};
  fetch.sync = true;
  fetch.fetch_argmax = (!want_top20 && argmax_out != nullptr);
  fetch.fetch_top20 = want_top20;
  fetch.logits_out = logits_out;
  fetch.logit_rows = M;
  st->forward_body(tokens, M, /*prefix_before=*/0,
                   positions, /*use_tree_swa_slots=*/false, nullptr, nullptr,
                   /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                   /*need_host_logits=*/(logits_out != nullptr),
                   want_top20,
                   /*skip_lm_head=*/false, {}, fetch,
                   slot_ids, /*kv_slot_id=*/0,
                   /*force_capture_taps=*/capture_taps);

  if (want_top20) {
    st->merge_sharded_top20(M, top20_out, argmax_out);
  } else if (argmax_out) {
    st->merge_sharded_argmax(M, argmax_out);
  }
  const auto t1 = std::chrono::steady_clock::now();
  st->stats.decode_steps += 1;
  st->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void HybridDenseEngine::Tp2Impl::commit_batch_spec(std::span<const BatchSpecCommit> commits) {
  for (const auto& c : commits) {
    st->validate_slot_id(c.slot_id, "commit_batch_spec");
    const int base_pos = st->slot_seq_len[static_cast<size_t>(c.slot_id)];
    const int acc = std::max(0, c.accepted_count);
    if (acc > 0) {
      if (!c.accepted_tokens) {
        vx::fail("Tp2Impl::commit_batch_spec: null accepted_tokens with accepted_count={}", acc);
      }
      st->kv_pool.commit_tokens(c.slot_id, base_pos,
                                std::span<const int32_t>(c.accepted_tokens, static_cast<size_t>(acc)));
    }
    st->kv_pool.truncate_slot(c.slot_id, base_pos + acc);
    st->slot_seq_len[static_cast<size_t>(c.slot_id)] = base_pos + acc;
    st->slot_max_seq_since_reset[static_cast<size_t>(c.slot_id)] =
        std::max(st->slot_max_seq_since_reset[static_cast<size_t>(c.slot_id)], base_pos + acc);
    st->stats.decode_tokens += static_cast<uint64_t>(acc);
  }
  st->page_table_dirty = true;
}

void HybridDenseEngine::Tp2Impl::evaluate_tree(const TreeWindow& tree,
                                               int32_t* argmax_per_node,
                                               float* logits_out,
                                               Top20Row* top20_out) {
  const int M = static_cast<int>(tree.tokens.size());
  if (M <= 0 || M > kMaxSpecWindow) {
    vx::fail("Tp2Impl::evaluate_tree: M={} out of [1, {}]", M, kMaxSpecWindow);
  }
  if (static_cast<int>(tree.parent.size()) != M) {
    vx::fail("Tp2Impl::evaluate_tree: parent.size() != tokens.size()");
  }
  const int cur_seq = st->slot_seq_len[0];
  st->check_kv_capacity(cur_seq + M, "evaluate_tree");
  for (int l = 0; l < st->spec.n_layer; ++l) {
    const auto& ls = st->spec.layers[l];
    const auto& rt = st->rk[0].layers[static_cast<size_t>(l)];
    if (ls.is_sliding && (rt.swa_ring_cap + M > rt.kv_cap_tokens)) {
      vx::fail("Tp2Impl::evaluate_tree: SWA scratch overflow on layer {}", l);
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<int32_t> depth(static_cast<size_t>(M), 0);
  std::vector<int32_t> pos(static_cast<size_t>(M), 0);
  std::vector<uint32_t> mask(static_cast<size_t>(M), 0u);
  st->last_slots_glob.resize(static_cast<size_t>(M));
  st->last_tree_tokens.assign(tree.tokens.begin(), tree.tokens.end());
  for (int m = 0; m < M; ++m) {
    if (m == 0) {
      depth[0] = 0;
      mask[0] = 1u;
    } else {
      const int p = tree.parent[static_cast<size_t>(m)];
      if (p < 0 || p >= m) vx::fail("Tp2Impl::evaluate_tree: invalid parent[{}] = {}", m, p);
      depth[static_cast<size_t>(m)] = depth[static_cast<size_t>(p)] + 1;
      mask[static_cast<size_t>(m)] = mask[static_cast<size_t>(p)] | (1u << m);
    }
    pos[static_cast<size_t>(m)] = cur_seq + depth[static_cast<size_t>(m)];
    st->last_slots_glob[static_cast<size_t>(m)] = st->global_scratch_base + m;
  }
  st->last_tree_m = M;

  const bool want_top20 = (top20_out != nullptr);
  State::Tp2FetchOut fetch{};
  fetch.sync = true;
  fetch.fetch_argmax = (!want_top20 && argmax_per_node != nullptr);
  fetch.fetch_top20 = want_top20;
  fetch.logits_out = logits_out;
  fetch.logit_rows = M;
  st->forward_body(tree.tokens.data(), M, cur_seq,
                   pos.data(), /*use_tree_swa_slots=*/true, st->last_slots_glob.data(),
                   mask.data(), /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                   /*need_host_logits=*/(logits_out != nullptr),
                   want_top20, /*skip_lm_head=*/false, {}, fetch);

  if (want_top20) {
    st->merge_sharded_top20(M, top20_out, argmax_per_node);
  } else if (argmax_per_node) {
    st->merge_sharded_argmax(M, argmax_per_node);
  }

  const auto t1 = std::chrono::steady_clock::now();
  st->stats.decode_steps += 1;
  st->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void HybridDenseEngine::Tp2Impl::commit_tree_path(std::span<const int32_t> accepted_nodes) {
  if (accepted_nodes.empty()) return;
  const int K = static_cast<int>(accepted_nodes.size());
  if (K > kMaxSpecWindow) vx::fail("Tp2Impl::commit_tree_path: K={} > {}", K, kMaxSpecWindow);
  int& cur_seq = st->slot_seq_len[0];
  st->check_kv_capacity(cur_seq + K, "commit_tree_path");
  st->kv_pool.prepare_write_range(0, cur_seq, K, st->cow_scratch);
  st->exec_cow_copies_both(st->cow_scratch);

  Tp2TreeCommitPlan32 cplan{};
  cplan.seq_base = cur_seq;
  int32_t accepted_toks[kMaxSpecWindow];
  for (int step = 0; step < K; ++step) {
    const int node = accepted_nodes[static_cast<size_t>(step)];
    if (node < 0 || node >= st->last_tree_m) vx::fail("Tp2Impl::commit_tree_path: node {} out of range", node);
    const int src_glob = st->last_slots_glob[static_cast<size_t>(node)];
    const int log_pos = cur_seq + step;
    const int32_t pb = st->kv_pool.phys_block(0, log_pos >> kKvPageShift);
    cplan.src_swa_node[step] = node;
    cplan.src_glob[step] = src_glob;
    cplan.dst_glob[step] = (pb << kKvPageShift) | (log_pos & kKvPageMask);
    accepted_toks[step] = (static_cast<size_t>(node) < st->last_tree_tokens.size())
                              ? st->last_tree_tokens[static_cast<size_t>(node)]
                              : 0;
  }

  st->exec->run_both([&](int r) {
    auto& rs = st->rk[r];
    const int max_kv_blocks = (rs.max_kv_local + 255) / 256;
    const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                    static_cast<unsigned>(st->spec.n_layer));
    if (st->kv_fmt == kern::gpu::kKvFmtQ4Fwht) {
      k_tp2_commit_kv_all_layers<kern::gpu::kKvFmtQ4Fwht><<<grid, 256, 0, rs.compute_stream>>>(rs.d_kv_commit_descs, cplan, K);
    } else if (st->kv_fmt == kern::gpu::kKvFmtInt8) {
      k_tp2_commit_kv_all_layers<kern::gpu::kKvFmtInt8><<<grid, 256, 0, rs.compute_stream>>>(rs.d_kv_commit_descs, cplan, K);
    } else {
      k_tp2_commit_kv_all_layers<kern::gpu::kKvFmtFp16><<<grid, 256, 0, rs.compute_stream>>>(rs.d_kv_commit_descs, cplan, K);
    }
  });

  st->kv_pool.commit_tokens(0, cur_seq, std::span<const int32_t>(accepted_toks, static_cast<size_t>(K)));
  st->page_table_dirty = true;
  cur_seq += K;
  st->slot_max_seq_since_reset[0] = std::max(st->slot_max_seq_since_reset[0], cur_seq);
  st->stats.decode_tokens += accepted_nodes.size();
}

void HybridDenseEngine::Tp2Impl::configure_target_taps(std::span<const int32_t> layer_ids,
                                                       PrefillTapCallback on_prefill_chunk) {
  const bool same_layers =
      (layer_ids.size() == st->tap_layer_ids.size()) &&
      std::equal(layer_ids.begin(), layer_ids.end(), st->tap_layer_ids.begin());
  st->on_prefill_tap_chunk = std::move(on_prefill_chunk);
  st->on_slot_prefill_tap_chunk = nullptr;
  bool all_taps_ready = true;
  for (int r = 0; r < st->world; ++r) {
    if (st->rk[r].d_tap_bf16 == nullptr) all_taps_ready = false;
  }
  if (same_layers && (layer_ids.empty() || all_taps_ready)) {
    return;
  }
  st->clear_decode_graphs();
  st->tap_layer_ids.assign(layer_ids.begin(), layer_ids.end());
  if (st->tap_layer_ids.empty()) return;

  for (int32_t lid : st->tap_layer_ids) {
    if (lid < 0 || lid >= st->spec.n_layer) {
      vx::fail("Tp2Impl::configure_target_taps: layer_id {} out of [0, {})", lid, st->spec.n_layer);
    }
  }
  const size_t need_bytes = static_cast<size_t>(st->max_batch) *
                            st->tap_layer_ids.size() *
                            static_cast<size_t>(st->spec.n_embd) *
                            sizeof(uint16_t);
  st->exec->run_both([&](int r) {
    auto& rs = st->rk[r];
    if (need_bytes > rs.d_tap_alloc_bytes) {
      if (rs.d_tap_bf16) AXD_TP2_CK(cudaFree(rs.d_tap_bf16));
      rs.d_tap_bf16 = nullptr;
      AXD_TP2_CK(cudaMalloc(&rs.d_tap_bf16, need_bytes));
      rs.d_tap_alloc_bytes = need_bytes;
    }
  });
}

void HybridDenseEngine::Tp2Impl::configure_target_taps_multi_slot(
    std::span<const int32_t> layer_ids,
    MultiSlotPrefillTapCallback on_slot_prefill_chunk) {
  configure_target_taps(layer_ids, nullptr);
  st->on_slot_prefill_tap_chunk = std::move(on_slot_prefill_chunk);
}

const uint16_t* HybridDenseEngine::Tp2Impl::tap_buffer_bf16() const {
  return st->rk[0].d_tap_bf16;
}

const uint16_t* HybridDenseEngine::Tp2Impl::tap_buffer_bf16_rank(int rank) const {
  return (rank >= 0 && rank < st->world) ? st->rk[rank].d_tap_bf16 : nullptr;
}

int HybridDenseEngine::Tp2Impl::tap_concat_dim() const {
  return static_cast<int>(st->tap_layer_ids.size()) * st->spec.n_embd;
}

SharedHeadView HybridDenseEngine::Tp2Impl::shared_output_head() const {
  if (st->rk[0].head_alloc_rows != st->spec.n_vocab) {
    vx::fail("Tp2Impl::shared_output_head: rank 0 only allocated {} / {} head rows (set EngineConfig::keep_full_head_on_rank0=true)",
             st->rk[0].head_alloc_rows, st->spec.n_vocab);
  }
  SharedHeadView v;
  v.d_weight = st->rk[0].d_output_head;
  v.type = st->rk[0].head_type;
  v.row_bytes = st->rk[0].head_rb;
  v.n_vocab = st->spec.n_vocab;
  v.n_embd = st->spec.n_embd;
  v.fitq_sp = st->rk[0].head_is_sp;
  v.vocab_offset = 0;
  v.local_rows = st->spec.n_vocab;
  return v;
}

SharedHeadView HybridDenseEngine::Tp2Impl::shared_output_head_shard(int rank) const {
  if (rank < 0 || rank >= st->world) {
    vx::fail("Tp2Impl::shared_output_head_shard: invalid rank {} for TP={}", rank, st->world);
  }
  const auto& rs = st->rk[rank];
  SharedHeadView v;
  v.d_weight = rs.d_output_head;
  v.type = rs.head_type;
  v.row_bytes = rs.head_rb;
  v.n_vocab = st->spec.n_vocab;
  v.n_embd = st->spec.n_embd;
  v.fitq_sp = rs.head_is_sp;
  v.vocab_offset = rs.head_vocab_off;
  v.local_rows = rs.head_local_rows;
  return v;
}

void HybridDenseEngine::Tp2Impl::dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const {
  if (token_id < 0 || token_id >= st->spec.n_vocab) {
    vx::fail("Tp2Impl::dequant_token_embedding: token_id {} out of [0, {})", token_id, st->spec.n_vocab);
  }
  vx::quant::dequant_row(st->embd_type,
                         st->h_token_embd.data() + static_cast<size_t>(token_id) * st->embd_rb,
                         st->spec.n_embd, out_f32);
  if (scale != 1.0f) {
    for (int i = 0; i < st->spec.n_embd; ++i) out_f32[i] *= scale;
  }
}

bool prepare_tp_p2p(std::span<const int> devices, TpLinkMode link_mode, TpCommTransport* out_transport) {
  if (out_transport) *out_transport = TpCommTransport::HostMailboxLl8;
  TpLinkMode eff = link_mode;
  if (eff == TpLinkMode::Auto) {
    if (const char* env_link = std::getenv("VXD_TP_LINK"); env_link && env_link[0] != '\0') {
      if (std::strcmp(env_link, "host") == 0) eff = TpLinkMode::Host;
      else if (std::strcmp(env_link, "p2p") == 0) eff = TpLinkMode::P2P;
      else if (std::strcmp(env_link, "pcie") == 0) eff = TpLinkMode::PcieP2P;
    }
  }
  const int w = static_cast<int>(devices.size());
  const bool require_p2p = (eff == TpLinkMode::P2P || eff == TpLinkMode::PcieP2P);
  if (eff == TpLinkMode::Host) return false;
  if (w != 2 && w != 4) {
    if (require_p2p) {
      vx::fail("TP: --tp-link {} requires 2 or 4 valid CUDA devices (got {})",
               (eff == TpLinkMode::PcieP2P) ? "pcie" : "p2p", w);
    }
    return false;
  }
  for (int i = 0; i < w; ++i) {
    if (devices[static_cast<size_t>(i)] < 0) {
      if (require_p2p) vx::fail("TP: invalid CUDA device {}", devices[static_cast<size_t>(i)]);
      return false;
    }
    for (int j = 0; j < i; ++j) {
      if (devices[static_cast<size_t>(j)] == devices[static_cast<size_t>(i)]) {
        if (require_p2p) vx::fail("TP: duplicate CUDA device {}", devices[static_cast<size_t>(i)]);
        return false;
      }
    }
  }

  int orig_dev = 0;
  const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
  if (!have_orig) (void)cudaGetLastError();

  bool all_can_access = true;
  bool all_native_atomic = true;
  for (int i = 0; i < w && all_can_access; ++i) {
    for (int j = i + 1; j < w; ++j) {
      const int da = devices[static_cast<size_t>(i)];
      const int db = devices[static_cast<size_t>(j)];
      int can_ab = 0, can_ba = 0;
      if (cudaDeviceCanAccessPeer(&can_ab, da, db) != cudaSuccess ||
          cudaDeviceCanAccessPeer(&can_ba, db, da) != cudaSuccess ||
          can_ab == 0 || can_ba == 0) {
        (void)cudaGetLastError();
        all_can_access = false;
        all_native_atomic = false;
        break;
      }
      int nat_ab = 0, nat_ba = 0;
      if (cudaDeviceGetP2PAttribute(&nat_ab, cudaDevP2PAttrNativeAtomicSupported, da, db) != cudaSuccess ||
          cudaDeviceGetP2PAttribute(&nat_ba, cudaDevP2PAttrNativeAtomicSupported, db, da) != cudaSuccess ||
          nat_ab == 0 || nat_ba == 0) {
        (void)cudaGetLastError();
        all_native_atomic = false;
      }
    }
  }

  std::vector<int> dev_vec(devices.begin(), devices.end());
  const bool all_nvlink = all_can_access && all_native_atomic && vx::probe::all_pairs_nvlink(dev_vec);
  const bool all_pix = all_can_access && !all_nvlink && vx::probe::all_pairs_pix_switch(dev_vec);

  // In Auto mode:
  //   - All-pairs NVLink (`all_nvlink`) -> probe & activate `NvLinkTorq`!
  //   - All-pairs same PCIe switch (`all_pix`) or native atomic P2P (`all_native_atomic`) -> probe & activate `PcieP2pLl8`!
  //   - Cross-root-complex PCIe (`NODE`/`SYS` without native atomics) -> skip BAR1 MMIO and use `HostMailboxLl8` cleanly.
  const bool allow_p2p_probe = all_can_access && (require_p2p || all_nvlink || all_native_atomic || all_pix);

  bool p2p_active = false;
  if (allow_p2p_probe) {
    std::vector<std::pair<int, int>> newly_enabled;
    auto disable_newly_enabled = [&]() {
      for (const auto& [src, dst] : newly_enabled) {
        if (cudaSetDevice(src) == cudaSuccess) (void)cudaDeviceDisablePeerAccess(dst);
      }
      (void)cudaGetLastError();
    };

    bool enable_ok = true;
    for (int i = 0; i < w && enable_ok; ++i) {
      for (int j = 0; j < w; ++j) {
        if (i == j) continue;
        const int src = devices[static_cast<size_t>(i)];
        const int dst = devices[static_cast<size_t>(j)];
        if (cudaSetDevice(src) != cudaSuccess) {
          (void)cudaGetLastError();
          enable_ok = false;
          break;
        }
        const cudaError_t st = cudaDeviceEnablePeerAccess(dst, 0);
        if (st == cudaSuccess) {
          newly_enabled.emplace_back(src, dst);
        } else if (st == cudaErrorPeerAccessAlreadyEnabled) {
          (void)cudaGetLastError();
        } else {
          (void)cudaGetLastError();
          enable_ok = false;
          break;
        }
      }
    }

    auto probe_u64_pair = [](int d0, int d1) -> bool {
      static std::mutex cache_mu;
      static std::vector<std::tuple<int, int, bool>> cache;
      {
        std::lock_guard<std::mutex> lk(cache_mu);
        for (const auto& [a, b, res] : cache) {
          if ((a == d0 && b == d1) || (a == d1 && b == d0)) return res;
        }
      }
      constexpr int kProbeCtas = 8;
      constexpr uint32_t kProbeThreads = static_cast<uint32_t>(kProbeCtas) * 256u;
      const size_t buf_bytes = static_cast<size_t>(kProbeThreads) * sizeof(uint64_t);
      uint64_t* in0 = nullptr;
      uint64_t* in1 = nullptr;
      uint32_t* ok0 = nullptr;
      uint32_t* ok1 = nullptr;
      cudaStream_t s0 = nullptr, s1 = nullptr;
      auto cleanup = [&]() {
        if (s0) { (void)cudaSetDevice(d0); (void)cudaStreamDestroy(s0); s0 = nullptr; }
        if (s1) { (void)cudaSetDevice(d1); (void)cudaStreamDestroy(s1); s1 = nullptr; }
        if (in0) { (void)cudaSetDevice(d0); (void)cudaFree(in0); in0 = nullptr; }
        if (ok0) { (void)cudaSetDevice(d0); (void)cudaFree(ok0); ok0 = nullptr; }
        if (in1) { (void)cudaSetDevice(d1); (void)cudaFree(in1); in1 = nullptr; }
        if (ok1) { (void)cudaSetDevice(d1); (void)cudaFree(ok1); ok1 = nullptr; }
        (void)cudaGetLastError();
      };
      bool verified = false;
      if (cudaSetDevice(d0) == cudaSuccess &&
          cudaMalloc(&in0, buf_bytes) == cudaSuccess &&
          cudaMalloc(&ok0, sizeof(uint32_t)) == cudaSuccess &&
          cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking) == cudaSuccess &&
          cudaMemsetAsync(in0, 0, buf_bytes, s0) == cudaSuccess &&
          cudaMemsetAsync(ok0, 0, sizeof(uint32_t), s0) == cudaSuccess &&
          cudaStreamSynchronize(s0) == cudaSuccess &&
          cudaSetDevice(d1) == cudaSuccess &&
          cudaMalloc(&in1, buf_bytes) == cudaSuccess &&
          cudaMalloc(&ok1, sizeof(uint32_t)) == cudaSuccess &&
          cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) == cudaSuccess &&
          cudaMemsetAsync(in1, 0, buf_bytes, s1) == cudaSuccess &&
          cudaMemsetAsync(ok1, 0, sizeof(uint32_t), s1) == cudaSuccess &&
          cudaStreamSynchronize(s1) == cudaSuccess) {
        const uint32_t p01 = 0x13579BDFu, seq01 = 0x56584401u;
        const uint32_t p10 = 0x2468ACE0u, seq10 = 0x56584402u;
        (void)cudaSetDevice(d0);
        k_tpn_u64_link_probe<<<kProbeCtas, 256, 0, s0>>>(in1, in0, p01, seq01, p10, seq10, ok0);
        (void)cudaSetDevice(d1);
        k_tpn_u64_link_probe<<<kProbeCtas, 256, 0, s1>>>(in0, in1, p10, seq10, p01, seq01, ok1);
        uint32_t h_ok0 = 0u, h_ok1 = 0u;
        const bool sync0 = (cudaSetDevice(d0) == cudaSuccess && cudaStreamSynchronize(s0) == cudaSuccess &&
                            cudaMemcpy(&h_ok0, ok0, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        const bool sync1 = (cudaSetDevice(d1) == cudaSuccess && cudaStreamSynchronize(s1) == cudaSuccess &&
                            cudaMemcpy(&h_ok1, ok1, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        verified = sync0 && sync1 && (h_ok0 == kProbeThreads) && (h_ok1 == kProbeThreads);
      }
      cleanup();
      {
        std::lock_guard<std::mutex> lk(cache_mu);
        cache.emplace_back(d0, d1, verified);
      }
      return verified;
    };

    if (enable_ok) {
      bool all_probed = true;
      for (int i = 0; i < w && all_probed; ++i) {
        for (int j = i + 1; j < w; ++j) {
          if (!probe_u64_pair(devices[static_cast<size_t>(i)], devices[static_cast<size_t>(j)])) {
            all_probed = false;
            break;
          }
        }
      }
      if (all_probed) {
        p2p_active = true;
      } else {
        disable_newly_enabled();
      }
    } else {
      disable_newly_enabled();
    }
  }

  if (have_orig) {
    (void)cudaSetDevice(orig_dev);
    (void)cudaGetLastError();
  }

  if (require_p2p && !p2p_active) {
    vx::fail("TP={}: --tp-link {} requested, but all-pairs CUDA P2P could not be enabled/verified (all_can_access={})",
             w, (eff == TpLinkMode::PcieP2P) ? "pcie" : "p2p", all_can_access ? 1 : 0);
  }
  if (p2p_active && out_transport) {
    if (eff == TpLinkMode::PcieP2P) {
      *out_transport = TpCommTransport::PcieP2pLl8;
    } else if (all_nvlink) {
      *out_transport = TpCommTransport::NvLinkTorq;
    } else {
      *out_transport = TpCommTransport::PcieP2pLl8;
    }
  }
  return p2p_active;
}

bool prepare_tp2_p2p(int dev0, int dev1, TpLinkMode link_mode) {
  const std::array<int, 2> devs{dev0, dev1};
  return prepare_tp_p2p(devs, link_mode, nullptr);
}

}  // namespace axd::engine
