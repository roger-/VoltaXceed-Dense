#include "engine/hybrid_engine.h"
#include "engine/tp2_engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/error.h"
#include "kern/cpu_fitq_avx2.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/fitq_encoder_128.h"
#include "quant/vtq.h"
#include "quant/vtq_encoder_sm70.h"

namespace axd::engine {

namespace {

#define AXD_CU_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("CUDA error at {}:{}: {} ({})", __FILE__, __LINE__, cudaGetErrorString(err__),    \
               static_cast<int>(err__));                                                         \
    }                                                                                            \
  } while (0)

inline void host_spin_wait_event(cudaEvent_t ev) {
  // User-space `cudaEventQuery` flushes WDDM command queues immediately and avoids 50-200 us Win32 kernel sleep jitter!
  for (int spin = 0; spin < 500000; ++spin) {
    const cudaError_t st = cudaEventQuery(ev);
    if (st == cudaSuccess) return;
    if (st != cudaErrorNotReady) AXD_CU_CK(st);
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
  }
  AXD_CU_CK(cudaEventSynchronize(ev));
}

struct DeviceArena {
  uint8_t* base = nullptr;
  size_t total = 0;
  size_t cursor = 0;
  int dev = -1;

  DeviceArena() = default;
  ~DeviceArena() { free_all(); }
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;

  static inline size_t align256(size_t n) { return (n + 255ull) & ~size_t(255); }
  void reserve(size_t n) {
    if (n > 0) total += align256(n);
  }
  void alloc(bool zero_all) {
    if (total == 0) return;
    (void)cudaGetDevice(&dev);
    AXD_CU_CK(cudaMalloc(&base, total));
    if (zero_all) AXD_CU_CK(cudaMemset(base, 0, total));
    cursor = 0;
  }
  uint8_t* take(size_t n) {
    if (n == 0) return nullptr;
    const size_t step = align256(n);
    if (cursor + step > total) {
      vx::fail("HybridDenseEngine DeviceArena overflow ({} + {} > {})", cursor, step, total);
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
  AXD_CU_CK(cudaMalloc(&p, nbytes + 64));
  AXD_CU_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

float* upload_fp32_vec(const std::vector<float>& v, DeviceArena* arena = nullptr) {
  if (v.empty()) return nullptr;
  const size_t bytes = v.size() * sizeof(float);
  void* d = nullptr;
  if (arena) {
    d = arena->take(bytes);
  } else {
    AXD_CU_CK(cudaMalloc(&d, bytes));
  }
  AXD_CU_CK(cudaMemcpy(d, v.data(), bytes, cudaMemcpyHostToDevice));
  return static_cast<float*>(d);
}

uint8_t* upload_raw_rows(const uint8_t* src, size_t bytes, DeviceArena* arena = nullptr) {
  if (!src || bytes == 0) return nullptr;
  uint8_t* d = nullptr;
  if (arena) {
    d = arena->take(bytes + 64);
    AXD_CU_CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
    AXD_CU_CK(cudaMemset(d + bytes, 0, 64));
  } else {
    d = static_cast<uint8_t*>(cuda_alloc_padded(bytes));
    AXD_CU_CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
  }
  return d;
}

inline constexpr bool is_vtq_type(uint32_t t) {
  return vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool is_trellis128_type(uint32_t t) {
  return vx::quant::fitq::is_fitq(static_cast<int>(t)) || vx::quant::vtq::is_vtq(static_cast<int>(t));
}

uint8_t* upload_fitq_sp_concat(uint32_t type,
                               std::span<const std::pair<const uint8_t*, int>> segs,
                               size_t src_rb,
                               int ncols,
                               bool& out_is_sp,
                               DeviceArena* arena = nullptr) {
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
                               DeviceArena* arena = nullptr) {
  const std::pair<const uint8_t*, int> one{src, nrows};
  return upload_fitq_sp_concat(type, std::span<const std::pair<const uint8_t*, int>>(&one, 1), src_rb, ncols, out_is_sp, arena);
}

struct alignas(16) DecodeStepMeta {
  int32_t prefix_before;
  int32_t pad[3];
  int32_t positions[kMaxSpecWindow];
  int32_t slots_glob[kMaxSpecWindow];
  uint32_t tree_mask[kMaxSpecWindow];
  int32_t batch_slot_ids[kMaxSpecWindow];
};

struct DecodeGraphKey {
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
  bool operator==(const DecodeGraphKey& o) const = default;
};

struct DecodeGraphEntry {
  DecodeGraphKey key;
  int seen = 0;
  cudaGraphExec_t exec = nullptr;
};

struct LayerKvCommitDesc {
  void* d_k = nullptr;
  void* d_v = nullptr;
  __half* d_ks = nullptr;
  __half* d_vs = nullptr;
  int kv_dim = 0;
  int n_head_kv = 0;
  int swa_ring_cap = 0;
  int is_sliding = 0;
};

struct TreeCommitPlan32 {
  int32_t src_swa_node[kMaxSpecWindow];
  int32_t src_glob[kMaxSpecWindow];
  int32_t dst_glob[kMaxSpecWindow];
  int seq_base = 0;
};

struct LoraGpuPair {
  float* d_a = nullptr;  // [rank, in_dim]
  float* d_b = nullptr;  // [out_dim, rank]
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 1.0f;
};

inline size_t kv_format_row_bytes(int kv_dim, int kv_fmt) {
  if (kv_fmt == kern::gpu::kKvFmtQ4Fwht) return static_cast<size_t>(kv_dim >> 1);
  if (kv_fmt == kern::gpu::kKvFmtInt8) return static_cast<size_t>(kv_dim);
  return static_cast<size_t>(kv_dim) * sizeof(__half);
}

template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_commit_kv_all_layers(
    const LayerKvCommitDesc* __restrict__ layers,
    TreeCommitPlan32 plan,
    int K) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const LayerKvCommitDesc d = layers[l];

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

static __global__ void __launch_bounds__(256) k_pack_layer_tap_bf16(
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

}  // namespace

struct HybridDenseEngine::Impl {
  struct NumaSlabAllocation {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    bool cuda_registered = false;
  };

  struct LayerRuntime {
    // Norms & scalars (VRAM)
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

    // Attention weights (VRAM: concatenated `[wq; wk; wv; wgate]` in FITQ-SP + `wo` in FITQ-SP)
    uint32_t attn_type = 0;
    size_t rb_qkv_in = 0;
    size_t rb_wo_in = 0;
    int qkvg_rows = 0;
    bool qkvg_is_sp = false;
    bool wo_is_sp = false;
    uint8_t* d_qkvg = nullptr;
    uint8_t* d_wo = nullptr;

    // KV Cache (VRAM): FP16 (`__half*`) or INT8 (`int8_t*` + `__half*` per-head scale)
    int swa_ring_cap = 0;
    int kv_cap_tokens = 0;
    int32_t* d_tree_slots_swa = nullptr;  // Fixed `[swa_ring_cap + 0 .. swa_ring_cap + kMaxSpecWindow - 1]` for this layer
    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    __half* d_k_scale = nullptr;
    __half* d_v_scale = nullptr;

    // 3-Way + VRAM-Gated GeGLU-Sparse Split FFN Weights:
    uint32_t ffn_type = 0;
    int n_vram = 0;
    int n_dma = 0;
    int n_cpu = 0;
    size_t rb_gu = 0;

    // (1) Static VRAM FFN slice (concatenated `[gate; up]` in FITQ-SP + `down` in FITQ-SP)
    size_t rb_down_vram = 0;
    bool gu_vram_is_sp = false;
    bool down_vram_is_sp = false;
    uint8_t* d_gate_up_vram = nullptr;
    uint8_t* d_down_vram = nullptr;

    // Optional VRAM GeGLU Gate Router for CPU-spilled neurons (`[n_cpu, n_embd]` in VRAM!)
    bool cpu_gate_in_vram = false;
    bool router_is_sp = false;
    uint8_t* d_gate_cpu_router = nullptr;

    // (2) Async PCIe H2D Ping-Pong DMA FFN slice (1 contiguous page-locked host slab: [gate | up | down])
    size_t rb_down_dma = 0;
    size_t dma_gate_off = 0;
    size_t dma_up_off = 0;
    size_t dma_down_off = 0;
    size_t dma_total_bytes = 0;
    uint8_t* h_dma_slab = nullptr;
    size_t h_dma_alloc_bytes = 0;
    bool h_dma_registered = false;
    bool h_dma_cuda_host = false;

    // (3) Dual-NUMA Memory-Controller Striped CPU FFN slice (`VirtualAllocExNuma` per active memory die!)
    size_t rb_down_cpu = 0;
    size_t pf_cpu_gate_off = 0;
    size_t pf_cpu_up_off = 0;
    size_t pf_cpu_down_off = 0;
    size_t pf_cpu_total_bytes = 0;
    uint8_t* h_pf_fitq_slab = nullptr;  // Zero-copy driver-pinned contiguous compressed FITQ slab for GPU Prefill!
    size_t h_pf_alloc_bytes = 0;
    bool h_pf_registered = false;
    bool h_pf_cuda_host = false;
    std::vector<NumaSlabAllocation> numa_allocs;
    std::vector<kern::cpu::CpuNumaStripe> cpu_stripes;

    // Gemma-4 Small (E2B / E4B) Per-Layer Embedding (PLE) GPU weights:
    float* d_ple_inp_gate = nullptr;  // [ple_dim, n_embd]
    float* d_ple_proj = nullptr;      // [n_embd, ple_dim]
    float* d_ple_post_norm = nullptr; // [n_embd]

    // Runtime GGUF LoRA adapters for this layer:
    std::vector<LoraGpuPair> lora_wq;
    std::vector<LoraGpuPair> lora_wk;
    std::vector<LoraGpuPair> lora_wv;
    std::vector<LoraGpuPair> lora_wgate;
    std::vector<LoraGpuPair> lora_wo;
    std::vector<LoraGpuPair> lora_ffn_gate;
    std::vector<LoraGpuPair> lora_ffn_up;
    std::vector<LoraGpuPair> lora_ffn_down;

    bool has_attn_lora() const {
      return !lora_wq.empty() || !lora_wk.empty() || !lora_wv.empty() || !lora_wgate.empty() || !lora_wo.empty();
    }
    bool has_ffn_lora() const {
      return !lora_ffn_gate.empty() || !lora_ffn_up.empty() || !lora_ffn_down.empty();
    }
    bool has_any_lora() const { return has_attn_lora() || has_ffn_lora(); }
  };

  model::DenseModelSpec spec;
  plan::SplitPlan plan;
  EngineConfig cfg;
  EngineStats stats;
  int kv_fmt = kern::gpu::kKvFmtInt8;  // 0 = FP16, 1 = INT8, 2 = Q4-FWHT
  bool kv_int8 = true;                 // true iff kv_fmt == INT8
  bool use_wmma_fp16 = false;
  int num_slots = 1;
  bool any_sliding_layers = false;
  std::vector<int> slot_seq_len;
  std::vector<int> slot_max_seq_since_reset;
  std::vector<int> slot_swa_valid_from;

  // Dynamic Paged KV Pool (Global layers, `page_size = 16`, Prefix-Block Sharing + CoW):
  PagedKvPool kv_pool;
  int total_global_blocks = 0;
  int global_scratch_base = 0;
  int page_table_stride = 0;
  int32_t* h_page_tables_pin = nullptr;
  int32_t* d_page_tables = nullptr;
  bool page_table_dirty = true;
  std::vector<std::pair<int32_t, int32_t>> cow_scratch;

  // Gemma-4 Small (E2B / E4B) Per-Layer Embeddings (PLE) runtime state:
  bool has_ple = false;
  uint32_t ple_table_type = 0;
  size_t ple_table_rb = 0;
  std::vector<uint8_t> h_ple_table;
  float* d_ple_model_proj = nullptr;  // [n_layer * ple_dim, n_embd]
  float* d_ple_proj_norm = nullptr;   // [ple_dim]
  float* d_ple_tok = nullptr;         // [max_batch, n_layer * ple_dim]
  float* d_ple_all = nullptr;         // [max_batch, n_layer * ple_dim]
  float* d_ple_gate = nullptr;        // [max_batch, ple_dim]
  float* h_ple_tok_pin = nullptr;     // [kMaxSpecWindow, n_layer * ple_dim]
  std::vector<float> h_ple_tok_stage;

  // Runtime GGUF LoRA state:
  bool has_lora = false;
  int max_lora_rank = 0;
  float* d_lora_tmp = nullptr;        // [max_batch, max_lora_rank]

  // Host embedding lookup copy (`[n_vocab, n_embd]`)
  uint32_t embd_type = 0;
  size_t embd_rb = 0;
  std::vector<uint8_t> h_token_embd;

  float* d_output_norm = nullptr;
  uint32_t head_type = 0;
  size_t head_rb = 0;
  bool head_is_sp = false;
  uint8_t* d_output_head = nullptr;

  std::vector<LayerRuntime> layers;
  LayerKvCommitDesc* d_kv_commit_descs = nullptr;
  int32_t* d_all_tree_slots_swa = nullptr;
  bool any_non_sp_gpu_slice = false;

  // Streams & Events for 3-Way Hardware Overlap
  cudaStream_t compute_stream = nullptr;
  cudaStream_t dma_stream = nullptr;
  cudaEvent_t ev_x_ready = nullptr;
  cudaEvent_t ev_embd_raw_copied = nullptr;
  bool embd_raw_copy_pending = false;
  cudaEvent_t ev_dma_ready[2] = {nullptr, nullptr};
  cudaEvent_t ev_dma_consumed[2] = {nullptr, nullptr};
  cudaEvent_t ev_pf_cpu_ready[2] = {nullptr, nullptr};
  cudaEvent_t ev_pf_cpu_consumed[2] = {nullptr, nullptr};
  bool dma_slot_busy[2] = {false, false};
  bool pf_cpu_slot_busy[2] = {false, false};

  // Ping-pong VRAM & Host Prefill staging buffers (2 slots)
  DeviceArena kv_arena;
  DeviceArena w_arena;
  size_t max_dma_slab_bytes = 0;
  size_t max_cpu_slab_bytes = 0;
  uint8_t* d_dma_pingpong[2] = {nullptr, nullptr};
  uint8_t* d_pf_cpu_pingpong[2] = {nullptr, nullptr};
  uint8_t* h_pf_cpu_stage[2] = {nullptr, nullptr};
  size_t h_pf_stage_alloc_bytes = 0;
  bool h_pf_stage_registered[2] = {false, false};
  bool h_pf_stage_cuda_host[2] = {false, false};

  // Activation Workspace
  int max_batch = kPrefillChunkSize;
  int max_q_dim = 0;
  int max_kv_dim = 0;
  int max_n_ff = 0;
  int max_n_cpu = 0;

  float* d_x = nullptr;
  float* d_x_norm = nullptr;
  float* d_q = nullptr;
  float* d_k_raw = nullptr;
  float* d_v_raw = nullptr;
  float* d_attn_gate = nullptr;
  float* d_attn_out = nullptr;
  float* d_proj_tmp = nullptr;
  float* d_gate_buf = nullptr;
  float* d_up_buf = nullptr;
  float* d_h_buf = nullptr;
  float* d_gate_router_act = nullptr;
  float* d_ffn_accum = nullptr;
  float* d_logits = nullptr;
  int32_t* d_argmax = nullptr;
  float* d_argmax_pval = nullptr;
  int32_t* d_argmax_pidx = nullptr;
  float* d_top20_s1_val = nullptr;
  int32_t* d_top20_s1_idx = nullptr;
  float* d_top20_val = nullptr;
  int32_t* d_top20_idx = nullptr;
  float* h_top20_val_pin = nullptr;
  int32_t* h_top20_idx_pin = nullptr;
  int32_t* d_positions = nullptr;
  int32_t* d_slots_glob = nullptr;
  uint32_t* d_tree_mask = nullptr;
  int32_t* d_batch_slot_ids = nullptr;

  kern::gpu::FitqAct128* d_xq = nullptr;
  float* d_x_rot = nullptr;
  float* d_x_sum = nullptr;
  __half* d_x_rot_f16 = nullptr;
  void* d_w_full_f16 = nullptr;
  size_t w_full_f16_bytes = 0;
  size_t q_attn_slab_bytes = 0;
  size_t gate_up_slab_bytes = 0;

  // Zero-Copy Mapped Pinned Host Memory for CPU AVX2 Co-Execution (written directly by SM shaders over full-duplex PCIe,
  // avoiding ALL `cudaMemcpyAsync(D2H)` Copy-Engine contention behind H2D weight DMAs!)
  float* h_x_pin = nullptr;
  float* d_x_pin_mapped = nullptr;
  float* h_gate_act_pin = nullptr;
  float* d_gate_act_mapped = nullptr;
  float* h_y_cpu_mapped = nullptr;
  float* d_y_cpu_mapped = nullptr;
  std::vector<float> h_embd_stage;

  // Pinned staging + GPU VTQ embedding dequant + Full-VRAM CUDA Graph cache:
  uint8_t* h_embd_raw_pin = nullptr;
  uint8_t* d_embd_raw_stage = nullptr;
  float* h_embd_stage_pin = nullptr;
  int32_t* h_argmax_pin = nullptr;
  DecodeStepMeta* h_step_meta_pin = nullptr;
  DecodeStepMeta* d_step_meta = nullptr;
  bool cuda_graph_disabled = false;
  std::vector<DecodeGraphEntry> decode_graphs;

  int last_tree_m = 0;
  std::vector<int32_t> last_slots_glob;
  std::vector<int32_t> last_tree_tokens;

  // Optional Multi-Layer Hidden-State Tap Capture (for DFlash Block-Diffusion Drafter)
  std::vector<int32_t> tap_layer_ids;
  uint16_t* d_tap_bf16 = nullptr;
  size_t d_tap_alloc_bytes = 0;
  PrefillTapCallback on_prefill_tap_chunk;
  MultiSlotPrefillTapCallback on_slot_prefill_tap_chunk;

  std::unique_ptr<kern::cpu::CpuFfnPool> cpu_pool;

  bool pf_prof_enabled = false;
  bool dec_prof_enabled = false;
  double pf_prof_ms[15] = {};
  double dec_prof_ms[15] = {};
  int pf_prof_chunks = 0;
  int pf_prof_tokens = 0;
  int dec_prof_steps = 0;
  int dec_prof_last_m = 0;
  cudaEvent_t pf_ev0 = nullptr;
  cudaEvent_t pf_ev1 = nullptr;

  Impl(const ref::RawDenseWeights& rw, const plan::SplitPlan& sp, const EngineConfig& c)
      : spec(rw.spec), plan(sp), cfg(c) {
    AXD_CU_CK(cudaSetDevice(cfg.device));
    num_slots = std::clamp(std::max(cfg.max_slots, 1), 1, kMaxBatchSlots);
    slot_seq_len.assign(static_cast<size_t>(num_slots), 0);
    slot_max_seq_since_reset.assign(static_cast<size_t>(num_slots), 0);
    slot_swa_valid_from.assign(static_cast<size_t>(num_slots), 0);
    for (const auto& ls : spec.layers) {
      if (ls.is_sliding) { any_sliding_layers = true; break; }
    }
    unsigned int dev_flags = 0;
    if (cudaGetDeviceFlags(&dev_flags) == cudaSuccess && (dev_flags & cudaDeviceMapHost) == 0) {
      (void)cudaGetLastError();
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
          vx::fail("HybridDenseEngine: --kv-q4 (FWHT) requires head_dim divisible by 32 (layer {} has head_dim={})",
                   ls.layer_idx, ls.head_dim);
        }
      }
    }
    kv_int8 = (kv_fmt == kern::gpu::kKvFmtInt8);

    // Initialize Dynamic Paged KV Block Pool for Global layers (`kKvPageSize = 16`):
    {
      const int target_pool_toks = std::max(
          cfg.max_context,
          (cfg.kv_pool_tokens > 0)
              ? cfg.kv_pool_tokens
              : ((plan.kv_pool_tokens > 0) ? plan.kv_pool_tokens : (cfg.max_context * num_slots)));
      total_global_blocks = (target_pool_toks + kKvPageSize - 1) / kKvPageSize;
      global_scratch_base = total_global_blocks * kKvPageSize;
      kv_pool.init(num_slots, cfg.max_context, total_global_blocks);
      page_table_stride = kv_pool.max_blocks_per_slot();
      const size_t pt_bytes = static_cast<size_t>(num_slots) * static_cast<size_t>(page_table_stride) * sizeof(int32_t);
      AXD_CU_CK(cudaMallocHost(&h_page_tables_pin, pt_bytes));
      std::memset(h_page_tables_pin, 0, pt_bytes);
      AXD_CU_CK(cudaMalloc(&d_page_tables, pt_bytes));
      AXD_CU_CK(cudaMemset(d_page_tables, 0, pt_bytes));
      page_table_dirty = true;
    }

    AXD_CU_CK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
    AXD_CU_CK(cudaStreamCreateWithFlags(&dma_stream, cudaStreamNonBlocking));
    AXD_CU_CK(cudaEventCreateWithFlags(&ev_x_ready, cudaEventDisableTiming));
    AXD_CU_CK(cudaEventCreateWithFlags(&ev_embd_raw_copied, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_dma_ready[i], cudaEventDisableTiming));
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_dma_consumed[i], cudaEventDisableTiming));
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_pf_cpu_ready[i], cudaEventDisableTiming));
      AXD_CU_CK(cudaEventCreateWithFlags(&ev_pf_cpu_consumed[i], cudaEventDisableTiming));
    }

    // Initialize NUMA-aware CPU worker pool FIRST so we know the exact memory-controller NUMA stripes!
    bool any_cpu_slice = false;
    for (int l = 0; l < spec.n_layer; ++l) {
      if (plan.layers[l].cpu_neurons() > 0) {
        any_cpu_slice = true;
        break;
      }
    }
    if (any_cpu_slice) {
      const int workers = (cfg.cpu_threads > 0) ? cfg.cpu_threads : plan.hw.cpu_workers;
      cpu_pool = std::make_unique<kern::cpu::CpuFfnPool>(workers, plan.hw.active_numa_nodes, cfg.exact_fp32_fitq);
    }
    const int num_stripes = cpu_pool ? std::max(1, cpu_pool->num_stripes()) : 1;

    // Detect the physical NUMA memory die attached to the GPU's PCIe Root Complex
    // (e.g., on Threadripper X399, PCIe Bus >= 0x40 attaches directly to Die 2 / NUMA Node 2).
    int pci_bus_id = 0;
    (void)cudaDeviceGetAttribute(&pci_bus_id, cudaDevAttrPciBusId, cfg.device);
    int gpu_numa_node = -1;
    if (!plan.hw.active_numa_nodes.empty()) {
      if (pci_bus_id >= 0x40 &&
          std::find(plan.hw.active_numa_nodes.begin(), plan.hw.active_numa_nodes.end(), 2) !=
              plan.hw.active_numa_nodes.end()) {
        gpu_numa_node = 2;
      } else {
        gpu_numa_node = plan.hw.active_numa_nodes[0];
      }
    }

    if (const char* pfe = std::getenv("VXD_PROFILE_PREFILL"); pfe && pfe[0] == '1') {
      pf_prof_enabled = true;
      AXD_CU_CK(cudaEventCreate(&pf_ev0));
      AXD_CU_CK(cudaEventCreate(&pf_ev1));
    }
    if (const char* dpe = std::getenv("VXD_PROFILE_DECODE"); dpe && dpe[0] == '1') {
      dec_prof_enabled = true;
      cuda_graph_disabled = true;
      if (!pf_ev0) AXD_CU_CK(cudaEventCreate(&pf_ev0));
      if (!pf_ev1) AXD_CU_CK(cudaEventCreate(&pf_ev1));
    }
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
    if (plan.host_pinned_dma_bytes == 0 && plan.host_avx2_ram_bytes == 0) {
      const uint64_t plan_spare = (plan.usable_vram_budget > plan.total_vram_used_bytes)
                                      ? (plan.usable_vram_budget - plan.total_vram_used_bytes)
                                      : 0ull;
      // Clamp against live GPU free VRAM so co-resident engines (e.g. Companion Drafter after a TP=2 or 70B target)
      // never promote `max_batch` beyond actual remaining physical HBM.
      uint64_t live_spare = plan_spare;
      size_t live_free_b = 0, live_total_b = 0;
      if (cudaMemGetInfo(&live_free_b, &live_total_b) == cudaSuccess) {
        live_spare = (static_cast<uint64_t>(live_free_b) > plan.total_vram_used_bytes)
                         ? (static_cast<uint64_t>(live_free_b) - plan.total_vram_used_bytes)
                         : 0ull;
      }
      const uint64_t raw_spare = std::min(plan_spare, live_spare);
      // plan.total_vram_used_bytes already includes plan.mmproj_vram_bytes; deduct any additional post-init reserve.
      const uint64_t extra_post_reserve =
          (cfg.reserved_vram_after_engine > plan.mmproj_vram_bytes)
              ? (cfg.reserved_vram_after_engine - plan.mmproj_vram_bytes)
              : 0ull;
      const uint64_t spare_vram = (raw_spare > extra_post_reserve) ? (raw_spare - extra_post_reserve) : 0ull;

      // Compute exact incremental VRAM cost per extra batch token above kPrefillChunkSize (512):
      // expanded SWA rings + prefill activation scratch + lazy d_tap_bf16 (when drafter active) + WMMA unpack scratch.
      int pre_max_q = 0, pre_max_kv = 0, pre_max_ff = 0;
      bool pre_any_gate = false;
      for (const auto& ls : spec.layers) {
        pre_max_q = std::max(pre_max_q, ls.q_dim());
        pre_max_kv = std::max(pre_max_kv, ls.kv_dim());
        pre_max_ff = std::max(pre_max_ff, ls.n_ff);
        if (ls.has_attn_gate) pre_any_gate = true;
      }
      const bool wmma_preview = (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
                                (cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16());
      const int pre_max_k = std::max({spec.n_embd, pre_max_q, pre_max_ff});
      const int pre_max_nb128 = (pre_max_k + 127) / 128;
      uint64_t act_bytes_per_tok =
          4ull * static_cast<uint64_t>(spec.n_embd) * sizeof(float) +
          2ull * static_cast<uint64_t>(pre_max_q) * sizeof(float) +
          2ull * static_cast<uint64_t>(pre_max_kv) * sizeof(float) +
          (pre_any_gate ? (static_cast<uint64_t>(pre_max_q) * sizeof(float)) : 0ull) +
          2ull * static_cast<uint64_t>(pre_max_ff) * sizeof(float) +
          2ull * sizeof(int32_t);
      if (!(wmma_preview && !cfg.exact_fp32_fitq)) {
        act_bytes_per_tok += static_cast<uint64_t>(pre_max_nb128) * sizeof(kern::gpu::FitqAct128);
      }
      if (cfg.exact_fp32_fitq) {
        act_bytes_per_tok += static_cast<uint64_t>(pre_max_nb128) * (128ull + 1ull) * sizeof(float);
      }
      if (wmma_preview) {
        act_bytes_per_tok += static_cast<uint64_t>(pre_max_nb128) * 128ull * sizeof(__half);
      }
      if (is_vtq_type(rw.token_embd.type) && (spec.n_embd % 128 == 0)) {
        act_bytes_per_tok += rw.token_embd.row_bytes();
      }
      if (spec.ple_dim > 0 && rw.ple_table.ptr() != nullptr && !rw.ple_model_proj.empty()) {
        act_bytes_per_tok += (2ull * static_cast<uint64_t>(spec.n_layer) * static_cast<uint64_t>(spec.ple_dim) +
                              static_cast<uint64_t>(spec.ple_dim)) * sizeof(float);
      }
      if (cfg.lora_stack && !cfg.lora_stack->empty()) {
        act_bytes_per_tok += static_cast<uint64_t>(std::max(1, cfg.lora_stack->max_rank)) * sizeof(float);
      }
      // Lazy d_tap_bf16 scales linearly with max_batch when a drafter is configured (budget up to 8 tap layers).
      const uint64_t tap_bytes_per_tok =
          (plan.drafter_vram_bytes > 0) ? (8ull * static_cast<uint64_t>(spec.n_embd) * sizeof(uint16_t)) : 0ull;
      const uint64_t extra_wmma_unpack =
          wmma_preview ? (static_cast<uint64_t>(pre_max_ff) * static_cast<uint64_t>(spec.n_embd) * sizeof(__half)) : 0ull;
      // `OPT-7` DeviceArena eliminates ~500-650 MiB of per-layer 2 MiB VMM rounding, so 256 MiB cushion is ample
      // and avoids blocking `max_batch=4096` promotion on 70B 32K `--kv-q4` (32 GB V100).
      constexpr uint64_t kPromoteSafetyCushion = 256ull * 1024 * 1024;

      for (int cand : {4096, 2048, 1024}) {
        const int eff_cand = std::min({cand, max_batch_cap, std::max(kPrefillChunkSize, cfg.max_context)});
        if (eff_cand <= max_batch) continue;
        const uint64_t extra_toks = (eff_cand > kPrefillChunkSize)
                                        ? static_cast<uint64_t>(eff_cand - kPrefillChunkSize)
                                        : 0ull;
        uint64_t swa_extra_bytes = 0;
        for (const auto& ls : spec.layers) {
          if (!ls.is_sliding) continue;
          const int cur_alloc = plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, kPrefillChunkSize, kMaxSpecWindow);
          const int new_alloc = plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, eff_cand, kMaxSpecWindow);
          if (new_alloc > cur_alloc) {
            const size_t row_b = kv_format_row_bytes(ls.kv_dim(), kv_fmt);
            const size_t sc_b = (kv_fmt == kern::gpu::kKvFmtFp16) ? 0ull
                                                                  : (static_cast<size_t>(ls.n_head_kv) * sizeof(__half));
            swa_extra_bytes += static_cast<uint64_t>(new_alloc - cur_alloc) * static_cast<uint64_t>(num_slots) * 2ull * (row_b + sc_b);
          }
        }
        const uint64_t incremental_need =
            swa_extra_bytes + extra_toks * (act_bytes_per_tok + tap_bytes_per_tok) +
            extra_wmma_unpack + kPromoteSafetyCushion;
        if (spare_vram >= incremental_need) {
          max_batch = eff_cand;
          break;
        }
      }
    }

    // Host token embedding table copy + GPU output norm & head
    embd_type = rw.token_embd.type;
    embd_rb = rw.token_embd.row_bytes();
    const size_t embd_total = static_cast<size_t>(spec.n_vocab) * embd_rb;
    h_token_embd.resize(embd_total);
    std::memcpy(h_token_embd.data(), rw.token_embd.ptr(), embd_total);

    d_output_norm = upload_fp32_vec(rw.output_norm);
    head_type = rw.output_head.type;
    head_rb = rw.output_head.row_bytes();
    d_output_head = upload_fitq_sp_matrix(
        head_type, rw.output_head.ptr(), spec.n_vocab, head_rb, spec.n_embd, head_is_sp);

    // Gemma-4 Small (E2B / E4B) Per-Layer Embeddings (PLE) global state & GPU projection weights:
    has_ple = (spec.ple_dim > 0) && (rw.ple_table.ptr() != nullptr) && !rw.ple_model_proj.empty();
    if (has_ple) {
      ple_table_type = rw.ple_table.type;
      ple_table_rb = rw.ple_table.row_bytes();
      const size_t ple_tot = static_cast<size_t>(spec.n_vocab) * ple_table_rb;
      h_ple_table.resize(ple_tot);
      std::memcpy(h_ple_table.data(), rw.ple_table.ptr(), ple_tot);
      d_ple_model_proj = upload_fp32_vec(rw.ple_model_proj);
      d_ple_proj_norm = upload_fp32_vec(rw.ple_proj_norm);
      const size_t ple_row = static_cast<size_t>(spec.n_layer) * static_cast<size_t>(spec.ple_dim);
      AXD_CU_CK(cudaMalloc(&d_ple_tok, static_cast<size_t>(max_batch) * ple_row * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_ple_all, static_cast<size_t>(max_batch) * ple_row * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_ple_gate, static_cast<size_t>(max_batch) * static_cast<size_t>(spec.ple_dim) * sizeof(float)));
      AXD_CU_CK(cudaMallocHost(&h_ple_tok_pin, static_cast<size_t>(kMaxSpecWindow) * ple_row * sizeof(float)));
      h_ple_tok_stage.resize(static_cast<size_t>(max_batch) * ple_row);
    }

    // Runtime GGUF LoRA Adapter workspace (zero VRAM when unused):
    if (cfg.lora_stack && !cfg.lora_stack->empty()) {
      has_lora = true;
      max_lora_rank = std::max(1, cfg.lora_stack->max_rank);
      AXD_CU_CK(cudaMalloc(&d_lora_tmp, static_cast<size_t>(max_batch) * static_cast<size_t>(max_lora_rank) * sizeof(float)));
    }

    layers.resize(spec.n_layer);
    auto align64 = [](size_t x) { return (x + 63ull) & ~size_t(63); };

    // Single-Slab Zero-VMM-Fragmentation Pre-Pass (`OPT-7`):
    // Eliminates ~500-700 MiB of NVIDIA CUDA 2 MiB VMM page-rounding waste across 60-80 layers
    // by allocating all layer KV caches + scales in 1 contiguous `kv_arena` and all layer weights + norms
    // in 1 contiguous `w_arena` (256-byte coalesced alignment + exact 64-byte padded zero tails).
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      const auto& lw = rw.layers[l];
      const auto& lp = plan.layers[l];

      const auto res_f32 = [&](const std::vector<float>& v) {
        if (!v.empty()) w_arena.reserve(v.size() * sizeof(float));
      };
      res_f32(lw.attn_norm);
      res_f32(lw.q_norm);
      res_f32(lw.k_norm);
      res_f32(lw.post_attn_norm);
      res_f32(lw.ffn_norm);
      res_f32(lw.post_ffn_norm);
      if (lw.has_layer_scalar) w_arena.reserve(sizeof(float));
      res_f32(lw.bq);
      res_f32(lw.bk);
      res_f32(lw.bv);

      int qkvg_r = ls.q_dim() + ls.kv_dim();
      if (!ls.k_eq_v) qkvg_r += ls.kv_dim();
      if (ls.has_attn_gate && lw.wgate.ptr()) qkvg_r += ls.q_dim();
      if (qkvg_r > 0 && lw.wq.row_bytes() > 0) {
        w_arena.reserve(static_cast<size_t>(qkvg_r) * lw.wq.row_bytes() + 64);
      }
      if (spec.n_embd > 0 && lw.wo.row_bytes() > 0) {
        w_arena.reserve(static_cast<size_t>(spec.n_embd) * lw.wo.row_bytes() + 64);
      }

      const int kv_cap_l = ls.is_sliding
                               ? plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, max_batch, kMaxSpecWindow)
                               : (global_scratch_base + kMaxSpecWindow + 8);
      const size_t total_kv_toks = ls.is_sliding
                                       ? (static_cast<size_t>(kv_cap_l) * static_cast<size_t>(num_slots))
                                       : static_cast<size_t>(kv_cap_l);
      const size_t kv_bytes = total_kv_toks * kv_format_row_bytes(ls.kv_dim(), kv_fmt);
      kv_arena.reserve(kv_bytes);
      kv_arena.reserve(kv_bytes);
      if (kv_fmt != kern::gpu::kKvFmtFp16) {
        const size_t sc_bytes = total_kv_toks * static_cast<size_t>(ls.n_head_kv) * sizeof(__half);
        kv_arena.reserve(sc_bytes);
        kv_arena.reserve(sc_bytes);
      }

      const int nv = lp.vram_neurons();
      const int nc = lp.cpu_neurons();
      const uint32_t ft = lw.ffn_gate.type;
      const size_t rb_gu_l = lw.ffn_gate.row_bytes();
      if (nv > 0) {
        if (rb_gu_l > 0) w_arena.reserve(static_cast<size_t>(2 * nv) * rb_gu_l + 64);
        const size_t rb_dn_v = vx::quant::row_bytes(ft, nv);
        if (spec.n_embd > 0 && rb_dn_v > 0) w_arena.reserve(static_cast<size_t>(spec.n_embd) * rb_dn_v + 64);
      }
      if (nc > 0 && lp.cpu_gate_in_vram && vx::quant::fitq::is_fitq(static_cast<int>(ft)) && (spec.n_embd % 128 == 0)) {
        if (rb_gu_l > 0) w_arena.reserve(static_cast<size_t>(nc) * rb_gu_l + 64);
      }
    }
    kv_arena.alloc(/*zero_all=*/true);
    w_arena.alloc(/*zero_all=*/false);

    // Scratch buffers if any layer enables VRAM-Gated GeGLU Sparse transposed W_down^T
    std::vector<float> down_f32_row;
    std::vector<float> down_T_f32;
    std::vector<uint8_t> down_T_fitq;
    const uint64_t avail_host_ram = (plan.hw.host_ram_avail_bytes > 0)
                                        ? plan.hw.host_ram_avail_bytes
                                        : vx::platform::memory_info().available;
    bool any_unregistered_pf = false;

    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      const auto& lw = rw.layers[l];
      const auto& lp = plan.layers[l];
      auto& rt = layers[l];

      max_q_dim = std::max(max_q_dim, ls.q_dim());
      max_kv_dim = std::max(max_kv_dim, ls.kv_dim());
      max_n_ff = std::max(max_n_ff, ls.n_ff);

      rt.d_attn_norm = upload_fp32_vec(lw.attn_norm, &w_arena);
      rt.d_q_norm = upload_fp32_vec(lw.q_norm, &w_arena);
      rt.d_k_norm = upload_fp32_vec(lw.k_norm, &w_arena);
      rt.d_post_attn_norm = upload_fp32_vec(lw.post_attn_norm, &w_arena);
      rt.d_ffn_norm = upload_fp32_vec(lw.ffn_norm, &w_arena);
      rt.d_post_ffn_norm = upload_fp32_vec(lw.post_ffn_norm, &w_arena);
      if (lw.has_layer_scalar) {
        rt.d_layer_scalar = upload_fp32_vec({lw.layer_scalar}, &w_arena);
      }
      rt.d_bq = upload_fp32_vec(lw.bq, &w_arena);
      rt.d_bk = upload_fp32_vec(lw.bk, &w_arena);
      rt.d_bv = upload_fp32_vec(lw.bv, &w_arena);

      rt.attn_type = lw.wq.type;
      rt.rb_qkv_in = lw.wq.row_bytes();
      rt.rb_wo_in = lw.wo.row_bytes();
      {
        std::vector<std::pair<const uint8_t*, int>> qkvg_segs;
        qkvg_segs.emplace_back(lw.wq.ptr(), ls.q_dim());
        qkvg_segs.emplace_back(lw.wk.ptr(), ls.kv_dim());
        if (!ls.k_eq_v) qkvg_segs.emplace_back(lw.wv.ptr(), ls.kv_dim());
        if (ls.has_attn_gate && lw.wgate.ptr()) qkvg_segs.emplace_back(lw.wgate.ptr(), ls.q_dim());
        rt.qkvg_rows = 0;
        for (const auto& sg : qkvg_segs) rt.qkvg_rows += sg.second;
        rt.d_qkvg = upload_fitq_sp_concat(rt.attn_type, qkvg_segs, rt.rb_qkv_in, spec.n_embd, rt.qkvg_is_sp, &w_arena);
      }
      rt.d_wo = upload_fitq_sp_matrix(rt.attn_type, lw.wo.ptr(), spec.n_embd, rt.rb_wo_in, ls.q_dim(), rt.wo_is_sp, &w_arena);

      // Slice pre-zeroed `kv_arena` for per-slot SWA rings + unified Paged Global KV Pool (0 VMM rounding waste!):
      rt.swa_ring_cap = ls.is_sliding
                            ? plan::compute_swa_ring_cap_tokens(ls.sliding_window, cfg.max_context, max_batch)
                            : 0;
      rt.kv_cap_tokens = ls.is_sliding
                             ? plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, max_batch, kMaxSpecWindow)
                             : (global_scratch_base + kMaxSpecWindow + 8);
      const size_t total_kv_toks = ls.is_sliding
                                       ? (static_cast<size_t>(rt.kv_cap_tokens) * static_cast<size_t>(num_slots))
                                       : static_cast<size_t>(rt.kv_cap_tokens);
      const size_t kv_bytes = total_kv_toks * kv_format_row_bytes(ls.kv_dim(), kv_fmt);
      rt.d_k_cache = kv_arena.take(kv_bytes);
      rt.d_v_cache = kv_arena.take(kv_bytes);
      if (kv_fmt != kern::gpu::kKvFmtFp16) {
        const size_t sc_bytes = total_kv_toks * static_cast<size_t>(ls.n_head_kv) * sizeof(__half);
        rt.d_k_scale = reinterpret_cast<__half*>(kv_arena.take(sc_bytes));
        rt.d_v_scale = reinterpret_cast<__half*>(kv_arena.take(sc_bytes));
      }

      // Gemma-4 PLE per-layer weights:
      if (has_ple && !lw.ple_inp_gate.empty() && !lw.ple_proj.empty()) {
        rt.d_ple_inp_gate = upload_fp32_vec(lw.ple_inp_gate);
        rt.d_ple_proj = upload_fp32_vec(lw.ple_proj);
        rt.d_ple_post_norm = upload_fp32_vec(lw.ple_post_norm);
      }

      // Runtime GGUF LoRA per-layer GPU upload:
      if (has_lora && l < static_cast<int>(cfg.lora_stack->layers.size())) {
        const auto& ll = cfg.lora_stack->layers[static_cast<size_t>(l)];
        auto upload_lora_vec = [](const std::vector<lora::LoraPair>& src, std::vector<LoraGpuPair>& dst) {
          dst.reserve(src.size());
          for (const auto& p : src) {
            LoraGpuPair gp;
            gp.rank = p.rank;
            gp.in_dim = p.in_dim;
            gp.out_dim = p.out_dim;
            gp.scale = p.scale;
            gp.d_a = upload_fp32_vec(p.a_f32);
            gp.d_b = upload_fp32_vec(p.b_f32);
            dst.push_back(gp);
          }
        };
        upload_lora_vec(ll.wq, rt.lora_wq);
        upload_lora_vec(ll.wk, rt.lora_wk);
        upload_lora_vec(ll.wv, rt.lora_wv);
        upload_lora_vec(ll.wgate, rt.lora_wgate);
        upload_lora_vec(ll.wo, rt.lora_wo);
        upload_lora_vec(ll.ffn_gate, rt.lora_ffn_gate);
        upload_lora_vec(ll.ffn_up, rt.lora_ffn_up);
        upload_lora_vec(ll.ffn_down, rt.lora_ffn_down);
      }

      // 3-Way Contiguous Repacking of FFN (`[0, n_vram)`, `[n_vram, n_vram+n_dma)`, `[n_vram+n_dma, n_ff)`)
      rt.ffn_type = lw.ffn_gate.type;
      rt.n_vram = lp.vram_neurons();
      rt.n_dma = lp.dma_neurons();
      rt.n_cpu = lp.cpu_neurons();
      max_n_cpu = std::max(max_n_cpu, rt.n_cpu);
      if (rt.n_vram + rt.n_dma + rt.n_cpu != ls.n_ff) {
        vx::fail("HybridDenseEngine: layer {} FFN slice mismatch ({} + {} + {} != {})",
                 l, rt.n_vram, rt.n_dma, rt.n_cpu, ls.n_ff);
      }
      if ((rt.n_dma > 0 || rt.n_cpu > 0) &&
          (!rt.lora_ffn_gate.empty() || !rt.lora_ffn_up.empty() || !rt.lora_ffn_down.empty())) {
        vx::fail("HybridDenseEngine: layer {} has FFN LoRA adapters (ffn_gate/up/down) on a CPU/DMA-offloaded FFN "
                 "(n_vram={}, n_dma={}, n_cpu={}); FFN LoRA requires 100% Full-VRAM FFN residency "
                 "(use a lower quantization tier, reduce --ctx/--max-slots, or use TP=2)",
                 l, rt.n_vram, rt.n_dma, rt.n_cpu);
      }
      rt.rb_gu = lw.ffn_gate.row_bytes();
      const size_t full_down_rb = lw.ffn_down.row_bytes();

      // 1) Static VRAM Slice (concatenated `[gate; up]` in FITQ-SP + `down` in FITQ-SP)
      if (rt.n_vram > 0) {
        rt.rb_down_vram = vx::quant::row_bytes(rt.ffn_type, rt.n_vram);
        const std::pair<const uint8_t*, int> gu_segs[2] = {
            {lw.ffn_gate.ptr(), rt.n_vram},
            {lw.ffn_up.ptr(), rt.n_vram},
        };
        rt.d_gate_up_vram = upload_fitq_sp_concat(
            rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(gu_segs, 2),
            rt.rb_gu, spec.n_embd, rt.gu_vram_is_sp, &w_arena);
        std::vector<uint8_t> down_tmp(static_cast<size_t>(spec.n_embd) * rt.rb_down_vram);
        for (int i = 0; i < spec.n_embd; ++i) {
          std::memcpy(down_tmp.data() + static_cast<size_t>(i) * rt.rb_down_vram,
                      lw.ffn_down.ptr() + static_cast<size_t>(i) * full_down_rb,
                      rt.rb_down_vram);
        }
        rt.d_down_vram = upload_fitq_sp_matrix(
            rt.ffn_type, down_tmp.data(), spec.n_embd, rt.rb_down_vram, rt.n_vram, rt.down_vram_is_sp, &w_arena);
      }
      if (rt.n_dma > 0 || rt.n_cpu > 0) {
        any_non_sp_gpu_slice = true;
      }

      // 2) Async PCIe DMA Slice (pinned contiguous slab)
      const size_t down_off_dma_col = (rt.n_vram > 0) ? vx::quant::row_bytes(rt.ffn_type, rt.n_vram) : 0;
      if (rt.n_dma > 0) {
        rt.rb_down_dma = vx::quant::row_bytes(rt.ffn_type, rt.n_dma);
        const size_t gu_bytes = static_cast<size_t>(rt.n_dma) * rt.rb_gu;
        const size_t dn_bytes = static_cast<size_t>(spec.n_embd) * rt.rb_down_dma;
        rt.dma_gate_off = 0;
        rt.dma_up_off = align64(gu_bytes);
        rt.dma_down_off = align64(rt.dma_up_off + gu_bytes);
        rt.dma_total_bytes = align64(rt.dma_down_off + dn_bytes);
        rt.h_dma_alloc_bytes = rt.dma_total_bytes + 64;
        rt.h_dma_slab = kern::cpu::alloc_numa_bytes(rt.h_dma_alloc_bytes, gpu_numa_node);
        if (cudaHostRegister(rt.h_dma_slab, rt.h_dma_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
          rt.h_dma_registered = true;
        } else {
          (void)cudaGetLastError();
          kern::cpu::free_numa_bytes(rt.h_dma_slab, rt.h_dma_alloc_bytes);
          rt.h_dma_slab = nullptr;
          AXD_CU_CK(cudaMallocHost(&rt.h_dma_slab, rt.h_dma_alloc_bytes));
          std::memset(rt.h_dma_slab, 0, rt.h_dma_alloc_bytes);
          rt.h_dma_cuda_host = true;
        }
        std::memcpy(rt.h_dma_slab + rt.dma_gate_off,
                    lw.ffn_gate.ptr() + static_cast<size_t>(rt.n_vram) * rt.rb_gu, gu_bytes);
        std::memcpy(rt.h_dma_slab + rt.dma_up_off,
                    lw.ffn_up.ptr() + static_cast<size_t>(rt.n_vram) * rt.rb_gu, gu_bytes);
        for (int i = 0; i < spec.n_embd; ++i) {
          std::memcpy(rt.h_dma_slab + rt.dma_down_off + static_cast<size_t>(i) * rt.rb_down_dma,
                      lw.ffn_down.ptr() + static_cast<size_t>(i) * full_down_rb + down_off_dma_col,
                      rt.rb_down_dma);
        }
        max_dma_slab_bytes = std::max(max_dma_slab_bytes, rt.dma_total_bytes);
      }

      // 3) Dual-NUMA Memory-Controller Striped CPU Slice (+ Optional VRAM GeGLU Gate Router!)
      const size_t down_off_cpu_col = down_off_dma_col + ((rt.n_dma > 0) ? vx::quant::row_bytes(rt.ffn_type, rt.n_dma) : 0);
      if (rt.n_cpu > 0) {
        rt.rb_down_cpu = vx::quant::row_bytes(rt.ffn_type, rt.n_cpu);
        const size_t row_off = static_cast<size_t>(rt.n_vram + rt.n_dma) * rt.rb_gu;

        rt.cpu_gate_in_vram = lp.cpu_gate_in_vram &&
                              vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_type)) &&
                              (spec.n_embd % 128 == 0);
        const bool unpack_cpu_i8 = !cfg.exact_fp32_fitq &&
                                   kern::cpu::host_has_avx2_fma() &&
                                   vx::quant::fitq::is_fitq(static_cast<int>(rt.ffn_type)) &&
                                   (spec.n_embd % 128 == 0) &&
                                   (rt.n_cpu % 128 == 0) &&
                                   (avail_host_ram > (16ull * 1024 * 1024 * 1024));

        if (rt.cpu_gate_in_vram) {
          // Upload `W_gate_cpu` (`[n_cpu, n_embd]`) directly to VRAM in FITQ-SP for GPU GeGLU gate routing!
          rt.d_gate_cpu_router = upload_fitq_sp_matrix(
              rt.ffn_type, lw.ffn_gate.ptr() + row_off, rt.n_cpu, rt.rb_gu, spec.n_embd, rt.router_is_sp, &w_arena);

          // Only Viterbi-re-encode `down_T_fitq` if NOT using direct rotated 8-bit `unpack_cpu_i8`!
          if (!unpack_cpu_i8) {
            down_T_fitq.resize(static_cast<size_t>(rt.n_cpu) * rt.rb_gu);
            if (cfg.fast_bench_init) {
              std::memcpy(down_T_fitq.data(), lw.ffn_up.ptr() + row_off, down_T_fitq.size());
            } else {
              down_f32_row.resize(static_cast<size_t>(rt.n_cpu));
              down_T_f32.resize(static_cast<size_t>(rt.n_cpu) * spec.n_embd);
              for (int i = 0; i < spec.n_embd; ++i) {
                vx::quant::dequant_row(rt.ffn_type,
                                       lw.ffn_down.ptr() + static_cast<size_t>(i) * full_down_rb + down_off_cpu_col,
                                       rt.n_cpu, down_f32_row.data());
                for (int j = 0; j < rt.n_cpu; ++j) {
                  down_T_f32[static_cast<size_t>(j) * spec.n_embd + i] = down_f32_row[static_cast<size_t>(j)];
                }
              }
              const int64_t n_blks = (static_cast<int64_t>(rt.n_cpu) * spec.n_embd) / 128;
              double sqnr = 0.0;
              const int rc = fitq128_encode_f32(cfg.device, static_cast<int>(rt.ffn_type),
                                                down_T_f32.data(), n_blks, down_T_fitq.data(), &sqnr);
              if (rc != 0) vx::fail("HybridDenseEngine: fitq128_encode_f32 failed transposing W_down_cpu on layer {}", l);
            }
          }
        }

        // Prefill contiguous compressed FITQ slab (`[gate (if !cpu_gate_in_vram) | up | down]`), page-registered for
        // 100% zero-CPU-copy async PCIe H2D streaming into sm_86 INT8 IMMA Tensor Cores during Chunked Prefill!
        const size_t gu_full = static_cast<size_t>(rt.n_cpu) * rt.rb_gu;
        const size_t dn_full = static_cast<size_t>(spec.n_embd) * rt.rb_down_cpu;
        rt.pf_cpu_gate_off = 0;
        rt.pf_cpu_up_off = rt.cpu_gate_in_vram ? 0 : align64(gu_full);
        rt.pf_cpu_down_off = align64(rt.pf_cpu_up_off + gu_full);
        rt.pf_cpu_total_bytes = align64(rt.pf_cpu_down_off + dn_full);
        max_cpu_slab_bytes = std::max(max_cpu_slab_bytes, rt.pf_cpu_total_bytes);

        rt.h_pf_alloc_bytes = rt.pf_cpu_total_bytes + 64;
        const int pf_node = (!plan.hw.active_numa_nodes.empty())
                                ? plan.hw.active_numa_nodes[static_cast<size_t>(l) % plan.hw.active_numa_nodes.size()]
                                : -1;
        rt.h_pf_fitq_slab = kern::cpu::alloc_numa_bytes(rt.h_pf_alloc_bytes, pf_node);
        if (cudaHostRegister(rt.h_pf_fitq_slab, rt.h_pf_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
          rt.h_pf_registered = true;
        } else {
          (void)cudaGetLastError();
          rt.h_pf_registered = false;
          any_unregistered_pf = true;
        }
        rt.h_pf_cuda_host = false;
        std::memset(rt.h_pf_fitq_slab, 0, rt.h_pf_alloc_bytes);
        if (!rt.cpu_gate_in_vram) {
          std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_gate_off, lw.ffn_gate.ptr() + row_off, gu_full);
        }
        std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_up_off, lw.ffn_up.ptr() + row_off, gu_full);
        for (int i = 0; i < spec.n_embd; ++i) {
          std::memcpy(rt.h_pf_fitq_slab + rt.pf_cpu_down_off + static_cast<size_t>(i) * rt.rb_down_cpu,
                      lw.ffn_down.ptr() + static_cast<size_t>(i) * full_down_rb + down_off_cpu_col,
                      rt.rb_down_cpu);
        }

        if (rt.h_pf_registered) ++stats.pf_pinned_layers;
        if (unpack_cpu_i8) ++stats.unpacked_i8_layers;
        if (unpack_cpu_i8 && rt.cpu_gate_in_vram && !cfg.fast_bench_init) {
          // Multi-threaded dequant of `W_down_cpu` (`[n_embd, n_cpu]`) once per layer (~3.5 ms) for L1-tiled 8-bit transpose!
          down_T_f32.resize(static_cast<size_t>(spec.n_embd) * rt.n_cpu);
          kern::cpu::dequant_fitq_matrix_mt(rt.ffn_type,
                                            rt.h_pf_fitq_slab + rt.pf_cpu_down_off,
                                            rt.rb_down_cpu, spec.n_embd, rt.n_cpu,
                                            down_T_f32.data(), 12);
        }
        const int nb_embd = spec.n_embd / 128;
        const int nb_cpu = rt.n_cpu / 128;

        rt.numa_allocs.resize(static_cast<size_t>(num_stripes));
        rt.cpu_stripes.resize(static_cast<size_t>(num_stripes));

        for (int s = 0; s < num_stripes; ++s) {
          const int node = cpu_pool ? cpu_pool->stripe_numa_node(s) : -1;
          const int p1_r0 = (rt.n_cpu * s) / num_stripes;
          const int p1_r1 = (rt.n_cpu * (s + 1)) / num_stripes;
          const int p1_len = p1_r1 - p1_r0;
          const int p2_r0 = (spec.n_embd * s) / num_stripes;
          const int p2_r1 = (spec.n_embd * (s + 1)) / num_stripes;
          const int p2_len = p2_r1 - p2_r0;

          auto& cs = rt.cpu_stripes[static_cast<size_t>(s)];
          cs.numa_node = node;
          cs.p1_r0 = p1_r0;
          cs.p1_r1 = p1_r1;
          cs.p2_r0 = p2_r0;
          cs.p2_r1 = p2_r1;

          if (unpack_cpu_i8) {
            // Allocate pre-unpacked zero-decode INT8 (`w_s8[128]` + `float w_d`) directly in NUMA-local physical DRAM!
            // Always unpack `down_s8` alongside `down_T_s8` so `M >= 3` (DFlash B=16 & SpecTree) runs 2-Phase
            // register-accumulated `vpmaddubsw` (0 L2 RMW thrash!) while `M <= 2` uses single-pass transposed `down_T_s8`!
            const size_t gate_q_b = rt.cpu_gate_in_vram ? 0 : (static_cast<size_t>(p1_len) * spec.n_embd);
            const size_t gate_d_b = rt.cpu_gate_in_vram ? 0 : (static_cast<size_t>(p1_len) * nb_embd * sizeof(float));
            const size_t up_q_b = static_cast<size_t>(p1_len) * spec.n_embd;
            const size_t up_d_b = static_cast<size_t>(p1_len) * nb_embd * sizeof(float);
            const size_t dn_q_b = static_cast<size_t>(p2_len) * rt.n_cpu;
            const size_t dn_d_b = static_cast<size_t>(p2_len) * nb_cpu * sizeof(float);
            const size_t dnT_q_b = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * spec.n_embd) : 0;
            const size_t dnT_d_b = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * nb_embd * sizeof(float)) : 0;

            const size_t off_gq = 0;
            const size_t off_gd = align64(off_gq + gate_q_b);
            const size_t off_uq = align64(off_gd + gate_d_b);
            const size_t off_ud = align64(off_uq + up_q_b);
            const size_t off_dq = align64(off_ud + up_d_b);
            const size_t off_dd = align64(off_dq + dn_q_b);
            const size_t off_tq = align64(off_dd + dn_d_b);
            const size_t off_td = align64(off_tq + dnT_q_b);
            const size_t total_u_bytes = align64(off_td + dnT_d_b) + 64;

            uint8_t* slab = kern::cpu::alloc_numa_bytes(total_u_bytes, node);
            rt.numa_allocs[static_cast<size_t>(s)] = NumaSlabAllocation{slab, total_u_bytes, false};

            if (!rt.cpu_gate_in_vram && p1_len > 0) {
              int8_t* gq = reinterpret_cast<int8_t*>(slab + off_gq);
              float* gd = reinterpret_cast<float*>(slab + off_gd);
              kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                rt.h_pf_fitq_slab + rt.pf_cpu_gate_off + static_cast<size_t>(p1_r0) * rt.rb_gu,
                                                rt.rb_gu, p1_len, spec.n_embd, gq, gd);
              cs.gate_s8 = gq;
              cs.gate_d = gd;
            }
            if (p1_len > 0) {
              int8_t* uq = reinterpret_cast<int8_t*>(slab + off_uq);
              float* ud = reinterpret_cast<float*>(slab + off_ud);
              kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                rt.h_pf_fitq_slab + rt.pf_cpu_up_off + static_cast<size_t>(p1_r0) * rt.rb_gu,
                                                rt.rb_gu, p1_len, spec.n_embd, uq, ud);
              cs.up_s8 = uq;
              cs.up_d = ud;
            }
            if (p2_len > 0) {
              int8_t* dq = reinterpret_cast<int8_t*>(slab + off_dq);
              float* dd = reinterpret_cast<float*>(slab + off_dd);
              kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                rt.h_pf_fitq_slab + rt.pf_cpu_down_off + static_cast<size_t>(p2_r0) * rt.rb_down_cpu,
                                                rt.rb_down_cpu, p2_len, rt.n_cpu, dq, dd);
              cs.down_s8 = dq;
              cs.down_d = dd;
            }
            if (rt.cpu_gate_in_vram && p1_len > 0) {
              int8_t* tq = reinterpret_cast<int8_t*>(slab + off_tq);
              float* td = reinterpret_cast<float*>(slab + off_td);
              if (cfg.fast_bench_init) {
                kern::cpu::unpack_fitq_rows_to_i8(rt.ffn_type,
                                                  rt.h_pf_fitq_slab + rt.pf_cpu_up_off + static_cast<size_t>(p1_r0) * rt.rb_gu,
                                                  rt.rb_gu, p1_len, spec.n_embd, tq, td);
              } else {
                kern::cpu::transpose_f32_to_rot_i8_mt(rt.ffn_type, down_T_f32.data(),
                                                      spec.n_embd, rt.n_cpu, p1_r0, p1_len,
                                                      tq, td, 8);
              }
              cs.down_T_s8 = tq;
              cs.down_T_d = td;
            }

            cs.gate = rt.cpu_gate_in_vram ? nullptr : (rt.h_pf_fitq_slab + rt.pf_cpu_gate_off + static_cast<size_t>(p1_r0) * rt.rb_gu);
            cs.up = rt.h_pf_fitq_slab + rt.pf_cpu_up_off + static_cast<size_t>(p1_r0) * rt.rb_gu;
            cs.down = rt.h_pf_fitq_slab + rt.pf_cpu_down_off + static_cast<size_t>(p2_r0) * rt.rb_down_cpu;
          } else {
            const size_t s_gate_b = rt.cpu_gate_in_vram ? 0 : (static_cast<size_t>(p1_len) * rt.rb_gu);
            const size_t s_up_b = static_cast<size_t>(p1_len) * rt.rb_gu;
            const size_t s_dn_b = static_cast<size_t>(p2_len) * rt.rb_down_cpu;
            const size_t s_dnT_b = rt.cpu_gate_in_vram ? (static_cast<size_t>(p1_len) * rt.rb_gu) : 0;

            const size_t off_gate = 0;
            const size_t off_up = align64(off_gate + s_gate_b);
            const size_t off_dn = align64(off_up + s_up_b);
            const size_t off_dnT = align64(off_dn + s_dn_b);
            const size_t total_s_bytes = align64(off_dnT + s_dnT_b) + 64;

            uint8_t* slab = kern::cpu::alloc_numa_bytes(total_s_bytes, node);
            std::memset(slab, 0, total_s_bytes);

            if (!rt.cpu_gate_in_vram && s_gate_b > 0) {
              std::memcpy(slab + off_gate,
                          rt.h_pf_fitq_slab + rt.pf_cpu_gate_off + static_cast<size_t>(p1_r0) * rt.rb_gu,
                          s_gate_b);
            }
            if (s_up_b > 0) {
              std::memcpy(slab + off_up,
                          rt.h_pf_fitq_slab + rt.pf_cpu_up_off + static_cast<size_t>(p1_r0) * rt.rb_gu,
                          s_up_b);
            }
            if (s_dn_b > 0) {
              std::memcpy(slab + off_dn,
                          rt.h_pf_fitq_slab + rt.pf_cpu_down_off + static_cast<size_t>(p2_r0) * rt.rb_down_cpu,
                          s_dn_b);
            }
            if (rt.cpu_gate_in_vram && s_dnT_b > 0) {
              std::memcpy(slab + off_dnT,
                          down_T_fitq.data() + static_cast<size_t>(p1_r0) * rt.rb_gu,
                          s_dnT_b);
            }

            rt.numa_allocs[static_cast<size_t>(s)] = NumaSlabAllocation{slab, total_s_bytes, false};
            cs.gate = rt.cpu_gate_in_vram ? nullptr : (slab + off_gate);
            cs.up = slab + off_up;
            cs.down = slab + off_dn;
            cs.down_transposed = rt.cpu_gate_in_vram ? (slab + off_dnT) : nullptr;
          }
        }
      }
    }

    if (kv_arena.cursor != kv_arena.total || w_arena.cursor != w_arena.total) {
      vx::fail("HybridDenseEngine: DeviceArena size mismatch (kv {}/{}, w {}/{})",
               kv_arena.cursor, kv_arena.total, w_arena.cursor, w_arena.total);
    }

    if (max_dma_slab_bytes > 0) {
      for (int i = 0; i < 2; ++i) {
        d_dma_pingpong[i] = static_cast<uint8_t*>(cuda_alloc_padded(max_dma_slab_bytes));
      }
    }
    if (max_cpu_slab_bytes > 0) {
      h_pf_stage_alloc_bytes = max_cpu_slab_bytes + 64;
      for (int i = 0; i < 2; ++i) {
        d_pf_cpu_pingpong[i] = static_cast<uint8_t*>(cuda_alloc_padded(max_cpu_slab_bytes));
        if (any_unregistered_pf) {
          h_pf_cpu_stage[i] = kern::cpu::alloc_numa_bytes(h_pf_stage_alloc_bytes, gpu_numa_node);
          if (cudaHostRegister(h_pf_cpu_stage[i], h_pf_stage_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
            h_pf_stage_registered[i] = true;
          } else {
            (void)cudaGetLastError();
            kern::cpu::free_numa_bytes(h_pf_cpu_stage[i], h_pf_stage_alloc_bytes);
            h_pf_cpu_stage[i] = nullptr;
            AXD_CU_CK(cudaMallocHost(&h_pf_cpu_stage[i], h_pf_stage_alloc_bytes));
            h_pf_stage_cuda_host[i] = true;
          }
        }
      }
    }

    bool any_attn_gate = false;
    for (int l = 0; l < spec.n_layer; ++l) {
      if (spec.layers[l].has_attn_gate) { any_attn_gate = true; break; }
    }
    const int max_k_dim = std::max({spec.n_embd, max_q_dim, max_n_ff});
    const size_t mb = static_cast<size_t>(max_batch);
    AXD_CU_CK(cudaMalloc(&d_x, mb * spec.n_embd * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_x_norm, mb * spec.n_embd * sizeof(float)));
    q_attn_slab_bytes = 2ull * mb * max_q_dim * sizeof(float);
    AXD_CU_CK(cudaMalloc(&d_q, q_attn_slab_bytes));
    d_attn_out = d_q + mb * max_q_dim;
    AXD_CU_CK(cudaMalloc(&d_k_raw, mb * max_kv_dim * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_v_raw, mb * max_kv_dim * sizeof(float)));
    if (any_attn_gate) {
      AXD_CU_CK(cudaMalloc(&d_attn_gate, mb * max_q_dim * sizeof(float)));
    }
    AXD_CU_CK(cudaMalloc(&d_proj_tmp, mb * spec.n_embd * sizeof(float)));
    gate_up_slab_bytes = 2ull * mb * max_n_ff * sizeof(float);
    AXD_CU_CK(cudaMalloc(&d_gate_buf, gate_up_slab_bytes));
    d_up_buf = d_gate_buf + mb * max_n_ff;
    d_h_buf = d_gate_buf;  // Alias in-place inside `k_glu_activate` (saves 42 MiB VRAM at mb=512!)
    if (max_n_cpu > 0) {
      AXD_CU_CK(cudaMalloc(&d_gate_router_act, static_cast<size_t>(kMaxSpecWindow) * max_n_cpu * sizeof(float)));
      AXD_CU_CK(cudaHostAlloc(&h_gate_act_pin, static_cast<size_t>(kMaxSpecWindow) * max_n_cpu * sizeof(float),
                              cudaHostAllocMapped));
      AXD_CU_CK(cudaHostGetDevicePointer(&d_gate_act_mapped, h_gate_act_pin, 0));
    }
    AXD_CU_CK(cudaMalloc(&d_ffn_accum, mb * spec.n_embd * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_logits, static_cast<size_t>(kMaxSpecWindow) * spec.n_vocab * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_argmax, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_argmax_pval,
                         static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_argmax_pidx,
                         static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_top20_s1_val,
                         static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_top20_s1_idx,
                         static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_top20_val, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
    AXD_CU_CK(cudaMalloc(&d_top20_idx, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_CU_CK(cudaMallocHost(&h_top20_val_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
    AXD_CU_CK(cudaMallocHost(&h_top20_idx_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
    {
      std::vector<LayerKvCommitDesc> h_kvd(static_cast<size_t>(spec.n_layer));
      for (int l = 0; l < spec.n_layer; ++l) {
        h_kvd[static_cast<size_t>(l)].d_k = layers[l].d_k_cache;
        h_kvd[static_cast<size_t>(l)].d_v = layers[l].d_v_cache;
        h_kvd[static_cast<size_t>(l)].d_ks = layers[l].d_k_scale;
        h_kvd[static_cast<size_t>(l)].d_vs = layers[l].d_v_scale;
        h_kvd[static_cast<size_t>(l)].kv_dim = spec.layers[l].kv_dim();
        h_kvd[static_cast<size_t>(l)].n_head_kv = spec.layers[l].n_head_kv;
        h_kvd[static_cast<size_t>(l)].swa_ring_cap = layers[l].swa_ring_cap;
        h_kvd[static_cast<size_t>(l)].is_sliding = spec.layers[l].is_sliding ? 1 : 0;
      }
      AXD_CU_CK(cudaMalloc(&d_kv_commit_descs, h_kvd.size() * sizeof(LayerKvCommitDesc)));
      AXD_CU_CK(cudaMemcpy(d_kv_commit_descs, h_kvd.data(),
                           h_kvd.size() * sizeof(LayerKvCommitDesc), cudaMemcpyHostToDevice));
    }
    {
      // Per-layer SWA speculative tree scratch slots `[swa_ring_cap + 0 .. swa_ring_cap + kMaxSpecWindow - 1]`.
      // Ensures heterogeneous sliding-window sizes across layers never alias history or write OOB.
      std::vector<int32_t> h_tree_swa(static_cast<size_t>(spec.n_layer) * kMaxSpecWindow, 0);
      for (int l = 0; l < spec.n_layer; ++l) {
        if (spec.layers[l].is_sliding) {
          for (int m = 0; m < kMaxSpecWindow; ++m) {
            h_tree_swa[static_cast<size_t>(l) * kMaxSpecWindow + static_cast<size_t>(m)] =
                layers[l].swa_ring_cap + m;
          }
        }
      }
      AXD_CU_CK(cudaMalloc(&d_all_tree_slots_swa, h_tree_swa.size() * sizeof(int32_t)));
      AXD_CU_CK(cudaMemcpy(d_all_tree_slots_swa, h_tree_swa.data(),
                           h_tree_swa.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
      for (int l = 0; l < spec.n_layer; ++l) {
        if (spec.layers[l].is_sliding) {
          layers[l].d_tree_slots_swa = d_all_tree_slots_swa + static_cast<size_t>(l) * kMaxSpecWindow;
        }
      }
    }
    AXD_CU_CK(cudaMalloc(&d_positions, mb * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_slots_glob, mb * sizeof(int32_t)));
    AXD_CU_CK(cudaMalloc(&d_tree_mask, static_cast<size_t>(kMaxSpecWindow) * sizeof(uint32_t)));
    AXD_CU_CK(cudaMalloc(&d_batch_slot_ids, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));

    use_wmma_fp16 = (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
                    (cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16());
    const int max_nb128 = (max_k_dim + 127) / 128;
    if (!skip_int8_xq_for_sp()) {
      AXD_CU_CK(cudaMalloc(&d_xq, mb * max_nb128 * sizeof(kern::gpu::FitqAct128)));
    }
    if (cfg.exact_fp32_fitq) {
      AXD_CU_CK(cudaMalloc(&d_x_rot, mb * max_nb128 * 128 * sizeof(float)));
      AXD_CU_CK(cudaMalloc(&d_x_sum, mb * max_nb128 * sizeof(float)));
    }
    if (use_wmma_fp16) {
      AXD_CU_CK(cudaMalloc(&d_x_rot_f16, mb * max_nb128 * 128 * sizeof(__half)));
      if (max_n_ff > 0) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
          // Deduct post-init Drafter + VisionEncoder VRAM reserves BEFORE sizing optional d_w_full_f16 unpack cache.
          const uint64_t post_init_reserve =
              plan.drafter_vram_bytes + std::max(plan.mmproj_vram_bytes, cfg.reserved_vram_after_engine);
          const uint64_t avail_after_reserve =
              (static_cast<uint64_t>(free_b) > post_init_reserve)
                  ? (static_cast<uint64_t>(free_b) - post_init_reserve)
                  : 0ull;
          const size_t full_b = static_cast<size_t>(max_n_ff) * spec.n_embd * sizeof(__half);
          const size_t cap_b = (max_batch >= 1024) ? full_b : std::min<size_t>(full_b, 160ull << 20);
          constexpr uint64_t kHeadroom = 64ull << 20;
          const size_t min_scratch = std::min<size_t>(cap_b, 32ull << 20);
          if (min_scratch > 0 && avail_after_reserve > kHeadroom + min_scratch) {
            const uint64_t avail_net = avail_after_reserve - kHeadroom;
            const uint64_t max_safe =
                (avail_net >= (16ull << 20)) ? (avail_net & ~((16ull << 20) - 1ull)) : avail_net;
            size_t try_b = std::min<size_t>(cap_b, static_cast<size_t>(max_safe));
            while (try_b >= min_scratch) {
              if (cudaMalloc(&d_w_full_f16, try_b) == cudaSuccess) {
                w_full_f16_bytes = try_b;
                break;
              }
              (void)cudaGetLastError();
              d_w_full_f16 = nullptr;
              w_full_f16_bytes = 0;
              const size_t next_b = (try_b >= (32ull << 20)) ? ((try_b / 2) & ~((16ull << 20) - 1ull)) : 0;
              if (next_b >= try_b) break;
              try_b = next_b;
            }
          }
        }
      }
    }

    AXD_CU_CK(cudaHostAlloc(&h_x_pin, static_cast<size_t>(kMaxSpecWindow) * spec.n_embd * sizeof(float),
                            cudaHostAllocMapped));
    AXD_CU_CK(cudaHostGetDevicePointer(&d_x_pin_mapped, h_x_pin, 0));
    AXD_CU_CK(cudaHostAlloc(&h_y_cpu_mapped, static_cast<size_t>(kMaxSpecWindow) * spec.n_embd * sizeof(float),
                            cudaHostAllocMapped));
    AXD_CU_CK(cudaHostGetDevicePointer(&d_y_cpu_mapped, h_y_cpu_mapped, 0));
    h_embd_stage.resize(mb * spec.n_embd);

    AXD_CU_CK(cudaMallocHost(&h_embd_stage_pin, static_cast<size_t>(kMaxSpecWindow) * spec.n_embd * sizeof(float)));
    AXD_CU_CK(cudaMallocHost(&h_argmax_pin, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
    AXD_CU_CK(cudaMallocHost(&h_step_meta_pin, sizeof(DecodeStepMeta)));
    AXD_CU_CK(cudaMalloc(&d_step_meta, sizeof(DecodeStepMeta)));
    if (is_vtq_type(embd_type) && (spec.n_embd % 128 == 0) && embd_rb > 0) {
      const size_t raw_stage_b = mb * embd_rb;
      AXD_CU_CK(cudaMallocHost(&h_embd_raw_pin, raw_stage_b));
      AXD_CU_CK(cudaMalloc(&d_embd_raw_stage, raw_stage_b + 64));
    }
    if (const char* dg = std::getenv("VXD_DISABLE_CUDA_GRAPH"); dg && dg[0] == '1') {
      cuda_graph_disabled = true;
    }
  }

  void clear_decode_graphs() {
    for (auto& g : decode_graphs) {
      if (g.exec) (void)cudaGraphExecDestroy(g.exec);
    }
    decode_graphs.clear();
  }

  ~Impl() {
    (void)cudaSetDevice(cfg.device);
    if (compute_stream) (void)cudaStreamSynchronize(compute_stream);
    if (dma_stream) (void)cudaStreamSynchronize(dma_stream);
    if (dec_prof_enabled && dec_prof_steps > 0) {
      const char* names[15] = {
          "Embed", "AttnNorm+Rot", "QKV+Gate_Lin", "QKVPrep+KVWr",
          "FlashAttn_SWA", "FlashAttn_Glob", "AttnGate+Rot", "Wo_Lin",
          "PostNorm+Res", "FFNNorm+Rot", "GateUp_Lin", "SwiGLU+Rot",
          "Down_Lin", "LMHead_Lin", "Argmax/Top20"};
      double sum_ms = 0.0;
      for (int i = 0; i < 15; ++i) sum_ms += dec_prof_ms[i];
      std::fprintf(stderr, "[DEC-PROF] steps=%d last_M=%d avg=%.3f ms/step (sum=%.1f ms):\n",
                   dec_prof_steps, dec_prof_last_m, sum_ms / dec_prof_steps, sum_ms);
      for (int i = 0; i < 15; ++i) {
        std::fprintf(stderr, "  %-15s %7.3f ms/step (%5.1f%%)\n", names[i],
                     dec_prof_ms[i] / dec_prof_steps,
                     sum_ms > 0.0 ? (100.0 * dec_prof_ms[i] / sum_ms) : 0.0);
      }
    }
    clear_decode_graphs();
    if (cpu_pool) cpu_pool->wait();
    auto cf = [](void* p) { if (p) (void)cudaFree(p); };
    auto chf = [](void* p) { if (p) (void)cudaFreeHost(p); };

    for (auto& rt : layers) {
      cf(rt.d_ple_inp_gate); cf(rt.d_ple_proj); cf(rt.d_ple_post_norm);
      auto free_lora_vec = [&](std::vector<LoraGpuPair>& vec) {
        for (auto& gp : vec) { cf(gp.d_a); cf(gp.d_b); }
      };
      free_lora_vec(rt.lora_wq); free_lora_vec(rt.lora_wk); free_lora_vec(rt.lora_wv);
      free_lora_vec(rt.lora_wgate); free_lora_vec(rt.lora_wo);
      free_lora_vec(rt.lora_ffn_gate); free_lora_vec(rt.lora_ffn_up); free_lora_vec(rt.lora_ffn_down);
      if (rt.h_dma_cuda_host) {
        chf(rt.h_dma_slab);
      } else {
        if (rt.h_dma_registered && rt.h_dma_slab) (void)cudaHostUnregister(rt.h_dma_slab);
        if (rt.h_dma_slab) kern::cpu::free_numa_bytes(rt.h_dma_slab, rt.h_dma_alloc_bytes);
      }
      if (rt.h_pf_cuda_host) {
        chf(rt.h_pf_fitq_slab);
      } else {
        if (rt.h_pf_registered && rt.h_pf_fitq_slab) (void)cudaHostUnregister(rt.h_pf_fitq_slab);
        if (rt.h_pf_fitq_slab) kern::cpu::free_numa_bytes(rt.h_pf_fitq_slab, rt.h_pf_alloc_bytes);
      }
      for (auto& na : rt.numa_allocs) {
        if (na.cuda_registered && na.ptr) (void)cudaHostUnregister(na.ptr);
        kern::cpu::free_numa_bytes(na.ptr, na.bytes);
      }
    }
    kv_arena.free_all();
    w_arena.free_all();
    cf(d_output_norm); cf(d_output_head);
    cf(d_page_tables); chf(h_page_tables_pin);
    cf(d_ple_model_proj); cf(d_ple_proj_norm); cf(d_ple_tok); cf(d_ple_all); cf(d_ple_gate); chf(h_ple_tok_pin);
    cf(d_lora_tmp);
    for (int i = 0; i < 2; ++i) {
      cf(d_dma_pingpong[i]);
      cf(d_pf_cpu_pingpong[i]);
      if (h_pf_stage_cuda_host[i]) {
        chf(h_pf_cpu_stage[i]);
      } else {
        if (h_pf_stage_registered[i] && h_pf_cpu_stage[i]) (void)cudaHostUnregister(h_pf_cpu_stage[i]);
        if (h_pf_cpu_stage[i]) kern::cpu::free_numa_bytes(h_pf_cpu_stage[i], h_pf_stage_alloc_bytes);
      }
      if (ev_dma_ready[i]) (void)cudaEventDestroy(ev_dma_ready[i]);
      if (ev_dma_consumed[i]) (void)cudaEventDestroy(ev_dma_consumed[i]);
      if (ev_pf_cpu_ready[i]) (void)cudaEventDestroy(ev_pf_cpu_ready[i]);
      if (ev_pf_cpu_consumed[i]) (void)cudaEventDestroy(ev_pf_cpu_consumed[i]);
    }
    if (ev_x_ready) (void)cudaEventDestroy(ev_x_ready);
    if (ev_embd_raw_copied) (void)cudaEventDestroy(ev_embd_raw_copied);
    cf(d_x); cf(d_x_norm); cf(d_q); cf(d_k_raw); cf(d_v_raw); cf(d_attn_gate);
    cf(d_proj_tmp); cf(d_gate_buf);
    cf(d_gate_router_act); cf(d_ffn_accum); cf(d_logits); cf(d_argmax);
    cf(d_argmax_pval); cf(d_argmax_pidx);
    cf(d_top20_s1_val); cf(d_top20_s1_idx); cf(d_top20_val); cf(d_top20_idx);
    chf(h_top20_val_pin); chf(h_top20_idx_pin);
    cf(d_kv_commit_descs); cf(d_all_tree_slots_swa);
    cf(d_positions); cf(d_slots_glob); cf(d_tree_mask); cf(d_batch_slot_ids);
    cf(d_xq); cf(d_x_rot); cf(d_x_sum); cf(d_x_rot_f16); cf(d_w_full_f16);
    cf(d_tap_bf16);
    cf(d_embd_raw_stage);
    cf(d_step_meta);
    chf(h_embd_raw_pin);
    chf(h_embd_stage_pin);
    chf(h_argmax_pin);
    chf(h_step_meta_pin);
    chf(h_x_pin);
    chf(h_gate_act_pin);
    chf(h_y_cpu_mapped);
    if (pf_ev0) (void)cudaEventDestroy(pf_ev0);
    if (pf_ev1) (void)cudaEventDestroy(pf_ev1);
    if (compute_stream) (void)cudaStreamDestroy(compute_stream);
    if (dma_stream) (void)cudaStreamDestroy(dma_stream);
  }

  void sync_page_tables_h2d() {
    if (!page_table_dirty || !d_page_tables || !h_page_tables_pin) return;
    kv_pool.fill_flat_page_table(h_page_tables_pin, page_table_stride);
    const size_t pt_bytes =
        static_cast<size_t>(num_slots) * static_cast<size_t>(page_table_stride) * sizeof(int32_t);
    AXD_CU_CK(cudaMemcpyAsync(d_page_tables, h_page_tables_pin, pt_bytes,
                              cudaMemcpyHostToDevice, compute_stream));
    page_table_dirty = false;
  }

  void exec_cow_copies(const std::vector<std::pair<int32_t, int32_t>>& copies) {
    if (copies.empty()) return;
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      if (ls.is_sliding) continue;
      const auto& rt = layers[l];
      const size_t row_b = kv_format_row_bytes(ls.kv_dim(), kv_fmt);
      const size_t tot_b = static_cast<size_t>(kKvPageSize) * row_b;
      const int grid = std::max(1, std::min(256, static_cast<int>((tot_b + 255) / 256)));
      for (const auto& [dst_pb, src_pb] : copies) {
        kern::gpu::k_copy_kv_tokens_raw<<<grid, 256, 0, compute_stream>>>(
            rt.d_k_cache, rt.d_v_cache, rt.d_k_scale, rt.d_v_scale,
            row_b, ls.n_head_kv,
            static_cast<size_t>(src_pb) << kKvPageShift,
            static_cast<size_t>(dst_pb) << kKvPageShift,
            kKvPageSize);
      }
    }
  }

  void copy_swa_window_from_donor(int donor_slot, int dst_slot, int prefix_len, int& out_valid_from) {
    out_valid_from = 0;
    if (donor_slot == dst_slot || prefix_len <= 0 || !any_sliding_layers) return;
    int max_copy_start = 0;
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      if (!ls.is_sliding) continue;
      const auto& rt = layers[l];
      const int copy_start = std::max(0, prefix_len - ls.sliding_window);
      max_copy_start = std::max(max_copy_start, copy_start);
      const int count = prefix_len - copy_start;
      if (count <= 0) continue;
      const size_t row_b = kv_format_row_bytes(ls.kv_dim(), kv_fmt);
      const size_t donor_base = static_cast<size_t>(donor_slot) * static_cast<size_t>(rt.kv_cap_tokens);
      const size_t dst_base = static_cast<size_t>(dst_slot) * static_cast<size_t>(rt.kv_cap_tokens);
      const int r0 = copy_start % rt.swa_ring_cap;
      const int n1 = std::min(count, rt.swa_ring_cap - r0);
      const int n2 = count - n1;
      auto launch_copy = [&](int ring_off, int n_tok) {
        if (n_tok <= 0) return;
        const size_t tot_b = static_cast<size_t>(n_tok) * row_b;
        const int grid = std::max(1, std::min(512, static_cast<int>((tot_b + 255) / 256)));
        kern::gpu::k_copy_kv_tokens_raw<<<grid, 256, 0, compute_stream>>>(
            rt.d_k_cache, rt.d_v_cache, rt.d_k_scale, rt.d_v_scale,
            row_b, ls.n_head_kv,
            donor_base + static_cast<size_t>(ring_off),
            dst_base + static_cast<size_t>(ring_off),
            n_tok);
      };
      launch_copy(r0, n1);
      if (n2 > 0) launch_copy(0, n2);
    }
    out_valid_from = max_copy_start;
  }

  void stage_ple_tokens_h2d(const int32_t* tokens, int M) {
    if (!has_ple) return;
    const int total_ple = spec.n_layer * spec.ple_dim;
    const float tok_sc = std::sqrt(static_cast<float>(spec.ple_dim));
    const bool use_pinned = (M <= kMaxSpecWindow && h_ple_tok_pin != nullptr);
    float* dst_base = use_pinned ? h_ple_tok_pin : h_ple_tok_stage.data();
    for (int m = 0; m < M; ++m) {
      const int32_t tid = tokens[m];
      float* dst = dst_base + static_cast<size_t>(m) * static_cast<size_t>(total_ple);
      vx::quant::dequant_row(ple_table_type, h_ple_table.data() + static_cast<size_t>(tid) * ple_table_rb,
                             total_ple, dst);
      for (int i = 0; i < total_ple; ++i) dst[i] *= tok_sc;
    }
    AXD_CU_CK(cudaMemcpyAsync(d_ple_tok, dst_base,
                              static_cast<size_t>(M) * static_cast<size_t>(total_ple) * sizeof(float),
                              cudaMemcpyHostToDevice, compute_stream));
  }

  void apply_lora_gpu(const std::vector<LoraGpuPair>& pairs,
                      const float* d_in, int ldin,
                      float* d_out, int ldout, int M) const {
    if (pairs.empty() || !d_lora_tmp) return;
    for (const auto& gp : pairs) {
      kern::gpu::launch_fp32_gemm_nt(compute_stream, d_in, ldin, gp.d_a, gp.in_dim,
                                     d_lora_tmp, gp.rank, M, gp.rank, gp.in_dim, 1.0f, /*accumulate=*/false);
      kern::gpu::launch_fp32_gemm_nt(compute_stream, d_lora_tmp, gp.rank, gp.d_b, gp.rank,
                                     d_out, ldout, M, gp.out_dim, gp.rank, gp.scale, /*accumulate=*/true);
    }
  }

  bool can_gpu_dequant_vtq_embd() const {
    return is_vtq_type(embd_type) && (spec.n_embd % 128 == 0) &&
           h_embd_raw_pin != nullptr && d_embd_raw_stage != nullptr;
  }

  void stage_embeddings_h2d_only(const int32_t* tokens, int M, bool& out_gpu_vtq_deq) {
    out_gpu_vtq_deq = can_gpu_dequant_vtq_embd();
    if (out_gpu_vtq_deq) {
      if (embd_raw_copy_pending) {
        AXD_CU_CK(cudaEventSynchronize(ev_embd_raw_copied));
        embd_raw_copy_pending = false;
      }
      for (int m = 0; m < M; ++m) {
        const int32_t tid = tokens[m];
        if (tid < 0 || tid >= spec.n_vocab) vx::fail("HybridDenseEngine: token_id {} out of range [0, {})", tid, spec.n_vocab);
        std::memcpy(h_embd_raw_pin + static_cast<size_t>(m) * embd_rb,
                    h_token_embd.data() + static_cast<size_t>(tid) * embd_rb,
                    embd_rb);
      }
      AXD_CU_CK(cudaMemcpyAsync(d_embd_raw_stage, h_embd_raw_pin,
                                static_cast<size_t>(M) * embd_rb,
                                cudaMemcpyHostToDevice, compute_stream));
      stage_ple_tokens_h2d(tokens, M);
      AXD_CU_CK(cudaEventRecord(ev_embd_raw_copied, compute_stream));
      embd_raw_copy_pending = true;
      return;
    }
    const bool use_pinned_stage = (M <= kMaxSpecWindow && h_embd_stage_pin != nullptr);
    if (use_pinned_stage && embd_raw_copy_pending) {
      AXD_CU_CK(cudaEventSynchronize(ev_embd_raw_copied));
      embd_raw_copy_pending = false;
    }
    float* dst_base = use_pinned_stage ? h_embd_stage_pin : h_embd_stage.data();
    for (int m = 0; m < M; ++m) {
      const int32_t tid = tokens[m];
      if (tid < 0 || tid >= spec.n_vocab) vx::fail("HybridDenseEngine: token_id {} out of range [0, {})", tid, spec.n_vocab);
      float* dst = dst_base + static_cast<size_t>(m) * spec.n_embd;
      vx::quant::dequant_row(embd_type, h_token_embd.data() + static_cast<size_t>(tid) * embd_rb, spec.n_embd, dst);
      if (spec.embd_scale != 1.0f) {
        for (int i = 0; i < spec.n_embd; ++i) dst[i] *= spec.embd_scale;
      }
    }
    AXD_CU_CK(cudaMemcpyAsync(d_x, dst_base,
                              static_cast<size_t>(M) * spec.n_embd * sizeof(float),
                              cudaMemcpyHostToDevice, compute_stream));
    stage_ple_tokens_h2d(tokens, M);
    if (use_pinned_stage) {
      AXD_CU_CK(cudaEventRecord(ev_embd_raw_copied, compute_stream));
      embd_raw_copy_pending = true;
    }
  }

  void run_embedding_gpu_ops(int M, bool gpu_vtq_deq) {
    if (gpu_vtq_deq) {
      (void)kern::vtq_gpu::launch_dequant_vtq_rows_f32(
          compute_stream, embd_type, d_embd_raw_stage, M, spec.n_embd, spec.embd_scale, d_x);
    }
    if (spec.has_embed_norm) {
      // MuseGlimmerTextNormedEmbedding: weightless RMSNorm on input embeddings (`eps = rms_eps`).
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream>>>(
          d_x, spec.n_embd, nullptr, spec.n_embd, spec.rms_eps, /*add_unit_offset=*/false,
          d_x, spec.n_embd);
    }
  }

  bool need_wmma_f16_rot(int /*M*/) const {
    return use_wmma_fp16;
  }

  bool skip_int8_xq_for_sp() const {
    return use_wmma_fp16 && !cfg.exact_fp32_fitq && !any_non_sp_gpu_slice;
  }

  void quant_fitq_act(const float* d_in, int ld, int M, int K, bool force_need_xq = false, bool vtq_r64 = false) {
    const bool f16_rot = need_wmma_f16_rot(M);
    const bool skip_i8_act = (!force_need_xq && skip_int8_xq_for_sp()) ||
                             (!vtq_r64 && f16_rot && (M >= 64) && ((spec.n_embd & 15) == 0) &&
                              ((max_q_dim & 15) == 0) && ((max_kv_dim & 15) == 0) &&
                              ((max_n_ff & 15) == 0) && ((spec.n_vocab & 15) == 0));
    kern::gpu::launch_quantize_fitq_act(compute_stream, d_in, ld, M, K,
                                        skip_i8_act ? nullptr : d_xq,
                                        cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                                        cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                                        f16_rot ? d_x_rot_f16 : nullptr,
                                        vtq_r64);
  }

  void resolve_unpack_scratch(bool in_ffn_phase, void*& scratch_ptr, size_t& scratch_b) const {
    scratch_ptr = nullptr;
    scratch_b = 0;
    if (!cfg.exact_fp32_fitq && cfg.allow_imma) {
      if (d_w_full_f16 != nullptr && w_full_f16_bytes > 0) {
        scratch_ptr = d_w_full_f16;
        scratch_b = w_full_f16_bytes;
      } else {
        scratch_ptr = in_ffn_phase ? static_cast<void*>(d_q) : static_cast<void*>(d_gate_buf);
        scratch_b = in_ffn_phase ? q_attn_slab_bytes : gate_up_slab_bytes;
      }
    }
  }

  void linear_gpu_segs(uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                       const float* d_in, int ld, int M, const kern::gpu::OutSeg4& out_segs,
                       bool accumulate, bool in_ffn_phase, bool fitq_sp) {
    void* scratch_ptr = nullptr;
    size_t scratch_b = 0;
    resolve_unpack_scratch(in_ffn_phase, scratch_ptr, scratch_b);
    kern::gpu::launch_dense_linear_segs_cuda(
        compute_stream, type, d_w, rb, N, K,
        d_in, ld, d_xq, d_x_rot, d_x_sum, M, out_segs,
        accumulate, cfg.exact_fp32_fitq, cfg.allow_imma,
        need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
        cfg.force_wmma_fp16, scratch_ptr, scratch_b, fitq_sp);
  }

  void linear_gpu(uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                  const float* d_in, int ld, int M, float* d_out, int ldy, bool accumulate,
                  bool in_ffn_phase = false, bool fitq_sp = false) {
    linear_gpu_segs(type, d_w, rb, N, K, d_in, ld, M, kern::gpu::OutSeg4::single(d_out, N, ldy),
                    accumulate, in_ffn_phase, fitq_sp);
  }

  void maybe_prefetch_vtq_strip0(uint32_t type, const uint8_t* d_w, int N_total, int K,
                                 int first_seg_rows, bool is_qp, bool is_prefill_chunk, int M) {
    if (!is_prefill_chunk || M < 32 || !is_vtq_type(type) || !use_wmma_fp16 || cfg.exact_fp32_fitq || !cfg.allow_imma) return;
    if (d_w_full_f16 == nullptr || w_full_f16_bytes == 0) return;
    kern::gpu::prefetch_vtq_strip0_cuda(compute_stream, type, d_w, N_total, K, first_seg_rows,
                                        d_w_full_f16, w_full_f16_bytes, is_qp);
  }

  void run_gpu_ffn_vram_slice(const LayerRuntime& rt, int M, bool pre_rotated, bool is_prefill_chunk = false,
                              float* d_down_out_override = nullptr, bool down_accumulate = false) {
    const bool is_fq = is_trellis128_type(rt.ffn_type);
    const bool is_vtq = is_vtq_type(rt.ffn_type);
    if (is_fq && !pre_rotated) {
      quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/false, is_vtq);
    }
    kern::gpu::OutSeg4 gu_segs;
    gu_segs.y[0] = d_gate_buf;
    gu_segs.end_row[0] = rt.n_vram;
    gu_segs.ldy[0] = rt.n_vram;
    gu_segs.y[1] = d_up_buf;
    gu_segs.end_row[1] = 2 * rt.n_vram;
    gu_segs.ldy[1] = rt.n_vram;
    gu_segs.nseg = 2;
    linear_gpu_segs(rt.ffn_type, rt.d_gate_up_vram, rt.rb_gu, 2 * rt.n_vram, spec.n_embd,
                    d_x_norm, spec.n_embd, M, gu_segs, false, true, rt.gu_vram_is_sp);
    if (rt.n_dma == 0 && rt.n_cpu == 0) {
      apply_lora_gpu(rt.lora_ffn_gate, d_x_norm, spec.n_embd, d_gate_buf, rt.n_vram, M);
      apply_lora_gpu(rt.lora_ffn_up, d_x_norm, spec.n_embd, d_up_buf, rt.n_vram, M);
    }

    // Overlap Down strip-0 unpack on unpack_stream behind SwiGLU+Rot on compute_stream!
    maybe_prefetch_vtq_strip0(rt.ffn_type, rt.d_down_vram, spec.n_embd, rt.n_vram,
                              spec.n_embd, rt.down_vram_is_sp, is_prefill_chunk, M);

    const bool need_h_for_lora = (rt.n_dma == 0 && rt.n_cpu == 0 && !rt.lora_ffn_down.empty());
    if (is_fq && (rt.n_vram % 128 == 0) && !need_h_for_lora) {
      const bool need_xq = !skip_int8_xq_for_sp();
      kern::gpu::launch_glu_and_fitq_act(
          compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU,
          nullptr, need_xq ? d_xq : nullptr,
          cfg.exact_fp32_fitq ? d_x_rot : nullptr,
          cfg.exact_fp32_fitq ? d_x_sum : nullptr,
          need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
          is_vtq);
    } else {
      const int tot = M * rt.n_vram;
      kern::gpu::k_glu_activate<<<(tot + 255) / 256, 256, 0, compute_stream>>>(
          d_gate_buf, d_up_buf, tot, spec.act == model::ActKind::GeGLU, d_h_buf);
      if (is_fq) quant_fitq_act(d_h_buf, rt.n_vram, M, rt.n_vram, /*force_need_xq=*/false, is_vtq);
    }
    float* down_dst = d_down_out_override ? d_down_out_override : d_ffn_accum;
    linear_gpu(rt.ffn_type, rt.d_down_vram, rt.rb_down_vram, spec.n_embd, rt.n_vram,
               d_h_buf, rt.n_vram, M, down_dst,
               spec.n_embd, down_accumulate, true, rt.down_vram_is_sp);
    if (need_h_for_lora) {
      apply_lora_gpu(rt.lora_ffn_down, d_h_buf, rt.n_vram, down_dst, spec.n_embd, M);
    }
  }

  void run_gpu_ffn_slice(uint32_t type, const uint8_t* d_gate, const uint8_t* d_up, const uint8_t* d_down,
                         size_t rb_gu, size_t rb_down, int n_slice, int M, bool accumulate,
                         bool gate_is_sp = false) {
    const bool is_fq = is_trellis128_type(type);
    const bool is_vtq = is_vtq_type(type);
    if (is_fq && (spec.n_embd % 128 == 0)) {
      quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/true, is_vtq);
    }
    linear_gpu(type, d_gate, rb_gu, n_slice, spec.n_embd, d_x_norm, spec.n_embd, M, d_gate_buf, n_slice, false, true, gate_is_sp);
    linear_gpu(type, d_up, rb_gu, n_slice, spec.n_embd, d_x_norm, spec.n_embd, M, d_up_buf, n_slice, false, true, false);

    const int tot = M * n_slice;
    kern::gpu::k_glu_activate<<<(tot + 255) / 256, 256, 0, compute_stream>>>(
        d_gate_buf, d_up_buf, tot, spec.act == model::ActKind::GeGLU, d_h_buf);

    if (is_fq && (n_slice % 128 == 0)) {
      quant_fitq_act(d_h_buf, n_slice, M, n_slice, /*force_need_xq=*/true, is_vtq);
    }
    linear_gpu(type, d_down, rb_down, spec.n_embd, n_slice, d_h_buf, n_slice, M, d_ffn_accum, spec.n_embd, accumulate, true, false);
  }

  void stage_cpu_stripes_for_prefill(const LayerRuntime& rt, int pp) {
    uint8_t* dst = h_pf_cpu_stage[pp];
    for (const auto& cs : rt.cpu_stripes) {
      const int p1_len = cs.p1_r1 - cs.p1_r0;
      const int p2_len = cs.p2_r1 - cs.p2_r0;
      if (!rt.cpu_gate_in_vram && cs.gate && p1_len > 0) {
        std::memcpy(dst + rt.pf_cpu_gate_off + static_cast<size_t>(cs.p1_r0) * rt.rb_gu,
                    cs.gate, static_cast<size_t>(p1_len) * rt.rb_gu);
      }
      if (cs.up && p1_len > 0) {
        std::memcpy(dst + rt.pf_cpu_up_off + static_cast<size_t>(cs.p1_r0) * rt.rb_gu,
                    cs.up, static_cast<size_t>(p1_len) * rt.rb_gu);
      }
      if (cs.down && p2_len > 0) {
        std::memcpy(dst + rt.pf_cpu_down_off + static_cast<size_t>(cs.p2_r0) * rt.rb_down_cpu,
                    cs.down, static_cast<size_t>(p2_len) * rt.rb_down_cpu);
      }
    }
  }

  void check_kv_capacity(int needed_end_seq, const char* caller) const {
    if (needed_end_seq < 0) {
      vx::fail("HybridDenseEngine::{}: invalid target seq_len {}", caller, needed_end_seq);
    }
    if (needed_end_seq > cfg.max_context) {
      vx::fail("HybridDenseEngine::{}: context overflow (need {} > max_context={}; increase --ctx)",
               caller, needed_end_seq, cfg.max_context);
    }
  }

  void validate_slot_id(int slot_id, const char* caller) const {
    if (slot_id < 0 || slot_id >= num_slots) {
      vx::fail("HybridDenseEngine::{}: slot_id {} out of [0, {})", caller, slot_id, num_slots);
    }
  }

  // Core 3-Way + GeGLU-Sparse Overlapped Forward Window (`M` tokens), with automatic Full-VRAM CUDA Graph capture!
  void forward_body(const int32_t* tokens, int M, int prefix_before,
                    const int32_t* h_positions,
                    bool use_tree_swa_slots,
                    const int32_t* h_slots_glob,
                    const uint32_t* h_tree_mask,
                    bool is_prefill_chunk,
                    bool last_token_logits_only,
                    bool need_host_logits = true,
                    bool want_top20 = false,
                    bool skip_lm_head = false,
                    std::span<const MultimodalEmbedSpan> chunk_mm_spans = {},
                    const int32_t* h_batch_slot_ids = nullptr,
                    int kv_slot_id = 0,
                    bool force_capture_taps = false) {
    bool gpu_vtq_deq = false;
    stage_embeddings_h2d_only(tokens, M, gpu_vtq_deq);
    sync_page_tables_h2d();

    const bool is_batch_decode = (h_batch_slot_ids != nullptr);
    const bool allow_taps = (force_capture_taps || (!is_batch_decode && kv_slot_id == 0)) &&
                            (d_tap_bf16 != nullptr) && (!tap_layer_ids.empty());
    const bool full_vram_decode = (!is_prefill_chunk) && (!any_non_sp_gpu_slice) &&
                                  chunk_mm_spans.empty() && (kv_slot_id == 0) &&
                                  (M >= 1 && M <= kMaxSpecWindow) &&
                                  (h_step_meta_pin != nullptr && d_step_meta != nullptr);

    const int32_t* eff_d_positions = d_positions;
    const int32_t* eff_d_slots_glob = h_slots_glob ? d_slots_glob : nullptr;
    const uint32_t* eff_d_tree_mask = h_tree_mask ? d_tree_mask : nullptr;
    const int32_t* eff_d_batch_slots = is_batch_decode ? d_batch_slot_ids : nullptr;
    const int32_t* eff_d_prefix_ptr = nullptr;

    if (full_vram_decode) {
      h_step_meta_pin->prefix_before = prefix_before;
      std::memcpy(h_step_meta_pin->positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t));
      if (h_slots_glob) std::memcpy(h_step_meta_pin->slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t));
      if (h_tree_mask) std::memcpy(h_step_meta_pin->tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t));
      if (is_batch_decode) std::memcpy(h_step_meta_pin->batch_slot_ids, h_batch_slot_ids, static_cast<size_t>(M) * sizeof(int32_t));
      AXD_CU_CK(cudaMemcpyAsync(d_step_meta, h_step_meta_pin, sizeof(DecodeStepMeta),
                                cudaMemcpyHostToDevice, compute_stream));
      eff_d_positions = d_step_meta->positions;
      eff_d_slots_glob = h_slots_glob ? d_step_meta->slots_glob : nullptr;
      eff_d_tree_mask = h_tree_mask ? d_step_meta->tree_mask : nullptr;
      eff_d_batch_slots = is_batch_decode ? d_step_meta->batch_slot_ids : nullptr;
      eff_d_prefix_ptr = &d_step_meta->prefix_before;
    } else {
      AXD_CU_CK(cudaMemcpyAsync(d_positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream));
      if (h_slots_glob) {
        AXD_CU_CK(cudaMemcpyAsync(d_slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      if (h_tree_mask) {
        AXD_CU_CK(cudaMemcpyAsync(d_tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
      if (is_batch_decode) {
        AXD_CU_CK(cudaMemcpyAsync(d_batch_slot_ids, h_batch_slot_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, compute_stream));
      }
    }

    auto emit_gpu_forward = [&]() {
      const bool prof_now = (pf_prof_enabled && is_prefill_chunk) || (dec_prof_enabled && !is_prefill_chunk);
      auto pt0 = [&]() {
        if (prof_now) AXD_CU_CK(cudaEventRecord(pf_ev0, compute_stream));
      };
      auto pt1 = [&](int bucket) {
        if (prof_now) {
          AXD_CU_CK(cudaEventRecord(pf_ev1, compute_stream));
          AXD_CU_CK(cudaEventSynchronize(pf_ev1));
          float dt = 0.0f;
          (void)cudaEventElapsedTime(&dt, pf_ev0, pf_ev1);
          if (is_prefill_chunk) pf_prof_ms[bucket] += static_cast<double>(dt);
          else dec_prof_ms[bucket] += static_cast<double>(dt);
        }
      };

      pt0();
      run_embedding_gpu_ops(M, gpu_vtq_deq);
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr &&
            sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          AXD_CU_CK(cudaMemcpyAsync(
              d_x + static_cast<size_t>(sp.token_offset) * spec.n_embd,
              sp.embeds_f32,
              static_cast<size_t>(sp.num_tokens) * spec.n_embd * sizeof(float),
              cudaMemcpyHostToDevice, compute_stream));
        }
      }
      if (has_ple) {
        const int total_ple = spec.n_layer * spec.ple_dim;
        const float proj_inv_sc = 1.0f / std::sqrt(static_cast<float>(spec.n_embd));
        kern::gpu::launch_fp32_gemm_nt(compute_stream, d_x, spec.n_embd, d_ple_model_proj, spec.n_embd,
                                       d_ple_all, total_ple, M, total_ple, spec.n_embd, proj_inv_sc, /*accumulate=*/false);
        const int total_slices = M * spec.n_layer;
        kern::gpu::k_ple_proj_norm_combine<<<(total_slices + 7) / 8, 256, 0, compute_stream>>>(
            d_ple_all, d_ple_tok, d_ple_proj_norm, d_ple_all, total_slices, spec.ple_dim,
            spec.rms_eps, spec.norm_add_unit_offset);
      }
      pt1(0);  // Embed + RMSNorm + Multimodal scatter + PLE precompute

      auto enqueue_h2d_prefetch = [&](int l) {
        if (l < 0 || l >= spec.n_layer) return;
        const auto& rt = layers[l];
        const int pp = l & 1;
        if (rt.n_dma > 0) {
          if (dma_slot_busy[pp]) AXD_CU_CK(cudaStreamWaitEvent(dma_stream, ev_dma_consumed[pp], 0));
          AXD_CU_CK(cudaMemcpyAsync(d_dma_pingpong[pp], rt.h_dma_slab, rt.dma_total_bytes,
                                    cudaMemcpyHostToDevice, dma_stream));
          AXD_CU_CK(cudaEventRecord(ev_dma_ready[pp], dma_stream));
        }
        if (is_prefill_chunk && rt.n_cpu > 0 && rt.h_pf_fitq_slab) {
          if (pf_cpu_slot_busy[pp]) {
            if (rt.h_pf_registered) {
              AXD_CU_CK(cudaStreamWaitEvent(dma_stream, ev_pf_cpu_consumed[pp], 0));
            } else {
              host_spin_wait_event(ev_pf_cpu_consumed[pp]);
            }
          }
          if (rt.h_pf_registered) {
            AXD_CU_CK(cudaMemcpyAsync(d_pf_cpu_pingpong[pp], rt.h_pf_fitq_slab, rt.pf_cpu_total_bytes,
                                      cudaMemcpyHostToDevice, dma_stream));
          } else {
            std::memcpy(h_pf_cpu_stage[pp], rt.h_pf_fitq_slab, rt.pf_cpu_total_bytes);
            AXD_CU_CK(cudaMemcpyAsync(d_pf_cpu_pingpong[pp], h_pf_cpu_stage[pp], rt.pf_cpu_total_bytes,
                                      cudaMemcpyHostToDevice, dma_stream));
          }
          AXD_CU_CK(cudaEventRecord(ev_pf_cpu_ready[pp], dma_stream));
        }
      };

      enqueue_h2d_prefetch(0);
      double step_cpu_ms = 0.0;
      double step_xw_ms = 0.0;
      bool next_attn_pre_rotated = false;
      bool final_pre_rotated = false;

      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        const auto& rt = layers[l];
        const int pp = l & 1;

        enqueue_h2d_prefetch(l + 1);

        // ---- 1. Attention Sub-Layer ----
        // Contiguous packed QKV+Gate single cuBLAS GEMM during prefill (avoids 4 separate calls incl. tiny N=256 K/V!).
        const bool layer_attn_lora = rt.has_attn_lora();
        const bool layer_ffn_lora = rt.has_ffn_lora();
        const bool layer_has_ple = has_ple && rt.d_ple_inp_gate != nullptr && rt.d_ple_proj != nullptr;
        const bool packed_qkvg = is_prefill_chunk && (M >= 32) && (d_w_full_f16 != nullptr) &&
                                 (d_gate_buf != nullptr) && (rt.qkvg_rows <= 2 * max_n_ff) &&
                                 !layer_attn_lora &&
                                 (!ls.has_attn_gate || (is_trellis128_type(rt.attn_type) && (ls.q_dim() % 128 == 0)));
        if (l == 0) {
          maybe_prefetch_vtq_strip0(rt.attn_type, rt.d_qkvg, rt.qkvg_rows, spec.n_embd,
                                    packed_qkvg ? rt.qkvg_rows : ls.q_dim(),
                                    rt.qkvg_is_sp, is_prefill_chunk, M);
        }
        const bool attn_fq = is_trellis128_type(rt.attn_type);
        const bool attn_vtq = is_vtq_type(rt.attn_type);
        if (!next_attn_pre_rotated) {
          pt0();
          if (attn_fq && (spec.n_embd % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_rmsnorm_and_fitq_act(
                compute_stream, d_x, spec.n_embd, rt.d_attn_norm, spec.n_embd, M,
                spec.rms_eps, spec.norm_add_unit_offset,
                layer_attn_lora ? d_x_norm : nullptr, spec.n_embd, nullptr, 0,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                attn_vtq);
          } else {
            kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, rt.d_attn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                d_x_norm, spec.n_embd);
            if (attn_fq) quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/false, attn_vtq);
          }
          pt1(1);  // AttnNorm+Rot
        }
        next_attn_pre_rotated = false;

        pt0();
        if (packed_qkvg) {
          linear_gpu(rt.attn_type, rt.d_qkvg, rt.rb_qkv_in, rt.qkvg_rows, spec.n_embd,
                     d_x_norm, spec.n_embd, M, d_gate_buf, rt.qkvg_rows, false, false, rt.qkvg_is_sp);
        } else {
          kern::gpu::OutSeg4 qkvg_segs;
          int cur_end = 0;
          int si = 0;
          qkvg_segs.y[si] = d_q;
          cur_end += ls.q_dim();
          qkvg_segs.end_row[si] = cur_end;
          qkvg_segs.ldy[si] = ls.q_dim();
          ++si;

          qkvg_segs.y[si] = d_k_raw;
          cur_end += ls.kv_dim();
          qkvg_segs.end_row[si] = cur_end;
          qkvg_segs.ldy[si] = ls.kv_dim();
          ++si;

          if (!ls.k_eq_v) {
            qkvg_segs.y[si] = d_v_raw;
            cur_end += ls.kv_dim();
            qkvg_segs.end_row[si] = cur_end;
            qkvg_segs.ldy[si] = ls.kv_dim();
            ++si;
          }
          if (ls.has_attn_gate) {
            qkvg_segs.y[si] = d_attn_gate;
            cur_end += ls.q_dim();
            qkvg_segs.end_row[si] = cur_end;
            qkvg_segs.ldy[si] = ls.q_dim();
            ++si;
          }
          qkvg_segs.nseg = si;
          linear_gpu_segs(rt.attn_type, rt.d_qkvg, rt.rb_qkv_in, rt.qkvg_rows, spec.n_embd,
                          d_x_norm, spec.n_embd, M, qkvg_segs, false, false, rt.qkvg_is_sp);
          if (layer_attn_lora) {
            apply_lora_gpu(rt.lora_wq, d_x_norm, spec.n_embd, d_q, ls.q_dim(), M);
            apply_lora_gpu(rt.lora_wk, d_x_norm, spec.n_embd, d_k_raw, ls.kv_dim(), M);
            if (!ls.k_eq_v) apply_lora_gpu(rt.lora_wv, d_x_norm, spec.n_embd, d_v_raw, ls.kv_dim(), M);
            if (ls.has_attn_gate) apply_lora_gpu(rt.lora_wgate, d_x_norm, spec.n_embd, d_attn_gate, ls.q_dim(), M);
          }
        }
        pt1(2);  // QKV+Gate Linear

        // Prefetch Wo on unpack_stream behind QKVPrep + FlashAttn + AttnGate+Rot (0.0 ms exposed Wo unpack!).
        maybe_prefetch_vtq_strip0(rt.attn_type, rt.d_wo, spec.n_embd, ls.q_dim(),
                                  spec.n_embd, rt.wo_is_sp, is_prefill_chunk, M);

        const float* q_prep_in = packed_qkvg ? d_gate_buf : nullptr;
        const float* k_prep_in = packed_qkvg ? (d_gate_buf + ls.q_dim()) : d_k_raw;
        const float* v_prep_in = ls.k_eq_v ? nullptr : (packed_qkvg ? (d_gate_buf + ls.q_dim() + ls.kv_dim()) : d_v_raw);
        const int ld_qkv_in = packed_qkvg ? rt.qkvg_rows : 0;

        const int32_t* d_layer_slots =
            is_batch_decode ? nullptr
                            : (ls.is_sliding ? (use_tree_swa_slots ? rt.d_tree_slots_swa : nullptr) : eff_d_slots_glob);
        const int ring_or_cap = ls.is_sliding ? rt.swa_ring_cap : rt.kv_cap_tokens;
        const bool use_paged_layer = !ls.is_sliding;
        const int32_t* layer_pt = use_paged_layer ? d_page_tables : nullptr;
        const int layer_pt_stride = use_paged_layer ? page_table_stride : 0;
        const int layer_kv_slot_id = use_paged_layer ? kv_slot_id : 0;
        const int layer_slot_stride = (ls.is_sliding && is_batch_decode) ? rt.kv_cap_tokens : 0;
        const size_t slot_tok_off = (ls.is_sliding && !is_batch_decode && kv_slot_id > 0)
                                        ? (static_cast<size_t>(kv_slot_id) * static_cast<size_t>(rt.kv_cap_tokens))
                                        : 0ull;
        const size_t kv_row_b = kv_format_row_bytes(ls.kv_dim(), kv_fmt);
        void* layer_k_cache = (slot_tok_off == 0ull)
                                  ? rt.d_k_cache
                                  : static_cast<void*>(static_cast<uint8_t*>(rt.d_k_cache) + slot_tok_off * kv_row_b);
        void* layer_v_cache = (slot_tok_off == 0ull)
                                  ? rt.d_v_cache
                                  : static_cast<void*>(static_cast<uint8_t*>(rt.d_v_cache) + slot_tok_off * kv_row_b);
        __half* layer_k_scale = (rt.d_k_scale && slot_tok_off > 0ull)
                                    ? (rt.d_k_scale + slot_tok_off * static_cast<size_t>(ls.n_head_kv))
                                    : rt.d_k_scale;
        __half* layer_v_scale = (rt.d_v_scale && slot_tok_off > 0ull)
                                    ? (rt.d_v_scale + slot_tok_off * static_cast<size_t>(ls.n_head_kv))
                                    : rt.d_v_scale;
        const int prep_items = M * (ls.n_head + ls.n_head_kv);
        const int prep_grid = std::min(1024, (prep_items + 7) / 8);

        const bool need_attn_out_for_lora = !rt.lora_wo.empty();
        const bool can_fuse_attn_vtq =
            (!ls.has_attn_gate) && attn_vtq && rt.wo_is_sp &&
            (!need_attn_out_for_lora) && (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
            need_wmma_f16_rot(M) && (d_x_rot_f16 != nullptr) &&
            (ls.head_dim == 128 || ls.head_dim == 256 || ls.head_dim == 512);
        __half* attn_vtq_rot_dst = can_fuse_attn_vtq ? d_x_rot_f16 : nullptr;
        bool attn_vtq_fused = false;

        auto dispatch_attn_kv = [&]<int KVF>() {
          pt0();
          kern::gpu::launch_qkv_prep_and_cache_write<KVF>(
              compute_stream, prep_grid,
              d_q, k_prep_in, v_prep_in,
              rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
              M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
              ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
              ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
              eff_d_positions, d_layer_slots, layer_k_cache, layer_v_cache, layer_k_scale, layer_v_scale,
              q_prep_in, ld_qkv_in, ld_qkv_in,
              ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
              eff_d_batch_slots, layer_slot_stride,
              layer_pt, layer_pt_stride, layer_kv_slot_id);
          pt1(3);  // QKVPrep+KVWrite

          pt0();
          if (is_batch_decode) {
            attn_vtq_fused = kern::gpu::launch_flash_batch_decode<KVF>(
                compute_stream, d_q, rt.d_k_cache, rt.d_v_cache,
                M, ls.n_head, ls.n_head_kv, ls.head_dim,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap, rt.kv_cap_tokens,
                eff_d_positions, eff_d_batch_slots, d_attn_out, rt.d_k_scale, rt.d_v_scale,
                layer_pt, layer_pt_stride, attn_vtq_rot_dst, /*write_attn_out=*/!can_fuse_attn_vtq);
          } else {
            attn_vtq_fused = kern::gpu::launch_flash_attention<KVF>(
                compute_stream, d_q, layer_k_cache, layer_v_cache,
                M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
                ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                eff_d_positions, d_layer_slots, eff_d_tree_mask,
                d_attn_out, layer_k_scale, layer_v_scale, eff_d_prefix_ptr,
                layer_pt, layer_pt_stride, layer_kv_slot_id,
                attn_vtq_rot_dst, /*write_attn_out=*/!can_fuse_attn_vtq);
          }
          pt1(ls.is_sliding ? 4 : 5);  // FlashAttn SWA(4) vs Global(5)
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
              packed_qkvg ? (d_gate_buf + ls.q_dim() + (ls.k_eq_v ? 1 : 2) * ls.kv_dim()) : d_attn_gate;
          const int gate_ld = packed_qkvg ? rt.qkvg_rows : 0;
          if (attn_fq && (ls.q_dim() % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_sigmoid_gate_and_fitq_act(
                compute_stream, d_attn_out, gate_src, M, ls.q_dim(), /*write_attn_out=*/need_attn_out_for_lora,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                attn_vtq, gate_ld);
          } else {
            const int gtot = M * ls.q_dim();
            kern::gpu::k_sigmoid_gate_mul_inplace<<<(gtot + 255) / 256, 256, 0, compute_stream>>>(
                d_attn_out, d_attn_gate, gtot);
            if (attn_fq) quant_fitq_act(d_attn_out, ls.q_dim(), M, ls.q_dim(), /*force_need_xq=*/false, attn_vtq);
          }
        } else if (attn_fq && !attn_vtq_fused) {
          quant_fitq_act(d_attn_out, ls.q_dim(), M, ls.q_dim(), /*force_need_xq=*/false, attn_vtq);
        }
        pt1(6);  // AttnGate+Rot

        // When `!has_post_attn_norm` (e.g. Muse-Glimmer), fuse residual add directly into `Wo_Lin` (`accumulate=true`)!
        const bool fuse_wo_res = !ls.has_post_attn_norm;
        float* wo_dst = fuse_wo_res ? d_x : d_proj_tmp;
        pt0();
        linear_gpu(rt.attn_type, rt.d_wo, rt.rb_wo_in, spec.n_embd, ls.q_dim(),
                   d_attn_out, ls.q_dim(), M, wo_dst, spec.n_embd,
                   fuse_wo_res, false, rt.wo_is_sp);
        if (need_attn_out_for_lora) {
          apply_lora_gpu(rt.lora_wo, d_attn_out, ls.q_dim(), wo_dst, spec.n_embd, M);
        }
        pt1(7);  // Wo Linear

        // Prefetch Gate+Up strip-0 on unpack_stream behind PostAttnNorm + FFNNorm+Rot!
        if (rt.n_vram > 0) {
          maybe_prefetch_vtq_strip0(rt.ffn_type, rt.d_gate_up_vram, 2 * rt.n_vram, spec.n_embd,
                                    rt.n_vram, rt.gu_vram_is_sp, is_prefill_chunk, M);
        }

        const float post_eps = spec.effective_post_rms_eps();
        const bool run_cpu_avx2 = (!is_prefill_chunk && rt.n_cpu > 0 && cpu_pool != nullptr);
        const bool ffn_fq = is_trellis128_type(rt.ffn_type);
        const bool ffn_vtq = is_vtq_type(rt.ffn_type);
        const bool has_extra_ffn_slices = (rt.n_dma > 0) || (is_prefill_chunk && rt.n_cpu > 0) || layer_ffn_lora;
        bool ffn_pre_rotated = false;

        // Fuse PostAttnNorm+Res + FFNNorm+Rot128 into 1 L1-hot kernel launch (eliminates 52 launches & 52 d_x reads!).
        if (!fuse_wo_res && ffn_fq && (spec.n_embd % 128 == 0) && !run_cpu_avx2) {
          pt0();
          const bool need_xq = !skip_int8_xq_for_sp() || has_extra_ffn_slices;
          kern::gpu::launch_postnorm_res_and_fitq_act(
              compute_stream, d_x, spec.n_embd, d_proj_tmp, spec.n_embd,
              rt.d_post_attn_norm, post_eps, /*d_layer_scalar=*/nullptr,
              rt.d_ffn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
              has_extra_ffn_slices ? d_x_norm : nullptr, spec.n_embd,
              need_xq ? d_xq : nullptr,
              cfg.exact_fp32_fitq ? d_x_rot : nullptr,
              cfg.exact_fp32_fitq ? d_x_sum : nullptr,
              need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
              ffn_vtq);
          ffn_pre_rotated = true;
          pt1(9);  // Fused PostAttnNorm+Res+FFNNorm+Rot
        } else {
          if (!fuse_wo_res) {
            pt0();
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, d_proj_tmp, spec.n_embd, nullptr, 0,
                rt.d_post_attn_norm,
                /*block_exit_scalar_ptr=*/nullptr,
                spec.n_embd, post_eps, spec.norm_add_unit_offset);
            pt1(8);  // PostNorm+Res
          }

          // ---- 2. FFN Sub-Layer ----
          pt0();
          if (ffn_fq && (spec.n_embd % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp() || has_extra_ffn_slices;
            kern::gpu::launch_rmsnorm_and_fitq_act(
                compute_stream, d_x, spec.n_embd, rt.d_ffn_norm, spec.n_embd, M,
                spec.rms_eps, spec.norm_add_unit_offset,
                has_extra_ffn_slices ? d_x_norm : nullptr, spec.n_embd,
                run_cpu_avx2 ? d_x_pin_mapped : nullptr, spec.n_embd,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                ffn_vtq);
            ffn_pre_rotated = true;
          } else {
            kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd, rt.d_ffn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                d_x_norm, spec.n_embd,
                run_cpu_avx2 ? d_x_pin_mapped : nullptr, spec.n_embd);
          }
          pt1(9);  // FFNNorm+Rot
        }

        if (run_cpu_avx2) {
          if (rt.cpu_gate_in_vram) {
            if (ffn_fq && !ffn_pre_rotated) {
              quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, /*force_need_xq=*/false, ffn_vtq);
              ffn_pre_rotated = true;
            }
            linear_gpu(rt.ffn_type, rt.d_gate_cpu_router, rt.rb_gu,
                       rt.n_cpu, spec.n_embd, d_x_norm, spec.n_embd,
                       M, d_gate_router_act, rt.n_cpu, false, false, rt.router_is_sp);
            const int gtot = M * rt.n_cpu;
            kern::gpu::k_gate_only_activate<<<(gtot + 255) / 256, 256, 0, compute_stream>>>(
                d_gate_router_act, gtot, spec.act == model::ActKind::GeGLU, d_gate_act_mapped);
          }
          AXD_CU_CK(cudaEventRecord(ev_x_ready, compute_stream));
        }

        bool gpu_accum_initialized = false;
        const bool fuse_down_res = (rt.n_vram > 0) && (rt.n_dma == 0) && (!run_cpu_avx2) &&
                                   (!(is_prefill_chunk && rt.n_cpu > 0)) &&
                                   (!ls.has_post_ffn_norm) && (rt.d_layer_scalar == nullptr) &&
                                   (!layer_has_ple);
        if (rt.n_vram > 0) {
          if (prof_now) {
            const bool is_fq = is_trellis128_type(rt.ffn_type);
            const bool is_vtq = is_vtq_type(rt.ffn_type);
            if (is_fq && !ffn_pre_rotated) {
              quant_fitq_act(d_x_norm, spec.n_embd, M, spec.n_embd, false, is_vtq);
            }
            pt0();
            kern::gpu::OutSeg4 gu_segs;
            gu_segs.y[0] = d_gate_buf; gu_segs.end_row[0] = rt.n_vram; gu_segs.ldy[0] = rt.n_vram;
            gu_segs.y[1] = d_up_buf;   gu_segs.end_row[1] = 2 * rt.n_vram; gu_segs.ldy[1] = rt.n_vram;
            gu_segs.nseg = 2;
            linear_gpu_segs(rt.ffn_type, rt.d_gate_up_vram, rt.rb_gu, 2 * rt.n_vram, spec.n_embd,
                            d_x_norm, spec.n_embd, M, gu_segs, false, true, rt.gu_vram_is_sp);
            if (rt.n_dma == 0 && rt.n_cpu == 0) {
              apply_lora_gpu(rt.lora_ffn_gate, d_x_norm, spec.n_embd, d_gate_buf, rt.n_vram, M);
              apply_lora_gpu(rt.lora_ffn_up, d_x_norm, spec.n_embd, d_up_buf, rt.n_vram, M);
            }
            pt1(10);  // Gate+Up Linear
            maybe_prefetch_vtq_strip0(rt.ffn_type, rt.d_down_vram, spec.n_embd, rt.n_vram,
                                      spec.n_embd, rt.down_vram_is_sp, is_prefill_chunk, M);
            pt0();
            const bool need_h_for_lora = (rt.n_dma == 0 && rt.n_cpu == 0 && !rt.lora_ffn_down.empty());
            if (is_fq && (rt.n_vram % 128 == 0) && !need_h_for_lora) {
              const bool need_xq = !skip_int8_xq_for_sp();
              kern::gpu::launch_glu_and_fitq_act(
                  compute_stream, d_gate_buf, d_up_buf, M, rt.n_vram, spec.act == model::ActKind::GeGLU,
                  nullptr, need_xq ? d_xq : nullptr,
                  cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                  cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                  need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                  is_vtq);
            } else {
              const int tot = M * rt.n_vram;
              kern::gpu::k_glu_activate<<<(tot + 255) / 256, 256, 0, compute_stream>>>(
                  d_gate_buf, d_up_buf, tot, spec.act == model::ActKind::GeGLU, d_h_buf);
              if (is_fq) quant_fitq_act(d_h_buf, rt.n_vram, M, rt.n_vram, false, is_vtq);
            }
            pt1(11);  // SwiGLU+Rot
            pt0();
            float* down_dst = fuse_down_res ? d_x : d_ffn_accum;
            linear_gpu(rt.ffn_type, rt.d_down_vram, rt.rb_down_vram, spec.n_embd, rt.n_vram,
                       d_h_buf, rt.n_vram, M, down_dst, spec.n_embd,
                       fuse_down_res, true, rt.down_vram_is_sp);
            if (need_h_for_lora) {
              apply_lora_gpu(rt.lora_ffn_down, d_h_buf, rt.n_vram, down_dst, spec.n_embd, M);
            }
            pt1(12);  // Down Linear
          } else {
            run_gpu_ffn_vram_slice(rt, M, ffn_pre_rotated, is_prefill_chunk,
                                   fuse_down_res ? d_x : nullptr, fuse_down_res);
          }
          gpu_accum_initialized = true;
        }

        if (rt.n_dma > 0) {
          AXD_CU_CK(cudaStreamWaitEvent(compute_stream, ev_dma_ready[pp], 0));
          uint8_t* base = d_dma_pingpong[pp];
          run_gpu_ffn_slice(rt.ffn_type, base + rt.dma_gate_off, base + rt.dma_up_off, base + rt.dma_down_off,
                            rt.rb_gu, rt.rb_down_dma, rt.n_dma, M, gpu_accum_initialized, false);
          AXD_CU_CK(cudaEventRecord(ev_dma_consumed[pp], compute_stream));
          dma_slot_busy[pp] = true;
          gpu_accum_initialized = true;
        }

        if (is_prefill_chunk && rt.n_cpu > 0) {
          AXD_CU_CK(cudaStreamWaitEvent(compute_stream, ev_pf_cpu_ready[pp], 0));
          uint8_t* base = d_pf_cpu_pingpong[pp];
          const uint8_t* pf_gate = rt.cpu_gate_in_vram ? rt.d_gate_cpu_router : (base + rt.pf_cpu_gate_off);
          run_gpu_ffn_slice(rt.ffn_type, pf_gate, base + rt.pf_cpu_up_off, base + rt.pf_cpu_down_off,
                            rt.rb_gu, rt.rb_down_cpu, rt.n_cpu, M, gpu_accum_initialized,
                            rt.cpu_gate_in_vram ? rt.router_is_sp : false);
          AXD_CU_CK(cudaEventRecord(ev_pf_cpu_consumed[pp], compute_stream));
          pf_cpu_slot_busy[pp] = true;
          gpu_accum_initialized = true;
        }

        if (!gpu_accum_initialized) {
          AXD_CU_CK(cudaMemsetAsync(d_ffn_accum, 0, static_cast<size_t>(M) * spec.n_embd * sizeof(float), compute_stream));
        }

        if (run_cpu_avx2 || (plan.hw.is_wddm && any_non_sp_gpu_slice && (l & 3) == 0)) {
          (void)cudaStreamQuery(dma_stream);
          (void)cudaStreamQuery(compute_stream);
        }

        if (run_cpu_avx2) {
          const auto tx0 = std::chrono::steady_clock::now();
          host_spin_wait_event(ev_x_ready);
          const auto tx1 = std::chrono::steady_clock::now();
          kern::cpu::CpuFfnSlice csl;
          csl.type = rt.ffn_type;
          csl.n_embd = spec.n_embd;
          csl.n_cpu = rt.n_cpu;
          csl.rb_gu = rt.rb_gu;
          csl.rb_down = rt.rb_down_cpu;
          csl.stripes = rt.cpu_stripes.data();
          csl.num_stripes = static_cast<int>(rt.cpu_stripes.size());
          if (rt.cpu_gate_in_vram) {
            csl.gate_act_in = h_gate_act_pin;
            csl.skip_ratio = static_cast<float>(plan.opts.cpu_geglu_skip_ratio);
          }
          cpu_pool->launch_async(spec.act, csl, h_x_pin, spec.n_embd, M, h_y_cpu_mapped, spec.n_embd);
          cpu_pool->wait();
          const auto tx2 = std::chrono::steady_clock::now();
          step_xw_ms += std::chrono::duration<double, std::milli>(tx1 - tx0).count();
          step_cpu_ms += std::chrono::duration<double, std::milli>(tx2 - tx1).count();
        }

        // Prefetch next layer's QKV+Gate on unpack_stream behind PostFFNNorm + next AttnNorm+Rot!
        if (l + 1 < spec.n_layer) {
          const auto& nxt = layers[l + 1];
          const auto& nls = spec.layers[l + 1];
          const bool nxt_packed = is_prefill_chunk && (M >= 32) && (d_w_full_f16 != nullptr) &&
                                  (d_gate_buf != nullptr) && (nxt.qkvg_rows <= 2 * max_n_ff) &&
                                  !nxt.has_attn_lora() &&
                                  (!nls.has_attn_gate || (is_trellis128_type(nxt.attn_type) && (nls.q_dim() % 128 == 0)));
          maybe_prefetch_vtq_strip0(nxt.attn_type, nxt.d_qkvg, nxt.qkvg_rows, spec.n_embd,
                                    nxt_packed ? nxt.qkvg_rows : nls.q_dim(),
                                    nxt.qkvg_is_sp, is_prefill_chunk, M);
        }

        if (!fuse_down_res) {
          const bool nxt_has_attn_lora = (l + 1 < spec.n_layer) && layers[l + 1].has_attn_lora();
          const bool can_fuse_next_attn =
              (!run_cpu_avx2) && (!layer_has_ple) && (!nxt_has_attn_lora) && (l + 1 < spec.n_layer) &&
              is_trellis128_type(layers[l + 1].attn_type) && (spec.n_embd % 128 == 0);
          const bool can_fuse_final =
              (!run_cpu_avx2) && (!layer_has_ple) && (l + 1 == spec.n_layer) && (!skip_lm_head) && (!last_token_logits_only) &&
              is_trellis128_type(head_type) && (spec.n_embd % 128 == 0);
          if (can_fuse_next_attn) {
            pt0();
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_postnorm_res_and_fitq_act(
                compute_stream, d_x, spec.n_embd, d_ffn_accum, spec.n_embd,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                layers[l + 1].d_attn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                nullptr, spec.n_embd,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                is_vtq_type(layers[l + 1].attn_type));
            next_attn_pre_rotated = true;
            pt1(1);  // Fused PostFFNNorm+Res+NextAttnNorm+Rot
          } else if (can_fuse_final) {
            pt0();
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_postnorm_res_and_fitq_act(
                compute_stream, d_x, spec.n_embd, d_ffn_accum, spec.n_embd,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                d_output_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                nullptr, spec.n_embd,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(M) ? d_x_rot_f16 : nullptr,
                is_vtq_type(head_type));
            final_pre_rotated = true;
            pt1(8);  // Fused PostFFNNorm+Res+FinalNorm+Rot
          } else {
            pt0();
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                d_x, spec.n_embd,
                d_ffn_accum, spec.n_embd,
                run_cpu_avx2 ? d_y_cpu_mapped : nullptr, spec.n_embd,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                layer_has_ple ? nullptr : rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
            if (layer_has_ple) {
              kern::gpu::launch_fp32_gemm_nt(compute_stream, d_x, spec.n_embd, rt.d_ple_inp_gate, spec.n_embd,
                                             d_ple_gate, spec.ple_dim, M, spec.ple_dim, spec.n_embd, 1.0f, false);
              const int ptot = M * spec.ple_dim;
              kern::gpu::k_ple_gelu_mul<<<(ptot + 255) / 256, 256, 0, compute_stream>>>(
                  d_ple_gate, d_ple_all, d_ple_gate, M, spec.n_layer, l, spec.ple_dim);
              kern::gpu::launch_fp32_gemm_nt(compute_stream, d_ple_gate, spec.ple_dim, rt.d_ple_proj, spec.ple_dim,
                                             d_proj_tmp, spec.n_embd, M, spec.n_embd, spec.ple_dim, 1.0f, false);
              kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream>>>(
                  d_x, spec.n_embd, d_proj_tmp, spec.n_embd, nullptr, 0,
                  rt.d_ple_post_norm, rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
            }
            pt1(8);  // PostNorm+Res(+PLE)
          }
        }

        if (allow_taps) {
          const int num_taps = static_cast<int>(tap_layer_ids.size());
          const int tap_tot = M * spec.n_embd;
          for (int ts = 0; ts < num_taps; ++ts) {
            if (tap_layer_ids[static_cast<size_t>(ts)] == l) {
              k_pack_layer_tap_bf16<<<(tap_tot + 255) / 256, 256, 0, compute_stream>>>(
                  d_x, spec.n_embd, M, ts, num_taps, d_tap_bf16);
            }
          }
        }
      }

      pt0();
      // ---- 3. Final Norm + LM Head ----
      if (!skip_lm_head) {
        const int logit_rows = last_token_logits_only ? 1 : M;
        const float* d_final_in = last_token_logits_only ? (d_x + static_cast<size_t>(M - 1) * spec.n_embd) : d_x;
        const bool head_fq = is_trellis128_type(head_type);
        const bool head_vtq = is_vtq_type(head_type);
        if (!final_pre_rotated) {
          if (head_fq && (spec.n_embd % 128 == 0)) {
            const bool need_xq = !skip_int8_xq_for_sp();
            kern::gpu::launch_rmsnorm_and_fitq_act(
                compute_stream, d_final_in, spec.n_embd, d_output_norm, spec.n_embd, logit_rows,
                spec.rms_eps, spec.norm_add_unit_offset,
                nullptr, spec.n_embd, nullptr, 0,
                need_xq ? d_xq : nullptr,
                cfg.exact_fp32_fitq ? d_x_rot : nullptr,
                cfg.exact_fp32_fitq ? d_x_sum : nullptr,
                need_wmma_f16_rot(logit_rows) ? d_x_rot_f16 : nullptr,
                head_vtq);
          } else {
            kern::gpu::k_rmsnorm_rows<<<logit_rows, 256, 0, compute_stream>>>(
                d_final_in, spec.n_embd, d_output_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                d_x_norm, spec.n_embd);
            if (head_fq) quant_fitq_act(d_x_norm, spec.n_embd, logit_rows, spec.n_embd, /*force_need_xq=*/false, head_vtq);
          }
        }
        linear_gpu(head_type, d_output_head, head_rb, spec.n_vocab, spec.n_embd,
                   d_x_norm, spec.n_embd, logit_rows, d_logits, spec.n_vocab, false, false, head_is_sp);
        pt1(13);  // FinalNorm+LMHead_Lin
        pt0();
        if (want_top20) {
          kern::gpu::launch_logit_softcap_and_topk20(
              compute_stream, d_logits, logit_rows, spec.n_vocab,
              spec.final_logit_softcap, spec.output_multiplier,
              need_host_logits, d_top20_s1_val, d_top20_s1_idx,
              d_top20_val, d_top20_idx, d_argmax);
        } else {
          kern::gpu::launch_logit_softcap_and_argmax(
              compute_stream, d_logits, logit_rows, spec.n_vocab,
              spec.final_logit_softcap, d_argmax, spec.output_multiplier,
              need_host_logits, d_argmax_pval, d_argmax_pidx);
        }
        pt1(14);  // Argmax/Top20
      } else {
        pt1(13);
      }
      if (!is_prefill_chunk) {
        if (prof_now) {
          dec_prof_steps += 1;
          dec_prof_last_m = M;
        }
        stats.last_step_cpu_ms = step_cpu_ms;
        stats.last_step_xwait_ms = step_xw_ms;
      } else {
        if (prof_now) {
          pf_prof_chunks += 1;
          pf_prof_tokens += M;
        }
      }
    };

    if (full_vram_decode && !cuda_graph_disabled) {
      DecodeGraphKey key{};
      key.M = M;
      key.has_slots_swa = use_tree_swa_slots ? 1 : 0;
      key.has_slots_glob = h_slots_glob ? 1 : 0;
      key.has_tree_mask = h_tree_mask ? 1 : 0;
      key.is_batch_decode = is_batch_decode ? 1 : 0;
      key.last_token_logits_only = last_token_logits_only ? 1 : 0;
      key.need_host_logits = need_host_logits ? 1 : 0;
      key.want_top20 = want_top20 ? 1 : 0;
      key.has_taps = allow_taps ? 1 : 0;
      key.vtq_gpu_embd = gpu_vtq_deq ? 1 : 0;
      key.skip_lm_head = skip_lm_head ? 1 : 0;

      DecodeGraphEntry* entry = nullptr;
      for (auto& g : decode_graphs) {
        if (g.key == key) { entry = &g; break; }
      }
      if (!entry && decode_graphs.size() < 64) {
        decode_graphs.push_back(DecodeGraphEntry{key, 0, nullptr});
        entry = &decode_graphs.back();
      }
      if (entry) {
        if (entry->exec) {
          AXD_CU_CK(cudaGraphLaunch(entry->exec, compute_stream));
          stats.last_step_cpu_ms = 0.0;
          stats.last_step_xwait_ms = 0.0;
          return;
        }
        if (entry->seen == 0) {
          // Run 1st call eagerly so all lazy static allocations / cudaFuncSetAttribute complete BEFORE capture!
          entry->seen = 1;
          emit_gpu_forward();
          return;
        }
        // Capture on 2nd call for this shape:
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
          emit_gpu_forward();
          if (cudaStreamEndCapture(compute_stream, &graph) == cudaSuccess && graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
              entry->exec = exec;
              (void)cudaGraphDestroy(graph);
              AXD_CU_CK(cudaGraphLaunch(entry->exec, compute_stream));
              stats.last_step_cpu_ms = 0.0;
              stats.last_step_xwait_ms = 0.0;
              return;
            }
            (void)cudaGraphDestroy(graph);
          }
        }
        (void)cudaGetLastError();
        cuda_graph_disabled = true;
      }
    }

    emit_gpu_forward();
  }
};

HybridDenseEngine::HybridDenseEngine(const ref::RawDenseWeights& weights,
                                     const plan::SplitPlan& split_plan,
                                     const EngineConfig& cfg) {
  if (cfg.tp_devices.size() == 2 || cfg.tp_devices.size() == 4) {
    tp2_impl_ = std::make_unique<Tp2Impl>(weights, split_plan, cfg);
  } else {
    if (cfg.tp_devices.size() > 1) {
      vx::fail("HybridDenseEngine: only 1-GPU, 2-GPU (TP=2), or 4-GPU (TP=4) is supported (got {} devices)",
               cfg.tp_devices.size());
    }
    EngineConfig eff;
    eff.device = (cfg.tp_devices.size() == 1) ? cfg.tp_devices[0] : cfg.device;
    eff.tp_link_mode = cfg.tp_link_mode;
    eff.tp_force_host_link = cfg.tp_force_host_link;
    eff.keep_full_head_on_rank0 = cfg.keep_full_head_on_rank0;
    eff.keep_full_head_if_no_p2p = cfg.keep_full_head_if_no_p2p;
    eff.max_context = cfg.max_context;
    eff.max_slots = cfg.max_slots;
    eff.cpu_threads = cfg.cpu_threads;
    eff.exact_fp32_fitq = cfg.exact_fp32_fitq;
    eff.allow_imma = cfg.allow_imma;
    eff.force_wmma_fp16 = cfg.force_wmma_fp16;
    eff.kv_int8_override = cfg.kv_int8_override;
    eff.kv_format_override = cfg.kv_format_override;
    eff.kv_pool_tokens = cfg.kv_pool_tokens;
    eff.lora_stack = cfg.lora_stack;
    eff.fast_bench_init = cfg.fast_bench_init;
    eff.reserved_vram_after_engine = cfg.reserved_vram_after_engine;
    impl_ = std::make_unique<Impl>(weights, split_plan, eff);
  }
}

HybridDenseEngine::~HybridDenseEngine() = default;

void HybridDenseEngine::reset_kv() {
  reset_kv_slot(0);
}

void HybridDenseEngine::reset_all_kv() {
  if (tp2_impl_) { tp2_impl_->reset_all_kv(); return; }
  std::fill(impl_->slot_seq_len.begin(), impl_->slot_seq_len.end(), 0);
  std::fill(impl_->slot_max_seq_since_reset.begin(), impl_->slot_max_seq_since_reset.end(), 0);
  std::fill(impl_->slot_swa_valid_from.begin(), impl_->slot_swa_valid_from.end(), 0);
  impl_->kv_pool.reset_all();
  impl_->page_table_dirty = true;
  impl_->last_tree_m = 0;
}

void HybridDenseEngine::reset_kv_slot(int slot_id) {
  if (tp2_impl_) { tp2_impl_->reset_kv_slot(slot_id); return; }
  impl_->validate_slot_id(slot_id, "reset_kv_slot");
  impl_->slot_seq_len[static_cast<size_t>(slot_id)] = 0;
  impl_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = 0;
  impl_->slot_swa_valid_from[static_cast<size_t>(slot_id)] = 0;
  impl_->kv_pool.release_slot(slot_id);
  impl_->page_table_dirty = true;
  if (slot_id == 0) impl_->last_tree_m = 0;
}

void HybridDenseEngine::truncate_kv(int new_seq_len) {
  truncate_kv_slot(0, new_seq_len);
}

void HybridDenseEngine::truncate_kv_slot(int slot_id, int new_seq_len) {
  if (tp2_impl_) { tp2_impl_->truncate_kv_slot(slot_id, new_seq_len); return; }
  impl_->validate_slot_id(slot_id, "truncate_kv_slot");
  int& sl = impl_->slot_seq_len[static_cast<size_t>(slot_id)];
  sl = std::clamp(new_seq_len, 0, sl);
  impl_->kv_pool.truncate_slot(slot_id, sl);
  impl_->page_table_dirty = true;
  if (slot_id == 0) impl_->last_tree_m = 0;
}

bool HybridDenseEngine::can_reuse_kv_prefix(int prefix_len) const {
  return can_reuse_kv_prefix_slot(0, prefix_len);
}

bool HybridDenseEngine::can_reuse_kv_prefix_slot(int slot_id, int prefix_len) const {
  if (tp2_impl_) return tp2_impl_->can_reuse_kv_prefix_slot(slot_id, prefix_len);
  impl_->validate_slot_id(slot_id, "can_reuse_kv_prefix_slot");
  const int cur_len = impl_->slot_seq_len[static_cast<size_t>(slot_id)];
  const int max_seen = impl_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)];
  const int swa_valid_from = impl_->slot_swa_valid_from[static_cast<size_t>(slot_id)];
  if (prefix_len <= 0 || prefix_len > cur_len || prefix_len >= impl_->cfg.max_context) {
    return false;
  }
  for (int l = 0; l < impl_->spec.n_layer; ++l) {
    const auto& ls = impl_->spec.layers[l];
    if (!ls.is_sliding) continue;
    const auto& rt = impl_->layers[l];
    const int overwritten_end = std::max(swa_valid_from, max_seen - rt.swa_ring_cap);
    const int oldest_needed = std::max(0, prefix_len - ls.sliding_window + 1);
    if (overwritten_end > oldest_needed) return false;
  }
  return true;
}

int HybridDenseEngine::device_id() const { return tp2_impl_ ? tp2_impl_->device_id() : impl_->cfg.device; }
int HybridDenseEngine::tp_peer_device() const { return tp2_impl_ ? tp2_impl_->peer_device_id() : -1; }
int HybridDenseEngine::tp_device(int rank) const {
  if (tp2_impl_) return tp2_impl_->tp_device(rank);
  return (rank == 0) ? impl_->cfg.device : -1;
}
int HybridDenseEngine::tp_world() const { return tp2_impl_ ? tp2_impl_->tp_world() : 1; }
bool HybridDenseEngine::tp_p2p_active() const { return tp2_impl_ ? tp2_impl_->p2p_active() : false; }
TpCommTransport HybridDenseEngine::tp_transport() const {
  return tp2_impl_ ? tp2_impl_->tp_transport() : TpCommTransport::HostMailboxLl8;
}
DualRankExecutor* HybridDenseEngine::tp2_executor() const { return tp2_impl_ ? tp2_impl_->executor() : nullptr; }
int HybridDenseEngine::max_slots() const { return tp2_impl_ ? tp2_impl_->max_slots() : impl_->num_slots; }
int HybridDenseEngine::seq_len() const { return seq_len_slot(0); }
int HybridDenseEngine::seq_len_slot(int slot_id) const {
  if (tp2_impl_) return tp2_impl_->seq_len_slot(slot_id);
  impl_->validate_slot_id(slot_id, "seq_len_slot");
  return impl_->slot_seq_len[static_cast<size_t>(slot_id)];
}
bool HybridDenseEngine::uses_int8_kv() const { return tp2_impl_ ? tp2_impl_->uses_int8_kv() : impl_->kv_int8; }
int HybridDenseEngine::kv_format() const { return tp2_impl_ ? tp2_impl_->kv_format() : impl_->kv_fmt; }
KvPoolStats HybridDenseEngine::kv_pool_stats() const {
  return tp2_impl_ ? tp2_impl_->kv_pool_stats() : impl_->kv_pool.stats();
}
int HybridDenseEngine::kv_pool_available_blocks() const {
  return tp2_impl_ ? tp2_impl_->kv_pool_available_blocks() : impl_->kv_pool.available_blocks();
}
int HybridDenseEngine::kv_pool_additional_blocks_needed(int slot_id, int start_pos, int count) const {
  if (tp2_impl_) return tp2_impl_->kv_pool_additional_blocks_needed(slot_id, start_pos, count);
  impl_->validate_slot_id(slot_id, "kv_pool_additional_blocks_needed");
  return impl_->kv_pool.additional_blocks_needed_for_write(slot_id, start_pos, count);
}
const model::DenseModelSpec& HybridDenseEngine::spec() const { return tp2_impl_ ? tp2_impl_->spec() : impl_->spec; }
const plan::SplitPlan& HybridDenseEngine::split_plan() const { return tp2_impl_ ? tp2_impl_->split_plan() : impl_->plan; }
const EngineStats& HybridDenseEngine::stats() const { return tp2_impl_ ? tp2_impl_->stats() : impl_->stats; }

int32_t HybridDenseEngine::prefill(std::span<const int32_t> prompt_tokens,
                                   float* last_logits_out,
                                   std::span<const MultimodalEmbedSpan> mm_spans,
                                   std::span<const uint64_t> block_mm_tags) {
  return prefill_slot(0, prompt_tokens, last_logits_out, mm_spans, block_mm_tags);
}

int32_t HybridDenseEngine::prefill_slot(int slot_id,
                                        std::span<const int32_t> prompt_tokens,
                                        float* last_logits_out,
                                        std::span<const MultimodalEmbedSpan> mm_spans,
                                        std::span<const uint64_t> block_mm_tags) {
  if (tp2_impl_) return tp2_impl_->prefill_slot(slot_id, prompt_tokens, last_logits_out, mm_spans, block_mm_tags);
  return prefill_slot_chunk(slot_id, prompt_tokens, /*compute_last_logits=*/true,
                            last_logits_out, mm_spans, block_mm_tags);
}

int32_t HybridDenseEngine::prefill_slot_chunk(int slot_id,
                                              std::span<const int32_t> chunk_tokens,
                                              bool compute_last_logits,
                                              float* last_logits_out,
                                              std::span<const MultimodalEmbedSpan> mm_spans,
                                              std::span<const uint64_t> block_mm_tags) {
  if (tp2_impl_) {
    return tp2_impl_->prefill_slot_chunk(slot_id, chunk_tokens, compute_last_logits,
                                         last_logits_out, mm_spans, block_mm_tags);
  }
  impl_->validate_slot_id(slot_id, "prefill_slot_chunk");
  if (chunk_tokens.empty()) vx::fail("HybridDenseEngine::prefill_slot_chunk: empty chunk");
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  const auto t0 = std::chrono::steady_clock::now();
  if (impl_->pf_prof_enabled) {
    for (int i = 0; i < 15; ++i) impl_->pf_prof_ms[i] = 0.0;
    impl_->pf_prof_chunks = 0;
    impl_->pf_prof_tokens = 0;
  }

  int& cur_seq = impl_->slot_seq_len[static_cast<size_t>(slot_id)];
  int& cur_max_seq = impl_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)];
  int32_t next_tok = 0;
  const size_t total = chunk_tokens.size();
  if (total > static_cast<size_t>(std::numeric_limits<int>::max() - cur_seq)) {
    vx::fail("HybridDenseEngine::prefill_slot_chunk: chunk length {} overflows int32 sequence position", total);
  }
  impl_->check_kv_capacity(cur_seq + static_cast<int>(total), "prefill_slot_chunk");

  const size_t pf_chunk_cap = static_cast<size_t>(impl_->max_batch);
  std::vector<MultimodalEmbedSpan> chunk_spans;
  for (size_t off = 0; off < total; off += pf_chunk_cap) {
    const int chunk = static_cast<int>(std::min<size_t>(pf_chunk_cap, total - off));
    impl_->check_kv_capacity(cur_seq + chunk, "prefill_slot_chunk");
    const bool is_last = compute_last_logits && (off + chunk == total);
    std::vector<int32_t> pos(static_cast<size_t>(chunk));
    for (int i = 0; i < chunk; ++i) pos[static_cast<size_t>(i)] = cur_seq + i;

    impl_->kv_pool.prepare_write_range(slot_id, cur_seq, chunk, impl_->cow_scratch);
    impl_->exec_cow_copies(impl_->cow_scratch);
    impl_->page_table_dirty = true;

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
            sp.embeds_f32 + row_skip * static_cast<size_t>(impl_->spec.n_embd),
        });
      }
    }

    const int chunk_start_pos = cur_seq;
    const bool want_slot_taps =
        (impl_->d_tap_bf16 != nullptr) &&
        ((impl_->on_slot_prefill_tap_chunk != nullptr) || (slot_id == 0 && impl_->on_prefill_tap_chunk != nullptr));
    impl_->forward_body(chunk_tokens.data() + off, chunk, cur_seq,
                        pos.data(), /*use_tree_swa_slots=*/false, nullptr, nullptr,
                        /*is_prefill_chunk=*/(chunk > 16),
                        /*last_token_logits_only=*/true,
                        /*need_host_logits=*/(is_last && last_logits_out != nullptr),
                        /*want_top20=*/false,
                        /*skip_lm_head=*/(!is_last),
                        chunk_spans,
                        /*h_batch_slot_ids=*/nullptr,
                        /*kv_slot_id=*/slot_id,
                        /*force_capture_taps=*/want_slot_taps);
    impl_->kv_pool.commit_tokens(slot_id, chunk_start_pos, chunk_tokens.subspan(off, static_cast<size_t>(chunk)),
                                 block_mm_tags);
    impl_->page_table_dirty = true;
    cur_seq += chunk;
    cur_max_seq = std::max(cur_max_seq, cur_seq);
    if (want_slot_taps) {
      AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
      impl_->embd_raw_copy_pending = false;
      const size_t tap_row_elems = impl_->tap_layer_ids.size() * static_cast<size_t>(impl_->spec.n_embd);
      for (int sub = 0; sub < chunk; sub += kPrefillChunkSize) {
        const int n_sub = std::min(kPrefillChunkSize, chunk - sub);
        if (impl_->on_slot_prefill_tap_chunk) {
          impl_->on_slot_prefill_tap_chunk(slot_id, impl_->d_tap_bf16 + static_cast<size_t>(sub) * tap_row_elems,
                                           chunk_start_pos + sub, n_sub);
        } else if (slot_id == 0 && impl_->on_prefill_tap_chunk) {
          impl_->on_prefill_tap_chunk(impl_->d_tap_bf16 + static_cast<size_t>(sub) * tap_row_elems,
                                      chunk_start_pos + sub, n_sub);
        }
      }
    }
    if (is_last) {
      AXD_CU_CK(cudaMemcpyAsync(&next_tok, impl_->d_argmax, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
      if (last_logits_out) {
        AXD_CU_CK(cudaMemcpyAsync(last_logits_out, impl_->d_logits,
                                  static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                                  cudaMemcpyDeviceToHost, impl_->compute_stream));
      }
    }
  }
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  impl_->embd_raw_copy_pending = false;

  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  impl_->stats.prefill_tokens += total;
  impl_->stats.prefill_ms += wall_ms;
  if (impl_->pf_prof_enabled && impl_->pf_prof_chunks > 0) {
    const char* names[15] = {
        "Embed", "AttnNorm+Rot", "QKV+Gate_Lin", "QKVPrep+KVWr",
        "FlashAttn_SWA", "FlashAttn_Glob", "AttnGate+Rot", "Wo_Lin",
        "PostNorm+Res", "FFNNorm+Rot", "GateUp_Lin", "SwiGLU+Rot",
        "Down_Lin", "LMHead_Lin", "Argmax/Top20"};
    double sum_ms = 0.0;
    for (int i = 0; i < 15; ++i) sum_ms += impl_->pf_prof_ms[i];
    std::printf("[PF-PROF] total=%zu tok (%d chunks, max_batch=%d, scratch=%.1f MiB) wall=%.1f ms (%.1f tok/s) sum=%.1f ms:\n",
                total, impl_->pf_prof_chunks, impl_->max_batch, impl_->w_full_f16_bytes / 1048576.0,
                wall_ms, total * 1000.0 / wall_ms, sum_ms);
    for (int i = 0; i < 15; ++i) {
      std::printf("  %-15s %8.2f ms (%5.1f%%)\n", names[i], impl_->pf_prof_ms[i],
                  sum_ms > 0.0 ? (100.0 * impl_->pf_prof_ms[i] / sum_ms) : 0.0);
    }
  }
  return next_tok;
}

int HybridDenseEngine::try_attach_shared_prefix_slot(int slot_id,
                                                     std::span<const int32_t> prompt_ids,
                                                     std::span<const uint64_t> block_mm_tags,
                                                     int swa_donor_slot,
                                                     int swa_donor_match_len) {
  if (tp2_impl_) {
    return tp2_impl_->try_attach_shared_prefix_slot(slot_id, prompt_ids, block_mm_tags,
                                                    swa_donor_slot, swa_donor_match_len);
  }
  impl_->validate_slot_id(slot_id, "try_attach_shared_prefix_slot");
  if (prompt_ids.size() <= static_cast<size_t>(kKvPageSize)) return 0;
  std::vector<int32_t> matched_blocks;
  int matched_toks = impl_->kv_pool.match_shared_prefix(prompt_ids, block_mm_tags, matched_blocks);
  if (matched_toks <= 0) return 0;

  if (impl_->any_sliding_layers) {
    if (swa_donor_slot < 0 || swa_donor_slot >= impl_->num_slots) return 0;
    const int capped = std::min(matched_toks, swa_donor_match_len) & ~kKvPageMask;
    if (capped <= 0 || !can_reuse_kv_prefix_slot(swa_donor_slot, capped)) return 0;
    matched_toks = capped;
    matched_blocks.resize(static_cast<size_t>(matched_toks / kKvPageSize));
    AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
    int valid_from = 0;
    impl_->copy_swa_window_from_donor(swa_donor_slot, slot_id, matched_toks, valid_from);
    impl_->slot_swa_valid_from[static_cast<size_t>(slot_id)] = valid_from;
  } else {
    impl_->slot_swa_valid_from[static_cast<size_t>(slot_id)] = 0;
  }

  impl_->kv_pool.attach_prefix_blocks(slot_id, matched_blocks, prompt_ids, block_mm_tags);
  impl_->slot_seq_len[static_cast<size_t>(slot_id)] = matched_toks;
  impl_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = matched_toks;
  impl_->page_table_dirty = true;
  if (slot_id == 0) impl_->last_tree_m = 0;
  return matched_toks;
}

std::vector<float> HybridDenseEngine::extract_embeddings(std::span<const int32_t> tokens,
                                                         bool mean_pool,
                                                         bool l2_normalize,
                                                         int slot_id) {
  if (tp2_impl_) return tp2_impl_->extract_embeddings(tokens, mean_pool, l2_normalize, slot_id);
  impl_->validate_slot_id(slot_id, "extract_embeddings");
  if (tokens.empty()) vx::fail("HybridDenseEngine::extract_embeddings: empty tokens");
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  reset_kv_slot(slot_id);

  const int D = impl_->spec.n_embd;
  std::vector<float> accum(static_cast<size_t>(D), 0.0f);
  std::vector<float> chunk_buf(static_cast<size_t>(D), 0.0f);
  const size_t total = tokens.size();
  impl_->check_kv_capacity(static_cast<int>(total), "extract_embeddings");
  const size_t cap = static_cast<size_t>(impl_->max_batch);

  int cur_seq = 0;
  for (size_t off = 0; off < total; off += cap) {
    const int chunk = static_cast<int>(std::min<size_t>(cap, total - off));
    const bool is_last = (off + chunk == total);
    std::vector<int32_t> pos(static_cast<size_t>(chunk));
    for (int i = 0; i < chunk; ++i) pos[static_cast<size_t>(i)] = cur_seq + i;

    impl_->kv_pool.prepare_write_range(slot_id, cur_seq, chunk, impl_->cow_scratch);
    impl_->exec_cow_copies(impl_->cow_scratch);
    impl_->page_table_dirty = true;

    impl_->forward_body(tokens.data() + off, chunk, cur_seq,
                        pos.data(), /*use_tree_swa_slots=*/false, nullptr, nullptr,
                        /*is_prefill_chunk=*/(chunk > 16),
                        /*last_token_logits_only=*/false,
                        /*need_host_logits=*/false,
                        /*want_top20=*/false,
                        /*skip_lm_head=*/true,
                        {}, nullptr, slot_id);
    impl_->kv_pool.advance_seq_len_unhashed(slot_id, cur_seq + chunk);
    cur_seq += chunk;

    if (mean_pool) {
      kern::gpu::k_rmsnorm_rows<<<chunk, 256, 0, impl_->compute_stream>>>(
          impl_->d_x, D, impl_->d_output_norm, D, impl_->spec.rms_eps, impl_->spec.norm_add_unit_offset,
          impl_->d_x_norm, D);
      kern::gpu::k_mean_pool_rows<<<(D + 255) / 256, 256, 0, impl_->compute_stream>>>(
          impl_->d_x_norm, chunk, D, impl_->d_proj_tmp);
      AXD_CU_CK(cudaMemcpyAsync(chunk_buf.data(), impl_->d_proj_tmp,
                                static_cast<size_t>(D) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
      AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
      impl_->embd_raw_copy_pending = false;
      const float w = static_cast<float>(chunk) / static_cast<float>(total);
      for (int i = 0; i < D; ++i) accum[static_cast<size_t>(i)] += chunk_buf[static_cast<size_t>(i)] * w;
    } else if (is_last) {
      const float* last_row = impl_->d_x + static_cast<size_t>(chunk - 1) * static_cast<size_t>(D);
      kern::gpu::k_rmsnorm_rows<<<1, 256, 0, impl_->compute_stream>>>(
          last_row, D, impl_->d_output_norm, D, impl_->spec.rms_eps, impl_->spec.norm_add_unit_offset,
          impl_->d_x_norm, D);
      AXD_CU_CK(cudaMemcpyAsync(accum.data(), impl_->d_x_norm,
                                static_cast<size_t>(D) * sizeof(float),
                                cudaMemcpyDeviceToHost, impl_->compute_stream));
      AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
      impl_->embd_raw_copy_pending = false;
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

int32_t HybridDenseEngine::decode_one(int32_t token_id, float* logits_out) {
  if (tp2_impl_) return tp2_impl_->decode_one(token_id, logits_out);
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  int& cur_seq = impl_->slot_seq_len[0];
  impl_->check_kv_capacity(cur_seq + 1, "decode_one");
  const auto t0 = std::chrono::steady_clock::now();
  impl_->kv_pool.prepare_write_range(0, cur_seq, 1, impl_->cow_scratch);
  impl_->exec_cow_copies(impl_->cow_scratch);
  impl_->page_table_dirty = true;

  const int32_t pos = cur_seq;
  impl_->forward_body(&token_id, 1, cur_seq, &pos, /*use_tree_swa_slots=*/false, nullptr, nullptr,
                      /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                      /*need_host_logits=*/(logits_out != nullptr));
  AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, impl_->compute_stream));
  if (logits_out) {
    AXD_CU_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                              static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  impl_->embd_raw_copy_pending = false;
  const int32_t next_tok = impl_->h_argmax_pin[0];
  impl_->kv_pool.commit_tokens(0, cur_seq, std::span<const int32_t>(&token_id, 1));
  impl_->page_table_dirty = true;
  cur_seq += 1;
  impl_->slot_max_seq_since_reset[0] = std::max(impl_->slot_max_seq_since_reset[0], cur_seq);

  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.decode_steps += 1;
  impl_->stats.decode_tokens += 1;
  impl_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  return next_tok;
}

void HybridDenseEngine::decode_batch(std::span<const BatchDecodeItem> items,
                                     int32_t* argmax_out,
                                     float* logits_out) {
  if (tp2_impl_) { tp2_impl_->decode_batch(items, argmax_out, logits_out); return; }
  const int B = static_cast<int>(items.size());
  if (B <= 0 || B > kMaxBatchSlots) {
    vx::fail("HybridDenseEngine::decode_batch: batch size {} out of [1, {}]", B, kMaxBatchSlots);
  }
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));

  int32_t tokens[kMaxBatchSlots];
  int32_t positions[kMaxBatchSlots];
  int32_t slot_ids[kMaxBatchSlots];
  uint64_t seen_mask = 0ull;
  for (int i = 0; i < B; ++i) {
    const int sid = items[static_cast<size_t>(i)].slot_id;
    impl_->validate_slot_id(sid, "decode_batch");
    const uint64_t bit = 1ull << static_cast<unsigned>(sid);
    if ((seen_mask & bit) != 0ull) {
      vx::fail("HybridDenseEngine::decode_batch: duplicate slot_id {} in batch", sid);
    }
    seen_mask |= bit;
    const int pos = impl_->slot_seq_len[static_cast<size_t>(sid)];
    impl_->check_kv_capacity(pos + 1, "decode_batch");
    impl_->kv_pool.prepare_write_range(sid, pos, 1, impl_->cow_scratch);
    impl_->exec_cow_copies(impl_->cow_scratch);
    tokens[i] = items[static_cast<size_t>(i)].token_id;
    positions[i] = pos;
    slot_ids[i] = sid;
  }
  impl_->page_table_dirty = true;

  const auto t0 = std::chrono::steady_clock::now();
  impl_->forward_body(tokens, B, /*prefix_before=*/0,
                      positions, /*use_tree_swa_slots=*/false, nullptr, nullptr,
                      /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                      /*need_host_logits=*/(logits_out != nullptr),
                      /*want_top20=*/false, /*skip_lm_head=*/false, {},
                      slot_ids, /*kv_slot_id=*/0);
  if (argmax_out) {
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                              static_cast<size_t>(B) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  if (logits_out) {
    AXD_CU_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                              static_cast<size_t>(B) * static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  impl_->embd_raw_copy_pending = false;
  if (argmax_out) {
    std::memcpy(argmax_out, impl_->h_argmax_pin, static_cast<size_t>(B) * sizeof(int32_t));
  }
  for (int i = 0; i < B; ++i) {
    const int sid = slot_ids[i];
    impl_->kv_pool.commit_tokens(sid, positions[i], std::span<const int32_t>(&tokens[i], 1));
    impl_->slot_seq_len[static_cast<size_t>(sid)] += 1;
    impl_->slot_max_seq_since_reset[static_cast<size_t>(sid)] =
        std::max(impl_->slot_max_seq_since_reset[static_cast<size_t>(sid)],
                 impl_->slot_seq_len[static_cast<size_t>(sid)]);
  }
  impl_->page_table_dirty = true;
  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.decode_steps += 1;
  impl_->stats.decode_tokens += static_cast<uint64_t>(B);
  impl_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void HybridDenseEngine::evaluate_batch_spec(std::span<const BatchSpecItem> items,
                                            int32_t* argmax_out,
                                            float* logits_out,
                                            Top20Row* top20_out,
                                            bool capture_taps) {
  if (tp2_impl_) { tp2_impl_->evaluate_batch_spec(items, argmax_out, logits_out, top20_out, capture_taps); return; }
  if (items.empty()) vx::fail("HybridDenseEngine::evaluate_batch_spec: empty items");
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));

  int32_t tokens[kMaxSpecWindow];
  int32_t positions[kMaxSpecWindow];
  int32_t slot_ids[kMaxSpecWindow];
  uint64_t seen_mask = 0ull;
  int M = 0;
  for (const auto& it : items) {
    impl_->validate_slot_id(it.slot_id, "evaluate_batch_spec");
    if (it.count <= 0 || !it.tokens) {
      vx::fail("HybridDenseEngine::evaluate_batch_spec: invalid item count={} for slot {}", it.count, it.slot_id);
    }
    if (M + it.count > kMaxSpecWindow) {
      vx::fail("HybridDenseEngine::evaluate_batch_spec: total tokens {} exceeds kMaxSpecWindow={}",
               M + it.count, kMaxSpecWindow);
    }
    const uint64_t bit = 1ull << static_cast<unsigned>(it.slot_id);
    if ((seen_mask & bit) != 0ull) {
      vx::fail("HybridDenseEngine::evaluate_batch_spec: duplicate slot_id {} in batch", it.slot_id);
    }
    seen_mask |= bit;
    const int base_pos = impl_->slot_seq_len[static_cast<size_t>(it.slot_id)];
    impl_->check_kv_capacity(base_pos + it.count, "evaluate_batch_spec");
    impl_->kv_pool.prepare_write_range(it.slot_id, base_pos, it.count, impl_->cow_scratch);
    impl_->exec_cow_copies(impl_->cow_scratch);
    for (int j = 0; j < it.count; ++j) {
      tokens[M] = it.tokens[j];
      positions[M] = base_pos + j;
      slot_ids[M] = it.slot_id;
      ++M;
    }
    impl_->slot_max_seq_since_reset[static_cast<size_t>(it.slot_id)] =
        std::max(impl_->slot_max_seq_since_reset[static_cast<size_t>(it.slot_id)], base_pos + it.count);
  }
  impl_->page_table_dirty = true;

  const auto t0 = std::chrono::steady_clock::now();
  const bool want_top20 = (top20_out != nullptr);
  impl_->forward_body(tokens, M, /*prefix_before=*/0,
                      positions, /*use_tree_swa_slots=*/false, nullptr, nullptr,
                      /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                      /*need_host_logits=*/(logits_out != nullptr),
                      want_top20,
                      /*skip_lm_head=*/false, {},
                      slot_ids, /*kv_slot_id=*/0,
                      /*force_capture_taps=*/capture_taps);
  if (argmax_out) {
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                              static_cast<size_t>(M) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  if (want_top20) {
    const size_t k_cnt = static_cast<size_t>(M) * kern::gpu::kTopK20;
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_val_pin, impl_->d_top20_val,
                              k_cnt * sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_idx_pin, impl_->d_top20_idx,
                              k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  if (logits_out) {
    AXD_CU_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                              static_cast<size_t>(M) * static_cast<size_t>(impl_->spec.n_vocab) * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  impl_->embd_raw_copy_pending = false;
  if (argmax_out) {
    std::memcpy(argmax_out, impl_->h_argmax_pin, static_cast<size_t>(M) * sizeof(int32_t));
  }
  if (want_top20) {
    for (int m = 0; m < M; ++m) {
      std::memcpy(top20_out[m].vals, impl_->h_top20_val_pin + static_cast<size_t>(m) * Top20Row::kK,
                  Top20Row::kK * sizeof(float));
      std::memcpy(top20_out[m].ids, impl_->h_top20_idx_pin + static_cast<size_t>(m) * Top20Row::kK,
                  Top20Row::kK * sizeof(int32_t));
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.decode_steps += 1;
  impl_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void HybridDenseEngine::commit_batch_spec(std::span<const BatchSpecCommit> commits) {
  if (tp2_impl_) { tp2_impl_->commit_batch_spec(commits); return; }
  for (const auto& c : commits) {
    impl_->validate_slot_id(c.slot_id, "commit_batch_spec");
    const int base_pos = impl_->slot_seq_len[static_cast<size_t>(c.slot_id)];
    const int acc = std::max(0, c.accepted_count);
    if (acc > 0) {
      if (!c.accepted_tokens) {
        vx::fail("HybridDenseEngine::commit_batch_spec: null accepted_tokens with accepted_count={}", acc);
      }
      impl_->kv_pool.commit_tokens(c.slot_id, base_pos,
                                   std::span<const int32_t>(c.accepted_tokens, static_cast<size_t>(acc)));
    }
    impl_->kv_pool.truncate_slot(c.slot_id, base_pos + acc);
    impl_->slot_seq_len[static_cast<size_t>(c.slot_id)] = base_pos + acc;
    impl_->slot_max_seq_since_reset[static_cast<size_t>(c.slot_id)] =
        std::max(impl_->slot_max_seq_since_reset[static_cast<size_t>(c.slot_id)], base_pos + acc);
    impl_->stats.decode_tokens += static_cast<uint64_t>(acc);
  }
  impl_->page_table_dirty = true;
}

void HybridDenseEngine::evaluate_tree(const TreeWindow& tree,
                                      int32_t* argmax_per_node,
                                      float* logits_out,
                                      Top20Row* top20_out) {
  if (tp2_impl_) { tp2_impl_->evaluate_tree(tree, argmax_per_node, logits_out, top20_out); return; }
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  const int M = static_cast<int>(tree.tokens.size());
  if (M <= 0 || M > kMaxSpecWindow) {
    vx::fail("HybridDenseEngine::evaluate_tree: M={} out of [1, {}]", M, kMaxSpecWindow);
  }
  if (static_cast<int>(tree.parent.size()) != M) {
    vx::fail("HybridDenseEngine::evaluate_tree: parent.size() != tokens.size()");
  }
  const int cur_seq = impl_->slot_seq_len[0];
  impl_->check_kv_capacity(cur_seq + M, "evaluate_tree");
  for (int l = 0; l < impl_->spec.n_layer; ++l) {
    const auto& ls = impl_->spec.layers[l];
    const auto& rt = impl_->layers[l];
    if (ls.is_sliding && (rt.swa_ring_cap + M > rt.kv_cap_tokens)) {
      vx::fail("HybridDenseEngine::evaluate_tree: SWA scratch overflow on layer {} (swa_ring_cap={} + M={} > kv_cap_tokens={})",
               l, rt.swa_ring_cap, M, rt.kv_cap_tokens);
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<int32_t> depth(static_cast<size_t>(M), 0);
  std::vector<int32_t> pos(static_cast<size_t>(M), 0);
  std::vector<uint32_t> mask(static_cast<size_t>(M), 0u);
  impl_->last_slots_glob.resize(static_cast<size_t>(M));
  impl_->last_tree_tokens.assign(tree.tokens.begin(), tree.tokens.end());

  for (int m = 0; m < M; ++m) {
    if (m == 0) {
      depth[0] = 0;
      mask[0] = 1u;
    } else {
      const int p = tree.parent[static_cast<size_t>(m)];
      if (p < 0 || p >= m) vx::fail("evaluate_tree: invalid parent[{}] = {}", m, p);
      depth[static_cast<size_t>(m)] = depth[static_cast<size_t>(p)] + 1;
      mask[static_cast<size_t>(m)] = mask[static_cast<size_t>(p)] | (1u << m);
    }
    pos[static_cast<size_t>(m)] = cur_seq + depth[static_cast<size_t>(m)];
    impl_->last_slots_glob[static_cast<size_t>(m)] = impl_->global_scratch_base + m;
  }
  impl_->last_tree_m = M;

  const bool want_top20 = (top20_out != nullptr);
  impl_->forward_body(tree.tokens.data(), M, cur_seq,
                      pos.data(), /*use_tree_swa_slots=*/true, impl_->last_slots_glob.data(),
                      mask.data(), /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                      /*need_host_logits=*/(logits_out != nullptr),
                      want_top20);

  if (argmax_per_node) {
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                              static_cast<size_t>(M) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  if (want_top20) {
    const size_t k_cnt = static_cast<size_t>(M) * kern::gpu::kTopK20;
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_val_pin, impl_->d_top20_val,
                              k_cnt * sizeof(float), cudaMemcpyDeviceToHost, impl_->compute_stream));
    AXD_CU_CK(cudaMemcpyAsync(impl_->h_top20_idx_pin, impl_->d_top20_idx,
                              k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  if (logits_out) {
    AXD_CU_CK(cudaMemcpyAsync(logits_out, impl_->d_logits,
                              static_cast<size_t>(M) * impl_->spec.n_vocab * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->compute_stream));
  }
  AXD_CU_CK(cudaStreamSynchronize(impl_->compute_stream));
  impl_->embd_raw_copy_pending = false;
  if (argmax_per_node) {
    std::memcpy(argmax_per_node, impl_->h_argmax_pin, static_cast<size_t>(M) * sizeof(int32_t));
  }
  if (want_top20) {
    for (int m = 0; m < M; ++m) {
      std::memcpy(top20_out[m].vals, impl_->h_top20_val_pin + static_cast<size_t>(m) * Top20Row::kK,
                  Top20Row::kK * sizeof(float));
      std::memcpy(top20_out[m].ids, impl_->h_top20_idx_pin + static_cast<size_t>(m) * Top20Row::kK,
                  Top20Row::kK * sizeof(int32_t));
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  impl_->stats.decode_steps += 1;
  impl_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void HybridDenseEngine::commit_tree_path(std::span<const int32_t> accepted_nodes) {
  if (tp2_impl_) { tp2_impl_->commit_tree_path(accepted_nodes); return; }
  if (accepted_nodes.empty()) return;
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  const int K = static_cast<int>(accepted_nodes.size());
  if (K > kMaxSpecWindow) vx::fail("commit_tree_path: accepted_nodes.size() {} > {}", K, kMaxSpecWindow);
  int& cur_seq = impl_->slot_seq_len[0];
  impl_->check_kv_capacity(cur_seq + K, "commit_tree_path");
  impl_->kv_pool.prepare_write_range(0, cur_seq, K, impl_->cow_scratch);
  impl_->exec_cow_copies(impl_->cow_scratch);

  TreeCommitPlan32 cplan{};
  cplan.seq_base = cur_seq;
  int32_t accepted_toks[kMaxSpecWindow];
  for (int step = 0; step < K; ++step) {
    const int node = accepted_nodes[static_cast<size_t>(step)];
    if (node < 0 || node >= impl_->last_tree_m) vx::fail("commit_tree_path: node {} out of range", node);
    const int src_glob = impl_->last_slots_glob[static_cast<size_t>(node)];
    const int log_pos = cur_seq + step;
    const int32_t pb = impl_->kv_pool.phys_block(0, log_pos >> kKvPageShift);
    cplan.src_swa_node[step] = node;
    cplan.src_glob[step] = src_glob;
    cplan.dst_glob[step] = (pb << kKvPageShift) | (log_pos & kKvPageMask);
    accepted_toks[step] = (static_cast<size_t>(node) < impl_->last_tree_tokens.size())
                              ? impl_->last_tree_tokens[static_cast<size_t>(node)]
                              : 0;
  }
  const int max_kv_blocks = (impl_->max_kv_dim + 255) / 256;
  const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                  static_cast<unsigned>(impl_->spec.n_layer));
  if (impl_->kv_fmt == kern::gpu::kKvFmtQ4Fwht) {
    k_commit_kv_all_layers<kern::gpu::kKvFmtQ4Fwht><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
  } else if (impl_->kv_fmt == kern::gpu::kKvFmtInt8) {
    k_commit_kv_all_layers<kern::gpu::kKvFmtInt8><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
  } else {
    k_commit_kv_all_layers<kern::gpu::kKvFmtFp16><<<grid, 256, 0, impl_->compute_stream>>>(impl_->d_kv_commit_descs, cplan, K);
  }
  impl_->kv_pool.commit_tokens(0, cur_seq, std::span<const int32_t>(accepted_toks, static_cast<size_t>(K)));
  impl_->page_table_dirty = true;
  cur_seq += K;
  impl_->slot_max_seq_since_reset[0] = std::max(impl_->slot_max_seq_since_reset[0], cur_seq);
  impl_->stats.decode_tokens += accepted_nodes.size();
}

void HybridDenseEngine::configure_target_taps(std::span<const int32_t> layer_ids,
                                              PrefillTapCallback on_prefill_chunk) {
  if (tp2_impl_) { tp2_impl_->configure_target_taps(layer_ids, std::move(on_prefill_chunk)); return; }
  AXD_CU_CK(cudaSetDevice(impl_->cfg.device));
  const bool same_layers =
      (layer_ids.size() == impl_->tap_layer_ids.size()) &&
      std::equal(layer_ids.begin(), layer_ids.end(), impl_->tap_layer_ids.begin());
  impl_->on_prefill_tap_chunk = std::move(on_prefill_chunk);
  impl_->on_slot_prefill_tap_chunk = nullptr;
  if (same_layers && (layer_ids.empty() || impl_->d_tap_bf16 != nullptr)) {
    return;
  }
  impl_->clear_decode_graphs();
  impl_->tap_layer_ids.assign(layer_ids.begin(), layer_ids.end());
  if (impl_->tap_layer_ids.empty()) return;

  for (int32_t lid : impl_->tap_layer_ids) {
    if (lid < 0 || lid >= impl_->spec.n_layer) {
      vx::fail("HybridDenseEngine::configure_target_taps: layer_id {} out of [0, {})", lid, impl_->spec.n_layer);
    }
  }
  const size_t need_bytes = static_cast<size_t>(impl_->max_batch) *
                            impl_->tap_layer_ids.size() *
                            static_cast<size_t>(impl_->spec.n_embd) *
                            sizeof(uint16_t);
  if (need_bytes > impl_->d_tap_alloc_bytes) {
    if (impl_->d_tap_bf16) AXD_CU_CK(cudaFree(impl_->d_tap_bf16));
    impl_->d_tap_bf16 = nullptr;
    AXD_CU_CK(cudaMalloc(&impl_->d_tap_bf16, need_bytes));
    impl_->d_tap_alloc_bytes = need_bytes;
  }
}

void HybridDenseEngine::configure_target_taps_multi_slot(std::span<const int32_t> layer_ids,
                                                         MultiSlotPrefillTapCallback on_slot_prefill_chunk) {
  if (tp2_impl_) {
    tp2_impl_->configure_target_taps_multi_slot(layer_ids, std::move(on_slot_prefill_chunk));
    return;
  }
  configure_target_taps(layer_ids, nullptr);
  impl_->on_slot_prefill_tap_chunk = std::move(on_slot_prefill_chunk);
}

const uint16_t* HybridDenseEngine::tap_buffer_bf16() const {
  return tp2_impl_ ? tp2_impl_->tap_buffer_bf16() : impl_->d_tap_bf16;
}

const uint16_t* HybridDenseEngine::tap_buffer_bf16_rank(int rank) const {
  if (tp2_impl_) return tp2_impl_->tap_buffer_bf16_rank(rank);
  return (rank == 0) ? impl_->d_tap_bf16 : nullptr;
}

int HybridDenseEngine::tap_concat_dim() const {
  return tp2_impl_ ? tp2_impl_->tap_concat_dim() : (static_cast<int>(impl_->tap_layer_ids.size()) * impl_->spec.n_embd);
}

SharedHeadView HybridDenseEngine::shared_output_head() const {
  if (tp2_impl_) return tp2_impl_->shared_output_head();
  SharedHeadView v;
  v.d_weight = impl_->d_output_head;
  v.type = impl_->head_type;
  v.row_bytes = impl_->head_rb;
  v.n_vocab = impl_->spec.n_vocab;
  v.n_embd = impl_->spec.n_embd;
  v.fitq_sp = impl_->head_is_sp;
  v.vocab_offset = 0;
  v.local_rows = impl_->spec.n_vocab;
  return v;
}

SharedHeadView HybridDenseEngine::shared_output_head_shard(int rank) const {
  if (tp2_impl_) return tp2_impl_->shared_output_head_shard(rank);
  if (rank != 0) vx::fail("HybridDenseEngine::shared_output_head_shard: rank {} invalid on single-GPU engine", rank);
  return shared_output_head();
}

void HybridDenseEngine::dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const {
  if (tp2_impl_) { tp2_impl_->dequant_token_embedding(token_id, out_f32, scale); return; }
  if (token_id < 0 || token_id >= impl_->spec.n_vocab) {
    vx::fail("HybridDenseEngine::dequant_token_embedding: token_id {} out of [0, {})", token_id, impl_->spec.n_vocab);
  }
  vx::quant::dequant_row(impl_->embd_type,
                         impl_->h_token_embd.data() + static_cast<size_t>(token_id) * impl_->embd_rb,
                         impl_->spec.n_embd, out_f32);
  if (scale != 1.0f) {
    for (int i = 0; i < impl_->spec.n_embd; ++i) out_f32[i] *= scale;
  }
}

}  // namespace axd::engine
