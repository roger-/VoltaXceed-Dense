#include "engine/tp2_engine.h"
#include "engine/tp2_executor.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "core/error.h"
#include "kern/fitq_sp.cuh"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_tp2_nvlink.cuh"
#include "kern/gpu_vtq_sm70.cuh"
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

static __global__ void k_tp2_ll16_link_probe(uint4* __restrict__ peer_inbox,
                                             const uint4* __restrict__ my_inbox,
                                             uint4 send_pkt,
                                             uint4 expect_pkt,
                                             uint32_t* __restrict__ out_ok) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  kern::tp2::tp2_st_u4_vol(peer_inbox, send_pkt);
  const unsigned long long t_end = kern::tp2::tp2_gtime() + 150ull * 1000 * 1000;  // 150 ms max probe timeout
  uint4 rv{};
  uint32_t spins = 0;
  while ((rv = kern::tp2::tp2_ld_u4_vol(my_inbox)).w != expect_pkt.w) {
    if ((++spins & 4095u) == 0u && kern::tp2::tp2_gtime() > t_end) {
      *out_ok = 0u;
      return;
    }
  }
  *out_ok = (rv.x == expect_pkt.x && rv.y == expect_pkt.y &&
             rv.z == expect_pkt.z && rv.w == expect_pkt.w)
                ? 1u
                : 0u;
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
    cudaStream_t comm_stream = nullptr;
    cudaEvent_t ev_embd_raw_copied = nullptr;
    bool embd_raw_copy_pending = false;
    cudaEvent_t ev_pack_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_push_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_rx_free[2] = {nullptr, nullptr};
    bool rx_busy[2] = {false, false};
    bool tx_busy[2] = {false, false};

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

    // NVLink P2P LL16 ring + Multi-CTA deterministic row barriers + Double-Buffered Bulk Prefill P2P buffers
    uint4* d_ll16_inbox = nullptr;
    kern::tp2::Tp2RowBar* d_row_bars = nullptr;
    uint2* d_ll8_host_mapped = nullptr;
    void* d_bulk_tx[2] = {nullptr, nullptr};
    void* d_bulk_rx[2] = {nullptr, nullptr};
    float* h_bulk_pin = nullptr;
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
  int kv_fmt = kern::gpu::kKvFmtInt8;  // 0 = FP16, 1 = INT8, 2 = Q4-FWHT
  bool kv_int8 = true;
  bool p2p_active = false;
  bool keep_r0_full_head = false;
  int common_sm_count = 80;
  int max_batch = kPrefillChunkSize;
  int bulk_tile_rows = kern::tp2::kTp2BulkTileRows;
  size_t ll16_slot_stride_u4 = 0;
  size_t ll8_slot_stride_u2 = 0;
  uint2* h_ll8_shared = nullptr;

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

  RankState rk[2];
  std::unique_ptr<DualRankExecutor> exec;

  State(const ref::RawDenseWeights& rw, const plan::SplitPlan& sp, const EngineConfig& c)
      : spec(rw.spec), plan(sp), cfg(c) {
    if (cfg.tp_devices.size() != 2) {
      vx::fail("Tp2Impl: expected exactly 2 devices in EngineConfig::tp_devices (got {})", cfg.tp_devices.size());
    }
    if (cfg.tp_devices[0] == cfg.tp_devices[1]) {
      vx::fail("Tp2Impl: duplicate device {} in tp_devices", cfg.tp_devices[0]);
    }
    if (spec.n_layer > 511) {
      vx::fail("Tp2Impl: n_layer={} exceeds LL16 sync_id limit (511)", spec.n_layer);
    }

    rk[0].rank = 0;
    rk[0].dev = cfg.tp_devices[0];
    rk[1].rank = 1;
    rk[1].dev = cfg.tp_devices[1];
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

    // Initialize Dynamic Paged KV Pool for Global layers (`page_size = 16`):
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

    // Validate TP=2 Full-VRAM plan & tensor uniformity/bounds BEFORE touching GPU memory.
    if (plan.attn_layers_in_vram < spec.n_layer || plan.host_pinned_dma_bytes > 0 || plan.host_avx2_ram_bytes > 0) {
      vx::fail("Tp2Impl: TP=2 requires 100% Full-VRAM per GPU, but split plan requested host offload "
               "(attn_in_vram={}/{}, dma={:.2f} GiB, cpu={:.2f} GiB)",
               plan.attn_layers_in_vram, spec.n_layer,
               plan.host_pinned_dma_bytes / 1073741824.0,
               plan.host_avx2_ram_bytes / 1073741824.0);
    }
    if (!rw.output_head.ptr() || rw.output_head.nrows < spec.n_vocab || rw.output_head.ncols != spec.n_embd ||
        (!rw.output_head.data && rw.output_head.owned.size() < static_cast<size_t>(spec.n_vocab) * rw.output_head.row_bytes())) {
      vx::fail("Tp2Impl: output_head tensor missing or shape mismatch (nrows={} vs {}, ncols={} vs {})",
               rw.output_head.nrows, spec.n_vocab, rw.output_head.ncols, spec.n_embd);
    }
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      const auto& lw = rw.layers[l];
      if (ls.n_head < 2 || (ls.n_head % 2) != 0) {
        vx::fail("Tp2Impl: layer {} n_head={} must be even for TP=2", l, ls.n_head);
      }
      const int q_local = (ls.n_head / 2) * ls.head_dim;
      if (is_trellis128_type(lw.wo.type) && (q_local % 128) != 0) {
        vx::fail("Tp2Impl: layer {} q_local={} must be multiple of 128 for VTQ/FITQ Wo sharding", l, q_local);
      }
      const int ffn_unit = is_trellis128_type(lw.ffn_down.type) ? 128 : 32;
      if (ls.n_ff < 2 * ffn_unit || (ls.n_ff % ffn_unit) != 0) {
        vx::fail("Tp2Impl: layer {} n_ff={} must be >= {} and divisible by {} for TP=2",
                 l, ls.n_ff, 2 * ffn_unit, ffn_unit);
      }
      const uint32_t at = lw.wq.type;
      auto check_mat = [&](const char* tname, const ref::RawTensor& t, uint32_t exp_t, int exp_rows, int exp_cols) {
        const size_t exp_rb = vx::quant::row_bytes(exp_t, exp_cols);
        const size_t exp_b = static_cast<size_t>(exp_rows) * exp_rb;
        if (!t.ptr()) {
          vx::fail("Tp2Impl: layer {} missing required tensor '{}'", l, tname);
        }
        if (t.type != exp_t) {
          vx::fail("Tp2Impl: layer {} mixed quantization types are not supported in TP=2 ('{}' is {} != expected {})",
                   l, tname, vx::ggml_type_name(t.type), vx::ggml_type_name(exp_t));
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

    // Resolve effective TP link mode (explicit config / legacy flag) and activate bidirectional P2P if allowed.
    TpLinkMode eff_link = cfg.tp_link_mode;
    if (cfg.tp_force_host_link) {
      eff_link = TpLinkMode::Host;
    }
    p2p_active = prepare_tp2_p2p(rk[0].dev, rk[1].dev, eff_link);
    keep_r0_full_head = cfg.keep_full_head_on_rank0 || (cfg.keep_full_head_if_no_p2p && !p2p_active);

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
    {
      const uint64_t plan_spare = (plan.usable_vram_budget > plan.total_vram_used_bytes)
                                      ? (plan.usable_vram_budget - plan.total_vram_used_bytes)
                                      : 0ull;
      uint64_t live_spare = plan_spare;
      for (int r = 0; r < 2; ++r) {
        AXD_TP2_CK(cudaSetDevice(rk[r].dev));
        size_t live_free_b = 0, live_total_b = 0;
        if (cudaMemGetInfo(&live_free_b, &live_total_b) == cudaSuccess) {
          const uint64_t r_spare = (static_cast<uint64_t>(live_free_b) > plan.total_vram_used_bytes)
                                       ? (static_cast<uint64_t>(live_free_b) - plan.total_vram_used_bytes)
                                       : 0ull;
          live_spare = std::min(live_spare, r_spare);
        }
      }
      const uint64_t raw_spare = std::min(plan_spare, live_spare);
      const uint64_t extra_post_reserve =
          (cfg.reserved_vram_after_engine > plan.mmproj_vram_bytes)
              ? (cfg.reserved_vram_after_engine - plan.mmproj_vram_bytes)
              : 0ull;
      const uint64_t spare_vram = (raw_spare > extra_post_reserve) ? (raw_spare - extra_post_reserve) : 0ull;

      int pre_max_q = 0, pre_max_kv = 0, pre_max_ff = 0;
      bool pre_any_gate = false;
      for (const auto& ls : spec.layers) {
        const int ql = (ls.n_head / 2) * ls.head_dim;
        const bool kvs = (ls.n_head_kv >= 2) && (ls.n_head_kv % 2 == 0);
        const int nhkv_l = kvs ? (ls.n_head_kv / 2) : ls.n_head_kv;
        const int kvl = nhkv_l * ls.head_dim;
        const int ffl = (((ls.n_ff / 128) + 1) / 2) * 128;
        pre_max_q = std::max(pre_max_q, ql);
        pre_max_kv = std::max(pre_max_kv, kvl);
        pre_max_ff = std::max(pre_max_ff, ffl);
        if (ls.has_attn_gate) pre_any_gate = true;
      }
      AXD_TP2_CK(cudaSetDevice(rk[0].dev));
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
      if (wmma_preview) act_bytes_per_tok += static_cast<uint64_t>(pre_max_nb128) * 128ull * sizeof(__half);
      if (is_vtq_type(embd_type) && (spec.n_embd % 128 == 0)) act_bytes_per_tok += embd_rb;
      if (spec.ple_dim > 0 && rw.ple_table.ptr() != nullptr && !rw.ple_model_proj.empty()) {
        act_bytes_per_tok += (2ull * static_cast<uint64_t>(spec.n_layer) * static_cast<uint64_t>(spec.ple_dim) +
                              static_cast<uint64_t>(spec.ple_dim)) * sizeof(float);
      }
      if (cfg.lora_stack && !cfg.lora_stack->empty()) {
        act_bytes_per_tok += static_cast<uint64_t>(std::max(1, cfg.lora_stack->max_rank)) * sizeof(float);
      }
      const uint64_t tap_bytes_per_tok =
          (plan.drafter_vram_bytes > 0) ? (8ull * static_cast<uint64_t>(spec.n_embd) * sizeof(uint16_t)) : 0ull;
      const uint64_t extra_wmma_unpack =
          wmma_preview ? (static_cast<uint64_t>(pre_max_ff) * static_cast<uint64_t>(spec.n_embd) * sizeof(__half)) : 0ull;
      // `OPT-7` Tp2DeviceArena eliminates per-layer 2 MiB VMM rounding; 256 MiB cushion preserves full 4096 promotion.
      constexpr uint64_t kPromoteSafetyCushion = 256ull * 1024 * 1024;
      for (int cand : {4096, 2048, 1024}) {
        const int eff_cand = std::min({cand, max_batch_cap, std::max(kPrefillChunkSize, cfg.max_context)});
        if (eff_cand <= max_batch) continue;
        const uint64_t extra_toks = static_cast<uint64_t>(eff_cand - kPrefillChunkSize);
        uint64_t swa_extra_bytes = 0;
        for (const auto& ls : spec.layers) {
          if (!ls.is_sliding) continue;
          const int cur_alloc = plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, kPrefillChunkSize, kMaxSpecWindow);
          const int new_alloc = plan::compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, eff_cand, kMaxSpecWindow);
          if (new_alloc > cur_alloc) {
            const bool kvs = (ls.n_head_kv >= 2) && (ls.n_head_kv % 2 == 0);
            const int nhkv_l = kvs ? (ls.n_head_kv / 2) : ls.n_head_kv;
            const int kvl = nhkv_l * ls.head_dim;
            const size_t row_b = tp2_kv_row_bytes(kvl, kv_fmt);
            const size_t sc_b = (kv_fmt == kern::gpu::kKvFmtFp16) ? 0ull
                                                                  : (static_cast<size_t>(nhkv_l) * sizeof(__half));
            swa_extra_bytes += static_cast<uint64_t>(new_alloc - cur_alloc) * static_cast<uint64_t>(num_slots) * 2ull * (row_b + sc_b);
          }
        }
        const uint64_t need =
            swa_extra_bytes + extra_toks * (act_bytes_per_tok + tap_bytes_per_tok) +
            extra_wmma_unpack + kPromoteSafetyCushion;
        if (spare_vram >= need) {
          max_batch = eff_cand;
          break;
        }
      }
    }
    bulk_tile_rows = std::min(max_batch, kern::tp2::kTp2BulkTileRows);

    // Allocate shared mapped host LL8 ring if running without P2P.
    const size_t ll16_pkts_per_row = std::max(
        static_cast<size_t>((spec.n_embd + 2) / 3),
        static_cast<size_t>((spec.n_embd + 127) / 128) * static_cast<size_t>(kern::tp2::kTp2Ll16Fp32PktsPerBlk128));
    ll16_slot_stride_u4 = static_cast<size_t>(kMaxSpecWindow) * ll16_pkts_per_row;
    ll16_slot_stride_u4 = (ll16_slot_stride_u4 + 15ull) & ~size_t(15);
    ll8_slot_stride_u2 = (static_cast<size_t>(kMaxSpecWindow) * static_cast<size_t>(spec.n_embd) + 15ull) & ~size_t(15);
    if (!p2p_active) {
      const size_t ll8_bytes = static_cast<size_t>(kern::tp2::kTp2Slots) * 2ull * ll8_slot_stride_u2 * sizeof(uint2);
      AXD_TP2_CK(cudaSetDevice(rk[0].dev));
      AXD_TP2_CK(cudaHostAlloc(&h_ll8_shared, ll8_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(h_ll8_shared, 0, ll8_bytes);
    }

    exec = std::make_unique<DualRankExecutor>(rk[0].dev, rk[1].dev);

    // Parallel initialization & weight upload across both GPUs!
    const int v0 = (spec.n_vocab >= 8)
                       ? std::min(spec.n_vocab, ((spec.n_vocab / 2) + 7) & ~7)
                       : spec.n_vocab;
    const int v1 = spec.n_vocab - v0;

    exec->run_both([&](int r) {
      auto& rs = rk[r];
      AXD_TP2_CK(cudaDeviceGetAttribute(&rs.sm_count, cudaDevAttrMultiProcessorCount, rs.dev));
      if (rs.sm_count <= 0) rs.sm_count = 80;
      AXD_TP2_CK(cudaStreamCreateWithFlags(&rs.compute_stream, cudaStreamNonBlocking));
      AXD_TP2_CK(cudaStreamCreateWithFlags(&rs.comm_stream, cudaStreamNonBlocking));
      AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_embd_raw_copied, cudaEventDisableTiming));
      for (int p = 0; p < 2; ++p) {
        AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_pack_done[p], cudaEventDisableTiming));
        AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_push_done[p], cudaEventDisableTiming));
        AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_rx_free[p], cudaEventDisableTiming));
      }
      if (pf_prof_enabled || dec_prof_enabled) {
        AXD_TP2_CK(cudaEventCreate(&rs.pf_ev0));
        AXD_TP2_CK(cudaEventCreate(&rs.pf_ev1));
      }

      rs.use_wmma_fp16 = (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
                         (cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16());

      // Output norm & sharded LM head (`Rank 0` keeps full head when needed for single-GPU DFlash sharing!)
      rs.d_output_norm = upload_fp32_slice(rw.output_norm);
      rs.head_type = rw.output_head.type;
      rs.head_rb = rw.output_head.row_bytes();
      if (r == 0) {
        rs.head_vocab_off = 0;
        rs.head_local_rows = v0;
        rs.head_alloc_rows = keep_r0_full_head ? spec.n_vocab : v0;
        rs.d_output_head = upload_fitq_sp_matrix(
            rs.head_type, rw.output_head.ptr(), rs.head_alloc_rows, rs.head_rb, spec.n_embd, rs.head_is_sp);
      } else {
        rs.head_vocab_off = v0;
        rs.head_local_rows = v1;
        rs.head_alloc_rows = v1;
        if (v1 > 0) {
          rs.d_output_head = upload_fitq_sp_matrix(
              rs.head_type,
              rw.output_head.ptr() + static_cast<size_t>(v0) * rs.head_rb,
              v1, rs.head_rb, spec.n_embd, rs.head_is_sp);
        }
      }

      // Single-Slab Zero-VMM-Fragmentation Pre-Pass (`OPT-7`) per TP rank:
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        const auto& lw = rw.layers[l];
        const int nh_l = ls.n_head / 2;
        const bool kvs = (ls.n_head_kv >= 2) && (ls.n_head_kv % 2 == 0);
        const int nhkv_l = kvs ? (ls.n_head_kv / 2) : ls.n_head_kv;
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
        const size_t q_off_s = static_cast<size_t>(r * ql);
        const size_t kv_off_s = kvs ? static_cast<size_t>(r * kvl) : 0ull;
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
        const int ffn_unit = is_trellis128_type(ft) ? 128 : 32;
        const int tot_blks = ls.n_ff / ffn_unit;
        const int blk0 = (tot_blks + 1) / 2;
        const int blk1 = tot_blks - blk0;
        const int ff_l = (r == 0) ? (blk0 * ffn_unit) : (blk1 * ffn_unit);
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
        auto& rt = rs.layers[static_cast<size_t>(l)];

        rt.n_head_local = ls.n_head / 2;
        const bool kv_sharded = (ls.n_head_kv >= 2) && (ls.n_head_kv % 2 == 0);
        rt.n_head_kv_local = kv_sharded ? (ls.n_head_kv / 2) : ls.n_head_kv;
        rt.q_local = rt.n_head_local * ls.head_dim;
        rt.kv_local = rt.n_head_kv_local * ls.head_dim;
        const int q_off = r * rt.q_local;
        const int kv_off = kv_sharded ? (r * rt.kv_local) : 0;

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

        // Column-parallel Gate+Up & Row-parallel Down FFN sharding
        rt.ffn_type = lw.ffn_gate.type;
        const int ffn_unit = is_trellis128_type(rt.ffn_type) ? 128 : 32;
        const int tot_blks = ls.n_ff / ffn_unit;
        const int blk0 = (tot_blks + 1) / 2;
        const int blk1 = tot_blks - blk0;
        const int ff_off = (r == 0) ? 0 : (blk0 * ffn_unit);
        rt.ff_local = (r == 0) ? (blk0 * ffn_unit) : (blk1 * ffn_unit);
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

      // NVLink LL16 inbox & Double-Buffered Bulk Prefill P2P buffers (Row-Scaled FP16 / FP32)
      if (p2p_active) {
        const size_t ll16_bytes = static_cast<size_t>(kern::tp2::kTp2Slots) * ll16_slot_stride_u4 * sizeof(uint4);
        AXD_TP2_CK(cudaMalloc(&rs.d_ll16_inbox, ll16_bytes));
        AXD_TP2_CK(cudaMemset(rs.d_ll16_inbox, 0, ll16_bytes));
        const size_t bar_bytes = static_cast<size_t>(kMaxSpecWindow) * sizeof(kern::tp2::Tp2RowBar);
        AXD_TP2_CK(cudaMalloc(&rs.d_row_bars, bar_bytes));
        AXD_TP2_CK(cudaMemset(rs.d_row_bars, 0, bar_bytes));
      } else {
        AXD_TP2_CK(cudaHostGetDevicePointer(&rs.d_ll8_host_mapped, h_ll8_shared, 0));
      }
      const size_t bulk_fp32_bytes = static_cast<size_t>(bulk_tile_rows) * static_cast<size_t>(spec.n_embd) * sizeof(float);
      const size_t bulk_fp16_bytes = static_cast<size_t>(bulk_tile_rows) *
                                     (static_cast<size_t>(spec.n_embd) * sizeof(__half) + sizeof(float));
      for (int p = 0; p < 2; ++p) {
        AXD_TP2_CK(cudaMalloc(&rs.d_bulk_tx[p], std::max(bulk_fp16_bytes, size_t(64)) + 64));
        AXD_TP2_CK(cudaMalloc(&rs.d_bulk_rx[p], std::max(bulk_fp32_bytes, bulk_fp16_bytes) + 64));
      }
      if (!p2p_active) {
        AXD_TP2_CK(cudaMallocHost(&rs.h_bulk_pin, bulk_fp32_bytes));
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
            const uint64_t post_init_reserve =
                (r == 0) ? (plan.drafter_vram_bytes + std::max(plan.mmproj_vram_bytes, cfg.reserved_vram_after_engine)) : 0ull;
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

    common_sm_count = std::max(1, std::min(rk[0].sm_count, rk[1].sm_count));

    cudaDeviceProp p0{}, p1{};
    (void)cudaGetDeviceProperties(&p0, rk[0].dev);
    (void)cudaGetDeviceProperties(&p1, rk[1].dev);
    const char* kv_str = (kv_fmt == kern::gpu::kKvFmtQ4Fwht) ? "Q4-FWHT" : (kv_int8 ? "INT8" : "FP16");
    std::printf("[TP=2] dev0=%d (%s) <-> dev1=%d (%s) | link=%s | max_batch=%d | slots=%d | kv=%s (paged pool=%d tok) | head_shard=[%d, %d]%s%s%s\n",
                rk[0].dev, p0.name, rk[1].dev, p1.name,
                p2p_active ? "NVLink/P2P-LL16" : "Host-LL8",
                max_batch, num_slots, kv_str, total_global_blocks * kKvPageSize,
                rk[0].head_local_rows, rk[1].head_local_rows,
                keep_r0_full_head ? " (rank0 full head for DFlash)" : "",
                has_ple ? " | PLE" : "",
                has_lora ? " | LoRA" : "");
  }

  void clear_decode_graphs() {
    exec->run_both([&](int r) {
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
          "NVLink_AR_Attn", "PostNorm+Res", "FFNNorm+Rot", "GateUp_Lin",
          "SwiGLU+Rot", "Down_Lin", "NVLink_AR_FFN", "LMHead_Lin", "Argmax/Top20"};
      double sum_ms = 0.0;
      for (int i = 0; i < 17; ++i) sum_ms += rk[0].dec_prof_ms[i];
      std::fprintf(stderr, "[TP2-DEC-PROF] steps=%d last_M=%d rank0_avg=%.3f ms/step (sum=%.1f ms):\n",
                   dec_prof_steps, dec_prof_last_m, sum_ms / dec_prof_steps, sum_ms);
      for (int i = 0; i < 17; ++i) {
        std::fprintf(stderr, "  %-15s %7.3f ms/step (%5.1f%%)\n", names[i],
                     rk[0].dec_prof_ms[i] / dec_prof_steps,
                     sum_ms > 0.0 ? (100.0 * rk[0].dec_prof_ms[i] / sum_ms) : 0.0);
      }
    }

    if (exec) {
      clear_decode_graphs();
      exec->run_both([&](int r) {
        auto& rs = rk[r];
        if (rs.compute_stream) (void)cudaStreamSynchronize(rs.compute_stream);
        if (rs.comm_stream) (void)cudaStreamSynchronize(rs.comm_stream);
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
        cf(rs.d_ll16_inbox); cf(rs.d_row_bars); cf(rs.d_bulk_tx[0]); cf(rs.d_bulk_tx[1]); cf(rs.d_bulk_rx[0]); cf(rs.d_bulk_rx[1]); cf(rs.d_timeout_flag);
        cf(rs.d_tap_bf16); cf(rs.d_embd_raw_stage); cf(rs.d_step_meta);
        chf(rs.h_bulk_pin); chf(rs.h_timeout_pin); chf(rs.h_embd_raw_pin); chf(rs.h_embd_stage_pin);
        chf(rs.h_argmax_pin); chf(rs.h_argmax_val_pin);
        chf(rs.h_top20_val_pin); chf(rs.h_top20_idx_pin); chf(rs.h_logits_pin); chf(rs.h_step_meta_pin);
        if (rs.ev_embd_raw_copied) (void)cudaEventDestroy(rs.ev_embd_raw_copied);
        for (int p = 0; p < 2; ++p) {
          if (rs.ev_pack_done[p]) (void)cudaEventDestroy(rs.ev_pack_done[p]);
          if (rs.ev_push_done[p]) (void)cudaEventDestroy(rs.ev_push_done[p]);
          if (rs.ev_rx_free[p]) (void)cudaEventDestroy(rs.ev_rx_free[p]);
        }
        if (rs.pf_ev0) (void)cudaEventDestroy(rs.pf_ev0);
        if (rs.pf_ev1) (void)cudaEventDestroy(rs.pf_ev1);
        if (rs.comm_stream) (void)cudaStreamDestroy(rs.comm_stream);
        if (rs.compute_stream) (void)cudaStreamDestroy(rs.compute_stream);
      });
      exec.reset();
    }
    if (h_page_tables_pin) {
      (void)cudaSetDevice(rk[0].dev);
      (void)cudaFreeHost(h_page_tables_pin);
      h_page_tables_pin = nullptr;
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

  // Symmetric 2-GPU AllReduce called from inside `exec->run_both`:
  //   - Decode / SpecTree (`M <= kMaxSpecWindow` & `use_ll16`): zero-fence NVLink LL16 (or mapped host LL8), 100% CUDA Graph safe!
  //   - Bulk Prefill (`M > kMaxSpecWindow` or `!use_ll16`): bidirectional NVLink DMA `cudaMemcpyPeerAsync` (or pinned host staging).
  void allreduce_tp2(int r, float* d_buf, float* d_res_x_opt, int M, int sync_id, bool use_ll16) {
    auto& rs = rk[r];
    auto& pr = rk[1 - r];
    const int total = M * spec.n_embd;
    if (use_ll16) {
      if (p2p_active) {
        kern::tp2::launch_tp2_ll16_allreduce(
            rs.compute_stream, d_buf, d_res_x_opt, total,
            pr.d_ll16_inbox, rs.d_ll16_inbox, ll16_slot_stride_u4,
            &rs.d_step_meta->tp_epoch, sync_id, common_sm_count, rs.d_timeout_flag);
      } else {
        kern::tp2::launch_tp2_ll8_host_allreduce(
            rs.compute_stream, d_buf, d_res_x_opt, total,
            rs.d_ll8_host_mapped, ll8_slot_stride_u2, r,
            &rs.d_step_meta->tp_epoch, sync_id, common_sm_count, rs.d_timeout_flag);
      }
      return;
    }

    // Bulk Prefill fallback tiled bidirectional P2P AllReduce (race-free push protocol using slot 0).
    for (int row0 = 0; row0 < M; row0 += bulk_tile_rows) {
      const int n_rows = std::min(bulk_tile_rows, M - row0);
      const size_t elem_off = static_cast<size_t>(row0) * static_cast<size_t>(spec.n_embd);
      const int elems = n_rows * spec.n_embd;
      const size_t bytes = static_cast<size_t>(elems) * sizeof(float);

      if (pr.rx_busy[0]) {
        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_rx_free[0], 0));
      }
      if (p2p_active) {
        AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[0], pr.dev, d_buf + elem_off, rs.dev, bytes, rs.compute_stream));
      } else {
        AXD_TP2_CK(cudaMemcpyAsync(rs.h_bulk_pin, d_buf + elem_off, bytes, cudaMemcpyDeviceToHost, rs.compute_stream));
      }
      AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[0], rs.compute_stream));
      exec->host_barrier(r);

      AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push_done[0], 0));
      if (!p2p_active) {
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_bulk_rx[0], pr.h_bulk_pin, bytes, cudaMemcpyHostToDevice, rs.compute_stream));
      }
      kern::tp2::launch_tp2_vec_add_f32(
          rs.compute_stream, d_buf + elem_off, static_cast<const float*>(rs.d_bulk_rx[0]),
          d_res_x_opt ? (d_res_x_opt + elem_off) : nullptr, elems);
      AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[0], rs.compute_stream));
      rs.rx_busy[0] = true;
      exec->host_barrier(r);
    }
  }

  // FUSED 2-GPU NVLink AllReduce + PostNorm + Residual + Optional BF16 Tap + NextRMSNorm + FWHT-128/2x64:
  //   - Decode / Verify (`use_ll16`): single Volta SMEM kernel (100% FP32 exact, 100% CUDA Graph safe!).
  //   - Bulk Prefill (`!use_ll16`): double-buffered `comm_stream` Row-Scaled FP16 (or FP32 in exact mode)
  //     overlapped with fused `AddPeer + PostNorm + Res + Tap + NextRMSNorm + FWHT` on `compute_stream`!
  bool can_fuse_allreduce(int /*r*/, int M, bool use_ll16) const {
    if (!p2p_active || (spec.n_embd % 128 != 0) || spec.n_embd > kern::tp2::kTp2MaxFusedSmemDim) return false;
    if (use_ll16 && M > common_sm_count) return false;
    return true;
  }

  void allreduce_fused_tp2(int r, const float* d_sub, int M, int sync_id, bool use_ll16,
                           const float* post_w, float post_eps, const float* layer_scalar,
                           bool do_next_rot, const float* next_w, float next_eps, bool next_vtq_r64,
                           uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
    auto& rs = rk[r];
    auto& pr = rk[1 - r];
    const int D = spec.n_embd;
    const bool need_xq = !skip_int8_xq(r);
    auto* xq_ptr = need_xq ? rs.d_xq : nullptr;
    auto* xrot_ptr = cfg.exact_fp32_fitq ? rs.d_x_rot : nullptr;
    auto* xsum_ptr = cfg.exact_fp32_fitq ? rs.d_x_sum : nullptr;
    auto* xf16_ptr = rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr;

    if (use_ll16) {
      static const bool force_ll16_1cta = []() {
        const char* e = std::getenv("VXD_TP_LL16_1CTA");
        return e && e[0] == '1';
      }();
      static const bool force_ll16_fp32 = []() {
        const char* e = std::getenv("VXD_TP_LL16_FP32");
        return e && e[0] == '1';
      }();
      if (!force_ll16_1cta && rs.d_row_bars != nullptr) {
        const bool use_bf16 = (!cfg.exact_fp32_fitq) && (!force_ll16_fp32);
        kern::tp2::launch_tp2_ll16_multi_cta_fused_norm_rot128(
            rs.compute_stream, use_bf16, d_sub, rs.d_x, M, D, common_sm_count,
            pr.d_ll16_inbox, rs.d_ll16_inbox, ll16_slot_stride_u4, rs.d_row_bars,
            &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps);
      } else {
        kern::tp2::launch_tp2_ll16_allreduce_fused_norm_rot128(
            rs.compute_stream, d_sub, rs.d_x, M, D,
            pr.d_ll16_inbox, rs.d_ll16_inbox, ll16_slot_stride_u4,
            &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps);
      }
      return;
    }

    // Bulk Prefill: Double-Buffered `comm_stream` Row-Scaled FP16 (50% NVLink traffic, full FP32 exponent range!)
    // overlapped with Fused `AddPeer + PostNorm + Res + Tap + NextRMSNorm + FWHT` on `compute_stream`.
    const bool peer_fp16 = !cfg.exact_fp32_fitq;
    const int n_tiles = (M + bulk_tile_rows - 1) / bulk_tile_rows;

    auto enqueue_pack_and_push = [&](int t) {
      const int pp = t & 1;
      const int row0 = t * bulk_tile_rows;
      const int n_rows = std::min(bulk_tile_rows, M - row0);
      const float* sub_tile = d_sub + static_cast<size_t>(row0) * D;
      if (peer_fp16) {
        if (rs.tx_busy[pp]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp], 0));
        }
        __half* tx_h16 = static_cast<__half*>(rs.d_bulk_tx[pp]);
        float* tx_sc = reinterpret_cast<float*>(tx_h16 + static_cast<size_t>(n_rows) * D);
        kern::tp2::launch_tp2_pack_row_fp16(rs.compute_stream, sub_tile, n_rows, D, tx_h16, tx_sc);
        AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));
        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_stream, rs.ev_pack_done[pp], 0));
        if (pr.rx_busy[pp]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_stream, pr.ev_rx_free[pp], 0));
        }
        const size_t bytes = static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float));
        AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[pp], pr.dev, rs.d_bulk_tx[pp], rs.dev, bytes, rs.comm_stream));
        AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp], rs.comm_stream));
        rs.tx_busy[pp] = true;
      } else {
        AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));
        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_stream, rs.ev_pack_done[pp], 0));
        if (pr.rx_busy[pp]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_stream, pr.ev_rx_free[pp], 0));
        }
        const size_t bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float);
        AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[pp], pr.dev, sub_tile, rs.dev, bytes, rs.comm_stream));
        AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp], rs.comm_stream));
        rs.tx_busy[pp] = true;
      }
    };

    // Kick off tile 0 pack + push immediately before entering the double-buffered loop.
    enqueue_pack_and_push(0);

    for (int t = 0; t < n_tiles; ++t) {
      const int pp = t & 1;
      const int row0 = t * bulk_tile_rows;
      const int n_rows = std::min(bulk_tile_rows, M - row0);

      // Ensure peer has recorded `pr.ev_push_done[pp]` (and `pr.ev_rx_free[nxt]` from previous step).
      exec->host_barrier(r);

      // Start tile `t + 1` pack + NVLink push on `comm_stream` BEFORE processing tile `t`!
      if (t + 1 < n_tiles) {
        enqueue_pack_and_push(t + 1);
      }

      AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push_done[pp], 0));
      const void* local_tile = peer_fp16
                                   ? rs.d_bulk_tx[pp]
                                   : static_cast<const void*>(d_sub + static_cast<size_t>(row0) * D);
      const float* local_sc = peer_fp16
                                  ? reinterpret_cast<const float*>(
                                        static_cast<const __half*>(rs.d_bulk_tx[pp]) + static_cast<size_t>(n_rows) * D)
                                  : nullptr;
      const float* peer_sc = peer_fp16
                                 ? reinterpret_cast<const float*>(
                                       static_cast<const __half*>(rs.d_bulk_rx[pp]) + static_cast<size_t>(n_rows) * D)
                                 : nullptr;
      kern::tp2::launch_tp2_bulk_add_fused_norm_rot128(
          rs.compute_stream, peer_fp16,
          local_tile, local_sc, rs.d_bulk_rx[pp], peer_sc,
          rs.d_x + static_cast<size_t>(row0) * D, row0, n_rows, D,
          post_w, post_eps, layer_scalar,
          do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
          xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
          d_tap_bf16_opt, tap_slot, num_taps);
      AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[pp], rs.compute_stream));
      rs.rx_busy[pp] = true;
      if (!peer_fp16) {
        // Ensure `comm_stream` finished reading `d_sub` before returning to next sublayer.
        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp], 0));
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

    // Ensure both sharded argmax ranks compute values in the exact same scale (raw vs scaled/softcapped).
    const bool both_v_mult4 = ((rk[0].head_local_rows & 3) == 0) && ((rk[1].head_local_rows & 3) == 0);
    const bool need_scaled_logits = need_host_logits || !both_v_mult4;

    ++tp_epoch;
    if ((tp_epoch & 0x3FFFFFu) == 0u) tp_epoch = 1u;
    const uint32_t cur_epoch = tp_epoch;

    const bool gpu_vtq_deq_global = can_gpu_dequant_vtq_embd(0) && can_gpu_dequant_vtq_embd(1);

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

    // Decide graph action ONCE before parallel launch so Rank 0 and Rank 1 ALWAYS take the identical path!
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
        rk[0].decode_graphs.push_back(Tp2GraphEntry{gkey, 0, nullptr});
        rk[1].decode_graphs.push_back(Tp2GraphEntry{gkey, 0, nullptr});
        graph_idx = static_cast<int>(rk[0].decode_graphs.size() - 1);
      }
      if (graph_idx >= 0) {
        auto& e0 = rk[0].decode_graphs[static_cast<size_t>(graph_idx)];
        auto& e1 = rk[1].decode_graphs[static_cast<size_t>(graph_idx)];
        if (e0.exec != nullptr && e1.exec != nullptr) {
          action = GraphAction::Replay;
        } else if (e0.seen == 0) {
          e0.seen = 1;
          e1.seen = 1;
          action = GraphAction::Eager;
        } else {
          action = GraphAction::CaptureAndLaunch;
        }
      }
    }

    std::atomic<bool> capture_failed{false};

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
          if (fetch.logits_out && rs.h_logits_pin) {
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
        if (!timed_out_r && !skip_lm_head && fetch.logits_out && rs.h_logits_pin && rs.head_local_rows > 0) {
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
    const uint32_t t0 = rk[0].h_timeout_pin ? *rk[0].h_timeout_pin : 0u;
    const uint32_t t1 = rk[1].h_timeout_pin ? *rk[1].h_timeout_pin : 0u;
    if (t0 == 0u && t1 == 0u) return;
    // Wait until all work on both compute and comm streams has quiesced on BOTH GPUs before resetting shared state.
    exec->run_both([&](int r) {
      if (rk[r].compute_stream) (void)cudaStreamSynchronize(rk[r].compute_stream);
      if (rk[r].comm_stream) (void)cudaStreamSynchronize(rk[r].comm_stream);
    });
    clear_decode_graphs();
    if (h_ll8_shared != nullptr) {
      const size_t ll8_bytes =
          static_cast<size_t>(kern::tp2::kTp2Slots) * 2ull * ll8_slot_stride_u2 * sizeof(uint2);
      std::memset(h_ll8_shared, 0, ll8_bytes);
    }
    exec->run_both([&](int r) {
      auto& rs = rk[r];
      if (rs.d_row_bars) {
        const size_t bar_bytes = static_cast<size_t>(kMaxSpecWindow) * sizeof(kern::tp2::Tp2RowBar);
        (void)cudaMemsetAsync(rs.d_row_bars, 0, bar_bytes, rs.compute_stream);
      }
      if (rs.d_ll16_inbox) {
        const size_t ll16_bytes =
            static_cast<size_t>(kern::tp2::kTp2Slots) * ll16_slot_stride_u4 * sizeof(uint4);
        (void)cudaMemsetAsync(rs.d_ll16_inbox, 0, ll16_bytes, rs.compute_stream);
      }
      if (rs.d_timeout_flag) {
        (void)cudaMemsetAsync(rs.d_timeout_flag, 0, sizeof(uint32_t), rs.compute_stream);
      }
      if (rs.compute_stream) (void)cudaStreamSynchronize(rs.compute_stream);
      if (rs.h_timeout_pin) *rs.h_timeout_pin = 0u;
      rs.embd_raw_copy_pending = false;
    });
    std::fill(slot_seq_len.begin(), slot_seq_len.end(), 0);
    std::fill(slot_max_seq_since_reset.begin(), slot_max_seq_since_reset.end(), 0);
    std::fill(slot_swa_valid_from.begin(), slot_swa_valid_from.end(), 0);
    kv_pool.reset_all();
    page_table_dirty = true;
    last_tree_m = 0;
    vx::fail("Tp2Impl::{}: NVLink/LL16 peer wait timed out (rank0={}, rank1={}); "
             "row barriers, inboxes, KV state, and decode graphs reset",
             caller, t0, t1);
  }

  void merge_sharded_argmax(int M, int32_t* out_argmax) const {
    const int v0 = rk[0].head_local_rows;
    const int v1 = rk[1].head_local_rows;
    for (int m = 0; m < M; ++m) {
      const float val0 = rk[0].h_argmax_val_pin[m];
      const int32_t id0 = rk[0].h_argmax_pin[m];
      if (v1 <= 0) {
        out_argmax[m] = id0;
      } else {
        const float val1 = rk[1].h_argmax_val_pin[m];
        const int32_t id1 = v0 + rk[1].h_argmax_pin[m];
        out_argmax[m] = (val1 > val0) ? id1 : id0;
      }
    }
  }

  void merge_sharded_top20(int M, Top20Row* top20_out, int32_t* argmax_out) const {
    const int v0 = rk[0].head_local_rows;
    const int v1 = rk[1].head_local_rows;
    constexpr int K = Top20Row::kK;
    for (int m = 0; m < M; ++m) {
      const float* val0 = rk[0].h_top20_val_pin + static_cast<size_t>(m) * K;
      const int32_t* idx0 = rk[0].h_top20_idx_pin + static_cast<size_t>(m) * K;
      const float* val1 = rk[1].h_top20_val_pin + static_cast<size_t>(m) * K;
      const int32_t* idx1 = rk[1].h_top20_idx_pin + static_cast<size_t>(m) * K;
      int p0 = 0, p1 = 0;
      for (int k = 0; k < K; ++k) {
        const bool has0 = (p0 < K) && (idx0[p0] >= 0);
        const bool has1 = (v1 > 0) && (p1 < K) && (idx1[p1] >= 0);
        if (has0 && (!has1 || val0[p0] >= val1[p1])) {
          top20_out[m].vals[k] = val0[p0];
          top20_out[m].ids[k] = idx0[p0];
          ++p0;
        } else if (has1) {
          top20_out[m].vals[k] = val1[p1];
          top20_out[m].ids[k] = v0 + idx1[p1];
          ++p1;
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
int HybridDenseEngine::Tp2Impl::peer_device_id() const { return st->rk[1].dev; }
bool HybridDenseEngine::Tp2Impl::p2p_active() const { return st->p2p_active; }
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
  if (same_layers && (layer_ids.empty() || (st->rk[0].d_tap_bf16 != nullptr && st->rk[1].d_tap_bf16 != nullptr))) {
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
  return (rank == 0 || rank == 1) ? st->rk[rank].d_tap_bf16 : nullptr;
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
  if (rank != 0 && rank != 1) {
    vx::fail("Tp2Impl::shared_output_head_shard: invalid rank {}", rank);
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

bool prepare_tp2_p2p(int dev0, int dev1, TpLinkMode link_mode) {
  TpLinkMode eff = link_mode;
  if (eff == TpLinkMode::Auto) {
    if (const char* env_link = std::getenv("VXD_TP_LINK"); env_link && env_link[0] != '\0') {
      if (std::strcmp(env_link, "host") == 0) eff = TpLinkMode::Host;
      else if (std::strcmp(env_link, "p2p") == 0) eff = TpLinkMode::P2P;
    }
  }
  if (eff == TpLinkMode::Host) return false;
  if (dev0 < 0 || dev1 < 0 || dev0 == dev1) {
    if (eff == TpLinkMode::P2P) {
      vx::fail("TP=2: --tp-link p2p requires two distinct valid CUDA devices (got {}, {})", dev0, dev1);
    }
    return false;
  }

  int orig_dev = 0;
  const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
  if (!have_orig) (void)cudaGetLastError();

  int can01 = 0, can10 = 0;
  const cudaError_t q01 = cudaDeviceCanAccessPeer(&can01, dev0, dev1);
  const cudaError_t q10 = cudaDeviceCanAccessPeer(&can10, dev1, dev0);
  if (q01 != cudaSuccess || q10 != cudaSuccess) {
    (void)cudaGetLastError();
    if (have_orig) {
      (void)cudaSetDevice(orig_dev);
      (void)cudaGetLastError();
    }
    if (eff == TpLinkMode::P2P) {
      vx::fail("TP=2: --tp-link p2p failed querying cudaDeviceCanAccessPeer({}, {})", dev0, dev1);
    }
    return false;
  }

  int nat01 = 0, nat10 = 0;
  const bool have_native_atomic =
      (cudaDeviceGetP2PAttribute(&nat01, cudaDevP2PAttrNativeAtomicSupported, dev0, dev1) == cudaSuccess &&
       cudaDeviceGetP2PAttribute(&nat10, cudaDevP2PAttrNativeAtomicSupported, dev1, dev0) == cudaSuccess &&
       nat01 != 0 && nat10 != 0);
  if (!have_native_atomic) (void)cudaGetLastError();

  // In Auto mode, require bidirectional native P2P atomics (`NVLink` / coherent switch) before enabling
  // zero-fence `LL16` peer spin-polling: cross-root-complex PCIe `NODE` topologies (e.g., AMD EPYC) report
  // `canAccessPeer=1` with `NativeAtomicSupported=0` and deadlock posted-write/poll credits under multi-SM LL16.
  const bool allow_p2p_probe = (can01 != 0 && can10 != 0) && (eff == TpLinkMode::P2P || have_native_atomic);

  bool p2p_active = false;
  if (allow_p2p_probe) {
    auto enable_peer = [](int src, int dst, bool& newly_enabled) -> bool {
      newly_enabled = false;
      if (cudaSetDevice(src) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      const cudaError_t st = cudaDeviceEnablePeerAccess(dst, 0);
      if (st == cudaSuccess) {
        newly_enabled = true;
        return true;
      }
      if (st == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
        return true;
      }
      (void)cudaGetLastError();
      return false;
    };
    bool new01 = false, new10 = false;
    const bool ok01 = enable_peer(dev0, dev1, new01);
    const bool ok10 = ok01 ? enable_peer(dev1, dev0, new10) : false;
    if (ok01 && ok10) {
      // Live bidirectional 16-byte `st.volatile`/`ld.volatile` LL16 probe (cached per ordered pair, <0.5 ms on NVLink,
      // <=150 ms clean rejection on AMD EPYC/PCIe `NODE` topologies where `cudaDeviceCanAccessPeer` lies about BAR1 MMIO!).
      auto probe_ll16_pair = [](int d0, int d1) -> bool {
        static std::mutex cache_mu;
        static std::vector<std::tuple<int, int, bool>> cache;
        {
          std::lock_guard<std::mutex> lk(cache_mu);
          for (const auto& [a, b, res] : cache) {
            if ((a == d0 && b == d1) || (a == d1 && b == d0)) return res;
          }
        }
        uint4* in0 = nullptr;
        uint4* in1 = nullptr;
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
            cudaMalloc(&in0, sizeof(uint4)) == cudaSuccess &&
            cudaMalloc(&ok0, sizeof(uint32_t)) == cudaSuccess &&
            cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking) == cudaSuccess &&
            cudaMemsetAsync(in0, 0, sizeof(uint4), s0) == cudaSuccess &&
            cudaMemsetAsync(ok0, 0, sizeof(uint32_t), s0) == cudaSuccess &&
            cudaStreamSynchronize(s0) == cudaSuccess &&
            cudaSetDevice(d1) == cudaSuccess &&
            cudaMalloc(&in1, sizeof(uint4)) == cudaSuccess &&
            cudaMalloc(&ok1, sizeof(uint32_t)) == cudaSuccess &&
            cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) == cudaSuccess &&
            cudaMemsetAsync(in1, 0, sizeof(uint4), s1) == cudaSuccess &&
            cudaMemsetAsync(ok1, 0, sizeof(uint32_t), s1) == cudaSuccess &&
            cudaStreamSynchronize(s1) == cudaSuccess) {
          const uint32_t seq01 = 0x56584401u;
          const uint32_t seq10 = 0x56584402u;
          const uint4 pkt01 = make_uint4(0x11223344u, 0x55667788u, 0x99AABBCCu, seq01);
          const uint4 pkt10 = make_uint4(0x22334455u, 0x66778899u, 0xAABBCCDDu, seq10);
          (void)cudaSetDevice(d0);
          k_tp2_ll16_link_probe<<<1, 1, 0, s0>>>(in1, in0, pkt01, pkt10, ok0);
          (void)cudaSetDevice(d1);
          k_tp2_ll16_link_probe<<<1, 1, 0, s1>>>(in0, in1, pkt10, pkt01, ok1);
          uint32_t h_ok0 = 0u, h_ok1 = 0u;
          const bool sync0 = (cudaSetDevice(d0) == cudaSuccess && cudaStreamSynchronize(s0) == cudaSuccess &&
                              cudaMemcpy(&h_ok0, ok0, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
          const bool sync1 = (cudaSetDevice(d1) == cudaSuccess && cudaStreamSynchronize(s1) == cudaSuccess &&
                              cudaMemcpy(&h_ok1, ok1, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
          verified = sync0 && sync1 && (h_ok0 == 1u) && (h_ok1 == 1u);
        }
        cleanup();
        {
          std::lock_guard<std::mutex> lk(cache_mu);
          cache.emplace_back(d0, d1, verified);
        }
        return verified;
      };
      if (probe_ll16_pair(dev0, dev1)) {
        p2p_active = true;
      } else {
        if (new01 && cudaSetDevice(dev0) == cudaSuccess) (void)cudaDeviceDisablePeerAccess(dev1);
        if (new10 && cudaSetDevice(dev1) == cudaSuccess) (void)cudaDeviceDisablePeerAccess(dev0);
        (void)cudaGetLastError();
      }
    } else if (new01) {
      if (cudaSetDevice(dev0) == cudaSuccess) {
        (void)cudaDeviceDisablePeerAccess(dev1);
      }
      (void)cudaGetLastError();
    }
  }

  if (have_orig) {
    (void)cudaSetDevice(orig_dev);
    (void)cudaGetLastError();
  }

  if (eff == TpLinkMode::P2P && !p2p_active) {
    vx::fail("TP=2: --tp-link p2p requested, but CUDA P2P/NVLink between devices {} and {} could not be enabled "
             "(canAccessPeer={}/{})",
             dev0, dev1, can01, can10);
  }
  return p2p_active;
}

}  // namespace axd::engine
