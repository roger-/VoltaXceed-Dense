#pragma once
// Volta `sm_70` Multi-GPU (`W in {2, 4}`) Tensor-Parallel AllReduce Primitives for VoltaXceed-Dense (`vxd`).
//
// Three hardware-specialized communication transports (all 100% PTX 6.0+ MCM sound & CUDA Graph safe):
//   1. NVLink Full-Mesh TORQ (`NvLinkTorq`, W in {2, 4}):
//      - Thread-Owned Coalesced Release-Acquire (`st.relaxed.sys.u64` payload -> single `st.release.sys.u32` flag
//        per thread per peer -> `ld.acquire.sys.u32` poll -> `ld.relaxed.sys.u64` read).
//      - 100% coalesced 128B NVLink bursts, 1-hop simultaneous fan-out across all `N_PEERS in {1, 3}` NV2 links,
//        zero packet tearing, canonical global rank accumulation `0 -> 1 -> ... -> W-1` (bit-identical across all ranks!).
//      - Fused single-kernel `k_tpn_torq_multi_cta_fused_norm_rot128`: AllReduce -> PostNorm -> Residual ->
//        LayerScalar -> Optional BF16 Tap -> NextRMSNorm -> In-Register FWHT-128/2x64 straight through Volta SMEM.
//   2. PCIe Direct P2P & Mapped-Host Tear-Free Scalar-u64 LL8 (`PcieP2pLl8` & `HostMailboxLl8`, W in {2, 4}):
//      - Single aligned 64-bit scalar `uint64_t` packets (`{payload32, seq32}`) via `st/ld.relaxed.sys.global.u64`:
//        single-copy atomic (100% tear-free on PCIe BAR1 & x86-64 RAM) with ZERO per-packet release fence stalls
//        so PCIe write-combining emits full 128B/256B burst TLPs!
//      - `USE_F16=true` packs `2x FP16 + seq` per 8B packet (`2x` less PCIe traffic than FP32 LL8!).
//      - `IS_HOST=true` writes ONCE to local host TX mailbox (instead of `3x` on PCIe 4-GPU!) and polls peers from CPU LLC.
//      - Fully fused `k_tpn_ll8_fused_norm_rot128` eliminates `104..160` separate norm/FWHT launches per step on PCIe!
//      - CTA-capped via `VXD_TP_HOST_CTAS` / `VXD_TP_PCIE_CTAS` to saturate PCIe without exhausting read credits.
//   3. Bulk Chunked Prefill (`M > 32`):
//      - P2P (`NvLinkTorq` / `PcieP2pLl8`): Row-Scaled FP16 (`2.0006 B/elem`) multi-stream parallel `cudaMemcpyPeerAsync`
//        across all `N_PEERS` peers overlapped with fused `k_tpn_bulk_add_fused_norm_rot128<PEER_FP16, N_PEERS>`.
//      - Non-P2P Host (`HostMailboxLl8`): Row-Scaled FP16 D2H -> `W`-thread parallel AVX2-F16C canonical host sum into
//        ONE shared pinned broadcast buffer -> Row-Scaled FP16 H2D (`4x` less PCIe bytes on TP=4!) ->
//        fused `k_tpn_bulk_unpack_fused_norm_rot128<IS_FP16>`.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "kern/gpu_fitq_sm86.cuh"

namespace axd::kern::tp2 {

inline constexpr int kTp2Slots = 4;
inline constexpr int kMaxTpPeers = 3;
inline constexpr int kTp2MaxLl16Rows = 32;
inline constexpr int kTp2BulkTileRows = 512;
inline constexpr int kTp2MaxFusedSmemDim = 16384;
inline constexpr int kTp2MaxRowCtas = 16;
inline constexpr int kTp2Ll16Fp32PktsPerBlk128 = 43;  // ceil(128 / 3)
inline constexpr int kTp2Ll16Bf16PktsPerBlk128 = 22;  // ceil(128 / 6)
inline constexpr int kTpMaxTorqElemGrid = 64;  // 64 * 256 = 16384 <= 32 * 16 * 128 = 65536 flags
inline constexpr size_t kTpTorqFlagsPerSlot =
    static_cast<size_t>(kTp2MaxLl16Rows) * static_cast<size_t>(kTp2MaxRowCtas) * 128ull;
inline constexpr int kTpCtaFlagStride = 16;  // 64 B cacheline per CTA flag (zero false sharing across CTAs)
inline constexpr size_t kTpCtaFlagsU32PerSlot =
    static_cast<size_t>(kTp2MaxLl16Rows) * static_cast<size_t>(kTp2MaxRowCtas) *
    static_cast<size_t>(kTpCtaFlagStride);
inline constexpr unsigned long long kTp2WaitNs = 20ull * 1000 * 1000 * 1000;

struct alignas(16) Tp2RowBar {
  float partial_p[kTp2MaxRowCtas];
  float partial_n[kTp2MaxRowCtas];
  uint32_t cnt_p;
  uint32_t seq_p;
  float inv_p;
  uint32_t cnt_n;
  uint32_t seq_n;
  float inv_n;
  uint32_t pad[2];
};

// Peer pointer pack passed by value to all `W in {2, 4}` (`N_PEERS in {1, 3}`) collective kernels.
// Peers are always ordered in ascending global rank order (excluding `my_rank`), so canonical
// accumulation `0 -> 1 -> ... -> W-1` is bit-identical across every rank.
struct TpPeerPtrs4 {
  uint64_t* peer_data[kMaxTpPeers] = {nullptr, nullptr, nullptr};
  const uint64_t* my_data[kMaxTpPeers] = {nullptr, nullptr, nullptr};
  uint32_t* peer_flag[kMaxTpPeers] = {nullptr, nullptr, nullptr};
  const uint32_t* my_flag[kMaxTpPeers] = {nullptr, nullptr, nullptr};
  const void* peer_bulk[kMaxTpPeers] = {nullptr, nullptr, nullptr};
  const float* peer_bulk_scales[kMaxTpPeers] = {nullptr, nullptr, nullptr};
};

inline int tp_env_int(const char* name, int def_val, int min_v, int max_v) {
  const char* v = std::getenv(name);
  if (!v || !*v) return def_val;
  const int parsed = std::atoi(v);
  if (parsed <= 0) return def_val;
  return std::clamp(parsed, min_v, max_v);
}

inline bool tp_env_flag(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] == '1';
}

__device__ __forceinline__ unsigned long long tp2_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__device__ __forceinline__ void tp2_nanosleep(unsigned int) { asm volatile("" ::: "memory"); }
#else
__device__ __forceinline__ void tp2_nanosleep(unsigned int ns) { __nanosleep(ns); }
#endif

// ---- PTX 6.0+ (`sm_70+`) System-Scope & GPU-Scope Memory Primitives ----

__device__ __forceinline__ void tp2_st_u32_rlx_sys(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void tp2_st_u32_rel_sys(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  __threadfence_system();
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ uint32_t tp2_ld_u32_rlx_sys(const uint32_t* p) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
  return v;
}

__device__ __forceinline__ uint32_t tp2_ld_u32_acq_sys(const uint32_t* p) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  __threadfence_system();
#endif
  return v;
}

// Single-copy atomic 64-bit aligned system-scope store/load (100% tear-free on NVLink, PCIe BAR1, x86-64 RAM).
__device__ __forceinline__ void tp2_st_u64_rlx_sys(uint64_t* p, uint64_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
#else
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
#endif
}

__device__ __forceinline__ uint64_t tp2_ld_u64_rlx_sys(const uint64_t* p) {
  uint64_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#endif
  return v;
}

// Zero-Fence 128-bit aligned NVLink LL16 packet store/load (single 16B flit on Volta sm_70 NVLink, ZERO MEMBAR.SYS!).
__device__ __forceinline__ void tp2_st_u4_vol(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 tp2_ld_u4_vol(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void tp2_st_u32_rel_gpu(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  __threadfence();
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ uint32_t tp2_ld_u32_acq_gpu(const uint32_t* p) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  __threadfence();
#endif
  return v;
}

__device__ __forceinline__ void tp2_st_f32_rlx_gpu(float* p, float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#else
  asm volatile("st.volatile.global.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#endif
}

__device__ __forceinline__ float tp2_ld_f32_rlx_gpu(const float* p) {
  float v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
#endif
  return v;
}

__device__ __forceinline__ uint32_t tp2_atomic_add_u32_acq_rel_gpu(uint32_t* p, uint32_t inc) {
  uint32_t old_v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old_v) : "l"(p), "r"(inc) : "memory");
#else
  __threadfence();
  old_v = atomicAdd(p, inc);
  __threadfence();
#endif
  return old_v;
}

__device__ __forceinline__ uint32_t tp2_make_seq(uint32_t epoch, int sync_id) {
  // Never zero (`sync_id + 1 >= 1` for sync_id in [0, 1022]); supports up to 511 layers x 2 syncs/layer.
  return ((epoch & 0x3FFFFFu) << 10) | static_cast<uint32_t>((sync_id + 1) & 0x3FF);
}

__device__ __forceinline__ uint64_t tp2_pack_u64(uint32_t lo, uint32_t hi) {
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ uint16_t tp2_f32_to_bf16_rne(float f) {
  const uint32_t u = __float_as_uint(f);
  return ((u & 0x7FFFFFFFu) > 0x7F800000u)
             ? static_cast<uint16_t>((u >> 16) | 0x0040u)
             : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float tp2_bf16_to_f32(uint16_t h) {
  return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint32_t tp2_pack_bf16x2(float a, float b) {
  return static_cast<uint32_t>(tp2_f32_to_bf16_rne(a)) |
         (static_cast<uint32_t>(tp2_f32_to_bf16_rne(b)) << 16);
}

// Clamped native Volta FP16x2 pack (`10-bit` mantissa = 8x more precise than BF16, zero Inf/NaN overflow!).
__device__ __forceinline__ uint32_t tp2_pack_f16x2_sat(float a, float b) {
  const float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
  const float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
  const __half2 h = __floats2half2_rn(ca, cb);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float2 tp2_unpack_f16x2(uint32_t u) {
  return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

// =================================================================================================
// 1A. Zero-Fence 128-bit NVLink LL16 (`NvLinkTorq` Default, W in {2, 4}):
//     - Single aligned 16B NVLink flit (`st/ld.volatile.global.v4.u32`): 6x FP16 + 32-bit `seq` (or 3x FP32 + `seq`).
//     - ZERO `MEMBAR.SYS` / ZERO `st.release.sys` / ZERO separate flag RTT (eliminates 15-30 us/AR on Volta sm_70!).
//     - Canonical global rank accumulation `0 -> 1 -> ... -> W-1` (bit-identical across all ranks!).
// =================================================================================================

template <bool USE_F16, int N_PEERS>
static __global__ void __launch_bounds__(128) k_tpn_ll16_multi_cta_fused_norm_rot128(
    const float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D, int C, int my_rank,
    TpPeerPtrs4 peers,
    Tp2RowBar* __restrict__ d_row_bars,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  constexpr int kThreads = 128;
  constexpr int kWarps = 4;
  constexpr int kPktsPerBlk = USE_F16 ? kTp2Ll16Bf16PktsPerBlk128 : kTp2Ll16Fp32PktsPerBlk128;
  extern __shared__ float s_buf[];  // `(b1 - b0) * 128` floats
  __shared__ float warp_sums[kWarps];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;
  __shared__ int s_abort;

  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  if (tid == 0) s_abort = (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (s_abort) return;

  const int col0 = b0 << 7;
  const int elems_cta = n_blk << 7;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const size_t pkt_base = (static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(b0)) * kPktsPerBlk;
  const float* sub_cta = d_sub + static_cast<size_t>(m) * D + col0;

  float sq_p = 0.0f;
  int timed_out = 0;
  unsigned long long t_end = 0ull;

  if constexpr (USE_F16) {
    const int n_pkts = (elems_cta + 5) / 6;
    // Phase 1A: Blast all 128-bit `{6x FP16, seq}` packets across NVLink with ZERO MEMBAR.SYS!
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int loc = p * 6;
      const float v0 = sub_cta[loc];
      const float v1 = (loc + 1 < elems_cta) ? sub_cta[loc + 1] : 0.0f;
      const float v2 = (loc + 2 < elems_cta) ? sub_cta[loc + 2] : 0.0f;
      const float v3 = (loc + 3 < elems_cta) ? sub_cta[loc + 3] : 0.0f;
      const float v4 = (loc + 4 < elems_cta) ? sub_cta[loc + 4] : 0.0f;
      const float v5 = (loc + 5 < elems_cta) ? sub_cta[loc + 5] : 0.0f;
      const uint32_t q01 = tp2_pack_f16x2_sat(v0, v1);
      const uint32_t q23 = tp2_pack_f16x2_sat(v2, v3);
      const uint32_t q45 = tp2_pack_f16x2_sat(v4, v5);
      const float2 f01 = tp2_unpack_f16x2(q01);
      const float2 f23 = tp2_unpack_f16x2(q23);
      const float2 f45 = tp2_unpack_f16x2(q45);
      s_buf[loc] = f01.x;
      if (loc + 1 < elems_cta) s_buf[loc + 1] = f01.y;
      if (loc + 2 < elems_cta) s_buf[loc + 2] = f23.x;
      if (loc + 3 < elems_cta) s_buf[loc + 3] = f23.y;
      if (loc + 4 < elems_cta) s_buf[loc + 4] = f45.x;
      if (loc + 5 < elems_cta) s_buf[loc + 5] = f45.y;
      const uint4 pkt = make_uint4(q01, q23, q45, seq);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u4_vol(reinterpret_cast<uint4*>(peers.peer_data[peer]) + pkt_base + p, pkt);
      }
    }
    // Phase 1B: Poll peer 128-bit packets & reduce in canonical global rank order `0..N_PEERS`.
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int loc = p * 6;
      const float l0 = s_buf[loc];
      const float l1 = (loc + 1 < elems_cta) ? s_buf[loc + 1] : 0.0f;
      const float l2 = (loc + 2 < elems_cta) ? s_buf[loc + 2] : 0.0f;
      const float l3 = (loc + 3 < elems_cta) ? s_buf[loc + 3] : 0.0f;
      const float l4 = (loc + 4 < elems_cta) ? s_buf[loc + 4] : 0.0f;
      const float l5 = (loc + 5 < elems_cta) ? s_buf[loc + 5] : 0.0f;
      float a0 = (r_me == 0) ? l0 : 0.0f;
      float a1 = (r_me == 0) ? l1 : 0.0f;
      float a2 = (r_me == 0) ? l2 : 0.0f;
      float a3 = (r_me == 0) ? l3 : 0.0f;
      float a4 = (r_me == 0) ? l4 : 0.0f;
      float a5 = (r_me == 0) ? l5 : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint4* mp = reinterpret_cast<const uint4*>(peers.my_data[peer]) + pkt_base + p;
        uint4 rv;
        uint32_t spins = 0;
        while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
              timed_out = 1;
              break;
            }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              timed_out = 1;
              break;
            }
          }
        }
        if (timed_out) break;
        const float2 p01 = tp2_unpack_f16x2(rv.x);
        const float2 p23 = tp2_unpack_f16x2(rv.y);
        const float2 p45 = tp2_unpack_f16x2(rv.z);
        if (peer == 0 && r_me > 0) {
          a0 = p01.x; a1 = p01.y; a2 = p23.x; a3 = p23.y; a4 = p45.x; a5 = p45.y;
        } else {
          a0 = __fadd_rn(a0, p01.x); a1 = __fadd_rn(a1, p01.y);
          a2 = __fadd_rn(a2, p23.x); a3 = __fadd_rn(a3, p23.y);
          a4 = __fadd_rn(a4, p45.x); a5 = __fadd_rn(a5, p45.y);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, l0); a1 = __fadd_rn(a1, l1);
          a2 = __fadd_rn(a2, l2); a3 = __fadd_rn(a3, l3);
          a4 = __fadd_rn(a4, l4); a5 = __fadd_rn(a5, l5);
        }
      }
      if (timed_out) break;
      s_buf[loc] = a0;
      if (post_w) sq_p += a0 * a0;
      if (loc + 1 < elems_cta) { s_buf[loc + 1] = a1; if (post_w) sq_p += a1 * a1; }
      if (loc + 2 < elems_cta) { s_buf[loc + 2] = a2; if (post_w) sq_p += a2 * a2; }
      if (loc + 3 < elems_cta) { s_buf[loc + 3] = a3; if (post_w) sq_p += a3 * a3; }
      if (loc + 4 < elems_cta) { s_buf[loc + 4] = a4; if (post_w) sq_p += a4 * a4; }
      if (loc + 5 < elems_cta) { s_buf[loc + 5] = a5; if (post_w) sq_p += a5 * a5; }
    }
  } else {
    const int n_pkts = (elems_cta + 2) / 3;
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int loc = p * 3;
      const float v0 = sub_cta[loc];
      const float v1 = (loc + 1 < elems_cta) ? sub_cta[loc + 1] : 0.0f;
      const float v2 = (loc + 2 < elems_cta) ? sub_cta[loc + 2] : 0.0f;
      s_buf[loc] = v0;
      if (loc + 1 < elems_cta) s_buf[loc + 1] = v1;
      if (loc + 2 < elems_cta) s_buf[loc + 2] = v2;
      const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u4_vol(reinterpret_cast<uint4*>(peers.peer_data[peer]) + pkt_base + p, pkt);
      }
    }
    for (int p = tid; p < n_pkts; p += kThreads) {
      const int loc = p * 3;
      const float l0 = s_buf[loc];
      const float l1 = (loc + 1 < elems_cta) ? s_buf[loc + 1] : 0.0f;
      const float l2 = (loc + 2 < elems_cta) ? s_buf[loc + 2] : 0.0f;
      float a0 = (r_me == 0) ? l0 : 0.0f;
      float a1 = (r_me == 0) ? l1 : 0.0f;
      float a2 = (r_me == 0) ? l2 : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint4* mp = reinterpret_cast<const uint4*>(peers.my_data[peer]) + pkt_base + p;
        uint4 rv;
        uint32_t spins = 0;
        while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
              timed_out = 1;
              break;
            }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              timed_out = 1;
              break;
            }
          }
        }
        if (timed_out) break;
        const float px = __uint_as_float(rv.x);
        const float py = __uint_as_float(rv.y);
        const float pz = __uint_as_float(rv.z);
        if (peer == 0 && r_me > 0) {
          a0 = px; a1 = py; a2 = pz;
        } else {
          a0 = __fadd_rn(a0, px); a1 = __fadd_rn(a1, py); a2 = __fadd_rn(a2, pz);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, l0); a1 = __fadd_rn(a1, l1); a2 = __fadd_rn(a2, l2);
        }
      }
      if (timed_out) break;
      s_buf[loc] = a0;
      if (post_w) sq_p += a0 * a0;
      if (loc + 1 < elems_cta) { s_buf[loc + 1] = a1; if (post_w) sq_p += a1 * a1; }
      if (loc + 2 < elems_cta) { s_buf[loc + 2] = a2; if (post_w) sq_p += a2 * a2; }
    }
  }
  if (__syncthreads_or(timed_out)) return;

  Tp2RowBar& bar = d_row_bars[m];
  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (tid == 0) {
      const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
      if (C == 1) {
        s_inv_post = rsqrtf(cta_tot / static_cast<float>(D) + post_eps);
      } else {
        tp2_st_f32_rlx_gpu(&bar.partial_p[cta_id], cta_tot);
        const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_p, 1u) + 1u;
        if (arrived == static_cast<uint32_t>(C)) {
          float full_tot = 0.0f;
          for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_p[c]);
          const float ip = rsqrtf(full_tot / static_cast<float>(D) + post_eps);
          bar.cnt_p = 0u;
          bar.inv_p = ip;
          tp2_st_u32_rel_gpu(&bar.seq_p, seq);
          s_inv_post = ip;
        } else {
          uint32_t spins = 0;
          while (tp2_ld_u32_acq_gpu(&bar.seq_p) != seq) {
            if ((++spins & 16383u) == 0u) {
              if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
                s_abort = 1;
                break;
              }
              if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
              else if (tp2_gtime() > t_end) {
                if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
                s_abort = 1;
                break;
              }
            }
          }
          s_inv_post = tp2_ld_f32_rlx_gpu(&bar.inv_p);
        }
      }
    }
    __syncthreads();
    if (s_abort) return;
    inv_post = s_inv_post;
  }

  // Phase 2: Coalesced float4 Residual Update + BF16 Tap + local `sq_n`.
  float4* r4 = reinterpret_cast<float4*>(d_res + static_cast<size_t>(m) * D + col0);
  float4* s4 = reinterpret_cast<float4*>(s_buf);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  const int n_quads = elems_cta >> 2;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m) * num_taps + tap_slot) * D + col0)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w + col0);
    for (int i = tid; i < n_quads; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
    }
  } else {
    for (int i = tid; i < n_quads; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (tid == 0) {
    const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    if (C == 1) {
      s_inv_next = rsqrtf(cta_tot / static_cast<float>(D) + next_eps);
    } else {
      tp2_st_f32_rlx_gpu(&bar.partial_n[cta_id], cta_tot);
      const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_n, 1u) + 1u;
      if (arrived == static_cast<uint32_t>(C)) {
        float full_tot = 0.0f;
        for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_n[c]);
        const float in_v = rsqrtf(full_tot / static_cast<float>(D) + next_eps);
        bar.cnt_n = 0u;
        bar.inv_n = in_v;
        tp2_st_u32_rel_gpu(&bar.seq_n, seq);
        s_inv_next = in_v;
      } else {
        uint32_t spins = 0;
        while (tp2_ld_u32_acq_gpu(&bar.seq_n) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
              s_abort = 1;
              break;
            }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              s_abort = 1;
              break;
            }
          }
        }
        s_inv_next = tp2_ld_f32_rlx_gpu(&bar.inv_n);
      }
    }
  }
  __syncthreads();
  if (s_abort) return;

  // Phase 3: Apply `next_w` + In-Register FWHT-128/2x64 straight from SMEM.
  const float inv_next = s_inv_next;
  for (int bl = warp; bl < n_blk; bl += kWarps) {
    const int loc_base = bl * 128 + lane * 4;
    const int glob_b = b0 + bl;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + loc_base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + col0 + loc_base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m, glob_b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// Packet-Pipelined Row-Sharded 2-Phase Reduce-Scatter + All-Gather Zero-Fence NVLink LL16 (`W = 4`, `M >= 4`):
//   - Cuts NVLink traffic by 2.0x (`owner = m & 3`), ZERO `MEMBAR.SYS`, ZERO CTA barrier between Phase 1 & Phase 2!
template <bool USE_F16>
static __global__ void __launch_bounds__(128) k_tp4_rsag_ll16_fused_norm_rot128(
    const float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D, int C, int my_rank,
    TpPeerPtrs4 peers,
    Tp2RowBar* __restrict__ d_row_bars,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  constexpr int kThreads = 128;
  constexpr int kWarps = 4;
  constexpr int kPeers = 3;
  constexpr int kPktsPerBlk = USE_F16 ? kTp2Ll16Bf16PktsPerBlk128 : kTp2Ll16Fp32PktsPerBlk128;
  extern __shared__ float s_buf[];  // `(b1 - b0) * 128` floats
  __shared__ float warp_sums[kWarps];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;
  __shared__ int s_abort;

  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  if (tid == 0) s_abort = (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (s_abort) return;

  const int col0 = b0 << 7;
  const int elems_cta = n_blk << 7;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > 3) ? 3 : my_rank);
  const int owner = m & 3;
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const size_t pkt_base = (static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(b0)) * kPktsPerBlk;
  const float* sub_cta = d_sub + static_cast<size_t>(m) * D + col0;

  float sq_p = 0.0f;
  int timed_out = 0;
  unsigned long long t_end = 0ull;

  if (r_me != owner) {
    const int owner_p = (owner < r_me) ? owner : (owner - 1);
    if constexpr (USE_F16) {
      const int n_pkts = (elems_cta + 5) / 6;
      for (int p = tid; p < n_pkts; p += kThreads) {
        const int loc = p * 6;
        const float v0 = sub_cta[loc];
        const float v1 = (loc + 1 < elems_cta) ? sub_cta[loc + 1] : 0.0f;
        const float v2 = (loc + 2 < elems_cta) ? sub_cta[loc + 2] : 0.0f;
        const float v3 = (loc + 3 < elems_cta) ? sub_cta[loc + 3] : 0.0f;
        const float v4 = (loc + 4 < elems_cta) ? sub_cta[loc + 4] : 0.0f;
        const float v5 = (loc + 5 < elems_cta) ? sub_cta[loc + 5] : 0.0f;
        const uint4 pkt = make_uint4(
            tp2_pack_f16x2_sat(v0, v1), tp2_pack_f16x2_sat(v2, v3), tp2_pack_f16x2_sat(v4, v5), seq);
        tp2_st_u4_vol(reinterpret_cast<uint4*>(peers.peer_data[owner_p]) + pkt_base + p, pkt);
      }
      for (int p = tid; p < n_pkts; p += kThreads) {
        const uint4* mp = reinterpret_cast<const uint4*>(peers.my_data[owner_p]) + pkt_base + p;
        uint4 rv;
        uint32_t spins = 0;
        while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) { timed_out = 1; break; }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              timed_out = 1; break;
            }
          }
        }
        if (timed_out) break;
        const int loc = p * 6;
        const float2 p01 = tp2_unpack_f16x2(rv.x);
        const float2 p23 = tp2_unpack_f16x2(rv.y);
        const float2 p45 = tp2_unpack_f16x2(rv.z);
        s_buf[loc] = p01.x;
        if (post_w) sq_p += p01.x * p01.x;
        if (loc + 1 < elems_cta) { s_buf[loc + 1] = p01.y; if (post_w) sq_p += p01.y * p01.y; }
        if (loc + 2 < elems_cta) { s_buf[loc + 2] = p23.x; if (post_w) sq_p += p23.x * p23.x; }
        if (loc + 3 < elems_cta) { s_buf[loc + 3] = p23.y; if (post_w) sq_p += p23.y * p23.y; }
        if (loc + 4 < elems_cta) { s_buf[loc + 4] = p45.x; if (post_w) sq_p += p45.x * p45.x; }
        if (loc + 5 < elems_cta) { s_buf[loc + 5] = p45.y; if (post_w) sq_p += p45.y * p45.y; }
      }
    } else {
      const int n_pkts = (elems_cta + 2) / 3;
      for (int p = tid; p < n_pkts; p += kThreads) {
        const int loc = p * 3;
        const float v0 = sub_cta[loc];
        const float v1 = (loc + 1 < elems_cta) ? sub_cta[loc + 1] : 0.0f;
        const float v2 = (loc + 2 < elems_cta) ? sub_cta[loc + 2] : 0.0f;
        tp2_st_u4_vol(reinterpret_cast<uint4*>(peers.peer_data[owner_p]) + pkt_base + p,
                      make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq));
      }
      for (int p = tid; p < n_pkts; p += kThreads) {
        const uint4* mp = reinterpret_cast<const uint4*>(peers.my_data[owner_p]) + pkt_base + p;
        uint4 rv;
        uint32_t spins = 0;
        while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) { timed_out = 1; break; }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              timed_out = 1; break;
            }
          }
        }
        if (timed_out) break;
        const int loc = p * 3;
        const float a0 = __uint_as_float(rv.x), a1 = __uint_as_float(rv.y), a2 = __uint_as_float(rv.z);
        s_buf[loc] = a0;
        if (post_w) sq_p += a0 * a0;
        if (loc + 1 < elems_cta) { s_buf[loc + 1] = a1; if (post_w) sq_p += a1 * a1; }
        if (loc + 2 < elems_cta) { s_buf[loc + 2] = a2; if (post_w) sq_p += a2 * a2; }
      }
    }
  } else {
    if constexpr (USE_F16) {
      const int n_pkts = (elems_cta + 5) / 6;
      for (int p = tid; p < n_pkts; p += kThreads) {
        const int loc = p * 6;
        const float v0 = sub_cta[loc];
        const float v1 = (loc + 1 < elems_cta) ? sub_cta[loc + 1] : 0.0f;
        const float v2 = (loc + 2 < elems_cta) ? sub_cta[loc + 2] : 0.0f;
        const float v3 = (loc + 3 < elems_cta) ? sub_cta[loc + 3] : 0.0f;
        const float v4 = (loc + 4 < elems_cta) ? sub_cta[loc + 4] : 0.0f;
        const float v5 = (loc + 5 < elems_cta) ? sub_cta[loc + 5] : 0.0f;
        const float2 l01 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v0, v1));
        const float2 l23 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v2, v3));
        const float2 l45 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v4, v5));
        float a0 = (r_me == 0) ? l01.x : 0.0f, a1 = (r_me == 0) ? l01.y : 0.0f;
        float a2 = (r_me == 0) ? l23.x : 0.0f, a3 = (r_me == 0) ? l23.y : 0.0f;
        float a4 = (r_me == 0) ? l45.x : 0.0f, a5 = (r_me == 0) ? l45.y : 0.0f;
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          const uint4* mp = reinterpret_cast<const uint4*>(peers.my_data[peer]) + pkt_base + p;
          uint4 rv;
          uint32_t spins = 0;
          while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
            if ((++spins & 16383u) == 0u) {
              if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) { timed_out = 1; break; }
              if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
              else if (tp2_gtime() > t_end) {
                if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
                timed_out = 1; break;
              }
            }
          }
          if (timed_out) break;
          const float2 p01 = tp2_unpack_f16x2(rv.x);
          const float2 p23 = tp2_unpack_f16x2(rv.y);
          const float2 p45 = tp2_unpack_f16x2(rv.z);
          if (peer == 0 && r_me > 0) {
            a0 = p01.x; a1 = p01.y; a2 = p23.x; a3 = p23.y; a4 = p45.x; a5 = p45.y;
          } else {
            a0 = __fadd_rn(a0, p01.x); a1 = __fadd_rn(a1, p01.y);
            a2 = __fadd_rn(a2, p23.x); a3 = __fadd_rn(a3, p23.y);
            a4 = __fadd_rn(a4, p45.x); a5 = __fadd_rn(a5, p45.y);
          }
          if (peer + 1 == r_me) {
            a0 = __fadd_rn(a0, l01.x); a1 = __fadd_rn(a1, l01.y);
            a2 = __fadd_rn(a2, l23.x); a3 = __fadd_rn(a3, l23.y);
            a4 = __fadd_rn(a4, l45.x); a5 = __fadd_rn(a5, l45.y);
          }
        }
        if (timed_out) break;
        const uint32_t s01 = tp2_pack_f16x2_sat(a0, a1);
        const uint32_t s23 = tp2_pack_f16x2_sat(a2, a3);
        const uint32_t s45 = tp2_pack_f16x2_sat(a4, a5);
        const uint4 bpkt = make_uint4(s01, s23, s45, seq);
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          tp2_st_u4_vol(reinterpret_cast<uint4*>(peers.peer_data[peer]) + pkt_base + p, bpkt);
        }
        const float2 u01 = tp2_unpack_f16x2(s01);
        const float2 u23 = tp2_unpack_f16x2(s23);
        const float2 u45 = tp2_unpack_f16x2(s45);
        s_buf[loc] = u01.x;
        if (post_w) sq_p += u01.x * u01.x;
        if (loc + 1 < elems_cta) { s_buf[loc + 1] = u01.y; if (post_w) sq_p += u01.y * u01.y; }
        if (loc + 2 < elems_cta) { s_buf[loc + 2] = u23.x; if (post_w) sq_p += u23.x * u23.x; }
        if (loc + 3 < elems_cta) { s_buf[loc + 3] = u23.y; if (post_w) sq_p += u23.y * u23.y; }
        if (loc + 4 < elems_cta) { s_buf[loc + 4] = u45.x; if (post_w) sq_p += u45.x * u45.x; }
        if (loc + 5 < elems_cta) { s_buf[loc + 5] = u45.y; if (post_w) sq_p += u45.y * u45.y; }
      }
    } else {
      const int n_pkts = (elems_cta + 2) / 3;
      for (int p = tid; p < n_pkts; p += kThreads) {
        const int loc = p * 3;
        const float l0 = sub_cta[loc];
        const float l1 = (loc + 1 < elems_cta) ? sub_cta[loc + 1] : 0.0f;
        const float l2 = (loc + 2 < elems_cta) ? sub_cta[loc + 2] : 0.0f;
        float a0 = (r_me == 0) ? l0 : 0.0f, a1 = (r_me == 0) ? l1 : 0.0f, a2 = (r_me == 0) ? l2 : 0.0f;
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          const uint4* mp = reinterpret_cast<const uint4*>(peers.my_data[peer]) + pkt_base + p;
          uint4 rv;
          uint32_t spins = 0;
          while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
            if ((++spins & 16383u) == 0u) {
              if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) { timed_out = 1; break; }
              if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
              else if (tp2_gtime() > t_end) {
                if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
                timed_out = 1; break;
              }
            }
          }
          if (timed_out) break;
          const float px = __uint_as_float(rv.x), py = __uint_as_float(rv.y), pz = __uint_as_float(rv.z);
          if (peer == 0 && r_me > 0) {
            a0 = px; a1 = py; a2 = pz;
          } else {
            a0 = __fadd_rn(a0, px); a1 = __fadd_rn(a1, py); a2 = __fadd_rn(a2, pz);
          }
          if (peer + 1 == r_me) {
            a0 = __fadd_rn(a0, l0); a1 = __fadd_rn(a1, l1); a2 = __fadd_rn(a2, l2);
          }
        }
        if (timed_out) break;
        const uint4 bpkt = make_uint4(__float_as_uint(a0), __float_as_uint(a1), __float_as_uint(a2), seq);
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          tp2_st_u4_vol(reinterpret_cast<uint4*>(peers.peer_data[peer]) + pkt_base + p, bpkt);
        }
        s_buf[loc] = a0;
        if (post_w) sq_p += a0 * a0;
        if (loc + 1 < elems_cta) { s_buf[loc + 1] = a1; if (post_w) sq_p += a1 * a1; }
        if (loc + 2 < elems_cta) { s_buf[loc + 2] = a2; if (post_w) sq_p += a2 * a2; }
      }
    }
  }
  if (__syncthreads_or(timed_out)) return;

  Tp2RowBar& bar = d_row_bars[m];
  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (tid == 0) {
      const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
      if (C == 1) {
        s_inv_post = rsqrtf(cta_tot / static_cast<float>(D) + post_eps);
      } else {
        tp2_st_f32_rlx_gpu(&bar.partial_p[cta_id], cta_tot);
        const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_p, 1u) + 1u;
        if (arrived == static_cast<uint32_t>(C)) {
          float full_tot = 0.0f;
          for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_p[c]);
          const float ip = rsqrtf(full_tot / static_cast<float>(D) + post_eps);
          bar.cnt_p = 0u;
          bar.inv_p = ip;
          tp2_st_u32_rel_gpu(&bar.seq_p, seq);
          s_inv_post = ip;
        } else {
          uint32_t spins = 0;
          while (tp2_ld_u32_acq_gpu(&bar.seq_p) != seq) {
            if ((++spins & 16383u) == 0u) {
              if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) { s_abort = 1; break; }
              if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
              else if (tp2_gtime() > t_end) {
                if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
                s_abort = 1; break;
              }
            }
          }
          s_inv_post = tp2_ld_f32_rlx_gpu(&bar.inv_p);
        }
      }
    }
    __syncthreads();
    if (s_abort) return;
    inv_post = s_inv_post;
  }

  float4* r4 = reinterpret_cast<float4*>(d_res + static_cast<size_t>(m) * D + col0);
  float4* s4 = reinterpret_cast<float4*>(s_buf);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  const int n_quads = elems_cta >> 2;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m) * num_taps + tap_slot) * D + col0)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w + col0);
    for (int i = tid; i < n_quads; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
    }
  } else {
    for (int i = tid; i < n_quads; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (tid == 0) {
    const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    if (C == 1) {
      s_inv_next = rsqrtf(cta_tot / static_cast<float>(D) + next_eps);
    } else {
      tp2_st_f32_rlx_gpu(&bar.partial_n[cta_id], cta_tot);
      const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_n, 1u) + 1u;
      if (arrived == static_cast<uint32_t>(C)) {
        float full_tot = 0.0f;
        for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_n[c]);
        const float in_v = rsqrtf(full_tot / static_cast<float>(D) + next_eps);
        bar.cnt_n = 0u;
        bar.inv_n = in_v;
        tp2_st_u32_rel_gpu(&bar.seq_n, seq);
        s_inv_next = in_v;
      } else {
        uint32_t spins = 0;
        while (tp2_ld_u32_acq_gpu(&bar.seq_n) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) { s_abort = 1; break; }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              s_abort = 1; break;
            }
          }
        }
        s_inv_next = tp2_ld_f32_rlx_gpu(&bar.inv_n);
      }
    }
  }
  __syncthreads();
  if (s_abort) return;

  const float inv_next = s_inv_next;
  for (int bl = warp; bl < n_blk; bl += kWarps) {
    const int loc_base = bl * 128 + lane * 4;
    const int glob_b = b0 + bl;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + loc_base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + col0 + loc_base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m, glob_b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// General Element-Wise Zero-Fence 128-bit NVLink LL16 AllReduce (`W in {2, 4}`, DFlash-2 & unfused target AR).
template <bool USE_F16, int N_PEERS>
static __global__ void __launch_bounds__(256) k_tpn_ll16_allreduce(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total, int my_rank,
    TpPeerPtrs4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) return;
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);

  if constexpr (USE_F16) {
    const int n_pkts = (total + 5) / 6;
    for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
      const int base = pkt_idx * 6;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
      const float v3 = (base + 3 < total) ? d_buf[base + 3] : 0.0f;
      const float v4 = (base + 4 < total) ? d_buf[base + 4] : 0.0f;
      const float v5 = (base + 5 < total) ? d_buf[base + 5] : 0.0f;
      const uint4 pkt = make_uint4(
          tp2_pack_f16x2_sat(v0, v1), tp2_pack_f16x2_sat(v2, v3), tp2_pack_f16x2_sat(v4, v5), seq);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u4_vol(reinterpret_cast<uint4*>(peers.peer_data[peer]) + pkt_idx, pkt);
      }
    }
    unsigned long long t_end = 0ull;
    for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
      const int base = pkt_idx * 6;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
      const float v3 = (base + 3 < total) ? d_buf[base + 3] : 0.0f;
      const float v4 = (base + 4 < total) ? d_buf[base + 4] : 0.0f;
      const float v5 = (base + 5 < total) ? d_buf[base + 5] : 0.0f;
      const float2 l01 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v0, v1));
      const float2 l23 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v2, v3));
      const float2 l45 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v4, v5));
      float a0 = (r_me == 0) ? l01.x : 0.0f, a1 = (r_me == 0) ? l01.y : 0.0f;
      float a2 = (r_me == 0) ? l23.x : 0.0f, a3 = (r_me == 0) ? l23.y : 0.0f;
      float a4 = (r_me == 0) ? l45.x : 0.0f, a5 = (r_me == 0) ? l45.y : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint4* mp = reinterpret_cast<const uint4*>(peers.my_data[peer]) + pkt_idx;
        uint4 rv;
        uint32_t spins = 0;
        while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) return;
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              return;
            }
          }
        }
        const float2 p01 = tp2_unpack_f16x2(rv.x);
        const float2 p23 = tp2_unpack_f16x2(rv.y);
        const float2 p45 = tp2_unpack_f16x2(rv.z);
        if (peer == 0 && r_me > 0) {
          a0 = p01.x; a1 = p01.y; a2 = p23.x; a3 = p23.y; a4 = p45.x; a5 = p45.y;
        } else {
          a0 = __fadd_rn(a0, p01.x); a1 = __fadd_rn(a1, p01.y);
          a2 = __fadd_rn(a2, p23.x); a3 = __fadd_rn(a3, p23.y);
          a4 = __fadd_rn(a4, p45.x); a5 = __fadd_rn(a5, p45.y);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, l01.x); a1 = __fadd_rn(a1, l01.y);
          a2 = __fadd_rn(a2, l23.x); a3 = __fadd_rn(a3, l23.y);
          a4 = __fadd_rn(a4, l45.x); a5 = __fadd_rn(a5, l45.y);
        }
      }
      if (d_res_x_opt != nullptr) {
        d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], a0);
        if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], a1);
        if (base + 2 < total) d_res_x_opt[base + 2] = __fadd_rn(d_res_x_opt[base + 2], a2);
        if (base + 3 < total) d_res_x_opt[base + 3] = __fadd_rn(d_res_x_opt[base + 3], a3);
        if (base + 4 < total) d_res_x_opt[base + 4] = __fadd_rn(d_res_x_opt[base + 4], a4);
        if (base + 5 < total) d_res_x_opt[base + 5] = __fadd_rn(d_res_x_opt[base + 5], a5);
      } else {
        d_buf[base] = a0;
        if (base + 1 < total) d_buf[base + 1] = a1;
        if (base + 2 < total) d_buf[base + 2] = a2;
        if (base + 3 < total) d_buf[base + 3] = a3;
        if (base + 4 < total) d_buf[base + 4] = a4;
        if (base + 5 < total) d_buf[base + 5] = a5;
      }
    }
  } else {
    const int n_pkts = (total + 2) / 3;
    for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
      const int base = pkt_idx * 3;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
      const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u4_vol(reinterpret_cast<uint4*>(peers.peer_data[peer]) + pkt_idx, pkt);
      }
    }
    unsigned long long t_end = 0ull;
    for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
      const int base = pkt_idx * 3;
      const float l0 = d_buf[base];
      const float l1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float l2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
      float a0 = (r_me == 0) ? l0 : 0.0f;
      float a1 = (r_me == 0) ? l1 : 0.0f;
      float a2 = (r_me == 0) ? l2 : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint4* mp = reinterpret_cast<const uint4*>(peers.my_data[peer]) + pkt_idx;
        uint4 rv;
        uint32_t spins = 0;
        while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) return;
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              return;
            }
          }
        }
        const float px = __uint_as_float(rv.x), py = __uint_as_float(rv.y), pz = __uint_as_float(rv.z);
        if (peer == 0 && r_me > 0) {
          a0 = px; a1 = py; a2 = pz;
        } else {
          a0 = __fadd_rn(a0, px); a1 = __fadd_rn(a1, py); a2 = __fadd_rn(a2, pz);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, l0); a1 = __fadd_rn(a1, l1); a2 = __fadd_rn(a2, l2);
        }
      }
      if (d_res_x_opt != nullptr) {
        d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], a0);
        if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], a1);
        if (base + 2 < total) d_res_x_opt[base + 2] = __fadd_rn(d_res_x_opt[base + 2], a2);
      } else {
        d_buf[base] = a0;
        if (base + 1 < total) d_buf[base + 1] = a1;
        if (base + 2 < total) d_buf[base + 2] = a2;
      }
    }
  }
}

// =================================================================================================
// 1B. NVLink Full-Mesh TORQ (`VXD_TP_NVLINK_THREAD_TORQ=1`): Thread-Owned Coalesced Release-Acquire
// =================================================================================================

// FUSED Multi-CTA NVLink TORQ AllReduce -> PostNorm -> Residual -> LayerScalar -> BF16 Tap ->
// NextRMSNorm -> In-Register FWHT-128/2x64.
// Grid = `(C, M)`, Block = `128` (`C` identical across all ranks via `min_sm_count`).
template <bool USE_F16, int N_PEERS>
static __global__ void __launch_bounds__(128) k_tpn_torq_multi_cta_fused_norm_rot128(
    const float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D, int C, int my_rank,
    TpPeerPtrs4 peers,
    Tp2RowBar* __restrict__ d_row_bars,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  constexpr int kThreads = 128;
  constexpr int kWarps = 4;
  extern __shared__ float s_buf[];  // `(b1 - b0) * 128` floats
  __shared__ float warp_sums[kWarps];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;
  __shared__ int s_abort;

  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  if (tid == 0) s_abort = (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (s_abort) return;

  const int col0 = b0 << 7;
  const int elems_cta = n_blk << 7;
  const int n_quads = elems_cta >> 2;  // 4 floats per quad (`n_blk * 32`, always >= 32)
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const size_t quad_base = static_cast<size_t>(m) * static_cast<size_t>(D >> 2) + static_cast<size_t>(b0 << 5);
  const size_t flag_idx =
      (static_cast<size_t>(m) * static_cast<size_t>(C) + static_cast<size_t>(cta_id)) * kThreads +
      static_cast<size_t>(tid);
  const float4* sub4 = reinterpret_cast<const float4*>(d_sub + static_cast<size_t>(m) * D + col0);
  float4* s4 = reinterpret_cast<float4*>(s_buf);

  // Phase 1A: Blast ALL coalesced 64-bit payload writes to all `N_PEERS` peers (.relaxed.sys),
  // then publish ONE single `st.release.sys.u32` flag per peer per active thread!
  if (tid < n_quads) {
    if constexpr (USE_F16) {
      for (int q = tid; q < n_quads; q += kThreads) {
        const float4 lv = sub4[q];
        const uint32_t q01 = tp2_pack_f16x2_sat(lv.x, lv.y);
        const uint32_t q23 = tp2_pack_f16x2_sat(lv.z, lv.w);
        const float2 f01 = tp2_unpack_f16x2(q01);
        const float2 f23 = tp2_unpack_f16x2(q23);
        s4[q] = make_float4(f01.x, f01.y, f23.x, f23.y);
        const uint64_t pkt = tp2_pack_u64(q01, q23);
        const size_t off = quad_base + static_cast<size_t>(q);
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + off, pkt);
        }
      }
    } else {
      for (int q = tid; q < n_quads; q += kThreads) {
        const float4 lv = sub4[q];
        s4[q] = lv;
        const uint64_t p0 = tp2_pack_u64(__float_as_uint(lv.x), __float_as_uint(lv.y));
        const uint64_t p1 = tp2_pack_u64(__float_as_uint(lv.z), __float_as_uint(lv.w));
        const size_t off = (quad_base + static_cast<size_t>(q)) << 1;
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + off, p0);
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + off + 1, p1);
        }
      }
    }
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      tp2_st_u32_rel_sys(peers.peer_flag[peer] + flag_idx, seq);
    }
  }

  // Phase 1B: Acquire ONE flag per peer, then sum local + all peers in canonical global rank order `0..N_PEERS`.
  int timed_out = 0;
  unsigned long long t_end = 0ull;
  if (tid < n_quads) {
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      const uint32_t* fp = peers.my_flag[peer] + flag_idx;
      uint32_t spins = 0;
      while (tp2_ld_u32_acq_sys(fp) != seq) {
        if ((++spins & 16383u) == 0u) {
          if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
            timed_out = 1;
            break;
          }
          if (t_end == 0ull) {
            t_end = tp2_gtime() + kTp2WaitNs;
          } else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
            timed_out = 1;
            break;
          }
        }
      }
      if (timed_out) break;
    }
  }
  if (__syncthreads_or(timed_out)) return;

  float sq_p = 0.0f;
  if (tid < n_quads) {
    if constexpr (USE_F16) {
      for (int q = tid; q < n_quads; q += kThreads) {
        const float4 loc = s4[q];
        float a0 = (r_me == 0) ? loc.x : 0.0f;
        float a1 = (r_me == 0) ? loc.y : 0.0f;
        float a2 = (r_me == 0) ? loc.z : 0.0f;
        float a3 = (r_me == 0) ? loc.w : 0.0f;
        const size_t off = quad_base + static_cast<size_t>(q);
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          const uint64_t rv = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off);
          const float2 p01 = tp2_unpack_f16x2(static_cast<uint32_t>(rv));
          const float2 p23 = tp2_unpack_f16x2(static_cast<uint32_t>(rv >> 32));
          if (peer == 0 && r_me > 0) {
            a0 = p01.x; a1 = p01.y; a2 = p23.x; a3 = p23.y;
          } else {
            a0 = __fadd_rn(a0, p01.x);
            a1 = __fadd_rn(a1, p01.y);
            a2 = __fadd_rn(a2, p23.x);
            a3 = __fadd_rn(a3, p23.y);
          }
          if (peer + 1 == r_me) {
            a0 = __fadd_rn(a0, loc.x);
            a1 = __fadd_rn(a1, loc.y);
            a2 = __fadd_rn(a2, loc.z);
            a3 = __fadd_rn(a3, loc.w);
          }
        }
        s4[q] = make_float4(a0, a1, a2, a3);
        if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
      }
    } else {
      for (int q = tid; q < n_quads; q += kThreads) {
        const float4 loc = s4[q];
        float a0 = (r_me == 0) ? loc.x : 0.0f;
        float a1 = (r_me == 0) ? loc.y : 0.0f;
        float a2 = (r_me == 0) ? loc.z : 0.0f;
        float a3 = (r_me == 0) ? loc.w : 0.0f;
        const size_t off = (quad_base + static_cast<size_t>(q)) << 1;
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          const uint64_t rv0 = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off);
          const uint64_t rv1 = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off + 1);
          const float px = __uint_as_float(static_cast<uint32_t>(rv0));
          const float py = __uint_as_float(static_cast<uint32_t>(rv0 >> 32));
          const float pz = __uint_as_float(static_cast<uint32_t>(rv1));
          const float pw = __uint_as_float(static_cast<uint32_t>(rv1 >> 32));
          if (peer == 0 && r_me > 0) {
            a0 = px; a1 = py; a2 = pz; a3 = pw;
          } else {
            a0 = __fadd_rn(a0, px);
            a1 = __fadd_rn(a1, py);
            a2 = __fadd_rn(a2, pz);
            a3 = __fadd_rn(a3, pw);
          }
          if (peer + 1 == r_me) {
            a0 = __fadd_rn(a0, loc.x);
            a1 = __fadd_rn(a1, loc.y);
            a2 = __fadd_rn(a2, loc.z);
            a3 = __fadd_rn(a3, loc.w);
          }
        }
        s4[q] = make_float4(a0, a1, a2, a3);
        if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
      }
    }
  }

  Tp2RowBar& bar = d_row_bars[m];
  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (tid == 0) {
      const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
      if (C == 1) {
        s_inv_post = rsqrtf(cta_tot / static_cast<float>(D) + post_eps);
      } else {
        tp2_st_f32_rlx_gpu(&bar.partial_p[cta_id], cta_tot);
        const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_p, 1u) + 1u;
        if (arrived == static_cast<uint32_t>(C)) {
          float full_tot = 0.0f;
          for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_p[c]);
          const float ip = rsqrtf(full_tot / static_cast<float>(D) + post_eps);
          bar.cnt_p = 0u;
          bar.inv_p = ip;
          tp2_st_u32_rel_gpu(&bar.seq_p, seq);
          s_inv_post = ip;
        } else {
          uint32_t spins = 0;
          while (tp2_ld_u32_acq_gpu(&bar.seq_p) != seq) {
            if ((++spins & 16383u) == 0u) {
              if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
                s_abort = 1;
                break;
              }
              if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
              else if (tp2_gtime() > t_end) {
                if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
                s_abort = 1;
                break;
              }
            }
          }
          s_inv_post = tp2_ld_f32_rlx_gpu(&bar.inv_p);
        }
      }
    }
    __syncthreads();
    if (s_abort) return;
    inv_post = s_inv_post;
  } else {
    __syncthreads();
  }

  // Phase 2: Coalesced float4 Residual Update + BF16 Tap + local `sq_n`.
  float4* r4 = reinterpret_cast<float4*>(d_res + static_cast<size_t>(m) * D + col0);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m) * num_taps + tap_slot) * D + col0)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w + col0);
    for (int i = tid; i < n_quads; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  } else {
    for (int i = tid; i < n_quads; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (tid == 0) {
    const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    if (C == 1) {
      s_inv_next = rsqrtf(cta_tot / static_cast<float>(D) + next_eps);
    } else {
      tp2_st_f32_rlx_gpu(&bar.partial_n[cta_id], cta_tot);
      const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_n, 1u) + 1u;
      if (arrived == static_cast<uint32_t>(C)) {
        float full_tot = 0.0f;
        for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_n[c]);
        const float in_v = rsqrtf(full_tot / static_cast<float>(D) + next_eps);
        bar.cnt_n = 0u;
        bar.inv_n = in_v;
        tp2_st_u32_rel_gpu(&bar.seq_n, seq);
        s_inv_next = in_v;
      } else {
        uint32_t spins = 0;
        while (tp2_ld_u32_acq_gpu(&bar.seq_n) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
              s_abort = 1;
              break;
            }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              s_abort = 1;
              break;
            }
          }
        }
        s_inv_next = tp2_ld_f32_rlx_gpu(&bar.inv_n);
      }
    }
  }
  __syncthreads();
  if (s_abort) return;

  // Phase 3: Apply `next_w` + In-Register FWHT-128/2x64 for blocks `[b0, b1)` straight from SMEM.
  const float inv_next = s_inv_next;
  for (int bl = warp; bl < n_blk; bl += kWarps) {
    const int loc_base = bl * 128 + lane * 4;
    const int glob_b = b0 + bl;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + loc_base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + col0 + loc_base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m, glob_b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// General Element-Wise NVLink TORQ AllReduce (`W in {2, 4}`, arbitrary `total >= 1` — e.g. DFlash or unaligned `D`).
// Fixed grid computed identically on all ranks from `min_sm_count`; 1 `st.release.sys.u32` flag per active thread per peer.
template <bool USE_F16, int N_PEERS>
static __global__ void __launch_bounds__(256) k_tpn_torq_allreduce(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total, int my_rank,
    TpPeerPtrs4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) return;
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);

  if constexpr (USE_F16) {
    const int n_pairs = (total + 1) >> 1;
    if (tid_g >= n_pairs) return;
    for (int p = tid_g; p < n_pairs; p += grid_stride) {
      const int base = p << 1;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const uint32_t q = tp2_pack_f16x2_sat(v0, v1);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u32_rlx_sys(reinterpret_cast<uint32_t*>(peers.peer_data[peer]) + p, q);
      }
    }
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      tp2_st_u32_rel_sys(peers.peer_flag[peer] + tid_g, seq);
    }
    unsigned long long t_end = 0ull;
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      const uint32_t* fp = peers.my_flag[peer] + tid_g;
      uint32_t spins = 0;
      while (tp2_ld_u32_acq_sys(fp) != seq) {
        if ((++spins & 16383u) == 0u) {
          if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) return;
          if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
          else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
            return;
          }
        }
      }
    }
    for (int p = tid_g; p < n_pairs; p += grid_stride) {
      const int base = p << 1;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float2 loc = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v0, v1));
      float a0 = (r_me == 0) ? loc.x : 0.0f;
      float a1 = (r_me == 0) ? loc.y : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint32_t rv = tp2_ld_u32_rlx_sys(reinterpret_cast<const uint32_t*>(peers.my_data[peer]) + p);
        const float2 pf = tp2_unpack_f16x2(rv);
        if (peer == 0 && r_me > 0) {
          a0 = pf.x; a1 = pf.y;
        } else {
          a0 = __fadd_rn(a0, pf.x);
          a1 = __fadd_rn(a1, pf.y);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, loc.x);
          a1 = __fadd_rn(a1, loc.y);
        }
      }
      if (d_res_x_opt != nullptr) {
        d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], a0);
        if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], a1);
      } else {
        d_buf[base] = a0;
        if (base + 1 < total) d_buf[base + 1] = a1;
      }
    }
  } else {
    if (tid_g >= total) return;
    for (int idx = tid_g; idx < total; idx += grid_stride) {
      const uint32_t bits = __float_as_uint(d_buf[idx]);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u32_rlx_sys(reinterpret_cast<uint32_t*>(peers.peer_data[peer]) + idx, bits);
      }
    }
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      tp2_st_u32_rel_sys(peers.peer_flag[peer] + tid_g, seq);
    }
    unsigned long long t_end = 0ull;
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      const uint32_t* fp = peers.my_flag[peer] + tid_g;
      uint32_t spins = 0;
      while (tp2_ld_u32_acq_sys(fp) != seq) {
        if ((++spins & 16383u) == 0u) {
          if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) return;
          if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
          else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
            return;
          }
        }
      }
    }
    for (int idx = tid_g; idx < total; idx += grid_stride) {
      const float loc = d_buf[idx];
      float sum = (r_me == 0) ? loc : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const float pv = __uint_as_float(
            tp2_ld_u32_rlx_sys(reinterpret_cast<const uint32_t*>(peers.my_data[peer]) + idx));
        if (peer == 0 && r_me > 0) sum = pv;
        else sum = __fadd_rn(sum, pv);
        if (peer + 1 == r_me) sum = __fadd_rn(sum, loc);
      }
      if (d_res_x_opt != nullptr) {
        d_res_x_opt[idx] = __fadd_rn(d_res_x_opt[idx], sum);
      } else {
        d_buf[idx] = sum;
      }
    }
  }
}

// =================================================================================================
// 2A. Zero-Tag CTA-Level TORQ (`Host-TORQ` & `PCIe-P2P-TORQ`, W in {2, 4}):
//     - 2x LESS PCIe traffic than LL8 (4x FP16 or 2x FP32 per 8B u64, ZERO inline sequence tags!).
//     - Full 256B coalesced PCIe TLP bursts via `st.relaxed.sys.global.u64` (32 threads x 8B).
//     - `__threadfence_system(); __syncthreads();` drains every SMSP warp before `tid == 0` publishes
//       ONE 4B `st.release.sys.global.u32` flag per CTA on a cacheline-padded (64B) separate page.
//     - ONLY `tid == 0` polls `N_PEERS` 4B flags via `ld.acquire.sys.global.u32` (128x fewer polling
//       threads -> ZERO PCIe Non-Posted Read credit exhaustion, ZERO payload cacheline thrashing!).
//     - Branch-free, 2-way pipelined `ld.relaxed.sys.global.u64` read loop saturates PCIe wire speed!
//     - ZERO PCIe AtomicOps (100% compatible with AMD EPYC `NODE` where `NativeAtomicSupported=0`).
// =================================================================================================

template <bool USE_F16, int N_PEERS, bool IS_HOST>
static __global__ void __launch_bounds__(128) k_tpn_cta_torq_fused_norm_rot128(
    const float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D, int C, int my_rank,
    uint64_t* __restrict__ my_tx_u64,   // Used only when IS_HOST == true
    uint32_t* __restrict__ my_tx_flag,  // Used only when IS_HOST == true
    TpPeerPtrs4 peers,                  // IS_HOST: my_data/flag[p]=peer TX; P2P: peer_data/flag & my_data/flag
    Tp2RowBar* __restrict__ d_row_bars,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  constexpr int kThreads = 128;
  constexpr int kWarps = 4;
  constexpr unsigned int kFlagSleepNs = IS_HOST ? 32u : 16u;
  extern __shared__ float s_buf[];  // `(b1 - b0) * 128` floats
  __shared__ float warp_sums[kWarps];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;
  __shared__ int s_abort;

  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  if (tid == 0) s_abort = (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (s_abort) return;

  const int col0 = b0 << 7;
  const int elems_cta = n_blk << 7;
  const int n_quads = elems_cta >> 2;  // `n_blk * 32`, always >= 32
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const size_t quad_base = static_cast<size_t>(m) * static_cast<size_t>(D >> 2) + static_cast<size_t>(b0 << 5);
  const size_t cta_flag_off =
      (static_cast<size_t>(m) * static_cast<size_t>(C) + static_cast<size_t>(cta_id)) *
      static_cast<size_t>(kTpCtaFlagStride);
  const float4* sub4 = reinterpret_cast<const float4*>(d_sub + static_cast<size_t>(m) * D + col0);
  float4* s4 = reinterpret_cast<float4*>(s_buf);

  // Phase 1A: Burst-write pure tag-free 64-bit payload words (`4x FP16` or `2x FP32` per u64),
  // drain all SMSP warps to system scope, then let `tid == 0` publish ONE cacheline-padded release flag.
  if constexpr (USE_F16) {
    for (int q = tid; q < n_quads; q += kThreads) {
      const float4 lv = sub4[q];
      const uint32_t q01 = tp2_pack_f16x2_sat(lv.x, lv.y);
      const uint32_t q23 = tp2_pack_f16x2_sat(lv.z, lv.w);
      const float2 f01 = tp2_unpack_f16x2(q01);
      const float2 f23 = tp2_unpack_f16x2(q23);
      s4[q] = make_float4(f01.x, f01.y, f23.x, f23.y);
      const uint64_t pkt = tp2_pack_u64(q01, q23);
      const size_t off = quad_base + static_cast<size_t>(q);
      if constexpr (IS_HOST) {
        tp2_st_u64_rlx_sys(my_tx_u64 + off, pkt);
      } else {
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + off, pkt);
        }
      }
    }
  } else {
    for (int q = tid; q < n_quads; q += kThreads) {
      const float4 lv = sub4[q];
      s4[q] = lv;
      const uint64_t p0 = tp2_pack_u64(__float_as_uint(lv.x), __float_as_uint(lv.y));
      const uint64_t p1 = tp2_pack_u64(__float_as_uint(lv.z), __float_as_uint(lv.w));
      const size_t off = (quad_base + static_cast<size_t>(q)) << 1;
      if constexpr (IS_HOST) {
        tp2_st_u64_rlx_sys(my_tx_u64 + off, p0);
        tp2_st_u64_rlx_sys(my_tx_u64 + off + 1, p1);
      } else {
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + off, p0);
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + off + 1, p1);
        }
      }
    }
  }

  __threadfence_system();
  __syncthreads();

  unsigned long long t_end = 0ull;
  if (tid == 0) {
    if constexpr (IS_HOST) {
      tp2_st_u32_rel_sys(my_tx_flag + cta_flag_off, seq);
    } else {
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u32_rel_sys(peers.peer_flag[peer] + cta_flag_off, seq);
      }
    }
    // Phase 1B-Sync: ONLY `tid == 0` acquires `N_PEERS` 4-byte flags (zero payload cacheline polling!).
    int local_abort = 0;
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      const uint32_t* fp = peers.my_flag[peer] + cta_flag_off;
      uint32_t spins = 0;
      while (tp2_ld_u32_acq_sys(fp) != seq) {
        if constexpr (kFlagSleepNs > 0u) tp2_nanosleep(kFlagSleepNs);
        if ((++spins & 16383u) == 0u) {
          if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
            local_abort = 1;
            break;
          }
          if (t_end == 0ull) {
            t_end = tp2_gtime() + kTp2WaitNs;
          } else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
            local_abort = 1;
            break;
          }
        }
      }
      if (local_abort) break;
    }
    if (local_abort) s_abort = 1;
  }
  __syncthreads();
  if (s_abort) return;

  // Phase 1B-Read: Branch-free, pipelined coalesced 64-bit reads & canonical global rank sum `0..N_PEERS`.
  float sq_p = 0.0f;
  if constexpr (USE_F16) {
    int q = tid;
    if constexpr (N_PEERS == 1) {
      // 4-way unrolled PCIe/NVLink read pipeline for W=2 (keeps 4 KB/CTA in flight to hide PCIe RTT!).
      for (; q + 3 * kThreads < n_quads; q += 4 * kThreads) {
        const size_t off0 = quad_base + static_cast<size_t>(q);
        const uint64_t rv0 = tp2_ld_u64_rlx_sys(peers.my_data[0] + off0);
        const uint64_t rv1 = tp2_ld_u64_rlx_sys(peers.my_data[0] + off0 + kThreads);
        const uint64_t rv2 = tp2_ld_u64_rlx_sys(peers.my_data[0] + off0 + 2 * kThreads);
        const uint64_t rv3 = tp2_ld_u64_rlx_sys(peers.my_data[0] + off0 + 3 * kThreads);
        const uint64_t rvs[4] = {rv0, rv1, rv2, rv3};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int qi = q + u * kThreads;
          const float4 loc = s4[qi];
          const float2 p01 = tp2_unpack_f16x2(static_cast<uint32_t>(rvs[u]));
          const float2 p23 = tp2_unpack_f16x2(static_cast<uint32_t>(rvs[u] >> 32));
          const float a0 = (r_me == 0) ? __fadd_rn(loc.x, p01.x) : __fadd_rn(p01.x, loc.x);
          const float a1 = (r_me == 0) ? __fadd_rn(loc.y, p01.y) : __fadd_rn(p01.y, loc.y);
          const float a2 = (r_me == 0) ? __fadd_rn(loc.z, p23.x) : __fadd_rn(p23.x, loc.z);
          const float a3 = (r_me == 0) ? __fadd_rn(loc.w, p23.y) : __fadd_rn(p23.y, loc.w);
          s4[qi] = make_float4(a0, a1, a2, a3);
          if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        }
      }
    }
    for (; q + kThreads < n_quads; q += 2 * kThreads) {
      const size_t off0 = quad_base + static_cast<size_t>(q);
      const size_t off1 = off0 + static_cast<size_t>(kThreads);
      uint64_t r0[N_PEERS];
      uint64_t r1[N_PEERS];
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        r0[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off0);
        r1[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off1);
      }
      const float4 loc0 = s4[q];
      const float4 loc1 = s4[q + kThreads];
      float a0 = (r_me == 0) ? loc0.x : 0.0f;
      float a1 = (r_me == 0) ? loc0.y : 0.0f;
      float a2 = (r_me == 0) ? loc0.z : 0.0f;
      float a3 = (r_me == 0) ? loc0.w : 0.0f;
      float b0v = (r_me == 0) ? loc1.x : 0.0f;
      float b1v = (r_me == 0) ? loc1.y : 0.0f;
      float b2v = (r_me == 0) ? loc1.z : 0.0f;
      float b3v = (r_me == 0) ? loc1.w : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const float2 p0_01 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer]));
        const float2 p0_23 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer] >> 32));
        const float2 p1_01 = tp2_unpack_f16x2(static_cast<uint32_t>(r1[peer]));
        const float2 p1_23 = tp2_unpack_f16x2(static_cast<uint32_t>(r1[peer] >> 32));
        if (peer == 0 && r_me > 0) {
          a0 = p0_01.x; a1 = p0_01.y; a2 = p0_23.x; a3 = p0_23.y;
          b0v = p1_01.x; b1v = p1_01.y; b2v = p1_23.x; b3v = p1_23.y;
        } else {
          a0 = __fadd_rn(a0, p0_01.x); a1 = __fadd_rn(a1, p0_01.y);
          a2 = __fadd_rn(a2, p0_23.x); a3 = __fadd_rn(a3, p0_23.y);
          b0v = __fadd_rn(b0v, p1_01.x); b1v = __fadd_rn(b1v, p1_01.y);
          b2v = __fadd_rn(b2v, p1_23.x); b3v = __fadd_rn(b3v, p1_23.y);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, loc0.x); a1 = __fadd_rn(a1, loc0.y);
          a2 = __fadd_rn(a2, loc0.z); a3 = __fadd_rn(a3, loc0.w);
          b0v = __fadd_rn(b0v, loc1.x); b1v = __fadd_rn(b1v, loc1.y);
          b2v = __fadd_rn(b2v, loc1.z); b3v = __fadd_rn(b3v, loc1.w);
        }
      }
      s4[q] = make_float4(a0, a1, a2, a3);
      s4[q + kThreads] = make_float4(b0v, b1v, b2v, b3v);
      if (post_w) {
        sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        sq_p += b0v * b0v + b1v * b1v + b2v * b2v + b3v * b3v;
      }
    }
    for (; q < n_quads; q += kThreads) {
      const size_t off = quad_base + static_cast<size_t>(q);
      uint64_t r0[N_PEERS];
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        r0[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off);
      }
      const float4 loc = s4[q];
      float a0 = (r_me == 0) ? loc.x : 0.0f;
      float a1 = (r_me == 0) ? loc.y : 0.0f;
      float a2 = (r_me == 0) ? loc.z : 0.0f;
      float a3 = (r_me == 0) ? loc.w : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const float2 p01 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer]));
        const float2 p23 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer] >> 32));
        if (peer == 0 && r_me > 0) {
          a0 = p01.x; a1 = p01.y; a2 = p23.x; a3 = p23.y;
        } else {
          a0 = __fadd_rn(a0, p01.x); a1 = __fadd_rn(a1, p01.y);
          a2 = __fadd_rn(a2, p23.x); a3 = __fadd_rn(a3, p23.y);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, loc.x); a1 = __fadd_rn(a1, loc.y);
          a2 = __fadd_rn(a2, loc.z); a3 = __fadd_rn(a3, loc.w);
        }
      }
      s4[q] = make_float4(a0, a1, a2, a3);
      if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }
  } else {
    for (int q = tid; q < n_quads; q += kThreads) {
      const size_t off = (quad_base + static_cast<size_t>(q)) << 1;
      uint64_t rv0[N_PEERS];
      uint64_t rv1[N_PEERS];
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        rv0[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off);
        rv1[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off + 1);
      }
      const float4 loc = s4[q];
      float a0 = (r_me == 0) ? loc.x : 0.0f;
      float a1 = (r_me == 0) ? loc.y : 0.0f;
      float a2 = (r_me == 0) ? loc.z : 0.0f;
      float a3 = (r_me == 0) ? loc.w : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const float px = __uint_as_float(static_cast<uint32_t>(rv0[peer]));
        const float py = __uint_as_float(static_cast<uint32_t>(rv0[peer] >> 32));
        const float pz = __uint_as_float(static_cast<uint32_t>(rv1[peer]));
        const float pw = __uint_as_float(static_cast<uint32_t>(rv1[peer] >> 32));
        if (peer == 0 && r_me > 0) {
          a0 = px; a1 = py; a2 = pz; a3 = pw;
        } else {
          a0 = __fadd_rn(a0, px); a1 = __fadd_rn(a1, py);
          a2 = __fadd_rn(a2, pz); a3 = __fadd_rn(a3, pw);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, loc.x); a1 = __fadd_rn(a1, loc.y);
          a2 = __fadd_rn(a2, loc.z); a3 = __fadd_rn(a3, loc.w);
        }
      }
      s4[q] = make_float4(a0, a1, a2, a3);
      if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }
  }

  Tp2RowBar& bar = d_row_bars[m];
  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (tid == 0) {
      const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
      if (C == 1) {
        s_inv_post = rsqrtf(cta_tot / static_cast<float>(D) + post_eps);
      } else {
        tp2_st_f32_rlx_gpu(&bar.partial_p[cta_id], cta_tot);
        const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_p, 1u) + 1u;
        if (arrived == static_cast<uint32_t>(C)) {
          float full_tot = 0.0f;
          for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_p[c]);
          const float ip = rsqrtf(full_tot / static_cast<float>(D) + post_eps);
          bar.cnt_p = 0u;
          bar.inv_p = ip;
          tp2_st_u32_rel_gpu(&bar.seq_p, seq);
          s_inv_post = ip;
        } else {
          uint32_t spins = 0;
          while (tp2_ld_u32_acq_gpu(&bar.seq_p) != seq) {
            if ((++spins & 16383u) == 0u) {
              if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
                s_abort = 1;
                break;
              }
              if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
              else if (tp2_gtime() > t_end) {
                if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
                s_abort = 1;
                break;
              }
            }
          }
          s_inv_post = tp2_ld_f32_rlx_gpu(&bar.inv_p);
        }
      }
    }
    __syncthreads();
    if (s_abort) return;
    inv_post = s_inv_post;
  }

  // Phase 2: Coalesced float4 Residual Update + BF16 Tap + local `sq_n`.
  float4* r4 = reinterpret_cast<float4*>(d_res + static_cast<size_t>(m) * D + col0);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m) * num_taps + tap_slot) * D + col0)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w + col0);
    for (int i = tid; i < n_quads; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  } else {
    for (int i = tid; i < n_quads; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (tid == 0) {
    const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    if (C == 1) {
      s_inv_next = rsqrtf(cta_tot / static_cast<float>(D) + next_eps);
    } else {
      tp2_st_f32_rlx_gpu(&bar.partial_n[cta_id], cta_tot);
      const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_n, 1u) + 1u;
      if (arrived == static_cast<uint32_t>(C)) {
        float full_tot = 0.0f;
        for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_n[c]);
        const float in_v = rsqrtf(full_tot / static_cast<float>(D) + next_eps);
        bar.cnt_n = 0u;
        bar.inv_n = in_v;
        tp2_st_u32_rel_gpu(&bar.seq_n, seq);
        s_inv_next = in_v;
      } else {
        uint32_t spins = 0;
        while (tp2_ld_u32_acq_gpu(&bar.seq_n) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
              s_abort = 1;
              break;
            }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              s_abort = 1;
              break;
            }
          }
        }
        s_inv_next = tp2_ld_f32_rlx_gpu(&bar.inv_n);
      }
    }
  }
  __syncthreads();
  if (s_abort) return;

  // Phase 3: Apply `next_w` + In-Register FWHT-128/2x64 for blocks `[b0, b1)` straight from SMEM.
  const float inv_next = s_inv_next;
  for (int bl = warp; bl < n_blk; bl += kWarps) {
    const int loc_base = bl * 128 + lane * 4;
    const int glob_b = b0 + bl;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + loc_base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + col0 + loc_base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m, glob_b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// Single-Kernel Row-Sharded 2-Phase Reduce-Scatter + All-Gather Zero-Tag CTA-TORQ (`W = 4`, `M >= 4`):
//   - Cuts wire traffic in HALF (`2.0x` less PCIe P2P / NVLink TX+RX, `2.0x` fewer Host PCIe Non-Posted Reads!):
//     * Each row `m` is owned by `owner = m & 3`.
//     * Phase 1 (Reduce-Scatter): ONLY the 3 non-owners send row `m` to `owner` (1 peer instead of 3 -> 3x less TX!).
//     * Fused Reduce+Broadcast: `owner` polls 3 flags, sums `0->1->2->3` canonically, repacks (exact FP32 or sat FP16x2
//       so ALL 4 ranks see BIT-IDENTICAL sums -> `rk_mm == 0`!), and broadcasts row `m` to the 3 non-owners.
//     * Phase 2 (All-Gather): Non-owners poll ONLY 1 flag (`owner`) and read ONLY 1 row (`4-way` unrolled!).
//     * Buffer & flag disjointness: Phase 1 touches ONLY `owner`'s RX (P2P) / non-owners' TX (Host); Phase 2 touches
//       ONLY non-owners' RX from `owner` (P2P) / `owner`'s own TX (Host). ZERO extra VRAM/Host bytes, 100% MCM sound!
template <bool USE_F16, bool IS_HOST>
static __global__ void __launch_bounds__(128) k_tp4_rsag_cta_torq_fused_norm_rot128(
    const float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D, int C, int my_rank,
    uint64_t* __restrict__ my_tx_u64,
    uint32_t* __restrict__ my_tx_flag,
    TpPeerPtrs4 peers,
    Tp2RowBar* __restrict__ d_row_bars,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  constexpr int kThreads = 128;
  constexpr int kWarps = 4;
  constexpr int kPeers = 3;
  constexpr unsigned int kFlagSleepNs = IS_HOST ? 32u : 16u;
  extern __shared__ float s_buf[];  // `(b1 - b0) * 128` floats
  __shared__ float warp_sums[kWarps];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;
  __shared__ int s_abort;

  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  if (tid == 0) s_abort = (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (s_abort) return;

  const int col0 = b0 << 7;
  const int elems_cta = n_blk << 7;
  const int n_quads = elems_cta >> 2;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > 3) ? 3 : my_rank);
  const int owner = m & 3;
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const size_t quad_base = static_cast<size_t>(m) * static_cast<size_t>(D >> 2) + static_cast<size_t>(b0 << 5);
  const size_t cta_flag_off =
      (static_cast<size_t>(m) * static_cast<size_t>(C) + static_cast<size_t>(cta_id)) *
      static_cast<size_t>(kTpCtaFlagStride);
  const float4* sub4 = reinterpret_cast<const float4*>(d_sub + static_cast<size_t>(m) * D + col0);
  float4* s4 = reinterpret_cast<float4*>(s_buf);

  unsigned long long t_end = 0ull;
  float sq_p = 0.0f;

  if (r_me != owner) {
    const int owner_p = (owner < r_me) ? owner : (owner - 1);
    if constexpr (USE_F16) {
      for (int q = tid; q < n_quads; q += kThreads) {
        const float4 lv = sub4[q];
        const uint64_t pkt = tp2_pack_u64(tp2_pack_f16x2_sat(lv.x, lv.y), tp2_pack_f16x2_sat(lv.z, lv.w));
        const size_t off = quad_base + static_cast<size_t>(q);
        if constexpr (IS_HOST) {
          tp2_st_u64_rlx_sys(my_tx_u64 + off, pkt);
        } else {
          tp2_st_u64_rlx_sys(peers.peer_data[owner_p] + off, pkt);
        }
      }
    } else {
      for (int q = tid; q < n_quads; q += kThreads) {
        const float4 lv = sub4[q];
        const uint64_t p0 = tp2_pack_u64(__float_as_uint(lv.x), __float_as_uint(lv.y));
        const uint64_t p1 = tp2_pack_u64(__float_as_uint(lv.z), __float_as_uint(lv.w));
        const size_t off = (quad_base + static_cast<size_t>(q)) << 1;
        if constexpr (IS_HOST) {
          tp2_st_u64_rlx_sys(my_tx_u64 + off, p0);
          tp2_st_u64_rlx_sys(my_tx_u64 + off + 1, p1);
        } else {
          tp2_st_u64_rlx_sys(peers.peer_data[owner_p] + off, p0);
          tp2_st_u64_rlx_sys(peers.peer_data[owner_p] + off + 1, p1);
        }
      }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
      if constexpr (IS_HOST) {
        tp2_st_u32_rel_sys(my_tx_flag + cta_flag_off, seq);
      } else {
        tp2_st_u32_rel_sys(peers.peer_flag[owner_p] + cta_flag_off, seq);
      }
      const uint32_t* fp = peers.my_flag[owner_p] + cta_flag_off;
      uint32_t spins = 0;
      while (tp2_ld_u32_acq_sys(fp) != seq) {
        if constexpr (kFlagSleepNs > 0u) tp2_nanosleep(kFlagSleepNs);
        if ((++spins & 16383u) == 0u) {
          if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
            s_abort = 1;
            break;
          }
          if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
          else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
            s_abort = 1;
            break;
          }
        }
      }
    }
    __syncthreads();
    if (s_abort) return;

    if constexpr (USE_F16) {
      int q = tid;
      for (; q + 3 * kThreads < n_quads; q += 4 * kThreads) {
        const size_t off0 = quad_base + static_cast<size_t>(q);
        const uint64_t rvs[4] = {
            tp2_ld_u64_rlx_sys(peers.my_data[owner_p] + off0),
            tp2_ld_u64_rlx_sys(peers.my_data[owner_p] + off0 + kThreads),
            tp2_ld_u64_rlx_sys(peers.my_data[owner_p] + off0 + 2 * kThreads),
            tp2_ld_u64_rlx_sys(peers.my_data[owner_p] + off0 + 3 * kThreads)};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const float2 p01 = tp2_unpack_f16x2(static_cast<uint32_t>(rvs[u]));
          const float2 p23 = tp2_unpack_f16x2(static_cast<uint32_t>(rvs[u] >> 32));
          s4[q + u * kThreads] = make_float4(p01.x, p01.y, p23.x, p23.y);
          if (post_w) sq_p += p01.x * p01.x + p01.y * p01.y + p23.x * p23.x + p23.y * p23.y;
        }
      }
      for (; q < n_quads; q += kThreads) {
        const uint64_t rv = tp2_ld_u64_rlx_sys(peers.my_data[owner_p] + quad_base + static_cast<size_t>(q));
        const float2 p01 = tp2_unpack_f16x2(static_cast<uint32_t>(rv));
        const float2 p23 = tp2_unpack_f16x2(static_cast<uint32_t>(rv >> 32));
        s4[q] = make_float4(p01.x, p01.y, p23.x, p23.y);
        if (post_w) sq_p += p01.x * p01.x + p01.y * p01.y + p23.x * p23.x + p23.y * p23.y;
      }
    } else {
      for (int q = tid; q < n_quads; q += kThreads) {
        const size_t off = (quad_base + static_cast<size_t>(q)) << 1;
        const uint64_t rv0 = tp2_ld_u64_rlx_sys(peers.my_data[owner_p] + off);
        const uint64_t rv1 = tp2_ld_u64_rlx_sys(peers.my_data[owner_p] + off + 1);
        const float a0 = __uint_as_float(static_cast<uint32_t>(rv0));
        const float a1 = __uint_as_float(static_cast<uint32_t>(rv0 >> 32));
        const float a2 = __uint_as_float(static_cast<uint32_t>(rv1));
        const float a3 = __uint_as_float(static_cast<uint32_t>(rv1 >> 32));
        s4[q] = make_float4(a0, a1, a2, a3);
        if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
      }
    }
  } else {
    if constexpr (USE_F16) {
      for (int q = tid; q < n_quads; q += kThreads) {
        const float4 lv = sub4[q];
        const float2 f01 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(lv.x, lv.y));
        const float2 f23 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(lv.z, lv.w));
        s4[q] = make_float4(f01.x, f01.y, f23.x, f23.y);
      }
    } else {
      for (int q = tid; q < n_quads; q += kThreads) {
        s4[q] = sub4[q];
      }
    }
    if (tid == 0) {
      int local_abort = 0;
#pragma unroll
      for (int peer = 0; peer < kPeers; ++peer) {
        const uint32_t* fp = peers.my_flag[peer] + cta_flag_off;
        uint32_t spins = 0;
        while (tp2_ld_u32_acq_sys(fp) != seq) {
          if constexpr (kFlagSleepNs > 0u) tp2_nanosleep(kFlagSleepNs);
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
              local_abort = 1;
              break;
            }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              local_abort = 1;
              break;
            }
          }
        }
        if (local_abort) break;
      }
      if (local_abort) s_abort = 1;
    }
    __syncthreads();
    if (s_abort) return;

    if constexpr (USE_F16) {
      int q = tid;
      for (; q + kThreads < n_quads; q += 2 * kThreads) {
        const size_t off0 = quad_base + static_cast<size_t>(q);
        const size_t off1 = off0 + static_cast<size_t>(kThreads);
        uint64_t r0[kPeers], r1[kPeers];
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          r0[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off0);
          r1[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off1);
        }
        const float4 loc0 = s4[q];
        const float4 loc1 = s4[q + kThreads];
        float a0 = (r_me == 0) ? loc0.x : 0.0f, a1 = (r_me == 0) ? loc0.y : 0.0f;
        float a2 = (r_me == 0) ? loc0.z : 0.0f, a3 = (r_me == 0) ? loc0.w : 0.0f;
        float b0v = (r_me == 0) ? loc1.x : 0.0f, b1v = (r_me == 0) ? loc1.y : 0.0f;
        float b2v = (r_me == 0) ? loc1.z : 0.0f, b3v = (r_me == 0) ? loc1.w : 0.0f;
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          const float2 p0_01 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer]));
          const float2 p0_23 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer] >> 32));
          const float2 p1_01 = tp2_unpack_f16x2(static_cast<uint32_t>(r1[peer]));
          const float2 p1_23 = tp2_unpack_f16x2(static_cast<uint32_t>(r1[peer] >> 32));
          if (peer == 0 && r_me > 0) {
            a0 = p0_01.x; a1 = p0_01.y; a2 = p0_23.x; a3 = p0_23.y;
            b0v = p1_01.x; b1v = p1_01.y; b2v = p1_23.x; b3v = p1_23.y;
          } else {
            a0 = __fadd_rn(a0, p0_01.x); a1 = __fadd_rn(a1, p0_01.y);
            a2 = __fadd_rn(a2, p0_23.x); a3 = __fadd_rn(a3, p0_23.y);
            b0v = __fadd_rn(b0v, p1_01.x); b1v = __fadd_rn(b1v, p1_01.y);
            b2v = __fadd_rn(b2v, p1_23.x); b3v = __fadd_rn(b3v, p1_23.y);
          }
          if (peer + 1 == r_me) {
            a0 = __fadd_rn(a0, loc0.x); a1 = __fadd_rn(a1, loc0.y);
            a2 = __fadd_rn(a2, loc0.z); a3 = __fadd_rn(a3, loc0.w);
            b0v = __fadd_rn(b0v, loc1.x); b1v = __fadd_rn(b1v, loc1.y);
            b2v = __fadd_rn(b2v, loc1.z); b3v = __fadd_rn(b3v, loc1.w);
          }
        }
        const uint32_t s0_01 = tp2_pack_f16x2_sat(a0, a1), s0_23 = tp2_pack_f16x2_sat(a2, a3);
        const uint32_t s1_01 = tp2_pack_f16x2_sat(b0v, b1v), s1_23 = tp2_pack_f16x2_sat(b2v, b3v);
        const uint64_t pkt0 = tp2_pack_u64(s0_01, s0_23);
        const uint64_t pkt1 = tp2_pack_u64(s1_01, s1_23);
        if constexpr (IS_HOST) {
          tp2_st_u64_rlx_sys(my_tx_u64 + off0, pkt0);
          tp2_st_u64_rlx_sys(my_tx_u64 + off1, pkt1);
        } else {
#pragma unroll
          for (int peer = 0; peer < kPeers; ++peer) {
            tp2_st_u64_rlx_sys(peers.peer_data[peer] + off0, pkt0);
            tp2_st_u64_rlx_sys(peers.peer_data[peer] + off1, pkt1);
          }
        }
        const float2 u0_01 = tp2_unpack_f16x2(s0_01), u0_23 = tp2_unpack_f16x2(s0_23);
        const float2 u1_01 = tp2_unpack_f16x2(s1_01), u1_23 = tp2_unpack_f16x2(s1_23);
        s4[q] = make_float4(u0_01.x, u0_01.y, u0_23.x, u0_23.y);
        s4[q + kThreads] = make_float4(u1_01.x, u1_01.y, u1_23.x, u1_23.y);
        if (post_w) {
          sq_p += u0_01.x * u0_01.x + u0_01.y * u0_01.y + u0_23.x * u0_23.x + u0_23.y * u0_23.y;
          sq_p += u1_01.x * u1_01.x + u1_01.y * u1_01.y + u1_23.x * u1_23.x + u1_23.y * u1_23.y;
        }
      }
      for (; q < n_quads; q += kThreads) {
        const size_t off = quad_base + static_cast<size_t>(q);
        uint64_t r0[kPeers];
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) r0[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off);
        const float4 loc = s4[q];
        float a0 = (r_me == 0) ? loc.x : 0.0f, a1 = (r_me == 0) ? loc.y : 0.0f;
        float a2 = (r_me == 0) ? loc.z : 0.0f, a3 = (r_me == 0) ? loc.w : 0.0f;
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          const float2 p01 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer]));
          const float2 p23 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer] >> 32));
          if (peer == 0 && r_me > 0) {
            a0 = p01.x; a1 = p01.y; a2 = p23.x; a3 = p23.y;
          } else {
            a0 = __fadd_rn(a0, p01.x); a1 = __fadd_rn(a1, p01.y);
            a2 = __fadd_rn(a2, p23.x); a3 = __fadd_rn(a3, p23.y);
          }
          if (peer + 1 == r_me) {
            a0 = __fadd_rn(a0, loc.x); a1 = __fadd_rn(a1, loc.y);
            a2 = __fadd_rn(a2, loc.z); a3 = __fadd_rn(a3, loc.w);
          }
        }
        const uint32_t s01 = tp2_pack_f16x2_sat(a0, a1), s23 = tp2_pack_f16x2_sat(a2, a3);
        const uint64_t pkt = tp2_pack_u64(s01, s23);
        if constexpr (IS_HOST) {
          tp2_st_u64_rlx_sys(my_tx_u64 + off, pkt);
        } else {
#pragma unroll
          for (int peer = 0; peer < kPeers; ++peer) tp2_st_u64_rlx_sys(peers.peer_data[peer] + off, pkt);
        }
        const float2 u01 = tp2_unpack_f16x2(s01), u23 = tp2_unpack_f16x2(s23);
        s4[q] = make_float4(u01.x, u01.y, u23.x, u23.y);
        if (post_w) sq_p += u01.x * u01.x + u01.y * u01.y + u23.x * u23.x + u23.y * u23.y;
      }
    } else {
      for (int q = tid; q < n_quads; q += kThreads) {
        const size_t off = (quad_base + static_cast<size_t>(q)) << 1;
        uint64_t rv0[kPeers], rv1[kPeers];
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          rv0[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off);
          rv1[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + off + 1);
        }
        const float4 loc = s4[q];
        float a0 = (r_me == 0) ? loc.x : 0.0f, a1 = (r_me == 0) ? loc.y : 0.0f;
        float a2 = (r_me == 0) ? loc.z : 0.0f, a3 = (r_me == 0) ? loc.w : 0.0f;
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          const float px = __uint_as_float(static_cast<uint32_t>(rv0[peer]));
          const float py = __uint_as_float(static_cast<uint32_t>(rv0[peer] >> 32));
          const float pz = __uint_as_float(static_cast<uint32_t>(rv1[peer]));
          const float pw = __uint_as_float(static_cast<uint32_t>(rv1[peer] >> 32));
          if (peer == 0 && r_me > 0) {
            a0 = px; a1 = py; a2 = pz; a3 = pw;
          } else {
            a0 = __fadd_rn(a0, px); a1 = __fadd_rn(a1, py);
            a2 = __fadd_rn(a2, pz); a3 = __fadd_rn(a3, pw);
          }
          if (peer + 1 == r_me) {
            a0 = __fadd_rn(a0, loc.x); a1 = __fadd_rn(a1, loc.y);
            a2 = __fadd_rn(a2, loc.z); a3 = __fadd_rn(a3, loc.w);
          }
        }
        const uint64_t p0 = tp2_pack_u64(__float_as_uint(a0), __float_as_uint(a1));
        const uint64_t p1 = tp2_pack_u64(__float_as_uint(a2), __float_as_uint(a3));
        if constexpr (IS_HOST) {
          tp2_st_u64_rlx_sys(my_tx_u64 + off, p0);
          tp2_st_u64_rlx_sys(my_tx_u64 + off + 1, p1);
        } else {
#pragma unroll
          for (int peer = 0; peer < kPeers; ++peer) {
            tp2_st_u64_rlx_sys(peers.peer_data[peer] + off, p0);
            tp2_st_u64_rlx_sys(peers.peer_data[peer] + off + 1, p1);
          }
        }
        s4[q] = make_float4(a0, a1, a2, a3);
        if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
      }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
      if constexpr (IS_HOST) {
        tp2_st_u32_rel_sys(my_tx_flag + cta_flag_off, seq);
      } else {
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          tp2_st_u32_rel_sys(peers.peer_flag[peer] + cta_flag_off, seq);
        }
      }
    }
  }

  Tp2RowBar& bar = d_row_bars[m];
  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (tid == 0) {
      const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
      if (C == 1) {
        s_inv_post = rsqrtf(cta_tot / static_cast<float>(D) + post_eps);
      } else {
        tp2_st_f32_rlx_gpu(&bar.partial_p[cta_id], cta_tot);
        const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_p, 1u) + 1u;
        if (arrived == static_cast<uint32_t>(C)) {
          float full_tot = 0.0f;
          for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_p[c]);
          const float ip = rsqrtf(full_tot / static_cast<float>(D) + post_eps);
          bar.cnt_p = 0u;
          bar.inv_p = ip;
          tp2_st_u32_rel_gpu(&bar.seq_p, seq);
          s_inv_post = ip;
        } else {
          uint32_t spins = 0;
          while (tp2_ld_u32_acq_gpu(&bar.seq_p) != seq) {
            if ((++spins & 16383u) == 0u) {
              if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
                s_abort = 1;
                break;
              }
              if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
              else if (tp2_gtime() > t_end) {
                if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
                s_abort = 1;
                break;
              }
            }
          }
          s_inv_post = tp2_ld_f32_rlx_gpu(&bar.inv_p);
        }
      }
    }
    __syncthreads();
    if (s_abort) return;
    inv_post = s_inv_post;
  } else {
    __syncthreads();
  }

  float4* r4 = reinterpret_cast<float4*>(d_res + static_cast<size_t>(m) * D + col0);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m) * num_taps + tap_slot) * D + col0)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w + col0);
    for (int i = tid; i < n_quads; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
    }
  } else {
    for (int i = tid; i < n_quads; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (tid == 0) {
    const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    if (C == 1) {
      s_inv_next = rsqrtf(cta_tot / static_cast<float>(D) + next_eps);
    } else {
      tp2_st_f32_rlx_gpu(&bar.partial_n[cta_id], cta_tot);
      const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_n, 1u) + 1u;
      if (arrived == static_cast<uint32_t>(C)) {
        float full_tot = 0.0f;
        for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_n[c]);
        const float in_v = rsqrtf(full_tot / static_cast<float>(D) + next_eps);
        bar.cnt_n = 0u;
        bar.inv_n = in_v;
        tp2_st_u32_rel_gpu(&bar.seq_n, seq);
        s_inv_next = in_v;
      } else {
        uint32_t spins = 0;
        while (tp2_ld_u32_acq_gpu(&bar.seq_n) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
              s_abort = 1;
              break;
            }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              s_abort = 1;
              break;
            }
          }
        }
        s_inv_next = tp2_ld_f32_rlx_gpu(&bar.inv_n);
      }
    }
  }
  __syncthreads();
  if (s_abort) return;

  const float inv_next = s_inv_next;
  for (int bl = warp; bl < n_blk; bl += kWarps) {
    const int loc_base = bl * 128 + lane * 4;
    const int glob_b = b0 + bl;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + loc_base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + col0 + loc_base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m, glob_b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// General Element-Wise Zero-Tag CTA-TORQ AllReduce (`NVLink`, `PCIe-P2P`, & `Host-TORQ`, arbitrary `total >= 1`).
template <bool USE_F16, int N_PEERS, bool IS_HOST>
static __global__ void __launch_bounds__(256) k_tpn_cta_torq_allreduce(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total, int my_rank,
    uint64_t* __restrict__ my_tx_u64,
    uint32_t* __restrict__ my_tx_flag,
    TpPeerPtrs4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  constexpr unsigned int kFlagSleepNs = IS_HOST ? 32u : 16u;
  __shared__ int s_abort;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) s_abort = (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (s_abort) return;

  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid_g = cta_id * 256 + tid;
  const int grid_stride = static_cast<int>(gridDim.x) * 256;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);
  const size_t cta_flag_off = static_cast<size_t>(cta_id) * static_cast<size_t>(kTpCtaFlagStride);

  if constexpr (USE_F16) {
    const int n_quads = (total + 3) >> 2;
    for (int q = tid_g; q < n_quads; q += grid_stride) {
      const int base = q << 2;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
      const float v3 = (base + 3 < total) ? d_buf[base + 3] : 0.0f;
      const uint64_t pkt = tp2_pack_u64(tp2_pack_f16x2_sat(v0, v1), tp2_pack_f16x2_sat(v2, v3));
      if constexpr (IS_HOST) {
        tp2_st_u64_rlx_sys(my_tx_u64 + q, pkt);
      } else {
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + q, pkt);
        }
      }
    }
  } else {
    const int n_pairs = (total + 1) >> 1;
    for (int p = tid_g; p < n_pairs; p += grid_stride) {
      const int base = p << 1;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const uint64_t pkt = tp2_pack_u64(__float_as_uint(v0), __float_as_uint(v1));
      if constexpr (IS_HOST) {
        tp2_st_u64_rlx_sys(my_tx_u64 + p, pkt);
      } else {
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + p, pkt);
        }
      }
    }
  }

  __threadfence_system();
  __syncthreads();

  if (tid == 0) {
    if constexpr (IS_HOST) {
      tp2_st_u32_rel_sys(my_tx_flag + cta_flag_off, seq);
    } else {
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        tp2_st_u32_rel_sys(peers.peer_flag[peer] + cta_flag_off, seq);
      }
    }
    unsigned long long t_end = 0ull;
    int local_abort = 0;
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      const uint32_t* fp = peers.my_flag[peer] + cta_flag_off;
      uint32_t spins = 0;
      while (tp2_ld_u32_acq_sys(fp) != seq) {
        if constexpr (kFlagSleepNs > 0u) tp2_nanosleep(kFlagSleepNs);
        if ((++spins & 16383u) == 0u) {
          if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
            local_abort = 1;
            break;
          }
          if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
          else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
            local_abort = 1;
            break;
          }
        }
      }
      if (local_abort) break;
    }
    if (local_abort) s_abort = 1;
  }
  __syncthreads();
  if (s_abort) return;

  if constexpr (USE_F16) {
    const int n_quads = (total + 3) >> 2;
    for (int q = tid_g; q < n_quads; q += grid_stride) {
      uint64_t r0[N_PEERS];
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        r0[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + q);
      }
      const int base = q << 2;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
      const float v3 = (base + 3 < total) ? d_buf[base + 3] : 0.0f;
      const float2 l01 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v0, v1));
      const float2 l23 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v2, v3));
      float a0 = (r_me == 0) ? l01.x : 0.0f;
      float a1 = (r_me == 0) ? l01.y : 0.0f;
      float a2 = (r_me == 0) ? l23.x : 0.0f;
      float a3 = (r_me == 0) ? l23.y : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const float2 p01 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer]));
        const float2 p23 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer] >> 32));
        if (peer == 0 && r_me > 0) {
          a0 = p01.x; a1 = p01.y; a2 = p23.x; a3 = p23.y;
        } else {
          a0 = __fadd_rn(a0, p01.x); a1 = __fadd_rn(a1, p01.y);
          a2 = __fadd_rn(a2, p23.x); a3 = __fadd_rn(a3, p23.y);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, l01.x); a1 = __fadd_rn(a1, l01.y);
          a2 = __fadd_rn(a2, l23.x); a3 = __fadd_rn(a3, l23.y);
        }
      }
      if (d_res_x_opt != nullptr) {
        d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], a0);
        if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], a1);
        if (base + 2 < total) d_res_x_opt[base + 2] = __fadd_rn(d_res_x_opt[base + 2], a2);
        if (base + 3 < total) d_res_x_opt[base + 3] = __fadd_rn(d_res_x_opt[base + 3], a3);
      } else {
        d_buf[base] = a0;
        if (base + 1 < total) d_buf[base + 1] = a1;
        if (base + 2 < total) d_buf[base + 2] = a2;
        if (base + 3 < total) d_buf[base + 3] = a3;
      }
    }
  } else {
    const int n_pairs = (total + 1) >> 1;
    for (int p = tid_g; p < n_pairs; p += grid_stride) {
      uint64_t r0[N_PEERS];
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        r0[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + p);
      }
      const int base = p << 1;
      const float l0 = d_buf[base];
      const float l1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      float a0 = (r_me == 0) ? l0 : 0.0f;
      float a1 = (r_me == 0) ? l1 : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const float px = __uint_as_float(static_cast<uint32_t>(r0[peer]));
        const float py = __uint_as_float(static_cast<uint32_t>(r0[peer] >> 32));
        if (peer == 0 && r_me > 0) {
          a0 = px; a1 = py;
        } else {
          a0 = __fadd_rn(a0, px); a1 = __fadd_rn(a1, py);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, l0); a1 = __fadd_rn(a1, l1);
        }
      }
      if (d_res_x_opt != nullptr) {
        d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], a0);
        if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], a1);
      } else {
        d_buf[base] = a0;
        if (base + 1 < total) d_buf[base + 1] = a1;
      }
    }
  }
}

// CTA-Sharded 2-Phase Reduce-Scatter + All-Gather Zero-Tag CTA-TORQ AllReduce (`W = 4`, `PCIe-P2P`, `grid % 4 == 0`).
// Cuts DFlash-2 & unfused TP=4 PCIe P2P wire traffic by 2.0x (`owner = cta_id & 3`, ZERO extra VRAM, bit-exact!).
template <bool USE_F16>
static __global__ void __launch_bounds__(256) k_tp4_rsag_cta_torq_allreduce(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total, int my_rank,
    TpPeerPtrs4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  constexpr int kPeers = 3;
  constexpr unsigned int kFlagSleepNs = 16u;
  __shared__ int s_abort;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) s_abort = (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (s_abort) return;

  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid_g = cta_id * 256 + tid;
  const int grid_stride = static_cast<int>(gridDim.x) * 256;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > 3) ? 3 : my_rank);
  const int owner = cta_id & 3;
  const size_t cta_flag_off = static_cast<size_t>(cta_id) * static_cast<size_t>(kTpCtaFlagStride);
  unsigned long long t_end = 0ull;

  if (r_me != owner) {
    const int owner_p = (owner < r_me) ? owner : (owner - 1);
    if constexpr (USE_F16) {
      const int n_quads = (total + 3) >> 2;
      for (int q = tid_g; q < n_quads; q += grid_stride) {
        const int base = q << 2;
        const float v0 = d_buf[base];
        const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
        const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
        const float v3 = (base + 3 < total) ? d_buf[base + 3] : 0.0f;
        const uint64_t pkt = tp2_pack_u64(tp2_pack_f16x2_sat(v0, v1), tp2_pack_f16x2_sat(v2, v3));
        tp2_st_u64_rlx_sys(peers.peer_data[owner_p] + q, pkt);
      }
    } else {
      const int n_pairs = (total + 1) >> 1;
      for (int p = tid_g; p < n_pairs; p += grid_stride) {
        const int base = p << 1;
        const float v0 = d_buf[base];
        const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
        tp2_st_u64_rlx_sys(peers.peer_data[owner_p] + p, tp2_pack_u64(__float_as_uint(v0), __float_as_uint(v1)));
      }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
      tp2_st_u32_rel_sys(peers.peer_flag[owner_p] + cta_flag_off, seq);
      const uint32_t* fp = peers.my_flag[owner_p] + cta_flag_off;
      uint32_t spins = 0;
      while (tp2_ld_u32_acq_sys(fp) != seq) {
        tp2_nanosleep(kFlagSleepNs);
        if ((++spins & 16383u) == 0u) {
          if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) { s_abort = 1; break; }
          if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
          else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
            s_abort = 1; break;
          }
        }
      }
    }
    __syncthreads();
    if (s_abort) return;

    if constexpr (USE_F16) {
      const int n_quads = (total + 3) >> 2;
      for (int q = tid_g; q < n_quads; q += grid_stride) {
        const uint64_t rv = tp2_ld_u64_rlx_sys(peers.my_data[owner_p] + q);
        const float2 p01 = tp2_unpack_f16x2(static_cast<uint32_t>(rv));
        const float2 p23 = tp2_unpack_f16x2(static_cast<uint32_t>(rv >> 32));
        const int base = q << 2;
        if (d_res_x_opt != nullptr) {
          d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], p01.x);
          if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], p01.y);
          if (base + 2 < total) d_res_x_opt[base + 2] = __fadd_rn(d_res_x_opt[base + 2], p23.x);
          if (base + 3 < total) d_res_x_opt[base + 3] = __fadd_rn(d_res_x_opt[base + 3], p23.y);
        } else {
          d_buf[base] = p01.x;
          if (base + 1 < total) d_buf[base + 1] = p01.y;
          if (base + 2 < total) d_buf[base + 2] = p23.x;
          if (base + 3 < total) d_buf[base + 3] = p23.y;
        }
      }
    } else {
      const int n_pairs = (total + 1) >> 1;
      for (int p = tid_g; p < n_pairs; p += grid_stride) {
        const uint64_t rv = tp2_ld_u64_rlx_sys(peers.my_data[owner_p] + p);
        const float a0 = __uint_as_float(static_cast<uint32_t>(rv));
        const float a1 = __uint_as_float(static_cast<uint32_t>(rv >> 32));
        const int base = p << 1;
        if (d_res_x_opt != nullptr) {
          d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], a0);
          if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], a1);
        } else {
          d_buf[base] = a0;
          if (base + 1 < total) d_buf[base + 1] = a1;
        }
      }
    }
  } else {
    if (tid == 0) {
      int local_abort = 0;
#pragma unroll
      for (int peer = 0; peer < kPeers; ++peer) {
        const uint32_t* fp = peers.my_flag[peer] + cta_flag_off;
        uint32_t spins = 0;
        while (tp2_ld_u32_acq_sys(fp) != seq) {
          tp2_nanosleep(kFlagSleepNs);
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) { local_abort = 1; break; }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              local_abort = 1; break;
            }
          }
        }
        if (local_abort) break;
      }
      if (local_abort) s_abort = 1;
    }
    __syncthreads();
    if (s_abort) return;

    if constexpr (USE_F16) {
      const int n_quads = (total + 3) >> 2;
      for (int q = tid_g; q < n_quads; q += grid_stride) {
        uint64_t r0[kPeers];
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) r0[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + q);
        const int base = q << 2;
        const float v0 = d_buf[base];
        const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
        const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
        const float v3 = (base + 3 < total) ? d_buf[base + 3] : 0.0f;
        const float2 l01 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v0, v1));
        const float2 l23 = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v2, v3));
        float a0 = (r_me == 0) ? l01.x : 0.0f, a1 = (r_me == 0) ? l01.y : 0.0f;
        float a2 = (r_me == 0) ? l23.x : 0.0f, a3 = (r_me == 0) ? l23.y : 0.0f;
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          const float2 p01 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer]));
          const float2 p23 = tp2_unpack_f16x2(static_cast<uint32_t>(r0[peer] >> 32));
          if (peer == 0 && r_me > 0) {
            a0 = p01.x; a1 = p01.y; a2 = p23.x; a3 = p23.y;
          } else {
            a0 = __fadd_rn(a0, p01.x); a1 = __fadd_rn(a1, p01.y);
            a2 = __fadd_rn(a2, p23.x); a3 = __fadd_rn(a3, p23.y);
          }
          if (peer + 1 == r_me) {
            a0 = __fadd_rn(a0, l01.x); a1 = __fadd_rn(a1, l01.y);
            a2 = __fadd_rn(a2, l23.x); a3 = __fadd_rn(a3, l23.y);
          }
        }
        const uint32_t s01 = tp2_pack_f16x2_sat(a0, a1), s23 = tp2_pack_f16x2_sat(a2, a3);
        const uint64_t pkt = tp2_pack_u64(s01, s23);
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) tp2_st_u64_rlx_sys(peers.peer_data[peer] + q, pkt);
        const float2 u01 = tp2_unpack_f16x2(s01), u23 = tp2_unpack_f16x2(s23);
        if (d_res_x_opt != nullptr) {
          d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], u01.x);
          if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], u01.y);
          if (base + 2 < total) d_res_x_opt[base + 2] = __fadd_rn(d_res_x_opt[base + 2], u23.x);
          if (base + 3 < total) d_res_x_opt[base + 3] = __fadd_rn(d_res_x_opt[base + 3], u23.y);
        } else {
          d_buf[base] = u01.x;
          if (base + 1 < total) d_buf[base + 1] = u01.y;
          if (base + 2 < total) d_buf[base + 2] = u23.x;
          if (base + 3 < total) d_buf[base + 3] = u23.y;
        }
      }
    } else {
      const int n_pairs = (total + 1) >> 1;
      for (int p = tid_g; p < n_pairs; p += grid_stride) {
        uint64_t r0[kPeers];
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) r0[peer] = tp2_ld_u64_rlx_sys(peers.my_data[peer] + p);
        const int base = p << 1;
        const float l0 = d_buf[base];
        const float l1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
        float a0 = (r_me == 0) ? l0 : 0.0f, a1 = (r_me == 0) ? l1 : 0.0f;
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) {
          const float px = __uint_as_float(static_cast<uint32_t>(r0[peer]));
          const float py = __uint_as_float(static_cast<uint32_t>(r0[peer] >> 32));
          if (peer == 0 && r_me > 0) {
            a0 = px; a1 = py;
          } else {
            a0 = __fadd_rn(a0, px); a1 = __fadd_rn(a1, py);
          }
          if (peer + 1 == r_me) {
            a0 = __fadd_rn(a0, l0); a1 = __fadd_rn(a1, l1);
          }
        }
        const uint64_t pkt = tp2_pack_u64(__float_as_uint(a0), __float_as_uint(a1));
#pragma unroll
        for (int peer = 0; peer < kPeers; ++peer) tp2_st_u64_rlx_sys(peers.peer_data[peer] + p, pkt);
        if (d_res_x_opt != nullptr) {
          d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], a0);
          if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], a1);
        } else {
          d_buf[base] = a0;
          if (base + 1 < total) d_buf[base + 1] = a1;
        }
      }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
#pragma unroll
      for (int peer = 0; peer < kPeers; ++peer) {
        tp2_st_u32_rel_sys(peers.peer_flag[peer] + cta_flag_off, seq);
      }
    }
  }
}

// =================================================================================================
// 2B. PCIe Direct P2P & Mapped-Host Tear-Free Scalar-u64 LL8 Fallback (`VXD_TP_HOST_LL8=1`)
// =================================================================================================

// FUSED Multi-CTA PCIe LL8 AllReduce (Direct BAR1 P2P when `IS_HOST=false`, Mapped-Host when `IS_HOST=true`)
// -> PostNorm -> Residual -> LayerScalar -> BF16 Tap -> NextRMSNorm -> FWHT-128/2x64!
// Uses single aligned 64-bit scalar `st/ld.relaxed.sys.global.u64` (`{payload32, seq32}`):
//   - 100% tear-free & zero per-packet release fence stall (full PCIe write-combining bursts!)
//   - `USE_F16=true` packs `2x FP16 + seq` per 8B (`2x` less PCIe traffic!).
//   - `IS_HOST=true` writes ONCE to `my_tx_u64` (saving `3x` TX traffic on PCIe 4-GPU!).
template <bool USE_F16, int N_PEERS, bool IS_HOST>
static __global__ void __launch_bounds__(128) k_tpn_ll8_fused_norm_rot128(
    const float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D, int C, int my_rank,
    uint64_t* __restrict__ my_tx_u64,  // Used only when IS_HOST == true
    TpPeerPtrs4 peers,                 // IS_HOST: my_data[p]=peer_rx; P2P: peer_data[p]=peer_inbox, my_data[p]=my_inbox
    Tp2RowBar* __restrict__ d_row_bars,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  constexpr int kThreads = 128;
  constexpr int kWarps = 4;
  constexpr unsigned int kSleepNs = IS_HOST ? 32u : 16u;
  extern __shared__ float s_buf[];  // `(b1 - b0) * 128` floats
  __shared__ float warp_sums[kWarps];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;
  __shared__ int s_abort;

  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  if (tid == 0) s_abort = (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) ? 1 : 0;
  __syncthreads();
  if (s_abort) return;

  const int col0 = b0 << 7;
  const int elems_cta = n_blk << 7;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const float* sub_cta = d_sub + static_cast<size_t>(m) * D + col0;

  float sq_p = 0.0f;
  int timed_out = 0;
  unsigned long long t_end = 0ull;

  if constexpr (USE_F16) {
    const int n_pkts = elems_cta >> 1;  // `n_blk * 64`
    const size_t pkt_base = static_cast<size_t>(m) * static_cast<size_t>(D >> 1) + static_cast<size_t>(b0 << 6);
    const float2* sub2 = reinterpret_cast<const float2*>(sub_cta);
    float2* s2 = reinterpret_cast<float2*>(s_buf);

    // Phase 1A: Burst-write all 64-bit `{f16x2, seq}` packets.
    for (int p = tid; p < n_pkts; p += kThreads) {
      const float2 lv = sub2[p];
      const uint32_t q = tp2_pack_f16x2_sat(lv.x, lv.y);
      s2[p] = tp2_unpack_f16x2(q);
      const uint64_t pkt = tp2_pack_u64(q, seq);
      const size_t off = pkt_base + static_cast<size_t>(p);
      if constexpr (IS_HOST) {
        tp2_st_u64_rlx_sys(my_tx_u64 + off, pkt);
      } else {
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + off, pkt);
        }
      }
    }

    // Phase 1B: Poll all peer 64-bit packets and reduce in canonical global rank order `0..N_PEERS`.
    for (int p = tid; p < n_pkts; p += kThreads) {
      const float2 loc = s2[p];
      float a0 = (r_me == 0) ? loc.x : 0.0f;
      float a1 = (r_me == 0) ? loc.y : 0.0f;
      const size_t off = pkt_base + static_cast<size_t>(p);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint64_t* mp = peers.my_data[peer] + off;
        uint64_t rv;
        uint32_t spins = 0;
        while (static_cast<uint32_t>((rv = tp2_ld_u64_rlx_sys(mp)) >> 32) != seq) {
          tp2_nanosleep(kSleepNs);
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
              timed_out = 1;
              break;
            }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              timed_out = 1;
              break;
            }
          }
        }
        if (timed_out) break;
        const float2 pf = tp2_unpack_f16x2(static_cast<uint32_t>(rv));
        if (peer == 0 && r_me > 0) {
          a0 = pf.x; a1 = pf.y;
        } else {
          a0 = __fadd_rn(a0, pf.x);
          a1 = __fadd_rn(a1, pf.y);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, loc.x);
          a1 = __fadd_rn(a1, loc.y);
        }
      }
      if (timed_out) break;
      s2[p] = make_float2(a0, a1);
      if (post_w) sq_p += a0 * a0 + a1 * a1;
    }
  } else {
    const size_t pkt_base = static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(col0);
    for (int i = tid; i < elems_cta; i += kThreads) {
      const float lv = sub_cta[i];
      s_buf[i] = lv;
      const uint64_t pkt = tp2_pack_u64(__float_as_uint(lv), seq);
      const size_t off = pkt_base + static_cast<size_t>(i);
      if constexpr (IS_HOST) {
        tp2_st_u64_rlx_sys(my_tx_u64 + off, pkt);
      } else {
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + off, pkt);
        }
      }
    }
    for (int i = tid; i < elems_cta; i += kThreads) {
      const float loc = s_buf[i];
      float sum = (r_me == 0) ? loc : 0.0f;
      const size_t off = pkt_base + static_cast<size_t>(i);
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint64_t* mp = peers.my_data[peer] + off;
        uint64_t rv;
        uint32_t spins = 0;
        while (static_cast<uint32_t>((rv = tp2_ld_u64_rlx_sys(mp)) >> 32) != seq) {
          tp2_nanosleep(kSleepNs);
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
              timed_out = 1;
              break;
            }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              timed_out = 1;
              break;
            }
          }
        }
        if (timed_out) break;
        const float pv = __uint_as_float(static_cast<uint32_t>(rv));
        if (peer == 0 && r_me > 0) sum = pv;
        else sum = __fadd_rn(sum, pv);
        if (peer + 1 == r_me) sum = __fadd_rn(sum, loc);
      }
      if (timed_out) break;
      s_buf[i] = sum;
      if (post_w) sq_p += sum * sum;
    }
  }
  if (__syncthreads_or(timed_out)) return;

  Tp2RowBar& bar = d_row_bars[m];
  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (tid == 0) {
      const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
      if (C == 1) {
        s_inv_post = rsqrtf(cta_tot / static_cast<float>(D) + post_eps);
      } else {
        tp2_st_f32_rlx_gpu(&bar.partial_p[cta_id], cta_tot);
        const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_p, 1u) + 1u;
        if (arrived == static_cast<uint32_t>(C)) {
          float full_tot = 0.0f;
          for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_p[c]);
          const float ip = rsqrtf(full_tot / static_cast<float>(D) + post_eps);
          bar.cnt_p = 0u;
          bar.inv_p = ip;
          tp2_st_u32_rel_gpu(&bar.seq_p, seq);
          s_inv_post = ip;
        } else {
          uint32_t spins = 0;
          while (tp2_ld_u32_acq_gpu(&bar.seq_p) != seq) {
            if ((++spins & 16383u) == 0u) {
              if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
                s_abort = 1;
                break;
              }
              if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
              else if (tp2_gtime() > t_end) {
                if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
                s_abort = 1;
                break;
              }
            }
          }
          s_inv_post = tp2_ld_f32_rlx_gpu(&bar.inv_p);
        }
      }
    }
    __syncthreads();
    if (s_abort) return;
    inv_post = s_inv_post;
  }

  // Phase 2: Coalesced float4 Residual Update + BF16 Tap + local `sq_n`.
  float4* r4 = reinterpret_cast<float4*>(d_res + static_cast<size_t>(m) * D + col0);
  float4* s4 = reinterpret_cast<float4*>(s_buf);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  const int e4 = elems_cta >> 2;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m) * num_taps + tap_slot) * D + col0)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w + col0);
    for (int i = tid; i < e4; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  } else {
    for (int i = tid; i < e4; i += kThreads) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (tid == 0) {
    const float cta_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    if (C == 1) {
      s_inv_next = rsqrtf(cta_tot / static_cast<float>(D) + next_eps);
    } else {
      tp2_st_f32_rlx_gpu(&bar.partial_n[cta_id], cta_tot);
      const uint32_t arrived = tp2_atomic_add_u32_acq_rel_gpu(&bar.cnt_n, 1u) + 1u;
      if (arrived == static_cast<uint32_t>(C)) {
        float full_tot = 0.0f;
        for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_rlx_gpu(&bar.partial_n[c]);
        const float in_v = rsqrtf(full_tot / static_cast<float>(D) + next_eps);
        bar.cnt_n = 0u;
        bar.inv_n = in_v;
        tp2_st_u32_rel_gpu(&bar.seq_n, seq);
        s_inv_next = in_v;
      } else {
        uint32_t spins = 0;
        while (tp2_ld_u32_acq_gpu(&bar.seq_n) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) {
              s_abort = 1;
              break;
            }
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              s_abort = 1;
              break;
            }
          }
        }
        s_inv_next = tp2_ld_f32_rlx_gpu(&bar.inv_n);
      }
    }
  }
  __syncthreads();
  if (s_abort) return;

  // Phase 3: Apply `next_w` + In-Register FWHT-128/2x64 for blocks `[b0, b1)` straight from SMEM.
  const float inv_next = s_inv_next;
  for (int bl = warp; bl < n_blk; bl += kWarps) {
    const int loc_base = bl * 128 + lane * 4;
    const int glob_b = b0 + bl;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + loc_base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + col0 + loc_base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m, glob_b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// General Element-Wise Tear-Free Scalar-u64 LL8 AllReduce (`PcieP2pLl8` or `HostMailboxLl8`, arbitrary `total >= 1`).
template <bool USE_F16, int N_PEERS, bool IS_HOST>
static __global__ void __launch_bounds__(256) k_tpn_ll8_allreduce(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total, int my_rank,
    uint64_t* __restrict__ my_tx_u64,
    TpPeerPtrs4 peers,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  constexpr unsigned int kSleepNs = IS_HOST ? 32u : 16u;
  if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) return;
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);

  if constexpr (USE_F16) {
    const int n_pkts = (total + 1) >> 1;
    for (int p = tid_g; p < n_pkts; p += grid_stride) {
      const int base = p << 1;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const uint64_t pkt = tp2_pack_u64(tp2_pack_f16x2_sat(v0, v1), seq);
      if constexpr (IS_HOST) {
        tp2_st_u64_rlx_sys(my_tx_u64 + p, pkt);
      } else {
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + p, pkt);
        }
      }
    }
    unsigned long long t_end = 0ull;
    for (int p = tid_g; p < n_pkts; p += grid_stride) {
      const int base = p << 1;
      const float v0 = d_buf[base];
      const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
      const float2 loc = tp2_unpack_f16x2(tp2_pack_f16x2_sat(v0, v1));
      float a0 = (r_me == 0) ? loc.x : 0.0f;
      float a1 = (r_me == 0) ? loc.y : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint64_t* mp = peers.my_data[peer] + p;
        uint64_t rv;
        uint32_t spins = 0;
        while (static_cast<uint32_t>((rv = tp2_ld_u64_rlx_sys(mp)) >> 32) != seq) {
          tp2_nanosleep(kSleepNs);
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) return;
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              return;
            }
          }
        }
        const float2 pf = tp2_unpack_f16x2(static_cast<uint32_t>(rv));
        if (peer == 0 && r_me > 0) {
          a0 = pf.x; a1 = pf.y;
        } else {
          a0 = __fadd_rn(a0, pf.x);
          a1 = __fadd_rn(a1, pf.y);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, loc.x);
          a1 = __fadd_rn(a1, loc.y);
        }
      }
      if (d_res_x_opt != nullptr) {
        d_res_x_opt[base] = __fadd_rn(d_res_x_opt[base], a0);
        if (base + 1 < total) d_res_x_opt[base + 1] = __fadd_rn(d_res_x_opt[base + 1], a1);
      } else {
        d_buf[base] = a0;
        if (base + 1 < total) d_buf[base + 1] = a1;
      }
    }
  } else {
    for (int idx = tid_g; idx < total; idx += grid_stride) {
      const uint64_t pkt = tp2_pack_u64(__float_as_uint(d_buf[idx]), seq);
      if constexpr (IS_HOST) {
        tp2_st_u64_rlx_sys(my_tx_u64 + idx, pkt);
      } else {
#pragma unroll
        for (int peer = 0; peer < N_PEERS; ++peer) {
          tp2_st_u64_rlx_sys(peers.peer_data[peer] + idx, pkt);
        }
      }
    }
    unsigned long long t_end = 0ull;
    for (int idx = tid_g; idx < total; idx += grid_stride) {
      const float loc = d_buf[idx];
      float sum = (r_me == 0) ? loc : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint64_t* mp = peers.my_data[peer] + idx;
        uint64_t rv;
        uint32_t spins = 0;
        while (static_cast<uint32_t>((rv = tp2_ld_u64_rlx_sys(mp)) >> 32) != seq) {
          tp2_nanosleep(kSleepNs);
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_rlx_sys(d_timeout_flag) != 0u) return;
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_rlx_sys(d_timeout_flag, 1u);
              return;
            }
          }
        }
        const float pv = __uint_as_float(static_cast<uint32_t>(rv));
        if (peer == 0 && r_me > 0) sum = pv;
        else sum = __fadd_rn(sum, pv);
        if (peer + 1 == r_me) sum = __fadd_rn(sum, loc);
      }
      if (d_res_x_opt != nullptr) {
        d_res_x_opt[idx] = __fadd_rn(d_res_x_opt[idx], sum);
      } else {
        d_buf[idx] = sum;
      }
    }
  }
}

// =================================================================================================
// 3. Bulk Chunked Prefill (`M > 32`): Row-Scaled FP16 Pack, Multi-Peer Add+Norm+FWHT, & Host Unpack
// =================================================================================================

// Row-Scaled FP16 Bulk Prefill Pack (`[n_rows x D]` `__half` + `[n_rows]` `float` scales = 50% traffic!).
// Ordinary rows (`1e-2 <= amax <= 32768`) use `scale = 1.0f` for zero multiplicative rounding loss;
// extreme magnitudes auto-scale to `amax / 60000` for full FP32 exponent range (overflow-proof!).
static __global__ void __launch_bounds__(256) k_tp2_pack_row_fp16(
    const float* __restrict__ src_f32,
    int n_rows, int D,
    __half* __restrict__ dst_h16,
    float* __restrict__ dst_scales) {
  __shared__ float s_max[8];
  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;
  const float4* src4 = reinterpret_cast<const float4*>(src_f32 + static_cast<size_t>(r) * D);

  float amax = 0.0f;
  for (int i = tid; i < D4; i += 256) {
    const float4 v = __ldg(src4 + i);
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
  if (lane == 0) s_max[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    float mx = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
    if (lane == 0) {
      const float sc = (mx > 32768.0f || (mx > 0.0f && mx < 1e-2f)) ? (mx * (1.0f / 60000.0f)) : 1.0f;
      s_max[0] = sc;
      dst_scales[r] = sc;
    }
  }
  __syncthreads();

  const float inv_sc = (s_max[0] == 1.0f) ? 1.0f : (1.0f / s_max[0]);
  uint2* dst2 = reinterpret_cast<uint2*>(dst_h16 + static_cast<size_t>(r) * D);
  if (inv_sc == 1.0f) {
    for (int i = tid; i < D4; i += 256) {
      const float4 v = __ldg(src4 + i);
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      dst2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
  } else {
    for (int i = tid; i < D4; i += 256) {
      const float4 v = __ldg(src4 + i);
      const __half2 h0 = __floats2half2_rn(v.x * inv_sc, v.y * inv_sc);
      const __half2 h1 = __floats2half2_rn(v.z * inv_sc, v.w * inv_sc);
      dst2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
}

// Single-launch 4-Quarter Row-Scaled FP16 Pack for TP=4 Bulk Prefill RS-AG (`2.0x` fewer P2P bytes!).
// Packs quarter `k in 0..3` contiguously at `d_tx_base + k * q_stride_bytes` (`[q_len[k]*D half, q_len[k] float]`).
struct Tp4QuarterLayout {
  const void* q_ptr[4] = {nullptr, nullptr, nullptr, nullptr};
  int q_off[4] = {0, 0, 0, 0};
  int q_len[4] = {0, 0, 0, 0};
};

static __global__ void __launch_bounds__(256) k_tp4_pack_row_fp16_4q(
    const float* __restrict__ src_f32,
    int n_rows, int D,
    uint8_t* __restrict__ dst_base,
    size_t q_stride_bytes) {
  __shared__ float s_max[8];
  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;

  int q_off[5];
  for (int k = 0; k <= 4; ++k) q_off[k] = (k * n_rows) / 4;
  int qk = 0;
  if (r >= q_off[2]) qk = (r >= q_off[3]) ? 3 : 2;
  else qk = (r >= q_off[1]) ? 1 : 0;
  const int r_loc = r - q_off[qk];
  const int q_len = q_off[qk + 1] - q_off[qk];

  uint8_t* q_dst = dst_base + static_cast<size_t>(qk) * q_stride_bytes;
  __half* dst_h16 = reinterpret_cast<__half*>(q_dst);
  float* dst_scales = reinterpret_cast<float*>(dst_h16 + static_cast<size_t>(q_len) * D);

  const float4* src4 = reinterpret_cast<const float4*>(src_f32 + static_cast<size_t>(r) * D);
  float amax = 0.0f;
  for (int i = tid; i < D4; i += 256) {
    const float4 v = __ldg(src4 + i);
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
  if (lane == 0) s_max[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    float mx = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
    if (lane == 0) {
      const float sc = (mx > 32768.0f || (mx > 0.0f && mx < 1e-2f)) ? (mx * (1.0f / 60000.0f)) : 1.0f;
      s_max[0] = sc;
      dst_scales[r_loc] = sc;
    }
  }
  __syncthreads();

  const float inv_sc = (s_max[0] == 1.0f) ? 1.0f : (1.0f / s_max[0]);
  uint2* dst2 = reinterpret_cast<uint2*>(dst_h16 + static_cast<size_t>(r_loc) * D);
  if (inv_sc == 1.0f) {
    for (int i = tid; i < D4; i += 256) {
      const float4 v = __ldg(src4 + i);
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      dst2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
  } else {
    for (int i = tid; i < D4; i += 256) {
      const float4 v = __ldg(src4 + i);
      const __half2 h0 = __floats2half2_rn(v.x * inv_sc, v.y * inv_sc);
      const __half2 h1 = __floats2half2_rn(v.z * inv_sc, v.w * inv_sc);
      dst2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
}

// TP=4 Bulk Prefill RS-AG Phase-1 Owner Reduce (`grid = q_len`, `block = 256`):
// Reduces `d_local_q` + 3 peer quarters in canonical `0->1->2->3` FP32 order into `d_out_q` (safe even if `d_out_q == d_local_q`!).
template <bool PEER_FP16>
static __global__ void __launch_bounds__(256) k_tp4_bulk_reduce_slice(
    const void* __restrict__ d_local_q,
    TpPeerPtrs4 peers,
    int my_rank,
    int q_len, int D,
    void* __restrict__ d_out_q) {
  extern __shared__ float s_buf[];  // D floats
  __shared__ float s_max[8];
  const int m_loc = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > 3) ? 3 : my_rank);
  float4* s4 = reinterpret_cast<float4*>(s_buf);

  if constexpr (PEER_FP16) {
    const __half* loc_h = static_cast<const __half*>(d_local_q);
    const float lsc = reinterpret_cast<const float*>(loc_h + static_cast<size_t>(q_len) * D)[m_loc];
    const uint2* l2 = reinterpret_cast<const uint2*>(loc_h + static_cast<size_t>(m_loc) * D);
    float psc[3];
    const uint2* p2[3];
#pragma unroll
    for (int peer = 0; peer < 3; ++peer) {
      const __half* ph = static_cast<const __half*>(peers.peer_bulk[peer]);
      psc[peer] = reinterpret_cast<const float*>(ph + static_cast<size_t>(q_len) * D)[m_loc];
      p2[peer] = reinterpret_cast<const uint2*>(ph + static_cast<size_t>(m_loc) * D);
    }
    float amax = 0.0f;
    for (int i = tid; i < D4; i += 256) {
      const uint2 lu = __ldg(l2 + i);
      const float2 lf0 = __half22float2(*reinterpret_cast<const __half2*>(&lu.x));
      const float2 lf1 = __half22float2(*reinterpret_cast<const __half2*>(&lu.y));
      const float l0 = __fmul_rn(lf0.x, lsc), l1 = __fmul_rn(lf0.y, lsc);
      const float l2v = __fmul_rn(lf1.x, lsc), l3 = __fmul_rn(lf1.y, lsc);
      float a0 = (r_me == 0) ? l0 : 0.0f, a1 = (r_me == 0) ? l1 : 0.0f;
      float a2 = (r_me == 0) ? l2v : 0.0f, a3 = (r_me == 0) ? l3 : 0.0f;
#pragma unroll
      for (int peer = 0; peer < 3; ++peer) {
        const uint2 pu = __ldg(p2[peer] + i);
        const float2 pf0 = __half22float2(*reinterpret_cast<const __half2*>(&pu.x));
        const float2 pf1 = __half22float2(*reinterpret_cast<const __half2*>(&pu.y));
        const float px = __fmul_rn(pf0.x, psc[peer]), py = __fmul_rn(pf0.y, psc[peer]);
        const float pz = __fmul_rn(pf1.x, psc[peer]), pw = __fmul_rn(pf1.y, psc[peer]);
        if (peer == 0 && r_me > 0) {
          a0 = px; a1 = py; a2 = pz; a3 = pw;
        } else {
          a0 = __fadd_rn(a0, px); a1 = __fadd_rn(a1, py);
          a2 = __fadd_rn(a2, pz); a3 = __fadd_rn(a3, pw);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, l0); a1 = __fadd_rn(a1, l1);
          a2 = __fadd_rn(a2, l2v); a3 = __fadd_rn(a3, l3);
        }
      }
      s4[i] = make_float4(a0, a1, a2, a3);
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    __half* out_h = static_cast<__half*>(d_out_q);
    float* out_sc = reinterpret_cast<float*>(out_h + static_cast<size_t>(q_len) * D);
    if (warp == 0) {
      float mx = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, mask));
      if (lane == 0) {
        const float sc = (mx > 32768.0f || (mx > 0.0f && mx < 1e-2f)) ? (mx * (1.0f / 60000.0f)) : 1.0f;
        s_max[0] = sc;
        out_sc[m_loc] = sc;
      }
    }
    __syncthreads();
    const float inv_sc = (s_max[0] == 1.0f) ? 1.0f : (1.0f / s_max[0]);
    uint2* dst2 = reinterpret_cast<uint2*>(out_h + static_cast<size_t>(m_loc) * D);
    if (inv_sc == 1.0f) {
      for (int i = tid; i < D4; i += 256) {
        const float4 v = s4[i];
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        dst2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
      }
    } else {
      for (int i = tid; i < D4; i += 256) {
        const float4 v = s4[i];
        const __half2 h0 = __floats2half2_rn(v.x * inv_sc, v.y * inv_sc);
        const __half2 h1 = __floats2half2_rn(v.z * inv_sc, v.w * inv_sc);
        dst2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
      }
    }
  } else {
    (void)q_len;
    const float4* sub4 = reinterpret_cast<const float4*>(
        static_cast<const float*>(d_local_q) + static_cast<size_t>(m_loc) * D);
    const float4* p4[3];
#pragma unroll
    for (int peer = 0; peer < 3; ++peer) {
      p4[peer] = reinterpret_cast<const float4*>(
          static_cast<const float*>(peers.peer_bulk[peer]) + static_cast<size_t>(m_loc) * D);
    }
    for (int i = tid; i < D4; i += 256) {
      const float4 lv = __ldg(sub4 + i);
      float a0 = (r_me == 0) ? lv.x : 0.0f, a1 = (r_me == 0) ? lv.y : 0.0f;
      float a2 = (r_me == 0) ? lv.z : 0.0f, a3 = (r_me == 0) ? lv.w : 0.0f;
#pragma unroll
      for (int peer = 0; peer < 3; ++peer) {
        const float4 pv = __ldg(p4[peer] + i);
        if (peer == 0 && r_me > 0) {
          a0 = pv.x; a1 = pv.y; a2 = pv.z; a3 = pv.w;
        } else {
          a0 = __fadd_rn(a0, pv.x); a1 = __fadd_rn(a1, pv.y);
          a2 = __fadd_rn(a2, pv.z); a3 = __fadd_rn(a3, pv.w);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, lv.x); a1 = __fadd_rn(a1, lv.y);
          a2 = __fadd_rn(a2, lv.z); a3 = __fadd_rn(a3, lv.w);
        }
      }
      s4[i] = make_float4(a0, a1, a2, a3);
    }
    __syncthreads();
    float4* dst4 = reinterpret_cast<float4*>(static_cast<float*>(d_out_q) + static_cast<size_t>(m_loc) * D);
    for (int i = tid; i < D4; i += 256) dst4[i] = s4[i];
  }
}

// TP=4 Bulk Prefill RS-AG Phase-2 Consumer (`grid = n_rows`, `block = 256`):
// Unpacks assembled 4-quarter reduced buffers directly into PostNorm -> Residual -> BF16 Tap -> NextRMSNorm + FWHT!
template <bool IS_FP16>
static __global__ void __launch_bounds__(256) k_tp4_bulk_unpack_4q_fused_norm_rot128(
    Tp4QuarterLayout qlay,
    float* __restrict__ d_res_tile,
    int row0_global,
    int D,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  extern __shared__ float s_buf[];  // D floats
  __shared__ float warp_sums[8];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;

  const int m_loc = static_cast<int>(blockIdx.x);
  const int m_glob = row0_global + m_loc;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;
  float4* s4 = reinterpret_cast<float4*>(s_buf);

  int qk = 0;
  if (m_loc >= qlay.q_off[2]) qk = (m_loc >= qlay.q_off[3]) ? 3 : 2;
  else qk = (m_loc >= qlay.q_off[1]) ? 1 : 0;
  const int r_q = m_loc - qlay.q_off[qk];
  const int q_len = qlay.q_len[qk];
  const void* q_buf = qlay.q_ptr[qk];

  float sq_p = 0.0f;
  if constexpr (IS_FP16) {
    const __half* qh = static_cast<const __half*>(q_buf);
    const float sc = reinterpret_cast<const float*>(qh + static_cast<size_t>(q_len) * D)[r_q];
    const uint2* src2 = reinterpret_cast<const uint2*>(qh + static_cast<size_t>(r_q) * D);
    for (int i = tid; i < D4; i += 256) {
      const uint2 u = __ldg(src2 + i);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      const float a0 = __fmul_rn(f0.x, sc), a1 = __fmul_rn(f0.y, sc);
      const float a2 = __fmul_rn(f1.x, sc), a3 = __fmul_rn(f1.y, sc);
      s4[i] = make_float4(a0, a1, a2, a3);
      if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }
  } else {
    (void)q_len;
    const float4* src4 = reinterpret_cast<const float4*>(
        static_cast<const float*>(q_buf) + static_cast<size_t>(r_q) * D);
    for (int i = tid; i < D4; i += 256) {
      const float4 v = __ldg(src4 + i);
      s4[i] = v;
      if (post_w) sq_p += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }

  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) s_inv_post = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    inv_post = s_inv_post;
  }

  float4* r4 = reinterpret_cast<float4*>(d_res_tile + static_cast<size_t>(m_loc) * D);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m_glob) * num_taps + tap_slot) * D)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
    }
  } else {
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_inv_next = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  const float inv_next = s_inv_next;
  const int nb = D >> 7;
  for (int b = warp; b < nb; b += 8) {
    const int base = b * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m_glob, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// FUSED Multi-Peer Bulk Prefill Tile Consumer (`W in {2, 4}`, `N_PEERS in {1, 3}`):
//   Unpack Local & all `N_PEERS` peers in canonical global rank order `0..N_PEERS` -> PostNorm ->
//   Residual Update `d_res` -> Optional BF16 Target Tap -> NextRMSNorm + FWHT-128/2x64!
template <bool PEER_FP16, int N_PEERS>
static __global__ void __launch_bounds__(256) k_tpn_bulk_add_fused_norm_rot128(
    const void* __restrict__ d_local_tile,
    const float* __restrict__ d_local_scales,
    TpPeerPtrs4 peers,
    int my_rank,
    float* __restrict__ d_res_tile,
    int row0_global,
    int D,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  extern __shared__ float s_buf[];  // D floats
  __shared__ float warp_sums[8];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;

  const int m_loc = static_cast<int>(blockIdx.x);
  const int m_glob = row0_global + m_loc;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);

  float4* s4 = reinterpret_cast<float4*>(s_buf);

  float sq_p = 0.0f;
  if constexpr (PEER_FP16) {
    const float lsc = d_local_scales[m_loc];
    float psc[N_PEERS];
    const uint2* p2[N_PEERS];
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      psc[peer] = peers.peer_bulk_scales[peer][m_loc];
      p2[peer] = reinterpret_cast<const uint2*>(
          static_cast<const __half*>(peers.peer_bulk[peer]) + static_cast<size_t>(m_loc) * D);
    }
    const uint2* l2 = reinterpret_cast<const uint2*>(
        static_cast<const __half*>(d_local_tile) + static_cast<size_t>(m_loc) * D);
    for (int i = tid; i < D4; i += 256) {
      const uint2 lu = __ldg(l2 + i);
      const float2 lf0 = __half22float2(*reinterpret_cast<const __half2*>(&lu.x));
      const float2 lf1 = __half22float2(*reinterpret_cast<const __half2*>(&lu.y));
      const float l0 = __fmul_rn(lf0.x, lsc);
      const float l1 = __fmul_rn(lf0.y, lsc);
      const float l2v = __fmul_rn(lf1.x, lsc);
      const float l3 = __fmul_rn(lf1.y, lsc);

      float a0 = (r_me == 0) ? l0 : 0.0f;
      float a1 = (r_me == 0) ? l1 : 0.0f;
      float a2 = (r_me == 0) ? l2v : 0.0f;
      float a3 = (r_me == 0) ? l3 : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const uint2 pu = __ldg(p2[peer] + i);
        const float2 pf0 = __half22float2(*reinterpret_cast<const __half2*>(&pu.x));
        const float2 pf1 = __half22float2(*reinterpret_cast<const __half2*>(&pu.y));
        const float px = __fmul_rn(pf0.x, psc[peer]);
        const float py = __fmul_rn(pf0.y, psc[peer]);
        const float pz = __fmul_rn(pf1.x, psc[peer]);
        const float pw = __fmul_rn(pf1.y, psc[peer]);
        if (peer == 0 && r_me > 0) {
          a0 = px; a1 = py; a2 = pz; a3 = pw;
        } else {
          a0 = __fadd_rn(a0, px);
          a1 = __fadd_rn(a1, py);
          a2 = __fadd_rn(a2, pz);
          a3 = __fadd_rn(a3, pw);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, l0);
          a1 = __fadd_rn(a1, l1);
          a2 = __fadd_rn(a2, l2v);
          a3 = __fadd_rn(a3, l3);
        }
      }
      s4[i] = make_float4(a0, a1, a2, a3);
      if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }
  } else {
    (void)d_local_scales;
    const float4* sub4 = reinterpret_cast<const float4*>(
        static_cast<const float*>(d_local_tile) + static_cast<size_t>(m_loc) * D);
    const float4* p4[N_PEERS];
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      p4[peer] = reinterpret_cast<const float4*>(
          static_cast<const float*>(peers.peer_bulk[peer]) + static_cast<size_t>(m_loc) * D);
    }
    for (int i = tid; i < D4; i += 256) {
      const float4 lv = __ldg(sub4 + i);
      float a0 = (r_me == 0) ? lv.x : 0.0f;
      float a1 = (r_me == 0) ? lv.y : 0.0f;
      float a2 = (r_me == 0) ? lv.z : 0.0f;
      float a3 = (r_me == 0) ? lv.w : 0.0f;
#pragma unroll
      for (int peer = 0; peer < N_PEERS; ++peer) {
        const float4 pv = __ldg(p4[peer] + i);
        if (peer == 0 && r_me > 0) {
          a0 = pv.x; a1 = pv.y; a2 = pv.z; a3 = pv.w;
        } else {
          a0 = __fadd_rn(a0, pv.x);
          a1 = __fadd_rn(a1, pv.y);
          a2 = __fadd_rn(a2, pv.z);
          a3 = __fadd_rn(a3, pv.w);
        }
        if (peer + 1 == r_me) {
          a0 = __fadd_rn(a0, lv.x);
          a1 = __fadd_rn(a1, lv.y);
          a2 = __fadd_rn(a2, lv.z);
          a3 = __fadd_rn(a3, lv.w);
        }
      }
      s4[i] = make_float4(a0, a1, a2, a3);
      if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }
  }

  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) s_inv_post = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    inv_post = s_inv_post;
  }

  float4* r4 = reinterpret_cast<float4*>(d_res_tile + static_cast<size_t>(m_loc) * D);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m_glob) * num_taps + tap_slot) * D)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  } else {
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_inv_next = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  const float inv_next = s_inv_next;
  const int nb = D >> 7;
  for (int b = warp; b < nb; b += 8) {
    const int base = b * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m_glob, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// FUSED Host-Reduced Bulk Prefill Tile Consumer (`HostMailboxLl8`):
//   Consumes ONE already-reduced Row-Scaled FP16 (or exact FP32) tile copied H2D from the shared
//   AVX2-F16C host reduction buffer -> PostNorm -> Residual -> LayerScalar -> BF16 Tap -> NextRMSNorm + FWHT!
template <bool IS_FP16>
static __global__ void __launch_bounds__(256) k_tpn_bulk_unpack_fused_norm_rot128(
    const void* __restrict__ d_sum_tile,
    const float* __restrict__ d_sum_scales,
    float* __restrict__ d_res_tile,
    int row0_global,
    int D,
    const float* __restrict__ post_w, float post_eps,
    const float* __restrict__ layer_scalar,
    bool do_next_rot,
    const float* __restrict__ next_w, float next_eps,
    bool add_unit_offset,
    gpu::FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    uint16_t* __restrict__ d_tap_bf16_opt,
    int tap_slot,
    int num_taps) {
  extern __shared__ float s_buf[];  // D floats
  __shared__ float warp_sums[8];
  __shared__ float s_inv_post;
  __shared__ float s_inv_next;

  const int m_loc = static_cast<int>(blockIdx.x);
  const int m_glob = row0_global + m_loc;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;
  float4* s4 = reinterpret_cast<float4*>(s_buf);

  float sq_p = 0.0f;
  if constexpr (IS_FP16) {
    const float sc = d_sum_scales[m_loc];
    const uint2* src2 = reinterpret_cast<const uint2*>(
        static_cast<const __half*>(d_sum_tile) + static_cast<size_t>(m_loc) * D);
    for (int i = tid; i < D4; i += 256) {
      const uint2 u = __ldg(src2 + i);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      const float a0 = __fmul_rn(f0.x, sc);
      const float a1 = __fmul_rn(f0.y, sc);
      const float a2 = __fmul_rn(f1.x, sc);
      const float a3 = __fmul_rn(f1.y, sc);
      s4[i] = make_float4(a0, a1, a2, a3);
      if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }
  } else {
    (void)d_sum_scales;
    const float4* src4 = reinterpret_cast<const float4*>(
        static_cast<const float*>(d_sum_tile) + static_cast<size_t>(m_loc) * D);
    for (int i = tid; i < D4; i += 256) {
      const float4 v = __ldg(src4 + i);
      s4[i] = v;
      if (post_w) sq_p += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }

  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) s_inv_post = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    inv_post = s_inv_post;
  }

  float4* r4 = reinterpret_cast<float4*>(d_res_tile + static_cast<size_t>(m_loc) * D);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m_glob) * num_taps + tap_slot) * D)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float4 wv = __ldg(pw4 + i);
      const float nx = add_unit_offset ? (1.0f + wv.x) : wv.x;
      const float ny = add_unit_offset ? (1.0f + wv.y) : wv.y;
      const float nz = add_unit_offset ? (1.0f + wv.z) : wv.z;
      const float nw = add_unit_offset ? (1.0f + wv.w) : wv.w;
      const float x0 = (rv.x + gv.x * (inv_post * nx)) * l_scale;
      const float x1 = (rv.y + gv.y * (inv_post * ny)) * l_scale;
      const float x2 = (rv.z + gv.z * (inv_post * nz)) * l_scale;
      const float x3 = (rv.w + gv.w * (inv_post * nw)) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  } else {
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      const float4 gv = s4[i];
      const float x0 = (rv.x + gv.x) * l_scale;
      const float x1 = (rv.y + gv.y) * l_scale;
      const float x2 = (rv.z + gv.z) * l_scale;
      const float x3 = (rv.w + gv.w) * l_scale;
      const float4 xv = make_float4(x0, x1, x2, x3);
      r4[i] = xv;
      if (do_next_rot) {
        s4[i] = xv;
        sq_n += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      }
      if (tap_u2) {
        tap_u2[i] = make_uint2(tp2_pack_bf16x2(x0, x1), tp2_pack_bf16x2(x2, x3));
      }
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_inv_next = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  const float inv_next = s_inv_next;
  const int nb = D >> 7;
  for (int b = warp; b < nb; b += 8) {
    const int base = b * 128 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(s_buf + base);
    float v0, v1, v2, v3;
    if (next_w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w + base));
      v0 = xv.x * (inv_next * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_next * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_next * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_next * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_next;
      v1 = xv.y * inv_next;
      v2 = xv.z * inv_next;
      v3 = xv.w * inv_next;
    }
    gpu::store_rot128_outputs(v0, v1, v2, v3, m_glob, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// Coalesced multi-peer FP32 vector sum in canonical global rank order `0..N_PEERS` (for unfused Bulk Prefill).
template <int N_PEERS>
static __global__ void __launch_bounds__(256) k_tpn_vec_add_f32(
    float* __restrict__ d_local,
    TpPeerPtrs4 peers,
    int my_rank,
    float* __restrict__ d_res_x_opt,
    int total) {
  const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * 256;
  const int r_me = (my_rank < 0) ? 0 : ((my_rank > N_PEERS) ? N_PEERS : my_rank);
  for (int i = tid; i < total; i += stride) {
    const float loc = d_local[i];
    float sum = (r_me == 0) ? loc : 0.0f;
#pragma unroll
    for (int peer = 0; peer < N_PEERS; ++peer) {
      const float pv = __ldg(static_cast<const float*>(peers.peer_bulk[peer]) + i);
      if (peer == 0 && r_me > 0) sum = pv;
      else sum = __fadd_rn(sum, pv);
      if (peer + 1 == r_me) sum = __fadd_rn(sum, loc);
    }
    if (d_res_x_opt != nullptr) {
      d_res_x_opt[i] = __fadd_rn(d_res_x_opt[i], sum);
    } else {
      d_local[i] = sum;
    }
  }
}

// Single-buffer FP32 residual accumulate (`d_res += d_src`) for unfused Host Bulk Prefill.
static __global__ void __launch_bounds__(256) k_tpn_vec_add_single_f32(
    float* __restrict__ d_res,
    const float* __restrict__ d_src,
    int total) {
  const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * 256;
  if ((total & 3) == 0) {
    const int n4 = total >> 2;
    float4* r4 = reinterpret_cast<float4*>(d_res);
    const float4* s4 = reinterpret_cast<const float4*>(d_src);
    for (int i = tid; i < n4; i += stride) {
      const float4 r = r4[i];
      const float4 s = __ldg(s4 + i);
      r4[i] = make_float4(__fadd_rn(r.x, s.x), __fadd_rn(r.y, s.y), __fadd_rn(r.z, s.z), __fadd_rn(r.w, s.w));
    }
    return;
  }
  for (int i = tid; i < total; i += stride) {
    d_res[i] = __fadd_rn(d_res[i], d_src[i]);
  }
}

// =================================================================================================
// 4. Shared Memory Attribute Setup & Host Launchers
// =================================================================================================

inline void ensure_tp2_fused_smem_attr(size_t smem_bytes) {
  static std::atomic<uint32_t> attr_mask{0};
  const uint32_t dev_bit = 1u << gpu::current_device_slot();
  if ((attr_mask.load(std::memory_order_acquire) & dev_bit) == 0u) {
    const int max_s = static_cast<int>(std::max<size_t>(smem_bytes, (kTp2MaxFusedSmemDim + 4) * sizeof(float)));
    auto reg = [&](auto fn) {
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      if (max_s > 48 * 1024) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      }
    };
    reg(k_tpn_ll16_multi_cta_fused_norm_rot128<true, 1>);
    reg(k_tpn_ll16_multi_cta_fused_norm_rot128<false, 1>);
    reg(k_tpn_ll16_multi_cta_fused_norm_rot128<true, 3>);
    reg(k_tpn_ll16_multi_cta_fused_norm_rot128<false, 3>);
    reg(k_tp4_rsag_ll16_fused_norm_rot128<true>);
    reg(k_tp4_rsag_ll16_fused_norm_rot128<false>);
    reg(k_tpn_torq_multi_cta_fused_norm_rot128<true, 1>);
    reg(k_tpn_torq_multi_cta_fused_norm_rot128<false, 1>);
    reg(k_tpn_torq_multi_cta_fused_norm_rot128<true, 3>);
    reg(k_tpn_torq_multi_cta_fused_norm_rot128<false, 3>);
    reg(k_tpn_cta_torq_fused_norm_rot128<true, 1, true>);
    reg(k_tpn_cta_torq_fused_norm_rot128<false, 1, true>);
    reg(k_tpn_cta_torq_fused_norm_rot128<true, 3, true>);
    reg(k_tpn_cta_torq_fused_norm_rot128<false, 3, true>);
    reg(k_tpn_cta_torq_fused_norm_rot128<true, 1, false>);
    reg(k_tpn_cta_torq_fused_norm_rot128<false, 1, false>);
    reg(k_tpn_cta_torq_fused_norm_rot128<true, 3, false>);
    reg(k_tpn_cta_torq_fused_norm_rot128<false, 3, false>);
    reg(k_tp4_rsag_cta_torq_fused_norm_rot128<true, true>);
    reg(k_tp4_rsag_cta_torq_fused_norm_rot128<false, true>);
    reg(k_tp4_rsag_cta_torq_fused_norm_rot128<true, false>);
    reg(k_tp4_rsag_cta_torq_fused_norm_rot128<false, false>);
    reg(k_tpn_ll8_fused_norm_rot128<true, 1, true>);
    reg(k_tpn_ll8_fused_norm_rot128<false, 1, true>);
    reg(k_tpn_ll8_fused_norm_rot128<true, 3, true>);
    reg(k_tpn_ll8_fused_norm_rot128<false, 3, true>);
    reg(k_tpn_ll8_fused_norm_rot128<true, 1, false>);
    reg(k_tpn_ll8_fused_norm_rot128<false, 1, false>);
    reg(k_tpn_ll8_fused_norm_rot128<true, 3, false>);
    reg(k_tpn_ll8_fused_norm_rot128<false, 3, false>);
    reg(k_tpn_bulk_add_fused_norm_rot128<true, 1>);
    reg(k_tpn_bulk_add_fused_norm_rot128<false, 1>);
    reg(k_tpn_bulk_add_fused_norm_rot128<true, 3>);
    reg(k_tpn_bulk_add_fused_norm_rot128<false, 3>);
    reg(k_tpn_bulk_unpack_fused_norm_rot128<true>);
    reg(k_tpn_bulk_unpack_fused_norm_rot128<false>);
    reg(k_tp4_bulk_reduce_slice<true>);
    reg(k_tp4_bulk_reduce_slice<false>);
    reg(k_tp4_bulk_unpack_4q_fused_norm_rot128<true>);
    reg(k_tp4_bulk_unpack_4q_fused_norm_rot128<false>);
    attr_mask.fetch_or(dev_bit, std::memory_order_release);
  }
}

inline int choose_tp_fused_ctas(int M, int D, int min_sm_count, int cap_override) {
  const int nb = D >> 7;
  const int max_c_hw = std::max(1, std::min({kTp2MaxRowCtas, nb, std::max(1, min_sm_count) / std::max(1, M)}));
  int C = max_c_hw;
  if (cap_override > 0) {
    C = std::min(max_c_hw, cap_override);
  } else if (M == 1) {
    C = std::min(max_c_hw, (nb >= 16) ? 16 : nb);
  } else if (M <= 4) {
    C = std::min(max_c_hw, (nb >= 13) ? 13 : nb);
  } else if (M <= 16) {
    C = std::min(max_c_hw, 5);
  } else {
    C = std::min(max_c_hw, 2);
  }
  return std::max(1, C);
}

inline void launch_tpn_ll16_multi_cta_fused_norm_rot128(
    cudaStream_t stream, bool use_f16, int world, int my_rank,
    const float* d_sub, float* d_res,
    int M, int D, int min_sm_count,
    const TpPeerPtrs4& peers_slot,
    Tp2RowBar* d_row_bars,
    const uint32_t* d_epoch_ptr, int sync_id, uint32_t* d_timeout_flag,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (M <= 0 || D <= 0) return;
  static const int nv_cta_env = tp_env_int("VXD_TP_NVLINK_CTAS", 0, 1, kTp2MaxRowCtas);
  const int C = choose_tp_fused_ctas(M, D, min_sm_count, nv_cta_env);
  const int nb = D >> 7;
  const int max_blks_cta = (nb + C - 1) / C;
  const size_t smem_bytes = static_cast<size_t>(max_blks_cta * 128 + 4) * sizeof(float);
  if (smem_bytes > 48 * 1024) ensure_tp2_fused_smem_attr(smem_bytes);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  const int n_peers = world - 1;
  auto call = [&](auto tag_f16, auto tag_peers) {
    k_tpn_ll16_multi_cta_fused_norm_rot128<decltype(tag_f16)::value, decltype(tag_peers)::value>
        <<<grid, 128, smem_bytes, stream>>>(
            d_sub, d_res, D, C, my_rank, peers_slot, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
            post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
            xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  };
  if (n_peers == 3) {
    if (use_f16) call(std::true_type{}, std::integral_constant<int, 3>{});
    else call(std::false_type{}, std::integral_constant<int, 3>{});
  } else {
    if (use_f16) call(std::true_type{}, std::integral_constant<int, 1>{});
    else call(std::false_type{}, std::integral_constant<int, 1>{});
  }
}

inline void launch_tp4_rsag_ll16_fused_norm_rot128(
    cudaStream_t stream, bool use_f16, int my_rank,
    const float* d_sub, float* d_res,
    int M, int D, int min_sm_count,
    const TpPeerPtrs4& peers_slot,
    Tp2RowBar* d_row_bars,
    const uint32_t* d_epoch_ptr, int sync_id, uint32_t* d_timeout_flag,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (M <= 0 || D <= 0) return;
  static const int nv_cta_env = tp_env_int("VXD_TP_NVLINK_CTAS", 0, 1, kTp2MaxRowCtas);
  const int C = choose_tp_fused_ctas(M, D, min_sm_count, nv_cta_env);
  const int nb = D >> 7;
  const int max_blks_cta = (nb + C - 1) / C;
  const size_t smem_bytes = static_cast<size_t>(max_blks_cta * 128 + 4) * sizeof(float);
  if (smem_bytes > 48 * 1024) ensure_tp2_fused_smem_attr(smem_bytes);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  if (use_f16) {
    k_tp4_rsag_ll16_fused_norm_rot128<true><<<grid, 128, smem_bytes, stream>>>(
        d_sub, d_res, D, C, my_rank, peers_slot, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  } else {
    k_tp4_rsag_ll16_fused_norm_rot128<false><<<grid, 128, smem_bytes, stream>>>(
        d_sub, d_res, D, C, my_rank, peers_slot, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  }
}

inline void launch_tpn_ll16_allreduce(
    cudaStream_t stream, bool use_f16, int world, int my_rank,
    float* d_buf, float* d_res_x_opt, int total,
    const TpPeerPtrs4& peers_slot,
    const uint32_t* d_epoch_ptr, int sync_id,
    int min_sm_count, uint32_t* d_timeout_flag) {
  if (total <= 0) return;
  const int n_pkts = use_f16 ? ((total + 5) / 6) : ((total + 2) / 3);
  const int needed = (n_pkts + 255) / 256;
  const int grid = std::max(1, std::min(needed, std::max(1, min_sm_count)));
  const int n_peers = world - 1;
  if (n_peers == 3) {
    if (use_f16) {
      k_tpn_ll16_allreduce<true, 3><<<grid, 256, 0, stream>>>(
          d_buf, d_res_x_opt, total, my_rank, peers_slot, d_epoch_ptr, sync_id, d_timeout_flag);
    } else {
      k_tpn_ll16_allreduce<false, 3><<<grid, 256, 0, stream>>>(
          d_buf, d_res_x_opt, total, my_rank, peers_slot, d_epoch_ptr, sync_id, d_timeout_flag);
    }
  } else {
    if (use_f16) {
      k_tpn_ll16_allreduce<true, 1><<<grid, 256, 0, stream>>>(
          d_buf, d_res_x_opt, total, my_rank, peers_slot, d_epoch_ptr, sync_id, d_timeout_flag);
    } else {
      k_tpn_ll16_allreduce<false, 1><<<grid, 256, 0, stream>>>(
          d_buf, d_res_x_opt, total, my_rank, peers_slot, d_epoch_ptr, sync_id, d_timeout_flag);
    }
  }
}

inline void launch_tpn_torq_multi_cta_fused_norm_rot128(
    cudaStream_t stream, bool use_f16, int world, int my_rank,
    const float* d_sub, float* d_res,
    int M, int D, int min_sm_count,
    const TpPeerPtrs4& peers_slot,
    Tp2RowBar* d_row_bars,
    const uint32_t* d_epoch_ptr, int sync_id, uint32_t* d_timeout_flag,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (M <= 0 || D <= 0) return;
  static const int nv_cta_env = tp_env_int("VXD_TP_NVLINK_CTAS", 0, 1, kTp2MaxRowCtas);
  const int C = choose_tp_fused_ctas(M, D, min_sm_count, nv_cta_env);
  const int nb = D >> 7;
  const int max_blks_cta = (nb + C - 1) / C;
  const size_t smem_bytes = static_cast<size_t>(max_blks_cta * 128 + 4) * sizeof(float);
  if (smem_bytes > 48 * 1024) ensure_tp2_fused_smem_attr(smem_bytes);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  const int n_peers = world - 1;
  auto call = [&](auto tag_f16, auto tag_peers) {
    k_tpn_torq_multi_cta_fused_norm_rot128<decltype(tag_f16)::value, decltype(tag_peers)::value>
        <<<grid, 128, smem_bytes, stream>>>(
            d_sub, d_res, D, C, my_rank, peers_slot, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
            post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
            xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  };
  if (n_peers == 3) {
    if (use_f16) call(std::true_type{}, std::integral_constant<int, 3>{});
    else call(std::false_type{}, std::integral_constant<int, 3>{});
  } else {
    if (use_f16) call(std::true_type{}, std::integral_constant<int, 1>{});
    else call(std::false_type{}, std::integral_constant<int, 1>{});
  }
}

inline void launch_tpn_torq_allreduce(
    cudaStream_t stream, bool use_f16, int world, int my_rank,
    float* d_buf, float* d_res_x_opt, int total,
    const TpPeerPtrs4& peers_slot,
    const uint32_t* d_epoch_ptr, int sync_id,
    int min_sm_count, uint32_t* d_timeout_flag) {
  if (total <= 0) return;
  const int n_units = use_f16 ? ((total + 1) >> 1) : total;
  const int needed = (n_units + 255) / 256;
  const int grid = std::max(1, std::min({needed, std::max(1, min_sm_count), kTpMaxTorqElemGrid}));
  const int n_peers = world - 1;
  if (n_peers == 3) {
    if (use_f16) {
      k_tpn_torq_allreduce<true, 3><<<grid, 256, 0, stream>>>(
          d_buf, d_res_x_opt, total, my_rank, peers_slot, d_epoch_ptr, sync_id, d_timeout_flag);
    } else {
      k_tpn_torq_allreduce<false, 3><<<grid, 256, 0, stream>>>(
          d_buf, d_res_x_opt, total, my_rank, peers_slot, d_epoch_ptr, sync_id, d_timeout_flag);
    }
  } else {
    if (use_f16) {
      k_tpn_torq_allreduce<true, 1><<<grid, 256, 0, stream>>>(
          d_buf, d_res_x_opt, total, my_rank, peers_slot, d_epoch_ptr, sync_id, d_timeout_flag);
    } else {
      k_tpn_torq_allreduce<false, 1><<<grid, 256, 0, stream>>>(
          d_buf, d_res_x_opt, total, my_rank, peers_slot, d_epoch_ptr, sync_id, d_timeout_flag);
    }
  }
}

inline void launch_tpn_cta_torq_fused_norm_rot128(
    cudaStream_t stream, bool use_f16, bool is_host, int world, int my_rank,
    const float* d_sub, float* d_res,
    int M, int D, int min_sm_count,
    uint64_t* my_tx_slot, uint32_t* my_tx_flag_slot, const TpPeerPtrs4& peers_slot,
    Tp2RowBar* d_row_bars,
    const uint32_t* d_epoch_ptr, int sync_id, uint32_t* d_timeout_flag,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0,
    bool is_nvlink = false) {
  if (M <= 0 || D <= 0) return;
  static const int host_tot_ctas = tp_env_int("VXD_TP_HOST_TOTAL_CTAS", 16, 1, 128);
  static const int pcie_tot_ctas = tp_env_int("VXD_TP_PCIE_TOTAL_CTAS", 16, 1, 128);
  static const int nv_tot_ctas = tp_env_int("VXD_TP_NVLINK_TOTAL_CTAS", 32, 1, 128);
  static const int host_cta_override = tp_env_int("VXD_TP_HOST_CTAS", 0, 1, kTp2MaxRowCtas);
  static const int pcie_cta_override = tp_env_int("VXD_TP_PCIE_CTAS", 0, 1, kTp2MaxRowCtas);
  static const int nv_cta_override = tp_env_int("VXD_TP_NVLINK_CTAS", 0, 1, kTp2MaxRowCtas);
  const int cta_override = is_host ? host_cta_override : (is_nvlink ? nv_cta_override : pcie_cta_override);
  const int tot_budget = is_host ? host_tot_ctas : (is_nvlink ? nv_tot_ctas : pcie_tot_ctas);
  const int cap_m = (cta_override > 0)
                        ? cta_override
                        : std::clamp(tot_budget / std::max(1, M), 1, (M <= 2) ? (is_nvlink ? 13 : 8) : kTp2MaxRowCtas);
  const int C = choose_tp_fused_ctas(M, D, min_sm_count, cap_m);
  const int nb = D >> 7;
  const int max_blks_cta = (nb + C - 1) / C;
  const size_t smem_bytes = static_cast<size_t>(max_blks_cta * 128 + 4) * sizeof(float);
  if (smem_bytes > 48 * 1024) ensure_tp2_fused_smem_attr(smem_bytes);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  const int n_peers = world - 1;
  auto call = [&](auto tag_f16, auto tag_peers, auto tag_host) {
    k_tpn_cta_torq_fused_norm_rot128<decltype(tag_f16)::value, decltype(tag_peers)::value, decltype(tag_host)::value>
        <<<grid, 128, smem_bytes, stream>>>(
            d_sub, d_res, D, C, my_rank, my_tx_slot, my_tx_flag_slot, peers_slot,
            d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
            post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
            xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  };
  if (is_host) {
    if (n_peers == 3) {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 3>{}, std::true_type{});
      else call(std::false_type{}, std::integral_constant<int, 3>{}, std::true_type{});
    } else {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
      else call(std::false_type{}, std::integral_constant<int, 1>{}, std::true_type{});
    }
  } else {
    if (n_peers == 3) {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 3>{}, std::false_type{});
      else call(std::false_type{}, std::integral_constant<int, 3>{}, std::false_type{});
    } else {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
      else call(std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{});
    }
  }
}

inline void launch_tp4_rsag_cta_torq_fused_norm_rot128(
    cudaStream_t stream, bool use_f16, bool is_host, int my_rank,
    const float* d_sub, float* d_res,
    int M, int D, int min_sm_count,
    uint64_t* my_tx_slot, uint32_t* my_tx_flag_slot, const TpPeerPtrs4& peers_slot,
    Tp2RowBar* d_row_bars,
    const uint32_t* d_epoch_ptr, int sync_id, uint32_t* d_timeout_flag,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0,
    bool is_nvlink = false) {
  if (M <= 0 || D <= 0) return;
  static const int host_tot_ctas = tp_env_int("VXD_TP_HOST_TOTAL_CTAS", 16, 1, 128);
  static const int pcie_tot_ctas = tp_env_int("VXD_TP_PCIE_TOTAL_CTAS", 16, 1, 128);
  static const int nv_tot_ctas = tp_env_int("VXD_TP_NVLINK_TOTAL_CTAS", 32, 1, 128);
  static const int host_cta_override = tp_env_int("VXD_TP_HOST_CTAS", 0, 1, kTp2MaxRowCtas);
  static const int pcie_cta_override = tp_env_int("VXD_TP_PCIE_CTAS", 0, 1, kTp2MaxRowCtas);
  static const int nv_cta_override = tp_env_int("VXD_TP_NVLINK_CTAS", 0, 1, kTp2MaxRowCtas);
  const int cta_override = is_host ? host_cta_override : (is_nvlink ? nv_cta_override : pcie_cta_override);
  const int tot_budget = is_host ? host_tot_ctas : (is_nvlink ? nv_tot_ctas : pcie_tot_ctas);
  const int cap_m = (cta_override > 0)
                        ? cta_override
                        : std::clamp(tot_budget / std::max(1, M), 1, kTp2MaxRowCtas);
  const int C = choose_tp_fused_ctas(M, D, min_sm_count, cap_m);
  const int nb = D >> 7;
  const int max_blks_cta = (nb + C - 1) / C;
  const size_t smem_bytes = static_cast<size_t>(max_blks_cta * 128 + 4) * sizeof(float);
  if (smem_bytes > 48 * 1024) ensure_tp2_fused_smem_attr(smem_bytes);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  auto call = [&](auto tag_f16, auto tag_host) {
    k_tp4_rsag_cta_torq_fused_norm_rot128<decltype(tag_f16)::value, decltype(tag_host)::value>
        <<<grid, 128, smem_bytes, stream>>>(
            d_sub, d_res, D, C, my_rank, my_tx_slot, my_tx_flag_slot, peers_slot,
            d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
            post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
            xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  };
  if (is_host) {
    if (use_f16) call(std::true_type{}, std::true_type{});
    else call(std::false_type{}, std::true_type{});
  } else {
    if (use_f16) call(std::true_type{}, std::false_type{});
    else call(std::false_type{}, std::false_type{});
  }
}

inline void launch_tpn_cta_torq_allreduce(
    cudaStream_t stream, bool use_f16, bool is_host, int world, int my_rank,
    float* d_buf, float* d_res_x_opt, int total,
    uint64_t* my_tx_slot, uint32_t* my_tx_flag_slot, const TpPeerPtrs4& peers_slot,
    const uint32_t* d_epoch_ptr, int sync_id,
    int min_sm_count, uint32_t* d_timeout_flag,
    bool is_nvlink = false) {
  if (total <= 0) return;
  static const int host_cta_cap = tp_env_int("VXD_TP_HOST_CTAS", 4, 1, kTp2MaxRowCtas);
  static const int pcie_cta_cap = tp_env_int("VXD_TP_PCIE_CTAS", 4, 1, kTp2MaxRowCtas);
  static const int nv_cta_cap = tp_env_int("VXD_TP_NVLINK_ELEM_CTAS", 16, 1, kTpMaxTorqElemGrid);
  const int cta_cap = is_host ? host_cta_cap : (is_nvlink ? nv_cta_cap : pcie_cta_cap);
  const int n_units = use_f16 ? ((total + 3) >> 2) : ((total + 1) >> 1);
  const int needed = (n_units + 255) / 256;
  const int grid = std::max(1, std::min({needed, std::max(1, min_sm_count), cta_cap, kTpMaxTorqElemGrid}));
  const int n_peers = world - 1;
  auto call = [&](auto tag_f16, auto tag_peers, auto tag_host) {
    k_tpn_cta_torq_allreduce<decltype(tag_f16)::value, decltype(tag_peers)::value, decltype(tag_host)::value>
        <<<grid, 256, 0, stream>>>(
            d_buf, d_res_x_opt, total, my_rank, my_tx_slot, my_tx_flag_slot, peers_slot,
            d_epoch_ptr, sync_id, d_timeout_flag);
  };
  if (is_host) {
    if (n_peers == 3) {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 3>{}, std::true_type{});
      else call(std::false_type{}, std::integral_constant<int, 3>{}, std::true_type{});
    } else {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
      else call(std::false_type{}, std::integral_constant<int, 1>{}, std::true_type{});
    }
  } else {
    if (n_peers == 3) {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 3>{}, std::false_type{});
      else call(std::false_type{}, std::integral_constant<int, 3>{}, std::false_type{});
    } else {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
      else call(std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{});
    }
  }
}

inline void launch_tp4_rsag_cta_torq_allreduce(
    cudaStream_t stream, bool use_f16, int my_rank,
    float* d_buf, float* d_res_x_opt, int total,
    const TpPeerPtrs4& peers_slot,
    const uint32_t* d_epoch_ptr, int sync_id,
    int min_sm_count, uint32_t* d_timeout_flag) {
  if (total <= 0) return;
  static const int pcie_rsag_elem_ctas = tp_env_int("VXD_TP_PCIE_RSAG_ELEM_CTAS", 8, 4, kTp2MaxRowCtas);
  const int n_units = use_f16 ? ((total + 3) >> 2) : ((total + 1) >> 1);
  const int needed = (n_units + 255) / 256;
  int grid = std::min({needed, std::max(1, min_sm_count), pcie_rsag_elem_ctas, kTpMaxTorqElemGrid});
  grid = (grid >= 4) ? (grid & ~3) : 4;
  if (use_f16) {
    k_tp4_rsag_cta_torq_allreduce<true><<<grid, 256, 0, stream>>>(
        d_buf, d_res_x_opt, total, my_rank, peers_slot, d_epoch_ptr, sync_id, d_timeout_flag);
  } else {
    k_tp4_rsag_cta_torq_allreduce<false><<<grid, 256, 0, stream>>>(
        d_buf, d_res_x_opt, total, my_rank, peers_slot, d_epoch_ptr, sync_id, d_timeout_flag);
  }
}

inline void launch_tpn_ll8_fused_norm_rot128(
    cudaStream_t stream, bool use_f16, bool is_host, int world, int my_rank,
    const float* d_sub, float* d_res,
    int M, int D, int min_sm_count,
    uint64_t* my_tx_slot, const TpPeerPtrs4& peers_slot,
    Tp2RowBar* d_row_bars,
    const uint32_t* d_epoch_ptr, int sync_id, uint32_t* d_timeout_flag,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (M <= 0 || D <= 0) return;
  static const int host_cta_cap = tp_env_int("VXD_TP_HOST_CTAS", 8, 1, kTp2MaxRowCtas);
  static const int pcie_cta_cap = tp_env_int("VXD_TP_PCIE_CTAS", 8, 1, kTp2MaxRowCtas);
  const int base_cap = is_host ? host_cta_cap : pcie_cta_cap;
  // Scale down per-row CTAs as `M` increases so total active PCIe CTAs `M * C` stays bounded!
  const int cap_m = std::max(1, base_cap / std::max(1, M));
  const int C = choose_tp_fused_ctas(M, D, min_sm_count, cap_m);
  const int nb = D >> 7;
  const int max_blks_cta = (nb + C - 1) / C;
  const size_t smem_bytes = static_cast<size_t>(max_blks_cta * 128 + 4) * sizeof(float);
  if (smem_bytes > 48 * 1024) ensure_tp2_fused_smem_attr(smem_bytes);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  const int n_peers = world - 1;
  auto call = [&](auto tag_f16, auto tag_peers, auto tag_host) {
    k_tpn_ll8_fused_norm_rot128<decltype(tag_f16)::value, decltype(tag_peers)::value, decltype(tag_host)::value>
        <<<grid, 128, smem_bytes, stream>>>(
            d_sub, d_res, D, C, my_rank, my_tx_slot, peers_slot, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
            post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
            xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  };
  if (is_host) {
    if (n_peers == 3) {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 3>{}, std::true_type{});
      else call(std::false_type{}, std::integral_constant<int, 3>{}, std::true_type{});
    } else {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
      else call(std::false_type{}, std::integral_constant<int, 1>{}, std::true_type{});
    }
  } else {
    if (n_peers == 3) {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 3>{}, std::false_type{});
      else call(std::false_type{}, std::integral_constant<int, 3>{}, std::false_type{});
    } else {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
      else call(std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{});
    }
  }
}

inline void launch_tpn_ll8_allreduce(
    cudaStream_t stream, bool use_f16, bool is_host, int world, int my_rank,
    float* d_buf, float* d_res_x_opt, int total,
    uint64_t* my_tx_slot, const TpPeerPtrs4& peers_slot,
    const uint32_t* d_epoch_ptr, int sync_id,
    int min_sm_count, uint32_t* d_timeout_flag) {
  if (total <= 0) return;
  static const int host_cta_cap = tp_env_int("VXD_TP_HOST_CTAS", 8, 1, kTp2MaxRowCtas);
  static const int pcie_cta_cap = tp_env_int("VXD_TP_PCIE_CTAS", 8, 1, kTp2MaxRowCtas);
  const int cta_cap = is_host ? host_cta_cap : pcie_cta_cap;
  const int n_pkts = use_f16 ? ((total + 1) >> 1) : total;
  const int needed = (n_pkts + 255) / 256;
  const int grid = std::max(1, std::min({needed, std::max(1, min_sm_count), cta_cap}));
  const int n_peers = world - 1;
  auto call = [&](auto tag_f16, auto tag_peers, auto tag_host) {
    k_tpn_ll8_allreduce<decltype(tag_f16)::value, decltype(tag_peers)::value, decltype(tag_host)::value>
        <<<grid, 256, 0, stream>>>(
            d_buf, d_res_x_opt, total, my_rank, my_tx_slot, peers_slot, d_epoch_ptr, sync_id, d_timeout_flag);
  };
  if (is_host) {
    if (n_peers == 3) {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 3>{}, std::true_type{});
      else call(std::false_type{}, std::integral_constant<int, 3>{}, std::true_type{});
    } else {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
      else call(std::false_type{}, std::integral_constant<int, 1>{}, std::true_type{});
    }
  } else {
    if (n_peers == 3) {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 3>{}, std::false_type{});
      else call(std::false_type{}, std::integral_constant<int, 3>{}, std::false_type{});
    } else {
      if (use_f16) call(std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
      else call(std::false_type{}, std::integral_constant<int, 1>{}, std::false_type{});
    }
  }
}

inline void launch_tp2_pack_row_fp16(cudaStream_t stream, const float* d_src, int n_rows, int D,
                                     __half* d_dst_h16, float* d_dst_scales) {
  if (n_rows <= 0 || D <= 0) return;
  k_tp2_pack_row_fp16<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(d_src, n_rows, D, d_dst_h16, d_dst_scales);
}

inline void launch_tp4_pack_row_fp16_4q(cudaStream_t stream, const float* d_src, int n_rows, int D,
                                        void* d_dst_base, size_t q_stride_bytes) {
  if (n_rows <= 0 || D <= 0) return;
  k_tp4_pack_row_fp16_4q<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
      d_src, n_rows, D, static_cast<uint8_t*>(d_dst_base), q_stride_bytes);
}

inline void launch_tp4_bulk_reduce_slice(cudaStream_t stream, bool peer_fp16, int my_rank,
                                         const void* d_local_q, const TpPeerPtrs4& peers,
                                         int q_len, int D, void* d_out_q) {
  if (q_len <= 0 || D <= 0) return;
  const size_t smem_bytes = static_cast<size_t>(D) * sizeof(float);
  ensure_tp2_fused_smem_attr(smem_bytes);
  if (peer_fp16) {
    k_tp4_bulk_reduce_slice<true><<<static_cast<unsigned>(q_len), 256, smem_bytes, stream>>>(
        d_local_q, peers, my_rank, q_len, D, d_out_q);
  } else {
    k_tp4_bulk_reduce_slice<false><<<static_cast<unsigned>(q_len), 256, smem_bytes, stream>>>(
        d_local_q, peers, my_rank, q_len, D, d_out_q);
  }
}

inline void launch_tp4_bulk_unpack_4q_fused_norm_rot128(
    cudaStream_t stream, bool is_fp16,
    const Tp4QuarterLayout& qlay,
    float* d_res_tile, int row0_global, int n_rows, int D,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (n_rows <= 0 || D <= 0) return;
  const size_t smem_bytes = static_cast<size_t>(D) * sizeof(float);
  ensure_tp2_fused_smem_attr(smem_bytes);
  if (is_fp16) {
    k_tp4_bulk_unpack_4q_fused_norm_rot128<true><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
        qlay, d_res_tile, row0_global, D,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  } else {
    k_tp4_bulk_unpack_4q_fused_norm_rot128<false><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
        qlay, d_res_tile, row0_global, D,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  }
}

inline void launch_tpn_bulk_add_fused_norm_rot128(
    cudaStream_t stream, bool peer_fp16, int world, int my_rank,
    const void* d_local_tile, const float* d_local_scales,
    const TpPeerPtrs4& peers_bulk,
    float* d_res_tile, int row0_global, int n_rows, int D,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (n_rows <= 0 || D <= 0) return;
  const size_t smem_bytes = static_cast<size_t>(D) * sizeof(float);
  ensure_tp2_fused_smem_attr(smem_bytes);
  const int n_peers = world - 1;
  if (n_peers == 3) {
    if (peer_fp16) {
      k_tpn_bulk_add_fused_norm_rot128<true, 3><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
          d_local_tile, d_local_scales, peers_bulk, my_rank, d_res_tile, row0_global, D,
          post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
          xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
    } else {
      k_tpn_bulk_add_fused_norm_rot128<false, 3><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
          d_local_tile, nullptr, peers_bulk, my_rank, d_res_tile, row0_global, D,
          post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
          xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
    }
  } else {
    if (peer_fp16) {
      k_tpn_bulk_add_fused_norm_rot128<true, 1><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
          d_local_tile, d_local_scales, peers_bulk, my_rank, d_res_tile, row0_global, D,
          post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
          xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
    } else {
      k_tpn_bulk_add_fused_norm_rot128<false, 1><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
          d_local_tile, nullptr, peers_bulk, my_rank, d_res_tile, row0_global, D,
          post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
          xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
    }
  }
}

inline void launch_tpn_bulk_unpack_fused_norm_rot128(
    cudaStream_t stream, bool is_fp16,
    const void* d_sum_tile, const float* d_sum_scales,
    float* d_res_tile, int row0_global, int n_rows, int D,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (n_rows <= 0 || D <= 0) return;
  const size_t smem_bytes = static_cast<size_t>(D) * sizeof(float);
  ensure_tp2_fused_smem_attr(smem_bytes);
  if (is_fp16) {
    k_tpn_bulk_unpack_fused_norm_rot128<true><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
        d_sum_tile, d_sum_scales, d_res_tile, row0_global, D,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  } else {
    k_tpn_bulk_unpack_fused_norm_rot128<false><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
        d_sum_tile, nullptr, d_res_tile, row0_global, D,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  }
}

inline void launch_tpn_vec_add_f32(cudaStream_t stream, int world, int my_rank,
                                   float* d_local, const TpPeerPtrs4& peers_bulk,
                                   float* d_res_x_opt, int total) {
  if (total <= 0) return;
  const int grid = std::min(512, std::max(1, (total + 255) / 256));
  if (world - 1 == 3) {
    k_tpn_vec_add_f32<3><<<grid, 256, 0, stream>>>(d_local, peers_bulk, my_rank, d_res_x_opt, total);
  } else {
    k_tpn_vec_add_f32<1><<<grid, 256, 0, stream>>>(d_local, peers_bulk, my_rank, d_res_x_opt, total);
  }
}

inline void launch_tpn_vec_add_single_f32(cudaStream_t stream, float* d_res, const float* d_src, int total) {
  if (total <= 0) return;
  const int n_work = ((total & 3) == 0) ? (total >> 2) : total;
  const int grid = std::min(512, std::max(1, (n_work + 255) / 256));
  k_tpn_vec_add_single_f32<<<grid, 256, 0, stream>>>(d_res, d_src, total);
}

}  // namespace axd::kern::tp2
