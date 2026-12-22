#pragma once
// Volta `sm_70` 2-GPU NVLink P2P & Host-Fallback Tensor-Parallel (TP=2) AllReduce Primitives
// for VoltaXceed-Dense (`vxd`).
//
// Two specialized communication regimes:
//   1. Decode & Speculative Tree Verify (`M <= 32`):
//      - Zero-Fence 128-bit NVLink LL16 Direct-PUSH (`st.volatile.global.v4.u32` / `ld.volatile.global.v4.u32`):
//        packs 3 FP32 values + 32-bit monotonic `seq` tag per 16B NVLink transaction, using Push-All-Then-Poll-All
//        so every packet for a row flies across NVLink in a single RTT.
//      - Fused Single-Kernel `k_tp2_ll16_allreduce_fused_norm_rot128`: executes LL16 AllReduce -> PostNorm ->
//        Residual Update -> Optional BF16 Tap Capture -> Next Sublayer RMSNorm -> In-Register FWHT-128/2x64
//        straight through Volta SMEM (eliminating 104 launches & 104 HBM2 round-trips/step, 100% FP32 exact!).
//      - Automatic 8-byte mapped-host LL8 fallback (`uint2 {val, seq}` + `__nanosleep(32)`) on non-P2P PCIe links.
//   2. Bulk Chunked Prefill (`M > 32`):
//      - Row-Scaled FP16 (`2.0006 B/elem`, 10-bit mantissa + full FP32 exponent range) bidirectional NVLink DMA
//        overlapped on a dedicated `comm_stream` with Fused `AddPeer + PostNorm + Res + NextRMSNorm + FWHT`.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "kern/gpu_fitq_sm86.cuh"

namespace axd::kern::tp2 {

inline constexpr int kTp2Slots = 4;
inline constexpr int kTp2MaxLl16Rows = 32;
inline constexpr int kTp2BulkTileRows = 512;
inline constexpr int kTp2MaxFusedSmemDim = 16384;
inline constexpr int kTp2MaxRowCtas = 16;
inline constexpr int kTp2Ll16Fp32PktsPerBlk128 = 43;  // ceil(128 / 3)
inline constexpr int kTp2Ll16Bf16PktsPerBlk128 = 22;  // ceil(128 / 6)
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

__device__ __forceinline__ void tp2_st_u2_vol(uint2* p, uint2 v) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};"
               ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ uint2 tp2_ld_u2_vol(const uint2* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void tp2_st_u32_vol(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t tp2_ld_u32_vol(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ float tp2_ld_f32_vol(const float* p) {
  float v;
  asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t tp2_make_seq(uint32_t epoch, int sync_id) {
  // Never zero (`sync_id + 1 >= 1` for sync_id in [0, 1022]); supports up to 511 layers x 2 syncs/layer.
  return ((epoch & 0x3FFFFFu) << 10) | static_cast<uint32_t>((sync_id + 1) & 0x3FF);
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

// 128-bit Zero-Fence NVLink LL16 Direct-PUSH AllReduce (2-GPU symmetric, bit-exact IEEE-754 commutative FP32).
// Push-All-Then-Poll-All blasts all packets across NVLink in a single RTT inside a wave-deadlock-free grid.
static __global__ void __launch_bounds__(256) k_tp2_ll16_allreduce_f32(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total,
    uint4* __restrict__ peer_ll16_slot,
    const uint4* __restrict__ my_ll16_slot,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) return;
  const int n_pkts = (total + 2) / 3;
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;

  // Phase 1: Blast all pushes back-to-back at full NVLink line rate.
  for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
    const int base = pkt_idx * 3;
    const float v0 = d_buf[base];
    const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
    const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
    const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
    tp2_st_u4_vol(peer_ll16_slot + pkt_idx, pkt);
  }

  // Phase 2: Poll all peer arrivals and write back (or fuse residual add).
  unsigned long long t_end = 0ull;
  for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
    const uint4* mp = my_ll16_slot + pkt_idx;
    uint4 rv;
    uint32_t spins = 0;
    while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
      if ((++spins & 16383u) == 0u) {
        if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) return;
        if (t_end == 0ull) {
          t_end = tp2_gtime() + kTp2WaitNs;
        } else if (tp2_gtime() > t_end) {
          if (d_timeout_flag) tp2_st_u32_vol(d_timeout_flag, 1u);
          return;
        }
      }
    }

    const int base = pkt_idx * 3;
    const float a0 = d_buf[base] + __uint_as_float(rv.x);
    const float a1 = (base + 1 < total) ? (d_buf[base + 1] + __uint_as_float(rv.y)) : 0.0f;
    const float a2 = (base + 2 < total) ? (d_buf[base + 2] + __uint_as_float(rv.z)) : 0.0f;

    if (d_res_x_opt != nullptr) {
      d_res_x_opt[base] += a0;
      if (base + 1 < total) d_res_x_opt[base + 1] += a1;
      if (base + 2 < total) d_res_x_opt[base + 2] += a2;
    } else {
      d_buf[base] = a0;
      if (base + 1 < total) d_buf[base + 1] = a1;
      if (base + 2 < total) d_buf[base + 2] = a2;
    }
  }
}

// 128-bit Half-Width NVLink LL16-F16 Direct-PUSH AllReduce (6 x FP16 + 32-bit `seq` per 16B packet = 2x less traffic!).
// Computes `f32(f16(local)) + f32(f16(peer))` via native Volta FP16x2 hardware -> 10-bit precision & 100% Rank0/Rank1 symmetry!
static __global__ void __launch_bounds__(256) k_tp2_ll16_allreduce_bf16(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total,
    uint4* __restrict__ peer_ll16_slot,
    const uint4* __restrict__ my_ll16_slot,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) return;
  const int n_pkts = (total + 5) / 6;
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;

  // Phase 1: Blast all 6x-FP16 packets at full NVLink line rate.
  for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
    const int base = pkt_idx * 6;
    const float v0 = d_buf[base];
    const float v1 = (base + 1 < total) ? d_buf[base + 1] : 0.0f;
    const float v2 = (base + 2 < total) ? d_buf[base + 2] : 0.0f;
    const float v3 = (base + 3 < total) ? d_buf[base + 3] : 0.0f;
    const float v4 = (base + 4 < total) ? d_buf[base + 4] : 0.0f;
    const float v5 = (base + 5 < total) ? d_buf[base + 5] : 0.0f;
    const uint4 pkt = make_uint4(
        tp2_pack_f16x2_sat(v0, v1),
        tp2_pack_f16x2_sat(v2, v3),
        tp2_pack_f16x2_sat(v4, v5),
        seq);
    tp2_st_u4_vol(peer_ll16_slot + pkt_idx, pkt);
  }

  // Phase 2: Poll all peer arrivals and write back symmetric `f32(f16(local)) + f32(f16(peer))`.
  unsigned long long t_end = 0ull;
  for (int pkt_idx = tid_g; pkt_idx < n_pkts; pkt_idx += grid_stride) {
    const uint4* mp = my_ll16_slot + pkt_idx;
    uint4 rv;
    uint32_t spins = 0;
    while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
      if ((++spins & 16383u) == 0u) {
        if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) return;
        if (t_end == 0ull) {
          t_end = tp2_gtime() + kTp2WaitNs;
        } else if (tp2_gtime() > t_end) {
          if (d_timeout_flag) tp2_st_u32_vol(d_timeout_flag, 1u);
          return;
        }
      }
    }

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
    const float2 p01 = tp2_unpack_f16x2(rv.x);
    const float2 p23 = tp2_unpack_f16x2(rv.y);
    const float2 p45 = tp2_unpack_f16x2(rv.z);
    const float a0 = l01.x + p01.x;
    const float a1 = l01.y + p01.y;
    const float a2 = l23.x + p23.x;
    const float a3 = l23.y + p23.y;
    const float a4 = l45.x + p45.x;
    const float a5 = l45.y + p45.y;

    if (d_res_x_opt != nullptr) {
      d_res_x_opt[base] += a0;
      if (base + 1 < total) d_res_x_opt[base + 1] += a1;
      if (base + 2 < total) d_res_x_opt[base + 2] += a2;
      if (base + 3 < total) d_res_x_opt[base + 3] += a3;
      if (base + 4 < total) d_res_x_opt[base + 4] += a4;
      if (base + 5 < total) d_res_x_opt[base + 5] += a5;
    } else {
      d_buf[base] = a0;
      if (base + 1 < total) d_buf[base + 1] = a1;
      if (base + 2 < total) d_buf[base + 2] = a2;
      if (base + 3 < total) d_buf[base + 3] = a3;
      if (base + 4 < total) d_buf[base + 4] = a4;
      if (base + 5 < total) d_buf[base + 5] = a5;
    }
  }
}

// MULTI-CTA FUSED Decode/Verify Single-Kernel (`C` CTAs/row, `M * C <= sm_count` -> 13-64 SMs blasting NVLink in parallel!):
//   - Each CTA owns a disjoint contiguous range `[b0, b1)` of 128-element blocks (`2..6.5 KB` SMEM -> max occupancy!).
//   - `USE_BF16=true`: 6x BF16/pkt (`50%` NVLink traffic, symmetric `f32(bf16(a))+f32(bf16(b))` bit-exact across both GPUs!).
//   - `USE_BF16=false`: 3x FP32/pkt (100% IEEE-754 FP32 exact!).
//   - Deterministic `Tp2RowBar` reduction (sums `partial[0..C-1]` in fixed order -> bit-exact across Rank 0 & Rank 1,
//     self-resetting before release -> 100% CUDA Graph safe with ZERO `cudaMemset`!).
template <bool USE_BF16>
static __global__ void __launch_bounds__(128) k_tp2_ll16_multi_cta_fused_norm_rot128(
    const float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D, int C,
    uint4* __restrict__ peer_ll16_slot,
    const uint4* __restrict__ my_ll16_slot,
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
  constexpr int kPktsPerBlk = USE_BF16 ? kTp2Ll16Bf16PktsPerBlk128 : kTp2Ll16Fp32PktsPerBlk128;
  extern __shared__ float s_buf[];  // `(b1 - b0) * 128` floats (typically 2..6.5 KB!)
  __shared__ float warp_sums[kWarps];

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
  if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) return;

  const int col0 = b0 << 7;
  const int elems_cta = n_blk << 7;
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  const size_t pkt_base = (static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(b0)) * kPktsPerBlk;
  const float* sub_cta = d_sub + static_cast<size_t>(m) * D + col0;

  // Phase 1A + 1B: Push-All-Then-Poll-All across NVLink for this CTA's slice `[col0, col0 + elems_cta)`.
  float sq_p = 0.0f;
  unsigned long long t_end = 0ull;
  if constexpr (USE_BF16) {
    const int n_pkts = (elems_cta + 5) / 6;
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
      tp2_st_u4_vol(peer_ll16_slot + pkt_base + p, make_uint4(q01, q23, q45, seq));
    }
    for (int p = tid; p < n_pkts; p += kThreads) {
      const uint4* mp = my_ll16_slot + pkt_base + p;
      uint4 rv;
      uint32_t spins = 0;
      while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
        if ((++spins & 16383u) == 0u) {
          if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) return;
          if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
          else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) tp2_st_u32_vol(d_timeout_flag, 1u);
            return;
          }
        }
      }
      const int loc = p * 6;
      const float2 p01 = tp2_unpack_f16x2(rv.x);
      const float2 p23 = tp2_unpack_f16x2(rv.y);
      const float2 p45 = tp2_unpack_f16x2(rv.z);
      const float a0 = s_buf[loc] + p01.x;
      s_buf[loc] = a0;
      if (post_w) sq_p += a0 * a0;
      if (loc + 1 < elems_cta) {
        const float a1 = s_buf[loc + 1] + p01.y;
        s_buf[loc + 1] = a1;
        if (post_w) sq_p += a1 * a1;
      }
      if (loc + 2 < elems_cta) {
        const float a2 = s_buf[loc + 2] + p23.x;
        s_buf[loc + 2] = a2;
        if (post_w) sq_p += a2 * a2;
      }
      if (loc + 3 < elems_cta) {
        const float a3 = s_buf[loc + 3] + p23.y;
        s_buf[loc + 3] = a3;
        if (post_w) sq_p += a3 * a3;
      }
      if (loc + 4 < elems_cta) {
        const float a4 = s_buf[loc + 4] + p45.x;
        s_buf[loc + 4] = a4;
        if (post_w) sq_p += a4 * a4;
      }
      if (loc + 5 < elems_cta) {
        const float a5 = s_buf[loc + 5] + p45.y;
        s_buf[loc + 5] = a5;
        if (post_w) sq_p += a5 * a5;
      }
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
      tp2_st_u4_vol(peer_ll16_slot + pkt_base + p,
                    make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq));
    }
    for (int p = tid; p < n_pkts; p += kThreads) {
      const uint4* mp = my_ll16_slot + pkt_base + p;
      uint4 rv;
      uint32_t spins = 0;
      while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
        if ((++spins & 16383u) == 0u) {
          if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) return;
          if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
          else if (tp2_gtime() > t_end) {
            if (d_timeout_flag) tp2_st_u32_vol(d_timeout_flag, 1u);
            return;
          }
        }
      }
      const int loc = p * 3;
      const float a0 = s_buf[loc] + __uint_as_float(rv.x);
      s_buf[loc] = a0;
      if (post_w) sq_p += a0 * a0;
      if (loc + 1 < elems_cta) {
        const float a1 = s_buf[loc + 1] + __uint_as_float(rv.y);
        s_buf[loc + 1] = a1;
        if (post_w) sq_p += a1 * a1;
      }
      if (loc + 2 < elems_cta) {
        const float a2 = s_buf[loc + 2] + __uint_as_float(rv.z);
        s_buf[loc + 2] = a2;
        if (post_w) sq_p += a2 * a2;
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
        warp_sums[0] = rsqrtf(cta_tot / static_cast<float>(D) + post_eps);
      } else {
        bar.partial_p[cta_id] = cta_tot;
        __threadfence();
        const uint32_t arrived = atomicAdd(&bar.cnt_p, 1u) + 1u;
        if (arrived == static_cast<uint32_t>(C)) {
          float full_tot = 0.0f;
          for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_vol(&bar.partial_p[c]);
          const float ip = rsqrtf(full_tot / static_cast<float>(D) + post_eps);
          bar.cnt_p = 0u;
          bar.inv_p = ip;
          __threadfence();
          tp2_st_u32_vol(&bar.seq_p, seq);
          warp_sums[0] = ip;
        } else {
          uint32_t spins = 0;
          while (tp2_ld_u32_vol(&bar.seq_p) != seq) {
            if ((++spins & 16383u) == 0u) {
              if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) break;
              if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
              else if (tp2_gtime() > t_end) {
                if (d_timeout_flag) tp2_st_u32_vol(d_timeout_flag, 1u);
                break;
              }
            }
          }
          warp_sums[0] = tp2_ld_f32_vol(&bar.inv_p);
        }
      }
    }
    __syncthreads();
    inv_post = warp_sums[0];
  } else {
    __syncthreads();
  }

  // Phase 2: Coalesced float4 Residual Update + BF16 Tap + local `sq_n` on `[col0, col0 + elems_cta)`.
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
      warp_sums[0] = rsqrtf(cta_tot / static_cast<float>(D) + next_eps);
    } else {
      bar.partial_n[cta_id] = cta_tot;
      __threadfence();
      const uint32_t arrived = atomicAdd(&bar.cnt_n, 1u) + 1u;
      if (arrived == static_cast<uint32_t>(C)) {
        float full_tot = 0.0f;
        for (int c = 0; c < C; ++c) full_tot += tp2_ld_f32_vol(&bar.partial_n[c]);
        const float in_v = rsqrtf(full_tot / static_cast<float>(D) + next_eps);
        bar.cnt_n = 0u;
        bar.inv_n = in_v;
        __threadfence();
        tp2_st_u32_vol(&bar.seq_n, seq);
        warp_sums[0] = in_v;
      } else {
        uint32_t spins = 0;
        while (tp2_ld_u32_vol(&bar.seq_n) != seq) {
          if ((++spins & 16383u) == 0u) {
            if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) break;
            if (t_end == 0ull) t_end = tp2_gtime() + kTp2WaitNs;
            else if (tp2_gtime() > t_end) {
              if (d_timeout_flag) tp2_st_u32_vol(d_timeout_flag, 1u);
              break;
            }
          }
        }
        warp_sums[0] = tp2_ld_f32_vol(&bar.inv_n);
      }
    }
  }
  __syncthreads();

  // Phase 3: Apply `next_w` + In-Register FWHT-128/2x64 for blocks `[b0, b1)` straight from SMEM!
  const float inv_next = warp_sums[0];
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

// FUSED Decode/Verify Single-Kernel:
//   NVLink LL16 Push-All/Poll-All -> PostNorm (optional) -> Residual Update `d_res` (+ `layer_scalar`)
//   -> Optional BF16 Target Tap Capture -> Next Sublayer RMSNorm + In-Register FWHT-128/2x64 Rotation!
// Grid = `M` CTAs (`M <= 32 <= sm_count` -> 100% simultaneous residency, wave-deadlock-free).
// Zero writes to `d_sub`, zero second HBM2 reads of `d_sub` or `d_res` (`s_buf[D]` stays 100% in Volta SMEM!).
template <int THREADS>
static __global__ void __launch_bounds__(THREADS) k_tp2_ll16_allreduce_fused_norm_rot128(
    const float* __restrict__ d_sub,
    float* __restrict__ d_res,
    int D,
    uint4* __restrict__ peer_ll16_slot,
    const uint4* __restrict__ my_ll16_slot,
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
  constexpr int kWarps = THREADS / 32;
  extern __shared__ float s_buf[];  // D + 4 floats
  __shared__ float warp_sums[kWarps];

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) return;
  const int n_pkts_row = (D + 2) / 3;
  const size_t pkt_base = static_cast<size_t>(m) * static_cast<size_t>(n_pkts_row);
  const float* sub_m = d_sub + static_cast<size_t>(m) * D;

  // Phase 1A: Stage local partial in SMEM & blast ALL LL16 pushes for row `m` without waiting.
  for (int pkt_loc = tid; pkt_loc < n_pkts_row; pkt_loc += THREADS) {
    const int base = pkt_loc * 3;
    const float v0 = sub_m[base];
    const float v1 = (base + 1 < D) ? sub_m[base + 1] : 0.0f;
    const float v2 = (base + 2 < D) ? sub_m[base + 2] : 0.0f;
    s_buf[base] = v0;
    if (base + 1 < D) s_buf[base + 1] = v1;
    if (base + 2 < D) s_buf[base + 2] = v2;
    const uint4 pkt = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq);
    tp2_st_u4_vol(peer_ll16_slot + pkt_base + pkt_loc, pkt);
  }

  // Phase 1B: Poll ALL peer packets, sum into SMEM `s_buf`, and accumulate PostNorm `sq_p`.
  float sq_p = 0.0f;
  unsigned long long t_end = 0ull;
  for (int pkt_loc = tid; pkt_loc < n_pkts_row; pkt_loc += THREADS) {
    const uint4* mp = my_ll16_slot + pkt_base + pkt_loc;
    uint4 rv;
    uint32_t spins = 0;
    while ((rv = tp2_ld_u4_vol(mp)).w != seq) {
      if ((++spins & 16383u) == 0u) {
        if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) return;
        if (t_end == 0ull) {
          t_end = tp2_gtime() + kTp2WaitNs;
        } else if (tp2_gtime() > t_end) {
          if (d_timeout_flag) tp2_st_u32_vol(d_timeout_flag, 1u);
          return;
        }
      }
    }
    const int base = pkt_loc * 3;
    const float a0 = s_buf[base] + __uint_as_float(rv.x);
    s_buf[base] = a0;
    if (post_w) sq_p += a0 * a0;
    if (base + 1 < D) {
      const float a1 = s_buf[base + 1] + __uint_as_float(rv.y);
      s_buf[base + 1] = a1;
      if (post_w) sq_p += a1 * a1;
    }
    if (base + 2 < D) {
      const float a2 = s_buf[base + 2] + __uint_as_float(rv.z);
      s_buf[base + 2] = a2;
      if (post_w) sq_p += a2 * a2;
    }
  }

  float inv_post = 1.0f;
  if (post_w) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq_p += __shfl_xor_sync(0xFFFFFFFFu, sq_p, mask);
    if (lane == 0) warp_sums[warp] = sq_p;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < kWarps) ? warp_sums[lane] : 0.0f;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) warp_sums[0] = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    inv_post = warp_sums[0];
  } else {
    __syncthreads();
  }

  // Phase 2: Coalesced float4 Residual Update `d_res` + overwrite SMEM `s_buf` + optional BF16 tap + `sq_n`.
  float* res_m = d_res + static_cast<size_t>(m) * D;
  float4* r4 = reinterpret_cast<float4*>(res_m);
  float4* s4 = reinterpret_cast<float4*>(s_buf);
  const float l_scale = layer_scalar ? layer_scalar[0] : 1.0f;
  const int D4 = D >> 2;
  uint2* tap_u2 = (d_tap_bf16_opt != nullptr && tap_slot >= 0)
                      ? reinterpret_cast<uint2*>(
                            d_tap_bf16_opt + (static_cast<size_t>(m) * num_taps + tap_slot) * D)
                      : nullptr;

  float sq_n = 0.0f;
  if (post_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    for (int i = tid; i < D4; i += THREADS) {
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
        const uint32_t lo = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x0)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x1)) << 16);
        const uint32_t hi = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x2)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x3)) << 16);
        tap_u2[i] = make_uint2(lo, hi);
      }
    }
  } else {
    for (int i = tid; i < D4; i += THREADS) {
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
        const uint32_t lo = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x0)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x1)) << 16);
        const uint32_t hi = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x2)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x3)) << 16);
        tap_u2[i] = make_uint2(lo, hi);
      }
    }
  }

  if (!do_next_rot) return;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_n += __shfl_xor_sync(0xFFFFFFFFu, sq_n, mask);
  if (lane == 0) warp_sums[warp] = sq_n;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < kWarps) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) warp_sums[0] = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  // Phase 3: Read SMEM `s_buf` (ZERO HBM2 read!) -> apply `next_w` + FWHT-128/2x64 -> `x_rot_f16` / `xq`!
  const float inv_next = warp_sums[0];
  const int nb = D >> 7;
  for (int b = warp; b < nb; b += kWarps) {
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
    gpu::store_rot128_outputs(v0, v1, v2, v3, m, b, nb, lane, xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64);
  }
}

// 64-bit Mapped-Host LL8 AllReduce fallback (for PCIe-only GPUs or `--tp-link host` ablation).
static __global__ void __launch_bounds__(256) k_tp2_ll8_host_allreduce_f32(
    float* __restrict__ d_buf,
    float* __restrict__ d_res_x_opt,
    int total,
    uint2* __restrict__ my_tx_slot,
    const uint2* __restrict__ peer_rx_slot,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id,
    uint32_t* __restrict__ d_timeout_flag) {
  const uint32_t seq = tp2_make_seq(*d_epoch_ptr, sync_id);
  if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) return;
  const int tid_g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int grid_stride = static_cast<int>(gridDim.x) * 256;

  for (int idx = tid_g; idx < total; idx += grid_stride) {
    tp2_st_u2_vol(my_tx_slot + idx, make_uint2(__float_as_uint(d_buf[idx]), seq));
  }

  unsigned long long t_end = 0ull;
  for (int idx = tid_g; idx < total; idx += grid_stride) {
    const uint2* mp = peer_rx_slot + idx;
    uint2 rv;
    uint32_t spins = 0;
    while ((rv = tp2_ld_u2_vol(mp)).y != seq) {
      tp2_nanosleep(32);
      if ((++spins & 16383u) == 0u) {
        if (d_timeout_flag && tp2_ld_u32_vol(d_timeout_flag) != 0u) return;
        if (t_end == 0ull) {
          t_end = tp2_gtime() + kTp2WaitNs;
        } else if (tp2_gtime() > t_end) {
          if (d_timeout_flag) tp2_st_u32_vol(d_timeout_flag, 1u);
          return;
        }
      }
    }
    const float sum = d_buf[idx] + __uint_as_float(rv.x);
    if (d_res_x_opt != nullptr) {
      d_res_x_opt[idx] += sum;
    } else {
      d_buf[idx] = sum;
    }
  }
}

// Row-Scaled FP16 Bulk Prefill Pack (`[n_rows x D]` `__half` + `[n_rows]` `float` scales = 50% NVLink traffic!).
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

// FUSED Bulk Prefill Tile Consumer:
//   Unpack Local & Peer symmetrically (both Row-Scaled FP16 or both FP32 -> bit-exact across Rank 0 & Rank 1!)
//   -> PostNorm -> Residual Update `d_res` -> Optional BF16 Target Tap Capture -> Next Sublayer RMSNorm + FWHT!
// Runs overlapped on `compute_stream` while `comm_stream` pushes tile `t+1` over NVLink!
template <bool PEER_FP16>
static __global__ void __launch_bounds__(256) k_tp2_bulk_add_fused_norm_rot128(
    const void* __restrict__ d_local_tile,
    const float* __restrict__ d_local_scales,
    const void* __restrict__ d_peer_tile,
    const float* __restrict__ d_peer_scales,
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

  const int m_loc = static_cast<int>(blockIdx.x);
  const int m_glob = row0_global + m_loc;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;

  float4* s4 = reinterpret_cast<float4*>(s_buf);

  float sq_p = 0.0f;
  if constexpr (PEER_FP16) {
    // Symmetric Row-Scaled FP16 dequant + commutative FP32 add:
    //   `__fmul_rn(f_local, lsc) + __fmul_rn(f_peer, psc)` is strictly bit-identical on Rank 0 & Rank 1!
    const float lsc = d_local_scales[m_loc];
    const float psc = d_peer_scales[m_loc];
    const uint2* l2 = reinterpret_cast<const uint2*>(
        static_cast<const __half*>(d_local_tile) + static_cast<size_t>(m_loc) * D);
    const uint2* p2 = reinterpret_cast<const uint2*>(
        static_cast<const __half*>(d_peer_tile) + static_cast<size_t>(m_loc) * D);
    for (int i = tid; i < D4; i += 256) {
      const uint2 lu = __ldg(l2 + i);
      const uint2 pu = __ldg(p2 + i);
      const float2 lf0 = __half22float2(*reinterpret_cast<const __half2*>(&lu.x));
      const float2 lf1 = __half22float2(*reinterpret_cast<const __half2*>(&lu.y));
      const float2 pf0 = __half22float2(*reinterpret_cast<const __half2*>(&pu.x));
      const float2 pf1 = __half22float2(*reinterpret_cast<const __half2*>(&pu.y));
      const float a0 = __fadd_rn(__fmul_rn(lf0.x, lsc), __fmul_rn(pf0.x, psc));
      const float a1 = __fadd_rn(__fmul_rn(lf0.y, lsc), __fmul_rn(pf0.y, psc));
      const float a2 = __fadd_rn(__fmul_rn(lf1.x, lsc), __fmul_rn(pf1.x, psc));
      const float a3 = __fadd_rn(__fmul_rn(lf1.y, lsc), __fmul_rn(pf1.y, psc));
      s4[i] = make_float4(a0, a1, a2, a3);
      if (post_w) sq_p += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }
  } else {
    (void)d_local_scales;
    (void)d_peer_scales;
    const float4* sub4 = reinterpret_cast<const float4*>(
        static_cast<const float*>(d_local_tile) + static_cast<size_t>(m_loc) * D);
    const float4* p4 = reinterpret_cast<const float4*>(
        static_cast<const float*>(d_peer_tile) + static_cast<size_t>(m_loc) * D);
    for (int i = tid; i < D4; i += 256) {
      const float4 lv = __ldg(sub4 + i);
      const float4 pv = __ldg(p4 + i);
      const float a0 = __fadd_rn(lv.x, pv.x);
      const float a1 = __fadd_rn(lv.y, pv.y);
      const float a2 = __fadd_rn(lv.z, pv.z);
      const float a3 = __fadd_rn(lv.w, pv.w);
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
      if (lane == 0) warp_sums[0] = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    inv_post = warp_sums[0];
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
        const uint32_t lo = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x0)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x1)) << 16);
        const uint32_t hi = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x2)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x3)) << 16);
        tap_u2[i] = make_uint2(lo, hi);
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
        const uint32_t lo = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x0)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x1)) << 16);
        const uint32_t hi = static_cast<uint32_t>(tp2_f32_to_bf16_rne(x2)) |
                            (static_cast<uint32_t>(tp2_f32_to_bf16_rne(x3)) << 16);
        tap_u2[i] = make_uint2(lo, hi);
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
    if (lane == 0) warp_sums[0] = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  const float inv_next = warp_sums[0];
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

// Coalesced float4 elementwise sum for Bulk Prefill P2P AllReduce fallback (`M > 32`).
static __global__ void __launch_bounds__(256) k_tp2_vec_add_f32(
    float* __restrict__ d_local,
    const float* __restrict__ d_peer,
    float* __restrict__ d_res_x_opt,
    int total) {
  const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * 256;
  if ((total & 3) == 0) {
    const int n4 = total >> 2;
    float4* l4 = reinterpret_cast<float4*>(d_local);
    const float4* p4 = reinterpret_cast<const float4*>(d_peer);
    if (d_res_x_opt != nullptr) {
      float4* r4 = reinterpret_cast<float4*>(d_res_x_opt);
      for (int i = tid; i < n4; i += stride) {
        const float4 a = l4[i];
        const float4 b = __ldg(p4 + i);
        const float4 r = r4[i];
        r4[i] = make_float4(r.x + a.x + b.x, r.y + a.y + b.y, r.z + a.z + b.z, r.w + a.w + b.w);
      }
    } else {
      for (int i = tid; i < n4; i += stride) {
        const float4 a = l4[i];
        const float4 b = __ldg(p4 + i);
        l4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
      }
    }
    return;
  }
  if (d_res_x_opt != nullptr) {
    for (int i = tid; i < total; i += stride) {
      d_res_x_opt[i] += d_local[i] + d_peer[i];
    }
  } else {
    for (int i = tid; i < total; i += stride) {
      d_local[i] += d_peer[i];
    }
  }
}

inline void ensure_tp2_fused_smem_attr(size_t smem_bytes) {
  static std::atomic<uint32_t> attr_mask{0};
  const uint32_t dev_bit = 1u << gpu::current_device_slot();
  if ((attr_mask.load(std::memory_order_acquire) & dev_bit) == 0u) {
    const int max_s = static_cast<int>(std::max<size_t>(smem_bytes, (kTp2MaxFusedSmemDim + 4) * sizeof(float)));
    (void)cudaFuncSetAttribute(k_tp2_ll16_allreduce_fused_norm_rot128<256>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_tp2_ll16_allreduce_fused_norm_rot128<512>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_tp2_ll16_multi_cta_fused_norm_rot128<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_tp2_ll16_multi_cta_fused_norm_rot128<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_tp2_bulk_add_fused_norm_rot128<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(k_tp2_bulk_add_fused_norm_rot128<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (max_s > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_tp2_ll16_allreduce_fused_norm_rot128<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      (void)cudaFuncSetAttribute(k_tp2_ll16_allreduce_fused_norm_rot128<512>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      (void)cudaFuncSetAttribute(k_tp2_ll16_multi_cta_fused_norm_rot128<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      (void)cudaFuncSetAttribute(k_tp2_ll16_multi_cta_fused_norm_rot128<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      (void)cudaFuncSetAttribute(k_tp2_bulk_add_fused_norm_rot128<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
      (void)cudaFuncSetAttribute(k_tp2_bulk_add_fused_norm_rot128<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_s);
    }
    attr_mask.fetch_or(dev_bit, std::memory_order_release);
  }
}

inline void launch_tp2_ll16_allreduce(cudaStream_t stream,
                                      float* d_buf,
                                      float* d_res_x_opt,
                                      int total,
                                      uint4* peer_ll16_base,
                                      const uint4* my_ll16_base,
                                      size_t slot_stride_u4,
                                      const uint32_t* d_epoch_ptr,
                                      int sync_id,
                                      int sm_count,
                                      uint32_t* d_timeout_flag) {
  if (total <= 0) return;
  const int slot = sync_id & (kTp2Slots - 1);
  const int n_pkts = (total + 2) / 3;
  const int needed = (n_pkts + 255) / 256;
  const int grid = std::max(1, std::min(needed, std::max(1, sm_count)));
  k_tp2_ll16_allreduce_f32<<<grid, 256, 0, stream>>>(
      d_buf, d_res_x_opt, total,
      peer_ll16_base + static_cast<size_t>(slot) * slot_stride_u4,
      my_ll16_base + static_cast<size_t>(slot) * slot_stride_u4,
      d_epoch_ptr, sync_id, d_timeout_flag);
}

inline void launch_tp2_ll16_allreduce_bf16(cudaStream_t stream,
                                           float* d_buf,
                                           float* d_res_x_opt,
                                           int total,
                                           uint4* peer_ll16_base,
                                           const uint4* my_ll16_base,
                                           size_t slot_stride_u4,
                                           const uint32_t* d_epoch_ptr,
                                           int sync_id,
                                           int sm_count,
                                           uint32_t* d_timeout_flag) {
  if (total <= 0) return;
  const int slot = sync_id & (kTp2Slots - 1);
  const int n_pkts = (total + 5) / 6;
  const int needed = (n_pkts + 255) / 256;
  const int grid = std::max(1, std::min(needed, std::max(1, sm_count)));
  k_tp2_ll16_allreduce_bf16<<<grid, 256, 0, stream>>>(
      d_buf, d_res_x_opt, total,
      peer_ll16_base + static_cast<size_t>(slot) * slot_stride_u4,
      my_ll16_base + static_cast<size_t>(slot) * slot_stride_u4,
      d_epoch_ptr, sync_id, d_timeout_flag);
}

inline void launch_tp2_ll16_multi_cta_fused_norm_rot128(
    cudaStream_t stream, bool use_bf16,
    const float* d_sub, float* d_res,
    int M, int D, int sm_count,
    uint4* peer_ll16_base, const uint4* my_ll16_base, size_t slot_stride_u4,
    Tp2RowBar* d_row_bars,
    const uint32_t* d_epoch_ptr, int sync_id, uint32_t* d_timeout_flag,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (M <= 0 || D <= 0) return;
  const int nb = D >> 7;
  // Choose `C` CTAs/row so `M * C <= sm_count` (guaranteed simultaneous SM residency, 0 wave deadlock!).
  const int max_c_hw = std::max(1, std::min({kTp2MaxRowCtas, nb, std::max(1, sm_count) / M}));
  int C = max_c_hw;
  if (M == 1 && nb >= 13) C = std::min(max_c_hw, 13);
  else if (M <= 4) C = std::min(max_c_hw, 13);
  else if (M <= 16) C = std::min(max_c_hw, 4);
  else C = std::min(max_c_hw, 2);
  if (C < 1) C = 1;
  const int max_blks_cta = (nb + C - 1) / C;
  const size_t smem_bytes = static_cast<size_t>(max_blks_cta * 128 + 4) * sizeof(float);
  if (smem_bytes > 48 * 1024) ensure_tp2_fused_smem_attr(smem_bytes);
  const int slot = sync_id & (kTp2Slots - 1);
  uint4* p_slot = peer_ll16_base + static_cast<size_t>(slot) * slot_stride_u4;
  const uint4* m_slot = my_ll16_base + static_cast<size_t>(slot) * slot_stride_u4;
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  if (use_bf16) {
    k_tp2_ll16_multi_cta_fused_norm_rot128<true><<<grid, 128, smem_bytes, stream>>>(
        d_sub, d_res, D, C, p_slot, m_slot, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  } else {
    k_tp2_ll16_multi_cta_fused_norm_rot128<false><<<grid, 128, smem_bytes, stream>>>(
        d_sub, d_res, D, C, p_slot, m_slot, d_row_bars, d_epoch_ptr, sync_id, d_timeout_flag,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  }
}

inline void launch_tp2_ll16_allreduce_fused_norm_rot128(
    cudaStream_t stream,
    const float* d_sub, float* d_res,
    int M, int D,
    uint4* peer_ll16_base, const uint4* my_ll16_base, size_t slot_stride_u4,
    const uint32_t* d_epoch_ptr, int sync_id, uint32_t* d_timeout_flag,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (M <= 0 || D <= 0) return;
  const size_t smem_bytes = static_cast<size_t>(D + 4) * sizeof(float);
  ensure_tp2_fused_smem_attr(smem_bytes);
  const int slot = sync_id & (kTp2Slots - 1);
  uint4* p_slot = peer_ll16_base + static_cast<size_t>(slot) * slot_stride_u4;
  const uint4* m_slot = my_ll16_base + static_cast<size_t>(slot) * slot_stride_u4;
  if (M <= 4) {
    k_tp2_ll16_allreduce_fused_norm_rot128<512><<<static_cast<unsigned>(M), 512, smem_bytes, stream>>>(
        d_sub, d_res, D, p_slot, m_slot, d_epoch_ptr, sync_id, d_timeout_flag,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  } else {
    k_tp2_ll16_allreduce_fused_norm_rot128<256><<<static_cast<unsigned>(M), 256, smem_bytes, stream>>>(
        d_sub, d_res, D, p_slot, m_slot, d_epoch_ptr, sync_id, d_timeout_flag,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  }
}

inline void launch_tp2_pack_row_fp16(cudaStream_t stream, const float* d_src, int n_rows, int D,
                                     __half* d_dst_h16, float* d_dst_scales) {
  if (n_rows <= 0 || D <= 0) return;
  k_tp2_pack_row_fp16<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(d_src, n_rows, D, d_dst_h16, d_dst_scales);
}

inline void launch_tp2_bulk_add_fused_norm_rot128(
    cudaStream_t stream, bool peer_fp16,
    const void* d_local_tile, const float* d_local_scales,
    const void* d_peer_tile, const float* d_peer_scales,
    float* d_res_tile, int row0_global, int n_rows, int D,
    const float* post_w, float post_eps, const float* layer_scalar,
    bool do_next_rot, const float* next_w, float next_eps, bool add_unit_offset,
    gpu::FitqAct128* xq, float* x_rot_fp32, float* x_sum_fp32, __half* x_rot_f16, bool vtq_r64,
    uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
  if (n_rows <= 0 || D <= 0) return;
  const size_t smem_bytes = static_cast<size_t>(D) * sizeof(float);
  ensure_tp2_fused_smem_attr(smem_bytes);
  if (peer_fp16) {
    k_tp2_bulk_add_fused_norm_rot128<true><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
        d_local_tile, d_local_scales, d_peer_tile, d_peer_scales, d_res_tile, row0_global, D,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  } else {
    k_tp2_bulk_add_fused_norm_rot128<false><<<static_cast<unsigned>(n_rows), 256, smem_bytes, stream>>>(
        d_local_tile, nullptr, d_peer_tile, nullptr, d_res_tile, row0_global, D,
        post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, add_unit_offset,
        xq, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
  }
}

inline void launch_tp2_ll8_host_allreduce(cudaStream_t stream,
                                          float* d_buf,
                                          float* d_res_x_opt,
                                          int total,
                                          uint2* host_ll8_dev_ptr,
                                          size_t slot_stride_u2,
                                          int rank,
                                          const uint32_t* d_epoch_ptr,
                                          int sync_id,
                                          int sm_count,
                                          uint32_t* d_timeout_flag) {
  if (total <= 0) return;
  const int slot = sync_id & (kTp2Slots - 1);
  const int peer = 1 - rank;
  uint2* my_tx = host_ll8_dev_ptr + (static_cast<size_t>(slot) * 2 + static_cast<size_t>(rank)) * slot_stride_u2;
  const uint2* peer_rx = host_ll8_dev_ptr + (static_cast<size_t>(slot) * 2 + static_cast<size_t>(peer)) * slot_stride_u2;
  const int needed = (total + 255) / 256;
  const int grid = std::max(1, std::min(needed, std::max(1, sm_count)));
  k_tp2_ll8_host_allreduce_f32<<<grid, 256, 0, stream>>>(
      d_buf, d_res_x_opt, total, my_tx, peer_rx, d_epoch_ptr, sync_id, d_timeout_flag);
}

inline void launch_tp2_vec_add_f32(cudaStream_t stream,
                                   float* d_local,
                                   const float* d_peer,
                                   float* d_res_x_opt,
                                   int total) {
  if (total <= 0) return;
  const int n_work = ((total & 3) == 0) ? (total >> 2) : total;
  const int grid = std::min(512, std::max(1, (n_work + 255) / 256));
  k_tp2_vec_add_f32<<<grid, 256, 0, stream>>>(d_local, d_peer, d_res_x_opt, total);
}

}  // namespace axd::kern::tp2
