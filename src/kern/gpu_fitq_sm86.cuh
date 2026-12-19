#pragma once
// Volta `sm_70` (Tesla V100 16GB/32GB) + Turing `sm_75` + Ampere `sm_80`/`sm_86` FITQ-128 & Multi-Format
// Dense Linear CUDA Kernels for VoltaXceed-Dense (`vxd`).
//
// Four complementary execution tiers for y[M, N] = x[M, K] * W[N, K]^T (+= optional accumulate):
//   1a. `fitq_wmma_gemm_sm70` (M >= 8, N % 16 == 0, Volta `sm_70` / Turing `sm_75` — 125 TFLOPS FP16 Tensor Core on V100!):
//       - Zero-HBM-dequant SMEM-direct 4-step trellis unpack (`decode_4steps_smem`) -> skewed `__half` SMEM tile
//       - Hardware Volta `HMMA.884.F32.F32` (`nvcuda::wmma` `16x16x16` `__half -> float` FP32 accumulator)
//       - `19.4 KiB` SMEM at `MTILE=16` (`4 CTAs = 16 warps/SM` on V100 `96 KiB` SMEM!) for DFlash-2 `B=16` drafting & verify,
//         and `32.1 KiB` SMEM at `MTILE=64` for high-throughput Chunked Prefill!
//   1b. `fitq_imma_gemm_sm86` (M >= 8, N % 16 == 0, Ampere `sm_80` / `sm_86`+):
//       - Double-buffered `cp.async.cg.16B` + INT8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`.
//   2.  `fitq_dp4a_gemv_sm86` (M = 1..7, any N, `sm_61`+ including V100 `sm_70`):
//       - Low-latency warp-per-row rotated INT8 `dp4a.u32.s32` multi-row GEMV decoding each FITQ weight block once across M rows.
//   3.  `fitq_exact_fp32_gemv` (Exact FP32 rotated activations) + `k_generic_dense_gemv` (F32 / F16 / BF16 / Q8_0 / Q4_0,
//       zero `<cuda_bf16.h>` dependency for pure `sm_70` compatibility).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>

#include "core/error.h"
#include "core/ggml_types.h"
#include "kern/arch_policy.cuh"
#include "kern/cublas_loader.h"
#include "quant/fitq.h"

namespace axd::kern::gpu {

struct alignas(16) FitqAct128 {
  float scale;
  float sum_a;
  uint32_t pad[2];
  int32_t qs[32];  // 128 signed int8 rotated activations (4 per lane 0..31)
};
static_assert(sizeof(FitqAct128) == 144, "FitqAct128 must be 144 bytes (16B aligned)");

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(static_cast<uint32_t>(b_s8)), "r"(c));
  return d;
#else
  int32_t acc = c;
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>((a_u8 >> (8 * k)) & 0xFFu);
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b_s8) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

// 100%-in-register R_128 = D(s_128) * H_128 forward rotation across 1 warp (32 lanes x 4 floats = 128 elements).
__device__ __forceinline__ void fwht128_sign_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (vx::quant::fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;

  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= vx::quant::fitq::kInvSqrt128;
  v1 *= vx::quant::fitq::kInvSqrt128;
  v2 *= vx::quant::fitq::kInvSqrt128;
  v3 *= vx::quant::fitq::kInvSqrt128;
}

static __global__ void __launch_bounds__(256, 4) k_quantize_fitq_act128(
    const float* __restrict__ x, int ldx, int M, int K,
    FitqAct128* __restrict__ xq,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;
  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const float* src = x + static_cast<size_t>(r) * ldx + b * 128 + lane * 4;
    float v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
    fwht128_sign_reg(v0, v1, v2, v3, lane);

    if (x_rot_fp32) {
      float* dst_f = x_rot_fp32 + (static_cast<size_t>(r) * nb + b) * 128 + lane * 4;
      dst_f[0] = v0; dst_f[1] = v1; dst_f[2] = v2; dst_f[3] = v3;
      float fsum = v0 + v1 + v2 + v3;
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) fsum += __shfl_xor_sync(0xFFFFFFFFu, fsum, m);
      if (lane == 0 && x_sum_fp32) x_sum_fp32[static_cast<size_t>(r) * nb + b] = fsum;
    }

    if (x_rot_f16) {
      auto clamp_f16 = [](float v) { return isfinite(v) ? fminf(65504.0f, fmaxf(-65504.0f, v)) : 0.0f; };
      __half2* dst_h2 = reinterpret_cast<__half2*>(
          x_rot_f16 + (static_cast<size_t>(r) * nb + b) * 128 + lane * 4);
      dst_h2[0] = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
      dst_h2[1] = __floats2half2_rn(clamp_f16(v2), clamp_f16(v3));
    }

    if (xq) {
      float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
      const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
      const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
      const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
      const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
      const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
      const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
      FitqAct128* dst = xq + static_cast<size_t>(r) * nb + b;
      dst->qs[lane] = pack_s8x4(q0, q1, q2, q3);
      int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
      for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
      if (lane == 0) {
        dst->scale = scale;
        dst->sum_a = static_cast<float>(lsum);
      }
    }
  }
}

// ---- SMEM helpers for FITQ-128 4-step decode (shared by Volta WMMA & Ampere IMMA) ----
__device__ __forceinline__ float smem_fitq_d(const uint32_t* sm_u32, bool odd) {
  const uint32_t w0 = sm_u32[0];
  return vx::quant::fitq::f16_to_f32(static_cast<uint16_t>(odd ? (w0 >> 16) : (w0 & 0xFFFFu)));
}

__device__ __forceinline__ uint32_t smem_fitq_w(const uint32_t* sm_u32, bool odd, int i) {
  return __byte_perm(sm_u32[i], sm_u32[i + 1], odd ? 0x7654u : 0x5432u);
}

__device__ __forceinline__ void smem_fitq_w2(
    const uint32_t* sm_u32, bool odd, int wi0, int wi1, uint32_t& c0, uint32_t& c1) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[wi0];
  const uint32_t a1 = sm_u32[wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[wi1];
  const uint32_t b1 = sm_u32[wi1 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
}

__device__ __forceinline__ void smem_fitq_w3(
    const uint32_t* sm_u32, bool odd, int wi0, int wi1, int wi2,
    uint32_t& c0, uint32_t& c1, uint32_t& c2) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[wi0];
  const uint32_t a1 = sm_u32[wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[wi1];
  const uint32_t b1 = sm_u32[wi1 + 1];
  const uint32_t d0 = (wi2 == wi1 + 1) ? b1 : sm_u32[wi2];
  const uint32_t d1 = sm_u32[wi2 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
  c2 = __byte_perm(d0, d1, sel);
}

template <int FTYPE>
__device__ __forceinline__ void decode_4steps_smem(const uint32_t* sm_u32, bool odd, int sub, uint32_t (&q)[4]) {
  using namespace vx::quant::fitq;
  if constexpr (FTYPE == kFITQ_T2) {
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == kFITQ_T2P5) {
    const int b_base = (sub == 0) ? 298 : (sub * 40 - 22);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 10) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 10) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 10 * st;
      uint32_t x;
      if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      else if (bit == 32) x = c1;
      else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      const uint32_t r1 = x * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == kFITQ_T3) {
    const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
    const int wi0 = b_base >> 5;
    const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
    uint32_t xs[4];
    if ((sub & 1) == 0) {
      xs[0] = __funnelshift_l(c1, c0, 12u);
      xs[1] = __funnelshift_l(c1, c0, 24u);
      xs[2] = __funnelshift_l(c2, c1, 4u);
      xs[3] = __funnelshift_l(c2, c1, 16u);
    } else {
      xs[0] = __funnelshift_l(c1, c0, 28u);
      xs[1] = __funnelshift_l(c2, c1, 8u);
      xs[2] = __funnelshift_l(c2, c1, 20u);
      xs[3] = c2;
    }
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == kFITQ_T3P5) {
    const int b_base = (sub == 0) ? 174 : (sub * 24 - 18);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 6) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 6) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    smem_fitq_w3(sm_u32, odd, wi0, wi1, wi2, c0, c1, c2);
    const uint32_t fw = smem_fitq_w(sm_u32, odd, 6 + sub);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 6 * st;
      uint32_t x;
      if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      else if (bit == 32) x = c1;
      else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      x >>= 8;
      const uint32_t A = x * k_fitq0(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else if constexpr (FTYPE == kFITQ_T4) {
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t fw = smem_fitq_w(sm_u32, odd, 8 + sub);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else {
    uint32_t w_prev, w_cur;
    smem_fitq_w2(sm_u32, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const int wf0 = 8 + 3 * (sub >> 1);
    uint32_t f0, f1;
    smem_fitq_w2(sm_u32, odd, wf0 + 0, wf0 + 1, f0, f1);
    uint32_t fv[4];
    if ((sub & 1) == 0) {
      fv[0] = f0 & 0x07070707u;
      fv[1] = (f0 >> 3) & 0x07070707u;
      fv[2] = f1 & 0x07070707u;
      fv[3] = (f1 >> 3) & 0x07070707u;
    } else {
      const uint32_t f2 = smem_fitq_w(sm_u32, odd, wf0 + 2);
      fv[0] = f2 & 0x07070707u;
      fv[1] = (f2 >> 3) & 0x07070707u;
      fv[2] = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
      fv[3] = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
    }
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      q[st] = (cv << 2) + 7u * fv[st];
    }
  }
}

template <int BB>
__host__ __device__ inline constexpr int fitq_w_stride_u32() {
  constexpr int kMaxN16 = (14 + BB + 15) >> 4;
  return ((kMaxN16 & 1) == 0) ? (kMaxN16 * 4 + 4) : (kMaxN16 * 4);
}

// Warp-cooperative coalesced load of `nbytes` (2-byte aligned, e.g. `rem * BB`) into `sm_u32` with zero global over-read.
// Unlocks 100% 32-lane coalesced HBM2/GDDR6 `LDG.E.NC.U32` bursts across 4 consecutive FITQ-128 blocks (`232-264 B/warp`).
__device__ __forceinline__ int stage_fitq_bytes_warp(const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + nbytes;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (lead && lane == 0) {
    sm_u32[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
  }
  for (int i = first_full + lane; i < nw_full; i += 32) {
    sm_u32[i] = __ldg(s4 + i);
  }
  if ((total & 2) != 0 && lane == 0) {
    sm_u32[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
  }
  return lead;
}

template <int BB>
__device__ __forceinline__ void stage_fitq_blk_async_16B(
    const uint8_t* src, int wi, uint32_t* dst, uint8_t* lead_out, bool valid_row) {
  if (!valid_row) {
    if (wi == 0) *lead_out = 0;
    if (wi < (fitq_w_stride_u32<BB>() >> 2)) {
      *reinterpret_cast<uint4*>(dst + wi * 4) = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 15u);
  const uint4* s16 = reinterpret_cast<const uint4*>(addr & ~uintptr_t(15));
  const int n16 = (lead + BB + 15) >> 4;
  if (wi == 0) *lead_out = static_cast<uint8_t>(lead);
  if (wi < n16) {
    vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(dst) + wi, s16 + wi);
  }
}

// ---- Tier 1a: Volta `sm_70` (Tesla V100) / Turing `sm_75` FP16 WMMA Tensor Core Direct FITQ-128 GEMM ----
// Tile geometry: `NWARPS * 32` Threads (`NWARPS = 2` -> 32 rows/CTA for 80-SM V100 wave saturation at M<=16;
// `NWARPS = 4` -> 64 rows/CTA) x `MTILE` tokens, double-buffered on BOTH `w` and `x_f16`!
template <int FTYPE, int MTILE, int NWARPS = 4>
struct alignas(16) WmmaDenseSmem {
  static constexpr int BB = vx::quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int W_STRIDE = fitq_w_stride_u32<BB>();
  uint32_t w[2][NWARPS][16][W_STRIDE];
  union {
    __half q_f16[NWARPS][16][40];  // 16 rows x (32 + 8 bank-conflict skew) FP16 weights per warp
    float c_out[NWARPS][16][16];   // 16 rows x 16 tokens FP32 epilogue buffer per warp
  };
  __half x_f16[2][MTILE][136];     // Double-buffered MTILE tokens x (128 + 8 skew) FP16 rotated activations
  uint8_t lead[2][NWARPS][16];
};

template <int FTYPE, int MTILE, int NWARPS = 4>
__global__ void __launch_bounds__(NWARPS * 32, (MTILE <= 16) ? 4 : 2) k_fitq_wmma_gemm_sm70(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const __half* __restrict__ x_rot_f16, int M,
    float* __restrict__ y, int ldy, bool accumulate) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kThreads = NWARPS * 32;
  static constexpr int kCtaRows = NWARPS * 16;
  static constexpr int kMTiles16 = MTILE / 16;
  extern __shared__ __align__(16) uint8_t raw_wmma_smem[];
  auto& sm = *reinterpret_cast<WmmaDenseSmem<FTYPE, MTILE, NWARPS>*>(raw_wmma_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;      // 0..NWARPS-1
  const int lane = tid & 31;      // 0..31
  const int sub_r = lane >> 4;    // 0..1
  const int wi = lane & 15;       // 0..15
  const int dec_row = lane & 15;  // 0..15
  const int dec_hi = lane >> 4;   // 0..1

  const int row_cta = static_cast<int>(blockIdx.x) * kCtaRows;
  const int row_base = row_cta + warp * 16;
  const int m_cta = static_cast<int>(blockIdx.y) * MTILE;
  const int nb = K >> 7;

  auto stage_w = [&](int blk, int buf) {
#pragma unroll
    for (int pr = 0; pr < 8; ++pr) {
      const int r_loc = pr * 2 + sub_r;
      const int g_row = row_base + r_loc;
      const uint8_t* src = weight + static_cast<size_t>(g_row) * rb + static_cast<size_t>(blk) * BB;
      stage_fitq_blk_async_16B<BB>(src, wi, sm.w[buf][warp][r_loc], &sm.lead[buf][warp][r_loc], g_row < N);
    }
  };

  auto stage_x = [&](int blk, int buf) {
    for (int idx = tid; idx < MTILE * 16; idx += kThreads) {
      const int r = idx >> 4;
      const int u = idx & 15;
      const int tok = m_cta + r;
      uint4* dst = reinterpret_cast<uint4*>(&sm.x_f16[buf][r][u * 8]);
      if (tok < M) {
        const uint4* src = reinterpret_cast<const uint4*>(
            x_rot_f16 + (static_cast<size_t>(tok) * nb + blk) * 128 + u * 8);
        vx::gpu::cp_async_cg_16B(dst, src);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  stage_w(0, 0);
  stage_x(0, 0);
  vx::gpu::cp_async_commit();
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc_frag[kMTiles16];
#pragma unroll
  for (int mt = 0; mt < kMTiles16; ++mt) {
    nvcuda::wmma::fill_fragment(acc_frag[mt], 0.0f);
  }

  for (int b = 0; b < nb; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    if (b + 1 < nb) {
      stage_w(b + 1, nxt);
      stage_x(b + 1, nxt);
      vx::gpu::cp_async_commit();
    }

    if (row_base < N) {
      const bool valid_dec_row = (row_base + dec_row) < N;
      const uint8_t ld_dec = sm.lead[cur][warp][dec_row];
      const uint32_t* w_dec = sm.w[cur][warp][dec_row] + (ld_dec >> 2);
      const bool odd_dec = (ld_dec & 2u) != 0;
      const float d16 = valid_dec_row ? (smem_fitq_d(w_dec, odd_dec) * 16.0f) : 0.0f;
      const float bias16 = -Tr::kCentre * d16;

#pragma unroll
      for (int s32 = 0; s32 < 4; ++s32) {
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd_dec, 2 * s32 + dec_hi, q);
        __half2* q_dst = reinterpret_cast<__half2*>(&sm.q_f16[warp][dec_row][dec_hi * 16]);
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const uint32_t qw = q[st];
          const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
          const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
          const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
          const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
          q_dst[2 * st + 0] = __floats2half2_rn(f0, f1);
          q_dst[2 * st + 1] = __floats2half2_rn(f2, f3);
        }
        __syncwarp();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a_frag;
          nvcuda::wmma::load_matrix_sync(a_frag, &sm.q_f16[warp][0][ks * 16], 40);
#pragma unroll
          for (int mt = 0; mt < kMTiles16; ++mt) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::load_matrix_sync(b_frag, &sm.x_f16[cur][mt * 16][s32 * 32 + ks * 16], 136);
            nvcuda::wmma::mma_sync(acc_frag[mt], a_frag, b_frag, acc_frag[mt]);
          }
        }
        __syncwarp();
      }
    }

    if (b + 1 < nb) {
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  __syncthreads();
  if (row_base < N) {
#pragma unroll
    for (int mt = 0; mt < kMTiles16; ++mt) {
      nvcuda::wmma::store_matrix_sync(&sm.c_out[warp][0][0], acc_frag[mt], 16, nvcuda::wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int idx = step * 32 + lane;
        const int tok_loc = idx >> 4;
        const int r_loc = idx & 15;
        const int g_tok = m_cta + mt * 16 + tok_loc;
        const int g_row = row_base + r_loc;
        if (g_tok < M && g_row < N) {
          const float val = sm.c_out[warp][r_loc][tok_loc] * 0.0625f;
          float* dst = y + static_cast<size_t>(g_tok) * ldy + g_row;
          *dst = accumulate ? (*dst + val) : val;
        }
      }
      __syncwarp();
    }
  }
#else
  (void)weight; (void)rb; (void)N; (void)K; (void)x_rot_f16; (void)M; (void)y; (void)ldy; (void)accumulate;
#endif
}

// ---- Tier 1a-Decode: Volta `sm_70` 4-Block Coalesced Split-K=16 `HMMA.884` Tensor Core Kernel for M = 2..16 (`DFlash-2 B=16`) ----
// `512` threads (`16` warps/CTA, `2` CTAs = `32` warps/SM on V100 `96 KiB` SMEM, `<= 64` regs/thread, `STACK:0`):
// All 16 warps simultaneously issue 4-block (`232-264 B`) coalesced HBM2 bursts (`1` row per warp, zero serial row loop!),
// unpack `16 x 512` FP16 weights via `decode_4steps_smem`, and execute Split-K=16 Volta `HMMA.884` (`2` `16x16x16` tiles/warp).
template <int FTYPE>
struct alignas(16) Wmma4BlkM16Smem {
  static constexpr int BB = vx::quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int kSmWordsPerWarp = BB + 3;
  static constexpr int kPadK = 520;  // 512 + 8 `__half` (16B aligned, bank-conflict skew)
  uint32_t raw_w[16][kSmWordsPerWarp];
  union {
    struct {
      __half w_f16[16][kPadK];  // 16,640 B
      __half x_f16[16][kPadK];  // 16,640 B
    };
    float c_part[16][256];      // 16,384 B
  };
};

template <int FTYPE>
__global__ void __launch_bounds__(512, 2) k_fitq_wmma_4blk_m16_sm70(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const __half* __restrict__ x_rot_f16, int M,
    float* __restrict__ y, int ldy, bool accumulate) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kPadK = Wmma4BlkM16Smem<FTYPE>::kPadK;
  extern __shared__ __align__(16) uint8_t raw_m16_smem[];
  auto& sm = *reinterpret_cast<Wmma4BlkM16Smem<FTYPE>*>(raw_m16_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..15 (1 weight row per warp!)
  const int lane = tid & 31;  // 0..31
  const int bi = lane >> 3;   // 0..3
  const int sub = lane & 7;   // 0..7
  const int row_cta = static_cast<int>(blockIdx.x) * 16;
  const int g_row_warp = row_cta + warp;
  const int nb = K >> 7;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);

    // 1) All 16 warps simultaneously stage & 4-step decode their own weight row (`16 rows x 512 weights` in 1 HBM2 burst!).
    uint4* w_dst = reinterpret_cast<uint4*>(&sm.w_f16[warp][bi * 128 + sub * 16]);
    if (g_row_warp < N) {
      const uint8_t* src = weight + static_cast<size_t>(g_row_warp) * rb + static_cast<size_t>(b0) * BB;
      const int lead = stage_fitq_bytes_warp(src, rem * BB, lane, sm.raw_w[warp]);
      __syncwarp();
      if (bi < rem) {
        const int boff = lead + bi * BB;
        const uint32_t* w_dec = sm.raw_w[warp] + (boff >> 2);
        const bool odd = (boff & 2) != 0;
        const float d16 = smem_fitq_d(w_dec, odd) * 16.0f;
        const float bias16 = -Tr::kCentre * d16;
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);
        union {
          uint4 u4[2];
          __half2 h2[8];
        } out_vec;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const uint32_t qw = q[st];
          const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
          const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
          const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
          const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
          out_vec.h2[st * 2 + 0] = __floats2half2_rn(f0, f1);
          out_vec.h2[st * 2 + 1] = __floats2half2_rn(f2, f3);
        }
        w_dst[0] = out_vec.u4[0];
        w_dst[1] = out_vec.u4[1];
      } else {
        w_dst[0] = make_uint4(0u, 0u, 0u, 0u);
        w_dst[1] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      w_dst[0] = make_uint4(0u, 0u, 0u, 0u);
      w_dst[1] = make_uint4(0u, 0u, 0u, 0u);
    }

    // 2) Stage up to 16 token rows x 512 `__half` rotated activations (`2` `uint4` loads per thread across 512 threads).
    const int valid_k_u4 = rem << 4;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int idx = s * 512 + tid;
      const int tok = idx >> 6;
      const int ku4 = idx & 63;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (tok < M && ku4 < valid_k_u4) {
        val = __ldg(reinterpret_cast<const uint4*>(
            x_rot_f16 + static_cast<size_t>(tok) * K + b0 * 128) + ku4);
      }
      *reinterpret_cast<uint4*>(&sm.x_f16[tok][ku4 << 3]) = val;
    }
    __syncthreads();

    // 3) Split-K=16 Volta HMMA.884: each warp accumulates 32 K-elements (`2` `16x16x16` Tensor Core tiles) for all 16 tokens!
    const int k_warp_base = warp * 32;
    if (k_warp_base < rem * 128) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k_off = k_warp_base + ks * 16;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
        wmma::load_matrix_sync(af, &sm.w_f16[0][k_off], kPadK);
        wmma::load_matrix_sync(bf, &sm.x_f16[0][k_off], kPadK);
        wmma::mma_sync(acc, af, bf, acc);
      }
    }
    __syncthreads();
  }

  wmma::store_matrix_sync(sm.c_part[warp], acc, 16, wmma::mem_row_major);
  __syncthreads();

  if (tid < 256) {
    const int r = tid & 15;
    const int tok = tid >> 4;
    const int g_row = row_cta + r;
    if (tok < M && g_row < N) {
      const int cell = r * 16 + tok;
      float s0 = (sm.c_part[0][cell] + sm.c_part[1][cell]) + (sm.c_part[2][cell] + sm.c_part[3][cell]);
      float s1 = (sm.c_part[4][cell] + sm.c_part[5][cell]) + (sm.c_part[6][cell] + sm.c_part[7][cell]);
      float s2 = (sm.c_part[8][cell] + sm.c_part[9][cell]) + (sm.c_part[10][cell] + sm.c_part[11][cell]);
      float s3 = (sm.c_part[12][cell] + sm.c_part[13][cell]) + (sm.c_part[14][cell] + sm.c_part[15][cell]);
      const float sum = ((s0 + s1) + (s2 + s3)) * 0.0625f;
      float* dst = y + static_cast<size_t>(tok) * ldy + g_row;
      *dst = accumulate ? (*dst + sum) : sum;
    }
  }
#else
  (void)weight; (void)rb; (void)N; (void)K; (void)x_rot_f16; (void)M; (void)y; (void)ldy; (void)accumulate;
#endif
}

// ---- Tier 1a-Prefill: Volta `sm_70` (Tesla V100) Single-Pass FITQ->FP16 Strip Unpack + Register-Pipelined 128x128x32 HMMA.884 GEMM ----
// Eliminates M/64x redundant 4-step Trellis bit-unpacking AND overlaps 400-cycle HBM2 latency via Volta `LDG.E.128 -> Reg -> SMEM`
// software pipelining (no `cp.async` required on sm_70!) across 8 warps (`2 CTAs = 16 warps/SM` on V100 96 KiB SMEM!).
template <int FTYPE>
__global__ void __launch_bounds__(256, 4) k_unpack_fitq_strip_f16(
    const uint8_t* __restrict__ weight, size_t rb, int n_rows, int K,
    __half* __restrict__ w_f16_out) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kSmWordsPerWarp = BB + 3;  // Odd stride >= (4*BB + 7)/4 -> bank-conflict-free & OOB-safe
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;   // 0..3 (which of the 4 FITQ-128 blocks in this 512-element group)
  const int sub = lane & 7;   // 0..7 (16 consecutive weights per lane via `decode_4steps_smem`)
  const int nb = K >> 7;
  const int nb4 = (nb + 3) >> 2;
  const int total_groups = n_rows * nb4;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_groups; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb4;
    const int b0 = (idx - r * nb4) << 2;
    const int rem = min(4, nb - b0);
    const uint8_t* src = weight + static_cast<size_t>(r) * rb + static_cast<size_t>(b0) * BB;
    const int lead = stage_fitq_bytes_warp(src, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    if (bi < rem) {
      const int boff = lead + bi * BB;
      const uint32_t* w_dec = sm_w[warp] + (boff >> 2);
      const bool odd = (boff & 2) != 0;
      const float d16 = smem_fitq_d(w_dec, odd) * 16.0f;
      const float bias16 = -Tr::kCentre * d16;
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);

      union {
        uint4 u4[2];
        __half2 h2[8];
      } out_vec;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t qw = q[st];
        const float f0 = __fmaf_rn(static_cast<float>(qw & 0xFFu), d16, bias16);
        const float f1 = __fmaf_rn(static_cast<float>((qw >> 8) & 0xFFu), d16, bias16);
        const float f2 = __fmaf_rn(static_cast<float>((qw >> 16) & 0xFFu), d16, bias16);
        const float f3 = __fmaf_rn(static_cast<float>((qw >> 24) & 0xFFu), d16, bias16);
        out_vec.h2[st * 2 + 0] = __floats2half2_rn(f0, f1);
        out_vec.h2[st * 2 + 1] = __floats2half2_rn(f2, f3);
      }
      uint4* dst = reinterpret_cast<uint4*>(
          w_f16_out + static_cast<size_t>(r) * K + (b0 + bi) * 128 + sub * 16);
      dst[0] = out_vec.u4[0];
      dst[1] = out_vec.u4[1];
    }
    __syncwarp();
  }
}

struct alignas(16) WmmaF16GemmSmem {
  static constexpr int kPadK = 40;  // 32 + 8 `__half` (16B aligned, 4-bank skew)
  union {
    struct {
      __half w[2][128][kPadK];  // 20,480 B
      __half x[2][128][kPadK];  // 20,480 B
    };
    float c_out[8][16][16];     //  8,192 B
  };
};                              // Total = 40,960 B (40.0 KiB -> 2 CTAs = 16 warps/SM on V100 96 KiB SMEM!)

static __global__ void __launch_bounds__(256, 2) k_wmma_gemm_f16_sm70(
    const __half* __restrict__ w_f16, int n_rows, int K,
    const __half* __restrict__ x_rot_f16, int M,
    float* __restrict__ y, int ldy, bool accumulate) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  extern __shared__ __align__(16) uint8_t raw_wf16_smem[];
  auto& sm = *reinterpret_cast<WmmaF16GemmSmem*>(raw_wf16_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31
  const int warp_n = warp >> 1;  // 0..3 -> 32 weight rows per warp
  const int warp_m = warp & 1;   // 0..1 -> 64 tokens per warp

  const int n_cta = static_cast<int>(blockIdx.x) * 128;
  const int m_cta = static_cast<int>(blockIdx.y) * 128;

  const int idx0 = tid;
  const int idx1 = tid + 256;
  const int r0_l = idx0 >> 2, c0_l = (idx0 & 3) * 8;
  const int r1_l = idx1 >> 2, c1_l = (idx1 & 3) * 8;

  auto ldg_wx_to_regs = [&](int k_off, uint4 (&rw)[2], uint4 (&rx)[2]) {
    const int gw0 = n_cta + r0_l, gw1 = n_cta + r1_l;
    const int gx0 = m_cta + r0_l, gx1 = m_cta + r1_l;
    rw[0] = (gw0 < n_rows) ? __ldg(reinterpret_cast<const uint4*>(w_f16 + static_cast<size_t>(gw0) * K + k_off + c0_l))
                           : make_uint4(0u, 0u, 0u, 0u);
    rw[1] = (gw1 < n_rows) ? __ldg(reinterpret_cast<const uint4*>(w_f16 + static_cast<size_t>(gw1) * K + k_off + c1_l))
                           : make_uint4(0u, 0u, 0u, 0u);
    rx[0] = (gx0 < M) ? __ldg(reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(gx0) * K + k_off + c0_l))
                      : make_uint4(0u, 0u, 0u, 0u);
    rx[1] = (gx1 < M) ? __ldg(reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(gx1) * K + k_off + c1_l))
                      : make_uint4(0u, 0u, 0u, 0u);
  };

  auto sts_wx_from_regs = [&](int buf, const uint4 (&rw)[2], const uint4 (&rx)[2]) {
    *reinterpret_cast<uint4*>(&sm.w[buf][r0_l][c0_l]) = rw[0];
    *reinterpret_cast<uint4*>(&sm.w[buf][r1_l][c1_l]) = rw[1];
    *reinterpret_cast<uint4*>(&sm.x[buf][r0_l][c0_l]) = rx[0];
    *reinterpret_cast<uint4*>(&sm.x[buf][r1_l][c1_l]) = rx[1];
  };

  uint4 reg_w[2], reg_x[2];
  ldg_wx_to_regs(0, reg_w, reg_x);
  sts_wx_from_regs(0, reg_w, reg_x);
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      wmma::fill_fragment(acc[rn][rm], 0.0f);
    }
  }

  for (int k_off = 0; k_off < K; k_off += 32) {
    const int cur = (k_off >> 5) & 1;
    const int nxt = cur ^ 1;
    uint4 nxt_w[2], nxt_x[2];
    if (k_off + 32 < K) {
      // Issue next tile's 128-bit HBM2 loads into registers BEFORE Tensor Core `mma_sync`!
      ldg_wx_to_regs(k_off + 32, nxt_w, nxt_x);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[4];
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
        wmma::load_matrix_sync(af[rn], &sm.w[cur][warp_n * 32 + rn * 16][ks * 16], WmmaF16GemmSmem::kPadK);
      }
#pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        wmma::load_matrix_sync(bf[rm], &sm.x[cur][warp_m * 64 + rm * 16][ks * 16], WmmaF16GemmSmem::kPadK);
      }
#pragma unroll
      for (int rn = 0; rn < 2; ++rn) {
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
          wmma::mma_sync(acc[rn][rm], af[rn], bf[rm], acc[rn][rm]);
        }
      }
    }

    if (k_off + 32 < K) {
      sts_wx_from_regs(nxt, nxt_w, nxt_x);
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll
  for (int rn = 0; rn < 2; ++rn) {
    const int row_tile = n_cta + warp_n * 32 + rn * 16;
    if (row_tile >= n_rows) continue;
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      const int tok_tile = m_cta + warp_m * 64 + rm * 16;
      if (tok_tile >= M) continue;
      wmma::store_matrix_sync(&sm.c_out[warp][0][0], acc[rn][rm], 16, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int idx = step * 32 + lane;
        const int tok_loc = idx >> 4;
        const int r_loc = idx & 15;
        const int g_tok = tok_tile + tok_loc;
        const int g_row = row_tile + r_loc;
        if (g_tok < M && g_row < n_rows) {
          const float val = sm.c_out[warp][r_loc][tok_loc] * 0.0625f;
          float* dst = y + static_cast<size_t>(g_tok) * ldy + g_row;
          *dst = accumulate ? (*dst + val) : val;
        }
      }
      __syncwarp();
    }
  }
#else
  (void)w_f16; (void)n_rows; (void)K; (void)x_rot_f16; (void)M; (void)y; (void)ldy; (void)accumulate;
#endif
}

// ---- Tier 1b: Ampere sm_86 / sm_80 INT8 IMMA Tensor Core Direct FITQ-128 GEMM (`mma.m16n8k32.u8.s8`) ----
template <int FTYPE, int MTILE>
struct alignas(16) ImmaDenseSmem {
  static constexpr int BB = vx::quant::fitq::Traits<FTYPE>::kBlockBytes;
  static constexpr int W_STRIDE = fitq_w_stride_u32<BB>();
  uint32_t w[2][4][16][W_STRIDE];
  uint32_t q[4][128];
  int32_t x_qs[2][MTILE][32];
  float x_sc[2][MTILE];
  float x_sum[2][MTILE];
  uint8_t lead[2][4][16];
};

template <int FTYPE, int MTILE>
__global__ void __launch_bounds__(128, (MTILE <= 64) ? 2 : 1) k_fitq_imma_gemm_sm86(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    float* __restrict__ y, int ldy, bool accumulate) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kMTiles8 = MTILE / 8;
  extern __shared__ __align__(16) uint8_t raw_smem[];
  auto& sm = *reinterpret_cast<ImmaDenseSmem<FTYPE, MTILE>*>(raw_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;        // 0..3
  const int lane = tid & 31;        // 0..31
  const int g_id = lane >> 2;       // 0..7
  const int t_id = lane & 3;        // 0..3
  const int sub_r = lane >> 4;      // 0..1
  const int wi = lane & 15;         // 0..15
  const int dec_row = lane & 15;    // 0..15
  const int dec_hi = lane >> 4;     // 0..1

  const int row_cta = static_cast<int>(blockIdx.x) * 64;
  const int row_base = row_cta + warp * 16;
  const int m_cta = static_cast<int>(blockIdx.y) * MTILE;
  const int nb = K >> 7;

  auto stage_w = [&](int blk, int buf) {
#pragma unroll
    for (int pr = 0; pr < 8; ++pr) {
      const int r_loc = pr * 2 + sub_r;
      const int g_row = row_base + r_loc;
      const uint8_t* src = weight + static_cast<size_t>(g_row) * rb + static_cast<size_t>(blk) * BB;
      stage_fitq_blk_async_16B<BB>(src, wi, sm.w[buf][warp][r_loc], &sm.lead[buf][warp][r_loc], g_row < N);
    }
  };

  auto stage_x = [&](int blk, int buf) {
    for (int idx = tid; idx < MTILE * 8; idx += 128) {
      const int r = idx >> 3;
      const int l8 = idx & 7;
      const int sw_l8 = l8 ^ (r & 7);
      const int tok = m_cta + r;
      if (tok < M) {
        const FitqAct128* ax = xq + static_cast<size_t>(tok) * nb + blk;
        vx::gpu::cp_async_cg_16B(reinterpret_cast<uint4*>(sm.x_qs[buf][r]) + sw_l8,
                                 reinterpret_cast<const uint4*>(ax->qs) + l8);
        if (l8 == 0) {
          const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
          sm.x_sc[buf][r] = ss.x;
          sm.x_sum[buf][r] = ss.y;
        }
      } else {
        reinterpret_cast<uint4*>(sm.x_qs[buf][r])[sw_l8] = make_uint4(0u, 0u, 0u, 0u);
        if (l8 == 0) {
          sm.x_sc[buf][r] = 0.0f;
          sm.x_sum[buf][r] = 0.0f;
        }
      }
    }
  };

  stage_w(0, 0);
  stage_x(0, 0);
  vx::gpu::cp_async_commit();
  vx::gpu::cp_async_wait<0>();
  __syncthreads();

  float acc[kMTiles8][4];
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
  }

  for (int b = 0; b < nb; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    if (b + 1 < nb) {
      stage_w(b + 1, nxt);
      stage_x(b + 1, nxt);
      vx::gpu::cp_async_commit();
    }

    if (row_base < N) {
      const uint8_t ld_dec = sm.lead[cur][warp][dec_row];
      const uint32_t* w_dec = sm.w[cur][warp][dec_row] + (ld_dec >> 2);
      const bool odd_dec = (ld_dec & 2u) != 0;
      int32_t id[kMTiles8][4];
#pragma unroll
      for (int mt = 0; mt < kMTiles8; ++mt) {
        id[mt][0] = 0; id[mt][1] = 0; id[mt][2] = 0; id[mt][3] = 0;
      }

#pragma unroll
      for (int s32 = 0; s32 < 4; ++s32) {
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd_dec, 2 * s32 + dec_hi, q);
        reinterpret_cast<uint4*>(sm.q[warp])[lane] = make_uint4(q[0], q[1], q[2], q[3]);
        __syncwarp();
        const uint32_t a0 = sm.q[warp][lane];
        const uint32_t a1 = sm.q[warp][32 + lane];
        const uint32_t a2 = sm.q[warp][64 + lane];
        const uint32_t a3 = sm.q[warp][96 + lane];
        __syncwarp();
        const int k0 = 8 * s32 + t_id;
        const int k1 = k0 + 4;
        const int sw_k = (g_id & 7) << 2;
        const int k0_sw = k0 ^ sw_k;
        const int k1_sw = k1 ^ sw_k;
#pragma unroll
        for (int mt = 0; mt < kMTiles8; ++mt) {
          const int col_g = 8 * mt + g_id;
          const int32_t b0 = sm.x_qs[cur][col_g][k0_sw];
          const int32_t b1 = sm.x_qs[cur][col_g][k1_sw];
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[mt][0], id[mt][1], id[mt][2], id[mt][3], a0, a1, a2, a3, b0, b1);
        }
      }

      const uint8_t ld_lo = sm.lead[cur][warp][g_id];
      const uint8_t ld_hi = sm.lead[cur][warp][g_id + 8];
      const float sc_lo = smem_fitq_d(sm.w[cur][warp][g_id] + (ld_lo >> 2), (ld_lo & 2u) != 0);
      const float sc_hi = smem_fitq_d(sm.w[cur][warp][g_id + 8] + (ld_hi >> 2), (ld_hi & 2u) != 0);
#pragma unroll
      for (int mt = 0; mt < kMTiles8; ++mt) {
        const int c0 = 8 * mt + 2 * t_id;
        const int c1 = c0 + 1;
        const float as0 = sm.x_sc[cur][c0];
        const float am0 = sm.x_sum[cur][c0];
        const float as1 = sm.x_sc[cur][c1];
        const float am1 = sm.x_sum[cur][c1];
        acc[mt][0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id[mt][0])) * (sc_lo * as0);
        acc[mt][1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id[mt][1])) * (sc_lo * as1);
        acc[mt][2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id[mt][2])) * (sc_hi * as0);
        acc[mt][3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id[mt][3])) * (sc_hi * as1);
      }
    }

    if (b + 1 < nb) {
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  const int out_r0 = row_base + g_id;
  const int out_r1 = row_base + g_id + 8;
#pragma unroll
  for (int mt = 0; mt < kMTiles8; ++mt) {
    const int tok0 = m_cta + 8 * mt + 2 * t_id;
    const int tok1 = tok0 + 1;
    if (tok0 < M) {
      if (out_r0 < N) {
        float* p = y + static_cast<size_t>(tok0) * ldy + out_r0;
        *p = accumulate ? (*p + acc[mt][0]) : acc[mt][0];
      }
      if (out_r1 < N) {
        float* p = y + static_cast<size_t>(tok0) * ldy + out_r1;
        *p = accumulate ? (*p + acc[mt][2]) : acc[mt][2];
      }
    }
    if (tok1 < M) {
      if (out_r0 < N) {
        float* p = y + static_cast<size_t>(tok1) * ldy + out_r0;
        *p = accumulate ? (*p + acc[mt][1]) : acc[mt][1];
      }
      if (out_r1 < N) {
        float* p = y + static_cast<size_t>(tok1) * ldy + out_r1;
        *p = accumulate ? (*p + acc[mt][3]) : acc[mt][3];
      }
    }
  }
}

// ---- Tier 2: High-Bandwidth 4-Block Multi-Row M=1..16 `dp4a.u32.s32` FITQ-128 GEMV (`sm_61`+ / Volta `sm_70` 800+ GB/s HBM2 / Ampere `sm_86`) ----
// Stages 4 consecutive FITQ-128 weight blocks (`512` weights = `232-264 B`) per warp in one 32-lane coalesced HBM2 burst,
// decodes `16` weights per lane via `decode_4steps_smem<FTYPE>` ONCE, and computes `M` rows via 128-bit `int4` SMEM activation
// reads + `4 x dp4a.u32.s32` with exact batch-invariant reduction across `MAX_M = 1, 4, 8, 16`.
template <int FTYPE, int MAX_M>
__global__ void __launch_bounds__(256, (MAX_M == 1) ? 4 : 3) k_fitq_dp4a_gemv_sm86(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const FitqAct128* __restrict__ xq, int M,
    float* __restrict__ y, int ldy, bool accumulate) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  static constexpr int BB = Tr::kBlockBytes;
  static constexpr int kSmWordsPerWarp = BB + 3;

  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];
  __shared__ FitqAct128 sm_x[(MAX_M > 1) ? MAX_M : 1][4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;   // 0..3
  const int sub = lane & 7;   // 0..7
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = (row < N);

  const int nb = K >> 7;
  const uint8_t* w_row = valid ? (weight + static_cast<size_t>(row) * rb) : weight;

  if constexpr (MAX_M == 1) {
    // Barrier-free independent-warp fast path for M = 1 (0 `__syncthreads()`, 32 warps/SM, L1 `__ldg` activation reads!).
    if (!valid) return;
    float acc0 = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
      const int rem = min(4, nb - b0);
      const int lead = stage_fitq_bytes_warp(w_row + static_cast<size_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
      __syncwarp();

      int32_t isum = 0;
      float d_val = 0.0f;
      if (bi < rem) {
        const int boff = lead + bi * BB;
        const uint32_t* w_dec = sm_w[warp] + (boff >> 2);
        const bool odd = (boff & 2) != 0;
        d_val = smem_fitq_d(w_dec, odd);
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);
        const FitqAct128* ax = xq + (b0 + bi);
        const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
        isum = dp4a_u8s8(q[0], xq4.x, isum);
        isum = dp4a_u8s8(q[1], xq4.y, isum);
        isum = dp4a_u8s8(q[2], xq4.z, isum);
        isum = dp4a_u8s8(q[3], xq4.w, isum);
      }
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
      float v = 0.0f;
      if (bi < rem && sub == 0) {
        const float2 ss = __ldg(reinterpret_cast<const float2*>(&xq[b0 + bi].scale));
        v = __fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(isum)) * (d_val * ss.x);
      }
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc0 += v;
      __syncwarp();
    }
    if (lane == 0) {
      float* dst = y + row;
      *dst = accumulate ? (*dst + acc0) : acc0;
    }
  } else {
    float acc[MAX_M];
#pragma unroll
    for (int t = 0; t < MAX_M; ++t) acc[t] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
      const int rem = min(4, nb - b0);
      const int n_u4 = M * rem * 9;  // sizeof(FitqAct128) == 144 == 9 * sizeof(uint4)
      if (rem == 4) {
        for (int idx = tid; idx < n_u4; idx += 256) {
          const int s_idx = idx / 9;
          const int u4_off = idx - s_idx * 9;
          const int t = s_idx >> 2;
          const int bj = s_idx & 3;
          reinterpret_cast<uint4*>(&sm_x[t][bj])[u4_off] =
              __ldg(reinterpret_cast<const uint4*>(xq + static_cast<size_t>(t) * nb + b0 + bj) + u4_off);
        }
      } else {
        for (int idx = tid; idx < n_u4; idx += 256) {
          const int s_idx = idx / 9;
          const int u4_off = idx - s_idx * 9;
          const int t = s_idx / rem;
          const int bj = s_idx - t * rem;
          reinterpret_cast<uint4*>(&sm_x[t][bj])[u4_off] =
              __ldg(reinterpret_cast<const uint4*>(xq + static_cast<size_t>(t) * nb + b0 + bj) + u4_off);
        }
      }
      __syncthreads();

      if (valid) {
        const int lead = stage_fitq_bytes_warp(w_row + static_cast<size_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
        __syncwarp();

        float d_val = 0.0f;
        uint32_t q[4] = {0u, 0u, 0u, 0u};
        if (bi < rem) {
          const int boff = lead + bi * BB;
          const uint32_t* w_dec = sm_w[warp] + (boff >> 2);
          const bool odd = (boff & 2) != 0;
          d_val = smem_fitq_d(w_dec, odd);
          decode_4steps_smem<FTYPE>(w_dec, odd, sub, q);
        }

#pragma unroll
        for (int t = 0; t < MAX_M; ++t) {
          if (t < M) {
            int32_t isum = 0;
            if (bi < rem) {
              const int4 xq4 = reinterpret_cast<const int4*>(sm_x[t][bi].qs)[sub];
              isum = dp4a_u8s8(q[0], xq4.x, isum);
              isum = dp4a_u8s8(q[1], xq4.y, isum);
              isum = dp4a_u8s8(q[2], xq4.z, isum);
              isum = dp4a_u8s8(q[3], xq4.w, isum);
            }
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            float v = 0.0f;
            if (bi < rem && sub == 0) {
              v = __fmaf_rn(-Tr::kCentre, sm_x[t][bi].sum_a, static_cast<float>(isum)) * (d_val * sm_x[t][bi].scale);
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            acc[t] += v;
          }
        }
      }
      __syncthreads();
    }

    if (valid && lane == 0) {
#pragma unroll
      for (int t = 0; t < MAX_M; ++t) {
        if (t < M) {
          float* dst = y + static_cast<size_t>(t) * ldy + row;
          *dst = accumulate ? (*dst + acc[t]) : acc[t];
        }
      }
    }
  }
}

// ---- Tier 3: Exact FP32 Rotated FITQ-128 GEMV (Zero activation quantization error) ----
template <int FTYPE>
__global__ void __launch_bounds__(256, 4) k_fitq_exact_fp32_gemv(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const float* __restrict__ x_rot, const float* __restrict__ x_sum, int M,
    float* __restrict__ y, int ldy, bool accumulate) {
  using Tr = vx::quant::fitq::Traits<FTYPE>;
  (void)x_sum;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;

  const int nb = K >> 7;
  const uint8_t* w_row = weight + static_cast<size_t>(row) * rb;

  for (int m0 = 0; m0 < M; m0 += 4) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
      const uint8_t* blk = w_row + static_cast<size_t>(b) * Tr::kBlockBytes;
      const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
      uint32_t w[Tr::kW128];
#pragma unroll
      for (int i = 0; i < Tr::kW128; ++i) w[i] = vx::quant::fitq::rd_u32_le(blk + 2 + 4 * i);
      const uint32_t q = Tr::decode_step(w, lane);
      const float q0 = static_cast<float>(q & 0xFFu) - Tr::kCentre;
      const float q1 = static_cast<float>((q >> 8) & 0xFFu) - Tr::kCentre;
      const float q2 = static_cast<float>((q >> 16) & 0xFFu) - Tr::kCentre;
      const float q3 = static_cast<float>((q >> 24) & 0xFFu) - Tr::kCentre;

#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (m0 + r < M) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(x_rot + (static_cast<size_t>(m0 + r) * nb + b) * 128) + lane);
          float p = q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
#pragma unroll
          for (int mask = 16; mask > 0; mask >>= 1) p += __shfl_xor_sync(0xFFFFFFFFu, p, mask);
          if (lane == 0) acc[r] += d * p;
        }
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (m0 + r < M) {
          float* dst = y + static_cast<size_t>(m0 + r) * ldy + row;
          *dst = accumulate ? (*dst + acc[r]) : acc[r];
        }
      }
    }
  }
}

// ---- Generic Non-FITQ GPU GEMV (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`; zero `<cuda_bf16.h>` dependency) ----
static __global__ void __launch_bounds__(256, 4) k_generic_dense_gemv(
    uint32_t type, const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const float* __restrict__ x, int ldx, int M,
    float* __restrict__ y, int ldy, bool accumulate) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;
  const uint8_t* w_row = weight + static_cast<size_t>(row) * rb;

  for (int m = 0; m < M; ++m) {
    const float* xm = x + static_cast<size_t>(m) * ldx;
    float acc = 0.0f;
    if (type == static_cast<uint32_t>(vx::GgmlType::F32)) {
      const float* wf = reinterpret_cast<const float*>(w_row);
      for (int k = lane; k < K; k += 32) acc += wf[k] * xm[k];
    } else if (type == static_cast<uint32_t>(vx::GgmlType::F16)) {
      const __half* wh = reinterpret_cast<const __half*>(w_row);
      for (int k = lane; k < K; k += 32) acc += __half2float(wh[k]) * xm[k];
    } else if (type == static_cast<uint32_t>(vx::GgmlType::BF16)) {
      const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_row);
      for (int k = lane; k < K; k += 32) {
        const float wf = __uint_as_float(static_cast<uint32_t>(wb[k]) << 16);
        acc += wf * xm[k];
      }
    } else if (type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
      const int nb = K >> 5;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 34;
        const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
        const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
        acc += (static_cast<float>(q) * d) * xm[b * 32 + lane];
      }
    } else if (type == static_cast<uint32_t>(vx::GgmlType::Q4_0)) {
      const int nb = K >> 5;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 18;
        const float d = vx::quant::fitq::f16_to_f32(vx::quant::fitq::rd_u16_le(blk));
        const uint8_t byte = blk[2 + (lane & 15)];
        const int q = ((lane < 16) ? (byte & 0x0Fu) : (byte >> 4)) - 8;
        acc += (static_cast<float>(q) * d) * xm[b * 32 + lane];
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) {
      float* dst = y + static_cast<size_t>(m) * ldy + row;
      *dst = accumulate ? (*dst + acc) : acc;
    }
  }
}

// ---- Host Architecture Query & Launch Wrappers ----
inline int current_device_cc_major() {
  static int cached[16] = {};
  int dev = 0;
  (void)cudaGetDevice(&dev);
  if (dev >= 0 && dev < 16) {
    if (cached[dev] == 0) {
      int maj = 7;
      if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
      cached[dev] = maj;
    }
    return cached[dev];
  }
  int maj = 7;
  (void)cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  return maj;
}

inline bool device_prefers_wmma_fp16() {
  return current_device_cc_major() == 7;  // Volta sm_70 (Tesla V100) & Turing sm_75 (Tesla T4)
}

inline void launch_quantize_fitq_act(cudaStream_t stream, const float* d_x, int ldx, int M, int K,
                                     FitqAct128* d_xq,
                                     float* d_x_rot = nullptr,
                                     float* d_x_sum = nullptr,
                                     __half* d_x_rot_f16 = nullptr) {
  const int total_blks = M * (K / 128);
  const int grid = std::min(1024, (total_blks + 7) / 8);
  if (grid > 0) {
    k_quantize_fitq_act128<<<grid, 256, 0, stream>>>(d_x, ldx, M, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16);
  }
}

template <int FTYPE>
inline void launch_fitq_wmma_4blk_m16_sm70_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                                 const __half* d_x_rot_f16, int M, float* d_y, int ldy, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(Wmma4BlkM16Smem<FTYPE>);
  static bool attr_set = false;
  if (!attr_set) {
    (void)cudaFuncSetAttribute(k_fitq_wmma_4blk_m16_sm70<FTYPE>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_fitq_wmma_4blk_m16_sm70<FTYPE>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    attr_set = true;
  }
  const unsigned grid = static_cast<unsigned>((N + 15) / 16);
  k_fitq_wmma_4blk_m16_sm70<FTYPE><<<grid, 512, smem_bytes, stream>>>(
      d_w, rb, N, K, d_x_rot_f16, M, d_y, ldy, accumulate);
}

template <int FTYPE, int MTILE, int NWARPS = 4>
inline void launch_fitq_wmma_sm70_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                        const __half* d_x_rot_f16, int M, float* d_y, int ldy, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(WmmaDenseSmem<FTYPE, MTILE, NWARPS>);
  static bool attr_set = false;
  if (!attr_set) {
    (void)cudaFuncSetAttribute(k_fitq_wmma_gemm_sm70<FTYPE, MTILE, NWARPS>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_fitq_wmma_gemm_sm70<FTYPE, MTILE, NWARPS>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    attr_set = true;
  }
  constexpr int kCtaRows = NWARPS * 16;
  const dim3 grid(static_cast<unsigned>((N + kCtaRows - 1) / kCtaRows),
                  static_cast<unsigned>((M + MTILE - 1) / MTILE));
  k_fitq_wmma_gemm_sm70<FTYPE, MTILE, NWARPS><<<grid, NWARPS * 32, smem_bytes, stream>>>(
      d_w, rb, N, K, d_x_rot_f16, M, d_y, ldy, accumulate);
}

template <int FTYPE>
inline void launch_fitq_wmma_prefill_sm70_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                                const __half* d_x_rot_f16, int M, float* d_y, int ldy, bool accumulate,
                                                void* d_scratch, size_t scratch_bytes) {
  constexpr size_t smem_bytes = sizeof(WmmaF16GemmSmem);
  static bool attr_set = false;
  if (!attr_set) {
    (void)cudaFuncSetAttribute(k_wmma_gemm_f16_sm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 48 * 1024) {
      (void)cudaFuncSetAttribute(k_wmma_gemm_f16_sm70, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_bytes));
    }
    attr_set = true;
  }
  const int max_rows = static_cast<int>(scratch_bytes / (static_cast<size_t>(K) * sizeof(__half))) & ~127;
  __half* d_w_f16 = static_cast<__half*>(d_scratch);
  const int nb = K >> 7;
  const int nb4 = (nb + 3) >> 2;
  for (int r0 = 0; r0 < N; r0 += max_rows) {
    const int n_strip = std::min(max_rows, N - r0);
    const int total_groups = n_strip * nb4;
    const int up_grid = std::min(2048, (total_groups + 7) / 8);
    k_unpack_fitq_strip_f16<FTYPE><<<up_grid, 256, 0, stream>>>(
        d_w + static_cast<size_t>(r0) * rb, rb, n_strip, K, d_w_f16);
    const float alpha = 0.0625f;
    const float beta = accumulate ? 1.0f : 0.0f;
    if (!dynamic_cublas().gemm_f16_tn_f32(stream, n_strip, M, K, alpha, d_w_f16, K, d_x_rot_f16, K, beta, d_y + r0, ldy)) {
      const dim3 grid(static_cast<unsigned>((n_strip + 127) / 128),
                      static_cast<unsigned>((M + 127) / 128));
      k_wmma_gemm_f16_sm70<<<grid, 256, smem_bytes, stream>>>(
          d_w_f16, n_strip, K, d_x_rot_f16, M, d_y + r0, ldy, accumulate);
    }
  }
}

template <int FTYPE, int MTILE>
inline void launch_fitq_imma_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                   const FitqAct128* d_xq, int M, float* d_y, int ldy, bool accumulate) {
  constexpr size_t smem_bytes = sizeof(ImmaDenseSmem<FTYPE, MTILE>);
  static bool attr_set = false;
  if (!attr_set && smem_bytes > 48 * 1024) {
    (void)cudaFuncSetAttribute(k_fitq_imma_gemm_sm86<FTYPE, MTILE>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(smem_bytes));
    attr_set = true;
  }
  const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + MTILE - 1) / MTILE));
  k_fitq_imma_gemm_sm86<FTYPE, MTILE><<<grid, 128, smem_bytes, stream>>>(d_w, rb, N, K, d_xq, M, d_y, ldy, accumulate);
}

template <int FTYPE>
inline void dispatch_fitq_linear_typed(cudaStream_t stream, const uint8_t* d_w, size_t rb, int N, int K,
                                       const FitqAct128* d_xq, const float* d_x_rot, const float* d_x_sum,
                                       const __half* d_x_rot_f16,
                                       int M, float* d_y, int ldy, bool accumulate,
                                       bool exact_fp32, bool allow_tc, bool force_wmma_fp16,
                                       void* d_w_unpack_scratch = nullptr, size_t unpack_scratch_bytes = 0) {
  if (N <= 0 || M <= 0) return;
  if (exact_fp32) {
    const int grid = (N + 7) / 8;
    k_fitq_exact_fp32_gemv<FTYPE><<<grid, 256, 0, stream>>>(d_w, rb, N, K, d_x_rot, d_x_sum, M, d_y, ldy, accumulate);
    return;
  }
  if (allow_tc && (N % 16 == 0)) {
    const int cc_maj = current_device_cc_major();
    // Volta sm_70 (`cc_maj == 7`):
    //  - `M >= 64`: 4-block coalesced strip unpack + cuBLAS 125 TFLOPS HMMA.884 Tensor Core GEMM
    //  - `M = 2..16` (`DFlash-2 B=16` drafting & tree verify): 4-block coalesced Split-K=8 HMMA.884 (`k_fitq_wmma_4blk_m16_sm70`)
    //  - `M = 17..63`: `k_fitq_wmma_gemm_sm70<FTYPE, 64, 4>`
    if ((force_wmma_fp16 || cc_maj == 7) && M >= 2 && d_x_rot_f16 != nullptr && cc_maj >= 7) {
      if (M >= 64 && d_w_unpack_scratch != nullptr &&
          unpack_scratch_bytes >= static_cast<size_t>(K) * sizeof(__half) * 128) {
        launch_fitq_wmma_prefill_sm70_typed<FTYPE>(stream, d_w, rb, N, K, d_x_rot_f16, M, d_y, ldy, accumulate,
                                                   d_w_unpack_scratch, unpack_scratch_bytes);
      } else if (M <= 16) {
        launch_fitq_wmma_4blk_m16_sm70_typed<FTYPE>(stream, d_w, rb, N, K, d_x_rot_f16, M, d_y, ldy, accumulate);
      } else {
        launch_fitq_wmma_sm70_typed<FTYPE, 64, 4>(stream, d_w, rb, N, K, d_x_rot_f16, M, d_y, ldy, accumulate);
      }
      return;
    }
    if (cc_maj >= 8 && M >= 8 && d_xq != nullptr) {
      if (M <= 16) {
        launch_fitq_imma_typed<FTYPE, 16>(stream, d_w, rb, N, K, d_xq, M, d_y, ldy, accumulate);
      } else {
        launch_fitq_imma_typed<FTYPE, 64>(stream, d_w, rb, N, K, d_xq, M, d_y, ldy, accumulate);
      }
      return;
    }
  }
  // High-bandwidth 4-block coalesced dp4a.u32.s32 multi-row path (chunks of <= 16 rows, sm_61+ / Volta sm_70 / Ampere sm_86).
  const int grid = (N + 7) / 8;
  for (int m0 = 0; m0 < M; m0 += 16) {
    const int mn = std::min(16, M - m0);
    const FitqAct128* xq_sub = d_xq + static_cast<size_t>(m0) * (K / 128);
    float* y_sub = d_y + static_cast<size_t>(m0) * ldy;
    if (mn == 1) {
      k_fitq_dp4a_gemv_sm86<FTYPE, 1><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, 1, y_sub, ldy, accumulate);
    } else if (mn <= 4) {
      k_fitq_dp4a_gemv_sm86<FTYPE, 4><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, mn, y_sub, ldy, accumulate);
    } else if (mn <= 8) {
      k_fitq_dp4a_gemv_sm86<FTYPE, 8><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, mn, y_sub, ldy, accumulate);
    } else {
      k_fitq_dp4a_gemv_sm86<FTYPE, 16><<<grid, 256, 0, stream>>>(d_w, rb, N, K, xq_sub, mn, y_sub, ldy, accumulate);
    }
  }
}

inline void launch_dense_linear_cuda(cudaStream_t stream, uint32_t type,
                                     const uint8_t* d_w, size_t rb, int N, int K,
                                     const float* d_x, int ldx,
                                     const FitqAct128* d_xq, const float* d_x_rot, const float* d_x_sum,
                                     int M, float* d_y, int ldy,
                                     bool accumulate = false, bool exact_fp32 = false, bool allow_tc = true,
                                     const __half* d_x_rot_f16 = nullptr, bool force_wmma_fp16 = false,
                                     void* d_w_unpack_scratch = nullptr, size_t unpack_scratch_bytes = 0) {
  if (N <= 0 || M <= 0) return;
  if (vx::quant::fitq::is_fitq(static_cast<int>(type))) {
    switch (type) {
      case vx::quant::fitq::kFITQ_T2:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T2>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, d_y, ldy, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes);
        return;
      case vx::quant::fitq::kFITQ_T2P5:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T2P5>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, d_y, ldy, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes);
        return;
      case vx::quant::fitq::kFITQ_T3:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T3>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, d_y, ldy, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes);
        return;
      case vx::quant::fitq::kFITQ_T3P5:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T3P5>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, d_y, ldy, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes);
        return;
      case vx::quant::fitq::kFITQ_T4:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T4>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, d_y, ldy, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes);
        return;
      case vx::quant::fitq::kFITQ_T5:
        dispatch_fitq_linear_typed<vx::quant::fitq::kFITQ_T5>(
            stream, d_w, rb, N, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16, M, d_y, ldy, accumulate, exact_fp32, allow_tc, force_wmma_fp16, d_w_unpack_scratch, unpack_scratch_bytes);
        return;
      default:
        break;
    }
  }
  const int grid = (N + 7) / 8;
  k_generic_dense_gemv<<<grid, 256, 0, stream>>>(type, d_w, rb, N, K, d_x, ldx, M, d_y, ldy, accumulate);
}

}  // namespace axd::kern::gpu
