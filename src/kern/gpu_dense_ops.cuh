#pragma once
// Gemma 4 & Multi-Family Dense Transformer CUDA Operators for AmpereXceed-Dense (sm_86 / sm_80).
//
// Includes:
//   - Fused RMSNorm (standard `w`, Gemma `1 + w` unit offset, and weightless V-norm `w == nullptr`)
//   - Per-head QK-Norm + Standard / Proportional RoPE (p-RoPE, NeoX half-split & classic interleaved)
//   - Circular Ring-Buffer SWA KV Write + Global Unified `K == V` (`V = RMSNorm_noweight(K_raw)`) KV Write
//   - Parallel FlashDecoding Attention supporting:
//       * SWA Circular Ring-Buffer (`sliding_window > 0`, `head_dim <= 256`)
//       * Global Unified `K == V` or Standard GQA (`head_dim <= 512`)
//       * Attention logit softcapping (`cap * tanh(score / cap)`)
//       * Chunked Prefill causal masking AND Speculative Tree Ancestry Masking (`uint32_t tree_mask[M]`)!
//   - Fused GeGLU (`GELU_tanh(g) * u`) / SwiGLU (`SiLU(g) * u`)
//   - Fused 3-Way Hybrid Join (`y_gpu + y_cpu` -> optional Post-Norm -> optional `layer_scalar` -> `+ residual`)
//   - Final Logit Softcap + Fast Device Argmax
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "model/dense_model.h"

namespace axd::kern::gpu {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  return v;
}

__device__ __forceinline__ float dev_silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_gelu_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

// ---- 1. RMSNorm (`M` rows x `D` cols, with optional zero-copy mapped host mirror `y_mapped`) ----
static __global__ void __launch_bounds__(256) k_rmsnorm_rows(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ w, int D, float eps, bool add_unit_offset,
    float* __restrict__ y, int ldy,
    float* __restrict__ y_mapped = nullptr, int ldm = 0) {
  __shared__ float warp_sums[8];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xm = x + static_cast<size_t>(m) * ldx;
  float* ym = y + static_cast<size_t>(m) * ldy;
  float* mm = y_mapped ? (y_mapped + static_cast<size_t>(m) * ldm) : nullptr;

  float sq = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v = xm[i];
    sq += v * v;
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) warp_sums[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = warp_sums[0];
  for (int i = tid; i < D; i += 256) {
    float scale = inv_rms;
    if (w) {
      const float wi = w[i];
      scale *= (add_unit_offset ? (1.0f + wi) : wi);
    }
    const float out_v = xm[i] * scale;
    ym[i] = out_v;
    if (mm) mm[i] = out_v;
  }
}

// ---- 2. Fused Bias + QK-Norm + V-Norm + RoPE / p-RoPE + SWA Ring / Unified K==V Cache Write ----
// Supports arbitrary head_dim <= 512 (1 warp per head!) and BOTH FP16 (`KV_INT8=false`) and
// symmetric per-head INT8 + FP16 scale (`KV_INT8=true`, cutting KV VRAM & KV GDDR bandwidth by ~2x!).
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_and_cache_write(
    float* __restrict__ q,                  // [M, n_head * head_dim] (modified in-place)
    const float* __restrict__ k_raw,        // [M, n_head_kv * head_dim]
    const float* __restrict__ v_raw,        // [M, n_head_kv * head_dim] (nullptr if k_eq_v)
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const float* __restrict__ q_norm_w,     // [head_dim] or nullptr
    const float* __restrict__ k_norm_w,     // [head_dim] or nullptr
    int M, int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    bool k_eq_v, bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,  // [M] logical sequence position per row
    const int32_t* __restrict__ kv_slots,   // [M] physical slot in cache per row
    void* __restrict__ k_cache_raw,         // `__half*` if !KV_INT8 else `int8_t*`
    void* __restrict__ v_cache_raw,         // `__half*` if !KV_INT8 else `int8_t*`
    __half* __restrict__ k_scale_cache = nullptr,  // [kv_cap_tokens, n_head_kv] when KV_INT8
    __half* __restrict__ v_scale_cache = nullptr) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_cap_tokens) : pos);

    if (h_all < n_head) {
      const int h = h_all;
      float* qh = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
      float vals[16];
      const int n_per_lane = head_dim >> 5;
      float sq = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        float v = qh[d] + (bq ? bq[h * head_dim + d] : 0.0f);
        vals[u] = v;
        sq += v * v;
      }
      if (q_norm_w) {
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const float nw = norm_add_unit ? (1.0f + q_norm_w[d]) : q_norm_w[d];
          vals[u] *= inv * nw;
        }
      }
      for (int u = 0; u < n_per_lane; ++u) qh[u * 32 + lane] = vals[u];
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float freq = powf(rope_base, -static_cast<float>(2 * pair) / rope_denom);
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = qh[i0], x1 = qh[i1];
        qh[i0] = x0 * c - x1 * s;
        qh[i1] = x1 * c + x0 * s;
      }
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
      const float* vh_in = (!k_eq_v && v_raw) ? (v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim) : nullptr;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * head_dim;

      float kvals[16];
      float vvals[16];
      const int n_per_lane = head_dim >> 5;
      float sq = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        const float kv = kh_in[d] + (bk ? bk[hkv * head_dim + d] : 0.0f);
        kvals[u] = kv;
        sq += kv * kv;
      }
      sq = warp_reduce_sum(sq);
      const float inv_k_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);

      // Compute V (with weightless `v_norm` on ALL Gemma 4 layers or Global K==V!).
      if (k_eq_v) {
        for (int u = 0; u < n_per_lane; ++u) vvals[u] = kvals[u] * inv_k_rms;
      } else if (vh_in) {
        float vsq = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const float vv = vh_in[d] + (bv ? bv[hkv * head_dim + d] : 0.0f);
          vvals[u] = vv;
          vsq += vv * vv;
        }
        if (has_v_norm) {
          vsq = warp_reduce_sum(vsq);
          const float inv_v_rms = rsqrtf(vsq / static_cast<float>(head_dim) + rms_eps);
          for (int u = 0; u < n_per_lane; ++u) vvals[u] *= inv_v_rms;
        }
      } else {
        for (int u = 0; u < n_per_lane; ++u) vvals[u] = 0.0f;
      }

      if constexpr (KV_INT8) {
        int8_t* vh_dst = static_cast<int8_t*>(v_cache_raw) + elem_off;
        float vamax = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) vamax = fmaxf(vamax, fabsf(vvals[u]));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax / 127.0f);
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int qv = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, vvals[u] * v_inv)));
          vh_dst[u * 32 + lane] = static_cast<int8_t>(qv);
        }
      } else {
        __half* vh_dst = static_cast<__half*>(v_cache_raw) + elem_off;
        for (int u = 0; u < n_per_lane; ++u) vh_dst[u * 32 + lane] = __float2half_rn(vvals[u]);
      }

      if (k_norm_w) {
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const float nw = norm_add_unit ? (1.0f + k_norm_w[d]) : k_norm_w[d];
          kvals[u] *= inv_k_rms * nw;
        }
      }
      __shared__ float k_smem[8][512];
      for (int u = 0; u < n_per_lane; ++u) k_smem[warp][u * 32 + lane] = kvals[u];
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float freq = powf(rope_base, -static_cast<float>(2 * pair) / rope_denom);
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = k_smem[warp][i0], x1 = k_smem[warp][i1];
        k_smem[warp][i0] = x0 * c - x1 * s;
        k_smem[warp][i1] = x1 * c + x0 * s;
      }
      __syncwarp();

      if constexpr (KV_INT8) {
        int8_t* kh_dst = static_cast<int8_t*>(k_cache_raw) + elem_off;
        float kamax = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) kamax = fmaxf(kamax, fabsf(k_smem[warp][u * 32 + lane]));
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax / 127.0f);
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const int qk = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, k_smem[warp][d] * k_inv)));
          kh_dst[d] = static_cast<int8_t>(qk);
        }
      } else {
        __half* kh_dst = static_cast<__half*>(k_cache_raw) + elem_off;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          kh_dst[d] = __float2half_rn(k_smem[warp][d]);
        }
      }
    }
  }
}

// ---- 3. Online-Softmax Multi-Warp FlashDecoding with SWA Ring + Speculative Tree Ancestry Mask ----
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_flash_tree_attention(
    const float* __restrict__ q,            // [M, n_head * head_dim]
    const void* __restrict__ k_cache_raw,   // [kv_cap, n_head_kv, head_dim] (`__half` or `int8_t`)
    const void* __restrict__ v_cache_raw,   // [kv_cap, n_head_kv, head_dim] (`__half` or `int8_t`)
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr) {
  constexpr int kWarps = 8;
  __shared__ float s_q[512];
  __shared__ int8_t s_q_i8[512];
  __shared__ float s_q_scale;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][512];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
  for (int d = tid; d < head_dim; d += 256) s_q[d] = q_src[d];
  __syncthreads();

  if constexpr (KV_INT8) {
    if (warp == 0) {
      float qmax = 0.0f;
      for (int d = lane; d < head_dim; d += 32) qmax = fmaxf(qmax, fabsf(s_q[d]));
      qmax = warp_reduce_max(qmax);
      if (lane == 0) s_q_scale = (qmax > 1e-12f) ? (qmax / 127.0f) : 0.0f;
      const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
      for (int d = lane; d < head_dim; d += 32) {
        const int qi = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, s_q[d] * q_inv)));
        s_q_i8[d] = static_cast<int8_t>(qi);
      }
    }
    __syncthreads();
  }

  const int pos_m = positions[m];
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(prefix_len, pos_m + 1);

  const int n_per_lane = head_dim >> 5;
  const bool vec_dp4a = KV_INT8 && (head_dim == 128 || head_dim == 256 || head_dim == 512);
  int4 qp4 = make_int4(0, 0, 0, 0);
  float q_attn_scale = attn_scale;
  if constexpr (KV_INT8) {
    q_attn_scale = s_q_scale * attn_scale;
    if (head_dim == 512) {
      qp4 = reinterpret_cast<const int4*>(s_q_i8)[lane];
    } else if (head_dim == 256) {
      const int2 qp2 = reinterpret_cast<const int2*>(s_q_i8)[lane];
      qp4.x = qp2.x;
      qp4.y = qp2.y;
    } else if (head_dim == 128) {
      qp4.x = reinterpret_cast<const int32_t*>(s_q_i8)[lane];
    }
  }

  float o_acc[16] = {};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * head_dim;
    float dot = 0.0f;
    if constexpr (KV_INT8) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      if (vec_dp4a) {
        int32_t qk_i32 = 0;
        if (head_dim == 512) {
          const int4 kw = reinterpret_cast<const int4*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw.x, 0);
          qk_i32 = __dp4a(qp4.y, kw.y, qk_i32);
          qk_i32 = __dp4a(qp4.z, kw.z, qk_i32);
          qk_i32 = __dp4a(qp4.w, kw.w, qk_i32);
        } else if (head_dim == 256) {
          const int2 kw = reinterpret_cast<const int2*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw.x, 0);
          qk_i32 = __dp4a(qp4.y, kw.y, qk_i32);
        } else {
          const int32_t kw = reinterpret_cast<const int32_t*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw, 0);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
        }
        dot = static_cast<float>(qk_i32) * (__half2float(k_scale_cache[head_idx]) * q_attn_scale);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot - m_new);
        const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
        l_sum = l_sum * alpha + beta;

        auto acc_v32 = [&](int base, int32_t vw) {
          const char4 vb = *reinterpret_cast<const char4*>(&vw);
          o_acc[base + 0] = o_acc[base + 0] * alpha + beta_vs * static_cast<float>(vb.x);
          o_acc[base + 1] = o_acc[base + 1] * alpha + beta_vs * static_cast<float>(vb.y);
          o_acc[base + 2] = o_acc[base + 2] * alpha + beta_vs * static_cast<float>(vb.z);
          o_acc[base + 3] = o_acc[base + 3] * alpha + beta_vs * static_cast<float>(vb.w);
        };
        if (head_dim == 512) {
          const int4 vw = reinterpret_cast<const int4*>(vh)[lane];
          acc_v32(0, vw.x);
          acc_v32(4, vw.y);
          acc_v32(8, vw.z);
          acc_v32(12, vw.w);
        } else if (head_dim == 256) {
          const int2 vw = reinterpret_cast<const int2*>(vh)[lane];
          acc_v32(0, vw.x);
          acc_v32(4, vw.y);
        } else {
          const int32_t vw = reinterpret_cast<const int32_t*>(vh)[lane];
          acc_v32(0, vw);
        }
        m_max = m_new;
      } else {
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          dot += s_q[d] * static_cast<float>(kh[d]);
        }
        dot = warp_reduce_sum(dot) * (__half2float(k_scale_cache[head_idx]) * attn_scale);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot - m_new);
        const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
        l_sum = l_sum * alpha + beta;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          o_acc[u] = o_acc[u] * alpha + beta_vs * static_cast<float>(vh[d]);
        }
        m_max = m_new;
      }
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        dot += s_q[d] * __half2float(kh[d]);
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = expf(m_max - m_new);
      const float beta = expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        o_acc[u] = o_acc[u] * alpha + beta * __half2float(vh[d]);
      }
      m_max = m_new;
    }
  };

  // 1) Attend to committed prefix history `[hist_begin, hist_end)`.
  // Caution with SWA ring buffer: during speculative window M, slots for window rows are placed in dedicated
  // scratch slots `[sliding_window .. sliding_window + M)` when `is_sliding`, so committed history `[hist_begin, hist_end)`
  // at `t % sliding_window` is NEVER overwritten before commit!
  const int ring_mod = kv_ring_cap;
  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    const int slot = is_sliding ? (t % ring_mod) : t;
    attend_slot(slot);
  }

  // 2) Attend to in-window tokens `j in [0, M)`.
  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  for (int j = warp; j < M; j += kWarps) {
    const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m);
    if (visible && positions[j] >= min_pos) {
      const int slot = kv_slots ? kv_slots[j] : (is_sliding ? ((prefix_len + j) % ring_mod) : (prefix_len + j));
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  if (vec_dp4a) {
    for (int u = 0; u < n_per_lane; ++u) {
      s_out[warp][lane * n_per_lane + u] = o_acc[u];
    }
  } else {
    for (int u = 0; u < n_per_lane; ++u) {
      s_out[warp][u * 32 + lane] = o_acc[u];
    }
  }
  __syncthreads();

  // Merge 4 warps on Warp 0 via exact LogSumExp.
  if (warp == 0) {
    float g_max = -1e30f;
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * head_dim;
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      float val = 0.0f;
      for (int w = 0; w < kWarps; ++w) val += s_out[w][d] * w_scale[w];
      dst[d] = val * inv_sum;
    }
  }
}

// ---- 3b. Volta sm_70 / Ampere sm_86 Tensor-Core GQA FlashAttention-2 Prefill (`16x16x16` FP16->FP32 WMMA, 64x KV Reuse!) ----
struct alignas(16) FlashPrefillWmmaSmem {
  static constexpr int kBQ = 64;
  static constexpr int kBK = 16;
  static constexpr int kMaxD = 256;
  static constexpr int kPadD = kMaxD + 8;  // 264 `__half` (16B aligned, bank-conflict-free)

  __half q[kBQ][kPadD];
  __half kv[kBK][kPadD];
  float scores[4][16][16];
  __half p[4][16][16];
  float row_m[4][16];
  float row_l[4][16];
  float row_alpha[4][16];
};

template <bool KV_INT8 = false, int FIXED_CHUNKS = 0>
static __global__ void __launch_bounds__(128, (FIXED_CHUNKS == 16) ? 1 : 2) k_flash_prefill_wmma_gqa(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  extern __shared__ __align__(16) uint8_t raw_fp_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillWmmaSmem*>(raw_fp_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int base_flat_q = static_cast<int>(blockIdx.y) * FlashPrefillWmmaSmem::kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_chunks = (FIXED_CHUNKS > 0) ? FIXED_CHUNKS : (head_dim >> 4);  // <= 16

  // Cooperatively stage 64 `(query_token, gqa_head)` query vectors into `sm.q` in FP16 via 128-bit `float4` loads.
  const int q_vecs4 = head_dim >> 2;
  const int total_q_vecs4 = FlashPrefillWmmaSmem::kBQ * q_vecs4;
  for (int v_idx = tid; v_idx < total_q_vecs4; v_idx += 128) {
    const int rq = v_idx / q_vecs4;
    const int d4 = (v_idx - rq * q_vecs4) << 2;
    const int flat_q = base_flat_q + rq;
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float4 qf = __ldg(reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(q_m) * n_head + q_h) * head_dim + d4));
      __half2* qdst = reinterpret_cast<__half2*>(&sm.q[rq][d4]);
      qdst[0] = __floats2half2_rn(qf.x, qf.y);
      qdst[1] = __floats2half2_rn(qf.z, qf.w);
    } else {
      *reinterpret_cast<uint2*>(&sm.q[rq][d4]) = make_uint2(0u, 0u);
    }
  }
  if (lane < 16) {
    sm.row_m[warp][lane] = -1e30f;
    sm.row_l[warp][lane] = 0.0f;
    sm.row_alpha[warp][lane] = 1.0f;
  }
  __syncthreads();

  const int first_qm = base_flat_q / gqa;
  const int last_qm = min(total_q - 1, base_flat_q + FlashPrefillWmmaSmem::kBQ - 1) / gqa;
  const int cta_pos_min = prefix_len + first_qm;
  const int cta_pos_max = prefix_len + last_qm;
  const int cta_t_begin = is_sliding ? max(0, cta_pos_min - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, cta_pos_max + 1);

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[(FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16];
#pragma unroll
  for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
    if (FIXED_CHUNKS > 0 || c < n_chunks) wmma::fill_fragment(o_frag[c], 0.0f);
  }

  const int kv_vecs8 = head_dim >> 3;  // `head_dim % 16 == 0` -> multiple of 8 elements (`uint2` INT8 / `uint4` FP16)
  const int total_kv_vecs8 = FlashPrefillWmmaSmem::kBK * kv_vecs8;
  for (int t0 = cta_t_begin; t0 < cta_t_end; t0 += FlashPrefillWmmaSmem::kBK) {
    __syncthreads();
    for (int v_idx = tid; v_idx < total_kv_vecs8; v_idx += 128) {
      const int k = v_idx / kv_vecs8;
      const int d8 = (v_idx - k * kv_vecs8) << 3;
      const int t = t0 + k;
      uint4* kv_dst = reinterpret_cast<uint4*>(&sm.kv[k][d8]);
      if (t < cta_t_end) {
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * head_dim + d8;
        if constexpr (KV_INT8) {
          const float ks = __half2float(__ldg(&k_scale_cache[head_idx]));
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          union {
            uint4 u4;
            __half2 h2[4];
          } dec;
          dec.h2[0] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(raw8.x & 0xFFu)) * ks,
                                        static_cast<float>(static_cast<int8_t>((raw8.x >> 8) & 0xFFu)) * ks);
          dec.h2[1] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((raw8.x >> 16) & 0xFFu)) * ks,
                                        static_cast<float>(static_cast<int8_t>((raw8.x >> 24) & 0xFFu)) * ks);
          dec.h2[2] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(raw8.y & 0xFFu)) * ks,
                                        static_cast<float>(static_cast<int8_t>((raw8.y >> 8) & 0xFFu)) * ks);
          dec.h2[3] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((raw8.y >> 16) & 0xFFu)) * ks,
                                        static_cast<float>(static_cast<int8_t>((raw8.y >> 24) & 0xFFu)) * ks);
          *kv_dst = dec.u4;
        } else {
          *kv_dst = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      } else {
        *kv_dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
    wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
    for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
      if (FIXED_CHUNKS > 0 || c < n_chunks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
        wmma::load_matrix_sync(qa, &sm.q[warp * 16][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::load_matrix_sync(kb, &sm.kv[0][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::mma_sync(s_frag, qa, kb, s_frag);
      }
    }
    wmma::store_matrix_sync(&sm.scores[warp][0][0], s_frag, 16, wmma::mem_row_major);
    __syncwarp();

    bool need_row_rescale = false;
    if (lane < 16) {
      const int rq = warp * 16 + lane;
      const int flat_q = base_flat_q + rq;
      const bool valid_q = (flat_q < total_q);
      const int pos_q = valid_q ? (prefix_len + (flat_q / gqa)) : -1;
      const int min_p = is_sliding ? max(0, pos_q - sliding_window + 1) : 0;

      const float old_m = sm.row_m[warp][lane];
      const float old_l = sm.row_l[warp][lane];
      float new_m = old_m;
      float sc[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int t = t0 + k;
        if (valid_q && t < cta_t_end && t >= min_p && t <= pos_q) {
          float v = sm.scores[warp][lane][k] * attn_scale;
          if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
          sc[k] = v;
          new_m = fmaxf(new_m, v);
        } else {
          sc[k] = -1e30f;
        }
      }

      float alpha = 1.0f;
      if (new_m > old_m) {
        if (old_l > 0.0f) {
          alpha = expf(old_m - new_m);
          need_row_rescale = true;
        }
        sm.row_m[warp][lane] = new_m;
      }

      float p_sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float pv = (sc[k] > -1e29f && new_m > -1e29f) ? expf(sc[k] - new_m) : 0.0f;
        p_sum += pv;
        sm.p[warp][lane][k] = __float2half_rn(pv);
      }
      sm.row_l[warp][lane] = old_l * alpha + p_sum;
      sm.row_alpha[warp][lane] = alpha;
    }
    const bool any_rescale = (__ballot_sync(0xFFFFFFFFu, need_row_rescale) != 0u);
    __syncwarp();

    if (any_rescale) {
#pragma unroll
      for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
        if (FIXED_CHUNKS > 0 || c < n_chunks) {
          wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
          __syncwarp();
          for (int idx = lane; idx < 256; idx += 32) {
            const int r = idx >> 4;
            const int col = idx & 15;
            sm.scores[warp][r][col] *= sm.row_alpha[warp][r];
          }
          __syncwarp();
          wmma::load_matrix_sync(o_frag[c], &sm.scores[warp][0][0], 16, wmma::mem_row_major);
          __syncwarp();
        }
      }
    }

    __syncthreads();
    for (int v_idx = tid; v_idx < total_kv_vecs8; v_idx += 128) {
      const int k = v_idx / kv_vecs8;
      const int d8 = (v_idx - k * kv_vecs8) << 3;
      const int t = t0 + k;
      uint4* kv_dst = reinterpret_cast<uint4*>(&sm.kv[k][d8]);
      if (t < cta_t_end) {
        const int slot = is_sliding ? (t % kv_ring_cap) : t;
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * head_dim + d8;
        if constexpr (KV_INT8) {
          const float vs = __half2float(__ldg(&v_scale_cache[head_idx]));
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          union {
            uint4 u4;
            __half2 h2[4];
          } dec;
          dec.h2[0] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(raw8.x & 0xFFu)) * vs,
                                        static_cast<float>(static_cast<int8_t>((raw8.x >> 8) & 0xFFu)) * vs);
          dec.h2[1] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((raw8.x >> 16) & 0xFFu)) * vs,
                                        static_cast<float>(static_cast<int8_t>((raw8.x >> 24) & 0xFFu)) * vs);
          dec.h2[2] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(raw8.y & 0xFFu)) * vs,
                                        static_cast<float>(static_cast<int8_t>((raw8.y >> 8) & 0xFFu)) * vs);
          dec.h2[3] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((raw8.y >> 16) & 0xFFu)) * vs,
                                        static_cast<float>(static_cast<int8_t>((raw8.y >> 24) & 0xFFu)) * vs);
          *kv_dst = dec.u4;
        } else {
          *kv_dst = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      } else {
        *kv_dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
    wmma::load_matrix_sync(pa, &sm.p[warp][0][0], 16);
#pragma unroll
    for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
      if (FIXED_CHUNKS > 0 || c < n_chunks) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
        wmma::load_matrix_sync(vb, &sm.kv[0][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::mma_sync(o_frag[c], pa, vb, o_frag[c]);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
    if (FIXED_CHUNKS > 0 || c < n_chunks) {
      wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
      __syncwarp();
      for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int col = idx & 15;
        const int rq = warp * 16 + r;
        const int flat_q = base_flat_q + rq;
        if (flat_q < total_q) {
          const int q_m = flat_q / gqa;
          const int q_h = hkv * gqa + (flat_q - q_m * gqa);
          const float l_val = sm.row_l[warp][r];
          const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
          attn_out[(static_cast<size_t>(q_m) * n_head + q_h) * head_dim + c * 16 + col] =
              sm.scores[warp][r][col] * inv_l;
        }
      }
      __syncwarp();
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)head_dim; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache;
#endif
}

template <bool KV_INT8 = false>
inline void launch_flash_attention(
    cudaStream_t stream,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions,
    const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask,
    float* d_attn_out,
    const __half* d_k_scale = nullptr,
    const __half* d_v_scale = nullptr) {
  static int cached_cc = 0;
  if (cached_cc == 0) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    int maj = 7;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
    cached_cc = maj;
  }
  if (M >= 16 && d_tree_mask == nullptr && d_kv_slots == nullptr &&
      head_dim <= FlashPrefillWmmaSmem::kMaxD && (head_dim % 16 == 0) &&
      n_head_kv > 0 && (n_head % n_head_kv == 0) && cached_cc >= 7) {
    constexpr size_t smem_bytes = sizeof(FlashPrefillWmmaSmem);
    static bool attr_set = false;
    if (!attr_set) {
      auto cfg_fn = [&](auto fn_ptr) {
        (void)cudaFuncSetAttribute(fn_ptr, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (smem_bytes >= 48 * 1024) {
          (void)cudaFuncSetAttribute(fn_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem_bytes));
        }
      };
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 0>);
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 8>);
      cfg_fn(k_flash_prefill_wmma_gqa<KV_INT8, 16>);
      attr_set = true;
    }
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const dim3 grid(static_cast<unsigned>(n_head_kv),
                    static_cast<unsigned>((total_q + FlashPrefillWmmaSmem::kBQ - 1) / FlashPrefillWmmaSmem::kBQ));
    if (head_dim == 128) {
      k_flash_prefill_wmma_gqa<KV_INT8, 8><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale);
    } else if (head_dim == 256) {
      k_flash_prefill_wmma_gqa<KV_INT8, 16><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale);
    } else {
      k_flash_prefill_wmma_gqa<KV_INT8, 0><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale);
    }
    return;
  }
  const dim3 attn_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  k_flash_tree_attention<KV_INT8><<<attn_grid, 256, 0, stream>>>(
      d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale);
}

// ---- 4. Commit Accepted Speculative KV Slots into Canonical Ring / Global Positions ----
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_commit_kv_slot(
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    int kv_dim, int n_head_kv, int src_slot, int dst_slot,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr) {
  if (src_slot == dst_slot) return;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if constexpr (KV_INT8) {
    int8_t* kc = static_cast<int8_t*>(k_cache_raw);
    int8_t* vc = static_cast<int8_t*>(v_cache_raw);
    if (idx < kv_dim) {
      kc[static_cast<size_t>(dst_slot) * kv_dim + idx] = kc[static_cast<size_t>(src_slot) * kv_dim + idx];
      vc[static_cast<size_t>(dst_slot) * kv_dim + idx] = vc[static_cast<size_t>(src_slot) * kv_dim + idx];
    }
    if (idx < n_head_kv) {
      k_scale_cache[static_cast<size_t>(dst_slot) * n_head_kv + idx] =
          k_scale_cache[static_cast<size_t>(src_slot) * n_head_kv + idx];
      v_scale_cache[static_cast<size_t>(dst_slot) * n_head_kv + idx] =
          v_scale_cache[static_cast<size_t>(src_slot) * n_head_kv + idx];
    }
  } else {
    __half* kc = static_cast<__half*>(k_cache_raw);
    __half* vc = static_cast<__half*>(v_cache_raw);
    if (idx < kv_dim) {
      kc[static_cast<size_t>(dst_slot) * kv_dim + idx] = kc[static_cast<size_t>(src_slot) * kv_dim + idx];
      vc[static_cast<size_t>(dst_slot) * kv_dim + idx] = vc[static_cast<size_t>(src_slot) * kv_dim + idx];
    }
  }
}

// ---- 5. Fused GeGLU / SwiGLU (`h[M, N_ff] = act(gate) * up`) + Gate-Only Router (`g_act[M, N_cpu] = act(gate)`) ----
static __global__ void __launch_bounds__(256) k_glu_activate(
    const float* gate,
    const float* __restrict__ up,
    int total_elems, bool is_geglu,
    float* out) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    const float u = up[idx];
    out[idx] = (is_geglu ? dev_gelu_tanh(g) : dev_silu(g)) * u;
  }
}

static __global__ void __launch_bounds__(256) k_gate_only_activate(
    const float* __restrict__ gate,
    int total_elems, bool is_geglu,
    float* __restrict__ out_gate_act) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    out_gate_act[idx] = is_geglu ? dev_gelu_tanh(g) : dev_silu(g);
  }
}

// Multiplicative Sigmoid Attention Output Gate (`attn_out *= sigmoid(gate_proj(x_norm))`, Muse Glimmer 1.5!)
static __global__ void __launch_bounds__(256) k_sigmoid_gate_mul_inplace(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    int total_elems) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    attn_out[idx] *= (1.0f / (1.0f + expf(-g)));
  }
}

// ---- 6. Fused Sub-Layer Residual Join (`residual = (residual + OptionalPostNorm(sub + opt_cpu_add)) * opt_block_scalar`) ----
// Matches HuggingFace `Gemma4TextDecoderLayer`:
//   - Attention join passes `block_exit_scalar_ptr = nullptr` -> `h = h + post_attn_norm(attn_out)`
//   - FFN join passes `block_exit_scalar_ptr = d_layer_scalar` -> `h = (h + post_ffn_norm(ffn_gpu + ffn_cpu)) * layer_scalar`!
static __global__ void __launch_bounds__(256) k_sublayer_postnorm_residual(
    float* __restrict__ residual, int ldr,
    const float* __restrict__ sub_gpu, int lds,
    const float* __restrict__ sub_cpu, int ldc,  // Zero-copy mapped host pointer (or nullptr)
    const float* __restrict__ post_norm_w,       // [D] or nullptr (2-norm models like Llama/Qwen pass nullptr)
    const float* __restrict__ block_exit_scalar_ptr,  // [1] device pointer at FFN block exit, or nullptr
    int D, float eps, bool norm_add_unit) {
  __shared__ float warp_sums[8];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* res_m = residual + static_cast<size_t>(m) * ldr;
  const float* gpu_m = sub_gpu + static_cast<size_t>(m) * lds;
  const float* cpu_m = sub_cpu ? (sub_cpu + static_cast<size_t>(m) * ldc) : nullptr;
  const float l_scale = block_exit_scalar_ptr ? block_exit_scalar_ptr[0] : 1.0f;

  if (!post_norm_w) {
    for (int i = tid; i < D; i += 256) {
      const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
      res_m[i] = (res_m[i] + v) * l_scale;
    }
    return;
  }

  float sq = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
    sq += v * v;
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) warp_sums[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = warp_sums[0];
  for (int i = tid; i < D; i += 256) {
    const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
    const float nw = norm_add_unit ? (1.0f + post_norm_w[i]) : post_norm_w[i];
    res_m[i] = (res_m[i] + v * (inv_rms * nw)) * l_scale;
  }
}

// ---- 7. Final Logit Multiplier + Softcap + Fast Multi-CTA Device Argmax per Row ----
inline constexpr int kFastArgmaxChunks = 64;

static __global__ void __launch_bounds__(256) k_fast_argmax_stage1(
    float* __restrict__ logits, int n_vocab, float softcap, float output_multiplier,
    bool write_scaled_logits,
    float* __restrict__ part_val, int32_t* __restrict__ part_idx) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  float best_v = -1e38f;
  int32_t best_i = 0x7FFFFFFF;
  const bool modify_inplace = write_scaled_logits && ((output_multiplier != 1.0f) || (softcap > 0.0f));
  const int stride = kFastArgmaxChunks * 256;

  if (!modify_inplace && (n_vocab & 3) == 0) {
    // Pure read-only argmax fast path (softcap * tanh(v * mult / softcap) is strictly monotonic for mult > 0!):
    // Zero `tanhf()` calls, zero HBM2 stores, 128-bit coalesced `float4` loads across 64 CTAs/row!
    const int n4 = n_vocab >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = chunk_id * 256 + tid; i4 < n4; i4 += stride) {
      const float4 v4 = __ldg(row4 + i4);
      const int base = i4 << 2;
      if (v4.x > best_v || (v4.x == best_v && base + 0 < best_i)) { best_v = v4.x; best_i = base + 0; }
      if (v4.y > best_v || (v4.y == best_v && base + 1 < best_i)) { best_v = v4.y; best_i = base + 1; }
      if (v4.z > best_v || (v4.z == best_v && base + 2 < best_i)) { best_v = v4.z; best_i = base + 2; }
      if (v4.w > best_v || (v4.w == best_v && base + 3 < best_i)) { best_v = v4.w; best_i = base + 3; }
    }
  } else {
    for (int i = chunk_id * 256 + tid; i < n_vocab; i += stride) {
      float v = row[i] * output_multiplier;
      if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
      if (modify_inplace) row[i] = v;
      if (v > best_v || (v == best_v && i < best_i)) {
        best_v = v;
        best_i = i;
      }
    }
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_val[lane] : -1e38f;
    int32_t idx = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      const size_t out_off = static_cast<size_t>(m) * kFastArgmaxChunks + chunk_id;
      part_val[out_off] = v;
      part_idx[out_off] = (idx == 0x7FFFFFFF) ? 0 : idx;
    }
  }
}

static __global__ void __launch_bounds__(64) k_fast_argmax_stage2(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ argmax_out) {
  __shared__ float s_val[2];
  __shared__ int32_t s_idx[2];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float v = part_val[static_cast<size_t>(m) * kFastArgmaxChunks + tid];
  int32_t idx = part_idx[static_cast<size_t>(m) * kFastArgmaxChunks + tid];
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
    if (ov > v || (ov == v && oi < idx)) {
      v = ov;
      idx = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = v;
    s_idx[warp] = idx;
  }
  __syncthreads();
  if (tid == 0 && argmax_out) {
    const float v0 = s_val[0], v1 = s_val[1];
    const int32_t i0 = s_idx[0], i1 = s_idx[1];
    argmax_out[m] = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
  }
}

static __global__ void __launch_bounds__(256) k_logit_softcap_and_argmax(
    float* __restrict__ logits, int n_vocab, float softcap,
    int32_t* __restrict__ argmax_out,
    float output_multiplier = 1.0f) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  float best_v = -1e38f;
  int32_t best_i = 0;
  const bool modify_inplace = (output_multiplier != 1.0f) || (softcap > 0.0f);

  for (int i = tid; i < n_vocab; i += 256) {
    float v = row[i] * output_multiplier;
    if (softcap > 0.0f) {
      v = softcap * tanhf(v / softcap);
    }
    if (modify_inplace) row[i] = v;
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_val[lane] : -1e38f;
    int32_t idx = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0 && argmax_out) argmax_out[m] = idx;
  }
}

inline void launch_logit_softcap_and_argmax(cudaStream_t stream,
                                            float* d_logits, int logit_rows, int n_vocab,
                                            float softcap, int32_t* d_argmax,
                                            float output_multiplier,
                                            bool need_scaled_logits,
                                            float* d_part_val = nullptr,
                                            int32_t* d_part_idx = nullptr) {
  if (logit_rows <= 0) return;
  if (d_part_val != nullptr && d_part_idx != nullptr && n_vocab >= 4096 && output_multiplier > 0.0f) {
    const dim3 g1(static_cast<unsigned>(kFastArgmaxChunks), static_cast<unsigned>(logit_rows));
    k_fast_argmax_stage1<<<g1, 256, 0, stream>>>(
        d_logits, n_vocab, softcap, output_multiplier, need_scaled_logits, d_part_val, d_part_idx);
    if (d_argmax != nullptr) {
      k_fast_argmax_stage2<<<static_cast<unsigned>(logit_rows), 64, 0, stream>>>(
          d_part_val, d_part_idx, d_argmax);
    }
    return;
  }
  k_logit_softcap_and_argmax<<<static_cast<unsigned>(logit_rows), 256, 0, stream>>>(
      d_logits, n_vocab, softcap, d_argmax, output_multiplier);
}

}  // namespace axd::kern::gpu
