#include "cli/axd_kcheck.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/ggml_types.h"
#include "engine/hybrid_engine.h"
#include "kern/cpu_fitq_avx2.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "plan/dense_planner.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/fitq_encoder_128.h"
#include "quant/vtq.h"
#include "quant/vtq_encoder_sm70.h"
#include "ref/dense_ref.h"
#include "spec/speculative.h"

namespace axd::cli {

namespace {

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0.0, aa = 0.0, bb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    ab += static_cast<double>(a[i]) * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += static_cast<double>(b[i]) * b[i];
  }
  return (aa > 1e-30 && bb > 1e-30) ? (ab / (std::sqrt(aa) * std::sqrt(bb))) : 1.0;
}

double kl_divergence_logits(const float* p_logits, const float* q_logits, int V) {
  float mp = -1e38f, mq = -1e38f;
  for (int i = 0; i < V; ++i) {
    mp = std::max(mp, p_logits[i]);
    mq = std::max(mq, q_logits[i]);
  }
  double sp = 0.0, sq = 0.0;
  for (int i = 0; i < V; ++i) {
    sp += std::exp(static_cast<double>(p_logits[i] - mp));
    sq += std::exp(static_cast<double>(q_logits[i] - mq));
  }
  const double log_zp = mp + std::log(sp);
  const double log_zq = mq + std::log(sq);
  double kl = 0.0;
  for (int i = 0; i < V; ++i) {
    const double lp = p_logits[i] - log_zp;
    const double lq = q_logits[i] - log_zq;
    const double p = std::exp(lp);
    if (p > 1e-15) kl += p * (lp - lq);
  }
  return std::max(0.0, kl);
}

}  // namespace

int run_gpu_kcheck(int device, int tp_peer_device, engine::TpLinkMode tp_link_mode) {
  int failures = 0;
  if (cudaSetDevice(device) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] cudaSetDevice(%d) failed\n", device);
    return 1;
  }
  cudaDeviceProp prop{};
  (void)cudaGetDeviceProperties(&prop, device);
  std::printf("================================================================================\n");
  std::printf(" VoltaXceed-Dense Hardware & Kernel Verification (`vxd kcheck`)\n");
  std::printf(" Device %d: %s (sm_%d%d, %zu MiB VRAM, AVX2=%s)\n",
              device, prop.name, prop.major, prop.minor,
              prop.totalGlobalMem / (1024 * 1024),
              kern::cpu::host_has_avx2_fma() ? "ON" : "OFF");
  std::printf("================================================================================\n");

  std::mt19937 rng(1337);
  std::normal_distribution<float> nd(0.0f, 0.05f);

  // ---- Suite 1: All 6 FITQ-128 Tiers (Encoder SQNR + AVX2 Bit-Invariance + Volta sm_70 FP16 WMMA + dp4a + sm_86 IMMA) ----
  const int N = 128;
  const int K = 512;
  const int M = 16;
  std::vector<float> w_f32(static_cast<size_t>(N) * K);
  std::vector<float> x_f32(static_cast<size_t>(M) * K);
  for (float& v : w_f32) v = nd(rng);
  for (float& v : x_f32) v = nd(rng) * 8.0f;

  float *d_x = nullptr, *d_y_imma = nullptr, *d_y_wmma = nullptr, *d_y_dp4a = nullptr, *d_y_exact = nullptr, *d_x_rot = nullptr, *d_x_sum = nullptr;
  __half* d_x_rot_f16 = nullptr;
  kern::gpu::FitqAct128* d_xq = nullptr;
  (void)cudaMalloc(&d_x, x_f32.size() * sizeof(float));
  (void)cudaMalloc(&d_y_imma, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_wmma, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_dp4a, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_exact, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_xq, static_cast<size_t>(M) * (K / 128) * sizeof(kern::gpu::FitqAct128));
  (void)cudaMalloc(&d_x_rot, static_cast<size_t>(M) * K * sizeof(float));
  (void)cudaMalloc(&d_x_sum, static_cast<size_t>(M) * (K / 128) * sizeof(float));
  (void)cudaMalloc(&d_x_rot_f16, static_cast<size_t>(M) * K * sizeof(__half));
  (void)cudaMemcpy(d_x, x_f32.data(), x_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
  kern::gpu::launch_quantize_fitq_act(nullptr, d_x, K, M, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16);

  const uint32_t fitq_types[6] = {58, 59, 60, 61, 62, 63};
  const double min_sqnr[6] = {9.5, 12.0, 14.8, 18.0, 21.0, 26.8};

  for (int ti = 0; ti < 6; ++ti) {
    const uint32_t tp = fitq_types[ti];
    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> w_q(static_cast<size_t>(N) * rb);
    double sqnr = 0.0;
    const int rc = fitq128_encode_f32(device, static_cast<int>(tp), w_f32.data(), (N * K) / 128, w_q.data(), &sqnr);

    // Golden reference dequantized matmul
    std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> row_deq(static_cast<size_t>(K));
    for (int r = 0; r < N; ++r) {
      vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K, row_deq.data());
      for (int m = 0; m < M; ++m) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(row_deq[k]) * x_f32[static_cast<size_t>(m) * K + k];
        y_ref[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
      }
    }

    // CPU AVX2 M=16 batched vs M=1 row-by-row strict bit invariance (BOTH Exact FP32 FMA & Fast vpmaddubsw INT8!)
    std::vector<float> y_avx_m16(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_avx_m1(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m16(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m1(static_cast<size_t>(M) * N, 0.0f);
    kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x_f32.data(), K, M, y_avx_m16.data(), N, false, /*exact_fp32=*/true);
    kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x_f32.data(), K, M, y_i8_m16.data(), N, false, /*exact_fp32=*/false);
    for (int m = 0; m < M; ++m) {
      kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K,
                                  x_f32.data() + static_cast<size_t>(m) * K, K, 1,
                                  y_avx_m1.data() + static_cast<size_t>(m) * N, N, false, /*exact_fp32=*/true);
      kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K,
                                  x_f32.data() + static_cast<size_t>(m) * K, K, 1,
                                  y_i8_m1.data() + static_cast<size_t>(m) * N, N, false, /*exact_fp32=*/false);
    }
    float max_batch_invar_diff = 0.0f;
    float max_avx_vs_ref_diff = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      max_batch_invar_diff = std::max(max_batch_invar_diff, std::fabs(y_avx_m16[i] - y_avx_m1[i]));
      max_batch_invar_diff = std::max(max_batch_invar_diff, std::fabs(y_i8_m16[i] - y_i8_m1[i]));
      max_avx_vs_ref_diff = std::max(max_avx_vs_ref_diff, std::fabs(y_avx_m16[i] - y_ref[i]));
    }
    const double cos_avx_i8 = cosine_similarity(y_i8_m16, y_ref);

    // GPU Exact FP32, dp4a, and sm_86 INT8 IMMA Tensor Core (mma.m16n8k32.u8.s8)
    uint8_t* d_w = nullptr;
    uint8_t* d_w_sp = nullptr;
    std::vector<uint8_t> w_sp(w_q.size());
    kern::fitq_sp::pack_fitq_matrix_sp(tp, w_q.data(), rb, w_sp.data(), N, K / 128);
    (void)cudaMalloc(&d_w, w_q.size() + 64);
    (void)cudaMalloc(&d_w_sp, w_sp.size() + 64);
    (void)cudaMemset(d_w + w_q.size(), 0, 64);
    (void)cudaMemset(d_w_sp + w_sp.size(), 0, 64);
    (void)cudaMemcpy(d_w, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_w_sp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);

    float *d_y_sp_m16 = nullptr, *d_y_sp_m1 = nullptr;
    (void)cudaMalloc(&d_y_sp_m16, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMalloc(&d_y_sp_m1, static_cast<size_t>(M) * N * sizeof(float));

    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_exact, N, false, /*exact_fp32=*/true, /*allow_tc=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_dp4a, N, false, /*exact_fp32=*/false, /*allow_tc=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_imma, N, false, /*exact_fp32=*/false, /*allow_tc=*/true, d_x_rot_f16);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_wmma, N, false, /*exact_fp32=*/false, /*allow_tc=*/true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/true);
    // FITQ-SP + Volta m8n8k4 Tensor Core: M=16 (NP=2) vs 16 x M=1 (NP=1) strict batch invariance!
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K, d_x, K, nullptr, nullptr, nullptr,
                                        M, d_y_sp_m16, N, false, false, true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
    for (int m = 0; m < M; ++m) {
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K,
                                          d_x + static_cast<size_t>(m) * K, K, nullptr, nullptr, nullptr,
                                          1, d_y_sp_m1 + static_cast<size_t>(m) * N, N,
                                          false, false, true, d_x_rot_f16 + static_cast<size_t>(m) * K,
                                          /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
    }
    (void)cudaDeviceSynchronize();

    std::vector<float> h_exact(y_ref.size()), h_dp4a(y_ref.size()), h_imma(y_ref.size()), h_wmma(y_ref.size());
    std::vector<float> h_sp_m16(y_ref.size()), h_sp_m1(y_ref.size());
    (void)cudaMemcpy(h_exact.data(), d_y_exact, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_dp4a.data(), d_y_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_imma.data(), d_y_imma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_wmma.data(), d_y_wmma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp_m16.data(), d_y_sp_m16, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp_m1.data(), d_y_sp_m1, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaFree(d_w);
    (void)cudaFree(d_w_sp);
    (void)cudaFree(d_y_sp_m16);
    (void)cudaFree(d_y_sp_m1);

    float max_gpu_exact_diff = 0.0f;
    float max_sp_vs_ref_diff = 0.0f;
    float max_sp_invar_diff = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      max_gpu_exact_diff = std::max(max_gpu_exact_diff, std::fabs(h_exact[i] - y_ref[i]));
      max_sp_vs_ref_diff = std::max(max_sp_vs_ref_diff, std::fabs(h_sp_m16[i] - y_ref[i]));
      max_sp_invar_diff = std::max(max_sp_invar_diff, std::fabs(h_sp_m16[i] - h_sp_m1[i]));
    }
    const double cos_tc = cosine_similarity(h_imma, y_ref);
    const double cos_wmma = cosine_similarity(h_wmma, y_ref);
    const double cos_sp = cosine_similarity(h_sp_m16, y_ref);

    const bool ok = (rc == 0) &&
                    (sqnr >= min_sqnr[ti]) &&
                    (max_batch_invar_diff == 0.0f) &&
                    (max_avx_vs_ref_diff < 1e-4f) &&
                    (cos_avx_i8 > 0.99992) &&
                    (max_gpu_exact_diff < 1e-4f) &&
                    (cos_tc > 0.99992) &&
                    (cos_wmma > 0.999995) &&
                    (cos_sp > 0.999995) &&
                    (max_sp_invar_diff == 0.0f);
    if (!ok) ++failures;
    std::printf(" [%s] %-10s SQNR=%5.2f dB | FITQ-SP-m8n8k4 cos=%.7f (err=%.1e, M1/M16_diff=%.1e) | TC cos=%.7f\n",
                ok ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                sqnr, cos_sp, max_sp_vs_ref_diff, max_sp_invar_diff, cos_tc);
  }

  // Also test M = 140 Strip-Unpacked Prefill Tensor Core (`k_wmma_gemm_f16_sm70` 128x128x32 & `k_imma_gemm_u8_sm86` 64x64)!
  {
    const int M_pf = 140;  // Non-multiple of 128 & 64 to exercise boundary predicates + multi-strip unpacking!
    std::vector<float> x_pf(static_cast<size_t>(M_pf) * K);
    for (float& v : x_pf) v = nd(rng) * 5.0f;
    const size_t rb = vx::quant::row_bytes(62, K);
    std::vector<uint8_t> w_q(static_cast<size_t>(N) * rb);
    double sqnr = 0.0;
    (void)fitq128_encode_f32(device, 62, w_f32.data(), (N * K) / 128, w_q.data(), &sqnr);

    std::vector<uint8_t> w_sp(w_q.size());
    kern::fitq_sp::pack_fitq_matrix_sp(62, w_q.data(), rb, w_sp.data(), N, K / 128);

    float *dx64 = nullptr, *dy64 = nullptr, *dy64_wmma = nullptr;
    __half* dxr64 = nullptr;
    kern::gpu::FitqAct128* dxq64 = nullptr;
    uint8_t *dw64 = nullptr, *dw64_sp = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_b = static_cast<size_t>(K) * sizeof(__half) * 128;
    (void)cudaMalloc(&dx64, x_pf.size() * sizeof(float));
    (void)cudaMalloc(&dy64, static_cast<size_t>(M_pf) * N * sizeof(float));
    (void)cudaMalloc(&dy64_wmma, static_cast<size_t>(M_pf) * N * sizeof(float));
    (void)cudaMalloc(&dxq64, static_cast<size_t>(M_pf) * (K / 128) * sizeof(kern::gpu::FitqAct128));
    (void)cudaMalloc(&dxr64, x_pf.size() * sizeof(__half));
    (void)cudaMalloc(&dw64, w_q.size() + 64);
    (void)cudaMalloc(&dw64_sp, w_sp.size() + 64);
    (void)cudaMalloc(&d_scratch, scratch_b);
    (void)cudaMemset(dw64 + w_q.size(), 0, 64);
    (void)cudaMemset(dw64_sp + w_sp.size(), 0, 64);
    (void)cudaMemcpy(dx64, x_pf.data(), x_pf.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw64, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw64_sp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);
    kern::gpu::launch_quantize_fitq_act(nullptr, dx64, K, M_pf, K, dxq64, nullptr, nullptr, dxr64);
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64, rb, N, K, dx64, K, dxq64, nullptr, nullptr,
                                        M_pf, dy64, N, false, false, true, dxr64, /*force_wmma_fp16=*/false,
                                        d_scratch, scratch_b, /*fitq_sp=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64_sp, rb, N, K, dx64, K, nullptr, nullptr, nullptr,
                                        M_pf, dy64_wmma, N, false, false, true, dxr64, /*force_wmma_fp16=*/true,
                                        d_scratch, scratch_b, /*fitq_sp=*/true);
    (void)cudaDeviceSynchronize();
    std::vector<float> hy64(static_cast<size_t>(M_pf) * N), hy64_wmma(static_cast<size_t>(M_pf) * N), href64(static_cast<size_t>(M_pf) * N);
    (void)cudaMemcpy(hy64.data(), dy64, hy64.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(hy64_wmma.data(), dy64_wmma, hy64_wmma.size() * sizeof(float), cudaMemcpyDeviceToHost);
    kern::cpu::dense_linear_cpu(62, w_q.data(), rb, 0, N, K, x_pf.data(), K, M_pf, href64.data(), N, false, /*exact_fp32=*/true);
    const double cos64 = cosine_similarity(hy64, href64);
    const double cos64_wmma = cosine_similarity(hy64_wmma, href64);
    const bool ok64 = (cos64 > 0.99992) && (cos64_wmma > 0.999995);
    if (!ok64) ++failures;
    std::printf(" [%s] FITQ-SP Strip-Unpacked Prefill Tensor Core (M=%d): Volta cuBLAS/WMMA-sm70 cos=%.7f | Ampere IMMA cos=%.7f\n",
                ok64 ? "PASS" : "FAIL", M_pf, cos64_wmma, cos64);
    (void)cudaFree(dx64); (void)cudaFree(dy64); (void)cudaFree(dy64_wmma);
    (void)cudaFree(dxq64); (void)cudaFree(dxr64); (void)cudaFree(dw64); (void)cudaFree(dw64_sp); (void)cudaFree(d_scratch);
  }

  (void)cudaFree(d_x); (void)cudaFree(d_y_imma); (void)cudaFree(d_y_wmma); (void)cudaFree(d_y_dp4a);
  (void)cudaFree(d_y_exact); (void)cudaFree(d_xq); (void)cudaFree(d_x_rot); (void)cudaFree(d_x_sum); (void)cudaFree(d_x_rot_f16);

  // ---- Suite 2: End-to-End Heterogeneous Gemma-4-Topology 3-Way Hybrid + SWA Ring Wrap + B=16 Speculative Tree ----
  {
    // 4 layers: L0, L1 Local SWA (window=8, D=256), L2, L3 Global Unified K==V (D=512, p-RoPE=128), GeGLU, 4-Norm, QK-Norm!
    // n_ff = 1536 (12 FITQ-128 blocks -> forced 3-Way split: 4 VRAM blocks + 4 PCIe DMA blocks + 4 CPU AVX2 blocks!)
    auto synth = ref::make_synthetic_gemma4_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                 /*fitq_type=*/62, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan forced_plan{};
    forced_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      forced_plan.layers[l].layer_idx = l;
      forced_plan.layers[l].attn_in_vram = true;
      forced_plan.layers[l].total_ffn_blocks128 = 12;
      forced_plan.layers[l].vram_ffn_blocks128 = 4;  // 512 neurons Static GPU VRAM
      forced_plan.layers[l].dma_ffn_blocks128 = 4;   // 512 neurons Async PCIe Ping-Pong H2D DMA
      forced_plan.layers[l].cpu_ffn_blocks128 = 4;   // 512 neurons Multi-Core 8-Wide AVX2 Zero-Copy
    }

    // 2a) Golden CPU FP32 vs v0.2 3-Way Hybrid Engine (INT8 KV + Dual-NUMA vpmaddubsw INT8-AVX2 + Exact Gemma-4 v_norm/layer_scalar!)
    ref::GoldenCpuReference golden(synth, 128, /*kv_int8=*/true);
    engine::EngineConfig ecfg;
    ecfg.device = device;
    ecfg.max_context = 128;
    ecfg.cpu_threads = 4;
    ecfg.exact_fp32_fitq = false;  // Fast INT8 IMMA / dp4a + vpmaddubsw INT8-AVX2 + INT8 KV mode!
    ecfg.allow_imma = true;
    engine::HybridDenseEngine eng(synth, forced_plan, ecfg);

    const std::vector<int32_t> seq_tokens = {
        3, 17, 42, 9, 17, 42, 9, 88, 17, 42, 9, 88, 5, 19, 23, 64, 17, 42, 9, 88, 5, 19, 101, 77
    };
    double max_kl = 0.0;
    int greedy_matches = 0;
    std::vector<float> ref_logits(256), hyb_logits(256);
    for (size_t t = 0; t < seq_tokens.size(); ++t) {
      golden.forward_token(seq_tokens[t], ref_logits.data());
      const int32_t hyb_top = eng.decode_one(seq_tokens[t], hyb_logits.data());
      const int32_t ref_top = static_cast<int32_t>(
          std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
      if (hyb_top == ref_top) ++greedy_matches;
      max_kl = std::max(max_kl, kl_divergence_logits(ref_logits.data(), hyb_logits.data(), 256));
    }
    const bool ok_gold = (max_kl < 1.5e-3) && (greedy_matches >= static_cast<int>(seq_tokens.size()) - 1);
    if (!ok_gold) ++failures;
    std::printf(" [%s] 3-Way Hybrid Gemma-4 (SWA Ring Wrap + Global K==V + p-RoPE + 4-Norm + GeGLU): max_KL=%.2e, greedy=%d/%zu\n",
                ok_gold ? "PASS" : "FAIL", max_kl, greedy_matches, seq_tokens.size());

    // 2b) Chunked Prefill (M=24 > 16 -> triggers double-buffered H2D streaming of CPU FFN slab into Volta WMMA / Ampere IMMA!)
    eng.reset_kv();
    std::vector<float> pf_logits(256);
    const int32_t pf_top = eng.prefill(seq_tokens, pf_logits.data());
    const double pf_kl = kl_divergence_logits(hyb_logits.data(), pf_logits.data(), 256);
    const double pf_gold_kl = kl_divergence_logits(ref_logits.data(), pf_logits.data(), 256);
    const int32_t seq_top = static_cast<int32_t>(
        std::max_element(hyb_logits.begin(), hyb_logits.end()) - hyb_logits.begin());
    const bool ok_pf = (pf_kl < 5e-4) && (pf_gold_kl < 1e-3) && (pf_top == seq_top);
    if (!ok_pf) ++failures;
    std::printf(" [%s] Double-Buffered H2D + Tensor-Core Prefill Parity: KL=%.2e (gold=%.2e), top1=%d (expected %d)\n",
                ok_pf ? "PASS" : "FAIL", pf_kl, pf_gold_kl, pf_top, seq_top);

    // 2b-2) VRAM-Gated GeGLU Router + Transposed W_down^T Sparse Mode (`skip_ratio = 0.0` lossless & `0.45` sparse!)
    plan::SplitPlan router_plan = forced_plan;
    router_plan.opts.cpu_geglu_skip_ratio = 0.0;  // First verify transposed W_down^T + VRAM Gate Router at 0% skip!
    for (auto& lp : router_plan.layers) lp.cpu_gate_in_vram = true;
    engine::HybridDenseEngine eng_router(synth, router_plan, ecfg);
    std::vector<float> router_logits(256);
    int32_t router_top = 0;
    for (int32_t tk : seq_tokens) router_top = eng_router.decode_one(tk, router_logits.data());
    const double router_kl = kl_divergence_logits(hyb_logits.data(), router_logits.data(), 256);
    const bool ok_router = (router_kl < 1.5e-3) && (router_top == seq_top);
    if (!ok_router) ++failures;
    std::printf(" [%s] VRAM-Gated GeGLU Router + Transposed W_down^T Parity: KL=%.2e, top1=%d (expected %d)\n",
                ok_router ? "PASS" : "FAIL", router_kl, router_top, seq_top);

    // 2c) Strict Speculative Tree B=16 Invariance (`exact_fp32_fitq = true` guarantees 0 batch-size quantization drift,
    //     and we also check default fast IMMA/dp4a mode!)
    engine::EngineConfig exact_cfg = ecfg;
    exact_cfg.exact_fp32_fitq = true;
    engine::HybridDenseEngine eng_exact(synth, forced_plan, exact_cfg);

    // Pure M=1 greedy sequence of 20 tokens
    const std::vector<int32_t> prompt = {7, 14, 21, 28, 14, 21, 28, 35, 14, 21};
    eng_exact.reset_kv();
    std::vector<int32_t> ar_out;
    int32_t cur = eng_exact.prefill(prompt, nullptr);
    ar_out.push_back(cur);
    while (ar_out.size() < 20) {
      cur = eng_exact.decode_one(cur, nullptr);
      ar_out.push_back(cur);
    }

    // Companion all-VRAM drafter (self-copy or smaller model) + SuffixTree B=16 verification!
    plan::SplitPlan all_vram_plan = forced_plan;
    for (auto& lp : all_vram_plan.layers) {
      lp.vram_ffn_blocks128 = 12;
      lp.dma_ffn_blocks128 = 0;
      lp.cpu_ffn_blocks128 = 0;
    }
    engine::HybridDenseEngine drafter_vram(synth, all_vram_plan, exact_cfg);

    spec::SpecConfig scfg;
    scfg.window_size = 16;
    scfg.draft_chain_len = 6;
    scfg.temperature = 0.0f;
    const auto spec_res = spec::generate_speculative(eng_exact, &drafter_vram, prompt, 20, -1, scfg);

    int mismatches = 0;
    for (size_t i = 0; i < ar_out.size(); ++i) {
      if (i >= spec_res.tokens.size() || ar_out[i] != spec_res.tokens[i]) ++mismatches;
    }
    const bool ok_spec = (mismatches == 0) && (spec_res.mean_tau() > 4.0);
    if (!ok_spec) ++failures;
    std::printf(" [%s] Speculative Tree B=16 Lossless Verification: invariance_mismatches=%d/%zu, E[tau]=%.2f (%llu rounds)\n",
                ok_spec ? "PASS" : "FAIL", mismatches, ar_out.size(), spec_res.mean_tau(),
                static_cast<unsigned long long>(spec_res.rounds));
  }

  // ---- Suite 3: End-to-End Muse Glimmer 1.5 Topology (embed_norm + Sigmoid Attn Gate + QK-Scale 3.87 + NoPE + Volta WMMA-sm70) ----
  {
    auto muse = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                      /*fitq_type=*/61, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan v100_plan{};
    v100_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      v100_plan.layers[l].layer_idx = l;
      v100_plan.layers[l].attn_in_vram = true;
      v100_plan.layers[l].total_ffn_blocks128 = 12;
      v100_plan.layers[l].vram_ffn_blocks128 = 12;  // 100% Full-VRAM like V100 16GB!
      v100_plan.layers[l].dma_ffn_blocks128 = 0;
      v100_plan.layers[l].cpu_ffn_blocks128 = 0;
    }

    ref::GoldenCpuReference muse_golden(muse, 128, /*kv_int8=*/true);
    engine::EngineConfig mcfg;
    mcfg.device = device;
    mcfg.max_context = 128;
    mcfg.allow_imma = true;
    mcfg.force_wmma_fp16 = true;  // Force Volta sm_70 FP16 WMMA Tensor Core execution!
    engine::HybridDenseEngine muse_eng(muse, v100_plan, mcfg);

    const std::vector<int32_t> m_toks = {5, 18, 33, 64, 18, 33, 64, 91, 12, 77, 18, 33, 64, 91, 105, 44, 19, 82, 7, 61};
    double max_m_kl = 0.0;
    int m_greedy_ok = 0;
    std::vector<float> m_ref_l(256), m_gpu_l(256);
    for (int32_t tk : m_toks) {
      muse_golden.forward_token(tk, m_ref_l.data());
      const int32_t g_top = muse_eng.decode_one(tk, m_gpu_l.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(m_ref_l.begin(), m_ref_l.end()) - m_ref_l.begin());
      if (g_top == r_top) ++m_greedy_ok;
      max_m_kl = std::max(max_m_kl, kl_divergence_logits(m_ref_l.data(), m_gpu_l.data(), 256));
    }

    // Verify M=20 prefill via Volta sm_70 FP16 WMMA Tensor Core (`MTILE=64`) against exact Golden CPU FP32 & M=1 dp4a!
    muse_eng.reset_kv();
    std::vector<float> m_pf_l(256);
    const int32_t m_pf_top = muse_eng.prefill(m_toks, m_pf_l.data());
    const int32_t m_ref_last_top = static_cast<int32_t>(std::max_element(m_ref_l.begin(), m_ref_l.end()) - m_ref_l.begin());
    const double m_pf_vs_gold_kl = kl_divergence_logits(m_ref_l.data(), m_pf_l.data(), 256);
    const double m_pf_vs_dp4a_kl = kl_divergence_logits(m_gpu_l.data(), m_pf_l.data(), 256);

    const bool ok_muse = (max_m_kl < 1.5e-3) &&
                         (m_greedy_ok >= static_cast<int>(m_toks.size()) - 1) &&
                         (m_pf_vs_gold_kl < 2e-4) &&
                         (m_pf_vs_dp4a_kl < 1.5e-3) &&
                         (m_pf_top == m_ref_last_top);

    // Also verify Volta FITQ-SP m8n8k4 M=1 Pure AR vs B=16 Speculative Tree strict bit-invariance on Muse-Glimmer!
    muse_eng.reset_kv();
    std::vector<int32_t> muse_ar;
    int32_t mc = muse_eng.prefill(m_toks, nullptr);
    muse_ar.push_back(mc);
    while (muse_ar.size() < 16) {
      mc = muse_eng.decode_one(mc, nullptr);
      muse_ar.push_back(mc);
    }
    engine::HybridDenseEngine muse_drafter(muse, v100_plan, mcfg);
    spec::SpecConfig mscfg;
    mscfg.window_size = 16;
    mscfg.draft_chain_len = 7;
    mscfg.temperature = 0.0f;
    const auto mspec_res = spec::generate_speculative(muse_eng, &muse_drafter, m_toks, 16, -1, mscfg);
    int m_spec_mm = 0;
    for (size_t i = 0; i < muse_ar.size(); ++i) {
      if (i >= mspec_res.tokens.size() || muse_ar[i] != mspec_res.tokens[i]) ++m_spec_mm;
    }
    const bool ok_muse_all = ok_muse && (m_spec_mm == 0);
    if (!ok_muse_all) ++failures;
    std::printf(" [%s] Muse Glimmer 1.5 + Volta FITQ-SP m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e, pf_KL=%.2e, spec_mm=%d/%zu\n",
                ok_muse_all ? "PASS" : "FAIL", max_m_kl, m_pf_vs_gold_kl, m_spec_mm, muse_ar.size());
  }

  // ---- Suite 4: Native Volta `sm_70` `VTQ 1.0` (`VTQ_T2..VTQ_T5`, Quadpair m8n8k4 + Non-Mult-8 Tail + Strip-Unpack + Muse SpecTree) ----
  {
    const int N_vtq = 131;  // Exercises both 8-row Quadpair super-tiles (0..127) AND canonical 3-row tail (128..130)!
    const int K_vtq = 512;
    const int M_vtq = 16;
    std::vector<float> vw_f32(static_cast<size_t>(N_vtq) * K_vtq);
    std::vector<float> vx_f32(static_cast<size_t>(M_vtq) * K_vtq);
    for (float& v : vw_f32) v = nd(rng);
    for (float& v : vx_f32) v = nd(rng) * 8.0f;

    float *dv_x = nullptr, *dv_x_rot = nullptr, *dv_y_exact = nullptr, *dv_y_dp4a = nullptr, *dv_y_qp_m16 = nullptr, *dv_y_qp_m1 = nullptr;
    __half* dv_x_rot_f16 = nullptr;
    kern::gpu::FitqAct128* dv_xq = nullptr;
    (void)cudaMalloc(&dv_x, vx_f32.size() * sizeof(float));
    (void)cudaMalloc(&dv_x_rot, vx_f32.size() * sizeof(float));
    (void)cudaMalloc(&dv_x_rot_f16, vx_f32.size() * sizeof(__half));
    (void)cudaMalloc(&dv_xq, static_cast<size_t>(M_vtq) * (K_vtq / 128) * sizeof(kern::gpu::FitqAct128));
    (void)cudaMalloc(&dv_y_exact, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_dp4a, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_qp_m16, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_qp_m1, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMemcpy(dv_x, vx_f32.data(), vx_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
    kern::gpu::launch_quantize_fitq_act(nullptr, dv_x, K_vtq, M_vtq, K_vtq, dv_xq, dv_x_rot, nullptr, dv_x_rot_f16, /*vtq_r64=*/true);

    const uint32_t vtq_types[6] = {64, 65, 66, 67, 68, 69};
    const double vtq_min_sqnr[6] = {10.0, 12.5, 15.8, 18.8, 21.8, 27.5};

    for (int ti = 0; ti < 6; ++ti) {
      const uint32_t tp = vtq_types[ti];
      const size_t rb = vx::quant::row_bytes(tp, K_vtq);
      std::vector<uint8_t> w_q(static_cast<size_t>(N_vtq) * rb);
      double sqnr = 0.0;
      const int rc = vtq128_encode_f32(device, static_cast<int>(tp), vw_f32.data(), (N_vtq * K_vtq) / 128, w_q.data(), &sqnr);

      std::vector<float> y_ref(static_cast<size_t>(M_vtq) * N_vtq, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_vtq));
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int m = 0; m < M_vtq; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_vtq; ++k) acc += static_cast<double>(row_deq[k]) * vx_f32[static_cast<size_t>(m) * K_vtq + k];
          y_ref[static_cast<size_t>(m) * N_vtq + r] = static_cast<float>(acc);
        }
      }

      std::vector<uint8_t> w_qp(w_q.size());
      kern::vtq_gpu::pack_vtq_qp(tp, w_q.data(), N_vtq, rb, w_qp.data(), K_vtq / 128);

      uint8_t *dw_canon = nullptr, *dw_qp = nullptr;
      (void)cudaMalloc(&dw_canon, w_q.size() + 64);
      (void)cudaMalloc(&dw_qp, w_qp.size() + 64);
      (void)cudaMemset(dw_canon + w_q.size(), 0, 64);
      (void)cudaMemset(dw_qp + w_qp.size(), 0, 64);
      (void)cudaMemcpy(dw_canon, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dw_qp, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice);

      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, dv_x_rot, nullptr,
                                          M_vtq, dv_y_exact, N_vtq, false, /*exact_fp32=*/true, /*allow_tc=*/false,
                                          nullptr, false, nullptr, 0, /*fitq_sp=*/true);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_canon, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, nullptr, nullptr,
                                          M_vtq, dv_y_dp4a, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/false,
                                          nullptr, false, nullptr, 0, /*fitq_sp=*/false);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, nullptr, nullptr, nullptr,
                                          M_vtq, dv_y_qp_m16, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          dv_x_rot_f16, /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      // Check M=2..8 vs M=16 strict HMMA.884 batch invariance (`0.0f` diff) AND M=1 power-cool HFMA2 fast path (`cos > 0.999995`):
      float* dv_y_qp_m2 = nullptr;
      (void)cudaMalloc(&dv_y_qp_m2, y_ref.size() * sizeof(float));
      for (int m = 0; m < M_vtq; m += 2) {
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq,
                                            dv_x + static_cast<size_t>(m) * K_vtq, K_vtq, nullptr, nullptr, nullptr,
                                            2, dv_y_qp_m2 + static_cast<size_t>(m) * N_vtq, N_vtq,
                                            false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                            dv_x_rot_f16 + static_cast<size_t>(m) * K_vtq,
                                            /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      }
      for (int m = 0; m < M_vtq; ++m) {
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq,
                                            dv_x + static_cast<size_t>(m) * K_vtq, K_vtq, nullptr, nullptr, nullptr,
                                            1, dv_y_qp_m1 + static_cast<size_t>(m) * N_vtq, N_vtq,
                                            false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                            dv_x_rot_f16 + static_cast<size_t>(m) * K_vtq,
                                            /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      }
      // Verify GPU VTQ batch embedding dequant (`launch_dequant_vtq_rows_f32`) vs CPU `dequant_row`:
      float* dv_emb_gpu = nullptr;
      (void)cudaMalloc(&dv_emb_gpu, static_cast<size_t>(N_vtq) * K_vtq * sizeof(float));
      (void)kern::vtq_gpu::launch_dequant_vtq_rows_f32(nullptr, tp, dw_canon, N_vtq, K_vtq, 1.5f, dv_emb_gpu);
      (void)cudaDeviceSynchronize();

      std::vector<float> h_exact(y_ref.size()), h_dp4a(y_ref.size()), h_qp_m16(y_ref.size()),
          h_qp_m2(y_ref.size()), h_qp_m1(y_ref.size()), h_emb_gpu(static_cast<size_t>(N_vtq) * K_vtq);
      (void)cudaMemcpy(h_exact.data(), dv_y_exact, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_dp4a.data(), dv_y_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m16.data(), dv_y_qp_m16, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m2.data(), dv_y_qp_m2, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m1.data(), dv_y_qp_m1, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_emb_gpu.data(), dv_emb_gpu, h_emb_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaFree(dv_y_qp_m2);
      (void)cudaFree(dv_emb_gpu);
      (void)cudaFree(dw_canon);
      (void)cudaFree(dw_qp);

      float max_emb_diff = 0.0f;
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int k = 0; k < K_vtq; ++k) {
          max_emb_diff = std::max(max_emb_diff, std::fabs(h_emb_gpu[static_cast<size_t>(r) * K_vtq + k] - row_deq[k] * 1.5f));
        }
      }

      float max_exact_diff = 0.0f, max_qp_vs_ref = 0.0f, max_qp_m2_invar = 0.0f;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        max_exact_diff = std::max(max_exact_diff, std::fabs(h_exact[i] - y_ref[i]));
        max_qp_vs_ref = std::max(max_qp_vs_ref, std::fabs(h_qp_m16[i] - y_ref[i]));
        max_qp_m2_invar = std::max(max_qp_m2_invar, std::fabs(h_qp_m16[i] - h_qp_m2[i]));
      }
      const double cos_qp = cosine_similarity(h_qp_m16, y_ref);
      const double cos_m1 = cosine_similarity(h_qp_m1, y_ref);
      const double cos_dp4a = cosine_similarity(h_dp4a, y_ref);
      const bool ok_v = (rc == 0) &&
                        (sqnr >= vtq_min_sqnr[ti]) &&
                        (max_exact_diff < 1e-4f) &&
                        (max_emb_diff < 1e-5f) &&
                        (cos_qp > 0.999995) &&
                        (cos_m1 > 0.999995) &&
                        (cos_dp4a > 0.99992) &&
                        (max_qp_m2_invar == 0.0f);
      if (!ok_v) ++failures;
      std::printf(" [%s] %-10s SQNR=%5.2f dB | QP-m8n8k4 cos=%.7f (M2/M16=%.1e) | M1-f16dot cos=%.7f | gpu_deq=%.1e | dp4a=%.7f\n",
                  ok_v ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                  sqnr, cos_qp, max_qp_m2_invar, cos_m1, max_emb_diff, cos_dp4a);
    }

    // M = 140 VTQ-QP Strip-Unpacked Prefill Tensor Core (`k_unpack_vtq_strip_f16` + cuBLAS/WMMA-sm70, N = 131 non-mult-8!):
    {
      const int M_pf = 140;
      std::vector<float> x_pf(static_cast<size_t>(M_pf) * K_vtq);
      for (float& v : x_pf) v = nd(rng) * 5.0f;
      const size_t rb = vx::quant::row_bytes(68, K_vtq);
      std::vector<uint8_t> w_q(static_cast<size_t>(N_vtq) * rb), w_qp(static_cast<size_t>(N_vtq) * rb);
      double sqnr = 0.0;
      (void)vtq128_encode_f32(device, 68, vw_f32.data(), (N_vtq * K_vtq) / 128, w_q.data(), &sqnr);
      kern::vtq_gpu::pack_vtq_qp(68, w_q.data(), N_vtq, rb, w_qp.data(), K_vtq / 128);

      std::vector<float> y_ref_pf(static_cast<size_t>(M_pf) * N_vtq, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_vtq));
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(68, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int m = 0; m < M_pf; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_vtq; ++k) acc += static_cast<double>(row_deq[k]) * x_pf[static_cast<size_t>(m) * K_vtq + k];
          y_ref_pf[static_cast<size_t>(m) * N_vtq + r] = static_cast<float>(acc);
        }
      }

      float *dx_pf = nullptr, *dy_pf = nullptr;
      __half* dxr_pf = nullptr;
      uint8_t* dw_qp_pf = nullptr;
      void* d_scratch = nullptr;
      const size_t scratch_b = static_cast<size_t>(K_vtq) * sizeof(__half) * 128;  // Forces 2 strips (128 + 3 tail rows!)
      (void)cudaMalloc(&dx_pf, x_pf.size() * sizeof(float));
      (void)cudaMalloc(&dy_pf, y_ref_pf.size() * sizeof(float));
      (void)cudaMalloc(&dxr_pf, x_pf.size() * sizeof(__half));
      (void)cudaMalloc(&dw_qp_pf, w_qp.size() + 64);
      (void)cudaMalloc(&d_scratch, scratch_b);
      (void)cudaMemset(dw_qp_pf + w_qp.size(), 0, 64);
      (void)cudaMemcpy(dx_pf, x_pf.data(), x_pf.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dw_qp_pf, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice);
      kern::gpu::launch_quantize_fitq_act(nullptr, dx_pf, K_vtq, M_pf, K_vtq, nullptr, nullptr, nullptr, dxr_pf, /*vtq_r64=*/true);
      kern::gpu::launch_dense_linear_cuda(nullptr, 68, dw_qp_pf, rb, N_vtq, K_vtq, dx_pf, K_vtq, nullptr, nullptr, nullptr,
                                          M_pf, dy_pf, N_vtq, false, false, true, dxr_pf, /*force_wmma_fp16=*/true,
                                          d_scratch, scratch_b, /*fitq_sp=*/true);
      (void)cudaDeviceSynchronize();
      std::vector<float> hy_pf(y_ref_pf.size());
      (void)cudaMemcpy(hy_pf.data(), dy_pf, hy_pf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      const double cos_pf = cosine_similarity(hy_pf, y_ref_pf);
      const bool ok_vpf = (cos_pf > 0.999995);
      if (!ok_vpf) ++failures;
      std::printf(" [%s] VTQ-QP Strip-Unpacked Prefill Tensor Core (M=%d, N=%d): Volta cuBLAS/WMMA-sm70 cos=%.7f\n",
                  ok_vpf ? "PASS" : "FAIL", M_pf, N_vtq, cos_pf);
      (void)cudaFree(dx_pf); (void)cudaFree(dy_pf); (void)cudaFree(dxr_pf); (void)cudaFree(dw_qp_pf); (void)cudaFree(d_scratch);
    }

    (void)cudaFree(dv_x); (void)cudaFree(dv_x_rot); (void)cudaFree(dv_x_rot_f16); (void)cudaFree(dv_xq);
    (void)cudaFree(dv_y_exact); (void)cudaFree(dv_y_dp4a); (void)cudaFree(dv_y_qp_m16); (void)cudaFree(dv_y_qp_m1);

    // End-to-End Muse Glimmer 1.5 All-`VTQ_T4` (`4.125 bpw`) Golden Parity + Prefill + B=16 SpecTree Invariance:
    auto muse_vtq = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                          /*fitq_type=*/68, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan vtq_plan{};
    vtq_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      vtq_plan.layers[l].layer_idx = l;
      vtq_plan.layers[l].attn_in_vram = true;
      vtq_plan.layers[l].total_ffn_blocks128 = 12;
      vtq_plan.layers[l].vram_ffn_blocks128 = 12;
    }
    ref::GoldenCpuReference vtq_golden(muse_vtq, 128, /*kv_int8=*/true);
    engine::EngineConfig vcfg;
    vcfg.device = device;
    vcfg.max_context = 128;
    vcfg.allow_imma = true;
    vcfg.force_wmma_fp16 = true;
    engine::HybridDenseEngine vtq_eng(muse_vtq, vtq_plan, vcfg);

    const std::vector<int32_t> v_toks = {5, 18, 33, 64, 18, 33, 64, 91, 12, 77, 18, 33, 64, 91, 105, 44, 19, 82, 7, 61};
    double max_v_kl = 0.0;
    int v_greedy_ok = 0;
    std::vector<float> v_ref_l(256), v_gpu_l(256);
    for (int32_t tk : v_toks) {
      vtq_golden.forward_token(tk, v_ref_l.data());
      const int32_t g_top = vtq_eng.decode_one(tk, v_gpu_l.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(v_ref_l.begin(), v_ref_l.end()) - v_ref_l.begin());
      if (g_top == r_top) ++v_greedy_ok;
      max_v_kl = std::max(max_v_kl, kl_divergence_logits(v_ref_l.data(), v_gpu_l.data(), 256));
    }
    vtq_eng.reset_kv();
    std::vector<float> v_pf_l(256);
    const int32_t v_pf_top = vtq_eng.prefill(v_toks, v_pf_l.data());
    const int32_t v_ref_last_top = static_cast<int32_t>(std::max_element(v_ref_l.begin(), v_ref_l.end()) - v_ref_l.begin());
    const double v_pf_kl = kl_divergence_logits(v_ref_l.data(), v_pf_l.data(), 256);

    vtq_eng.reset_kv();
    std::vector<int32_t> vtq_ar;
    int32_t vc = vtq_eng.prefill(v_toks, nullptr);
    vtq_ar.push_back(vc);
    while (vtq_ar.size() < 16) {
      vc = vtq_eng.decode_one(vc, nullptr);
      vtq_ar.push_back(vc);
    }
    engine::HybridDenseEngine vtq_drafter(muse_vtq, vtq_plan, vcfg);
    spec::SpecConfig vscfg;
    vscfg.window_size = 16;
    vscfg.draft_chain_len = 7;
    vscfg.temperature = 0.0f;
    const auto vspec_res = spec::generate_speculative(vtq_eng, &vtq_drafter, v_toks, 16, -1, vscfg);
    int v_spec_mm = 0;
    for (size_t i = 0; i < vtq_ar.size(); ++i) {
      if (i >= vspec_res.tokens.size() || vtq_ar[i] != vspec_res.tokens[i]) ++v_spec_mm;
    }
    const bool ok_vtq_muse = (max_v_kl < 1.5e-3) &&
                             (v_greedy_ok >= static_cast<int>(v_toks.size()) - 1) &&
                             (v_pf_kl < 2e-4) &&
                             (v_pf_top == v_ref_last_top) &&
                             (v_spec_mm == 0);
    if (!ok_vtq_muse) ++failures;
    std::printf(" [%s] Muse Glimmer 1.5 + Volta VTQ_T4 Quadpair m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e, pf_KL=%.2e, spec_mm=%d/%zu\n",
                ok_vtq_muse ? "PASS" : "FAIL", max_v_kl, v_pf_kl, v_spec_mm, vtq_ar.size());

    // Regression Test for Global-KV Multi-Branch Commit Race (`k_commit_kv_all_layers`, accepted_nodes = {0, 2, 3, 4} & {0, 4, 5, 6}):
    {
      const std::vector<int32_t> path1 = {11, 22, 33, 44};
      const std::vector<int32_t> path2 = {55, 66, 77, 88};
      const std::vector<int32_t> probe = {99, 101, 102, 103};

      // Reference 1: contiguous linear M=8 tree commits `{0, 1, 2, 3}` (same `m8n8k4` kernel -> exact 0.0 KL parity!).
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      engine::TreeWindow ref_tw1;
      ref_tw1.tokens = {path1[0], path1[1], path1[2], path1[3], 1, 2, 3, 4};
      ref_tw1.parent = {-1,       0,        1,        2,        0, 0, 0, 0};
      std::vector<int32_t> ref_am(8);
      vtq_eng.evaluate_tree(ref_tw1, ref_am.data(), nullptr, nullptr);
      const std::array<int32_t, 4> ref_acc = {0, 1, 2, 3};
      vtq_eng.commit_tree_path(ref_acc);
      engine::TreeWindow ref_tw2;
      ref_tw2.tokens = {path2[0], path2[1], path2[2], path2[3], 7, 8, 9, 10};
      ref_tw2.parent = {-1,       0,        1,        2,        0, 0, 0, 0};
      vtq_eng.evaluate_tree(ref_tw2, ref_am.data(), nullptr, nullptr);
      vtq_eng.commit_tree_path(ref_acc);
      std::vector<float> ref_tree_logits(probe.size() * 256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], ref_tree_logits.data() + i * 256);
      }

      // Reference 2: sequential `decode_one` (`m1` kernel -> cross-kernel KL < 1e-4).
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      for (int32_t tk : path1) (void)vtq_eng.decode_one(tk, nullptr);
      for (int32_t tk : path2) (void)vtq_eng.decode_one(tk, nullptr);
      std::vector<float> ref_seq_logits(probe.size() * 256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], ref_seq_logits.data() + i * 256);
      }

      // Test: multi-branch tree commit with non-contiguous Global-KV indices `{0, 2, 3, 4}` then `{0, 4, 5, 6}`:
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      engine::TreeWindow tw1;
      tw1.tokens = {path1[0], 1, path1[1], path1[2], path1[3], 2, 3, 4};
      tw1.parent = {-1,       0, 0,        2,        3,        1, 0, 6};
      std::vector<int32_t> am1(tw1.tokens.size());
      vtq_eng.evaluate_tree(tw1, am1.data(), nullptr, nullptr);
      const std::array<int32_t, 4> acc1 = {0, 2, 3, 4};
      vtq_eng.commit_tree_path(acc1);

      engine::TreeWindow tw2;
      tw2.tokens = {path2[0], 7, 8, 9, path2[1], path2[2], path2[3], 10};
      tw2.parent = {-1,       0, 1, 2, 0,        4,        5,        0};
      std::vector<int32_t> am2(tw2.tokens.size());
      vtq_eng.evaluate_tree(tw2, am2.data(), nullptr, nullptr);
      const std::array<int32_t, 4> acc2 = {0, 4, 5, 6};
      vtq_eng.commit_tree_path(acc2);

      double max_tree_kl = 0.0, max_seq_kl = 0.0;
      std::vector<float> test_l(256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], test_l.data());
        max_tree_kl = std::max(max_tree_kl,
                               kl_divergence_logits(ref_tree_logits.data() + i * 256, test_l.data(), 256));
        max_seq_kl = std::max(max_seq_kl,
                              kl_divergence_logits(ref_seq_logits.data() + i * 256, test_l.data(), 256));
      }
      const bool ok_commit = (max_tree_kl < 1e-5) && (max_seq_kl < 1e-4);
      if (!ok_commit) ++failures;
      std::printf(" [%s] Global-KV Multi-Branch Commit Race Regression ({0,2,3,4}+{0,4,5,6}): tree_KL=%.2e, seq_KL=%.2e\n",
                  ok_commit ? "PASS" : "FAIL", max_tree_kl, max_seq_kl);
    }

    // GPU Zero-Full-Vocab-D2H Top-20 (`launch_logit_softcap_and_topk20`) Bit-Exact Parity Check (`M=4, V=202048`):
    {
      const int M_tk = 4;
      const int V_tk = 202048;
      std::vector<float> h_log(static_cast<size_t>(M_tk) * V_tk);
      for (float& v : h_log) v = nd(rng) * 3.0f;
      // Inject exact tie pair to verify ascending token-ID tie-breaking!
      h_log[1234] = 25.0f;
      h_log[99999] = 25.0f;
      float *d_log = nullptr, *d_s1v = nullptr, *d_ov = nullptr;
      int32_t *d_s1i = nullptr, *d_oi = nullptr, *d_am = nullptr;
      (void)cudaMalloc(&d_log, h_log.size() * sizeof(float));
      (void)cudaMalloc(&d_s1v, static_cast<size_t>(M_tk) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float));
      (void)cudaMalloc(&d_s1i, static_cast<size_t>(M_tk) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t));
      (void)cudaMalloc(&d_ov, static_cast<size_t>(M_tk) * kern::gpu::kTopK20 * sizeof(float));
      (void)cudaMalloc(&d_oi, static_cast<size_t>(M_tk) * kern::gpu::kTopK20 * sizeof(int32_t));
      (void)cudaMalloc(&d_am, static_cast<size_t>(M_tk) * sizeof(int32_t));
      (void)cudaMemcpy(d_log, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::gpu::launch_logit_softcap_and_topk20(nullptr, d_log, M_tk, V_tk, /*softcap=*/30.0f, /*mult=*/0.8f,
                                                 /*need_scaled_logits=*/false, d_s1v, d_s1i, d_ov, d_oi, d_am);
      (void)cudaDeviceSynchronize();
      std::vector<float> h_ov(static_cast<size_t>(M_tk) * kern::gpu::kTopK20);
      std::vector<int32_t> h_oi(static_cast<size_t>(M_tk) * kern::gpu::kTopK20);
      std::vector<int32_t> h_am(static_cast<size_t>(M_tk));
      (void)cudaMemcpy(h_ov.data(), d_ov, h_ov.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_oi.data(), d_oi, h_oi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_am.data(), d_am, h_am.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaFree(d_log); (void)cudaFree(d_s1v); (void)cudaFree(d_s1i);
      (void)cudaFree(d_ov); (void)cudaFree(d_oi); (void)cudaFree(d_am);

      int tk_mismatches = 0;
      float tk_max_vdiff = 0.0f;
      for (int m = 0; m < M_tk; ++m) {
        std::vector<std::pair<float, int32_t>> ref_row(static_cast<size_t>(V_tk));
        for (int i = 0; i < V_tk; ++i) {
          float v = h_log[static_cast<size_t>(m) * V_tk + i] * 0.8f;
          v = 30.0f * std::tanh(v / 30.0f);
          ref_row[static_cast<size_t>(i)] = {v, i};
        }
        std::partial_sort(ref_row.begin(), ref_row.begin() + kern::gpu::kTopK20, ref_row.end(),
                          [](const auto& a, const auto& b) {
                            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                          });
        if (h_am[static_cast<size_t>(m)] != ref_row[0].second) ++tk_mismatches;
        for (int k = 0; k < kern::gpu::kTopK20; ++k) {
          const int32_t gi = h_oi[static_cast<size_t>(m) * kern::gpu::kTopK20 + k];
          const float gv = h_ov[static_cast<size_t>(m) * kern::gpu::kTopK20 + k];
          if (gi != ref_row[static_cast<size_t>(k)].second) ++tk_mismatches;
          tk_max_vdiff = std::max(tk_max_vdiff, std::fabs(gv - ref_row[static_cast<size_t>(k)].first));
        }
      }
      const bool ok_tk = (tk_mismatches == 0) && (tk_max_vdiff < 1e-5f);
      if (!ok_tk) ++failures;
      std::printf(" [%s] GPU Top-20 Relaxed Verifier (M=%d, V=%d, softcap=30, ties): id_mm=%d/84, max_vdiff=%.1e\n",
                  ok_tk ? "PASS" : "FAIL", M_tk, V_tk, tk_mismatches, tk_max_vdiff);
    }
  }

  // ---- Suite 6: 2-GPU NVLink / P2P Tensor-Parallel (TP=2) Exact Parity vs 1-GPU ----
  if (tp_peer_device >= 0) {
    auto run_tp2_parity = [&](const char* label, const ref::RawDenseWeights& rw, engine::TpLinkMode link_mode,
                              bool exact_fp32, std::vector<float>* out_tree_logits = nullptr,
                              bool* out_p2p_active = nullptr) {
      const int V = rw.spec.n_vocab;
      plan::HardwareEnvelope hw1 = plan::make_preset_card("v100-16g");
      plan::PlanOptions po1;
      po1.max_context = 512;
      po1.spec_window_m = 16;
      po1.kv_fp8_or_q8 = !exact_fp32;
      po1.drafter_vram_bytes = 0;
      const auto sp1 = plan::build_split_plan(rw.spec, hw1, po1);

      plan::PlanOptions po2 = po1;
      po2.tp_world = 2;
      po2.tp_nvlink = (link_mode != engine::TpLinkMode::Host);
      po2.tp_keep_full_head_on_rank0 = true;
      const auto sp2 = plan::build_split_plan(rw.spec, hw1, po2);

      engine::EngineConfig c1;
      c1.device = device;
      c1.max_context = 512;
      c1.exact_fp32_fitq = exact_fp32;

      engine::EngineConfig c2 = c1;
      c2.tp_devices = {device, tp_peer_device};
      c2.tp_link_mode = link_mode;
      c2.tp_force_host_link = (link_mode == engine::TpLinkMode::Host);
      c2.keep_full_head_on_rank0 = true;

      engine::HybridDenseEngine eng1(rw, sp1, c1);
      engine::HybridDenseEngine eng2(rw, sp2, c2);
      if (out_p2p_active) *out_p2p_active = eng2.tp_p2p_active();

      const std::array<int32_t, 2> tap_layers = {0, std::max(0, rw.spec.n_layer - 1)};
      eng1.configure_target_taps(tap_layers);
      eng2.configure_target_taps(tap_layers);

      // 1) Prefill M=140 (exercises Bulk P2P AllReduce + FlashPrefill + SWA ring wrap)
      std::vector<int32_t> pf_toks(140);
      for (size_t i = 0; i < pf_toks.size(); ++i) pf_toks[i] = static_cast<int32_t>((i * 7 + 3) % V);
      std::vector<float> pf_l1(static_cast<size_t>(V)), pf_l2(static_cast<size_t>(V));
      const int32_t pf_n1 = eng1.prefill(pf_toks, pf_l1.data());
      const int32_t pf_n2 = eng2.prefill(pf_toks, pf_l2.data());
      const double pf_kl = kl_divergence_logits(pf_l1.data(), pf_l2.data(), V);
      const double pf_cos = cosine_similarity(pf_l1, pf_l2);

      // Verify immediate post-prefill Rank 0 vs Rank 1 DFlash tap bit-exact symmetry across all 140 prefill tokens!
      int pf_rank_tap_mm = 0;
      {
        const size_t pf_tap_elems = pf_toks.size() * static_cast<size_t>(eng1.tap_concat_dim());
        std::vector<uint16_t> pf_t0(pf_tap_elems), pf_t1(pf_tap_elems);
        (void)cudaSetDevice(device);
        (void)cudaMemcpy(pf_t0.data(), eng2.tap_buffer_bf16_rank(0), pf_tap_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        (void)cudaSetDevice(tp_peer_device);
        (void)cudaMemcpy(pf_t1.data(), eng2.tap_buffer_bf16_rank(1), pf_tap_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        (void)cudaSetDevice(device);
        for (size_t i = 0; i < pf_tap_elems; ++i) {
          if (pf_t0[i] != pf_t1[i]) ++pf_rank_tap_mm;
        }
      }

      // 2) Decode M=1 x 4 steps (exercises eager + CUDA Graph capture + CUDA Graph replay + LL16 NVLink)
      double max_dec_kl = 0.0;
      double min_dec_cos = 1.0;
      int dec_am_mm = 0;
      int shard_self_mm = 0;
      auto argmax_ref = [&](const float* row) -> int32_t {
        int32_t best = 0;
        for (int i = 1; i < V; ++i) {
          if (row[i] > row[best]) best = i;
        }
        return best;
      };
      if (pf_n2 != argmax_ref(pf_l2.data())) ++shard_self_mm;

      int32_t cur1 = pf_n1, cur2 = pf_n2;
      std::vector<float> d_l1(static_cast<size_t>(V)), d_l2(static_cast<size_t>(V));
      for (int s = 0; s < 4; ++s) {
        const int32_t tk = (s == 0) ? cur1 : static_cast<int32_t>((s * 19 + 5) % V);
        cur1 = eng1.decode_one(tk, d_l1.data());
        cur2 = eng2.decode_one(tk, d_l2.data());
        max_dec_kl = std::max(max_dec_kl, kl_divergence_logits(d_l1.data(), d_l2.data(), V));
        min_dec_cos = std::min(min_dec_cos, cosine_similarity(d_l1, d_l2));
        if (cur1 != cur2) ++dec_am_mm;
        if (cur2 != argmax_ref(d_l2.data())) ++shard_self_mm;
      }

      // 3) SpecTree M=16 x 3 rounds (eager + capture + replay) + Sharded Top-20 + Commit + Post-Commit Parity
      engine::TreeWindow tw;
      tw.tokens = {cur1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
      tw.parent = {-1,   0, 1, 2, 3, 0, 5, 6, 1, 8,  0,  10, 2,  12, 5,  14};
      std::vector<int32_t> am1(16), am2(16);
      std::vector<engine::Top20Row> tk1(16), tk2(16);
      std::vector<float> tr_l1(16 * static_cast<size_t>(V)), tr_l2(16 * static_cast<size_t>(V));
      double max_tree_kl = 0.0;
      double min_tree_cos = 1.0;
      int tree_am_mm = 0;
      int top20_mm = 0;
      for (int round = 0; round < 3; ++round) {
        eng1.evaluate_tree(tw, am1.data(), tr_l1.data(), tk1.data());
        eng2.evaluate_tree(tw, am2.data(), tr_l2.data(), tk2.data());
        for (int m = 0; m < 16; ++m) {
          const float* row1 = tr_l1.data() + static_cast<size_t>(m) * V;
          const float* row2 = tr_l2.data() + static_cast<size_t>(m) * V;
          max_tree_kl = std::max(max_tree_kl, kl_divergence_logits(row1, row2, V));
          std::vector<float> v1(row1, row1 + V), v2(row2, row2 + V);
          min_tree_cos = std::min(min_tree_cos, cosine_similarity(v1, v2));
          if (am1[static_cast<size_t>(m)] != am2[static_cast<size_t>(m)]) ++tree_am_mm;
          for (int k = 0; k < 5; ++k) {
            if (tk1[static_cast<size_t>(m)].ids[k] != tk2[static_cast<size_t>(m)].ids[k]) ++top20_mm;
          }
          // Exact self-consistency of TP=2 sharded argmax & Top-20 merge against TP=2 logits:
          std::vector<std::pair<float, int32_t>> sorted_ref(static_cast<size_t>(V));
          for (int i = 0; i < V; ++i) sorted_ref[static_cast<size_t>(i)] = {row2[i], i};
          std::partial_sort(sorted_ref.begin(), sorted_ref.begin() + engine::Top20Row::kK, sorted_ref.end(),
                            [](const auto& a, const auto& b) {
                              return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                            });
          if (am2[static_cast<size_t>(m)] != sorted_ref[0].second) ++shard_self_mm;
          for (int k = 0; k < engine::Top20Row::kK; ++k) {
            if (tk2[static_cast<size_t>(m)].ids[k] != sorted_ref[static_cast<size_t>(k)].second) ++shard_self_mm;
          }
        }
        const std::array<int32_t, 3> acc = {0, 5, 6};
        eng1.commit_tree_path(acc);
        eng2.commit_tree_path(acc);
        tw.tokens[0] = am1[6];
      }
      if (out_tree_logits) *out_tree_logits = tr_l2;

      // 4) Verify DFlash tap buffers on BOTH Rank 0 AND Rank 1 match 1-GPU & are bit-exact identical across ranks!
      const size_t tap_elems = 16ull * static_cast<size_t>(eng1.tap_concat_dim());
      std::vector<uint16_t> h_tap1(tap_elems), h_tap2_r0(tap_elems), h_tap2_r1(tap_elems);
      (void)cudaSetDevice(device);
      (void)cudaMemcpy(h_tap1.data(), eng1.tap_buffer_bf16(), tap_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_tap2_r0.data(), eng2.tap_buffer_bf16_rank(0), tap_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
      (void)cudaSetDevice(tp_peer_device);
      (void)cudaMemcpy(h_tap2_r1.data(), eng2.tap_buffer_bf16_rank(1), tap_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
      (void)cudaSetDevice(device);
      int rank_tap_mm = 0;
      for (size_t i = 0; i < tap_elems; ++i) {
        if (h_tap2_r0[i] != h_tap2_r1[i]) ++rank_tap_mm;
      }
      std::vector<float> ft1(tap_elems), ft2(tap_elems);
      for (size_t i = 0; i < tap_elems; ++i) {
        uint32_t u1 = static_cast<uint32_t>(h_tap1[i]) << 16;
        uint32_t u2 = static_cast<uint32_t>(h_tap2_r0[i]) << 16;
        std::memcpy(&ft1[i], &u1, 4);
        std::memcpy(&ft2[i], &u2, 4);
      }
      const double tap_cos = cosine_similarity(ft1, ft2);

      const double min_logit_cos = std::min({pf_cos, min_dec_cos, min_tree_cos});
      const bool ok_exact = (!exact_fp32) ||
                            ((pf_n1 == pf_n2) && (pf_kl < 1e-6) && (max_dec_kl < 1e-6) && (max_tree_kl < 1e-6) &&
                             (dec_am_mm == 0) && (tree_am_mm == 0) && (top20_mm == 0) &&
                             (min_logit_cos > 0.99999) && (tap_cos > 0.999995));
      const bool ok = ok_exact && (shard_self_mm == 0) && (pf_rank_tap_mm == 0) && (rank_tap_mm == 0) &&
                      (pf_kl < 1e-4) && (max_dec_kl < 1e-4) && (max_tree_kl < 1e-4) &&
                      (min_logit_cos > 0.999) && (tap_cos > 0.9995) && (eng2.tp_world() == 2);
      if (!ok) ++failures;
      std::printf(" [%s] TP=2 (%d,%d %s) %-22s | pf_KL=%.1e dec_KL=%.1e tree_KL=%.1e | cos=%.5f self_mm=%d tap_cos=%.6f pf_r0r1=%d r0r1_mm=%d\n",
                  ok ? "PASS" : "FAIL", device, tp_peer_device,
                  eng2.tp_p2p_active() ? "NVLink/P2P" : "Host-LL8",
                  label, pf_kl, max_dec_kl, max_tree_kl, min_logit_cos, shard_self_mm, tap_cos, pf_rank_tap_mm, rank_tap_mm);
    };

    const auto rw_muse_vtq = ref::make_synthetic_muse_glimmer_fitq(
        4, 512, 1024, 256, static_cast<uint32_t>(vx::GgmlType::VTQ_T4), 16, true);
    std::vector<float> tr_exact_p2p, tr_exact_host;
    bool exact_p2p_active = false;
    run_tp2_parity("Muse-VTQ_T4-Exact", rw_muse_vtq, tp_link_mode, /*exact_fp32=*/true, &tr_exact_p2p, &exact_p2p_active);
    std::vector<float> tr_p2p, tr_host;
    bool tc_p2p_active = false;
    run_tp2_parity("Muse-VTQ_T4-TC+Q8KV", rw_muse_vtq, tp_link_mode, /*exact_fp32=*/false, &tr_p2p, &tc_p2p_active);
    if (tp_link_mode != engine::TpLinkMode::Host) {
      if (exact_p2p_active && tc_p2p_active) {
        run_tp2_parity("Muse-VTQ_T4-Host-Exact", rw_muse_vtq, engine::TpLinkMode::Host, /*exact_fp32=*/true, &tr_exact_host);
        float exact_max_diff = 0.0f;
        double exact_kl = 0.0;
        const int V_m = rw_muse_vtq.spec.n_vocab;
        for (size_t i = 0; i < tr_exact_p2p.size() && i < tr_exact_host.size(); ++i) {
          exact_max_diff = std::max(exact_max_diff, std::fabs(tr_exact_p2p[i] - tr_exact_host[i]));
        }
        for (int m = 0; m < 16; ++m) {
          exact_kl = std::max(exact_kl, kl_divergence_logits(tr_exact_p2p.data() + static_cast<size_t>(m) * V_m,
                                                             tr_exact_host.data() + static_cast<size_t>(m) * V_m, V_m));
        }
        const bool exact_link_ok = (tr_exact_p2p.size() == tr_exact_host.size()) && (exact_max_diff < 1e-4f) && (exact_kl < 1e-8);
        if (!exact_link_ok) ++failures;
        std::printf(" [%s] TP=2 Exact NVLink-LL16 vs Host-LL8 Comm Parity: max_diff=%.1e max_KL=%.1e\n",
                    exact_link_ok ? "PASS" : "FAIL", exact_max_diff, exact_kl);

        run_tp2_parity("Muse-VTQ_T4-Host-LL8", rw_muse_vtq, engine::TpLinkMode::Host, /*exact_fp32=*/false, &tr_host);
        double tc_link_kl = 0.0;
        for (int m = 0; m < 16; ++m) {
          tc_link_kl = std::max(tc_link_kl, kl_divergence_logits(tr_p2p.data() + static_cast<size_t>(m) * V_m,
                                                                 tr_host.data() + static_cast<size_t>(m) * V_m, V_m));
        }
        const double tc_link_cos = cosine_similarity(tr_p2p, tr_host);
        const bool tc_link_ok = (tr_p2p.size() == tr_host.size()) && (tc_link_kl < 1e-4) && (tc_link_cos > 0.9995);
        if (!tc_link_ok) ++failures;
        std::printf(" [%s] TP=2 TC+Q8KV NVLink-F16 vs Host-FP32 Comm Parity: max_KL=%.1e cos=%.6f\n",
                    tc_link_ok ? "PASS" : "FAIL", tc_link_kl, tc_link_cos);
      } else {
        std::printf(" [SKIP] TP=2 NVLink-LL16 vs Host-LL8 Comm Parity: P2P/NVLink unavailable in auto mode (fell back to Host-LL8)\n");
      }
    }

    const auto rw_gemma_fq = ref::make_synthetic_gemma4_fitq(
        4, 512, 1024, 256, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 16, true);
    run_tp2_parity("Gemma4-FITQ_T4-Exact", rw_gemma_fq, tp_link_mode, /*exact_fp32=*/true);
    run_tp2_parity("Gemma4-FITQ_T4-TC+Q8KV", rw_gemma_fq, tp_link_mode, /*exact_fp32=*/false);
  }

  std::printf("================================================================================\n");
  std::printf(" kcheck summary: %d failure(s)\n", failures);
  std::printf("================================================================================\n");
  return failures == 0 ? 0 : 1;
}

}  // namespace axd::cli
