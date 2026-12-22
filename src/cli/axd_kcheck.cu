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
  std::vector<int> devs = {device};
  if (tp_peer_device >= 0) devs.push_back(tp_peer_device);
  return run_gpu_kcheck(devs, tp_link_mode);
}

int run_gpu_kcheck(const std::vector<int>& devices_in, engine::TpLinkMode tp_link_mode) {
  if (devices_in.empty() || (devices_in.size() != 1 && devices_in.size() != 2 && devices_in.size() != 4)) {
    std::fprintf(stderr, "[FAIL] run_gpu_kcheck: expected 1, 2, or 4 devices (got %zu)\n", devices_in.size());
    return 1;
  }
  const int device = devices_in[0];
  const int tp_world_req = static_cast<int>(devices_in.size());
  const bool run_tp = (tp_world_req == 2 || tp_world_req == 4);
  std::string tp_devs_csv;
  for (size_t i = 0; i < devices_in.size(); ++i) {
    if (i > 0) tp_devs_csv += ",";
    tp_devs_csv += std::to_string(devices_in[i]);
  }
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
    // Use M=2 linear HMMA.884 path as greedy reference (matches QP-m8n8k4 M=16 bit-for-bit, avoiding M=1 HFMA2 near-tie flips).
    while (vtq_ar.size() < 16) {
      engine::TreeWindow tw1;
      tw1.tokens = {vc, 0};
      tw1.parent = {-1, 0};
      int32_t am2[2] = {};
      vtq_eng.evaluate_tree(tw1, am2, nullptr, nullptr);
      const std::array<int32_t, 1> acc1 = {0};
      vtq_eng.commit_tree_path(acc1);
      vc = am2[0];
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

  // ---- Suite 6: Multi-GPU (TP=2 / TP=4) NVLink TORQ / PCIe-P2P LL8 / Host-LL8 Exact Parity vs 1-GPU ----
  if (run_tp) {
    auto transport_name = [](engine::TpCommTransport tr) -> const char* {
      switch (tr) {
        case engine::TpCommTransport::NvLinkTorq: return "NVLink-TORQ";
        case engine::TpCommTransport::PcieP2pLl8: return "PCIe-P2P-LL8";
        case engine::TpCommTransport::HostMailboxLl8:
        default: return "Host-LL8";
      }
    };
    auto run_tp_parity = [&](const char* label, const ref::RawDenseWeights& rw, engine::TpLinkMode link_mode,
                             bool exact_fp32, std::vector<float>* out_tree_logits = nullptr,
                             bool* out_p2p_active = nullptr,
                             engine::TpCommTransport* out_transport = nullptr) {
      const int V = rw.spec.n_vocab;
      plan::HardwareEnvelope hw1 = plan::make_preset_card("v100-16g");
      plan::PlanOptions po1;
      po1.max_context = 512;
      po1.spec_window_m = 16;
      po1.kv_fp8_or_q8 = !exact_fp32;
      po1.drafter_vram_bytes = 0;
      const auto sp1 = plan::build_split_plan(rw.spec, hw1, po1);

      plan::PlanOptions po2 = po1;
      po2.tp_world = tp_world_req;
      po2.tp_nvlink = (link_mode != engine::TpLinkMode::Host && link_mode != engine::TpLinkMode::PcieP2P);
      po2.tp_keep_full_head_on_rank0 = true;
      const auto sp2 = plan::build_split_plan(rw.spec, hw1, po2);

      engine::EngineConfig c1;
      c1.device = device;
      c1.max_context = 512;
      c1.exact_fp32_fitq = exact_fp32;

      engine::EngineConfig c2 = c1;
      c2.tp_devices = devices_in;
      c2.tp_link_mode = link_mode;
      c2.tp_force_host_link = (link_mode == engine::TpLinkMode::Host);
      c2.keep_full_head_on_rank0 = true;

      engine::HybridDenseEngine eng1(rw, sp1, c1);
      engine::HybridDenseEngine eng2(rw, sp2, c2);
      if (out_p2p_active) *out_p2p_active = eng2.tp_p2p_active();
      if (out_transport) *out_transport = eng2.tp_transport();

      const std::array<int32_t, 2> tap_layers = {0, std::max(0, rw.spec.n_layer - 1)};
      eng1.configure_target_taps(tap_layers);
      eng2.configure_target_taps(tap_layers);

      // 1) Prefill M=140 (exercises Bulk P2P / AVX2-F16C Host AllReduce + FlashPrefill + SWA ring wrap)
      std::vector<int32_t> pf_toks(140);
      for (size_t i = 0; i < pf_toks.size(); ++i) pf_toks[i] = static_cast<int32_t>((i * 7 + 3) % V);
      std::vector<float> pf_l1(static_cast<size_t>(V)), pf_l2(static_cast<size_t>(V));
      const int32_t pf_n1 = eng1.prefill(pf_toks, pf_l1.data());
      const int32_t pf_n2 = eng2.prefill(pf_toks, pf_l2.data());
      const double pf_kl = kl_divergence_logits(pf_l1.data(), pf_l2.data(), V);
      const double pf_cos = cosine_similarity(pf_l1, pf_l2);

      // Verify immediate post-prefill ALL-rank DFlash tap bit-exact symmetry across all 140 prefill tokens!
      int pf_rank_tap_mm = 0;
      {
        const size_t pf_tap_elems = pf_toks.size() * static_cast<size_t>(eng1.tap_concat_dim());
        std::vector<uint16_t> pf_t0(pf_tap_elems), pf_tr(pf_tap_elems);
        (void)cudaSetDevice(devices_in[0]);
        (void)cudaMemcpy(pf_t0.data(), eng2.tap_buffer_bf16_rank(0), pf_tap_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        for (int r = 1; r < tp_world_req; ++r) {
          (void)cudaSetDevice(devices_in[static_cast<size_t>(r)]);
          (void)cudaMemcpy(pf_tr.data(), eng2.tap_buffer_bf16_rank(r), pf_tap_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
          for (size_t i = 0; i < pf_tap_elems; ++i) {
            if (pf_t0[i] != pf_tr[i]) ++pf_rank_tap_mm;
          }
        }
        (void)cudaSetDevice(device);
      }

      // 2) Decode M=1 x 4 steps (exercises eager + CUDA Graph capture + CUDA Graph replay + TORQ / LL8)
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

      // 4) Verify DFlash tap buffers on ALL `W` ranks match 1-GPU & are bit-exact identical across ranks!
      const size_t tap_elems = 16ull * static_cast<size_t>(eng1.tap_concat_dim());
      std::vector<uint16_t> h_tap1(tap_elems), h_tap2_r0(tap_elems), h_tap2_rr(tap_elems);
      (void)cudaSetDevice(devices_in[0]);
      (void)cudaMemcpy(h_tap1.data(), eng1.tap_buffer_bf16(), tap_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_tap2_r0.data(), eng2.tap_buffer_bf16_rank(0), tap_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
      int rank_tap_mm = 0;
      for (int r = 1; r < tp_world_req; ++r) {
        (void)cudaSetDevice(devices_in[static_cast<size_t>(r)]);
        (void)cudaMemcpy(h_tap2_rr.data(), eng2.tap_buffer_bf16_rank(r), tap_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < tap_elems; ++i) {
          if (h_tap2_r0[i] != h_tap2_rr[i]) ++rank_tap_mm;
        }
      }
      (void)cudaSetDevice(device);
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
      const double tc_cos_floor = (!exact_fp32 && tp_world_req >= 4) ? 0.998 : 0.999;
      const bool ok = ok_exact && (shard_self_mm == 0) && (pf_rank_tap_mm == 0) && (rank_tap_mm == 0) &&
                      (pf_kl < 1e-4) && (max_dec_kl < 1e-4) && (max_tree_kl < 1e-4) &&
                      (min_logit_cos > tc_cos_floor) && (tap_cos > 0.9995) && (eng2.tp_world() == tp_world_req);
      if (!ok) ++failures;
      std::printf(" [%s] TP=%d (%s %s) %-22s | pf_KL=%.1e dec_KL=%.1e tree_KL=%.1e | cos=%.5f self_mm=%d tap_cos=%.6f pf_rk_mm=%d rk_mm=%d\n",
                  ok ? "PASS" : "FAIL", tp_world_req, tp_devs_csv.c_str(),
                  transport_name(eng2.tp_transport()),
                  label, pf_kl, max_dec_kl, max_tree_kl, min_logit_cos, shard_self_mm, tap_cos, pf_rank_tap_mm, rank_tap_mm);
    };

    const auto rw_muse_vtq = ref::make_synthetic_muse_glimmer_fitq(
        4, 512, 1024, 256, static_cast<uint32_t>(vx::GgmlType::VTQ_T4), 16, true);
    std::vector<float> tr_exact_p2p, tr_exact_host;
    bool exact_p2p_active = false;
    engine::TpCommTransport exact_tr = engine::TpCommTransport::HostMailboxLl8;
    run_tp_parity("Muse-VTQ_T4-Exact", rw_muse_vtq, tp_link_mode, /*exact_fp32=*/true, &tr_exact_p2p, &exact_p2p_active, &exact_tr);
    std::vector<float> tr_p2p, tr_host;
    bool tc_p2p_active = false;
    engine::TpCommTransport tc_tr = engine::TpCommTransport::HostMailboxLl8;
    run_tp_parity("Muse-VTQ_T4-TC+Q8KV", rw_muse_vtq, tp_link_mode, /*exact_fp32=*/false, &tr_p2p, &tc_p2p_active, &tc_tr);
    if (tp_link_mode != engine::TpLinkMode::Host) {
      if (exact_p2p_active && tc_p2p_active) {
        run_tp_parity("Muse-VTQ_T4-Host-Exact", rw_muse_vtq, engine::TpLinkMode::Host, /*exact_fp32=*/true, &tr_exact_host);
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
        std::printf(" [%s] TP=%d Exact %s vs Host-LL8 Comm Parity: max_diff=%.1e max_KL=%.1e\n",
                    exact_link_ok ? "PASS" : "FAIL", tp_world_req, transport_name(exact_tr), exact_max_diff, exact_kl);

        run_tp_parity("Muse-VTQ_T4-Host-LL8", rw_muse_vtq, engine::TpLinkMode::Host, /*exact_fp32=*/false, &tr_host);
        double tc_link_kl = 0.0;
        for (int m = 0; m < 16; ++m) {
          tc_link_kl = std::max(tc_link_kl, kl_divergence_logits(tr_p2p.data() + static_cast<size_t>(m) * V_m,
                                                                 tr_host.data() + static_cast<size_t>(m) * V_m, V_m));
        }
        const double tc_link_cos = cosine_similarity(tr_p2p, tr_host);
        const bool tc_link_ok = (tr_p2p.size() == tr_host.size()) && (tc_link_kl < 1e-4) && (tc_link_cos > 0.9995);
        if (!tc_link_ok) ++failures;
        std::printf(" [%s] TP=%d TC+Q8KV %s vs Host-LL8 Comm Parity: max_KL=%.1e cos=%.6f\n",
                    tc_link_ok ? "PASS" : "FAIL", tp_world_req, transport_name(tc_tr), tc_link_kl, tc_link_cos);
      } else {
        std::printf(" [SKIP] TP=%d P2P vs Host-LL8 Comm Parity: P2P unavailable in auto mode (fell back to Host-LL8)\n", tp_world_req);
      }
    }

    const int gemma_embd = (tp_world_req == 4) ? 1024 : 512;
    const auto rw_gemma_fq = ref::make_synthetic_gemma4_fitq(
        4, gemma_embd, 1024, 256, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 16, true);
    run_tp_parity("Gemma4-FITQ_T4-Exact", rw_gemma_fq, tp_link_mode, /*exact_fp32=*/true);
    run_tp_parity("Gemma4-FITQ_T4-TC+Q8KV", rw_gemma_fq, tp_link_mode, /*exact_fp32=*/false);
  }

  // ---- Suite 7: Multi-Slot KV Isolation & Continuous Batching (`prefill_slot` + `decode_batch`) Parity ----
  {
    auto run_multislot_parity = [&](const char* label,
                                    const ref::RawDenseWeights& rw,
                                    bool use_tp2,
                                    bool exact_fp32) {
      constexpr int kSlots = 4;
      constexpr int kSteps = 6;
      const int V = rw.spec.n_vocab;
      plan::HardwareEnvelope hw1 = plan::make_preset_card("v100-16g");

      plan::PlanOptions po_ref;
      po_ref.max_context = 256;
      po_ref.max_slots = 1;
      po_ref.spec_window_m = 16;
      po_ref.kv_fp8_or_q8 = !exact_fp32;
      po_ref.drafter_vram_bytes = 0;
      const auto sp_ref = plan::build_split_plan(rw.spec, hw1, po_ref);

      plan::PlanOptions po_bat = po_ref;
      po_bat.max_slots = kSlots;
      if (use_tp2) {
        po_bat.tp_world = tp_world_req;
        po_bat.tp_nvlink = (tp_link_mode != engine::TpLinkMode::Host && tp_link_mode != engine::TpLinkMode::PcieP2P);
      }
      const auto sp_bat = plan::build_split_plan(rw.spec, hw1, po_bat);

      engine::EngineConfig c_ref;
      c_ref.device = device;
      c_ref.max_context = 256;
      c_ref.max_slots = 1;
      c_ref.exact_fp32_fitq = exact_fp32;

      engine::EngineConfig c_bat = c_ref;
      c_bat.max_slots = kSlots;
      if (use_tp2) {
        c_bat.tp_devices = devices_in;
        c_bat.tp_link_mode = tp_link_mode;
        c_bat.tp_force_host_link = (tp_link_mode == engine::TpLinkMode::Host);
      }

      engine::HybridDenseEngine eng_ref(rw, sp_ref, c_ref);
      engine::HybridDenseEngine eng_bat(rw, sp_bat, c_bat);

      // Four distinct prompts crossing chunk<=16, chunk>16, and SWA sliding_window wrap-around!
      const std::array<int, kSlots> p_lens = {13, 37, 64, 95};
      std::array<std::vector<int32_t>, kSlots> prompts;
      std::array<std::vector<int32_t>, kSlots> step_in_toks;
      for (int s = 0; s < kSlots; ++s) {
        prompts[static_cast<size_t>(s)].resize(static_cast<size_t>(p_lens[static_cast<size_t>(s)]));
        for (int i = 0; i < p_lens[static_cast<size_t>(s)]; ++i) {
          prompts[static_cast<size_t>(s)][static_cast<size_t>(i)] = static_cast<int32_t>((i * (s * 5 + 3) + s * 17 + 1) % V);
        }
        step_in_toks[static_cast<size_t>(s)].resize(kSteps);
        for (int st = 0; st < kSteps; ++st) {
          step_in_toks[static_cast<size_t>(s)][static_cast<size_t>(st)] = static_cast<int32_t>((st * 29 + s * 41 + 7) % V);
        }
      }

      // Ground truth: 4 independent single-slot runs on `eng_ref`.
      std::array<std::vector<float>, kSlots> ref_pf_logits;
      std::array<int32_t, kSlots> ref_pf_am{};
      std::array<std::array<std::vector<float>, kSteps>, kSlots> ref_dec_logits;
      std::array<std::array<int32_t, kSteps>, kSlots> ref_dec_am{};
      for (int s = 0; s < kSlots; ++s) {
        eng_ref.reset_kv();
        ref_pf_logits[static_cast<size_t>(s)].resize(static_cast<size_t>(V));
        ref_pf_am[static_cast<size_t>(s)] =
            eng_ref.prefill(prompts[static_cast<size_t>(s)], ref_pf_logits[static_cast<size_t>(s)].data());
        for (int st = 0; st < kSteps; ++st) {
          ref_dec_logits[static_cast<size_t>(s)][static_cast<size_t>(st)].resize(static_cast<size_t>(V));
          ref_dec_am[static_cast<size_t>(s)][static_cast<size_t>(st)] = eng_ref.decode_one(
              step_in_toks[static_cast<size_t>(s)][static_cast<size_t>(st)],
              ref_dec_logits[static_cast<size_t>(s)][static_cast<size_t>(st)].data());
        }
      }

      // Multi-slot prefill + dynamic continuous batching (`B=4` eager, permuted `B=4` capture, staggered `B=2`, `B=4` replay!)
      double max_pf_kl = 0.0;
      double max_dec_kl = 0.0;
      double min_cos = 1.0;
      int am_mm = 0;
      std::vector<float> tmp_l(static_cast<size_t>(kSlots) * static_cast<size_t>(V));
      std::vector<int32_t> tmp_am(static_cast<size_t>(kSlots), 0);

      for (int s = 0; s < kSlots; ++s) {
        const int32_t got_am = eng_bat.prefill_slot(s, prompts[static_cast<size_t>(s)], tmp_l.data());
        max_pf_kl = std::max(max_pf_kl, kl_divergence_logits(ref_pf_logits[static_cast<size_t>(s)].data(), tmp_l.data(), V));
        std::vector<float> got_v(tmp_l.begin(), tmp_l.begin() + V);
        min_cos = std::min(min_cos, cosine_similarity(ref_pf_logits[static_cast<size_t>(s)], got_v));
        if (got_am != ref_pf_am[static_cast<size_t>(s)]) ++am_mm;
      }

      std::array<int, kSlots> cur_step = {0, 0, 0, 0};
      auto run_wave = [&](std::initializer_list<int> slots) {
        std::vector<engine::BatchDecodeItem> items;
        items.reserve(slots.size());
        for (int s : slots) {
          items.push_back(engine::BatchDecodeItem{
              s, step_in_toks[static_cast<size_t>(s)][static_cast<size_t>(cur_step[static_cast<size_t>(s)])]});
        }
        eng_bat.decode_batch(items, tmp_am.data(), tmp_l.data());
        for (size_t i = 0; i < items.size(); ++i) {
          const int s = items[i].slot_id;
          const int st = cur_step[static_cast<size_t>(s)]++;
          const float* got_row = tmp_l.data() + i * static_cast<size_t>(V);
          const auto& ref_row = ref_dec_logits[static_cast<size_t>(s)][static_cast<size_t>(st)];
          max_dec_kl = std::max(max_dec_kl, kl_divergence_logits(ref_row.data(), got_row, V));
          std::vector<float> got_v(got_row, got_row + V);
          min_cos = std::min(min_cos, cosine_similarity(ref_row, got_v));
          if (tmp_am[i] != ref_dec_am[static_cast<size_t>(s)][static_cast<size_t>(st)]) ++am_mm;
        }
      };

      run_wave({0, 1, 2, 3});  // step 0: all 4 (eager)
      run_wave({3, 1, 0, 2});  // step 1: permuted slot order (CUDA Graph capture!)
      run_wave({0, 2});        // step 2: partial active batch B=2 (slots 1 & 3 untouched!)
      run_wave({1, 3});        // step 2: catch up slots 1 & 3 (B=2 replay!)
      run_wave({0, 1, 2, 3});  // step 3: B=4 replay
      run_wave({2, 0, 3, 1});  // step 4: B=4 permuted replay
      run_wave({0, 1, 2, 3});  // step 5: B=4 replay

      // Also verify mid-flight `reset_kv_slot(2)` + re-`prefill_slot(2)` preserves slot 2 exact parity!
      eng_bat.reset_kv_slot(2);
      const int32_t re_am = eng_bat.prefill_slot(2, prompts[2], tmp_l.data());
      max_pf_kl = std::max(max_pf_kl, kl_divergence_logits(ref_pf_logits[2].data(), tmp_l.data(), V));
      if (re_am != ref_pf_am[2]) ++am_mm;

      const bool ok_exact = (!exact_fp32) || ((max_pf_kl < 1e-6) && (max_dec_kl < 1e-6) && (am_mm == 0));
      const double ms_cos_floor = (!exact_fp32 && use_tp2 && tp_world_req >= 4) ? 0.998 : 0.999;
      const bool ok = ok_exact && (max_pf_kl < 1e-4) && (max_dec_kl < 1e-4) && (min_cos > ms_cos_floor) &&
                      (eng_bat.max_slots() == kSlots);
      if (!ok) ++failures;
      std::printf(" [%s] Multi-Slot (%s, 4 slots) %-22s | pf_KL=%.1e dec_KL=%.1e | cos=%.5f am_mm=%d\n",
                  ok ? "PASS" : "FAIL", use_tp2 ? (tp_world_req == 4 ? "TP=4" : "TP=2") : "1-GPU", label,
                  max_pf_kl, max_dec_kl, min_cos, am_mm);
    };

    const int ms_gemma_embd = (tp_world_req == 4) ? 1024 : 512;
    const auto rw_ms_muse = ref::make_synthetic_muse_glimmer_fitq(
        4, 512, 1024, 256, static_cast<uint32_t>(vx::GgmlType::VTQ_T4), 16, true);
    const auto rw_ms_gemma = ref::make_synthetic_gemma4_fitq(
        4, ms_gemma_embd, 1024, 256, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 16, true);
    run_multislot_parity("Muse-VTQ_T4-Exact", rw_ms_muse, /*use_tp2=*/false, /*exact_fp32=*/true);
    run_multislot_parity("Muse-VTQ_T4-TC+Q8KV", rw_ms_muse, /*use_tp2=*/false, /*exact_fp32=*/false);
    run_multislot_parity("Gemma4-SWA-TC+Q8KV", rw_ms_gemma, /*use_tp2=*/false, /*exact_fp32=*/false);
    if (run_tp) {
      run_multislot_parity("Muse-VTQ_T4-Exact", rw_ms_muse, /*use_tp2=*/true, /*exact_fp32=*/true);
      run_multislot_parity("Muse-VTQ_T4-TC+Q8KV", rw_ms_muse, /*use_tp2=*/true, /*exact_fp32=*/false);
      run_multislot_parity("Gemma4-SWA-TC+Q8KV", rw_ms_gemma, /*use_tp2=*/true, /*exact_fp32=*/false);
    }

    // ---- Suite 8: Zero-Copy Paged Prefix-Block Sharing + Chunked Prefill Interleaving Parity (1-GPU & TP=2/4) ----
    auto run_paged_prefix_and_chunked = [&](const char* label, const ref::RawDenseWeights& rw, bool use_tp2) {
      const int V = rw.spec.n_vocab;
      plan::HardwareEnvelope hw1 = plan::make_preset_card("v100-16g");
      plan::PlanOptions po;
      po.max_context = 256;
      po.max_slots = 4;
      po.spec_window_m = 16;
      po.kv_fp8_or_q8 = false;
      po.drafter_vram_bytes = 0;
      if (use_tp2) {
        po.tp_world = tp_world_req;
        po.tp_nvlink = (tp_link_mode != engine::TpLinkMode::Host && tp_link_mode != engine::TpLinkMode::PcieP2P);
      }
      const auto sp = plan::build_split_plan(rw.spec, hw1, po);
      engine::EngineConfig cfg;
      cfg.device = device;
      cfg.max_context = 256;
      cfg.max_slots = 4;
      cfg.exact_fp32_fitq = true;
      if (use_tp2) {
        cfg.tp_devices = devices_in;
        cfg.tp_link_mode = tp_link_mode;
        cfg.tp_force_host_link = (tp_link_mode == engine::TpLinkMode::Host);
      }
      engine::HybridDenseEngine eng(rw, sp, cfg);

      // Prompt A (64 tok = 4 full blocks); Prompt B (90 tok) shares exact first 52 tokens (>= 3 full blocks = 48 tok)!
      std::vector<int32_t> pA(64), pB(90);
      for (int i = 0; i < 64; ++i) pA[static_cast<size_t>(i)] = static_cast<int32_t>((i * 11 + 5) % V);
      for (int i = 0; i < 52; ++i) pB[static_cast<size_t>(i)] = pA[static_cast<size_t>(i)];
      for (int i = 52; i < 90; ++i) pB[static_cast<size_t>(i)] = static_cast<int32_t>((i * 17 + 23) % V);

      // Ground-truth fresh unshared runs on Slot 2:
      eng.reset_all_kv();
      std::vector<float> refA_pf(static_cast<size_t>(V)), refA_d1(static_cast<size_t>(V)), refA_d2(static_cast<size_t>(V));
      const int32_t refA_am0 = eng.prefill_slot(2, pA, refA_pf.data());
      const int32_t refA_am1 = eng.decode_one(refA_am0, nullptr);  // keep slot 0 untouched; use decode_batch on slot 2!
      (void)refA_am1;
      eng.reset_all_kv();
      const int32_t rA0 = eng.prefill_slot(2, pA, refA_pf.data());
      int32_t rA1 = 0, rA2 = 0;
      const std::array<engine::BatchDecodeItem, 1> ba1 = {engine::BatchDecodeItem{2, rA0}};
      eng.decode_batch(ba1, &rA1, refA_d1.data());
      const std::array<engine::BatchDecodeItem, 1> ba2 = {engine::BatchDecodeItem{2, rA1}};
      eng.decode_batch(ba2, &rA2, refA_d2.data());

      eng.reset_all_kv();
      std::vector<float> refB_pf(static_cast<size_t>(V)), refB_d1(static_cast<size_t>(V));
      const int32_t rB0 = eng.prefill_slot(2, pB, refB_pf.data());
      int32_t rB1 = 0;
      const std::array<engine::BatchDecodeItem, 1> bb1 = {engine::BatchDecodeItem{2, rB0}};
      eng.decode_batch(bb1, &rB1, refB_d1.data());

      // Shared prefix + Chunked Prefill interleaved with Slot 0 decode!
      eng.reset_all_kv();
      std::vector<float> gotA_pf(static_cast<size_t>(V));
      const int32_t gA0 = eng.prefill_slot(0, pA, gotA_pf.data());
      const int matched = eng.try_attach_shared_prefix_slot(1, pB, {}, /*swa_donor_slot=*/0, /*swa_donor_match_len=*/52);
      const auto pool_mid = eng.kv_pool_stats();

      // Chunk 1 of pB suffix (20 tokens, compute_last_logits=false):
      const int rem_len = static_cast<int>(pB.size()) - matched;
      const int c1 = std::min(20, rem_len - 1);
      (void)eng.prefill_slot_chunk(1, std::span<const int32_t>(pB).subspan(static_cast<size_t>(matched), static_cast<size_t>(c1)),
                                   /*compute_last_logits=*/false);
      // Interleave 1 decode step on Slot 0 while Slot 1 is mid-prefill!
      std::vector<float> gotA_d1(static_cast<size_t>(V));
      int32_t gA1 = 0;
      const std::array<engine::BatchDecodeItem, 1> stepA1 = {engine::BatchDecodeItem{0, gA0}};
      eng.decode_batch(stepA1, &gA1, gotA_d1.data());

      // Chunk 2 (final chunk) of pB suffix (compute_last_logits=true):
      std::vector<float> gotB_pf(static_cast<size_t>(V));
      const int32_t gB0 = eng.prefill_slot_chunk(
          1, std::span<const int32_t>(pB).subspan(static_cast<size_t>(matched + c1)),
          /*compute_last_logits=*/true, gotB_pf.data());

      // Joint decode step across Slot 0 (step 2) + Slot 1 (step 1):
      std::vector<float> joint_l(2 * static_cast<size_t>(V));
      int32_t joint_am[2] = {};
      const std::array<engine::BatchDecodeItem, 2> joint_items = {
          engine::BatchDecodeItem{0, gA1}, engine::BatchDecodeItem{1, gB0}};
      eng.decode_batch(joint_items, joint_am, joint_l.data());

      const double kl_A1 = kl_divergence_logits(refA_d1.data(), gotA_d1.data(), V);
      const double kl_A2 = kl_divergence_logits(refA_d2.data(), joint_l.data(), V);
      const double kl_B0 = kl_divergence_logits(refB_pf.data(), gotB_pf.data(), V);
      const double kl_B1 = kl_divergence_logits(refB_d1.data(), joint_l.data() + V, V);
      const double max_kl = std::max({kl_A1, kl_A2, kl_B0, kl_B1});
      const bool ok = (matched == 48) && (pool_mid.shared_blocks >= 3) && (max_kl < 1e-6) &&
                      (gA0 == rA0) && (gA1 == rA1) && (joint_am[0] == rA2) && (gB0 == rB0) && (joint_am[1] == rB1);
      if (!ok) ++failures;
      std::printf(" [%s] Paged Prefix-Share + Chunked Prefill (%s) %-16s | matched=%d shared_blks=%d max_KL=%.1e\n",
                  ok ? "PASS" : "FAIL", use_tp2 ? (tp_world_req == 4 ? "TP=4" : "TP=2") : "1-GPU", label, matched, pool_mid.shared_blocks, max_kl);
    };

    run_paged_prefix_and_chunked("Muse-VTQ_T4", rw_ms_muse, /*use_tp2=*/false);
    run_paged_prefix_and_chunked("Gemma4-SWA", rw_ms_gemma, /*use_tp2=*/false);
    if (run_tp) {
      run_paged_prefix_and_chunked("Muse-VTQ_T4", rw_ms_muse, /*use_tp2=*/true);
      run_paged_prefix_and_chunked("Gemma4-SWA", rw_ms_gemma, /*use_tp2=*/true);
    }

    // ---- Suite 9: `--kv-q4` (4-bit Rademacher-FWHT Mid-Riser KV Cache) Exact CPU Golden + 1-GPU + TP=2 Parity ----
    auto run_q4_kv_parity = [&](const char* label, const ref::RawDenseWeights& rw, double min_fp16_pf_cos) {
      const int V = rw.spec.n_vocab;
      plan::HardwareEnvelope hw1 = plan::make_preset_card("v100-16g");
      plan::PlanOptions po_fp;
      po_fp.max_context = 256;
      po_fp.max_slots = 2;
      po_fp.kv_fp8_or_q8 = false;
      po_fp.kv_q4_fwht = false;
      po_fp.drafter_vram_bytes = 0;
      const auto sp_fp = plan::build_split_plan(rw.spec, hw1, po_fp);

      plan::PlanOptions po_q4 = po_fp;
      po_q4.kv_q4_fwht = true;
      const auto sp_q4 = plan::build_split_plan(rw.spec, hw1, po_q4);

      engine::EngineConfig c_fp;
      c_fp.device = device;
      c_fp.max_context = 256;
      c_fp.max_slots = 2;
      c_fp.kv_format_override = 0;
      c_fp.exact_fp32_fitq = true;

      engine::EngineConfig c_q4 = c_fp;
      c_q4.kv_format_override = 2;

      engine::HybridDenseEngine eng_fp(rw, sp_fp, c_fp);
      engine::HybridDenseEngine eng_q4(rw, sp_q4, c_q4);

      ref::GoldenCpuReference gold_q4(rw, 256, /*kv_int8=*/false);
      gold_q4.set_kv_format(2);

      std::vector<int32_t> p(48);
      for (int i = 0; i < 48; ++i) p[static_cast<size_t>(i)] = static_cast<int32_t>((i * 13 + 7) % V);

      std::vector<float> l_gold_q4(static_cast<size_t>(V));
      for (size_t i = 0; i < p.size(); ++i) {
        gold_q4.forward_token(p[i], l_gold_q4.data());
      }

      std::vector<float> l_fp(static_cast<size_t>(V)), l_q4(static_cast<size_t>(V));
      (void)eng_fp.prefill_slot(0, p, l_fp.data());
      int32_t t_q4 = eng_q4.prefill_slot(0, p, l_q4.data());
      const double gold_pf_kl = kl_divergence_logits(l_gold_q4.data(), l_q4.data(), V);
      const double gold_pf_cos = cosine_similarity(l_gold_q4, l_q4);
      const double pf_vs_fp16_cos = cosine_similarity(l_fp, l_q4);

      // Verify multi-slot decode_batch self-consistency under Q4-FWHT:
      eng_q4.reset_all_kv();
      (void)eng_q4.prefill_slot(0, p, nullptr);
      (void)eng_q4.prefill_slot(1, p, nullptr);
      std::vector<float> b_l(2 * static_cast<size_t>(V));
      int32_t b_am[2] = {};
      const std::array<engine::BatchDecodeItem, 2> bitems = {
          engine::BatchDecodeItem{0, t_q4}, engine::BatchDecodeItem{1, t_q4}};
      eng_q4.decode_batch(bitems, b_am, b_l.data());
      const double batch_self_kl = kl_divergence_logits(b_l.data(), b_l.data() + V, V);

      bool ok_tp2 = true;
      double tp2_kl = 0.0;
      double tp2_cos = 1.0;
      if (run_tp) {
        plan::PlanOptions po_q4_tp2 = po_q4;
        po_q4_tp2.tp_world = tp_world_req;
        po_q4_tp2.tp_nvlink = (tp_link_mode != engine::TpLinkMode::Host && tp_link_mode != engine::TpLinkMode::PcieP2P);
        const auto sp_q4_tp2 = plan::build_split_plan(rw.spec, hw1, po_q4_tp2);
        engine::EngineConfig c_q4_tp2 = c_q4;
        c_q4_tp2.tp_devices = devices_in;
        c_q4_tp2.tp_link_mode = tp_link_mode;
        c_q4_tp2.tp_force_host_link = (tp_link_mode == engine::TpLinkMode::Host);
        engine::HybridDenseEngine eng_q4_tp2(rw, sp_q4_tp2, c_q4_tp2);

        eng_q4.reset_all_kv();
        std::vector<float> l1(static_cast<size_t>(V)), l2(static_cast<size_t>(V));
        (void)eng_q4.prefill_slot(0, p, l1.data());
        (void)eng_q4_tp2.prefill_slot(0, p, l2.data());
        tp2_kl = std::max(tp2_kl, kl_divergence_logits(l1.data(), l2.data(), V));
        tp2_cos = std::min(tp2_cos, cosine_similarity(l1, l2));
        for (int s = 0; s < 4; ++s) {
          const int32_t inp = static_cast<int32_t>((s * 23 + 3) % V);
          (void)eng_q4.decode_one(inp, l1.data());
          (void)eng_q4_tp2.decode_one(inp, l2.data());
          tp2_kl = std::max(tp2_kl, kl_divergence_logits(l1.data(), l2.data(), V));
          tp2_cos = std::min(tp2_cos, cosine_similarity(l1, l2));
        }
        ok_tp2 = (eng_q4_tp2.kv_format() == 2) && (tp2_kl < 1e-4) && (tp2_cos > 0.999);
      }
      const bool ok = (eng_q4.kv_format() == 2) &&
                      (gold_pf_kl < 3e-4) && (gold_pf_cos > 0.995) &&
                      (pf_vs_fp16_cos >= min_fp16_pf_cos) &&
                      (batch_self_kl < 1e-6) && ok_tp2;
      if (!ok) ++failures;
      std::printf(
          " [%s] Q4-FWHT 4-bit KV Cache %-16s | gold_KL=%.1e cos=%.5f | vs_FP16 cos=%.5f | batch_KL=%.1e | 1GPU_vs_TP2 KL=%.1e cos=%.5f\n",
          ok ? "PASS" : "FAIL", label, gold_pf_kl, gold_pf_cos, pf_vs_fp16_cos, batch_self_kl, tp2_kl, tp2_cos);
    };

    run_q4_kv_parity("Muse-D128", rw_ms_muse, 0.80);
    run_q4_kv_parity("Gemma4-D256/512", rw_ms_gemma, 0.985);

    // ---- Suite 10: Gemma-4 Small (`E2B`/`E4B`) Per-Layer Embeddings (`ple_dim`) Exact Parity (1-GPU & TP=2/4) ----
    {
      const auto rw_ple = ref::make_synthetic_gemma4_ple_fitq(
          4, ms_gemma_embd, 1024, 256, 128, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 16, true);
      const int V = rw_ple.spec.n_vocab;
      ref::GoldenCpuReference gold_ple(rw_ple, 128, /*kv_int8=*/false);

      plan::HardwareEnvelope hw1 = plan::make_preset_card("v100-16g");
      plan::PlanOptions po1;
      po1.max_context = 128;
      po1.kv_fp8_or_q8 = false;
      po1.drafter_vram_bytes = 0;
      const auto sp1 = plan::build_split_plan(rw_ple.spec, hw1, po1);
      engine::EngineConfig c1;
      c1.device = device;
      c1.max_context = 128;
      c1.exact_fp32_fitq = true;
      engine::HybridDenseEngine eng1(rw_ple, sp1, c1);

      const std::vector<int32_t> toks = {4, 15, 29, 44, 71, 88, 102, 19, 63, 120, 5, 31, 47, 89, 12, 22, 55, 77};
      std::vector<float> ref_l(static_cast<size_t>(V)), g1_l(static_cast<size_t>(V));
      double max_kl1 = 0.0;
      int mm1 = 0;
      for (int32_t tk : toks) {
        gold_ple.forward_token(tk, ref_l.data());
        const int32_t gtop = eng1.decode_one(tk, g1_l.data());
        const int32_t rtop = static_cast<int32_t>(std::max_element(ref_l.begin(), ref_l.end()) - ref_l.begin());
        if (gtop != rtop) ++mm1;
        max_kl1 = std::max(max_kl1, kl_divergence_logits(ref_l.data(), g1_l.data(), V));
      }
      eng1.reset_kv();
      std::vector<float> pf1_l(static_cast<size_t>(V));
      (void)eng1.prefill(toks, pf1_l.data());
      const double pf_kl1 = kl_divergence_logits(ref_l.data(), pf1_l.data(), V);

      double max_kl2 = 0.0;
      int mm2 = 0;
      if (run_tp) {
        plan::PlanOptions po2 = po1;
        po2.tp_world = tp_world_req;
        po2.tp_nvlink = (tp_link_mode != engine::TpLinkMode::Host && tp_link_mode != engine::TpLinkMode::PcieP2P);
        const auto sp2 = plan::build_split_plan(rw_ple.spec, hw1, po2);
        engine::EngineConfig c2 = c1;
        c2.tp_devices = devices_in;
        c2.tp_link_mode = tp_link_mode;
        c2.tp_force_host_link = (tp_link_mode == engine::TpLinkMode::Host);
        engine::HybridDenseEngine eng2(rw_ple, sp2, c2);
        std::vector<float> pf2_l(static_cast<size_t>(V));
        (void)eng2.prefill(toks, pf2_l.data());
        max_kl2 = std::max(max_kl2, kl_divergence_logits(pf1_l.data(), pf2_l.data(), V));
        for (int s = 0; s < 4; ++s) {
          const int32_t tk = static_cast<int32_t>((s * 17 + 9) % V);
          std::vector<float> d1(static_cast<size_t>(V)), d2(static_cast<size_t>(V));
          const int32_t a1 = eng1.decode_one(tk, d1.data());
          const int32_t a2 = eng2.decode_one(tk, d2.data());
          if (a1 != a2) ++mm2;
          max_kl2 = std::max(max_kl2, kl_divergence_logits(d1.data(), d2.data(), V));
        }
      }
      const bool ok_ple = (max_kl1 < 1e-5) && (pf_kl1 < 1e-5) && (mm1 == 0) && (max_kl2 < 1e-5) && (mm2 == 0);
      if (!ok_ple) ++failures;
      std::printf(" [%s] Gemma-4 PLE (ple_dim=128) Parity: 1GPU_gold_KL=%.1e pf_KL=%.1e | TP2_KL=%.1e mm=%d/%d\n",
                  ok_ple ? "PASS" : "FAIL", max_kl1, pf_kl1, max_kl2, mm1, mm2);
    }

    // ---- Suite 11: Runtime LoRA Exact Parity (1-GPU & TP=2) + Embeddings Extraction Parity ----
    {
      const auto& rw_l = rw_ms_muse;
      const int V = rw_l.spec.n_vocab;
      const int E = rw_l.spec.n_embd;

      // Build deterministic rank-8 LoRA stack across ALL projections (wq, wk, wv, wo, ffn_gate, ffn_up, ffn_down)!
      lora::LoraAdapterStack lstack;
      lstack.layers.resize(static_cast<size_t>(rw_l.spec.n_layer));
      std::mt19937 lrng(20261222);
      std::normal_distribution<float> lnd(0.0f, 0.04f);
      auto make_pair = [&](int in_d, int out_d) {
        lora::LoraPair p;
        p.rank = 8;
        p.in_dim = in_d;
        p.out_dim = out_d;
        p.scale = 0.5f;
        p.a_f32.resize(static_cast<size_t>(p.rank) * in_d);
        p.b_f32.resize(static_cast<size_t>(out_d) * p.rank);
        for (float& x : p.a_f32) x = lnd(lrng);
        for (float& x : p.b_f32) x = lnd(lrng);
        lstack.total_pairs += 1;
        lstack.max_rank = std::max(lstack.max_rank, p.rank);
        return p;
      };
      for (int l = 0; l < rw_l.spec.n_layer; ++l) {
        const auto& ls = rw_l.spec.layers[static_cast<size_t>(l)];
        auto& ll = lstack.layers[static_cast<size_t>(l)];
        ll.wq.push_back(make_pair(E, ls.q_dim()));
        ll.wk.push_back(make_pair(E, ls.kv_dim()));
        if (!ls.k_eq_v) ll.wv.push_back(make_pair(E, ls.kv_dim()));
        ll.wo.push_back(make_pair(ls.q_dim(), E));
        ll.ffn_gate.push_back(make_pair(E, ls.n_ff));
        ll.ffn_up.push_back(make_pair(E, ls.n_ff));
        ll.ffn_down.push_back(make_pair(ls.n_ff, E));
      }

      ref::GoldenCpuReference gold_lora(rw_l, 128, /*kv_int8=*/false);
      gold_lora.set_lora(&lstack);

      plan::HardwareEnvelope hw1 = plan::make_preset_card("v100-16g");
      plan::PlanOptions po1;
      po1.max_context = 128;
      po1.kv_fp8_or_q8 = false;
      po1.drafter_vram_bytes = 0;
      const auto sp1 = plan::build_split_plan(rw_l.spec, hw1, po1);
      engine::EngineConfig c1;
      c1.device = device;
      c1.max_context = 128;
      c1.exact_fp32_fitq = true;
      c1.lora_stack = &lstack;
      engine::HybridDenseEngine eng1(rw_l, sp1, c1);

      const std::vector<int32_t> toks = {9, 27, 45, 63, 81, 14, 32, 50, 68, 86, 104, 122, 13, 31, 49, 67};
      std::vector<float> ref_l(static_cast<size_t>(V)), g1_l(static_cast<size_t>(V));
      double max_kl1 = 0.0;
      int mm1 = 0;
      for (int32_t tk : toks) {
        gold_lora.forward_token(tk, ref_l.data());
        const int32_t gtop = eng1.decode_one(tk, g1_l.data());
        const int32_t rtop = static_cast<int32_t>(std::max_element(ref_l.begin(), ref_l.end()) - ref_l.begin());
        if (gtop != rtop) ++mm1;
        max_kl1 = std::max(max_kl1, kl_divergence_logits(ref_l.data(), g1_l.data(), V));
      }
      eng1.reset_kv();
      std::vector<float> pf1_l(static_cast<size_t>(V));
      (void)eng1.prefill(toks, pf1_l.data());
      const double pf_kl1 = kl_divergence_logits(ref_l.data(), pf1_l.data(), V);

      // Embeddings extraction (mean & last pooling, L2 normalized)
      const auto emb1_mean = eng1.extract_embeddings(toks, /*mean_pool=*/true, /*l2_normalize=*/true, 0);
      const auto emb1_last = eng1.extract_embeddings(toks, /*mean_pool=*/false, /*l2_normalize=*/true, 0);
      double norm_m = 0.0, norm_l = 0.0;
      for (float v : emb1_mean) norm_m += static_cast<double>(v) * v;
      for (float v : emb1_last) norm_l += static_cast<double>(v) * v;
      norm_m = std::sqrt(norm_m);
      norm_l = std::sqrt(norm_l);

      double max_kl2 = 0.0;
      int mm2 = 0;
      double emb_cos = 1.0;
      if (run_tp) {
        plan::PlanOptions po2 = po1;
        po2.tp_world = tp_world_req;
        po2.tp_nvlink = (tp_link_mode != engine::TpLinkMode::Host && tp_link_mode != engine::TpLinkMode::PcieP2P);
        const auto sp2 = plan::build_split_plan(rw_l.spec, hw1, po2);
        engine::EngineConfig c2 = c1;
        c2.tp_devices = devices_in;
        c2.tp_link_mode = tp_link_mode;
        c2.tp_force_host_link = (tp_link_mode == engine::TpLinkMode::Host);
        engine::HybridDenseEngine eng2(rw_l, sp2, c2);

        std::vector<float> pf2_l(static_cast<size_t>(V));
        (void)eng2.prefill(toks, pf2_l.data());
        max_kl2 = std::max(max_kl2, kl_divergence_logits(pf1_l.data(), pf2_l.data(), V));
        eng1.reset_kv();
        (void)eng1.prefill(toks, nullptr);
        for (int s = 0; s < 4; ++s) {
          const int32_t tk = static_cast<int32_t>((s * 19 + 4) % V);
          std::vector<float> d1(static_cast<size_t>(V)), d2(static_cast<size_t>(V));
          const int32_t a1 = eng1.decode_one(tk, d1.data());
          const int32_t a2 = eng2.decode_one(tk, d2.data());
          if (a1 != a2) ++mm2;
          max_kl2 = std::max(max_kl2, kl_divergence_logits(d1.data(), d2.data(), V));
        }
        // Also verify M=48 (> kMaxSpecWindow=32) bulk unfused P2P AllReduce with post_attn_norm + FFN LoRA!
        std::vector<int32_t> toks_bulk(48);
        for (int i = 0; i < 48; ++i) toks_bulk[static_cast<size_t>(i)] = static_cast<int32_t>((i * 17 + 9) % V);
        std::vector<float> pf1_bulk(static_cast<size_t>(V)), pf2_bulk(static_cast<size_t>(V));
        eng1.reset_kv();
        eng2.reset_kv();
        const int32_t b1 = eng1.prefill(toks_bulk, pf1_bulk.data());
        const int32_t b2 = eng2.prefill(toks_bulk, pf2_bulk.data());
        if (b1 != b2) ++mm2;
        max_kl2 = std::max(max_kl2, kl_divergence_logits(pf1_bulk.data(), pf2_bulk.data(), V));

        const auto emb2_mean = eng2.extract_embeddings(toks, /*mean_pool=*/true, /*l2_normalize=*/true, 0);
        const auto emb2_last = eng2.extract_embeddings(toks, /*mean_pool=*/false, /*l2_normalize=*/true, 0);
        emb_cos = std::min(cosine_similarity(emb1_mean, emb2_mean), cosine_similarity(emb1_last, emb2_last));
      }
      const bool ok_lora = (max_kl1 < 1e-5) && (pf_kl1 < 1e-5) && (mm1 == 0) && (max_kl2 < 1e-5) && (mm2 == 0);
      const bool ok_emb = (emb1_mean.size() == static_cast<size_t>(E)) &&
                          (std::fabs(norm_m - 1.0) < 1e-4) && (std::fabs(norm_l - 1.0) < 1e-4) && (emb_cos > 0.9999);
      if (!ok_lora) ++failures;
      if (!ok_emb) ++failures;
      std::printf(" [%s] Runtime LoRA (rank=8, all 7 projs): 1GPU_gold_KL=%.1e pf_KL=%.1e | TP2_KL=%.1e mm=%d/%d\n",
                  ok_lora ? "PASS" : "FAIL", max_kl1, pf_kl1, max_kl2, mm1, mm2);
      std::printf(" [%s] Embeddings Extraction (mean & last, L2): norm=%.5f/%.5f | 1GPU_vs_TP2 cos=%.6f\n",
                  ok_emb ? "PASS" : "FAIL", norm_m, norm_l, emb_cos);
    }

    // ---- Suite 11: Single-Pass Volta `M=17..32` `k_vtq_qp_tc_m32_sm70` Parity & Strict Batch-Invariance ----
    {
      const int N_m32 = 131;  // Exercises both 8-row Quadpair tiles (0..127) AND canonical 3-row tail (128..130)!
      const int K_m32 = 512;
      const int M_m32 = 32;
      const int M_m24 = 24;
      std::mt19937 rng32(7732);
      std::normal_distribution<float> nd32(0.0f, 0.5f);
      std::vector<float> w_f32(static_cast<size_t>(N_m32) * K_m32);
      std::vector<float> x_f32(static_cast<size_t>(M_m32) * K_m32);
      for (float& v : w_f32) v = nd32(rng32);
      for (float& v : x_f32) v = nd32(rng32);

      float *dx = nullptr, *dy32 = nullptr, *dy24 = nullptr, *dy16 = nullptr;
      __half* dx_rot_f16 = nullptr;
      (void)cudaMalloc(&dx, x_f32.size() * sizeof(float));
      (void)cudaMalloc(&dx_rot_f16, x_f32.size() * sizeof(__half));
      (void)cudaMalloc(&dy32, static_cast<size_t>(M_m32) * N_m32 * sizeof(float));
      (void)cudaMalloc(&dy24, static_cast<size_t>(M_m24) * N_m32 * sizeof(float));
      (void)cudaMalloc(&dy16, static_cast<size_t>(M_m32) * N_m32 * sizeof(float));
      (void)cudaMemcpy(dx, x_f32.data(), x_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::gpu::launch_quantize_fitq_act(nullptr, dx, K_m32, M_m32, K_m32, nullptr, nullptr, nullptr, dx_rot_f16, /*vtq_r64=*/true);

      const uint32_t m32_types[6] = {64, 65, 66, 67, 68, 69};
      double min_cos_ref = 1.0;
      double max_diff_24_32 = 0.0;
      double min_cos_16_32 = 1.0;
      for (uint32_t tp : m32_types) {
        const size_t rb = vx::quant::row_bytes(tp, K_m32);
        std::vector<uint8_t> w_q(static_cast<size_t>(N_m32) * rb);
        double sqnr = 0.0;
        (void)vtq128_encode_f32(device, static_cast<int>(tp), w_f32.data(), (N_m32 * K_m32) / 128, w_q.data(), &sqnr);
        std::vector<uint8_t> w_qp(w_q.size());
        kern::vtq_gpu::pack_vtq_qp(tp, w_q.data(), N_m32, rb, w_qp.data(), K_m32 / 128);
        std::vector<float> y_ref(static_cast<size_t>(M_m32) * N_m32, 0.0f);
        std::vector<float> rdeq(static_cast<size_t>(K_m32));
        for (int r = 0; r < N_m32; ++r) {
          vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K_m32, rdeq.data());
          for (int m = 0; m < M_m32; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K_m32; ++k) acc += static_cast<double>(rdeq[static_cast<size_t>(k)]) * x_f32[static_cast<size_t>(m) * K_m32 + k];
            y_ref[static_cast<size_t>(m) * N_m32 + r] = static_cast<float>(acc);
          }
        }
        uint8_t* dw_qp = nullptr;
        (void)cudaMalloc(&dw_qp, w_qp.size() + 64);
        (void)cudaMemset(dw_qp + w_qp.size(), 0, 64);
        (void)cudaMemcpy(dw_qp, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice);

        // Single-pass M=32 (`k_vtq_qp_tc_m32_sm70`) + M=24 (`k_vtq_qp_tc_m32_sm70`) + 2 x M=16 (`k_vtq_qp_tc_m16_sm70`):
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_m32, K_m32, dx, K_m32, nullptr, nullptr, nullptr,
                                            M_m32, dy32, N_m32, false, false, true, dx_rot_f16, /*force_wmma_fp16=*/true,
                                            nullptr, 0, /*fitq_sp=*/true);
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_m32, K_m32, dx, K_m32, nullptr, nullptr, nullptr,
                                            M_m24, dy24, N_m32, false, false, true, dx_rot_f16, /*force_wmma_fp16=*/true,
                                            nullptr, 0, /*fitq_sp=*/true);
        for (int off = 0; off < M_m32; off += 16) {
          kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_m32, K_m32,
                                              dx + static_cast<size_t>(off) * K_m32, K_m32, nullptr, nullptr, nullptr,
                                              16, dy16 + static_cast<size_t>(off) * N_m32, N_m32, false, false, true,
                                              dx_rot_f16 + static_cast<size_t>(off) * K_m32, /*force_wmma_fp16=*/true,
                                              nullptr, 0, /*fitq_sp=*/true);
        }
        std::vector<float> h32(y_ref.size()), h24(static_cast<size_t>(M_m24) * N_m32), h16(y_ref.size());
        (void)cudaMemcpy(h32.data(), dy32, h32.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(h24.data(), dy24, h24.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(h16.data(), dy16, h16.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaFree(dw_qp);

        min_cos_ref = std::min(min_cos_ref, cosine_similarity(y_ref, h32));
        min_cos_16_32 = std::min(min_cos_16_32, cosine_similarity(h16, h32));
        for (size_t i = 0; i < h24.size(); ++i) {
          max_diff_24_32 = std::max(max_diff_24_32, static_cast<double>(std::fabs(h24[i] - h32[i])));
        }
      }
      (void)cudaFree(dx); (void)cudaFree(dx_rot_f16);
      (void)cudaFree(dy32); (void)cudaFree(dy24); (void)cudaFree(dy16);
      const bool ok_m32 = (min_cos_ref > 0.99999) && (min_cos_16_32 > 0.999999) && (max_diff_24_32 == 0.0);
      if (!ok_m32) ++failures;
      std::printf(" [%s] Single-Pass Volta VTQ-QP M=17..32 (all 6 tiers, N=%d): ref_cos=%.7f | m16_vs_m32=%.7f | m24_vs_m32=%.1e\n",
                  ok_m32 ? "PASS" : "FAIL", N_m32, min_cos_ref, min_cos_16_32, max_diff_24_32);
    }

    // ---- Suite 12: Multi-Slot Batched Speculative Verification (`evaluate_batch_spec` + `commit_batch_spec`, 1-GPU & TP=2) ----
    auto run_batch_spec_parity = [&](const char* label, const ref::RawDenseWeights& rw, bool use_tp2) {
      constexpr int kSlots = 4;
      const int V = rw.spec.n_vocab;
      plan::HardwareEnvelope hw1 = plan::make_preset_card("v100-16g");
      plan::PlanOptions po;
      po.max_context = 256;
      po.max_slots = kSlots;
      po.spec_window_m = 32;
      po.kv_fp8_or_q8 = false;
      po.drafter_vram_bytes = 0;
      if (use_tp2) {
        po.tp_world = tp_world_req;
        po.tp_nvlink = (tp_link_mode != engine::TpLinkMode::Host && tp_link_mode != engine::TpLinkMode::PcieP2P);
      }
      const auto sp = plan::build_split_plan(rw.spec, hw1, po);
      engine::EngineConfig cfg;
      cfg.device = device;
      cfg.max_context = 256;
      cfg.max_slots = kSlots;
      cfg.exact_fp32_fitq = true;
      if (use_tp2) {
        cfg.tp_devices = devices_in;
        cfg.tp_link_mode = tp_link_mode;
        cfg.tp_force_host_link = (tp_link_mode == engine::TpLinkMode::Host);
      }
      engine::HybridDenseEngine eng(rw, sp, cfg);

      // Prompts sized around 16-token page boundaries (13, 15, 29, 31) so speculative chains cross KV page boundaries!
      std::array<std::vector<int32_t>, kSlots> prompts;
      const std::array<int, kSlots> plens = {13, 15, 29, 31};
      for (int s = 0; s < kSlots; ++s) {
        prompts[static_cast<size_t>(s)].resize(static_cast<size_t>(plens[static_cast<size_t>(s)]));
        for (int i = 0; i < plens[static_cast<size_t>(s)]; ++i) {
          prompts[static_cast<size_t>(s)][static_cast<size_t>(i)] = static_cast<int32_t>((s * 41 + i * 13 + 7) % V);
        }
      }

      // Speculative chains of unequal lengths `K = {8, 6, 4, 2}` (total M = 20 <= 32) and partial accept counts `{5, 1, 4, 2}`:
      const std::array<int, kSlots> chain_lens = {8, 6, 4, 2};
      const std::array<int, kSlots> accept_lens = {5, 1, 4, 2};
      std::array<std::vector<int32_t>, kSlots> chains;
      std::array<int32_t, kSlots> post_toks = {19, 37, 53, 71};
      for (int s = 0; s < kSlots; ++s) {
        chains[static_cast<size_t>(s)].resize(static_cast<size_t>(chain_lens[static_cast<size_t>(s)]));
        for (int j = 0; j < chain_lens[static_cast<size_t>(s)]; ++j) {
          chains[static_cast<size_t>(s)][static_cast<size_t>(j)] = static_cast<int32_t>((s * 29 + j * 17 + 11) % V);
        }
      }

      // Ground truth: isolated single-slot sequential AR per slot!
      std::array<std::vector<std::vector<float>>, kSlots> ref_chain_logits;
      std::array<std::vector<int32_t>, kSlots> ref_chain_am;
      std::array<std::vector<float>, kSlots> ref_post_logits;
      std::array<int32_t, kSlots> ref_post_am{};
      for (int s = 0; s < kSlots; ++s) {
        eng.reset_all_kv();
        (void)eng.prefill_slot(0, prompts[static_cast<size_t>(s)], nullptr);
        ref_chain_logits[static_cast<size_t>(s)].resize(static_cast<size_t>(chain_lens[static_cast<size_t>(s)]));
        ref_chain_am[static_cast<size_t>(s)].resize(static_cast<size_t>(chain_lens[static_cast<size_t>(s)]));
        for (int j = 0; j < chain_lens[static_cast<size_t>(s)]; ++j) {
          ref_chain_logits[static_cast<size_t>(s)][static_cast<size_t>(j)].resize(static_cast<size_t>(V));
          ref_chain_am[static_cast<size_t>(s)][static_cast<size_t>(j)] = eng.decode_one(
              chains[static_cast<size_t>(s)][static_cast<size_t>(j)],
              ref_chain_logits[static_cast<size_t>(s)][static_cast<size_t>(j)].data());
        }
        // Truncate back to `plens[s] + accept_lens[s]` and run post-commit follow-up token:
        eng.reset_all_kv();
        (void)eng.prefill_slot(0, prompts[static_cast<size_t>(s)], nullptr);
        for (int j = 0; j < accept_lens[static_cast<size_t>(s)]; ++j) {
          (void)eng.decode_one(chains[static_cast<size_t>(s)][static_cast<size_t>(j)], nullptr);
        }
        ref_post_logits[static_cast<size_t>(s)].resize(static_cast<size_t>(V));
        ref_post_am[static_cast<size_t>(s)] = eng.decode_one(post_toks[static_cast<size_t>(s)],
                                                             ref_post_logits[static_cast<size_t>(s)].data());
      }

      // Multi-slot batched spec evaluate + partial commit + post-commit decode_batch!
      eng.reset_all_kv();
      for (int s = 0; s < kSlots; ++s) {
        (void)eng.prefill_slot(s, prompts[static_cast<size_t>(s)], nullptr);
      }
      int M_tot = 0;
      std::vector<engine::BatchSpecItem> sitems;
      for (int s = 0; s < kSlots; ++s) {
        sitems.push_back(engine::BatchSpecItem{
            s, chains[static_cast<size_t>(s)].data(), chain_lens[static_cast<size_t>(s)]});
        M_tot += chain_lens[static_cast<size_t>(s)];
      }
      std::vector<int32_t> got_am(static_cast<size_t>(M_tot), 0);
      std::vector<float> got_l(static_cast<size_t>(M_tot) * static_cast<size_t>(V), 0.0f);
      eng.evaluate_batch_spec(sitems, got_am.data(), got_l.data(), nullptr, /*capture_taps=*/false);

      double max_spec_kl = 0.0;
      int am_mm = 0;
      int off = 0;
      for (int s = 0; s < kSlots; ++s) {
        for (int j = 0; j < chain_lens[static_cast<size_t>(s)]; ++j) {
          const float* gl = got_l.data() + static_cast<size_t>(off + j) * static_cast<size_t>(V);
          max_spec_kl = std::max(max_spec_kl, kl_divergence_logits(
                                                  ref_chain_logits[static_cast<size_t>(s)][static_cast<size_t>(j)].data(), gl, V));
          if (got_am[static_cast<size_t>(off + j)] != ref_chain_am[static_cast<size_t>(s)][static_cast<size_t>(j)]) ++am_mm;
        }
        off += chain_lens[static_cast<size_t>(s)];
      }

      std::vector<engine::BatchSpecCommit> commits;
      for (int s = 0; s < kSlots; ++s) {
        commits.push_back(engine::BatchSpecCommit{
            s, chains[static_cast<size_t>(s)].data(), accept_lens[static_cast<size_t>(s)]});
      }
      eng.commit_batch_spec(commits);

      // Verify exact post-commit seq_lens and page-leak-free follow-up decode_batch!
      bool lens_ok = true;
      for (int s = 0; s < kSlots; ++s) {
        if (eng.seq_len_slot(s) != plens[static_cast<size_t>(s)] + accept_lens[static_cast<size_t>(s)]) lens_ok = false;
      }
      std::vector<engine::BatchDecodeItem> pitems;
      for (int s = 0; s < kSlots; ++s) pitems.push_back(engine::BatchDecodeItem{s, post_toks[static_cast<size_t>(s)]});
      std::vector<int32_t> p_am(kSlots, 0);
      std::vector<float> p_l(static_cast<size_t>(kSlots) * static_cast<size_t>(V), 0.0f);
      eng.decode_batch(pitems, p_am.data(), p_l.data());

      double max_post_kl = 0.0;
      for (int s = 0; s < kSlots; ++s) {
        max_post_kl = std::max(max_post_kl, kl_divergence_logits(
                                                ref_post_logits[static_cast<size_t>(s)].data(),
                                                p_l.data() + static_cast<size_t>(s) * static_cast<size_t>(V), V));
        if (p_am[static_cast<size_t>(s)] != ref_post_am[static_cast<size_t>(s)]) ++am_mm;
      }
      const bool ok = lens_ok && (max_spec_kl < 1e-6) && (max_post_kl < 1e-6) && (am_mm == 0);
      if (!ok) ++failures;
      std::printf(" [%s] Multi-Slot Batched Spec (%s, M=%d, 4 slots) %-14s | spec_KL=%.1e post_KL=%.1e am_mm=%d\n",
                  ok ? "PASS" : "FAIL", use_tp2 ? (tp_world_req == 4 ? "TP=4" : "TP=2") : "1-GPU", M_tot, label, max_spec_kl, max_post_kl, am_mm);
    };
    run_batch_spec_parity("Muse-VTQ_T4", rw_ms_muse, /*use_tp2=*/false);
    run_batch_spec_parity("Gemma4-SWA", rw_ms_gemma, /*use_tp2=*/false);
    if (run_tp) {
      run_batch_spec_parity("Muse-VTQ_T4", rw_ms_muse, /*use_tp2=*/true);
      run_batch_spec_parity("Gemma4-SWA", rw_ms_gemma, /*use_tp2=*/true);
    }
  }

  // ---- Suite 13: Phase-1 Multi-Model Optimizations (Gemma-4 d=256/512 Fast QKV/Attn, Fused Attn->VTQ FWHT, N=28672 Split-K) ----
  {
    // 13a) Fast Zero-SMEM `k_qkv_prep_fast` (d=128 Llama-3, d=256 Gemma-4 SWA+v_norm, d=512 Gemma-4 Global k_eq_v+p-RoPE,
    //      all with packed strided QKV input!) vs generic `k_qkv_prep_and_cache_write` across FP16 / INT8 / Q4-FWHT!
    bool ok_qkv_all = true;
    double worst_q_err = 0.0;
    int worst_kv_lsb = 0;

    auto run_qkv_case = [&]<int KVF>(int D, int rope_dim, bool rope_prop, bool k_eq_v, bool has_v_norm,
                                     bool has_qk_norm, float l3_factor) {
      const int M_q = 4;
      const int n_h = 4;
      const int n_hkv = 2;
      const int q_dim = n_h * D;
      const int kv_dim = n_hkv * D;
      const int packed_ld = q_dim + (k_eq_v ? kv_dim : (2 * kv_dim));
      const int kv_cap = 32;

      std::vector<float> h_packed(static_cast<size_t>(M_q) * packed_ld);
      std::vector<float> h_qn(static_cast<size_t>(D)), h_kn(static_cast<size_t>(D));
      for (float& v : h_packed) v = nd(rng) * 4.0f;
      for (int i = 0; i < D; ++i) {
        h_qn[static_cast<size_t>(i)] = 0.8f + nd(rng);
        h_kn[static_cast<size_t>(i)] = 0.8f + nd(rng);
      }
      const std::vector<int32_t> h_pos = {0, 7, 15, 23};

      float *d_pk = nullptr, *d_q_fast = nullptr, *d_q_ref = nullptr, *d_qn = nullptr, *d_kn = nullptr;
      int32_t* d_pos = nullptr;
      const size_t kv_bytes = (KVF == kern::gpu::kKvFmtQ4Fwht)
                                  ? (static_cast<size_t>(kv_cap) * kv_dim / 2)
                                  : (static_cast<size_t>(kv_cap) * kv_dim * ((KVF == kern::gpu::kKvFmtInt8) ? 1u : 2u));
      const size_t sc_elems = static_cast<size_t>(kv_cap) * n_hkv;
      void *d_kf = nullptr, *d_vf = nullptr, *d_kr = nullptr, *d_vr = nullptr;
      __half *d_ksf = nullptr, *d_vsf = nullptr, *d_ksr = nullptr, *d_vsr = nullptr;

      (void)cudaMalloc(&d_pk, h_packed.size() * sizeof(float));
      (void)cudaMalloc(&d_q_fast, static_cast<size_t>(M_q) * q_dim * sizeof(float));
      (void)cudaMalloc(&d_q_ref, static_cast<size_t>(M_q) * q_dim * sizeof(float));
      (void)cudaMalloc(&d_qn, h_qn.size() * sizeof(float));
      (void)cudaMalloc(&d_kn, h_kn.size() * sizeof(float));
      (void)cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_kf, kv_bytes); (void)cudaMalloc(&d_vf, kv_bytes);
      (void)cudaMalloc(&d_kr, kv_bytes); (void)cudaMalloc(&d_vr, kv_bytes);
      (void)cudaMalloc(&d_ksf, sc_elems * sizeof(__half)); (void)cudaMalloc(&d_vsf, sc_elems * sizeof(__half));
      (void)cudaMalloc(&d_ksr, sc_elems * sizeof(__half)); (void)cudaMalloc(&d_vsr, sc_elems * sizeof(__half));

      (void)cudaMemcpy(d_pk, h_packed.data(), h_packed.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_qn, h_qn.data(), h_qn.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_kn, h_kn.data(), h_kn.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemset(d_kf, 0, kv_bytes); (void)cudaMemset(d_vf, 0, kv_bytes);
      (void)cudaMemset(d_kr, 0, kv_bytes); (void)cudaMemset(d_vr, 0, kv_bytes);
      (void)cudaMemset(d_ksf, 0, sc_elems * sizeof(__half)); (void)cudaMemset(d_vsf, 0, sc_elems * sizeof(__half));
      (void)cudaMemset(d_ksr, 0, sc_elems * sizeof(__half)); (void)cudaMemset(d_vsr, 0, sc_elems * sizeof(__half));

      const float* d_k_in = d_pk + q_dim;
      const float* d_v_in = k_eq_v ? nullptr : (d_pk + q_dim + kv_dim);
      const int grid = (M_q * (n_h + n_hkv) + 7) / 8;

      kern::gpu::launch_qkv_prep_and_cache_write<KVF>(
          nullptr, grid, d_q_fast, d_k_in, d_v_in, nullptr, nullptr, nullptr,
          has_qk_norm ? d_qn : nullptr, has_qk_norm ? d_kn : nullptr,
          M_q, n_h, n_hkv, D, rope_dim, 10000.0f, /*rope_neox=*/true, rope_prop, 1e-6f, /*norm_add_unit=*/false,
          k_eq_v, has_v_norm, /*is_sliding=*/false, kv_cap, d_pos, nullptr,
          d_kf, d_vf, d_ksf, d_vsf, d_pk, packed_ld, packed_ld, l3_factor, 1.0f, 4.0f, 8192);
      kern::gpu::k_qkv_prep_and_cache_write<KVF><<<grid, 256, 0, nullptr>>>(
          d_pk, d_q_ref, d_k_in, d_v_in, nullptr, nullptr, nullptr,
          has_qk_norm ? d_qn : nullptr, has_qk_norm ? d_kn : nullptr,
          M_q, n_h, n_hkv, D, rope_dim, 10000.0f, /*rope_neox=*/true, rope_prop, 1e-6f, /*norm_add_unit=*/false,
          k_eq_v, has_v_norm, /*is_sliding=*/false, kv_cap, d_pos, nullptr,
          d_kr, d_vr, d_ksr, d_vsr, packed_ld, packed_ld, l3_factor, 1.0f, 4.0f, 8192);
      (void)cudaDeviceSynchronize();

      std::vector<float> h_qf(static_cast<size_t>(M_q) * q_dim), h_qr(static_cast<size_t>(M_q) * q_dim);
      (void)cudaMemcpy(h_qf.data(), d_q_fast, h_qf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qr.data(), d_q_ref, h_qr.size() * sizeof(float), cudaMemcpyDeviceToHost);
      for (size_t i = 0; i < h_qf.size(); ++i) {
        worst_q_err = std::max(worst_q_err, static_cast<double>(std::fabs(h_qf[i] - h_qr[i])));
      }

      std::vector<uint8_t> h_kf(kv_bytes), h_kr(kv_bytes), h_vf(kv_bytes), h_vr(kv_bytes);
      (void)cudaMemcpy(h_kf.data(), d_kf, kv_bytes, cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_kr.data(), d_kr, kv_bytes, cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_vf.data(), d_vf, kv_bytes, cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_vr.data(), d_vr, kv_bytes, cudaMemcpyDeviceToHost);
      if constexpr (KVF == kern::gpu::kKvFmtFp16) {
        const auto* pf_k = reinterpret_cast<const uint16_t*>(h_kf.data());
        const auto* pr_k = reinterpret_cast<const uint16_t*>(h_kr.data());
        const auto* pf_v = reinterpret_cast<const uint16_t*>(h_vf.data());
        const auto* pr_v = reinterpret_cast<const uint16_t*>(h_vr.data());
        for (size_t i = 0; i < kv_bytes / 2; ++i) {
          worst_q_err = std::max(worst_q_err, static_cast<double>(std::fabs(vx::quant::vtq::f16_to_f32(pf_k[i]) - vx::quant::vtq::f16_to_f32(pr_k[i]))));
          worst_q_err = std::max(worst_q_err, static_cast<double>(std::fabs(vx::quant::vtq::f16_to_f32(pf_v[i]) - vx::quant::vtq::f16_to_f32(pr_v[i]))));
        }
      } else if constexpr (KVF == kern::gpu::kKvFmtInt8) {
        for (size_t i = 0; i < kv_bytes; ++i) {
          worst_kv_lsb = std::max(worst_kv_lsb, std::abs(static_cast<int>(static_cast<int8_t>(h_kf[i])) - static_cast<int>(static_cast<int8_t>(h_kr[i]))));
          worst_kv_lsb = std::max(worst_kv_lsb, std::abs(static_cast<int>(static_cast<int8_t>(h_vf[i])) - static_cast<int>(static_cast<int8_t>(h_vr[i]))));
        }
      } else {
        for (size_t i = 0; i < kv_bytes; ++i) {
          worst_kv_lsb = std::max(worst_kv_lsb, std::abs(static_cast<int>(h_kf[i] & 0xFu) - static_cast<int>(h_kr[i] & 0xFu)));
          worst_kv_lsb = std::max(worst_kv_lsb, std::abs(static_cast<int>((h_kf[i] >> 4) & 0xFu) - static_cast<int>((h_kr[i] >> 4) & 0xFu)));
          worst_kv_lsb = std::max(worst_kv_lsb, std::abs(static_cast<int>(h_vf[i] & 0xFu) - static_cast<int>(h_vr[i] & 0xFu)));
          worst_kv_lsb = std::max(worst_kv_lsb, std::abs(static_cast<int>((h_vf[i] >> 4) & 0xFu) - static_cast<int>((h_vr[i] >> 4) & 0xFu)));
        }
      }

      (void)cudaFree(d_pk); (void)cudaFree(d_q_fast); (void)cudaFree(d_q_ref);
      (void)cudaFree(d_qn); (void)cudaFree(d_kn); (void)cudaFree(d_pos);
      (void)cudaFree(d_kf); (void)cudaFree(d_vf); (void)cudaFree(d_kr); (void)cudaFree(d_vr);
      (void)cudaFree(d_ksf); (void)cudaFree(d_vsf); (void)cudaFree(d_ksr); (void)cudaFree(d_vsr);
    };

    auto run_qkv_all_fmts = [&](int D, int rope_dim, bool rope_prop, bool k_eq_v, bool has_v_norm,
                                bool has_qk_norm, float l3_factor) {
      run_qkv_case.template operator()<kern::gpu::kKvFmtFp16>(D, rope_dim, rope_prop, k_eq_v, has_v_norm, has_qk_norm, l3_factor);
      run_qkv_case.template operator()<kern::gpu::kKvFmtInt8>(D, rope_dim, rope_prop, k_eq_v, has_v_norm, has_qk_norm, l3_factor);
      run_qkv_case.template operator()<kern::gpu::kKvFmtQ4Fwht>(D, rope_dim, rope_prop, k_eq_v, has_v_norm, has_qk_norm, l3_factor);
    };
    run_qkv_all_fmts(128, 128, false, false, false, false, 8.0f);  // Llama-3.3-70B (no QK-norm, smoothstep RoPE)
    run_qkv_all_fmts(256, 256, false, false, true,  true,  1.0f);  // Gemma-4 Local SWA (d=256, v_norm)
    run_qkv_all_fmts(512, 128, true,  true,  true,  true,  1.0f);  // Gemma-4 Global (d=512, k_eq_v, p-RoPE=128)
    ok_qkv_all = (worst_q_err < 2e-3) && (worst_kv_lsb <= 1);
    if (!ok_qkv_all) ++failures;
    std::printf(" [%s] Zero-SMEM k_qkv_prep_fast (d=128/256/512, k_eq_v, v_norm, p-RoPE, FP16/INT8/Q4): max_err=%.2e, max_lsb=%d\n",
                ok_qkv_all ? "PASS" : "FAIL", worst_q_err, worst_kv_lsb);

    // 13b) Fast `HEAD_DIM = 128 / 256 / 512` Attention + Bit-Exact Fused `AttnOut -> VTQ 2x64 FWHT` Epilogue
    //      across BOTH `launch_flash_attention` (tree/decode) AND `launch_flash_batch_decode` (multi-slot)!
    double worst_attn_err = 0.0;
    int fused_bit_mismatches = 0;
    int sentinel_corrupts = 0;

    auto run_attn_fuse_case = [&]<int KVF>(int D, bool same_kv_buf) {
      const int M_a = 4;
      const int prefix = 24;
      const int n_h = 4;
      const int n_hkv = 2;
      const int q_dim = n_h * D;
      const int kv_dim = n_hkv * D;
      const int cap = 64;
      const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

      std::vector<float> h_q(static_cast<size_t>(M_a) * q_dim);
      std::vector<float> h_k(static_cast<size_t>(cap) * kv_dim);
      std::vector<float> h_v(static_cast<size_t>(cap) * kv_dim);
      for (float& x : h_q) x = nd(rng) * 3.0f;
      for (float& x : h_k) x = nd(rng) * 3.0f;
      for (float& x : h_v) x = nd(rng) * 3.0f;

      const size_t kv_bytes = (KVF == kern::gpu::kKvFmtQ4Fwht)
                                  ? (static_cast<size_t>(cap) * kv_dim / 2)
                                  : (static_cast<size_t>(cap) * kv_dim * ((KVF == kern::gpu::kKvFmtInt8) ? 1u : 2u));
      const size_t sc_elems = static_cast<size_t>(cap) * n_hkv;
      std::vector<int32_t> h_init_pos(static_cast<size_t>(cap));
      for (int t = 0; t < cap; ++t) h_init_pos[static_cast<size_t>(t)] = t;
      const std::vector<int32_t> h_tree_pos = {prefix, prefix + 1, prefix + 2, prefix + 3};
      const std::vector<uint32_t> h_tmask = {0x1u, 0x3u, 0x7u, 0xFu};
      const std::vector<int32_t> h_bpos = {19, 11, 27, 15};
      const std::vector<int32_t> h_bslots = {0, 0, 0, 0};

      float *dq = nullptr, *dk_tmp = nullptr, *dv_tmp = nullptr, *dq_dummy = nullptr;
      float *da_ref = nullptr, *da_fast = nullptr, *da_sent = nullptr;
      __half *drot_ref = nullptr, *drot_fast = nullptr, *drot_only = nullptr;
      void *dkc = nullptr, *dvc = nullptr;
      __half *dks = nullptr, *dvs = nullptr;
      int32_t *d_ipos = nullptr, *d_tpos = nullptr, *d_bpos = nullptr, *d_bslots = nullptr;
      uint32_t* d_tmask = nullptr;

      (void)cudaMalloc(&dq, h_q.size() * sizeof(float));
      (void)cudaMalloc(&dq_dummy, static_cast<size_t>(cap) * q_dim * sizeof(float));
      (void)cudaMalloc(&dk_tmp, h_k.size() * sizeof(float));
      (void)cudaMalloc(&dv_tmp, h_v.size() * sizeof(float));
      (void)cudaMalloc(&da_ref, h_q.size() * sizeof(float));
      (void)cudaMalloc(&da_fast, h_q.size() * sizeof(float));
      (void)cudaMalloc(&da_sent, h_q.size() * sizeof(float));
      (void)cudaMalloc(&drot_ref, h_q.size() * sizeof(__half));
      (void)cudaMalloc(&drot_fast, h_q.size() * sizeof(__half));
      (void)cudaMalloc(&drot_only, h_q.size() * sizeof(__half));
      (void)cudaMalloc(&dkc, kv_bytes);
      (void)cudaMalloc(&dvc, kv_bytes);
      (void)cudaMalloc(&dks, sc_elems * sizeof(__half));
      (void)cudaMalloc(&dvs, sc_elems * sizeof(__half));
      (void)cudaMalloc(&d_ipos, h_init_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_tpos, h_tree_pos.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_bpos, h_bpos.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_bslots, h_bslots.size() * sizeof(int32_t));
      (void)cudaMalloc(&d_tmask, h_tmask.size() * sizeof(uint32_t));

      (void)cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemset(dq_dummy, 0, static_cast<size_t>(cap) * q_dim * sizeof(float));
      (void)cudaMemcpy(dk_tmp, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dv_tmp, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_ipos, h_init_pos.data(), h_init_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_tpos, h_tree_pos.data(), h_tree_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_bpos, h_bpos.data(), h_bpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_bslots, h_bslots.data(), h_bslots.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(d_tmask, h_tmask.data(), h_tmask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      // Populate KV cache cleanly in format `KVF` (`rope_dim=0`, no norm)
      const int pgrid = (cap * (n_h + n_hkv) + 7) / 8;
      kern::gpu::launch_qkv_prep_and_cache_write<KVF>(
          nullptr, pgrid, dq_dummy, dk_tmp, dv_tmp, nullptr, nullptr, nullptr, nullptr, nullptr,
          cap, n_h, n_hkv, D, /*rope_dim=*/0, 10000.0f, true, false, 1e-6f, false,
          false, false, false, cap, d_ipos, nullptr, dkc, dvc, dks, dvs);

      const void* v_ptr = same_kv_buf ? dkc : dvc;
      const __half* vs_ptr = same_kv_buf ? dks : dvs;
      const dim3 agrid(static_cast<unsigned>(n_h), static_cast<unsigned>(M_a));
      const std::vector<float> h_sentinel(h_q.size(), -98765.0f);

      auto verify_outputs = [&]() {
        (void)cudaDeviceSynchronize();
        std::vector<float> ha_ref(h_q.size()), ha_fast(h_q.size()), ha_sent(h_q.size());
        std::vector<uint16_t> hr_ref(h_q.size()), hr_fast(h_q.size()), hr_only(h_q.size());
        (void)cudaMemcpy(ha_ref.data(), da_ref, ha_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(ha_fast.data(), da_fast, ha_fast.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(ha_sent.data(), da_sent, ha_sent.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(hr_ref.data(), drot_ref, hr_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(hr_fast.data(), drot_fast, hr_fast.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(hr_only.data(), drot_only, hr_only.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < ha_ref.size(); ++i) {
          worst_attn_err = std::max(worst_attn_err, static_cast<double>(std::fabs(ha_ref[i] - ha_fast[i])));
          if (hr_ref[i] != hr_fast[i] || hr_ref[i] != hr_only[i]) ++fused_bit_mismatches;
          if (ha_sent[i] != -98765.0f) ++sentinel_corrupts;
        }
      };

      // (1) Tree / Decode FlashAttention (`launch_flash_attention`)
      kern::gpu::k_flash_tree_attention<KVF><<<agrid, 256, 0, nullptr>>>(
          dq, dkc, v_ptr, M_a, prefix, n_h, n_hkv, D, attn_scale, 0.0f, false, 0, cap,
          d_tpos, nullptr, d_tmask, da_ref, dks, vs_ptr);
      const bool f1 = kern::gpu::launch_flash_attention<KVF>(
          nullptr, dq, dkc, v_ptr, M_a, prefix, n_h, n_hkv, D, attn_scale, 0.0f, false, 0, cap,
          d_tpos, nullptr, d_tmask, da_fast, dks, vs_ptr, nullptr, nullptr, 0, 0, drot_fast, /*write_attn_out=*/true);
      kern::gpu::launch_quantize_fitq_act(nullptr, da_fast, q_dim, M_a, q_dim, nullptr, nullptr, nullptr, drot_ref, /*vtq_r64=*/true);
      (void)cudaMemcpy(da_sent, h_sentinel.data(), h_sentinel.size() * sizeof(float), cudaMemcpyHostToDevice);
      const bool f2 = kern::gpu::launch_flash_attention<KVF>(
          nullptr, dq, dkc, v_ptr, M_a, prefix, n_h, n_hkv, D, attn_scale, 0.0f, false, 0, cap,
          d_tpos, nullptr, d_tmask, da_sent, dks, vs_ptr, nullptr, nullptr, 0, 0, drot_only, /*write_attn_out=*/false);
      if (!f1 || !f2) ++fused_bit_mismatches;
      verify_outputs();

      // (2) Multi-Slot Batch Decode (`launch_flash_batch_decode`)
      kern::gpu::k_flash_batch_decode<KVF><<<agrid, 256, 0, nullptr>>>(
          dq, dkc, v_ptr, n_h, n_hkv, D, attn_scale, 0.0f, false, 0, cap, cap,
          d_bpos, d_bslots, da_ref, dks, vs_ptr);
      const bool b1 = kern::gpu::launch_flash_batch_decode<KVF>(
          nullptr, dq, dkc, v_ptr, M_a, n_h, n_hkv, D, attn_scale, 0.0f, false, 0, cap, cap,
          d_bpos, d_bslots, da_fast, dks, vs_ptr, nullptr, 0, drot_fast, /*write_attn_out=*/true);
      kern::gpu::launch_quantize_fitq_act(nullptr, da_fast, q_dim, M_a, q_dim, nullptr, nullptr, nullptr, drot_ref, /*vtq_r64=*/true);
      (void)cudaMemcpy(da_sent, h_sentinel.data(), h_sentinel.size() * sizeof(float), cudaMemcpyHostToDevice);
      const bool b2 = kern::gpu::launch_flash_batch_decode<KVF>(
          nullptr, dq, dkc, v_ptr, M_a, n_h, n_hkv, D, attn_scale, 0.0f, false, 0, cap, cap,
          d_bpos, d_bslots, da_sent, dks, vs_ptr, nullptr, 0, drot_only, /*write_attn_out=*/false);
      if (!b1 || !b2) ++fused_bit_mismatches;
      verify_outputs();

      (void)cudaFree(dq); (void)cudaFree(dq_dummy); (void)cudaFree(dk_tmp); (void)cudaFree(dv_tmp);
      (void)cudaFree(da_ref); (void)cudaFree(da_fast); (void)cudaFree(da_sent);
      (void)cudaFree(drot_ref); (void)cudaFree(drot_fast); (void)cudaFree(drot_only);
      (void)cudaFree(dkc); (void)cudaFree(dvc); (void)cudaFree(dks); (void)cudaFree(dvs);
      (void)cudaFree(d_ipos); (void)cudaFree(d_tpos); (void)cudaFree(d_bpos); (void)cudaFree(d_bslots); (void)cudaFree(d_tmask);
    };

    for (int D : {128, 256, 512}) {
      run_attn_fuse_case.template operator()<kern::gpu::kKvFmtFp16>(D, false);
      run_attn_fuse_case.template operator()<kern::gpu::kKvFmtInt8>(D, false);
      run_attn_fuse_case.template operator()<kern::gpu::kKvFmtQ4Fwht>(D, false);
    }
    run_attn_fuse_case.template operator()<kern::gpu::kKvFmtInt8>(512, /*same_kv_buf=*/true);
    run_attn_fuse_case.template operator()<kern::gpu::kKvFmtFp16>(512, /*same_kv_buf=*/true);
    const bool ok_attn_fuse = (worst_attn_err < 2e-4) && (fused_bit_mismatches == 0) && (sentinel_corrupts == 0);
    if (!ok_attn_fuse) ++failures;
    std::printf(" [%s] Fast FlashAttn d=128/256/512 + Bit-Exact Fused VTQ 2x64 FWHT (Tree+Batch, FP16/INT8/Q4): err=%.2e, fuse_mm=%d, sent=%d\n",
                ok_attn_fuse ? "PASS" : "FAIL", worst_attn_err, fused_bit_mismatches, sentinel_corrupts);

    // 13c) Multi-Wave & High-Watermark `VoltaSplitKScratch` (`N = 5120` active S=2 Split-K + `N = 8192/25600/28672` S=1 bounds)
    {
      bool ok_hi_sk = true;
      double min_cos_hi = 1.0;
      double max_invar_hi = 0.0;
      const int K_hi = 3072;  // nb=24, nb_split=3 -> exercises S=2 (N=5120) and S=1 bounds (N=8192/25600/28672) on 80-SM V100 sk_mode=0!
      const int M_hi = 24;
      const uint32_t tp_hi = vx::quant::vtq::kVTQ_T4;
      const size_t rb_hi = vx::quant::row_bytes(tp_hi, K_hi);

      std::vector<float> x_hi(static_cast<size_t>(M_hi) * K_hi);
      for (float& v : x_hi) v = nd(rng) * 4.0f;
      float* dx_hi = nullptr;
      __half* dxr_hi = nullptr;
      (void)cudaMalloc(&dx_hi, x_hi.size() * sizeof(float));
      (void)cudaMalloc(&dxr_hi, x_hi.size() * sizeof(__half));
      (void)cudaMemcpy(dx_hi, x_hi.data(), x_hi.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::gpu::launch_quantize_fitq_act(nullptr, dx_hi, K_hi, M_hi, K_hi, nullptr, nullptr, nullptr, dxr_hi, /*vtq_r64=*/true);

      for (int N_hi : {5120, 8192, 25600, 28672}) {
        // Synthesize compact repeating 256-row VTQ_T4 tiles across N_hi rows so host setup runs in < 5 ms!
        const int base_rows = 256;
        std::vector<float> w_base_f(static_cast<size_t>(base_rows) * K_hi);
        for (float& v : w_base_f) v = nd(rng);
        std::vector<uint8_t> w_base_q(static_cast<size_t>(base_rows) * rb_hi);
        double sqnr_b = 0.0;
        (void)vtq128_encode_f32(device, static_cast<int>(tp_hi), w_base_f.data(), (base_rows * K_hi) / 128, w_base_q.data(), &sqnr_b);

        std::vector<float> y_base_ref(static_cast<size_t>(M_hi) * base_rows, 0.0f);
        std::vector<float> rdeq(static_cast<size_t>(K_hi));
        for (int r = 0; r < base_rows; ++r) {
          vx::quant::dequant_row(tp_hi, w_base_q.data() + static_cast<size_t>(r) * rb_hi, K_hi, rdeq.data());
          for (int m = 0; m < M_hi; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K_hi; ++k) acc += static_cast<double>(rdeq[static_cast<size_t>(k)]) * x_hi[static_cast<size_t>(m) * K_hi + k];
            y_base_ref[static_cast<size_t>(m) * base_rows + r] = static_cast<float>(acc);
          }
        }
        std::vector<uint8_t> w_base_qp(w_base_q.size());
        kern::vtq_gpu::pack_vtq_qp(tp_hi, w_base_q.data(), base_rows, rb_hi, w_base_qp.data(), K_hi / 128);
        std::vector<uint8_t> w_full_qp(static_cast<size_t>(N_hi) * rb_hi);
        for (int r0 = 0; r0 < N_hi; r0 += base_rows) {
          std::memcpy(w_full_qp.data() + static_cast<size_t>(r0) * rb_hi, w_base_qp.data(), w_base_qp.size());
        }

        uint8_t* dw_hi = nullptr;
        float *dy1 = nullptr, *dy8 = nullptr, *dy16 = nullptr, *dy24 = nullptr;
        (void)cudaMalloc(&dw_hi, w_full_qp.size() + 64);
        (void)cudaMemset(dw_hi + w_full_qp.size(), 0, 64);
        (void)cudaMemcpy(dw_hi, w_full_qp.data(), w_full_qp.size(), cudaMemcpyHostToDevice);
        (void)cudaMalloc(&dy1, static_cast<size_t>(N_hi) * sizeof(float));
        (void)cudaMalloc(&dy8, static_cast<size_t>(8) * N_hi * sizeof(float));
        (void)cudaMalloc(&dy16, static_cast<size_t>(16) * N_hi * sizeof(float));
        (void)cudaMalloc(&dy24, static_cast<size_t>(M_hi) * N_hi * sizeof(float));

        kern::gpu::launch_dense_linear_cuda(nullptr, tp_hi, dw_hi, rb_hi, N_hi, K_hi, dx_hi, K_hi,
                                            nullptr, nullptr, nullptr, 1, dy1, N_hi, false, false, true, dxr_hi, true, nullptr, 0, true);
        kern::gpu::launch_dense_linear_cuda(nullptr, tp_hi, dw_hi, rb_hi, N_hi, K_hi, dx_hi, K_hi,
                                            nullptr, nullptr, nullptr, 8, dy8, N_hi, false, false, true, dxr_hi, true, nullptr, 0, true);
        kern::gpu::launch_dense_linear_cuda(nullptr, tp_hi, dw_hi, rb_hi, N_hi, K_hi, dx_hi, K_hi,
                                            nullptr, nullptr, nullptr, 16, dy16, N_hi, false, false, true, dxr_hi, true, nullptr, 0, true);
        kern::gpu::launch_dense_linear_cuda(nullptr, tp_hi, dw_hi, rb_hi, N_hi, K_hi, dx_hi, K_hi,
                                            nullptr, nullptr, nullptr, M_hi, dy24, N_hi, false, false, true, dxr_hi, true, nullptr, 0, true);
        const cudaError_t cerr = cudaDeviceSynchronize();
        if (cerr != cudaSuccess) ok_hi_sk = false;

        std::vector<float> h1(static_cast<size_t>(N_hi)), h8(static_cast<size_t>(8) * N_hi);
        std::vector<float> h16(static_cast<size_t>(16) * N_hi), h24(static_cast<size_t>(M_hi) * N_hi);
        (void)cudaMemcpy(h1.data(), dy1, h1.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(h8.data(), dy8, h8.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(h16.data(), dy16, h16.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(h24.data(), dy24, h24.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<float> y_full_ref(static_cast<size_t>(M_hi) * N_hi);
        for (int m = 0; m < M_hi; ++m) {
          for (int r0 = 0; r0 < N_hi; r0 += base_rows) {
            std::memcpy(y_full_ref.data() + static_cast<size_t>(m) * N_hi + r0,
                        y_base_ref.data() + static_cast<size_t>(m) * base_rows,
                        static_cast<size_t>(base_rows) * sizeof(float));
          }
        }
        std::vector<float> ref1(y_full_ref.begin(), y_full_ref.begin() + N_hi);
        std::vector<float> ref16(y_full_ref.begin(), y_full_ref.begin() + static_cast<size_t>(16) * N_hi);
        min_cos_hi = std::min({min_cos_hi, cosine_similarity(ref1, h1),
                               cosine_similarity(ref16, h16), cosine_similarity(y_full_ref, h24)});
        for (size_t i = 0; i < h8.size(); ++i) {
          max_invar_hi = std::max(max_invar_hi, static_cast<double>(std::fabs(h8[i] - h16[i])));
        }

        (void)cudaFree(dw_hi); (void)cudaFree(dy1); (void)cudaFree(dy8); (void)cudaFree(dy16); (void)cudaFree(dy24);
      }
      (void)cudaFree(dx_hi); (void)cudaFree(dxr_hi);
      ok_hi_sk = ok_hi_sk && (min_cos_hi > 0.99999) && (max_invar_hi == 0.0);
      if (!ok_hi_sk) ++failures;
      std::printf(" [%s] Multi-Wave & High-Watermark Volta Split-K (N=5120/8192/25600/28672 VTQ_T4, K=%d, M=1/8/16/24): min_cos=%.7f, m8_vs_m16=%.1e\n",
                  ok_hi_sk ? "PASS" : "FAIL", K_hi, min_cos_hi, max_invar_hi);
    }

    // 13d) End-to-End Gemma-4 `VTQ_T4` (`d=256` SWA + `d=512` Global `k_eq_v` + `p-RoPE` + Fused `Attn->VTQ` + Packed QKV Prefill M=36)
    {
      auto g4_vtq = ref::make_synthetic_gemma4_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                    /*fitq_type=*/vx::quant::vtq::kVTQ_T4, /*swa_window=*/8, /*use_gpu_encoder=*/true);
      plan::SplitPlan p_vram{};
      p_vram.layers.resize(4);
      for (int l = 0; l < 4; ++l) {
        p_vram.layers[static_cast<size_t>(l)].layer_idx = l;
        p_vram.layers[static_cast<size_t>(l)].attn_in_vram = true;
        p_vram.layers[static_cast<size_t>(l)].total_ffn_blocks128 = 12;
        p_vram.layers[static_cast<size_t>(l)].vram_ffn_blocks128 = 12;
      }
      ref::GoldenCpuReference gold(g4_vtq, 128, /*kv_int8=*/true);
      engine::EngineConfig gcfg;
      gcfg.device = device;
      gcfg.max_context = 128;
      gcfg.allow_imma = true;
      gcfg.force_wmma_fp16 = true;
      engine::HybridDenseEngine eng_g4(g4_vtq, p_vram, gcfg);

      // 36 tokens >= 32 triggers `packed_qkvg` prefill GEMM on Gemma-4 `d=256` Local & `d=512` Global `k_eq_v`!
      std::vector<int32_t> g_toks(36);
      for (int i = 0; i < 36; ++i) g_toks[static_cast<size_t>(i)] = (i * 19 + 5) % 256;
      std::vector<float> ref_l(256), ar_l(256), pf_l(256);
      double max_ar_kl = 0.0;
      for (int32_t tk : g_toks) {
        gold.forward_token(tk, ref_l.data());
        (void)eng_g4.decode_one(tk, ar_l.data());
        max_ar_kl = std::max(max_ar_kl, kl_divergence_logits(ref_l.data(), ar_l.data(), 256));
      }
      eng_g4.reset_kv();
      const int32_t pf_top = eng_g4.prefill(g_toks, pf_l.data());
      const int32_t ref_top = static_cast<int32_t>(std::max_element(ref_l.begin(), ref_l.end()) - ref_l.begin());
      const double pf_kl = kl_divergence_logits(ref_l.data(), pf_l.data(), 256);

      // Verify M=1 AR vs B=16 SpecTree lossless parity with Fused Attn->VTQ active!
      eng_g4.reset_kv();
      std::vector<int32_t> ar_seq;
      int32_t tok = eng_g4.prefill(g_toks, nullptr);
      ar_seq.push_back(tok);
      while (ar_seq.size() < 12) {
        tok = eng_g4.decode_one(tok, nullptr);
        ar_seq.push_back(tok);
      }
      engine::HybridDenseEngine draft_g4(g4_vtq, p_vram, gcfg);
      spec::SpecConfig scfg;
      scfg.window_size = 16;
      scfg.draft_chain_len = 6;
      scfg.temperature = 0.0f;
      const auto sres = spec::generate_speculative(eng_g4, &draft_g4, g_toks, 12, -1, scfg);
      int g4_mm = 0;
      for (size_t i = 0; i < ar_seq.size(); ++i) {
        if (i >= sres.tokens.size() || ar_seq[i] != sres.tokens[i]) ++g4_mm;
      }
      const bool kv_sync_ok = (eng_g4.seq_len() == draft_g4.seq_len());
      const bool ok_g4_vtq = (max_ar_kl < 1.5e-3) && (pf_kl < 1.5e-3) && (pf_top == ref_top) && (g4_mm == 0) && kv_sync_ok;
      if (!ok_g4_vtq) ++failures;
      std::printf(" [%s] End-to-End Gemma-4 VTQ_T4 (d=256/512 Fused Attn->VTQ + Packed Prefill M=36 + SpecTree): ar_KL=%.2e, pf_KL=%.2e, spec_mm=%d/12, kv_sync=%d/%d\n",
                  ok_g4_vtq ? "PASS" : "FAIL", max_ar_kl, pf_kl, g4_mm, draft_g4.seq_len(), eng_g4.seq_len());
    }

    // 13e) Native Volta `m8n8k4` Large FlashPrefill (`HEAD_DIM = 256` SWA ring-wrap & `HEAD_DIM = 512` Global, `M = 64`, prefix = 88)
    //      verified against reference `k_flash_tree_attention` across FP16 / INT8 / Q4-FWHT!
    {
      double worst_pf_large_err = 0.0;
      auto run_pf_large = [&]<int KVF>(int D, bool is_swa) {
        const int M_pf = 64;
        const int pref = 88;
        const int tot_t = pref + M_pf;  // 152 > ring_cap(128): genuinely wraps SWA ring while keeping all keys [48..151] intact!
        const int n_h = 8;
        const int n_hkv = 2;
        const int q_dim = n_h * D;
        const int kv_dim = n_hkv * D;
        const int swa_win = is_swa ? 40 : 0;
        const int ring_cap = is_swa ? 128 : (tot_t + 8);
        const float ascale = 1.0f / std::sqrt(static_cast<float>(D));

        std::vector<float> h_q(static_cast<size_t>(M_pf) * q_dim);
        std::vector<float> h_k(static_cast<size_t>(tot_t) * kv_dim);
        std::vector<float> h_v(static_cast<size_t>(tot_t) * kv_dim);
        for (float& x : h_q) x = nd(rng) * 3.0f;
        for (float& x : h_k) x = nd(rng) * 3.0f;
        for (float& x : h_v) x = nd(rng) * 3.0f;
        std::vector<int32_t> h_all_pos(static_cast<size_t>(tot_t));
        for (int t = 0; t < tot_t; ++t) h_all_pos[static_cast<size_t>(t)] = t;
        std::vector<int32_t> h_q_pos(static_cast<size_t>(M_pf));
        for (int m = 0; m < M_pf; ++m) h_q_pos[static_cast<size_t>(m)] = pref + m;

        const size_t kv_bytes = (KVF == kern::gpu::kKvFmtQ4Fwht)
                                    ? (static_cast<size_t>(ring_cap) * kv_dim / 2)
                                    : (static_cast<size_t>(ring_cap) * kv_dim * ((KVF == kern::gpu::kKvFmtInt8) ? 1u : 2u));
        const size_t sc_elems = static_cast<size_t>(ring_cap) * n_hkv;

        float *dq = nullptr, *dq_init = nullptr, *dk_in = nullptr, *dv_in = nullptr, *do_pf = nullptr, *do_ref = nullptr;
        void *dkc = nullptr, *dvc = nullptr;
        __half *dks = nullptr, *dvs = nullptr;
        int32_t *d_all_pos = nullptr, *d_q_pos = nullptr;

        (void)cudaMalloc(&dq, h_q.size() * sizeof(float));
        (void)cudaMalloc(&dq_init, static_cast<size_t>(tot_t) * q_dim * sizeof(float));
        (void)cudaMalloc(&dk_in, h_k.size() * sizeof(float));
        (void)cudaMalloc(&dv_in, h_v.size() * sizeof(float));
        (void)cudaMalloc(&do_pf, h_q.size() * sizeof(float));
        (void)cudaMalloc(&do_ref, h_q.size() * sizeof(float));
        (void)cudaMalloc(&dkc, kv_bytes); (void)cudaMalloc(&dvc, kv_bytes);
        (void)cudaMalloc(&dks, sc_elems * sizeof(__half)); (void)cudaMalloc(&dvs, sc_elems * sizeof(__half));
        (void)cudaMalloc(&d_all_pos, h_all_pos.size() * sizeof(int32_t));
        (void)cudaMalloc(&d_q_pos, h_q_pos.size() * sizeof(int32_t));

        (void)cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemset(dq_init, 0, static_cast<size_t>(tot_t) * q_dim * sizeof(float));
        (void)cudaMemcpy(dk_in, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dv_in, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_all_pos, h_all_pos.data(), h_all_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_q_pos, h_q_pos.data(), h_q_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        // Two-pass collision-free KV population (prefix [0..87] then chunk [88..151] wrapping slots [0..23] safely!)
        const int pgrid1 = (pref * (n_h + n_hkv) + 7) / 8;
        kern::gpu::launch_qkv_prep_and_cache_write<KVF>(
            nullptr, pgrid1, dq_init, dk_in, dv_in, nullptr, nullptr, nullptr, nullptr, nullptr,
            pref, n_h, n_hkv, D, /*rope_dim=*/0, 10000.0f, true, false, 1e-6f, false,
            false, false, is_swa, ring_cap, d_all_pos, nullptr, dkc, dvc, dks, dvs);
        const int pgrid2 = (M_pf * (n_h + n_hkv) + 7) / 8;
        kern::gpu::launch_qkv_prep_and_cache_write<KVF>(
            nullptr, pgrid2,
            dq_init + static_cast<size_t>(pref) * q_dim,
            dk_in + static_cast<size_t>(pref) * kv_dim,
            dv_in + static_cast<size_t>(pref) * kv_dim,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            M_pf, n_h, n_hkv, D, /*rope_dim=*/0, 10000.0f, true, false, 1e-6f, false,
            false, false, is_swa, ring_cap, d_all_pos + pref, nullptr, dkc, dvc, dks, dvs);

        const bool pf_ret = kern::gpu::launch_flash_attention<KVF>(
            nullptr, dq, dkc, dvc, M_pf, pref, n_h, n_hkv, D, ascale, /*softcap=*/0.0f,
            is_swa, swa_win, ring_cap, d_q_pos, nullptr, nullptr, do_pf, dks, dvs);
        if (pf_ret) worst_pf_large_err = 999.0;  // Prefill path must return false!

        const dim3 rgrid(static_cast<unsigned>(n_h), static_cast<unsigned>(M_pf));
        kern::gpu::k_flash_tree_attention<KVF><<<rgrid, 256, 0, nullptr>>>(
            dq, dkc, dvc, M_pf, pref, n_h, n_hkv, D, ascale, /*softcap=*/0.0f,
            is_swa, swa_win, ring_cap, d_q_pos, nullptr, nullptr, do_ref, dks, dvs);
        (void)cudaDeviceSynchronize();

        std::vector<float> h_pf(h_q.size()), h_ref(h_q.size());
        (void)cudaMemcpy(h_pf.data(), do_pf, h_pf.size() * sizeof(float), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(h_ref.data(), do_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < h_pf.size(); ++i) {
          worst_pf_large_err = std::max(worst_pf_large_err, static_cast<double>(std::fabs(h_pf[i] - h_ref[i])));
        }

        (void)cudaFree(dq); (void)cudaFree(dq_init); (void)cudaFree(dk_in); (void)cudaFree(dv_in);
        (void)cudaFree(do_pf); (void)cudaFree(do_ref);
        (void)cudaFree(dkc); (void)cudaFree(dvc); (void)cudaFree(dks); (void)cudaFree(dvs);
        (void)cudaFree(d_all_pos); (void)cudaFree(d_q_pos);
      };

      run_pf_large.template operator()<kern::gpu::kKvFmtFp16>(256, /*is_swa=*/true);
      run_pf_large.template operator()<kern::gpu::kKvFmtInt8>(256, /*is_swa=*/true);
      run_pf_large.template operator()<kern::gpu::kKvFmtQ4Fwht>(256, /*is_swa=*/true);
      run_pf_large.template operator()<kern::gpu::kKvFmtFp16>(512, /*is_swa=*/false);
      run_pf_large.template operator()<kern::gpu::kKvFmtInt8>(512, /*is_swa=*/false);
      run_pf_large.template operator()<kern::gpu::kKvFmtQ4Fwht>(512, /*is_swa=*/false);

      const bool ok_pf_large = (worst_pf_large_err < 3e-3);
      if (!ok_pf_large) ++failures;
      std::printf(" [%s] Native Volta m8n8k4 Large FlashPrefill (d=256 SWA ring-wrap & d=512 Global, M=64, pref=88, FP16/INT8/Q4): max_err=%.2e\n",
                  ok_pf_large ? "PASS" : "FAIL", worst_pf_large_err);
    }
  }

  std::printf("================================================================================\n");
  std::printf(" kcheck summary: %d failure(s)\n", failures);
  std::printf("================================================================================\n");
  return failures == 0 ? 0 : 1;
}

}  // namespace axd::cli
