#include "plan/dense_planner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "core/error.h"
#include "core/ggml_types.h"
#include "quant/fitq.h"
#include "quant/vtq.h"

namespace axd::plan {

namespace {

// On Windows WDDM, `cudaMemGetInfo` reports per-process virtual WDDM quota (~11.5 GiB on 12 GiB) even when other
// desktop processes hold 2+ GiB of physical GDDR6, triggering catastrophic silent WDDM paging over PCIe!
// Querying `nvml.dll` (`nvmlDeviceGetMemoryInfo`) matched by PCI Bus ID returns the TRUE physical free GDDR6
// for the exact selected GPU even under `CUDA_VISIBLE_DEVICES` / PCI reordering.
uint64_t query_nvml_physical_free_vram(const std::string& pci_bus_id, int gpu_idx) {
#if defined(_WIN32)
  struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
  };
  using FnInit = int (*)();
  using FnShutdown = int (*)();
  using FnGetDevByPci = int (*)(const char*, void**);
  using FnGetDevByIdx = int (*)(unsigned int, void**);
  using FnGetMem = int (*)(void*, NvmlMemory*);

  HMODULE h = LoadLibraryA("nvml.dll");
  if (!h) {
    // Non-DCH Windows driver installations place nvml.dll under NVSMI instead of System32.
    h = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
  }
  if (!h) return 0;

  struct NvmlGuard {
    HMODULE mod = nullptr;
    FnShutdown shutdown_fn = nullptr;
    bool inited = false;
    ~NvmlGuard() {
      if (inited && shutdown_fn) shutdown_fn();
      if (mod) FreeLibrary(mod);
    }
  } guard{h, reinterpret_cast<FnShutdown>(GetProcAddress(h, "nvmlShutdown")), false};

  auto fn_init = reinterpret_cast<FnInit>(GetProcAddress(h, "nvmlInit_v2"));
  auto fn_by_pci = reinterpret_cast<FnGetDevByPci>(GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2"));
  auto fn_by_idx = reinterpret_cast<FnGetDevByIdx>(GetProcAddress(h, "nvmlDeviceGetHandleByIndex_v2"));
  auto fn_mem = reinterpret_cast<FnGetMem>(GetProcAddress(h, "nvmlDeviceGetMemoryInfo"));
  if (!fn_init || !fn_mem || fn_init() != 0) return 0;
  guard.inited = true;

  void* dev = nullptr;
  int rc = -1;
  if (!pci_bus_id.empty()) {
    if (fn_by_pci) {
      rc = fn_by_pci(pci_bus_id.c_str(), &dev);
      if (rc != 0 && pci_bus_id.size() >= 16 && pci_bus_id[8] == ':' && pci_bus_id.compare(0, 4, "0000") == 0) {
        const std::string norm = pci_bus_id.substr(4);
        rc = fn_by_pci(norm.c_str(), &dev);
      }
    }
  } else if (fn_by_idx) {
    rc = fn_by_idx(static_cast<unsigned int>(std::max(0, gpu_idx)), &dev);
  }
  if (rc != 0 || !dev) return 0;

  NvmlMemory mem{};
  if (fn_mem(dev, &mem) == 0) {
    return static_cast<uint64_t>(mem.free);
  }
  return 0;
#else
  (void)pci_bus_id;
  (void)gpu_idx;
  return 0;
#endif
}

}  // namespace

VisionVramBudget estimate_vision_vram_budget(uint64_t mmproj_file_bytes,
                                             vision::VisionOffloadMode mode,
                                             int explicit_vram_layers,
                                             int total_vision_layers) {
  VisionVramBudget out;
  if (mmproj_file_bytes == 0) return out;
  constexpr uint64_t kVisionActPeakBytes = 512ull * 1024 * 1024;
  constexpr uint64_t kVisionActMinBytes = 256ull * 1024 * 1024;
  constexpr uint64_t kVisionScratchBytes = 64ull * 1024 * 1024;  // unpack + chunk scratch

  const int n_layers = std::max(1, total_vision_layers);
  const uint64_t fixed_w = std::clamp<uint64_t>(
      mmproj_file_bytes / 20ull, 48ull * 1024 * 1024, 160ull * 1024 * 1024);
  const uint64_t layers_w = (mmproj_file_bytes > fixed_w) ? (mmproj_file_bytes - fixed_w) : 0ull;
  const uint64_t one_layer = layers_w / static_cast<uint64_t>(n_layers);
  const uint64_t pingpong_2 = 2ull * one_layer;
  const uint64_t stream_mandatory = fixed_w + pingpong_2 + kVisionScratchBytes;
  const uint64_t full_need = mmproj_file_bytes + kVisionActPeakBytes;

  if (explicit_vram_layers >= 0) {
    const int n_pin = std::clamp(explicit_vram_layers, 0, n_layers);
    if (n_pin == 0) {
      out.mandatory_vram_bytes = stream_mandatory;
      out.optional_vram_bytes = 0;
      out.offload_activation_bytes = kVisionActPeakBytes;
      out.post_engine_reserve = stream_mandatory + kVisionActPeakBytes;
      return out;
    }
    const uint64_t pinned_w =
        (n_pin == n_layers) ? layers_w : (static_cast<uint64_t>(n_pin) * one_layer);
    const uint64_t pp_w = (n_pin < n_layers) ? pingpong_2 : 0ull;
    out.mandatory_vram_bytes = fixed_w + pinned_w + pp_w + kVisionScratchBytes + kVisionActMinBytes;
    out.optional_vram_bytes = 0;
    out.offload_activation_bytes = kVisionActPeakBytes - kVisionActMinBytes;
    out.post_engine_reserve = out.mandatory_vram_bytes + out.offload_activation_bytes;
    return out;
  }

  if (mode == vision::VisionOffloadMode::Vram) {
    out.mandatory_vram_bytes = full_need;
    out.optional_vram_bytes = 0;
    out.offload_activation_bytes = 0;
    out.post_engine_reserve = full_need;
    return out;
  }
  if (mode == vision::VisionOffloadMode::Stream) {
    out.mandatory_vram_bytes = stream_mandatory;
    out.optional_vram_bytes = 0;
    out.offload_activation_bytes = kVisionActPeakBytes;
    out.post_engine_reserve = stream_mandatory + kVisionActPeakBytes;
    return out;
  }

  // Auto or Hybrid: reserve only the minimal mandatory streaming baseline ahead of text FFN
  // placement (preserving 0% text FFN eviction on tight 16GB GPUs), and claim optional vision
  // layer VRAM strictly from spare budget remaining AFTER text + DFlash + KV are placed.
  // When text FFN already requires CPU/DMA offloading, `offload_activation_bytes` is reserved
  // ahead of FFN placement so 1792x1792 4096-token image activations never OOM.
  out.mandatory_vram_bytes = stream_mandatory;
  out.optional_vram_bytes = (full_need > stream_mandatory) ? (full_need - stream_mandatory) : 0ull;
  out.offload_activation_bytes = kVisionActPeakBytes;
  out.post_engine_reserve = full_need;
  return out;
}

HardwareEnvelope envelope_from_probe(const vx::probe::Result& pr, int gpu_idx) {
  HardwareEnvelope env;
  env.host_ram_avail_bytes = pr.mem.available > 0 ? pr.mem.available : pr.mem.total;

  // Deterministic Memory-Controller NUMA Node Selector:
  // On multi-die systems (e.g. Threadripper 2970WX: Nodes {0, 2} own local quad-channel DDR4 while Nodes {1, 3} have 0 local DRAM!),
  // select ALL NUMA nodes that physically own local DRAM (`max(mem_total, mem_free) > 512 MiB`) and count exact physical cores
  // on those DRAM dies (12 physical cores = 6 + 6 on {0, 2}), leaving SMT siblings free so main thread never preempts workers!
  std::unordered_set<int> dram_node_set;
  for (const auto& n : pr.mem.nodes) {
    if (std::max(n.mem_total, n.mem_free) > (512ull * 1024 * 1024) && !n.cpus.empty()) {
      env.active_numa_nodes.push_back(n.id);
      dram_node_set.insert(n.id);
    }
  }

  double sum_selected_nodes_bw = 0.0;
  int selected_workers = 0;
  if (!dram_node_set.empty()) {
    std::unordered_set<int> seen_phys;
    for (const auto& lc : pr.cpu.cpus) {
      if (lc.kind == vx::platform::CoreKind::Efficiency) continue;
      if (dram_node_set.count(lc.numa_node) == 0) continue;
      const int core_key = (lc.core >= 0) ? (lc.package * 65536 + lc.core) : lc.id;
      if (seen_phys.insert(core_key).second) ++selected_workers;
    }
    for (const auto& mb : pr.membw) {
      if (mb.node >= 0 && dram_node_set.count(mb.node) > 0) {
        sum_selected_nodes_bw += mb.read_gbs;
      }
    }
  } else {
    double max_node_bw = 0.0;
    for (const auto& mb : pr.membw) {
      if (mb.node >= 0) max_node_bw = std::max(max_node_bw, mb.read_gbs);
    }
    if (max_node_bw > 1.0 && pr.membw.size() > 1) {
      for (const auto& mb : pr.membw) {
        if (mb.node >= 0 && mb.read_gbs >= max_node_bw * 0.72) {
          env.active_numa_nodes.push_back(mb.node);
          sum_selected_nodes_bw += mb.read_gbs;
          selected_workers += std::max(1, mb.threads);
        }
      }
    }
  }

  double all_bw = 0.0;
  for (const auto& mb : pr.worker_bw_curve) all_bw = std::max(all_bw, mb.read_gbs);
  for (const auto& mb : pr.membw) if (mb.node < 0) all_bw = std::max(all_bw, mb.read_gbs);

  const double raw_ram_bw = std::max(sum_selected_nodes_bw, all_bw);
  if (!env.active_numa_nodes.empty() && selected_workers > 0) {
    env.cpu_workers = selected_workers;
  } else {
    env.active_numa_nodes.clear();
    env.cpu_workers = std::max(1, pr.cpu.physical_cores > 0 ? pr.cpu.physical_cores : 8);
  }
  // Under concurrent PCIe H2D DMA (~13 GB/s sharing DDR4 channels with CPU cores!), net concurrent Dual-NUMA
  // `vpmaddubsw` INT8 AVX2 read rate is ~66% of unloaded raw DRAM stream BW (~35 GB/s on 2970WX {0,2}).
  env.cpu_avx2_bw_gbs = std::max(18.0, (raw_ram_bw > 5.0 ? raw_ram_bw : 50.0) * 0.66);

  const vx::probe::GpuInfo* found_gpu = nullptr;
  for (const auto& g : pr.gpus) {
    if (g.index == gpu_idx) { found_gpu = &g; break; }
  }
  if (!found_gpu && gpu_idx >= 0 && static_cast<size_t>(gpu_idx) < pr.gpus.size()) {
    found_gpu = &pr.gpus[gpu_idx];
  }
  if (!found_gpu && !pr.gpus.empty()) {
    found_gpu = &pr.gpus[0];
  }
  if (found_gpu) {
    const auto& g = *found_gpu;
    env.gpu_name = std::format("{} (sm_{}{})", g.name, g.cc_major, g.cc_minor);
    env.cc_major = g.cc_major;
    env.cc_minor = g.cc_minor;
    env.is_wddm = (g.driver_model == "WDDM");
    env.vram_total_bytes = g.vram_total;
    env.vram_free_bytes = g.vram_free > 0 ? g.vram_free : static_cast<uint64_t>(g.vram_total * 0.94);
    const uint64_t nvml_free = query_nvml_physical_free_vram(g.pci_bus_id, g.index >= 0 ? g.index : gpu_idx);
    if (nvml_free > 0 && nvml_free < env.vram_free_bytes) {
      env.vram_free_bytes = nvml_free;
    }
  }
  for (const auto& lk : pr.links) {
    if (lk.gpu == gpu_idx) {
      if (lk.hbm_gbs > 10.0) env.gddr_bw_gbs = lk.hbm_gbs;
      if (lk.h2d_gbs > 1.0) env.pcie_h2d_bw_gbs = lk.h2d_gbs;
      break;
    }
  }
  return env;
}

HardwareEnvelope make_preset_card(std::string_view slug) {
  HardwareEnvelope e;
  if (slug == "v100-16g" || slug == "v100") {
    e.gpu_name = "NVIDIA Tesla V100-SXM2-16GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15950ull * 1024 * 1024;
    e.gddr_bw_gbs = 830.0;  // Practical sustained HBM2 BW on V100 SXM2 (900 GB/s peak)
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 65.0;
    e.cpu_workers = 16;
  } else if (slug == "v100-pcie-16g") {
    e.gpu_name = "NVIDIA Tesla V100-PCIE-16GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15950ull * 1024 * 1024;
    e.gddr_bw_gbs = 810.0;
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 16;
  } else if (slug == "v100-32g") {
    e.gpu_name = "NVIDIA Tesla V100-SXM2-32GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 32ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 31800ull * 1024 * 1024;
    e.gddr_bw_gbs = 835.0;
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 70.0;
    e.cpu_workers = 16;
  } else if (slug == "t4-16g") {
    e.gpu_name = "NVIDIA Tesla T4 16GB (sm_75, GDDR6 320 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 5;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15700ull * 1024 * 1024;
    e.gddr_bw_gbs = 295.0;
    e.pcie_h2d_bw_gbs = 12.5;
    e.cpu_avx2_bw_gbs = 55.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3060-12g") {
    e.gpu_name = "NVIDIA GeForce RTX 3060 12GB (sm_86, PCIe 3.0/4.0)";
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11500ull * 1024 * 1024;
    e.gddr_bw_gbs = 328.0;
    e.pcie_h2d_bw_gbs = 13.0;
    e.cpu_avx2_bw_gbs = 50.0;
    e.cpu_workers = 12;
    e.active_numa_nodes = {0, 2};
  } else if (slug == "rtx3070-8g" || slug == "rtx3060ti-8g") {
    e.gpu_name = "NVIDIA GeForce RTX 3070 8GB (sm_86, PCIe 4.0)";
    e.vram_total_bytes = 8ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 7550ull * 1024 * 1024;
    e.gddr_bw_gbs = 415.0;
    e.pcie_h2d_bw_gbs = 24.0;
    e.cpu_avx2_bw_gbs = 54.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3080-10g") {
    e.gpu_name = "NVIDIA GeForce RTX 3080 10GB (sm_86, GDDR6X)";
    e.vram_total_bytes = 10ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 9450ull * 1024 * 1024;
    e.gddr_bw_gbs = 690.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 58.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3090-24g") {
    e.gpu_name = "NVIDIA GeForce RTX 3090 24GB (sm_86, GDDR6X)";
    e.vram_total_bytes = 24ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 23000ull * 1024 * 1024;
    e.gddr_bw_gbs = 850.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 62.0;
    e.cpu_workers = 16;
  } else {
    vx::fail("make_preset_card: unknown card '{}' (expected v100-16g, v100-32g, t4-16g, rtx3060-12g, rtx3070-8g, rtx3080-10g, rtx3090-24g)", slug);
  }
  return e;
}

SplitPlan build_split_plan(const model::DenseModelSpec& m, const HardwareEnvelope& hw, const PlanOptions& opts) {
  SplitPlan p;
  p.hw = hw;
  p.opts = opts;
  const int tp = std::max(1, opts.tp_world);
  const int slots = std::clamp(opts.max_slots, 1, 32);
  p.tp_world = tp;
  p.tp_nvlink = (tp > 1) && opts.tp_nvlink;
  p.max_slots = slots;
  p.layers.resize(m.n_layer);

  // 1. Strict physical GDDR6 WDDM safety margin (applied ONCE here on raw physical free VRAM; overrideable via --vram-margin-mb).
  const uint64_t margin = compute_effective_vram_margin_bytes(hw, opts);
  const uint64_t cap_total = (hw.vram_total_bytes > margin) ? (hw.vram_total_bytes - margin) : 0;
  const uint64_t free_safe = (hw.vram_free_bytes > margin) ? (hw.vram_free_bytes - margin) : (hw.vram_free_bytes / 2);
  p.usable_vram_budget = std::min(cap_total, free_safe);

  // 2. Exact per-GPU KV Cache sizing (Q4-FWHT = 0.5156 B/elem, INT8 = 1.03125 B/elem, FP16 = 2.0 B/elem).
  const double elem_bytes = opts.kv_q4_fwht ? 0.515625 : (opts.kv_fp8_or_q8 ? 1.03125 : 2.0);
  const bool asym_tp = (tp > 1) && (opts.tp_rank_share > 0.0) && (opts.tp_rank_share < 1.0);
  const double rank_share = asym_tp ? std::clamp(opts.tp_rank_share, 0.10, 0.90) : (1.0 / static_cast<double>(tp));
  const int ctx = std::max(64, opts.max_context);
  const int global_pool_tokens = (opts.kv_pool_tokens > 0)
                                     ? std::max(ctx, opts.kv_pool_tokens)
                                     : (ctx * slots);
  p.kv_pool_tokens = global_pool_tokens;
  uint64_t kv_opt_total = 0;
  uint64_t kv_naive_total = 0;
  const double tp2_r0_for_split =
      (tp == 2)
          ? static_cast<double>(canonical_tp2_ratio0(
                asym_tp ? ((opts.tp_rank_index == 1) ? (1.0 - rank_share) : rank_share) : 0.5))
          : 0.5;
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[l];
    const int n_h_local = (tp > 1) ? ((ls.n_head + tp - 1) / tp) : ls.n_head;
    const int gqa = std::max(1, ls.n_head / std::max(1, ls.n_head_kv));
    int n_hkv_local = ls.n_head_kv;
    if (tp > 1) {
      if (tp == 2) {
        // P1-5/P1-6: Single-source aligned complement split shared identically with `tp2_engine.cu`!
        const auto hs = compute_tp2_layer_head_split(ls, tp2_r0_for_split);
        n_hkv_local = (opts.tp_rank_index == 1) ? hs.kv1 : hs.kv0;
      } else if (asym_tp && ls.n_head_kv >= tp) {
        n_hkv_local = std::clamp(static_cast<int>(std::lround(ls.n_head_kv * rank_share)), 1, ls.n_head_kv - 1);
      } else if (ls.n_head_kv >= tp && (ls.n_head_kv % tp == 0)) {
        n_hkv_local = ls.n_head_kv / tp;
      } else {
        n_hkv_local = std::max(1, (n_h_local + gqa - 1) / gqa);
      }
    }
    const int kv_dim_local = n_hkv_local * ls.head_dim;

    // Naive baseline is always FP16 full-context (2 B * K + V on all layers x slots).
    kv_naive_total += static_cast<uint64_t>(ctx) * static_cast<uint64_t>(slots) * 2ull * kv_dim_local * 2ull;

    const int swa_alloc_toks =
        ls.is_sliding
            ? compute_swa_kv_alloc_tokens(ls.sliding_window, ctx, std::max(1, opts.prefill_chunk_tokens),
                                          std::max(32, opts.spec_window_m))
            : 0;
    const uint64_t eff_tokens_total =
        ls.is_sliding
            ? (static_cast<uint64_t>(swa_alloc_toks) * static_cast<uint64_t>(slots))
            : static_cast<uint64_t>(global_pool_tokens);
    // Both `HybridDenseEngine` and `Tp2DenseEngine` allocate separate `d_k_cache` and `d_v_cache` buffers
    // (`2 * kv_dim_local`) even on `k_eq_v` layers (Gemma-4 applies weighted k_norm + RoPE to K and weightless
    // v_norm without RoPE to V, so cached K and V tensors differ). Match exact GPU VRAM allocation here.
    kv_opt_total += static_cast<uint64_t>(
        std::ceil(static_cast<double>(eff_tokens_total) * 2.0 * kv_dim_local * elem_bytes));
  }
  p.kv_cache_vram_bytes = kv_opt_total;
  p.naive_kv_cache_bytes = kv_naive_total;

  // Per-GPU sharded layer sizes under TP=tp (exact integer head/FFN block shares for TP=2, P1-6):
  std::vector<uint64_t> eff_layer_attn_bytes(static_cast<size_t>(m.n_layer), 0);
  std::vector<uint64_t> eff_layer_ffn_bytes(static_cast<size_t>(m.n_layer), 0);
  uint64_t eff_bytes_attn_total = 0;
  uint64_t eff_bytes_ffn_total = 0;
  for (int l = 0; l < m.n_layer; ++l) {
    if (tp == 2) {
      const auto hs = compute_tp2_layer_head_split(m.layers[static_cast<size_t>(l)], tp2_r0_for_split);
      const double attn_f = (opts.tp_rank_index == 1) ? hs.attn_f1 : hs.attn_f0;
      const double ffn_f = (opts.tp_rank_index == 1) ? hs.ffn_f1 : hs.ffn_f0;
      eff_layer_attn_bytes[static_cast<size_t>(l)] =
          static_cast<uint64_t>(std::llround(static_cast<double>(m.layer_attn_bytes[l]) * attn_f));
      eff_layer_ffn_bytes[static_cast<size_t>(l)] =
          static_cast<uint64_t>(std::llround(static_cast<double>(m.layer_ffn_bytes[l]) * ffn_f));
    } else {
      eff_layer_attn_bytes[static_cast<size_t>(l)] =
          asym_tp ? static_cast<uint64_t>(std::ceil(static_cast<double>(m.layer_attn_bytes[l]) * rank_share))
                  : ((m.layer_attn_bytes[l] + static_cast<uint64_t>(tp - 1)) / static_cast<uint64_t>(tp));
      eff_layer_ffn_bytes[static_cast<size_t>(l)] =
          asym_tp ? static_cast<uint64_t>(std::ceil(static_cast<double>(m.layer_ffn_bytes[l]) * rank_share))
                  : ((m.layer_ffn_bytes[l] + static_cast<uint64_t>(tp - 1)) / static_cast<uint64_t>(tp));
    }
    eff_bytes_attn_total += eff_layer_attn_bytes[static_cast<size_t>(l)];
    eff_bytes_ffn_total += eff_layer_ffn_bytes[static_cast<size_t>(l)];
  }
  // Reserve VRAM whenever speculative decoding is enabled OR an external file drafter is actually loaded in VRAM.
  p.drafter_vram_bytes = (opts.spec_window_m > 1 || opts.drafter_loaded) ? opts.drafter_vram_bytes : 0;
  // Under TP>1, LM head is vocab-sharded across TP ranks unless Rank 0 explicitly retains the full head
  // (e.g. single-GPU DFlash sharing Rank 0's output head when DFlash itself is not TP2-sharded).
  uint64_t eff_bytes_head = m.bytes_head;
  if (tp > 1 && !opts.tp_keep_full_head_on_rank0) {
    if (tp == 2) {
      const auto vs = compute_tp2_head_vocab_split(m.n_vocab, tp2_r0_for_split);
      const double vf = (opts.tp_rank_index == 1) ? vs.f1 : vs.f0;
      eff_bytes_head = static_cast<uint64_t>(std::llround(static_cast<double>(m.bytes_head) * vf));
    } else {
      eff_bytes_head = asym_tp ? static_cast<uint64_t>(std::ceil(static_cast<double>(m.bytes_head) * rank_share))
                               : ((m.bytes_head + static_cast<uint64_t>(tp - 1)) / static_cast<uint64_t>(tp));
    }
  }

  // 3. Exact Activation + Prefill/DMA Staging Workspace (model-dimension exact for mb=prefill_chunk_tokens,
  //    d_logits, global KV scratch tokens, PLE scratch & LoRA FP32 weights; preserves 264 MiB floor for smaller models).
  uint64_t max_l_ffn = 0;
  for (uint64_t fb : eff_layer_ffn_bytes) max_l_ffn = std::max(max_l_ffn, fb);
  int max_q_local = 0, max_kv_local = 0, max_ff_local = 0;
  bool any_attn_gate = false;
  uint64_t glob_scratch_kv_bytes = 0;
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[l];
    int n_h_local = ls.n_head;
    int n_hkv_local = ls.n_head_kv;
    int ff_local = ls.n_ff;
    if (tp > 1) {
      if (tp == 2) {
        const auto hs = compute_tp2_layer_head_split(ls, tp2_r0_for_split);
        n_h_local = (opts.tp_rank_index == 1) ? hs.h1 : hs.h0;
        n_hkv_local = (opts.tp_rank_index == 1) ? hs.kv1 : hs.kv0;
        ff_local = (opts.tp_rank_index == 1) ? hs.ff1 : hs.ff0;
      } else {
        n_h_local = asym_tp ? std::clamp(static_cast<int>(std::lround(ls.n_head * rank_share)), 1, std::max(1, ls.n_head - 1))
                            : ((ls.n_head + tp - 1) / tp);
        const int gqa = std::max(1, ls.n_head / std::max(1, ls.n_head_kv));
        if (asym_tp && ls.n_head_kv >= tp) {
          n_hkv_local = std::clamp(static_cast<int>(std::lround(ls.n_head_kv * rank_share)), 1, ls.n_head_kv - 1);
        } else if (ls.n_head_kv >= tp && (ls.n_head_kv % tp == 0)) {
          n_hkv_local = ls.n_head_kv / tp;
        } else {
          n_hkv_local = std::max(1, (n_h_local + gqa - 1) / gqa);
        }
        const int tot_blks = (ls.n_ff + 127) / 128;
        ff_local = asym_tp ? (std::clamp(static_cast<int>(std::lround(tot_blks * rank_share)), 1, std::max(1, tot_blks - 1)) * 128)
                           : (((tot_blks + tp - 1) / tp) * 128);
      }
    }
    const int kv_dim_local = n_hkv_local * ls.head_dim;
    max_q_local = std::max(max_q_local, n_h_local * ls.head_dim);
    max_kv_local = std::max(max_kv_local, kv_dim_local);
    max_ff_local = std::max(max_ff_local, ff_local);
    if (ls.has_attn_gate) any_attn_gate = true;
    if (!ls.is_sliding) {
      // Engines allocate `(global_scratch_base + kMaxSpecWindow + 8)` tokens per global layer (`+40` scratch slots).
      glob_scratch_kv_bytes += static_cast<uint64_t>(
          std::ceil(static_cast<double>(std::max(32, opts.spec_window_m) + 8) * 2.0 * kv_dim_local * elem_bytes));
    }
  }
  const uint64_t mb_ws = static_cast<uint64_t>(std::max(1, opts.prefill_chunk_tokens));
  const int max_k_local = std::max({m.n_embd, max_q_local, max_ff_local});
  const uint64_t max_nb128_local = static_cast<uint64_t>((max_k_local + 127) / 128);
  const int vocab_local =
      (tp > 1 && !opts.tp_keep_full_head_on_rank0)
          ? ((tp == 2)
                 ? ([&]() {
                     const auto vs = compute_tp2_head_vocab_split(m.n_vocab, tp2_r0_for_split);
                     return (opts.tp_rank_index == 1) ? vs.v1 : vs.v0;
                   }())
                 : (asym_tp ? std::clamp(static_cast<int>(std::lround(m.n_vocab * rank_share)), 1, std::max(1, m.n_vocab - 1))
                            : ((m.n_vocab + tp - 1) / tp)))
          : m.n_vocab;
  const uint64_t base_ws = compute_dense_base_workspace_bytes(
      m.n_embd, max_q_local, max_kv_local, max_ff_local, any_attn_gate, vocab_local,
      glob_scratch_kv_bytes, tp, opts.prefill_chunk_tokens, opts.spec_window_m,
      m.n_layer, m.ple_dim, m.bytes_ple_vram);
  p.ple_lora_vram_bytes = m.bytes_ple_vram + opts.lora_vram_bytes;
  p.mmproj_vram_bytes = opts.mmproj_vram_bytes;
  const uint64_t all_vram_needed = p.kv_cache_vram_bytes + base_ws + p.ple_lora_vram_bytes +
                                   p.drafter_vram_bytes + p.mmproj_vram_bytes +
                                   eff_bytes_head + m.bytes_norms + eff_bytes_attn_total + eff_bytes_ffn_total;
  const bool fits_all_vram = (all_vram_needed <= p.usable_vram_budget);
  if (tp > 1 && !fits_all_vram) {
    vx::fail(
        "dense_planner: TP={} requires 100% Full-VRAM per GPU (CPU/DMA FFN offload is not implemented in TP>1), "
        "but {:.2f} GiB/GPU is required vs {:.2f} GiB usable VRAM/GPU "
        "(use a lower quantization tier, reduce --ctx, disable --drafter, or use GPUs with more VRAM)",
        tp, all_vram_needed / 1073741824.0, p.usable_vram_budget / 1073741824.0);
  }

  // When text FFN already requires CPU/DMA offloading (`!fits_all_vram`), reserve the transient vision
  // activation peak (`opts.mmproj_offload_activation_bytes`) ahead of text FFN placement inside
  // `usable_vram_budget` so greedy FFN allocation never starves streaming/hybrid 1792x1792 vision encodes
  // (independent of `--vram-margin-mb` or WDDM compositor margin). When text fits 100% in VRAM
  // (`fits_all_vram == true`), preserve 0% text FFN offload and claim optional vision VRAM afterward.
  uint64_t mmproj_opt_rem = opts.mmproj_optional_vram_bytes;
  if (!fits_all_vram && opts.mmproj_offload_activation_bytes > 0) {
    p.mmproj_vram_bytes += opts.mmproj_offload_activation_bytes;
    mmproj_opt_rem = (mmproj_opt_rem > opts.mmproj_offload_activation_bytes)
                         ? (mmproj_opt_rem - opts.mmproj_offload_activation_bytes)
                         : 0ull;
  }

  // Reserve exact 2-layer prefill CPU-stream + decode DMA ping-pong buffers + non-SP `d_xq` & router scratch
  // when model spills to host RAM (`!fits_all_vram`). Do NOT cap below `2 * max_l_ffn` (needed for 70B 252 MiB/layer).
  const uint64_t hybrid_extra_ws =
      (!fits_all_vram)
          ? (mb_ws * max_nb128_local * 144ull /* d_xq FitqAct128 */ +
             static_cast<uint64_t>(std::max(32, opts.spec_window_m)) * static_cast<uint64_t>(max_ff_local) * sizeof(float) +
             64ull * 1024 * 1024 /* CUDA/cuBLAS allocator fragmentation cushion when VRAM is filled to capacity */)
          : 0ull;
  p.dma_pingpong_vram_bytes =
      (!fits_all_vram) ? (max_l_ffn * 2ull + 16ull * 1024 * 1024) : 0ull;
  p.workspace_vram_bytes = base_ws + p.dma_pingpong_vram_bytes + hybrid_extra_ws;
  p.host_embd_ple_bytes = m.bytes_embd + m.bytes_ple_ram;

  uint64_t rem_vram = p.usable_vram_budget;
  auto consume_vram = [&](uint64_t need) -> bool {
    if (rem_vram >= need) {
      rem_vram -= need;
      return true;
    }
    return false;
  };

  if (!consume_vram(p.kv_cache_vram_bytes + p.workspace_vram_bytes + p.ple_lora_vram_bytes)) {
    vx::fail("dense_planner: KV cache + workspace + PLE/LoRA ({:.2f} GiB) exceeds usable VRAM ({:.2f} GiB)",
             (p.kv_cache_vram_bytes + p.workspace_vram_bytes + p.ple_lora_vram_bytes) / 1073741824.0,
             p.usable_vram_budget / 1073741824.0);
  }
  if (p.drafter_vram_bytes > 0 && !consume_vram(p.drafter_vram_bytes)) {
    p.drafter_vram_bytes = 0;
  }

  // Pin Head + Norms + All Attention layers in VRAM.
  const uint64_t head_and_norms = eff_bytes_head + m.bytes_norms;
  if (consume_vram(head_and_norms)) {
    p.pinned_head_vram_bytes = head_and_norms;
    p.head_in_vram = true;
  } else {
    p.pinned_head_vram_bytes = m.bytes_norms;
    p.head_in_vram = (eff_bytes_head == 0);
    consume_vram(std::min(rem_vram, m.bytes_norms));
    p.host_avx2_ram_bytes += eff_bytes_head;
  }

  std::vector<int> attn_order;
  for (int l = 0; l < m.n_layer; ++l) if (!m.layers[l].is_sliding) attn_order.push_back(l);
  for (int l = 0; l < m.n_layer; ++l) if (m.layers[l].is_sliding) attn_order.push_back(l);
  for (int l : attn_order) {
    if (consume_vram(eff_layer_attn_bytes[static_cast<size_t>(l)])) {
      p.layers[l].attn_in_vram = true;
      p.pinned_attn_vram_bytes += eff_layer_attn_bytes[static_cast<size_t>(l)];
      ++p.attn_layers_in_vram;
    } else {
      p.layers[l].attn_in_vram = false;
      p.host_avx2_ram_bytes += eff_layer_attn_bytes[static_cast<size_t>(l)];
    }
  }

  // Reserve mandatory Vision Encoder (--mmproj) weights + activation headroom before Static FFN claims remaining VRAM.
  // Never silently shrink the mandatory reserve below what VisionEncoder requires (prevents runtime image-encode OOM).
  if (p.mmproj_vram_bytes > 0) {
    if (!consume_vram(p.mmproj_vram_bytes)) {
      vx::fail(
          "dense_planner: insufficient VRAM for mandatory vision reserve ({:.1f} MiB required, {:.1f} MiB remaining; "
          "reduce --ctx, disable --drafter, use --kv-q8, or omit --mmproj)",
          p.mmproj_vram_bytes / 1048576.0, rem_vram / 1048576.0);
    }
  }

  // 4. Prioritize pinning the 10 Global reasoning layers' FFNs in VRAM if possible, OR symmetric split across Local layers!
  // Wait: symmetric per-layer split keeps EVERY layer balanced (`GPU || PCIe || AVX2`) with zero bursty stalls.
  // When GeGLU dynamic sparsity (`cpu_geglu_skip_ratio > 0`) is enabled:
  //   Each CPU-spilled block keeps its `W_gate` (`1/3` of block bytes) in GPU VRAM (`vram_cpu_gate_router_bytes`),
  //   leaving only `W_up + W_down^T` (`2/3` of block bytes) on CPU, and CPU only reads `(1 - skip_ratio)` of those!
  const double skip_r = (m.act == model::ActKind::GeGLU) ? std::clamp(opts.cpu_geglu_skip_ratio, 0.0, 0.85) : 0.0;
  const bool use_vram_gate_router = (skip_r > 0.01);

  int64_t total_blocks_all = 0;
  for (int l = 0; l < m.n_layer; ++l) {
    p.layers[l].layer_idx = l;
    const int full_blks = m.layers[l].n_ff / 128;
    if (tp == 2) {
      const auto hs = compute_tp2_layer_head_split(m.layers[static_cast<size_t>(l)], tp2_r0_for_split);
      const int ff_l = (opts.tp_rank_index == 1) ? hs.ff1 : hs.ff0;
      p.layers[l].total_ffn_blocks128 = (ff_l + 127) / 128;
    } else {
      p.layers[l].total_ffn_blocks128 =
          (tp > 1) ? (asym_tp ? std::clamp(static_cast<int>(std::lround(full_blks * rank_share)), 1, std::max(1, full_blks - 1))
                              : ((full_blks + tp - 1) / tp))
                   : full_blks;
    }
    total_blocks_all += p.layers[l].total_ffn_blocks128;
  }

  // Effective CPU read throughput (accounting for pre-unpacked 132-byte zero-decode INT8 blocks in DDR4 vs compressed FITQ over PCIe!):
  // Note: `total_blocks_all` counts 128-neuron blocks (`n_ff / 128`), so total 128-element FITQ blocks across 3 matrices
  // (`gate`, `up`, `down`) is `3 * (total_blocks_all * 128) * (n_embd / 128) = 3 * total_blocks_all * n_embd`!
  double avg_fitq_blk_b = 50.0;
  if (total_blocks_all > 0 && m.n_embd > 0) {
    avg_fitq_blk_b = static_cast<double>(eff_bytes_ffn_total) /
                     (3.0 * static_cast<double>(total_blocks_all) * static_cast<double>(m.n_embd));
  }
  const bool can_unpack_i8 = (hw.host_ram_avail_bytes > (12ull * 1024 * 1024 * 1024));
  const double unpack_ratio = can_unpack_i8 ? (132.0 / std::max(34.0, avg_fitq_blk_b)) : 1.0;

  // When a dedicated VRAM block drafter (e.g. DFlash `B = 16`, `drafter_vram_bytes > 512 MiB`) executes sustained `M = 16`
  // verification windows every round, `sm_86` IMMA Tensor Core compute over PCIe DMA remains M-invariant while AVX2 CPU
  // MAC count scales linearly with `M`. Shift overflow toward PCIe DMA -> GPU Tensor Cores to equalize round latency!
  const bool sustained_large_m = (p.drafter_vram_bytes >= (512ull * 1024 * 1024)) && (opts.spec_window_m >= 8);
  const double batch_cpu_factor = sustained_large_m
                                      ? (1.0 / (1.0 + 0.17 * static_cast<double>(opts.spec_window_m - 1)))
                                      : ((opts.spec_window_m > 4) ? 0.90 : 1.0);
  const double m_cpu_eff = batch_cpu_factor * (use_vram_gate_router ? 0.68 : 1.0);
  const double active_frac = use_vram_gate_router ? (1.0 - skip_r) : 1.0;
  const double bw_dma = opts.enable_pcie_dma_overlap ? hw.pcie_h2d_bw_gbs : 0.0;
  const double cpu_bytes_factor = (use_vram_gate_router ? ((2.0 / 3.0) * active_frac) : 1.0) * unpack_ratio;
  const double eff_bw_cpu_logical = opts.enable_cpu_avx2_overlap
                                        ? ((hw.cpu_avx2_bw_gbs * m_cpu_eff) / std::max(0.1, cpu_bytes_factor))
                                        : 0.0;
  const double dma_share = (bw_dma + eff_bw_cpu_logical > 1e-6) ? (bw_dma / (bw_dma + eff_bw_cpu_logical)) : 0.0;

  // Compute how much VRAM we can devote to full VRAM blocks while reserving `1/3` gate bytes for any CPU-routed blocks!
  uint64_t total_ffn_bytes = eff_bytes_ffn_total;
  double vram_frac = 1.0;
  if (total_ffn_bytes > rem_vram) {
    if (use_vram_gate_router) {
      // Solve: v * Total + (1 - v) * (1 - dma_share) * (1/3) * Total <= rem_vram
      const double gate_tax = (1.0 - dma_share) * (1.0 / 3.0);
      const double rhs = static_cast<double>(rem_vram) / static_cast<double>(total_ffn_bytes);
      vram_frac = std::clamp((rhs - gate_tax) / std::max(1e-6, 1.0 - gate_tax), 0.0, 1.0);
    } else {
      vram_frac = std::clamp(static_cast<double>(rem_vram) / static_cast<double>(total_ffn_bytes), 0.0, 1.0);
    }
  }

  int64_t vram_blks_sum = 0, dma_blks_sum = 0, cpu_blks_sum = 0;
  uint64_t max_single_layer_dma = 0;

  for (int l = 0; l < m.n_layer; ++l) {
    auto& lp = p.layers[l];
    const int tot = lp.total_ffn_blocks128;
    const uint64_t b_per_blk = (tot > 0) ? (eff_layer_ffn_bytes[static_cast<size_t>(l)] / static_cast<uint64_t>(tot)) : 0;
    const uint64_t gate_b_per_blk = b_per_blk / 3;

    int v_blk = static_cast<int>(std::floor(tot * vram_frac + 1e-9));
    int over = tot - v_blk;
    int d_blk = 0, c_blk = 0;
    if (over > 0) {
      if (opts.enable_pcie_dma_overlap && opts.enable_cpu_avx2_overlap) {
        d_blk = std::clamp(static_cast<int>(std::nearbyint(over * dma_share)), 0, over);
        c_blk = over - d_blk;
      } else if (opts.enable_pcie_dma_overlap) {
        d_blk = over;
      } else {
        c_blk = over;
      }
    }

    uint64_t vram_need_l = static_cast<uint64_t>(v_blk) * b_per_blk +
                           (use_vram_gate_router ? static_cast<uint64_t>(c_blk) * gate_b_per_blk : 0ull);
    while (v_blk > 0 && vram_need_l > rem_vram) {
      --v_blk;
      ++c_blk;
      vram_need_l = static_cast<uint64_t>(v_blk) * b_per_blk +
                    (use_vram_gate_router ? static_cast<uint64_t>(c_blk) * gate_b_per_blk : 0ull);
    }
    const bool gate_fits = (vram_need_l <= rem_vram);
    if (gate_fits) {
      rem_vram -= vram_need_l;
      lp.cpu_gate_in_vram = (use_vram_gate_router && c_blk > 0);
    } else {
      const uint64_t plain_v = static_cast<uint64_t>(v_blk) * b_per_blk;
      rem_vram -= std::min(rem_vram, plain_v);
      lp.cpu_gate_in_vram = false;
    }

    lp.vram_ffn_blocks128 = v_blk;
    lp.dma_ffn_blocks128 = d_blk;
    lp.cpu_ffn_blocks128 = c_blk;

    p.static_ffn_vram_bytes += static_cast<uint64_t>(v_blk) * b_per_blk;
    const uint64_t l_dma_bytes = static_cast<uint64_t>(d_blk) * b_per_blk;
    p.host_pinned_dma_bytes += l_dma_bytes;
    max_single_layer_dma = std::max(max_single_layer_dma, l_dma_bytes);

    if (lp.cpu_gate_in_vram) {
      const uint64_t gb = static_cast<uint64_t>(c_blk) * gate_b_per_blk;
      const uint64_t udb = static_cast<uint64_t>(c_blk) * (b_per_blk - gate_b_per_blk);
      p.vram_cpu_gate_router_bytes += gb;
      p.host_avx2_ram_bytes += udb;
      p.host_avx2_active_bytes += static_cast<uint64_t>(std::ceil(udb * active_frac));
    } else {
      const uint64_t cb = static_cast<uint64_t>(c_blk) * b_per_blk;
      p.host_avx2_ram_bytes += cb;
      p.host_avx2_active_bytes += cb;
    }

    vram_blks_sum += v_blk;
    dma_blks_sum += d_blk;
    cpu_blks_sum += c_blk;
  }

  // Exact-size the 2-slot DMA + 2-slot Prefill CPU ping-pong buffers and pour any reclaimed VRAM back into static VRAM FFN!
  uint64_t max_single_layer_cpu = 0;
  for (int l = 0; l < m.n_layer; ++l) {
    const int tot = p.layers[l].total_ffn_blocks128;
    const uint64_t b_per_blk = (tot > 0) ? (eff_layer_ffn_bytes[static_cast<size_t>(l)] / static_cast<uint64_t>(tot)) : 0;
    max_single_layer_cpu = std::max(max_single_layer_cpu, static_cast<uint64_t>(p.layers[l].cpu_ffn_blocks128) * b_per_blk);
  }
  const uint64_t exact_pp = ((dma_blks_sum > 0) ? (2ull * max_single_layer_dma) : 0ull) +
                            ((cpu_blks_sum > 0) ? (2ull * max_single_layer_cpu) : 0ull) +
                            ((dma_blks_sum + cpu_blks_sum > 0) ? (4ull * 1024 * 1024) : 0ull);
  if (exact_pp < p.dma_pingpong_vram_bytes) {
    const uint64_t refund = p.dma_pingpong_vram_bytes - exact_pp;
    p.dma_pingpong_vram_bytes = exact_pp;
    p.workspace_vram_bytes = base_ws + exact_pp + hybrid_extra_ws;
    rem_vram += refund;
  }

  for (int l : attn_order) {
    if (rem_vram == 0) break;
    auto& lp = p.layers[l];
    const int tot = lp.total_ffn_blocks128;
    const uint64_t b_per_blk = (tot > 0) ? (eff_layer_ffn_bytes[static_cast<size_t>(l)] / static_cast<uint64_t>(tot)) : 0;
    const uint64_t gate_b = b_per_blk / 3;
    if (b_per_blk == 0) continue;

    while (lp.cpu_ffn_blocks128 > 0 || lp.dma_ffn_blocks128 > 0) {
      const double cur_spill = static_cast<double>(lp.cpu_ffn_blocks128 + lp.dma_ffn_blocks128);
      const bool prefer_cpu = (lp.dma_ffn_blocks128 == 0) ||
                              (lp.cpu_ffn_blocks128 > 0 &&
                               (static_cast<double>(lp.cpu_ffn_blocks128) / cur_spill) >= (1.0 - dma_share));
      const bool take_cpu = prefer_cpu && (lp.cpu_ffn_blocks128 > 0);
      const uint64_t net_vram_cost = (take_cpu && lp.cpu_gate_in_vram) ? (b_per_blk - gate_b) : b_per_blk;
      if (rem_vram < net_vram_cost) break;
      rem_vram -= net_vram_cost;
      p.static_ffn_vram_bytes += b_per_blk;
      ++lp.vram_ffn_blocks128;
      ++vram_blks_sum;
      if (take_cpu) {
        --lp.cpu_ffn_blocks128;
        --cpu_blks_sum;
        if (lp.cpu_gate_in_vram) {
          p.vram_cpu_gate_router_bytes -= gate_b;
          const uint64_t udb = b_per_blk - gate_b;
          p.host_avx2_ram_bytes -= udb;
          p.host_avx2_active_bytes = (p.host_avx2_active_bytes > static_cast<uint64_t>(udb * active_frac))
                                         ? (p.host_avx2_active_bytes - static_cast<uint64_t>(udb * active_frac))
                                         : 0;
          if (lp.cpu_ffn_blocks128 == 0) lp.cpu_gate_in_vram = false;
        } else {
          p.host_avx2_ram_bytes -= b_per_blk;
          p.host_avx2_active_bytes -= b_per_blk;
        }
      } else {
        --lp.dma_ffn_blocks128;
        --dma_blks_sum;
        p.host_pinned_dma_bytes -= b_per_blk;
      }
    }
  }

  // Claim optional Vision Encoder VRAM (auto/hybrid mode) purely from spare VRAM remaining AFTER text FFN placement.
  if (mmproj_opt_rem > 0 && rem_vram > 0) {
    const uint64_t extra_mm = std::min(rem_vram, mmproj_opt_rem);
    p.mmproj_vram_bytes += extra_mm;
    rem_vram -= extra_mm;
  }

  p.total_vram_used_bytes = p.kv_cache_vram_bytes + p.workspace_vram_bytes + p.ple_lora_vram_bytes +
                            p.drafter_vram_bytes + p.mmproj_vram_bytes + p.pinned_head_vram_bytes +
                            p.pinned_attn_vram_bytes + p.static_ffn_vram_bytes + p.vram_cpu_gate_router_bytes;

  if (total_blocks_all > 0) {
    p.ffn_vram_ratio = static_cast<double>(vram_blks_sum) / total_blocks_all;
    p.ffn_dma_ratio = static_cast<double>(dma_blks_sum) / total_blocks_all;
    p.ffn_cpu_ratio = static_cast<double>(cpu_blks_sum) / total_blocks_all;
  }

  // 5. Roofline timing with Zero-Copy Spin-Doorbell (2.6 us RTT!) + Dual-NUMA `vpmaddubsw` + PCIe Full-Step Overlap:
  const uint64_t active_kv_bytes = std::min<uint64_t>(p.kv_cache_vram_bytes, 256ull * 1024 * 1024);
  const uint64_t gpu_bytes_read = p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes +
                                  p.static_ffn_vram_bytes + p.vram_cpu_gate_router_bytes +
                                  p.host_pinned_dma_bytes + active_kv_bytes;
  p.est_gpu_compute_ms = (static_cast<double>(gpu_bytes_read) / 1e9) / std::max(10.0, hw.gddr_bw_gbs) * 1000.0;
  p.est_pcie_dma_ms = (p.host_pinned_dma_bytes > 0 && bw_dma > 0.1)
                          ? ((static_cast<double>(p.host_pinned_dma_bytes) / 1e9) / bw_dma * 1000.0)
                          : 0.0;
  const double cpu_phys_bw = hw.cpu_avx2_bw_gbs * m_cpu_eff;
  p.est_cpu_avx2_ms = (p.host_avx2_active_bytes > 0 && cpu_phys_bw > 0.1)
                          ? ((static_cast<double>(p.host_avx2_active_bytes) * unpack_ratio / 1e9) / cpu_phys_bw * 1000.0)
                          : 0.0;

  const double attn_head_ms = (static_cast<double>(p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes + active_kv_bytes) / 1e9) /
                              std::max(10.0, hw.gddr_bw_gbs) * 1000.0;
  const double gpu_ffn_ms = std::max(0.0, p.est_gpu_compute_ms - attn_head_ms);
  // Zero-copy spin-doorbell / NVLink TORQ / PCIe-Host LL8 collective roofline latency:
  const double tp_scale_m1 = (tp >= 4) ? (p.tp_nvlink ? 1.4 : 1.8) : 1.0;
  const double tp_scale_m16 = (tp >= 4) ? (p.tp_nvlink ? 1.5 : 1.9) : 1.0;
  const double tp_ar_m1_ms = (tp > 1) ? (2.0 * m.n_layer * (p.tp_nvlink ? 0.004 : 0.025) * tp_scale_m1) : 0.0;
  const double tp_ar_m16_ms = (tp > 1) ? (2.0 * m.n_layer * (p.tp_nvlink ? 0.014 : 0.110) * tp_scale_m16) : 0.0;
  const double sync_overhead_ms = ((p.host_avx2_active_bytes > 0) ? (m.n_layer * 0.004) : 0.15) + tp_ar_m1_ms;

  p.est_ar_step_ms = std::max(attn_head_ms + std::max(gpu_ffn_ms, p.est_cpu_avx2_ms), p.est_pcie_dma_ms) + sync_overhead_ms;
  p.est_ar_tok_s = 1000.0 / std::max(0.1, p.est_ar_step_ms);

  p.est_draft_ms = (p.drafter_vram_bytes > 0)
                       ? ((static_cast<double>(p.drafter_vram_bytes) / 1e9) / std::max(50.0, hw.gddr_bw_gbs) * 1000.0 * 3.0 + 0.8)
                       : 0.20;
  const double verify_compute_ms = attn_head_ms * 1.05 + std::max(gpu_ffn_ms * 1.04, p.est_cpu_avx2_ms);
  const double verify_sync_ms = ((p.host_avx2_active_bytes > 0) ? (m.n_layer * 0.004) : 0.15) + tp_ar_m16_ms;
  p.est_verify_step_ms = std::max(p.est_draft_ms + verify_compute_ms, p.est_pcie_dma_ms) + verify_sync_ms;

  p.est_spec_prose_tok_s = 4.5 * 1000.0 / std::max(0.2, p.est_verify_step_ms);
  p.est_spec_code_tok_s = 8.5 * 1000.0 / std::max(0.2, p.est_verify_step_ms);

  const uint64_t prefill_h2d_bytes = p.host_pinned_dma_bytes + p.host_avx2_ram_bytes;
  const double pf_chunks_4k = 4096.0 / 512.0;
  const double prefill_h2d_s = (prefill_h2d_bytes > 0)
                                   ? (pf_chunks_4k * (static_cast<double>(prefill_h2d_bytes) / 1e9) /
                                      std::max(1.0, hw.pcie_h2d_bw_gbs))
                                   : 0.0;
  double eff_tc_tops = std::max(40.0, hw.gddr_bw_gbs * 0.125);
  if (hw.cc_major == 7 && hw.cc_minor == 0) {
    eff_tc_tops = 102.0;  // Volta GV100 (Tesla V100): 125 TFLOPS HMMA.884 FP16->FP32 peak (~102 TFLOPS sustained + strip unpack)
  } else if (hw.cc_major == 7) {
    eff_tc_tops = 52.0;   // Turing TU104 (Tesla T4): 65 TFLOPS FP16 Tensor Core peak
  }
  const double prefill_4k_ops = 2.0 * static_cast<double>(m.total_params()) * 4096.0;
  const double prefill_tp_ar_s =
      (tp > 1) ? (2.0 * m.n_layer * (4096.0 * static_cast<double>(m.n_embd) * 4.0) * ((tp >= 4) ? 1.5 : 1.0) /
                  (p.tp_nvlink ? 45e9 : 11e9))
               : 0.0;
  const double prefill_compute_s = prefill_4k_ops / (eff_tc_tops * static_cast<double>(tp) * 1e12) + prefill_tp_ar_s + 0.12;
  p.est_prefill_tok_s = 4096.0 / (std::max(prefill_compute_s, prefill_h2d_s) + 0.02);

  return p;
}

std::string format_split_plan(const model::DenseModelSpec& m, const SplitPlan& p) {
  auto gib = [](uint64_t b) { return static_cast<double>(b) / 1073741824.0; };
  auto mib = [](uint64_t b) { return static_cast<double>(b) / 1048576.0; };

  std::string numa_str = "all";
  if (!p.hw.active_numa_nodes.empty()) {
    numa_str = "";
    for (size_t i = 0; i < p.hw.active_numa_nodes.size(); ++i) {
      if (i > 0) numa_str += ",";
      numa_str += std::to_string(p.hw.active_numa_nodes[i]);
    }
  }

  std::string out;
  out += std::format("================================================================================\n");
  out += std::format(" VoltaXceed-Dense v0.1 (`vxd`) sm_70 / sm_86 Full-VRAM & 3-Way Hybrid Plan\n");
  out += std::format("================================================================================\n");
  out += std::format(" Model          : {} ({}, {}, {:.2f}B params, {} layers)\n",
                     m.name, model::family_name(m.family), model::act_name(m.act),
                     m.total_params() / 1e9, m.n_layer);
  out += std::format(" Attention Topo : {} Local SWA + {} Global ({} K==V unified) | Tied Head: {}\n",
                     m.count_sliding_layers(), m.count_global_layers(), m.count_k_eq_v_layers(),
                     m.tied_lm_head ? "yes" : "no");
  out += std::format(" Weight Recipe  : Attn={} | LocalFFN={} | GlobalFFN={} | Eff={:.2f} bpw ({:.2f} GiB)\n",
                     vx::ggml_type_name(m.attn_type), vx::ggml_type_name(m.ffn_type),
                     vx::ggml_type_name(m.global_ffn_type), m.effective_bpw(), gib(m.total_model_bytes()));
  if (p.tp_world > 1) {
    out += std::format(" Target GPU     : {}x {} [TP={} {}] | Usable {:.2f} / {:.2f} GiB per GPU ({})\n",
                       p.tp_world, p.hw.gpu_name, p.tp_world,
                       p.tp_nvlink ? "NVLink P2P" : "PCIe Host",
                       gib(p.usable_vram_budget), gib(p.hw.vram_total_bytes),
                       p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM2");
    out += std::format(" Bandwidths     : HBM/GDDR {:.1f} GB/s/GPU ({:.1f} GB/s agg.) | PCIe H2D {:.2f} GB/s | NUMA[{}] INT8-AVX2 {:.1f} GB/s ({} cores)\n",
                       p.hw.gddr_bw_gbs, p.hw.gddr_bw_gbs * p.tp_world, p.hw.pcie_h2d_bw_gbs, numa_str, p.hw.cpu_avx2_bw_gbs, p.hw.cpu_workers);
    out += std::format("--------------------------------------------------------------------------------\n");
    out += std::format(" Per-GPU VRAM Allocation Ledger ({:.2f} / {:.2f} GiB used on Rank 0):\n",
                       gib(p.total_vram_used_bytes), gib(p.usable_vram_budget));
  } else {
    out += std::format(" Target GPU     : {} | Usable {:.2f} / {:.2f} GiB ({})\n",
                       p.hw.gpu_name, gib(p.usable_vram_budget), gib(p.hw.vram_total_bytes),
                       p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM2");
    out += std::format(" Bandwidths     : HBM/GDDR {:.1f} GB/s | PCIe H2D {:.2f} GB/s | NUMA[{}] INT8-AVX2 {:.1f} GB/s ({} cores)\n",
                       p.hw.gddr_bw_gbs, p.hw.pcie_h2d_bw_gbs, numa_str, p.hw.cpu_avx2_bw_gbs, p.hw.cpu_workers);
    out += std::format("--------------------------------------------------------------------------------\n");
    out += std::format(" VRAM Allocation Ledger ({:.2f} / {:.2f} GiB used):\n",
                       gib(p.total_vram_used_bytes), gib(p.usable_vram_budget));
  }
  const char* kv_lbl = p.opts.kv_q4_fwht ? "Q4-FWHT" : (p.opts.kv_fp8_or_q8 ? "INT8" : "FP16");
  if (p.max_slots > 1) {
    out += std::format("   - {} Paged KV (ctx={} x {} slots, pool={} tok) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                       kv_lbl, p.opts.max_context, p.max_slots, p.kv_pool_tokens, mib(p.kv_cache_vram_bytes),
                       gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                       gib(p.naive_kv_cache_bytes));
  } else {
    out += std::format("   - {} KV Cache (ctx={}) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                       kv_lbl, p.opts.max_context, mib(p.kv_cache_vram_bytes),
                       gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                       gib(p.naive_kv_cache_bytes));
  }
  out += std::format("   - Workspace + PingPong   : {:6.1f} MiB  (Exact 2-layer DMA ring: {:.1f} MiB)\n",
                     mib(p.workspace_vram_bytes), mib(p.dma_pingpong_vram_bytes));
  out += std::format("   - VRAM Drafter (M={:2d})    : {:6.1f} MiB\n",
                     p.opts.spec_window_m, mib(p.drafter_vram_bytes));
  if (p.mmproj_vram_bytes > 0) {
    out += std::format("   - Vision mmproj Reserve  : {:6.1f} MiB\n", mib(p.mmproj_vram_bytes));
  }
  out += std::format("   - Pinned Head + Norms    : {:6.2f} GiB\n", gib(p.pinned_head_vram_bytes));
  out += std::format("   - Pinned Attention       : {:6.2f} GiB  ({}/{} layers 100% in VRAM)\n",
                     gib(p.pinned_attn_vram_bytes), p.attn_layers_in_vram, m.n_layer);
  out += std::format("   - Static VRAM FFN        : {:6.2f} GiB  ({:5.1f}% of FFN 128-blocks)\n",
                     gib(p.static_ffn_vram_bytes), p.ffn_vram_ratio * 100.0);
  if (p.vram_cpu_gate_router_bytes > 0) {
    out += std::format("   - VRAM GeGLU Gate Router : {:6.2f} GiB  (Routes CPU FFN -> skips {:.0f}% cold channels!)\n",
                       gib(p.vram_cpu_gate_router_bytes), p.opts.cpu_geglu_skip_ratio * 100.0);
  }
  out += std::format(" Host Memory-Controller NUMA RAM Ledger:\n");
  out += std::format("   - Async PCIe DMA FFN     : {:6.2f} GiB  ({:5.1f}% of FFN 128-blocks -> Stream 1 H2D)\n",
                     gib(p.host_pinned_dma_bytes), p.ffn_dma_ratio * 100.0);
  out += std::format("   - Dual-NUMA INT8-AVX2    : {:6.2f} GiB  ({:5.1f}% of FFN -> Active read {:.2f} GiB/step!)\n",
                     gib(p.host_avx2_ram_bytes), p.ffn_cpu_ratio * 100.0, gib(p.host_avx2_active_bytes));
  if (p.host_embd_ple_bytes > 0) {
    out += std::format("   - Host TokenEmbd / PLE   : {:6.2f} GiB  (O(1) row gather)\n", gib(p.host_embd_ple_bytes));
  }
  out += std::format("--------------------------------------------------------------------------------\n");
  out += std::format(" Roofline Timing & Throughput Projection:\n");
  out += std::format("   - Step Overlap           : GPU {:.1f} ms || PCIe DMA {:.1f} ms || CPU AVX2 {:.1f} ms (+Draft {:.1f} ms)\n",
                     p.est_gpu_compute_ms, p.est_pcie_dma_ms, p.est_cpu_avx2_ms, p.est_draft_ms);
  out += std::format("   - Pure AR Decode (M=1)   : {:6.1f} tok/s  ({:.1f} ms/tok)\n",
                     p.est_ar_tok_s, p.est_ar_step_ms);
  out += std::format("   - SpecDecode Prose       : {:6.1f} tok/s  (E[tau] = 4.5, M = {})\n",
                     p.est_spec_prose_tok_s, p.opts.spec_window_m);
  out += std::format("   - SpecDecode Code/JSON   : {:6.1f} tok/s  (E[tau] = 8.5, M = {})\n",
                     p.est_spec_code_tok_s, p.opts.spec_window_m);
  out += std::format("   - Pure Prefill (4K)      : {:6.0f} tok/s  ({})\n",
                     p.est_prefill_tok_s,
                     (p.hw.cc_major == 7) ? "Volta sm_70 FP16 WMMA Tensor Core" : "Double-Buffered H2D + Tensor Core");
  out += std::format("================================================================================\n");
  return out;
}

uint64_t estimate_companion_drafter_vram_bytes(const model::DenseModelSpec& drafter_spec) {
  return drafter_spec.total_model_bytes() + kCompanionDrafterWorkspaceReserveBytes;
}

void validate_tensor_split_for_tp_world(int tp_world,
                                        const std::vector<float>& tensor_split,
                                        std::string_view cmd_name) {
  if (tensor_split.empty()) return;
  for (float w : tensor_split) {
    if (!(w > 0.0f) || !std::isfinite(w)) {
      vx::fail("{}: --tensor-split weights must be positive finite numbers", cmd_name);
    }
  }
  if (tp_world <= 1) {
    vx::fail("{}: --tensor-split requires multi-GPU TP=2 or TP=4 (got single-GPU TP=1)", cmd_name);
  }
  if (tp_world == 2) {
    if (tensor_split.size() != 2) {
      vx::fail("{}: TP=2 --tensor-split expects exactly 2 positive weights (got {})",
               cmd_name, tensor_split.size());
    }
    return;
  }
  if (tp_world == 4) {
    if (tensor_split.size() != 4) {
      vx::fail("{}: TP=4 --tensor-split expects exactly 4 equal positive weights (got {})",
               cmd_name, tensor_split.size());
    }
    double sum = 0.0;
    for (int r = 0; r < 4; ++r) sum += static_cast<double>(tensor_split[static_cast<size_t>(r)]);
    for (int r = 0; r < 4; ++r) {
      const double frac = static_cast<double>(tensor_split[static_cast<size_t>(r)]) / sum;
      if (std::abs(frac - 0.25) > 1e-3) {
        vx::fail("{}: asymmetric --tensor-split is supported only for TP=2; TP=4 requires 4 equal weights (e.g. 25,25,25,25)",
                 cmd_name);
      }
    }
    return;
  }
  vx::fail("{}: --tensor-split is supported only for TP=2 or TP=4 (got TP={})", cmd_name, tp_world);
}

std::vector<int> build_auto_ctx_probe_ladder(int max_ctx_cap, int ctx_train, int min_required_ctx) {
  const int lower = std::max(128, min_required_ctx);
  int upper = std::max(lower, max_ctx_cap);
  if (ctx_train > 0) upper = std::min(upper, ctx_train);
  if (upper < lower) return {};
  static constexpr int kTiers[] = {262144, 131072, 65536, 32768, 16384, 8192, 4096, 2048, 1024, 512, 256, 128};
  std::vector<int> out;
  out.reserve(16);
  if (max_ctx_cap >= lower && max_ctx_cap <= upper) out.push_back(max_ctx_cap);
  for (int c : kTiers) {
    if (c >= lower && c <= upper) out.push_back(c);
  }
  if (min_required_ctx >= lower && min_required_ctx <= upper) out.push_back(min_required_ctx);
  std::sort(out.begin(), out.end(), std::greater<int>());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

TopologySelection select_optimal_gpu_topology(
    const model::DenseModelSpec& model,
    const std::vector<GpuCandidate>& gpus,
    const std::vector<GpuPairLink>& links,
    const PlanOptions& base_opts,
    uint64_t drafter_vram_tp1,
    uint64_t drafter_vram_tp2,
    bool allow_tp2,
    uint64_t lora_vram_tp2,
    DrafterTopologyKind drafter_kind,
    bool tp_link_force_p2p,
    uint64_t drafter_vram_tp4,
    uint64_t lora_vram_tp4,
    int required_tp_world,
    const std::vector<float>& tensor_split,
    bool auto_ctx,
    int min_required_ctx,
    const std::function<uint64_t(int /*probe_ctx*/, int /*tp_world*/)>& drafter_vram_for_ctx_tp) {
  if (required_tp_world == 0 && !tensor_split.empty()) {
    required_tp_world = static_cast<int>(tensor_split.size());
  }
  if (!tensor_split.empty()) {
    validate_tensor_split_for_tp_world(required_tp_world, tensor_split, "select_optimal_gpu_topology");
  }
  TopologySelection sel;
  if (gpus.empty()) {
    if (required_tp_world > 1) {
      vx::fail("select_optimal_gpu_topology: --tensor-split requires {} GPUs, but 0 usable GPUs were found",
               required_tp_world);
    }
    sel.devices = {0};
    sel.tp_world = 1;
    sel.link_label = "single-gpu";
    sel.reason = "no probed GPUs; defaulting to device 0";
    return sel;
  }
  if (required_tp_world > 1 && static_cast<int>(gpus.size()) < required_tp_world) {
    vx::fail("select_optimal_gpu_topology: --tensor-split with {} weights requires at least {} usable GPUs (found {})",
             required_tp_world, required_tp_world, gpus.size());
  }

  auto make_env_single = [](const GpuCandidate& g) {
    HardwareEnvelope e;
    e.gpu_name = g.name;
    e.cc_major = g.cc_major > 0 ? g.cc_major : 7;
    e.cc_minor = g.cc_minor;
    e.is_wddm = g.is_wddm;
    e.vram_total_bytes = g.vram_total_bytes;
    e.vram_free_bytes = g.vram_free_bytes > 0 ? g.vram_free_bytes : g.vram_total_bytes;
    e.gddr_bw_gbs = g.hbm_bw_gbs > 10.0 ? g.hbm_bw_gbs : 320.0;
    return e;
  };

  bool is_dflash = false;
  bool can_shard_dflash_tp2 = false;
  bool can_shard_dflash_tp4 = false;
  switch (drafter_kind) {
    case DrafterTopologyKind::None:
    case DrafterTopologyKind::Companion:
      is_dflash = false;
      can_shard_dflash_tp2 = false;
      can_shard_dflash_tp4 = false;
      break;
    case DrafterTopologyKind::DFlashTp1:
      is_dflash = true;
      can_shard_dflash_tp2 = false;
      can_shard_dflash_tp4 = false;
      break;
    case DrafterTopologyKind::DFlashTp2:
      is_dflash = true;
      can_shard_dflash_tp2 = (drafter_vram_tp2 > 0);
      can_shard_dflash_tp4 = false;
      break;
    case DrafterTopologyKind::DFlashTp4:
      is_dflash = true;
      can_shard_dflash_tp2 = (drafter_vram_tp2 > 0);
      can_shard_dflash_tp4 = (drafter_vram_tp4 > 0);
      break;
    case DrafterTopologyKind::AutoLegacy:
    default:
      can_shard_dflash_tp2 = (drafter_vram_tp1 > 0 && drafter_vram_tp2 > 0 && drafter_vram_tp2 < drafter_vram_tp1);
      can_shard_dflash_tp4 = (drafter_vram_tp1 > 0 && drafter_vram_tp4 > 0 && drafter_vram_tp4 < drafter_vram_tp1);
      is_dflash = can_shard_dflash_tp2 || can_shard_dflash_tp4;
      break;
  }

  const bool force_drafter_reserve =
      (drafter_kind == DrafterTopologyKind::Companion ||
       drafter_kind == DrafterTopologyKind::DFlashTp1 ||
       drafter_kind == DrafterTopologyKind::DFlashTp2 ||
       drafter_kind == DrafterTopologyKind::DFlashTp4 ||
       (drafter_kind == DrafterTopologyKind::AutoLegacy &&
        (drafter_vram_tp1 > 0 || drafter_vram_tp2 > 0 || drafter_vram_tp4 > 0)));

  auto try_eval = [&](const HardwareEnvelope& env, int tp, bool nvlink, uint64_t df_vram,
                      bool keep_full_head_rank0,
                      bool& out_full_vram, double& out_ffn_ratio, uint64_t& out_spare) -> bool {
    PlanOptions o = base_opts;
    o.tp_world = tp;
    o.tp_nvlink = (tp > 1) && nvlink;
    o.max_slots = std::max(1, base_opts.max_slots);
    o.drafter_vram_bytes = df_vram;
    o.drafter_loaded = base_opts.drafter_loaded || (force_drafter_reserve && df_vram > 0);
    if (tp == 4 && (lora_vram_tp4 > 0 || lora_vram_tp2 > 0)) {
      o.lora_vram_bytes = (lora_vram_tp4 > 0) ? lora_vram_tp4 : lora_vram_tp2;
    } else if (tp > 1 && lora_vram_tp2 > 0) {
      o.lora_vram_bytes = lora_vram_tp2;
    }
    o.tp_keep_full_head_on_rank0 = (tp > 1) && keep_full_head_rank0;
    try {
      const auto sp = build_split_plan(model, env, o);
      out_full_vram = (sp.ffn_vram_ratio >= 0.999 && sp.attn_layers_in_vram == model.n_layer && sp.head_in_vram);
      out_ffn_ratio = sp.ffn_vram_ratio;
      out_spare = (sp.usable_vram_budget > sp.total_vram_used_bytes)
                      ? (sp.usable_vram_budget - sp.total_vram_used_bytes)
                      : 0ull;
      return true;
    } catch (...) {
      out_full_vram = false;
      out_ffn_ratio = 0.0;
      out_spare = 0ull;
      return false;
    }
  };

  // 1) Pick the best single GPU (most Full-VRAM fit -> highest free VRAM -> highest BW/CC).
  size_t best_single_idx = 0;
  bool best_single_full = false;
  double best_single_ffn = -1.0;
  uint64_t best_single_spare = 0;
  double best_single_score = -1e18;
  for (size_t i = 0; i < gpus.size(); ++i) {
    const auto env = make_env_single(gpus[i]);
    bool full = false;
    double ffn_r = 0.0;
    uint64_t spare = 0;
    const bool ok = try_eval(env, 1, false, drafter_vram_tp1, false, full, ffn_r, spare);
    const double free_gib = static_cast<double>(env.vram_free_bytes) / 1073741824.0;
    const double score = (ok ? 1e6 : 0.0) + (full ? 5e5 : 0.0) + ffn_r * 1e5 +
                         free_gib * 100.0 + env.gddr_bw_gbs * 0.25 + env.cc_major * 20.0;
    if (score > best_single_score) {
      best_single_score = score;
      best_single_idx = i;
      best_single_full = full;
      best_single_ffn = ffn_r;
      best_single_spare = spare;
    }
  }

  if ((gpus.size() < 2 || !allow_tp2) && required_tp_world <= 1) {
    const auto& g = gpus[best_single_idx];
    sel.devices = {g.device_id};
    sel.tp_world = 1;
    sel.link_label = "single-gpu";
    sel.reason = std::format("single GPU {} ({:.1f} GiB free, {:.0f}% FFN VRAM)",
                             g.device_id, g.vram_free_bytes / 1073741824.0,
                             std::max(0.0, best_single_ffn) * 100.0);
    return sel;
  }

  auto find_link = [&](int a, int b) -> GpuPairLink {
    for (const auto& lk : links) {
      if ((lk.dev_a == a && lk.dev_b == b) || (lk.dev_a == b && lk.dev_b == a)) return lk;
    }
    GpuPairLink def;
    def.dev_a = a;
    def.dev_b = b;
    return def;
  };

  // 2) Evaluate every candidate 2-GPU pair (preferring NVLink > PCIe P2P > Host-LL8, matching CC, max free VRAM).
  //    When explicit 2-weight `--tensor-split` is given (P1-4), evaluate BOTH rank orderings `(i, j)` & `(j, i)`
  //    using `resolve_tp2_asymmetric_split()` so pairs failing per-rank VRAM fit (e.g. 16GB+16GB NVLink at 75:25)
  //    are excluded and a fitting heterogeneous pair (e.g. 32GB+16GB) is selected!
  const bool has_explicit_tp2_split = (tensor_split.size() == 2);
  const int slots_topo = std::max(1, base_opts.max_slots);
  bool have_valid_pair = false;
  size_t best_a = 0, best_b = 1;
  GpuPairLink best_link{};
  bool best_eff_p2p = false;
  bool best_eff_nvlink = false;
  bool best_pair_asym = false;
  double best_pair_ratio0 = 0.5;
  uint64_t best_pair_spare = 0;
  double best_pair_score = -1e18;
  bool have_any_pair = false;
  size_t best_any_a = 0, best_any_b = 1;
  bool best_any_p2p = false, best_any_nvlink = false;
  double best_any_pair_score = -1e18;
  for (size_t i = 0; i < gpus.size(); ++i) {
    for (size_t j = i + 1; j < gpus.size(); ++j) {
      const auto lk = find_link(gpus[i].device_id, gpus[j].device_id);
      const bool eff_p2p = lk.p2p_supported &&
                           (tp_link_force_p2p || lk.p2p_atomic ||
                            lk.topo == vx::probe::PairTopo::Pix);
      const bool eff_nvlink = lk.nvlink_active && eff_p2p;
      const bool dflash_sharded = is_dflash && can_shard_dflash_tp2 && eff_p2p;
      const uint64_t df_vram = dflash_sharded ? drafter_vram_tp2 : drafter_vram_tp1;
      const bool need_full_head_rank0 = is_dflash && !dflash_sharded;

      // P1-6 & P1-7 & P1-8: Unified context ladder (down to 256/128) + context-dependent per-rank DFlash
      // reserve callback + unified `resolve_tp2_asymmetric_split()` with full `max(mandatory, post_engine_reserve)`
      // applied consistently to BOTH explicit `--tensor-split` AND `--tensor-split auto`!
      const std::vector<int> ctx_probes =
          auto_ctx ? build_auto_ctx_probe_ladder(base_opts.max_context, model.ctx_train, min_required_ctx)
                   : std::vector<int>{base_opts.max_context};
      auto eval_df_for_ctx = [&](int probe_ctx) -> uint64_t {
        if (drafter_vram_for_ctx_tp) {
          return drafter_vram_for_ctx_tp(probe_ctx, dflash_sharded ? 2 : 1);
        }
        return df_vram;
      };

      if (has_explicit_tp2_split) {
        const std::pair<size_t, size_t> orders[2] = {{i, j}, {j, i}};
        for (const auto [ia, ib] : orders) {
          const auto& ga = gpus[ia];
          const auto& gb = gpus[ib];
          int best_fit_ctx = 0;
          uint64_t best_est_gpu0 = 0, best_est_gpu1 = 0;
          double cand_ratio0 = 0.5;
          for (int probe_ctx : ctx_probes) {
            const uint64_t df_ctx = eval_df_for_ctx(probe_ctx);
            PlanOptions probe_po = base_opts;
            probe_po.max_context = probe_ctx;
            probe_po.tp_world = 2;
            probe_po.tp_nvlink = eff_nvlink;
            probe_po.max_slots = slots_topo;
            probe_po.drafter_vram_bytes = df_ctx;
            probe_po.drafter_loaded = base_opts.drafter_loaded || (force_drafter_reserve && df_ctx > 0);
            if (lora_vram_tp2 > 0) probe_po.lora_vram_bytes = lora_vram_tp2;
            probe_po.tp_keep_full_head_on_rank0 = need_full_head_rank0;
            const auto vs = resolve_tp2_verified_split(
                model, make_env_single(ga), make_env_single(gb), probe_po, tensor_split, dflash_sharded);
            if (vs.decision.fits_both_gpus && vs.has_plans) {
              best_fit_ctx = probe_ctx;
              best_est_gpu0 = vs.decision.est_gpu0_bytes;
              best_est_gpu1 = vs.decision.est_gpu1_bytes;
              cand_ratio0 = static_cast<double>(vs.decision.ratio0);
              break;
            }
          }
          if (best_fit_ctx <= 0) continue;
          const uint64_t margin = 512ull << 20;
          const uint64_t u0 = (ga.vram_free_bytes > margin) ? (ga.vram_free_bytes - margin) : ga.vram_free_bytes;
          const uint64_t u1 = (gb.vram_free_bytes > margin) ? (gb.vram_free_bytes - margin) : gb.vram_free_bytes;
          const uint64_t spare0 = (u0 > best_est_gpu0) ? (u0 - best_est_gpu0) : 0ull;
          const uint64_t spare1 = (u1 > best_est_gpu1) ? (u1 - best_est_gpu1) : 0ull;
          const uint64_t min_spare = std::min(spare0, spare1);
          const double ctx_tier_bonus = static_cast<double>(best_fit_ctx) * 1e4;
          const double link_bonus = eff_nvlink ? 1e6 : (eff_p2p ? (4e5 + lk.p2p_bi_gbs * 1000.0) : 0.0);
          const double arch_bonus = (ga.cc_major == gb.cc_major) ? 5e4 : 0.0;
          const double spare_gib = static_cast<double>(min_spare) / 1073741824.0;
          const double min_bw = std::min(ga.hbm_bw_gbs, gb.hbm_bw_gbs);
          const double score = ctx_tier_bonus + link_bonus + arch_bonus + spare_gib * 1000.0 + min_bw;
          if (!have_valid_pair || score > best_pair_score) {
            have_valid_pair = true;
            best_pair_score = score;
            best_a = ia;
            best_b = ib;
            best_link = lk;
            best_eff_p2p = eff_p2p;
            best_eff_nvlink = eff_nvlink;
            best_pair_asym = (std::abs(cand_ratio0 - 0.5) > 1e-5);
            best_pair_ratio0 = cand_ratio0;
            best_pair_spare = min_spare;
          }
        }
        continue;
      }

      // `--tensor-split auto` (empty split): order larger-VRAM GPU on rank 0 (which carries vision/drafter reserves)
      // and run the EXACT same `resolve_tp2_asymmetric_split()` + per-rank vision/post-engine reserve check (P1-8)!
      const size_t ia = (gpus[i].vram_free_bytes >= gpus[j].vram_free_bytes) ? i : j;
      const size_t ib = (ia == i) ? j : i;
      const auto& ga = gpus[ia];
      const auto& gb = gpus[ib];
      HardwareEnvelope env = make_env_single(ga);
      const auto env_b = make_env_single(gb);
      env.vram_total_bytes = std::min(env.vram_total_bytes, env_b.vram_total_bytes);
      env.vram_free_bytes = std::min(env.vram_free_bytes, env_b.vram_free_bytes);
      env.gddr_bw_gbs = std::min(env.gddr_bw_gbs, env_b.gddr_bw_gbs);

      const double pair_tot_free_gib = static_cast<double>(ga.vram_free_bytes + gb.vram_free_bytes) / 1073741824.0;
      const double any_link_bonus = eff_nvlink ? 1e6 : (eff_p2p ? (4e5 + lk.p2p_bi_gbs * 1000.0) : 0.0);
      const double any_score = any_link_bonus + pair_tot_free_gib * 500.0 + (ga.cc_major == gb.cc_major ? 5e4 : 0.0);
      if (!have_any_pair || any_score > best_any_pair_score) {
        have_any_pair = true;
        best_any_pair_score = any_score;
        best_any_a = ia;
        best_any_b = ib;
        best_any_p2p = eff_p2p;
        best_any_nvlink = eff_nvlink;
      }

      int best_fit_ctx = 0;
      uint64_t best_spare = 0;
      bool cand_asym = false;
      double cand_ratio0 = 0.5;
      for (int probe_ctx : ctx_probes) {
        const uint64_t df_ctx = eval_df_for_ctx(probe_ctx);
        PlanOptions probe_po = base_opts;
        probe_po.max_context = probe_ctx;
        probe_po.tp_world = 2;
        probe_po.tp_nvlink = eff_nvlink;
        probe_po.max_slots = slots_topo;
        probe_po.drafter_vram_bytes = df_ctx;
        probe_po.drafter_loaded = base_opts.drafter_loaded || (force_drafter_reserve && df_ctx > 0);
        if (lora_vram_tp2 > 0) probe_po.lora_vram_bytes = lora_vram_tp2;
        probe_po.tp_keep_full_head_on_rank0 = need_full_head_rank0;
        // P1-4 & P1-5: Single-source `resolve_tp2_verified_split()` evaluates candidate ratios directly
        // against REAL per-rank `--vram-margin-mb`/WDDM budgets with NO 1% symmetry snap!
        const auto vs = resolve_tp2_verified_split(
            model, make_env_single(ga), make_env_single(gb), probe_po, {}, dflash_sharded);
        if (!vs.decision.fits_both_gpus || !vs.has_plans) continue;
        const uint64_t s0 = (vs.plans.rank0.usable_vram_budget > vs.plans.rank0.total_vram_used_bytes)
                                ? (vs.plans.rank0.usable_vram_budget - vs.plans.rank0.total_vram_used_bytes)
                                : 0ull;
        const uint64_t s1 = (vs.plans.rank1.usable_vram_budget > vs.plans.rank1.total_vram_used_bytes)
                                ? (vs.plans.rank1.usable_vram_budget - vs.plans.rank1.total_vram_used_bytes)
                                : 0ull;
        const uint64_t sp_try = std::min(s0, s1);
        const uint64_t margin = 512ull << 20;
        const uint64_t u0 = (ga.vram_free_bytes > margin) ? (ga.vram_free_bytes - margin) : ga.vram_free_bytes;
        const uint64_t u1 = (gb.vram_free_bytes > margin) ? (gb.vram_free_bytes - margin) : gb.vram_free_bytes;
        const uint64_t spare0 = (u0 > vs.decision.est_gpu0_bytes) ? (u0 - vs.decision.est_gpu0_bytes) : 0ull;
        const uint64_t spare1 = (u1 > vs.decision.est_gpu1_bytes) ? (u1 - vs.decision.est_gpu1_bytes) : 0ull;
        const uint64_t min_dec_spare = std::min(spare0, spare1);
        best_fit_ctx = probe_ctx;
        best_spare = std::min(sp_try, min_dec_spare);
        cand_ratio0 = static_cast<double>(vs.decision.ratio0);
        cand_asym = (std::abs(cand_ratio0 - 0.5) > 1e-5);
        break;
      }
      if (best_fit_ctx <= 0) continue;

      const double sym_free_gib = static_cast<double>(env.vram_free_bytes) / 1073741824.0;
      const double ctx_tier_bonus = auto_ctx ? (static_cast<double>(best_fit_ctx) * 1e4) : 0.0;
      const double link_bonus = eff_nvlink ? 1e6
                              : (eff_p2p ? (4e5 + lk.p2p_bi_gbs * 1000.0) : 0.0);
      const double arch_bonus = (ga.cc_major == gb.cc_major) ? 5e4 : 0.0;
      const double sym_ratio = static_cast<double>(std::min(ga.vram_total_bytes, gb.vram_total_bytes)) /
                               static_cast<double>(std::max<uint64_t>(1ull, std::max(ga.vram_total_bytes, gb.vram_total_bytes)));
      const double score = ctx_tier_bonus + link_bonus + arch_bonus + sym_free_gib * 500.0 + sym_ratio * 2e4 + env.gddr_bw_gbs;
      if (!have_valid_pair || score > best_pair_score) {
        have_valid_pair = true;
        best_pair_score = score;
        best_a = ia;
        best_b = ib;
        best_link = lk;
        best_eff_p2p = eff_p2p;
        best_eff_nvlink = eff_nvlink;
        best_pair_asym = cand_asym;
        best_pair_ratio0 = cand_ratio0;
        best_pair_spare = best_spare;
      }
    }
  }

  // 2b) Evaluate 4-GPU TP=4 cliques when >= 4 GPUs are visible (preferring full-mesh 4x NVLink > 4x PCIe-P2P > 4x Host-LL8):
  bool have_valid_quad = false;
  std::array<size_t, 4> best_quad = {0, 1, 2, 3};
  bool best_quad_eff_p2p = false;
  bool best_quad_eff_nvlink = false;
  uint64_t best_quad_spare = 0;
  double best_quad_score = -1e18;
  bool have_any_quad = false;
  std::array<size_t, 4> best_any_quad = {0, 1, 2, 3};
  bool best_any_quad_p2p = false, best_any_quad_nvlink = false;
  double best_any_quad_score = -1e18;
  if (gpus.size() >= 4) {
    const size_t n = gpus.size();
    for (size_t a = 0; a < n; ++a) {
      for (size_t b = a + 1; b < n; ++b) {
        for (size_t c = b + 1; c < n; ++c) {
          for (size_t d = c + 1; d < n; ++d) {
            const std::array<size_t, 4> idx = {a, b, c, d};
            bool all_p2p = true;
            bool all_nvlink = true;
            double min_bi_gbs = 1e9;
            for (int p = 0; p < 4; ++p) {
              for (int q = p + 1; q < 4; ++q) {
                const auto lk = find_link(gpus[idx[p]].device_id, gpus[idx[q]].device_id);
                const bool ep = lk.p2p_supported &&
                                (tp_link_force_p2p || lk.p2p_atomic ||
                                 lk.topo == vx::probe::PairTopo::Pix);
                const bool env = lk.nvlink_active && ep;
                all_p2p = all_p2p && ep;
                all_nvlink = all_nvlink && env;
                if (lk.p2p_bi_gbs > 0.0) min_bi_gbs = std::min(min_bi_gbs, lk.p2p_bi_gbs);
              }
            }
            if (min_bi_gbs > 1e8) min_bi_gbs = 0.0;

            HardwareEnvelope env4 = make_env_single(gpus[a]);
            uint64_t max_tot = gpus[a].vram_total_bytes;
            bool same_cc = true;
            for (int k = 1; k < 4; ++k) {
              const auto ek = make_env_single(gpus[idx[k]]);
              env4.vram_total_bytes = std::min(env4.vram_total_bytes, ek.vram_total_bytes);
              env4.vram_free_bytes = std::min(env4.vram_free_bytes, ek.vram_free_bytes);
              env4.gddr_bw_gbs = std::min(env4.gddr_bw_gbs, ek.gddr_bw_gbs);
              max_tot = std::max(max_tot, gpus[idx[k]].vram_total_bytes);
              if (gpus[idx[k]].cc_major != gpus[a].cc_major) same_cc = false;
            }

            const double sym_free_gib = static_cast<double>(env4.vram_free_bytes) / 1073741824.0;
            const double link_bonus = all_nvlink ? 1e6 : (all_p2p ? (4e5 + min_bi_gbs * 1000.0) : 0.0);
            const double arch_bonus = same_cc ? 5e4 : 0.0;
            const double any_q_score = link_bonus + arch_bonus + sym_free_gib * 500.0;
            if (!have_any_quad || any_q_score > best_any_quad_score) {
              have_any_quad = true;
              best_any_quad_score = any_q_score;
              best_any_quad = idx;
              best_any_quad_p2p = all_p2p;
              best_any_quad_nvlink = all_nvlink;
            }

            const bool dflash_sharded4 = is_dflash && can_shard_dflash_tp4 && all_p2p;
            const uint64_t df_vram4 = dflash_sharded4 ? drafter_vram_tp4 : drafter_vram_tp1;
            const bool need_full_head_rank0_4 = is_dflash && !dflash_sharded4;
            bool full4 = false;
            double ffn_r4 = 0.0;
            uint64_t spare4 = 0;
            if (!try_eval(env4, 4, all_nvlink, df_vram4, need_full_head_rank0_4, full4, ffn_r4, spare4) || !full4) {
              continue;
            }

            const double sym_ratio = static_cast<double>(env4.vram_total_bytes) /
                                     static_cast<double>(std::max<uint64_t>(1ull, max_tot));
            const double score = link_bonus + arch_bonus + sym_free_gib * 500.0 + sym_ratio * 2e4 + env4.gddr_bw_gbs;
            if (!have_valid_quad || score > best_quad_score) {
              have_valid_quad = true;
              best_quad_score = score;
              best_quad = idx;
              best_quad_eff_p2p = all_p2p;
              best_quad_eff_nvlink = all_nvlink;
              best_quad_spare = spare4;
            }
          }
        }
      }
    }
  }

  // P1-3 & P1-4: Honor explicit `--tensor-split` weights & per-rank VRAM fit during `--devices auto` selection!
  if (required_tp_world == 2) {
    if (has_explicit_tp2_split && !have_valid_pair) {
      const double s = static_cast<double>(tensor_split[0]) + static_cast<double>(tensor_split[1]);
      vx::fail("select_optimal_gpu_topology: no 2-GPU pair fits explicit --tensor-split ({:.0f}:{:.0f}) at ctx={}, slots={}",
               tensor_split[0] * 100.0 / s, tensor_split[1] * 100.0 / s,
               base_opts.max_context, slots_topo);
    }
    const size_t ia = have_valid_pair ? best_a : best_any_a;
    const size_t ib = have_valid_pair ? best_b : best_any_b;
    const bool p2p = have_valid_pair ? best_eff_p2p : best_any_p2p;
    const bool nvl = have_valid_pair ? best_eff_nvlink : best_any_nvlink;
    const auto& ga = gpus[ia];
    const auto& gb = gpus[ib];
    sel.devices = {ga.device_id, gb.device_id};
    sel.tp_world = 2;
    sel.tp_p2p = p2p;
    sel.tp_nvlink = nvl;
    sel.tp2_asym_split = have_valid_pair && best_pair_asym;
    sel.tp2_rank0_share = have_valid_pair ? best_pair_ratio0 : 0.5;
    sel.link_label = nvl ? "NVLink-P2P" : (p2p ? "PCIe-P2P" : "PCIe-Host-LL8");
    sel.reason = std::format("2x TP=2 ({},{}) via {} (--tensor-split 2-GPU constraint)",
                             ga.device_id, gb.device_id, sel.link_label);
    return sel;
  }
  if (required_tp_world == 4) {
    const auto& q = have_valid_quad ? best_quad : best_any_quad;
    const bool p2p = have_valid_quad ? best_quad_eff_p2p : best_any_quad_p2p;
    const bool nvl = have_valid_quad ? best_quad_eff_nvlink : best_any_quad_nvlink;
    sel.devices = {gpus[q[0]].device_id, gpus[q[1]].device_id, gpus[q[2]].device_id, gpus[q[3]].device_id};
    sel.tp_world = 4;
    sel.tp_p2p = p2p;
    sel.tp_nvlink = nvl;
    sel.link_label = nvl ? "NVLink-P2P" : (p2p ? "PCIe-P2P" : "PCIe-Host-LL8");
    sel.reason = std::format("4x TP=4 ({},{},{},{}) via {} (--tensor-split 4-GPU constraint)",
                             sel.devices[0], sel.devices[1], sel.devices[2], sel.devices[3], sel.link_label);
    return sel;
  }

  // 3) Choose 4-GPU TP=4 vs 2-GPU TP=2 vs Best 1-GPU:
  //    - Neither 1-GPU nor 2-GPU fits 100% Full-VRAM, and 4-GPU fits -> ALWAYS pick TP=4! (e.g. Llama-70B on 4x V100-16GB)
  //    - Full-mesh 4x NVLink when 2-GPU is non-NVLink or VRAM-tight (<2.5 GiB spare) -> upgrade to 4x NVLink TP=4!
  const bool pair_tight = !have_valid_pair || (best_pair_spare < (2560ull * 1024 * 1024));
  const bool prefer_tp4 = have_valid_quad &&
                          ((!best_single_full && !have_valid_pair) ||
                           (best_quad_eff_nvlink && (!have_valid_pair || !best_eff_nvlink || pair_tight)));
  if (prefer_tp4) {
    sel.devices = {gpus[best_quad[0]].device_id, gpus[best_quad[1]].device_id,
                   gpus[best_quad[2]].device_id, gpus[best_quad[3]].device_id};
    sel.tp_world = 4;
    sel.tp_p2p = best_quad_eff_p2p;
    sel.tp_nvlink = best_quad_eff_nvlink;
    sel.link_label = best_quad_eff_nvlink
                         ? "NVLink-P2P"
                         : (best_quad_eff_p2p ? "PCIe-P2P" : "PCIe-Host-LL8");
    uint64_t sym_free = gpus[best_quad[0]].vram_free_bytes;
    for (int k = 1; k < 4; ++k) sym_free = std::min(sym_free, gpus[best_quad[k]].vram_free_bytes);
    sel.reason = std::format("4x TP=4 ({},{},{},{}) via {} ({:.1f} GiB/GPU sym free, {:.1f} GiB/GPU spare)",
                             sel.devices[0], sel.devices[1], sel.devices[2], sel.devices[3], sel.link_label,
                             sym_free / 1073741824.0, best_quad_spare / 1073741824.0);
    return sel;
  }

  //    - Model does NOT fit 100% Full-VRAM on best 1-GPU, and DOES fit on best 2-GPU pair -> ALWAYS pick TP=2!
  //    - Active NVLink P2P pair -> ALWAYS pick TP=2 (doubles HBM2 BW + doubles KV/DFlash capacity)!
  //    - Fast PCIe P2P pair (>= 18 GB/s bi or PIX switch) when 1-GPU has < 2.5 GiB spare VRAM (tight for batching/DFlash) -> pick TP=2!
  //    - Non-P2P (Host-LL8) when 1-GPU ALREADY fits 100% Full-VRAM -> stay on 1-GPU (avoids cross-PCIe Host-LL8 penalty)!
  const bool fast_pcie_p2p =
      best_eff_p2p && (best_link.p2p_bi_gbs >= 18.0 || best_link.topo == vx::probe::PairTopo::Pix);
  const bool single_tight = (best_single_spare < (2560ull * 1024 * 1024));
  const bool prefer_tp2 = have_valid_pair &&
                          (!best_single_full || best_eff_nvlink || (fast_pcie_p2p && single_tight));

  if (prefer_tp2) {
    const auto& ga = gpus[best_a];
    const auto& gb = gpus[best_b];
    sel.devices = {ga.device_id, gb.device_id};
    sel.tp_world = 2;
    sel.tp_p2p = best_eff_p2p;
    sel.tp_nvlink = best_eff_nvlink;
    sel.tp2_asym_split = best_pair_asym;
    sel.tp2_rank0_share = best_pair_ratio0;
    sel.link_label = best_eff_nvlink
                         ? "NVLink-P2P"
                         : (best_eff_p2p ? "PCIe-P2P" : "PCIe-Host-LL8");
    const uint64_t sym_free = std::min(ga.vram_free_bytes, gb.vram_free_bytes);
    sel.reason = std::format("2x TP=2 ({},{}) via {} ({:.1f} GiB/GPU sym free, {:.1f} GiB/GPU spare)",
                             ga.device_id, gb.device_id, sel.link_label,
                             sym_free / 1073741824.0, best_pair_spare / 1073741824.0);
    return sel;
  }

  const auto& g = gpus[best_single_idx];
  sel.devices = {g.device_id};
  sel.tp_world = 1;
  sel.link_label = "single-gpu";
  sel.reason = have_valid_pair
                   ? std::format("1x GPU {} ({:.1f} GiB free, {:.1f} GiB spare; skipped non-NVLink TP=2)",
                                 g.device_id, g.vram_free_bytes / 1073741824.0, best_single_spare / 1073741824.0)
                   : std::format("1x GPU {} ({:.1f} GiB free, {:.0f}% FFN VRAM; TP=2 Full-VRAM infeasible)",
                                 g.device_id, g.vram_free_bytes / 1073741824.0, std::max(0.0, best_single_ffn) * 100.0);
  return sel;
}

ServingTopologyPlan build_serving_topology_plan(
    const model::DenseModelSpec& model,
    const HardwareEnvelope& hw,
    const PlanOptions& base_opts,
    int requested_max_slots,
    int requested_dflash_slots,
    bool has_dflash,
    uint64_t dflash_base_vram_bytes,
    uint64_t dflash_kv_per_slot_bytes,
    bool tp_p2p_active,
    const std::function<bool(int /*cand_slots*/, int /*cand_dflash_slots*/)>& extra_slot_fit_check,
    const std::function<double(int /*cand_slots*/, int /*cand_dflash_slots*/)>& tp2_rank0_share_for_slots) {
  ServingTopologyPlan tp_plan;
  tp_plan.tp_world = std::max(1, base_opts.tp_world);
  tp_plan.tp_p2p = (tp_plan.tp_world > 1) && tp_p2p_active;
  tp_plan.tp_nvlink = (tp_plan.tp_world > 1) && base_opts.tp_nvlink && tp_p2p_active;

  auto apply_tp2_share = [&](PlanOptions& po, int sl, int df_sl) {
    if (po.tp_world == 2 && tp2_rank0_share_for_slots) {
      const double r0 = tp2_rank0_share_for_slots(sl, df_sl);
      po.tp_rank_index = 0;
      po.tp_rank_share = std::clamp(r0, 0.10, 0.90);
    }
  };

  // Baseline single-slot plan (guarantees we NEVER sacrifice FFN VRAM residency when auto-sizing batch/DFlash slots!).
  PlanOptions o1 = base_opts;
  o1.max_slots = 1;
  o1.drafter_vram_bytes = has_dflash ? (dflash_base_vram_bytes + dflash_kv_per_slot_bytes) : base_opts.drafter_vram_bytes;
  o1.drafter_loaded = base_opts.drafter_loaded || has_dflash;
  apply_tp2_share(o1, 1, has_dflash ? 1 : 0);
  const auto sp1 = build_split_plan(model, hw, o1);
  // P1-2: Enforce mandatory full attention + output head VRAM residency even at `slots=1` (matching `hybrid_engine.cu`)!
  if (sp1.attn_layers_in_vram != model.n_layer || !sp1.head_in_vram) {
    vx::fail("dense_planner: insufficient VRAM for mandatory full attention ({}/{}) and output head residency "
             "at ctx={}, slots=1 (usable={:.2f} GiB); reduce --ctx, use --kv-q8/--kv-q4, disable --drafter, or add GPUs",
             sp1.attn_layers_in_vram, model.n_layer, o1.max_context, sp1.usable_vram_budget / 1073741824.0);
  }
  const bool full_vram = (sp1.ffn_vram_ratio >= 0.999 && sp1.attn_layers_in_vram == model.n_layer && sp1.head_in_vram);

  // Batch verify M_cap:
  //  - Full-VRAM Volta sm_70 (`k_vtq_qp_tc_m32_sm70`) & Ampere+ sm_80+ (`IMMA`): M_cap = 32!
  //  - CPU/DMA Hybrid offload (PCIe-bound): M_cap = 16 (keeps hybrid step latency tight).
  tp_plan.batch_spec_m_cap = (full_vram && hw.cc_major >= 7) ? 32 : 16;

  // 1) Resolve `max_slots` (preserving baseline `ffn_vram_ratio`, full attention+head residency, AND exact per-GPU TP=2/4 fit!):
  if (requested_max_slots > 0) {
    tp_plan.max_slots = std::clamp(requested_max_slots, 1, 32);
    // P1-3: Apply actual explicit `--dflash-slots` BEFORE validating `sp_req` so multi-slot DFlash VRAM
    // cannot bypass mandatory Attention + Output Head + Drafter VRAM residency checks!
    const int eff_df_req =
        (!has_dflash || requested_dflash_slots < 0)
            ? 0
            : ((requested_dflash_slots > 0) ? std::clamp(requested_dflash_slots, 1, std::min(tp_plan.max_slots, 16))
                                            : 1);
    PlanOptions oreq = o1;
    oreq.max_slots = tp_plan.max_slots;
    if (has_dflash && eff_df_req > 0 && dflash_kv_per_slot_bytes > 0) {
      oreq.drafter_vram_bytes = dflash_base_vram_bytes + static_cast<uint64_t>(eff_df_req) * dflash_kv_per_slot_bytes;
    }
    apply_tp2_share(oreq, tp_plan.max_slots, eff_df_req);
    const uint64_t expected_req_df = (oreq.spec_window_m > 1 || oreq.drafter_loaded) ? oreq.drafter_vram_bytes : 0ull;
    if (extra_slot_fit_check && !extra_slot_fit_check(tp_plan.max_slots, eff_df_req)) {
      vx::fail("dense_planner: insufficient per-GPU VRAM for --max-slots {}, --dflash-slots {} at ctx={}",
               tp_plan.max_slots, eff_df_req, oreq.max_context);
    }
    const auto sp_req = build_split_plan(model, hw, oreq);
    if (sp_req.attn_layers_in_vram != model.n_layer || !sp_req.head_in_vram ||
        sp_req.drafter_vram_bytes < expected_req_df) {
      vx::fail("dense_planner: insufficient VRAM for mandatory full attention ({}/{}), output head, and drafter "
               "({:.1f}/{:.1f} MiB) residency at ctx={}, --max-slots {}, --dflash-slots {} (usable={:.2f} GiB); "
               "reduce --ctx/--max-slots/--dflash-slots or use --kv-q8/--kv-q4",
               sp_req.attn_layers_in_vram, model.n_layer,
               sp_req.drafter_vram_bytes / 1048576.0, expected_req_df / 1048576.0,
               oreq.max_context, tp_plan.max_slots, eff_df_req,
               sp_req.usable_vram_budget / 1073741824.0);
    }
  } else {
    const std::vector<int> cands = base_opts.kv_q4_fwht ? std::vector<int>{32, 16, 8, 4, 2, 1}
                                                        : std::vector<int>{16, 8, 4, 2, 1};
    bool found_valid_slots = false;
    tp_plan.max_slots = 1;
    for (int cand : cands) {
      const int df_c = has_dflash
                           ? ((requested_dflash_slots > 0) ? std::clamp(requested_dflash_slots, 1, std::min(cand, 16))
                                                           : ((requested_dflash_slots < 0) ? 0 : 1))
                           : 0;
      if (extra_slot_fit_check && !extra_slot_fit_check(cand, df_c)) continue;
      PlanOptions oc = o1;
      oc.max_slots = cand;
      if (has_dflash && requested_dflash_slots > 0 && dflash_kv_per_slot_bytes > 0) {
        oc.drafter_vram_bytes = dflash_base_vram_bytes + static_cast<uint64_t>(df_c) * dflash_kv_per_slot_bytes;
      }
      apply_tp2_share(oc, cand, df_c);
      const uint64_t expected_df_vram = (oc.spec_window_m > 1 || oc.drafter_loaded) ? oc.drafter_vram_bytes : 0ull;
      try {
        const auto spc = build_split_plan(model, hw, oc);
        if (spc.attn_layers_in_vram == model.n_layer && spc.head_in_vram &&
            spc.ffn_vram_ratio >= sp1.ffn_vram_ratio - 1e-3 &&
            spc.drafter_vram_bytes >= expected_df_vram) {
          tp_plan.max_slots = cand;
          found_valid_slots = true;
          break;
        }
      } catch (...) {
      }
    }
    if (!found_valid_slots) {
      vx::fail("dense_planner: --max-slots auto could not fit even 1 slot with full attention + output head residency "
               "at ctx={} on '{}' (usable={:.2f} GiB); reduce --ctx, use --kv-q8/--kv-q4, or disable --drafter",
               o1.max_context, hw.gpu_name, sp1.usable_vram_budget / 1073741824.0);
    }
  }

  // Check whether switching to Q4-FWHT KV would unlock higher concurrency on tight cards:
  if (!base_opts.kv_q4_fwht && tp_plan.max_slots < 16 && requested_max_slots == 0) {
    PlanOptions oq4 = o1;
    oq4.kv_q4_fwht = true;
    oq4.kv_fp8_or_q8 = false;
    oq4.max_slots = std::min(32, std::max(8, tp_plan.max_slots * 2));
    if (has_dflash && requested_dflash_slots > 0 && dflash_kv_per_slot_bytes > 0) {
      const int df_c = std::clamp(requested_dflash_slots, 1, std::min(oq4.max_slots, 16));
      oq4.drafter_vram_bytes = dflash_base_vram_bytes + static_cast<uint64_t>(df_c) * dflash_kv_per_slot_bytes;
    }
    const uint64_t expected_q4_df = (oq4.spec_window_m > 1 || oq4.drafter_loaded) ? oq4.drafter_vram_bytes : 0ull;
    try {
      const auto spq4 = build_split_plan(model, hw, oq4);
      if (spq4.attn_layers_in_vram == model.n_layer && spq4.head_in_vram &&
          spq4.ffn_vram_ratio >= sp1.ffn_vram_ratio - 1e-3 &&
          spq4.drafter_vram_bytes >= expected_q4_df) {
        tp_plan.prefer_q4_kv_hint = true;
      }
    } catch (...) {
    }
  }

  // 2) Resolve `dflash_slots` (`1 .. min(max_slots, 16)`) strictly from spare VRAM AFTER target KV + weights + 256 MiB reserve!
  if (!has_dflash || requested_dflash_slots < 0) {
    tp_plan.dflash_slots = 0;
  } else if (requested_dflash_slots > 0) {
    tp_plan.dflash_slots = std::clamp(requested_dflash_slots, 1, std::min(tp_plan.max_slots, 16));
  } else {
    const int max_df_cap = std::min(tp_plan.max_slots, tp_plan.batch_spec_m_cap / 2);  // Up to 16 when M_cap=32!
    tp_plan.dflash_slots = 1;
    constexpr uint64_t kHeadroomGuardBytes = 256ull * 1024 * 1024;
    if (max_df_cap >= 2 && dflash_kv_per_slot_bytes > 0) {
      for (int cand = max_df_cap; cand >= 2; --cand) {
        if (extra_slot_fit_check && !extra_slot_fit_check(tp_plan.max_slots, cand)) continue;
        PlanOptions od = base_opts;
        od.max_slots = tp_plan.max_slots;
        od.drafter_loaded = true;
        od.drafter_vram_bytes = dflash_base_vram_bytes +
                                static_cast<uint64_t>(cand) * dflash_kv_per_slot_bytes +
                                kHeadroomGuardBytes;
        apply_tp2_share(od, tp_plan.max_slots, cand);
        try {
          const auto spd = build_split_plan(model, hw, od);
          if (spd.attn_layers_in_vram == model.n_layer && spd.head_in_vram &&
              spd.ffn_vram_ratio >= sp1.ffn_vram_ratio - 1e-3 && spd.drafter_vram_bytes >= od.drafter_vram_bytes) {
            tp_plan.dflash_slots = cand;
            break;
          }
        } catch (...) {
        }
      }
    }
  }

  tp_plan.use_batched_spec = (tp_plan.max_slots >= 2) && (tp_plan.batch_spec_m_cap >= 4);
  const std::string link_str =
      (tp_plan.tp_world == 1)
          ? std::string("1x-GPU")
          : std::format("{}x-{}", tp_plan.tp_world,
                        tp_plan.tp_nvlink ? "NVLink-P2P" : (tp_plan.tp_p2p ? "PCIe-P2P" : "Host-LL8"));
  tp_plan.summary = std::format(
      "{} (sm_{}{}, {:.1f} GiB/GPU usable) -> max_slots={}, dflash_slots={}, M_cap={}, batch_spec={}",
      link_str, hw.cc_major, hw.cc_minor, sp1.usable_vram_budget / 1073741824.0,
      tp_plan.max_slots, tp_plan.dflash_slots, tp_plan.batch_spec_m_cap,
      (tp_plan.dflash_slots >= 2) ? "DFlash2+Suffix" : "Suffix");
  return tp_plan;
}

int choose_batch_spec_window(int active_batch_size,
                             const ServingTopologyPlan& topo,
                             int drafter_block_size,
                             bool slot_has_dflash,
                             bool slot_has_suffix_hit) {
  if (!topo.use_batched_spec || active_batch_size < 2) return 1;
  const int m_cap = std::max(2, topo.batch_spec_m_cap);
  const int k_budget = m_cap / active_batch_size;
  if (k_budget < 2) return 1;  // e.g. B = 17..32 at M_cap = 32 -> pure single-pass m32 AR!
  if (slot_has_dflash && active_batch_size <= topo.dflash_slots) {
    const int blk_cap = std::max(2, drafter_block_size);
    return std::clamp(k_budget, 2, blk_cap);
  }
  if (slot_has_suffix_hit) {
    return std::clamp(k_budget, 2, 4);
  }
  return 1;
}

HardwareEnvelope remaining_vram_envelope_for_companion(const HardwareEnvelope& base_hw,
                                                       const SplitPlan& target_plan) {
  HardwareEnvelope rem = base_hw;
  // `target_plan.total_vram_used_bytes` already includes `target_plan.drafter_vram_bytes` (reserved specifically for
  // this companion) and `target_plan.mmproj_vram_bytes`. Deduct everything else on Rank 0 from the usable budget.
  const uint64_t target_non_drafter =
      (target_plan.total_vram_used_bytes > target_plan.drafter_vram_bytes)
          ? (target_plan.total_vram_used_bytes - target_plan.drafter_vram_bytes)
          : 0ull;
  const uint64_t budget_base =
      (target_plan.usable_vram_budget > 0)
          ? target_plan.usable_vram_budget
          : std::min(base_hw.vram_total_bytes, base_hw.vram_free_bytes);
  const uint64_t rem_usable = (budget_base > target_non_drafter) ? (budget_base - target_non_drafter) : 0ull;
  rem.vram_total_bytes = rem_usable;
  rem.vram_free_bytes = rem_usable;
  return rem;
}

int recommend_auto_context_length(const model::DenseModelSpec& m,
                                  const HardwareEnvelope& hw,
                                  const PlanOptions& base_opts,
                                  const std::function<uint64_t(int)>& drafter_vram_for_ctx,
                                  int preferred_cap,
                                  const std::function<bool(int)>& extra_fit_check,
                                  int min_required_ctx,
                                  const std::function<double(int)>& tp2_rank0_share_for_ctx) {
  const int model_max = (m.ctx_train > 0) ? m.ctx_train : 131072;
  const uint64_t eff_vram = hw.vram_total_bytes * static_cast<uint64_t>(std::max(1, base_opts.tp_world));
  const int hw_cap = std::max((eff_vram >= (28ull << 30)) ? 65536 : 32768, min_required_ctx);
  const int eff_pref_cap = std::max({128, preferred_cap, min_required_ctx});
  const int upper = std::min({model_max, eff_pref_cap, hw_cap});
  const int lower = std::max(128, min_required_ctx);
  if (lower > upper) {
    vx::fail("dense_planner: --ctx auto minimum required context {} exceeds model limit {}", lower, upper);
  }
  const uint64_t safety_headroom = hw.is_wddm ? (512ull << 20) : (384ull << 20);
  auto fits_ctx = [&](int cand, bool require_full_vram, bool allow_tight_margin) -> bool {
    if (cand < lower || cand > upper) return false;
    try {
      if (extra_fit_check && !extra_fit_check(cand)) return false;
      PlanOptions po = base_opts;
      po.max_context = cand;
      if (drafter_vram_for_ctx) {
        po.drafter_vram_bytes = drafter_vram_for_ctx(cand);
      }
      if (po.tp_world == 2 && tp2_rank0_share_for_ctx) {
        const double r0 = tp2_rank0_share_for_ctx(cand);
        po.tp_rank_index = 0;
        po.tp_rank_share = std::clamp(r0, 0.10, 0.90);
      }
      const SplitPlan sp = build_split_plan(m, hw, po);
      // P1-1: Single-GPU HybridDenseEngine always uploads ALL attention layers + full output head to VRAM
      // (only FFN can offload to PCIe/CPU). Never pick an auto-ctx plan that spills attention or output head!
      if (sp.attn_layers_in_vram != m.n_layer || !sp.head_in_vram) {
        return false;
      }
      if ((po.spec_window_m > 1 || po.drafter_loaded) && po.drafter_vram_bytes > 0 && sp.drafter_vram_bytes == 0) {
        return false;
      }
      if ((require_full_vram || po.tp_world > 1) &&
          (sp.host_pinned_dma_bytes > 0 || sp.host_avx2_ram_bytes > 0)) {
        return false;
      }
      const uint64_t guard = allow_tight_margin ? 0ull : safety_headroom;
      return (sp.total_vram_used_bytes + guard) <= sp.usable_vram_budget;
    } catch (const std::exception&) {
      return false;
    }
  };
  const std::vector<int> ladder = build_auto_ctx_probe_ladder(upper, m.ctx_train, min_required_ctx);
  // Pass 1: largest 100% Full-VRAM context tier >= 4096 within `[lower, upper]` with safety headroom.
  for (int c : ladder) {
    if (c >= 4096 && fits_ctx(c, /*require_full_vram=*/true, /*allow_tight_margin=*/false)) return c;
  }
  // Pass 2: if model requires hybrid offload (e.g. 12 GB GPU), pick a clean hybrid tier in [4096..16384]
  // (also allowing exact `c == min_required_ctx` for long single-GPU `--prefill-only` runs, P1-5).
  for (int c : ladder) {
    if (c >= 4096 && (c <= 16384 || (min_required_ctx > 0 && c == min_required_ctx)) &&
        fits_ctx(c, /*require_full_vram=*/false, /*allow_tight_margin=*/false)) return c;
  }
  // Pass 3 (P1-4 & P1-6): ALWAYS evaluate smaller valid context tiers down to `256` & `128`!
  for (int c : ladder) {
    if (c < 4096 && fits_ctx(c, /*require_full_vram=*/false, /*allow_tight_margin=*/false)) return c;
  }
  // Pass 4: tight-fit pass using `usable_vram_budget` directly (WDDM/TCC margin already deducted inside `build_split_plan`),
  // also allowing exact `c == min_required_ctx` so single-GPU hybrid `--prefill-only` succeeds (P1-5).
  for (int c : ladder) {
    if ((c <= 4096 || (min_required_ctx > 0 && c == min_required_ctx)) &&
        fits_ctx(c, /*require_full_vram=*/false, /*allow_tight_margin=*/true)) return c;
  }
  vx::fail("dense_planner: --ctx auto could not find any context length in [{}, {}] that fits VRAM on '{}' "
           "(free={:.2f} GiB, tp={}, slots={}); try --kv-q4, fewer --max-slots, --no-drafter, or --tensor-split auto",
           lower, upper, hw.gpu_name, hw.vram_free_bytes / 1073741824.0,
           std::max(1, base_opts.tp_world), std::max(1, base_opts.max_slots));
}

Tp2KvLayout compute_tp2_kv_layout(const model::DenseModelSpec& m,
                                  int max_context,
                                  int max_slots,
                                  int kv_pool_tokens,
                                  int max_batch,
                                  int max_spec_window) {
  Tp2KvLayout ly{};
  const int ctx = std::max(128, max_context);
  const int slots = std::max(1, max_slots);
  const int ps = 16;  // Matches `engine::kKvPageSize`
  ly.page_size = ps;
  const int target_pool_toks = std::max(ctx, (kv_pool_tokens > 0) ? kv_pool_tokens : (ctx * slots));
  ly.total_global_blocks = (target_pool_toks + ps - 1) / ps;
  ly.global_scratch_base = ly.total_global_blocks * ps;
  ly.glob_kv_cap_tokens = ly.global_scratch_base + std::max(16, max_spec_window) + 8;

  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[static_cast<size_t>(l)];
    if (ls.is_sliding) {
      ly.max_swa_win = std::max(ly.max_swa_win, ls.sliding_window);
      const int per_slot = compute_swa_kv_alloc_tokens(ls.sliding_window, ctx, max_batch, max_spec_window);
      ly.max_swa_kv_cap_tokens = std::max(ly.max_swa_kv_cap_tokens, per_slot * slots);
    }
  }
  return ly;
}

namespace {

// R11 P1-2: Mathematically exhaustive TP=2 rounding-transition midpoint enumerator in `[0.15, 0.85]`.
// `compute_tp2_layer_head_split()` & `compute_tp2_head_vocab_split()` change discrete integer splits ONLY at
// Collects sorted unique `(k + 0.5) / N` transition boundaries in `[0.10, 0.90]` where ANY layer's discrete
// FFN-block, KV-head, or Q-head split can change. Inside every open interval `(bounds[i], bounds[i+1])`,
// all `(kv0, h0, blk0)` values are strictly constant and only the 8-aligned LM-head vocab split `v0` varies
// monotonically, enabling 100%-complete exact auto-split search across `[0.10, 0.90]` (R11 P1-2, R12 P1-2)!
std::vector<double> collect_tp2_transition_bounds(const model::DenseModelSpec& model) {
  constexpr double kLo = 0.10;
  constexpr double kHi = 0.90;
  std::vector<double> bounds;
  bounds.reserve(512);
  bounds.push_back(kLo);
  bounds.push_back(kHi);

  std::vector<int> seen_ff_blks;
  std::vector<int> seen_kv_units;
  std::vector<int> seen_h_units;
  for (int l = 0; l < model.n_layer; ++l) {
    const auto& ls = model.layers[static_cast<size_t>(l)];
    const int fu = tp2_ffn_unit_for_type(ls.layer_ffn_type);
    if (ls.n_ff >= 2 * fu && (ls.n_ff % fu) == 0) {
      const int tb = ls.n_ff / fu;
      if (std::find(seen_ff_blks.begin(), seen_ff_blks.end(), tb) == seen_ff_blks.end()) seen_ff_blks.push_back(tb);
    }
    const int wo_align = tp2_wo_align_for_type(ls.layer_attn_type);
    const int eff_hd = std::max(1, ls.head_dim);
    bool sharded_kv = false;
    if (ls.n_head_kv >= 2 && ls.n_head >= ls.n_head_kv && (ls.n_head % ls.n_head_kv) == 0) {
      const int gqa = ls.n_head / ls.n_head_kv;
      int kv_u = 1;
      while (kv_u <= ls.n_head_kv && ((kv_u * gqa * eff_hd) % wo_align) != 0) ++kv_u;
      if (ls.n_head_kv >= 2 * kv_u && (ls.n_head_kv % kv_u) == 0) {
        const int n_kv_groups = ls.n_head_kv / kv_u;
        if (std::find(seen_kv_units.begin(), seen_kv_units.end(), n_kv_groups) == seen_kv_units.end()) {
          seen_kv_units.push_back(n_kv_groups);
        }
        sharded_kv = true;
      }
    }
    if (!sharded_kv && ls.n_head >= 2) {
      int h_u = 1;
      while (h_u <= ls.n_head && ((h_u * eff_hd) % wo_align) != 0) ++h_u;
      const int n_h_groups = (ls.n_head >= 2 * h_u && (ls.n_head % h_u) == 0) ? (ls.n_head / h_u) : ls.n_head;
      if (std::find(seen_h_units.begin(), seen_h_units.end(), n_h_groups) == seen_h_units.end()) {
        seen_h_units.push_back(n_h_groups);
      }
    }
  }
  auto add_lround_boundaries = [&](int denom) {
    if (denom < 2) return;
    const int k_lo = std::max(0, static_cast<int>(std::floor(kLo * static_cast<double>(denom) - 0.5)));
    const int k_hi = std::min(denom - 1, static_cast<int>(std::ceil(kHi * static_cast<double>(denom) - 0.5)));
    for (int k = k_lo; k <= k_hi; ++k) {
      const double t = (static_cast<double>(k) + 0.5) / static_cast<double>(denom);
      if (t > kLo + 1e-7 && t < kHi - 1e-7) bounds.push_back(t);
    }
  };
  for (int tb : seen_ff_blks) add_lround_boundaries(tb);
  for (int nk : seen_kv_units) add_lround_boundaries(nk);
  for (int nh : seen_h_units) add_lround_boundaries(nh);

  std::sort(bounds.begin(), bounds.end());
  std::vector<double> uniq_bounds;
  uniq_bounds.reserve(bounds.size());
  for (double t : bounds) {
    if (uniq_bounds.empty() || (t - uniq_bounds.back()) > 1e-7) uniq_bounds.push_back(t);
  }
  return uniq_bounds;
}

std::vector<float> enumerate_exhaustive_tp2_candidate_ratios(const model::DenseModelSpec& model,
                                                             double target_r,
                                                             const std::vector<double>& uniq_bounds) {
  std::vector<float> cands;
  cands.reserve(uniq_bounds.size() + 85);
  // Phase-1 clean candidates: exact integer percentages 10..90% + exact interval midpoints `0.5 * (lo + hi)`,
  // ordered by ascending distance from BW-optimal `target_r` and deduplicated by FULL `(v0, kv0, h0, blk0)`!
  for (int pct = 10; pct <= 90; ++pct) {
    cands.push_back(canonical_tp2_ratio0(static_cast<double>(pct) / 100.0));
  }
  for (size_t i = 0; i + 1 < uniq_bounds.size(); ++i) {
    const double mid = 0.5 * (uniq_bounds[i] + uniq_bounds[i + 1]);
    cands.push_back(canonical_tp2_ratio0(mid));
  }
  std::sort(cands.begin(), cands.end());
  cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
  std::stable_sort(cands.begin(), cands.end(), [&](float a, float b) {
    const double da = std::abs(static_cast<double>(a) - target_r);
    const double db = std::abs(static_cast<double>(b) - target_r);
    if (std::abs(da - db) > 1e-7) return da < db;
    return a < b;
  });

  // R12 P1-2: Deduplicate by FULL `(v0, kv0, h0, blk0)` geometry across distinct layer shapes so distinct
  // 8-aligned LM-head splits inside the same `(kv0, blk0)` plateau are NEVER collapsed!
  std::vector<int> repr_layers;
  for (int l = 0; l < model.n_layer; ++l) {
    const auto& ls = model.layers[static_cast<size_t>(l)];
    bool dup_shape = false;
    for (int rl : repr_layers) {
      const auto& rs = model.layers[static_cast<size_t>(rl)];
      if (rs.n_head == ls.n_head && rs.n_head_kv == ls.n_head_kv && rs.head_dim == ls.head_dim &&
          rs.n_ff == ls.n_ff && rs.layer_attn_type == ls.layer_attn_type && rs.layer_ffn_type == ls.layer_ffn_type) {
        dup_shape = true;
        break;
      }
    }
    if (!dup_shape) repr_layers.push_back(l);
  }
  std::vector<std::vector<int>> seen_sigs;
  std::vector<float> filtered;
  seen_sigs.reserve(cands.size());
  filtered.reserve(cands.size());
  for (float r0_f : cands) {
    std::vector<int> sig;
    sig.reserve(repr_layers.size() * 3 + 1);
    sig.push_back(compute_tp2_head_vocab_split(model.n_vocab, static_cast<double>(r0_f)).v0);
    for (int rl : repr_layers) {
      const auto hs = compute_tp2_layer_head_split(model.layers[static_cast<size_t>(rl)], static_cast<double>(r0_f));
      sig.push_back(hs.kv0);
      sig.push_back(hs.h0);
      sig.push_back(hs.blk0);
    }
    if (std::find(seen_sigs.begin(), seen_sigs.end(), sig) == seen_sigs.end()) {
      seen_sigs.push_back(std::move(sig));
      filtered.push_back(r0_f);
    }
  }
  return filtered;
}

// Phase-2 exact integer-ppm (`1e-6`, matching `canonical_tp2_ratio0()`) LM-head monotonicity search over all
// `(lo, hi)` transition intervals ordered by distance from `target_r`: tests exact integer boundary ppm values
// (`floor(lo*1e6)..ceil(hi*1e6)` with ZERO fixed `1e-5` exclusion gap!) and runs exact integer binary search
// across every constant-`(kv0, h0, blk0)` interior plateau -> 100% mathematically complete over `[100000..900000]` ppm (R13 P1-1)!
template <typename EvalPairFn>
bool search_tp2_intervals_lm_head_exact(const model::DenseModelSpec& model,
                                        const std::vector<double>& uniq_bounds,
                                        double target_r,
                                        uint64_t usable0,
                                        uint64_t usable1,
                                        EvalPairFn&& eval_pair,
                                        float& out_ratio0,
                                        uint64_t& out_e0,
                                        uint64_t& out_e1) {
  static constexpr int kMinPpm = 100000;
  static constexpr int kMaxPpm = 900000;
  auto ppm_to_ratio = [](int ppm) noexcept -> float {
    return canonical_tp2_ratio0(static_cast<double>(std::clamp(ppm, kMinPpm, kMaxPpm)) / 1000000.0);
  };

  std::vector<int> repr_layers;
  for (int l = 0; l < model.n_layer; ++l) {
    const auto& ls = model.layers[static_cast<size_t>(l)];
    bool dup_shape = false;
    for (int rl : repr_layers) {
      const auto& rs = model.layers[static_cast<size_t>(rl)];
      if (rs.n_head == ls.n_head && rs.n_head_kv == ls.n_head_kv && rs.head_dim == ls.head_dim &&
          rs.n_ff == ls.n_ff && rs.layer_attn_type == ls.layer_attn_type && rs.layer_ffn_type == ls.layer_ffn_type) {
        dup_shape = true;
        break;
      }
    }
    if (!dup_shape) repr_layers.push_back(l);
  }
  auto geom_sig = [&](float r0_f) -> std::vector<int> {
    std::vector<int> sig;
    sig.reserve(repr_layers.size() * 3);
    for (int rl : repr_layers) {
      const auto hs = compute_tp2_layer_head_split(model.layers[static_cast<size_t>(rl)], static_cast<double>(r0_f));
      sig.push_back(hs.kv0);
      sig.push_back(hs.h0);
      sig.push_back(hs.blk0);
    }
    return sig;
  };
  auto try_ppm = [&](int ppm, uint64_t& e0_out, uint64_t& e1_out) -> bool {
    const float rf = ppm_to_ratio(ppm);
    const auto [e0, e1] = eval_pair(rf);
    e0_out = e0;
    e1_out = e1;
    if (e0 <= usable0 && e1 <= usable1) {
      out_ratio0 = rf;
      out_e0 = e0;
      out_e1 = e1;
      return true;
    }
    return false;
  };

  std::vector<size_t> order;
  order.reserve(uniq_bounds.size());
  for (size_t i = 0; i + 1 < uniq_bounds.size(); ++i) order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [&](size_t ia, size_t ib) {
    const double ma = 0.5 * (uniq_bounds[ia] + uniq_bounds[ia + 1]);
    const double mb = 0.5 * (uniq_bounds[ib] + uniq_bounds[ib + 1]);
    return std::abs(ma - target_r) < std::abs(mb - target_r);
  });
  for (size_t idx : order) {
    const double lo = uniq_bounds[idx];
    const double hi = uniq_bounds[idx + 1];
    int p_lo = std::clamp(static_cast<int>(std::floor(lo * 1000000.0)), kMinPpm, kMaxPpm);
    int p_hi = std::clamp(static_cast<int>(std::ceil(hi * 1000000.0)), kMinPpm, kMaxPpm);
    uint64_t tmp0 = 0, tmp1 = 0;
    if (p_hi - p_lo <= 4) {
      for (int p = p_lo; p <= p_hi; ++p) {
        if (try_ppm(p, tmp0, tmp1)) return true;
      }
      continue;
    }
    // Pin `[p_lo, p_hi]` strictly onto the interior `(kv0, h0, blk0)` plateau while testing every boundary ppm directly:
    const auto mid_sig = geom_sig(ppm_to_ratio(p_lo + (p_hi - p_lo) / 2));
    for (int step = 0; step < 3 && p_lo < p_hi && geom_sig(ppm_to_ratio(p_lo)) != mid_sig; ++step) {
      if (try_ppm(p_lo, tmp0, tmp1)) return true;
      ++p_lo;
    }
    for (int step = 0; step < 3 && p_hi > p_lo && geom_sig(ppm_to_ratio(p_hi)) != mid_sig; ++step) {
      if (try_ppm(p_hi, tmp0, tmp1)) return true;
      --p_hi;
    }
    uint64_t lo0 = 0, lo1 = 0, hi0 = 0, hi1 = 0;
    if (try_ppm(p_lo, lo0, lo1)) return true;
    if (p_hi > p_lo && try_ppm(p_hi, hi0, hi1)) return true;
    // Exact integer-ppm binary search on monotonic `v0(p)` across `[p_lo, p_hi]`:
    if (lo0 <= usable0 && hi1 <= usable1 && p_hi - p_lo > 1) {
      int a = p_lo;
      int b = p_hi;
      while (b - a > 1) {
        const int m = a + (b - a) / 2;
        uint64_t m0 = 0, m1 = 0;
        if (try_ppm(m, m0, m1)) return true;
        if (m0 <= usable0) a = m;
        else b = m;
      }
    }
  }
  return false;
}

// R11 P1-1: Single-source exact TP=2 per-rank VRAM calculation matching `build_split_plan()` byte-for-byte
// (weights + exact KV cache + exact activation/logits/global-KV-scratch/TP-P2P/PLE workspace + extra reserves)!
std::pair<uint64_t, uint64_t> compute_tp2_pair_vram_bytes(const model::DenseModelSpec& m,
                                                          int max_context,
                                                          int kv_fmt,
                                                          int max_slots,
                                                          double r0_raw,
                                                          uint64_t gpu0_extra_reserve,
                                                          uint64_t gpu1_extra_reserve,
                                                          int kv_pool_tokens,
                                                          bool keep_r0_full_head,
                                                          int prefill_chunk_tokens,
                                                          int spec_window_m) {
  const int ctx = std::max(64, max_context);
  const int slots = std::clamp(max_slots, 1, 32);
  const int eff_kv_fmt = std::clamp(kv_fmt, 0, 2);
  const double elem_bytes = (eff_kv_fmt == 2) ? 0.515625 : ((eff_kv_fmt == 1) ? 1.03125 : 2.0);
  const int eff_chunk = std::max(1, prefill_chunk_tokens);
  const int eff_spec_m = std::max(32, spec_window_m);
  const int global_pool_tokens = (kv_pool_tokens > 0) ? std::max(ctx, kv_pool_tokens) : (ctx * slots);

  const double r0 = static_cast<double>(canonical_tp2_ratio0(r0_raw));
  uint64_t b0 = m.bytes_norms + m.bytes_ple_vram;
  uint64_t b1 = m.bytes_norms + m.bytes_ple_vram;

  // 8-aligned LM head split (Rank 0 retains full head when `keep_r0_full_head` is true):
  const auto vs = compute_tp2_head_vocab_split(m.n_vocab, r0);
  b0 += keep_r0_full_head ? m.bytes_head
                          : static_cast<uint64_t>(std::llround(static_cast<double>(m.bytes_head) * vs.f0));
  b1 += static_cast<uint64_t>(std::llround(static_cast<double>(m.bytes_head) * vs.f1));

  int max_q0 = 0, max_kv0 = 0, max_ff0 = 0;
  int max_q1 = 0, max_kv1 = 0, max_ff1 = 0;
  bool any_attn_gate = false;
  uint64_t glob_scratch_kv0 = 0;
  uint64_t glob_scratch_kv1 = 0;

  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[static_cast<size_t>(l)];
    const auto hs = compute_tp2_layer_head_split(ls, r0);
    const uint64_t la = (static_cast<size_t>(l) < m.layer_attn_bytes.size()) ? m.layer_attn_bytes[static_cast<size_t>(l)] : 0ull;
    b0 += static_cast<uint64_t>(std::llround(static_cast<double>(la) * hs.attn_f0));
    b1 += static_cast<uint64_t>(std::llround(static_cast<double>(la) * hs.attn_f1));

    const uint64_t lf = (static_cast<size_t>(l) < m.layer_ffn_bytes.size()) ? m.layer_ffn_bytes[static_cast<size_t>(l)] : 0ull;
    b0 += static_cast<uint64_t>(std::llround(static_cast<double>(lf) * hs.ffn_f0));
    b1 += static_cast<uint64_t>(std::llround(static_cast<double>(lf) * hs.ffn_f1));

    const int kv_dim0 = hs.kv0 * ls.head_dim;
    const int kv_dim1 = hs.kv1 * ls.head_dim;
    max_q0 = std::max(max_q0, hs.h0 * ls.head_dim);
    max_q1 = std::max(max_q1, hs.h1 * ls.head_dim);
    max_kv0 = std::max(max_kv0, kv_dim0);
    max_kv1 = std::max(max_kv1, kv_dim1);
    max_ff0 = std::max(max_ff0, hs.ff0);
    max_ff1 = std::max(max_ff1, hs.ff1);
    if (ls.has_attn_gate) any_attn_gate = true;

    const int swa_alloc_toks =
        ls.is_sliding ? compute_swa_kv_alloc_tokens(ls.sliding_window, ctx, eff_chunk, eff_spec_m) : 0;
    const uint64_t eff_tokens_total =
        ls.is_sliding ? (static_cast<uint64_t>(swa_alloc_toks) * static_cast<uint64_t>(slots))
                      : static_cast<uint64_t>(global_pool_tokens);
    b0 += static_cast<uint64_t>(std::ceil(static_cast<double>(eff_tokens_total) * 2.0 * kv_dim0 * elem_bytes));
    b1 += static_cast<uint64_t>(std::ceil(static_cast<double>(eff_tokens_total) * 2.0 * kv_dim1 * elem_bytes));

    if (!ls.is_sliding) {
      glob_scratch_kv0 += static_cast<uint64_t>(
          std::ceil(static_cast<double>(eff_spec_m + 8) * 2.0 * kv_dim0 * elem_bytes));
      glob_scratch_kv1 += static_cast<uint64_t>(
          std::ceil(static_cast<double>(eff_spec_m + 8) * 2.0 * kv_dim1 * elem_bytes));
    }
  }

  const int v_loc0 = keep_r0_full_head ? m.n_vocab : vs.v0;
  const int v_loc1 = vs.v1;
  b0 += compute_dense_base_workspace_bytes(
            m.n_embd, max_q0, max_kv0, max_ff0, any_attn_gate, v_loc0, glob_scratch_kv0,
            2, eff_chunk, eff_spec_m, m.n_layer, m.ple_dim, m.bytes_ple_vram) +
        gpu0_extra_reserve;
  b1 += compute_dense_base_workspace_bytes(
            m.n_embd, max_q1, max_kv1, max_ff1, any_attn_gate, v_loc1, glob_scratch_kv1,
            2, eff_chunk, eff_spec_m, m.n_layer, m.ple_dim, m.bytes_ple_vram) +
        gpu1_extra_reserve;
  return {b0, b1};
}

}  // namespace

Tp2SplitDecision resolve_tp2_asymmetric_split(const model::DenseModelSpec& m,
                                              int max_context,
                                              int kv_fmt,
                                              int max_slots,
                                              uint64_t gpu0_free_bytes,
                                              double gpu0_bw_gbs,
                                              uint64_t gpu1_free_bytes,
                                              double gpu1_bw_gbs,
                                              const std::vector<float>& user_split,
                                              uint64_t gpu0_extra_reserve,
                                              uint64_t gpu1_extra_reserve,
                                              int kv_pool_tokens,
                                              bool keep_r0_full_head,
                                              int64_t vram_margin0_bytes,
                                              int64_t vram_margin1_bytes,
                                              int prefill_chunk_tokens,
                                              int spec_window_m) {
  auto estimate_pair = [&](double r0_raw) -> std::pair<uint64_t, uint64_t> {
    return compute_tp2_pair_vram_bytes(
        m, max_context, kv_fmt, max_slots, r0_raw, gpu0_extra_reserve, gpu1_extra_reserve,
        kv_pool_tokens, keep_r0_full_head, prefill_chunk_tokens, spec_window_m);
  };

  // R10 P1-4 + R11 P1-3: Apply exact PER-RANK margins (`margin0`, `margin1`) independently!
  // If only `vram_margin0_bytes >= 0` is supplied (`vram_margin1_bytes < 0`), apply `margin0` to both ranks;
  // when both are supplied (e.g. RTX 3090 WDDM 832 MiB on Rank 0 + T4 TCC 256 MiB on Rank 1), each rank uses its own!
  const uint64_t margin0 = (vram_margin0_bytes >= 0) ? static_cast<uint64_t>(vram_margin0_bytes) : (512ull << 20);
  const uint64_t margin1 = (vram_margin1_bytes >= 0) ? static_cast<uint64_t>(vram_margin1_bytes) : margin0;
  const uint64_t usable0 = (gpu0_free_bytes > margin0) ? (gpu0_free_bytes - margin0) : (gpu0_free_bytes / 2);
  const uint64_t usable1 = (gpu1_free_bytes > margin1) ? (gpu1_free_bytes - margin1) : (gpu1_free_bytes / 2);

  Tp2SplitDecision dec{};
  if (!user_split.empty()) {
    if (user_split.size() != 2) {
      vx::fail("TP2: --tensor-split expects exactly 2 weights for 2 GPUs (got {})", user_split.size());
    }
    const double w0 = static_cast<double>(user_split[0]);
    const double w1 = static_cast<double>(user_split[1]);
    if (w0 <= 0.0 || w1 <= 0.0 || !std::isfinite(w0) || !std::isfinite(w1)) {
      vx::fail("TP2: --tensor-split weights must be positive finite numbers");
    }
    const float r0_f = canonical_tp2_ratio0(w0, w1);
    const auto [e0, e1] = estimate_pair(static_cast<double>(r0_f));
    dec.ratio0 = r0_f;
    dec.est_gpu0_bytes = e0;
    dec.est_gpu1_bytes = e1;
    dec.fits_both_gpus = (gpu0_free_bytes == 0 || e0 <= usable0) && (gpu1_free_bytes == 0 || e1 <= usable1);
    return dec;
  }

  const double r_vram = (gpu0_free_bytes + gpu1_free_bytes > 0)
                            ? (static_cast<double>(gpu0_free_bytes) /
                               static_cast<double>(gpu0_free_bytes + gpu1_free_bytes))
                            : 0.5;
  const double r_bw = (gpu0_bw_gbs > 0.0 && gpu1_bw_gbs > 0.0)
                          ? (gpu0_bw_gbs / (gpu0_bw_gbs + gpu1_bw_gbs))
                          : r_vram;
  const double target_r = (std::abs(r_bw - 0.5) <= 0.05 && std::abs(r_vram - 0.5) <= 0.05)
                              ? 0.5
                              : std::clamp(r_bw, 0.15, 0.85);

  if (gpu0_free_bytes == 0 || gpu1_free_bytes == 0) {
    const float canon_t = canonical_tp2_ratio0(target_r);
    const auto [e0, e1] = estimate_pair(static_cast<double>(canon_t));
    dec.ratio0 = canon_t;
    dec.est_gpu0_bytes = e0;
    dec.est_gpu1_bytes = e1;
    dec.fits_both_gpus = true;
    return dec;
  }

  // R11 P1-2 + R12 P1-2: Phase 1 evaluates clean integer percentages & interval midpoints deduped by
  // `(v0, kv0, h0, blk0)`; Phase 2 performs exact LM-head monotonicity bisection over every `(lo, hi)` interval!
  const auto uniq_bounds = collect_tp2_transition_bounds(m);
  const auto cands = enumerate_exhaustive_tp2_candidate_ratios(m, target_r, uniq_bounds);
  bool found_feasible = false;
  float best_feas_r = canonical_tp2_ratio0(target_r);
  uint64_t best_feas_e0 = 0, best_feas_e1 = 0;

  float best_fallback_r = canonical_tp2_ratio0(std::clamp(r_vram, 0.10, 0.90));
  double best_fallback_peak = 1e9;
  uint64_t best_fb_e0 = 0, best_fb_e1 = 0;

  for (float cand : cands) {
    const auto [e0, e1] = estimate_pair(static_cast<double>(cand));
    const bool ok = (e0 <= usable0) && (e1 <= usable1);
    if (ok && !found_feasible) {
      found_feasible = true;
      best_feas_r = cand;
      best_feas_e0 = e0;
      best_feas_e1 = e1;
      break;
    }
    const double u0 = usable0 > 0 ? (static_cast<double>(e0) / static_cast<double>(usable0)) : 1e6;
    const double u1 = usable1 > 0 ? (static_cast<double>(e1) / static_cast<double>(usable1)) : 1e6;
    const double pk = std::max(u0, u1);
    if (pk < best_fallback_peak) {
      best_fallback_peak = pk;
      best_fallback_r = cand;
      best_fb_e0 = e0;
      best_fb_e1 = e1;
    }
  }
  if (!found_feasible) {
    found_feasible = search_tp2_intervals_lm_head_exact(
        m, uniq_bounds, target_r, usable0, usable1,
        [&](float r_f) { return estimate_pair(static_cast<double>(r_f)); },
        best_feas_r, best_feas_e0, best_feas_e1);
  }

  if (found_feasible) {
    dec.ratio0 = best_feas_r;
    dec.est_gpu0_bytes = best_feas_e0;
    dec.est_gpu1_bytes = best_feas_e1;
    dec.fits_both_gpus = true;
  } else {
    dec.ratio0 = best_fallback_r;
    dec.est_gpu0_bytes = best_fb_e0;
    dec.est_gpu1_bytes = best_fb_e1;
    dec.fits_both_gpus = false;
  }
  return dec;
}

Tp2RankSplitPlans build_tp2_rank_split_plans(const model::DenseModelSpec& model,
                                             const HardwareEnvelope& hw0,
                                             const HardwareEnvelope& hw1,
                                             const PlanOptions& rank0_opts,
                                             double ratio0,
                                             bool asymmetric,
                                             bool dflash_sharded_tp2) {
  Tp2RankSplitPlans out{};
  const double min_bw = std::min(hw0.gddr_bw_gbs, hw1.gddr_bw_gbs);
  // P1-5 & R10 P1-2: NEVER snap `49:51` or `51:49` back to `50:50`, and ALWAYS normalize through
  // `canonical_tp2_ratio0()` so planner and engine compute 100% identical block/head splits!
  const double r0 = asymmetric ? static_cast<double>(canonical_tp2_ratio0(ratio0)) : 0.5;
  const double r1 = 1.0 - r0;
  const bool is_asym = (std::abs(r0 - 0.5) > 1e-5);
  HardwareEnvelope env0 = hw0;
  HardwareEnvelope env1 = hw1;
  env0.gddr_bw_gbs = min_bw;
  env1.gddr_bw_gbs = min_bw;

  PlanOptions po0 = rank0_opts;
  po0.tp_world = 2;
  po0.tp_rank_index = 0;
  po0.tp_rank_share = r0;
  out.rank0 = build_split_plan(model, env0, po0);

  const uint64_t exp_df0 =
      (rank0_opts.spec_window_m > 1 || rank0_opts.drafter_loaded) ? rank0_opts.drafter_vram_bytes : 0ull;
  const uint64_t r1_base_tap = compute_tp2_rank1_base_tap_vram_bytes(
      model.n_embd, rank0_opts.dflash_tap_layer_count, rank0_opts.prefill_chunk_tokens,
      exp_df0 > 0, dflash_sharded_tp2);

  PlanOptions po1 = rank0_opts;
  po1.tp_world = 2;
  po1.tp_rank_index = 1;
  po1.tp_rank_share = r1;
  po1.drafter_vram_bytes = dflash_sharded_tp2 ? exp_df0 : r1_base_tap;
  po1.drafter_loaded = (po1.drafter_vram_bytes > 0);
  po1.mmproj_vram_bytes = 0;
  po1.mmproj_optional_vram_bytes = 0;
  po1.mmproj_offload_activation_bytes = 0;
  po1.mmproj_post_engine_reserve_bytes = 0;
  po1.tp_keep_full_head_on_rank0 = false;
  out.rank1 = build_split_plan(model, env1, po1);
  out.ratio0 = r0;
  out.asymmetric = is_asym;
  return out;
}

Tp2VerifiedSplit resolve_tp2_verified_split(const model::DenseModelSpec& model,
                                            const HardwareEnvelope& hw0,
                                            const HardwareEnvelope& hw1,
                                            const PlanOptions& rank0_opts,
                                            const std::vector<float>& user_split,
                                            bool dflash_sharded_tp2) {
  Tp2VerifiedSplit out{};
  const int kv_fmt = rank0_opts.kv_q4_fwht ? 2 : (rank0_opts.kv_fp8_or_q8 ? 1 : 0);
  const int slots = std::max(1, rank0_opts.max_slots);
  const uint64_t exp_df0 =
      (rank0_opts.spec_window_m > 1 || rank0_opts.drafter_loaded) ? rank0_opts.drafter_vram_bytes : 0ull;
  const uint64_t r1_base_tap = compute_tp2_rank1_base_tap_vram_bytes(
      model.n_embd, rank0_opts.dflash_tap_layer_count, rank0_opts.prefill_chunk_tokens,
      exp_df0 > 0, dflash_sharded_tp2);
  const uint64_t exp_df1 = dflash_sharded_tp2 ? exp_df0 : r1_base_tap;
  const uint64_t g0_ex = compute_tp2_rank0_extra_vram_bytes(
      exp_df0, rank0_opts.mmproj_vram_bytes, rank0_opts.mmproj_post_engine_reserve_bytes, rank0_opts.lora_vram_bytes);
  const uint64_t g1_ex = compute_tp2_rank1_extra_vram_bytes(
      exp_df0, dflash_sharded_tp2, rank0_opts.lora_vram_bytes, r1_base_tap);
  // R11 P1-3: Compute PER-RANK effective VRAM margins independently (e.g. RTX 3090 WDDM 832 MiB vs T4 TCC 256 MiB)!
  const int64_t margin0_b = static_cast<int64_t>(compute_effective_vram_margin_bytes(hw0, rank0_opts));
  const int64_t margin1_b = static_cast<int64_t>(compute_effective_vram_margin_bytes(hw1, rank0_opts));

  auto evaluate_candidate = [&](float r0_f, Tp2SplitDecision& dec_out, Tp2RankSplitPlans& plans_out) -> bool {
    const float canon_r0 = canonical_tp2_ratio0(static_cast<double>(r0_f));
    const std::vector<float> split_pair = make_verified_tp2_engine_tensor_split(canon_r0);
    // R11 P1-1 & P1-3: `resolve_tp2_asymmetric_split()` now uses the EXACT SAME workspace/KV/reserve formula and
    // per-rank margins as `build_tp2_rank_split_plans()` AND `tp2_engine.cu`! Enforce BOTH checks strictly so
    // the planner can NEVER approve a split that `tp2_engine.cu` would reject at runtime!
    dec_out = resolve_tp2_asymmetric_split(
        model, rank0_opts.max_context, kv_fmt, slots,
        hw0.vram_free_bytes, hw0.gddr_bw_gbs, hw1.vram_free_bytes, hw1.gddr_bw_gbs,
        split_pair, g0_ex, g1_ex, rank0_opts.kv_pool_tokens, rank0_opts.tp_keep_full_head_on_rank0,
        margin0_b, margin1_b, rank0_opts.prefill_chunk_tokens, rank0_opts.spec_window_m);
    if (!dec_out.fits_both_gpus) return false;
    try {
      plans_out = build_tp2_rank_split_plans(
          model, hw0, hw1, rank0_opts, static_cast<double>(canon_r0), /*asymmetric=*/true, dflash_sharded_tp2);
      // R10 P1-1: Mirror `tp2_engine.cu:1318-1322` — subtract final `plans_out.rank0.mmproj_vram_bytes`
      // (which already includes optional auto/hybrid vision VRAM claimed inside `build_split_plan()`)
      // instead of only `rank0_opts.mmproj_vram_bytes`, eliminating vision memory double-counting!
      const uint64_t post_engine_extra =
          (rank0_opts.mmproj_post_engine_reserve_bytes > plans_out.rank0.mmproj_vram_bytes)
              ? (rank0_opts.mmproj_post_engine_reserve_bytes - plans_out.rank0.mmproj_vram_bytes)
              : 0ull;
      const bool ok0 = (plans_out.rank0.attn_layers_in_vram == model.n_layer && plans_out.rank0.head_in_vram &&
                        plans_out.rank0.drafter_vram_bytes >= exp_df0 && plans_out.rank0.ffn_vram_ratio >= 0.999 &&
                        (plans_out.rank0.total_vram_used_bytes + post_engine_extra) <= plans_out.rank0.usable_vram_budget);
      const bool ok1 = (plans_out.rank1.attn_layers_in_vram == model.n_layer && plans_out.rank1.head_in_vram &&
                        plans_out.rank1.drafter_vram_bytes >= exp_df1 && plans_out.rank1.ffn_vram_ratio >= 0.999 &&
                        plans_out.rank1.total_vram_used_bytes <= plans_out.rank1.usable_vram_budget);
      if (ok0 && ok1) {
        dec_out.ratio0 = canon_r0;
        dec_out.est_gpu0_bytes = plans_out.rank0.total_vram_used_bytes + post_engine_extra;
        dec_out.est_gpu1_bytes = plans_out.rank1.total_vram_used_bytes;
        dec_out.fits_both_gpus = true;
        return true;
      }
      return false;
    } catch (const std::exception&) {
      return false;
    }
  };

  if (!user_split.empty()) {
    validate_tensor_split_for_tp_world(2, user_split, "dense_planner");
    const float r0_f = canonical_tp2_ratio0(static_cast<double>(user_split[0]), static_cast<double>(user_split[1]));
    Tp2SplitDecision dec_c{};
    Tp2RankSplitPlans plans_c{};
    const bool ok = evaluate_candidate(r0_f, dec_c, plans_c);
    out.decision = dec_c;
    out.decision.ratio0 = r0_f;
    out.decision.fits_both_gpus = ok;
    if (ok) {
      out.plans = std::move(plans_c);
      out.has_plans = true;
    }
    return out;
  }

  const double r_vram = (hw0.vram_free_bytes + hw1.vram_free_bytes > 0)
                            ? (static_cast<double>(hw0.vram_free_bytes) /
                               static_cast<double>(hw0.vram_free_bytes + hw1.vram_free_bytes))
                            : 0.5;
  const double r_bw = (hw0.gddr_bw_gbs > 0.0 && hw1.gddr_bw_gbs > 0.0)
                          ? (hw0.gddr_bw_gbs / (hw0.gddr_bw_gbs + hw1.gddr_bw_gbs))
                          : r_vram;
  const double target_r = (std::abs(r_bw - 0.5) <= 0.05 && std::abs(r_vram - 0.5) <= 0.05)
                              ? 0.5
                              : std::clamp(r_bw, 0.15, 0.85);

  // R11 P1-2 + R12 P1-2: Phase 1 evaluates clean integer percentages & interval midpoints deduped by
  // `(v0, kv0, h0, blk0)`; Phase 2 performs exact LM-head monotonicity bisection over every `(lo, hi)` interval!
  const auto uniq_bounds = collect_tp2_transition_bounds(model);
  const auto cand_ratios = enumerate_exhaustive_tp2_candidate_ratios(model, target_r, uniq_bounds);
  for (float cand : cand_ratios) {
    Tp2SplitDecision dec_c{};
    Tp2RankSplitPlans plans_c{};
    if (evaluate_candidate(cand, dec_c, plans_c)) {
      out.decision = dec_c;
      out.decision.ratio0 = cand;
      out.decision.fits_both_gpus = true;
      out.plans = std::move(plans_c);
      out.has_plans = true;
      return out;
    }
  }
  {
    const uint64_t usable0_est =
        (hw0.vram_free_bytes > static_cast<uint64_t>(margin0_b))
            ? (hw0.vram_free_bytes - static_cast<uint64_t>(margin0_b))
            : (hw0.vram_free_bytes / 2);
    const uint64_t usable1_est =
        (hw1.vram_free_bytes > static_cast<uint64_t>(margin1_b))
            ? (hw1.vram_free_bytes - static_cast<uint64_t>(margin1_b))
            : (hw1.vram_free_bytes / 2);
    float exact_r = 0.5f;
    uint64_t ex_e0 = 0, ex_e1 = 0;
    if (search_tp2_intervals_lm_head_exact(
            model, uniq_bounds, target_r, usable0_est, usable1_est,
            [&](float r_f) {
              return compute_tp2_pair_vram_bytes(
                  model, rank0_opts.max_context, kv_fmt, slots, static_cast<double>(r_f),
                  g0_ex, g1_ex, rank0_opts.kv_pool_tokens, rank0_opts.tp_keep_full_head_on_rank0,
                  rank0_opts.prefill_chunk_tokens, rank0_opts.spec_window_m);
            },
            exact_r, ex_e0, ex_e1)) {
      Tp2SplitDecision dec_c{};
      Tp2RankSplitPlans plans_c{};
      if (evaluate_candidate(exact_r, dec_c, plans_c)) {
        out.decision = dec_c;
        out.decision.ratio0 = exact_r;
        out.decision.fits_both_gpus = true;
        out.plans = std::move(plans_c);
        out.has_plans = true;
        return out;
      }
    }
  }

  out.decision = resolve_tp2_asymmetric_split(
      model, rank0_opts.max_context, kv_fmt, slots,
      hw0.vram_free_bytes, hw0.gddr_bw_gbs, hw1.vram_free_bytes, hw1.gddr_bw_gbs,
      {}, g0_ex, g1_ex, rank0_opts.kv_pool_tokens, rank0_opts.tp_keep_full_head_on_rank0,
      margin0_b, margin1_b, rank0_opts.prefill_chunk_tokens, rank0_opts.spec_window_m);
  out.decision.fits_both_gpus = false;
  out.has_plans = false;
  return out;
}

void validate_final_split_plan_or_fail(const model::DenseModelSpec& mspec,
                                       const SplitPlan& splan,
                                       const PlanOptions& popts,
                                       std::string_view cmd_name) {
  const uint64_t expected_df =
      (popts.spec_window_m > 1 || popts.drafter_loaded) ? popts.drafter_vram_bytes : 0ull;
  const bool need_full_ffn = (popts.tp_world > 1);
  if (splan.attn_layers_in_vram != mspec.n_layer || !splan.head_in_vram ||
      splan.drafter_vram_bytes < expected_df ||
      (need_full_ffn && splan.ffn_vram_ratio < 0.999)) {
    vx::fail("{}: final SplitPlan violates mandatory VRAM residency (attn={}/{}, head={}, ffn={:.1f}%, "
             "drafter={:.1f}/{:.1f} MiB, usable={:.2f} GiB) at ctx={}, slots={}; "
             "reduce --ctx/--max-slots/--dflash-slots or use --kv-q8/--kv-q4",
             cmd_name, splan.attn_layers_in_vram, mspec.n_layer, splan.head_in_vram ? "VRAM" : "HOST",
             splan.ffn_vram_ratio * 100.0, splan.drafter_vram_bytes / 1048576.0, expected_df / 1048576.0,
             splan.usable_vram_budget / 1073741824.0, popts.max_context, popts.max_slots);
  }
}

}  // namespace axd::plan
