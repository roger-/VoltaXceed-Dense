#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#endif

#include "cli/bundle_hub.h"
#include "core/error.h"
#include "core/ggml_types.h"
#include "core/parse_util.h"
#include "gguf/gguf.h"
#include "lora/lora_adapter.h"
#include "model/dense_model.h"
#include "plan/dense_planner.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/vtq.h"
#include "ref/dense_ref.h"
#include "tokenizer/tokenizer.h"
#include "vision/vision_encoder.h"

#if defined(AXD_HAVE_CUDA)
#include "cli/axd_kcheck.h"
#include "engine/hybrid_engine.h"
#include "quant/fitq_encoder_128.h"
#include "quant/vtq_encoder_sm70.h"
#include "server/openai_server.h"
#include "spec/json_grammar.h"
#include "spec/speculative.h"
#endif

namespace {

uint32_t parse_type_name(std::string_view s) {
  if (s == "FITQ_T2" || s == "T2" || s == "2.2") return static_cast<uint32_t>(vx::GgmlType::FITQ_T2);
  if (s == "FITQ_T2P5" || s == "T2P5" || s == "2.6") return static_cast<uint32_t>(vx::GgmlType::FITQ_T2P5);
  if (s == "FITQ_T3" || s == "T3" || s == "3.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  if (s == "FITQ_T3P5" || s == "T3P5" || s == "3.6") return static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  if (s == "FITQ_T4" || s == "T4" || s == "4.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  if (s == "FITQ_T5" || s == "T5" || s == "5.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
  if (s == "VTQ_T2") return static_cast<uint32_t>(vx::GgmlType::VTQ_T2);
  if (s == "VTQ_T2P5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T2P5);
  if (s == "VTQ_T3") return static_cast<uint32_t>(vx::GgmlType::VTQ_T3);
  if (s == "VTQ_T3P5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5);
  if (s == "VTQ_T4") return static_cast<uint32_t>(vx::GgmlType::VTQ_T4);
  if (s == "VTQ_T5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T5);
  if (s == "Q8_0") return static_cast<uint32_t>(vx::GgmlType::Q8_0);
  if (s == "F16") return static_cast<uint32_t>(vx::GgmlType::F16);
  if (s == "BF16") return static_cast<uint32_t>(vx::GgmlType::BF16);
  vx::fail("Unknown quantization type '{}' (expected FITQ_T2..T5, VTQ_T2..T5, Q8_0, F16, BF16)", s);
}

axd::plan::VisionVramBudget estimate_mmproj_vram_budget(const std::string& mmproj_path,
                                                        axd::vision::VisionOffloadMode vision_mode,
                                                        int explicit_vram_layers) {
  if (mmproj_path.empty()) return {};
  std::error_code ec;
  const auto mm_sz = std::filesystem::file_size(vx::platform::utf8_path(mmproj_path), ec);
  if (!ec && mm_sz > 0) {
    return axd::plan::estimate_vision_vram_budget(static_cast<uint64_t>(mm_sz), vision_mode, explicit_vram_layers);
  }
  constexpr uint64_t kFallbackAct = 512ull * 1024 * 1024;
  return axd::plan::VisionVramBudget{kFallbackAct, 0, 0, kFallbackAct};
}

void fail_unknown_flag(const char* cmd,
                       std::string_view flag,
                       const std::vector<std::string_view>& known) {
  const std::string sug = axd::cli::suggest_closest_flag(flag, known);
  if (!sug.empty()) {
    vx::fail("{}: unknown argument '{}' (did you mean '{}'?)", cmd, flag, sug);
  }
  vx::fail("{}: unknown argument '{}' (run `{} --help`)", cmd, flag, cmd);
}

#if defined(AXD_HAVE_CUDA)
const char* getenv_nonempty(const char* name) {
  if (!name) return nullptr;
  const char* v = std::getenv(name);
  return (v && v[0] != '\0') ? v : nullptr;
}
axd::cli::DiscoveredBundle resolve_cli_model_input(std::string& model_arg,
                                                   std::string& drafter_arg,
                                                   bool explicit_drafter,
                                                   bool no_drafter,
                                                   std::string& mmproj_path,
                                                   bool explicit_mmproj,
                                                   bool no_vision,
                                                   uint64_t avail_vram_bytes) {
  axd::cli::DiscoveredBundle b;
  if (model_arg.empty()) return b;
  const std::filesystem::path lp = vx::platform::utf8_path(model_arg);
  std::error_code ec;
  if (std::filesystem::exists(lp, ec)) {
    b = axd::cli::discover_model_bundle(
        lp, avail_vram_bytes, "",
        /*auto_drafter=*/(!no_drafter && !explicit_drafter),
        /*auto_vision=*/(!no_vision && !explicit_mmproj));
  } else {
    const auto spec = axd::cli::parse_hf_spec(model_arg, /*allow_bare=*/true);
    if (spec.valid) {
      axd::cli::PullOptions popts;
      b = axd::cli::pull_hf_model(spec, popts);
      if (no_drafter) b.drafter_path.clear();
      if (no_vision) b.mmproj_path.clear();
    } else {
      vx::fail("Model path '{}' does not exist and is not a valid HuggingFace repo spec "
               "(use local path, directory, or hf:org/repo)",
               model_arg);
    }
  }

  model_arg = vx::platform::path_to_utf8(b.main_path);
  if (no_drafter) {
    drafter_arg = "none";
  } else if (!explicit_drafter && !b.drafter_path.empty()) {
    drafter_arg = vx::platform::path_to_utf8(b.drafter_path);
  }
  if (no_vision) {
    mmproj_path.clear();
  } else if (!explicit_mmproj && !b.mmproj_path.empty()) {
    mmproj_path = vx::platform::path_to_utf8(b.mmproj_path);
  }
  const std::string draft_tag =
      (!no_drafter && !drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none")
          ? (" | drafter=" + vx::platform::path_to_utf8(vx::platform::utf8_path(drafter_arg).filename()))
          : std::string();
  const std::string vision_tag =
      (!no_vision && !mmproj_path.empty())
          ? (" | vision=" + vx::platform::path_to_utf8(vx::platform::utf8_path(mmproj_path).filename()))
          : std::string();
  std::printf("[BUNDLE] id='%s' | main=%s (%.2f GiB)%s%s\n",
              b.id.c_str(),
              vx::platform::path_to_utf8(b.main_path.filename()).c_str(),
              static_cast<double>(b.main_bytes) / (1024.0 * 1024.0 * 1024.0),
              draft_tag.c_str(),
              vision_tag.c_str());
  return b;
}
#endif

#if defined(AXD_HAVE_CUDA)
std::vector<int> parse_device_list(std::string_view s, std::string_view flag_name, bool allow_auto_or_multi = true) {
  if (s.empty()) vx::fail("Empty device list after {}", flag_name);
  if (allow_auto_or_multi && (s == "auto" || s == "AUTO")) {
    return {};  // Empty signals automatic topology- and capacity-aware GPU selection!
  }
  std::vector<int> out;
  size_t pos = 0;
  while (pos < s.size()) {
    const size_t comma = s.find(',', pos);
    const std::string_view tok = (comma == std::string_view::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    if (tok.empty()) vx::fail("Invalid device list '{}' after {}", s, flag_name);
    const int d = vx::cli::parse_strict_int(tok, flag_name);
    if (d < 0) vx::fail("{}: device {} must be >= 0", flag_name, d);
    if (std::find(out.begin(), out.end(), d) != out.end()) {
      vx::fail("{}: duplicate device {} in '{}'", flag_name, d, s);
    }
    out.push_back(d);
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  if (out.empty() || (!allow_auto_or_multi && out.size() != 1 && out.size() != 2 && out.size() != 4)) {
    vx::fail("{}: expected 1, 2, or 4 GPU indices (e.g. `0`, `2,3`, or `2,3,4,5`), got '{}'", flag_name, s);
  }
  return out;
}

int parse_dflash_slots_arg(std::string_view sv, std::string_view flag_name) {
  if (sv == "auto") return 0;
  if (sv == "off" || sv == "none" || sv == "0") return -1;
  const int v = vx::cli::parse_strict_int(sv, flag_name);
  if (v < 1 || v > 16) {
    vx::fail("{}: expected 'auto', 'off', or integer in [1, 16], got '{}'", flag_name, sv);
  }
  return v;
}

axd::engine::TpLinkMode resolve_tp_link_mode(std::string_view cli_tp_link, std::string_view cmd_name) {
  if (cli_tp_link == "host") return axd::engine::TpLinkMode::Host;
  if (cli_tp_link == "p2p") return axd::engine::TpLinkMode::P2P;
  if (cli_tp_link == "pcie") return axd::engine::TpLinkMode::PcieP2P;
  if (cli_tp_link != "auto") {
    vx::fail("{}: --tp-link must be auto, p2p, pcie, or host (got '{}')", cmd_name, cli_tp_link);
  }
  if (const char* env_link = std::getenv("VXD_TP_LINK"); env_link && env_link[0] != '\0') {
    if (std::strcmp(env_link, "host") == 0) return axd::engine::TpLinkMode::Host;
    if (std::strcmp(env_link, "p2p") == 0) return axd::engine::TpLinkMode::P2P;
    if (std::strcmp(env_link, "pcie") == 0) return axd::engine::TpLinkMode::PcieP2P;
  }
  return axd::engine::TpLinkMode::Auto;
}

axd::plan::HardwareEnvelope select_tp_envelope(const vx::probe::Result& pr,
                                               const std::vector<int>& devices,
                                               axd::engine::TpLinkMode link_mode,
                                               bool& out_tp_p2p,
                                               bool& out_tp_nvlink,
                                               const std::vector<float>& tensor_split = {},
                                               double* out_tp_rank_share = nullptr,
                                               double verified_tp2_ratio0 = 0.0) {
  out_tp_p2p = false;
  out_tp_nvlink = false;
  if (out_tp_rank_share) *out_tp_rank_share = 0.0;
  if (devices.empty()) return axd::plan::envelope_from_probe(pr, 0);
  auto hw0 = axd::plan::envelope_from_probe(pr, devices[0]);
  if (devices.size() <= 1) return hw0;
  if (devices.size() == 2 || devices.size() == 4) {
    axd::engine::TpCommTransport tr = axd::engine::TpCommTransport::HostMailboxLl8;
    out_tp_p2p = axd::engine::prepare_tp_p2p(devices, link_mode, &tr);
    out_tp_nvlink = (tr == axd::engine::TpCommTransport::NvLinkTorq);
  }
  if (devices.size() == 2) {
    const auto hw1 = axd::plan::envelope_from_probe(pr, devices[1]);
    double r0 = 0.5;
    bool asym = false;
    // P1-2: Propagate verified `dec.ratio0` from `select_optimal_gpu_topology()` directly to Rank 0's envelope
    // so KV-head rounding boundaries (e.g. 55% = 4 heads vs 56.25% = 5 heads) NEVER drift between selection & serving!
    if (verified_tp2_ratio0 > 0.0) {
      r0 = std::clamp(verified_tp2_ratio0, 0.10, 0.90);
      asym = (std::abs(r0 - 0.5) > 0.01);
      if (asym) {
        auto hw = hw0;
        hw.gddr_bw_gbs = std::min(hw0.gddr_bw_gbs, hw1.gddr_bw_gbs);
        if (out_tp_rank_share) *out_tp_rank_share = r0;
        return hw;
      }
    } else if (tensor_split.size() >= 2 && tensor_split[0] > 0.0f && tensor_split[1] > 0.0f) {
      r0 = static_cast<double>(tensor_split[0]) /
           (static_cast<double>(tensor_split[0]) + static_cast<double>(tensor_split[1]));
      r0 = std::clamp(r0, 0.10, 0.90);
      asym = (std::abs(r0 - 0.5) > 0.01);
    } else {
      const double f0 = static_cast<double>(hw0.vram_free_bytes);
      const double f1 = static_cast<double>(hw1.vram_free_bytes);
      const double fmax = std::max(f0, f1);
      if (fmax > 0.0 && std::abs(f0 - f1) / fmax > 0.03) {
        r0 = std::clamp(f0 / (f0 + f1), 0.10, 0.90);
        asym = true;
      }
    }
    if (asym) {
      auto hw = hw0;
      hw.gddr_bw_gbs = std::min(hw0.gddr_bw_gbs, hw1.gddr_bw_gbs);
      if (out_tp_rank_share) *out_tp_rank_share = r0;
      return hw;
    }
  }
  auto hw = hw0;
  for (size_t i = 1; i < devices.size(); ++i) {
    const auto hwi = axd::plan::envelope_from_probe(pr, devices[i]);
    hw.vram_total_bytes = std::min(hw.vram_total_bytes, hwi.vram_total_bytes);
    hw.vram_free_bytes = std::min(hw.vram_free_bytes, hwi.vram_free_bytes);
    hw.gddr_bw_gbs = std::min(hw.gddr_bw_gbs, hwi.gddr_bw_gbs);
  }
  return hw;
}

struct PreparedCompanionDrafter {
  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::ref::RawDenseWeights> draft_rw;
  bool use_dflash = false;
  bool dflash_tp2_active = false;
  int dflash_tp_world = 1;
  uint64_t drafter_vram_reserve = 0;
  uint64_t dflash_base_vram_bytes = 0;
  uint64_t dflash_kv_per_slot_bytes = 0;
};

// Shared TP=2/4 DFlash policy used identically by `vxd run`, `vxd serve`, and `vxd chat`:
// aligns VRAM reservation, DFlash sharding, and Rank-0 full-head sizing with actual activated CUDA P2P state.
PreparedCompanionDrafter prepare_companion_drafter(const std::string& drafter_arg,
                                                   const std::vector<int>& devices,
                                                   bool tp_p2p_active,
                                                   int max_ctx,
                                                   int dflash_slots = 1) {
  PreparedCompanionDrafter out;
  const bool use_companion = (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none");
  if (!use_companion) return out;

  out.draft_mf = std::make_unique<vx::gguf::ModelFiles>(
      vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
  if (axd::spec::is_dflash_gguf(*out.draft_mf)) {
    out.use_dflash = true;
    const int w = static_cast<int>(devices.size());
    const bool can_sh = axd::spec::should_shard_dflash_tp(*out.draft_mf, w, tp_p2p_active);
    out.dflash_tp2_active = can_sh;
    out.dflash_tp_world = can_sh ? w : 1;
    out.dflash_kv_per_slot_bytes = axd::spec::estimate_dflash_kv_per_slot_bytes(*out.draft_mf, max_ctx, out.dflash_tp_world);
    const uint64_t vram_1 = axd::spec::estimate_dflash_vram_bytes(*out.draft_mf, max_ctx, out.dflash_tp_world, 1);
    out.dflash_base_vram_bytes = (vram_1 > out.dflash_kv_per_slot_bytes) ? (vram_1 - out.dflash_kv_per_slot_bytes) : 0ull;
    out.drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*out.draft_mf, max_ctx, out.dflash_tp_world, std::max(1, dflash_slots));
  } else {
    const auto d_bound = axd::model::bind_dense_gguf(*out.draft_mf);
    out.drafter_vram_reserve = axd::plan::estimate_companion_drafter_vram_bytes(d_bound.spec);
    out.draft_rw = std::make_unique<axd::ref::RawDenseWeights>(
        axd::ref::load_raw_weights_from_gguf(*out.draft_mf, d_bound));
  }
  return out;
}

std::unique_ptr<axd::engine::HybridDenseEngine> create_companion_drafter_engine(
    const axd::ref::RawDenseWeights& draft_rw,
    const axd::plan::HardwareEnvelope& base_hw,
    const axd::plan::SplitPlan& target_plan,
    const axd::engine::EngineConfig& target_ecfg,
    int max_ctx,
    int kv_fmt) {
  axd::plan::PlanOptions dpopts;
  dpopts.max_context = max_ctx;
  dpopts.spec_window_m = 1;
  dpopts.kv_fp8_or_q8 = (kv_fmt == 1);
  dpopts.kv_q4_fwht = (kv_fmt == 2);
  dpopts.drafter_vram_bytes = 0;
  // Margin was already deducted in `target_plan.usable_vram_budget`; avoid double-deducting on remaining VRAM.
  dpopts.vram_margin_mb_override = 0;
  const auto d_hw = axd::plan::remaining_vram_envelope_for_companion(base_hw, target_plan);
  const auto dplan = axd::plan::build_split_plan(draft_rw.spec, d_hw, dpopts);
  axd::engine::EngineConfig d_ecfg = target_ecfg;
  d_ecfg.tp_devices.clear();
  d_ecfg.keep_full_head_on_rank0 = false;
  d_ecfg.max_slots = 1;
  d_ecfg.lora_stack = nullptr;
  return std::make_unique<axd::engine::HybridDenseEngine>(draft_rw, dplan, d_ecfg);
}

struct ResolvedGpuTopology {
  vx::probe::Result pr;
  std::vector<int> devices;
  axd::plan::HardwareEnvelope hw;
  axd::plan::TopologySelection sel;
  bool tp_p2p_active = false;
  bool tp_nvlink = false;
  double tp_rank_share = 0.0;
};

uint64_t hash_vision_result(const axd::vision::VisionEncodeResult& er) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](const void* ptr, size_t nbytes) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < nbytes; ++i) {
      h ^= static_cast<uint64_t>(p[i]);
      h *= 1099511628211ULL;
    }
  };
  mix(&er.grid_h, sizeof(er.grid_h));
  mix(&er.grid_w, sizeof(er.grid_w));
  mix(&er.num_merged_tokens, sizeof(er.num_merged_tokens));
  if (!er.embeds_f32.empty()) {
    mix(er.embeds_f32.data(), er.embeds_f32.size() * sizeof(float));
  }
  return h ? h : 1ull;
}

uint64_t estimate_drafter_vram_for_ctx(const PreparedCompanionDrafter& comp,
                                       int cand_ctx,
                                       int dflash_slots) {
  if (comp.use_dflash && comp.draft_mf) {
    return axd::spec::estimate_dflash_vram_bytes(
        *comp.draft_mf, cand_ctx, comp.dflash_tp_world, std::clamp(dflash_slots, 1, 16));
  }
  return comp.drafter_vram_reserve;
}

// P1-3: Final SplitPlan residency invariant check (matches `hybrid_engine.cu` mandatory GPU residency!).
void validate_final_split_plan_or_fail(const axd::model::DenseModelSpec& mspec,
                                       const axd::plan::SplitPlan& splan,
                                       const axd::plan::PlanOptions& popts,
                                       std::string_view cmd_name) {
  const uint64_t expected_df =
      (popts.spec_window_m > 1 || popts.drafter_loaded) ? popts.drafter_vram_bytes : 0ull;
  if (splan.attn_layers_in_vram != mspec.n_layer || !splan.head_in_vram ||
      splan.drafter_vram_bytes < expected_df) {
    vx::fail("{}: final SplitPlan violates mandatory VRAM residency (attn={}/{}, head={}, drafter={:.1f}/{:.1f} MiB, "
             "usable={:.2f} GiB) at ctx={}, slots={}; reduce --ctx/--max-slots/--dflash-slots or use --kv-q8/--kv-q4",
             cmd_name, splan.attn_layers_in_vram, mspec.n_layer, splan.head_in_vram ? "VRAM" : "HOST",
             splan.drafter_vram_bytes / 1048576.0, expected_df / 1048576.0,
             splan.usable_vram_budget / 1073741824.0, popts.max_context, popts.max_slots);
  }
}

// Probes GPUs and resolves `--devices auto` (or multi-GPU candidate lists) using model VRAM fit + P2P/NVLink topology!
// When user explicitly specifies 1, 2, or 4 GPUs (e.g. `0`, `2,3`, `2,3,4,5`), probes ONLY those GPUs (never touching busy peers).
ResolvedGpuTopology resolve_gpu_topology_for_model(const std::vector<int>& req_devices,
                                                   const axd::model::DenseModelSpec& mspec,
                                                   const axd::plan::PlanOptions& base_opts,
                                                   const std::string& drafter_arg,
                                                   int max_ctx,
                                                   axd::engine::TpLinkMode tp_link_mode,
                                                   uint64_t lora_vram_tp2 = 0,
                                                   int req_dflash_slots = 1,
                                                   uint64_t lora_vram_tp4 = 0,
                                                   const std::vector<float>& tensor_split = {},
                                                   std::string_view cmd_name = "vxd",
                                                   bool auto_ctx = false,
                                                   int min_required_ctx = 0) {
  // P1-3: Validate explicit `--tensor-split` weight shape upfront before probing GPUs!
  if (!tensor_split.empty()) {
    const int want_w = static_cast<int>(tensor_split.size());
    axd::plan::validate_tensor_split_for_tp_world(want_w, tensor_split, cmd_name);
  }
  ResolvedGpuTopology out;
  if (req_devices.size() == 1 || req_devices.size() == 2 || req_devices.size() == 4) {
    axd::plan::validate_tensor_split_for_tp_world(static_cast<int>(req_devices.size()), tensor_split, cmd_name);
    out.devices = req_devices;
    vx::probe::Options po;
    po.devices = out.devices;
    out.pr = vx::probe::load_or_run_cached(po, vx::probe::probe_gpus);
    out.hw = select_tp_envelope(out.pr, out.devices, tp_link_mode, out.tp_p2p_active, out.tp_nvlink,
                                tensor_split, &out.tp_rank_share,
                                out.sel.tp2_asym_split ? out.sel.tp2_rank0_share : 0.0);
    out.sel.devices = out.devices;
    out.sel.tp_world = static_cast<int>(out.devices.size());
    out.sel.tp_p2p = out.tp_p2p_active;
    out.sel.tp_nvlink = out.tp_nvlink;
    out.sel.link_label = (out.devices.size() == 1)
                             ? "single-gpu"
                             : (out.tp_nvlink ? "NVLink-TORQ"
                                              : (out.tp_p2p_active ? "PCIe-P2P-LL8" : "PCIe-Host-LL8"));
    if (out.devices.size() == 1) {
      out.sel.reason = std::format("pinned GPU {}", out.devices[0]);
    } else {
      std::string dev_csv;
      for (size_t i = 0; i < out.devices.size(); ++i) {
        if (i > 0) dev_csv += ",";
        dev_csv += std::to_string(out.devices[i]);
      }
      out.sel.reason = std::format("pinned TP={} ({}) via {}", out.devices.size(), dev_csv, out.sel.link_label);
    }
    return out;
  }

  // Auto-selection (`--devices auto` / omitted) or >2 candidate GPUs:
  // Probe inventory first (lightweight, skips touching other GPUs' link buffers until filtered!).
  vx::probe::Options inv_po;
  inv_po.measure_memory = true;
  inv_po.measure_links = false;
  inv_po.devices = req_devices;  // Empty -> all visible GPUs
  out.pr = vx::probe::load_or_run_cached(inv_po, vx::probe::probe_gpus);

  std::vector<axd::plan::GpuCandidate> cands;
  std::vector<int> cand_ids;
  for (const auto& g : out.pr.gpus) {
    if (!g.error.empty() || g.vram_total == 0) continue;
    if (!req_devices.empty() && std::find(req_devices.begin(), req_devices.end(), g.index) == req_devices.end()) {
      continue;
    }
    axd::plan::GpuCandidate gc;
    gc.device_id = g.index;
    gc.name = g.name;
    gc.cc_major = g.cc_major;
    gc.cc_minor = g.cc_minor;
    gc.sm_count = g.sm_count;
    gc.vram_total_bytes = g.vram_total;
    gc.vram_free_bytes = g.vram_free > 0 ? g.vram_free : static_cast<uint64_t>(g.vram_total * 0.94);
    gc.is_wddm = (g.driver_model == "WDDM");
    for (const auto& lk : out.pr.links) {
      if (lk.gpu == g.index && lk.hbm_gbs > 10.0) { gc.hbm_bw_gbs = lk.hbm_gbs; break; }
    }
    if (gc.hbm_bw_gbs <= 10.0) {
      gc.hbm_bw_gbs = (g.cc_major == 7 && g.cc_minor == 0) ? 830.0 : (g.cc_major >= 8 ? 500.0 : 300.0);
    }
    cands.push_back(std::move(gc));
  }

  if (cands.empty()) {
    axd::plan::validate_tensor_split_for_tp_world(1, tensor_split, cmd_name);
    out.devices = {0};
    out.hw = axd::plan::envelope_from_probe(out.pr, 0);
    out.sel.devices = {0};
    out.sel.tp_world = 1;
    out.sel.link_label = "single-gpu";
    out.sel.reason = "fallback to GPU 0";
    return out;
  }

  // Filter out heavily busy GPUs (< 2.5 GiB free) before running pairwise P2P topology checks so we never touch occupied GPUs!
  std::vector<axd::plan::GpuCandidate> topo_cands;
  for (const auto& gc : cands) {
    if (gc.vram_free_bytes >= (2560ull * 1024 * 1024)) topo_cands.push_back(gc);
  }
  if (topo_cands.empty()) topo_cands = cands;
  // Sort descending by free VRAM and cap pairwise probe to top-6 idle GPUs.
  std::sort(topo_cands.begin(), topo_cands.end(), [](const auto& a, const auto& b) {
    if (a.vram_free_bytes != b.vram_free_bytes) return a.vram_free_bytes > b.vram_free_bytes;
    return a.device_id < b.device_id;
  });
  if (topo_cands.size() > 6) topo_cands.resize(6);
  for (const auto& gc : topo_cands) cand_ids.push_back(gc.device_id);

  std::vector<axd::plan::GpuPairLink> pair_links;
  const bool tp_link_force_p2p =
      (tp_link_mode == axd::engine::TpLinkMode::P2P || tp_link_mode == axd::engine::TpLinkMode::PcieP2P);
  if (cand_ids.size() >= 2) {
    std::vector<double> solo_h2d(cand_ids.size(), 12.0);
    const auto mtopo = vx::probe::probe_multi_topology(cand_ids, out.pr.gpus, solo_h2d);
    for (const auto& p : mtopo.pairs) {
      axd::plan::GpuPairLink gl;
      gl.dev_a = p.dev_a;
      gl.dev_b = p.dev_b;
      // Match `prepare_tp_p2p()`: Host disables P2P, Auto requires native atomics or PIX switch, P2P/PCIe forces P2P.
      const bool auto_ok = (tp_link_mode == axd::engine::TpLinkMode::Auto) &&
                           (p.p2p_atomic_supported || p.topo == vx::probe::PairTopo::Pix);
      const bool p2p_allowed = p.p2p_supported && (tp_link_force_p2p || auto_ok);
      gl.p2p_supported = p2p_allowed;
      gl.p2p_atomic = p.p2p_atomic_supported;
      gl.nvlink_active = p.nvlink_active && p2p_allowed && (tp_link_mode != axd::engine::TpLinkMode::PcieP2P);
      gl.nvlink_lanes = p.nvlink_lanes;
      gl.p2p_bi_gbs = p.p2p_bi_gbs;
      gl.topo = p.topo;
      pair_links.push_back(gl);
    }
  }

  // Estimate companion drafter VRAM for TP=1 / TP=2 / TP=4 without loading weights into GPU yet
  // (using the exact same single-source reservation, explicit DFlash slot count & sharding rules as `prepare_companion_drafter()`):
  uint64_t df_vram_tp1 = 0, df_vram_tp2 = 0, df_vram_tp4 = 0;
  auto drafter_kind = axd::plan::DrafterTopologyKind::None;
  const int eff_df_slots = std::clamp(req_dflash_slots, 1, 16);
  std::function<uint64_t(int, int)> drafter_vram_for_ctx_tp;
  if (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none") {
    try {
      auto dmf = std::make_shared<vx::gguf::ModelFiles>(
          vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
      if (axd::spec::is_dflash_gguf(*dmf)) {
        const bool can_sh2 = axd::spec::should_shard_dflash_tp(*dmf, 2, /*tp_p2p_active=*/true);
        const bool can_sh4 = axd::spec::should_shard_dflash_tp(*dmf, 4, /*tp_p2p_active=*/true);
        df_vram_tp1 = axd::spec::estimate_dflash_vram_bytes(*dmf, max_ctx, 1, eff_df_slots);
        df_vram_tp2 = can_sh2 ? axd::spec::estimate_dflash_vram_bytes(*dmf, max_ctx, 2, eff_df_slots) : df_vram_tp1;
        df_vram_tp4 = can_sh4 ? axd::spec::estimate_dflash_vram_bytes(*dmf, max_ctx, 4, eff_df_slots) : df_vram_tp1;
        drafter_kind = axd::plan::classify_dflash_topology_kind(can_sh2, can_sh4);
        // P1-7: Recompute per-rank DFlash VRAM at each `probe_ctx` during `--ctx auto` GPU candidate selection!
        drafter_vram_for_ctx_tp = [dmf, eff_df_slots, can_sh2, can_sh4](int probe_ctx, int tp_w) -> uint64_t {
          const int eff_w = (tp_w == 4 && can_sh4) ? 4 : ((tp_w == 2 && can_sh2) ? 2 : 1);
          return axd::spec::estimate_dflash_vram_bytes(*dmf, probe_ctx, eff_w, eff_df_slots);
        };
      } else {
        const auto db = axd::model::bind_dense_gguf(*dmf);
        df_vram_tp1 = axd::plan::estimate_companion_drafter_vram_bytes(db.spec);
        df_vram_tp2 = df_vram_tp1;
        df_vram_tp4 = df_vram_tp1;
        drafter_kind = axd::plan::DrafterTopologyKind::Companion;
      }
    } catch (...) {
    }
  }

  // Select optimal topology, then verify live CUDA P2P (`prepare_tp_p2p` + u64 stress probe) ONLY on the chosen subset.
  // If live P2P verification downgrades a TP=2/4 subset to Host-LL8 (changing unsharded DFlash + full Rank-0 head VRAM),
  // update `pair_links` with the observed ground truth and re-evaluate candidates cleanly.
  const int required_tp_world = tensor_split.empty() ? 0 : static_cast<int>(tensor_split.size());
  while (true) {
    out.sel = axd::plan::select_optimal_gpu_topology(
        mspec, topo_cands, pair_links, base_opts, df_vram_tp1, df_vram_tp2,
        /*allow_tp2=*/true, lora_vram_tp2, drafter_kind, tp_link_force_p2p, df_vram_tp4, lora_vram_tp4,
        required_tp_world, tensor_split, auto_ctx, min_required_ctx, drafter_vram_for_ctx_tp);
    out.devices = out.sel.devices;
    axd::plan::validate_tensor_split_for_tp_world(static_cast<int>(out.devices.size()), tensor_split, cmd_name);

    vx::probe::Options sel_po;
    sel_po.devices = out.devices;
    out.pr = vx::probe::load_or_run_cached(sel_po, vx::probe::probe_gpus);
    out.hw = select_tp_envelope(out.pr, out.devices, tp_link_mode, out.tp_p2p_active, out.tp_nvlink,
                                tensor_split, &out.tp_rank_share,
                                out.sel.tp2_asym_split ? out.sel.tp2_rank0_share : 0.0);

    if ((out.devices.size() == 2 || out.devices.size() == 4) &&
        (out.sel.tp_p2p != out.tp_p2p_active || out.sel.tp_nvlink != out.tp_nvlink)) {
      bool updated = false;
      for (size_t i = 0; i < out.devices.size(); ++i) {
        for (size_t j = i + 1; j < out.devices.size(); ++j) {
          for (auto& lk : pair_links) {
            if ((lk.dev_a == out.devices[i] && lk.dev_b == out.devices[j]) ||
                (lk.dev_a == out.devices[j] && lk.dev_b == out.devices[i])) {
              if (lk.p2p_supported != out.tp_p2p_active || lk.nvlink_active != out.tp_nvlink) {
                lk.p2p_supported = out.tp_p2p_active;
                lk.nvlink_active = out.tp_nvlink;
                if (!out.tp_p2p_active) lk.p2p_atomic = false;
                updated = true;
              }
            }
          }
        }
      }
      if (updated) continue;
    }
    out.sel.tp_p2p = out.tp_p2p_active;
    out.sel.tp_nvlink = out.tp_nvlink;
    break;
  }
  return out;
}

axd::plan::Tp2SplitDecision evaluate_tp2_split_for_topology(
    const ResolvedGpuTopology& gtopo,
    const axd::model::DenseModelSpec& mspec,
    int cand_ctx,
    int kv_fmt,
    int slots,
    int kv_pool_tokens,
    const std::vector<float>& tensor_split,
    uint64_t gpu0_extra_reserve,
    uint64_t gpu1_extra_reserve,
    bool keep_r0_full_head) {
  axd::plan::Tp2SplitDecision dec;
  if (gtopo.devices.size() != 2 || gtopo.devices[0] == gtopo.devices[1]) {
    dec.fits_both_gpus = true;
    return dec;
  }
  const auto hw0 = axd::plan::envelope_from_probe(gtopo.pr, gtopo.devices[0]);
  const auto hw1 = axd::plan::envelope_from_probe(gtopo.pr, gtopo.devices[1]);
  return axd::plan::resolve_tp2_asymmetric_split(
      mspec, cand_ctx, kv_fmt, slots,
      hw0.vram_free_bytes, hw0.gddr_bw_gbs,
      hw1.vram_free_bytes, hw1.gddr_bw_gbs,
      tensor_split, gpu0_extra_reserve, gpu1_extra_reserve,
      kv_pool_tokens, keep_r0_full_head);
}

// P1-3 & P1-4: Single-source TP=2 candidate check shared across auto-ctx and auto-slots search:
// validates BOTH Rank 0 and Rank 1 via `build_tp2_rank_split_plans()` using the actual `--vram-margin-mb` / WDDM
// budget and exact verified `dec.ratio0` (matching `build_and_validate_final_split_plan()` 1:1!).
bool tp2_candidate_fits_both_ranks(const ResolvedGpuTopology& gtopo,
                                   const axd::model::DenseModelSpec& mspec,
                                   const axd::plan::PlanOptions& base_popts,
                                   int cand_ctx,
                                   int kv_fmt,
                                   int slots,
                                   int kv_pool_tokens,
                                   const std::vector<float>& tensor_split,
                                   uint64_t cand_drafter_vram,
                                   uint64_t gpu0_extra_reserve,
                                   uint64_t gpu1_extra_reserve,
                                   bool dflash_tp2_active,
                                   double* out_ratio0 = nullptr) {
  if (gtopo.devices.size() != 2 || gtopo.devices[0] == gtopo.devices[1]) {
    if (out_ratio0) *out_ratio0 = 0.5;
    return true;
  }
  const auto dec = evaluate_tp2_split_for_topology(
      gtopo, mspec, cand_ctx, kv_fmt, slots, kv_pool_tokens, tensor_split,
      gpu0_extra_reserve, gpu1_extra_reserve, base_popts.tp_keep_full_head_on_rank0);
  if (out_ratio0) *out_ratio0 = static_cast<double>(dec.ratio0);
  if (!dec.fits_both_gpus) return false;
  const auto hw0 = axd::plan::envelope_from_probe(gtopo.pr, gtopo.devices[0]);
  const auto hw1 = axd::plan::envelope_from_probe(gtopo.pr, gtopo.devices[1]);
  axd::plan::PlanOptions po = base_popts;
  po.max_context = cand_ctx;
  po.max_slots = slots;
  po.drafter_vram_bytes = cand_drafter_vram;
  po.tp_world = 2;
  po.tp_rank_index = 0;
  const bool is_asym = (std::abs(dec.ratio0 - 0.5f) > 0.01f);
  const uint64_t exp_df0 = (po.spec_window_m > 1 || po.drafter_loaded) ? po.drafter_vram_bytes : 0ull;
  const uint64_t exp_df1 = dflash_tp2_active ? exp_df0 : 0ull;
  try {
    const auto plans = axd::plan::build_tp2_rank_split_plans(
        mspec, hw0, hw1, po, static_cast<double>(dec.ratio0), is_asym, dflash_tp2_active);
    const bool ok0 = (plans.rank0.attn_layers_in_vram == mspec.n_layer && plans.rank0.head_in_vram &&
                      plans.rank0.drafter_vram_bytes >= exp_df0 && plans.rank0.ffn_vram_ratio >= 0.999);
    const bool ok1 = (plans.rank1.attn_layers_in_vram == mspec.n_layer && plans.rank1.head_in_vram &&
                      plans.rank1.drafter_vram_bytes >= exp_df1 && plans.rank1.ffn_vram_ratio >= 0.999);
    return ok0 && ok1;
  } catch (const std::exception&) {
    return false;
  }
}

axd::plan::Tp2SplitDecision validate_tp2_fit_or_fail(const ResolvedGpuTopology& gtopo,
                                                     const axd::model::DenseModelSpec& mspec,
                                                     int max_ctx,
                                                     int kv_fmt,
                                                     int slots,
                                                     int kv_pool_tokens,
                                                     const std::vector<float>& tensor_split,
                                                     uint64_t gpu0_extra_reserve,
                                                     uint64_t gpu1_extra_reserve,
                                                     bool keep_r0_full_head,
                                                     std::string_view cmd_label) {
  axd::plan::Tp2SplitDecision dec{};
  if (gtopo.devices.size() != 2 || gtopo.devices[0] == gtopo.devices[1]) return dec;
  dec = evaluate_tp2_split_for_topology(
      gtopo, mspec, max_ctx, kv_fmt, slots, kv_pool_tokens, tensor_split,
      gpu0_extra_reserve, gpu1_extra_reserve, keep_r0_full_head);
  if (!dec.fits_both_gpus) {
    const auto hw0 = axd::plan::envelope_from_probe(gtopo.pr, gtopo.devices[0]);
    const auto hw1 = axd::plan::envelope_from_probe(gtopo.pr, gtopo.devices[1]);
    const double g = 1073741824.0;
    const char* kv_lbl = (kv_fmt == 2) ? "q4_fwht" : ((kv_fmt == 1) ? "int8" : "fp16");
    vx::fail("{}: TP=2 model + KV (ctx={}, slots={}, kv={}, split={:.0f}:{:.0f}) exceeds per-GPU free VRAM "
             "(GPU{}: est {:.2f} GiB / free {:.2f} GiB, GPU{}: est {:.2f} GiB / free {:.2f} GiB); "
             "try --kv-q4, smaller --ctx, or --tensor-split auto",
             cmd_label, max_ctx, slots, kv_lbl, dec.ratio0 * 100.0f, (1.0f - dec.ratio0) * 100.0f,
             gtopo.devices[0], static_cast<double>(dec.est_gpu0_bytes) / g, static_cast<double>(hw0.vram_free_bytes) / g,
             gtopo.devices[1], static_cast<double>(dec.est_gpu1_bytes) / g, static_cast<double>(hw1.vram_free_bytes) / g);
  }
  return dec;
}

axd::plan::SplitPlan build_and_validate_final_split_plan(const ResolvedGpuTopology& gtopo,
                                                         const axd::model::DenseModelSpec& mspec,
                                                         const axd::plan::PlanOptions& popts,
                                                         const axd::plan::Tp2SplitDecision& tp2_dec,
                                                         const std::vector<float>& tensor_split,
                                                         bool dflash_tp2_active,
                                                         std::string_view cmd_label) {
  (void)tensor_split;
  if (gtopo.devices.size() == 2 && gtopo.devices[0] != gtopo.devices[1]) {
    const auto hw0 = axd::plan::envelope_from_probe(gtopo.pr, gtopo.devices[0]);
    const auto hw1 = axd::plan::envelope_from_probe(gtopo.pr, gtopo.devices[1]);
    // P1-4: Honor ANY verified asymmetric `tp2_dec.ratio0` even on equal-VRAM twin GPUs (no <=3% override!).
    const bool is_asym = (std::abs(tp2_dec.ratio0 - 0.5f) > 0.01f);
    const auto plans = axd::plan::build_tp2_rank_split_plans(
        mspec, hw0, hw1, popts, static_cast<double>(tp2_dec.ratio0), is_asym, dflash_tp2_active);
    validate_final_split_plan_or_fail(mspec, plans.rank0, popts, cmd_label);
    axd::plan::PlanOptions po1 = popts;
    po1.drafter_vram_bytes = dflash_tp2_active ? popts.drafter_vram_bytes : 0ull;
    po1.drafter_loaded = dflash_tp2_active && (po1.drafter_vram_bytes > 0);
    po1.mmproj_vram_bytes = 0;
    po1.mmproj_optional_vram_bytes = 0;
    po1.mmproj_offload_activation_bytes = 0;
    po1.mmproj_post_engine_reserve_bytes = 0;
    po1.tp_keep_full_head_on_rank0 = false;
    validate_final_split_plan_or_fail(mspec, plans.rank1, po1, cmd_label);
    return plans.rank0;
  }
  const auto splan = axd::plan::build_split_plan(mspec, gtopo.hw, popts);
  validate_final_split_plan_or_fail(mspec, splan, popts, cmd_label);
  return splan;
}

struct LoadedPrompt {
  std::string label;
  std::string text;
  std::string json_schema;
  std::vector<std::string> batch_texts;  // Populated for multi-item sparkDash files (`*_c16.json`)
};

int parse_max_slots_arg(std::string_view sv, std::string_view flag_name) {
  if (sv == "auto" || sv == "0") return 0;
  const int v = vx::cli::parse_strict_int(sv, flag_name);
  if (v < 1 || v > axd::engine::kMaxBatchSlots) {
    vx::fail("{}: expected 'auto' or integer in [1, {}], got '{}'", flag_name, axd::engine::kMaxBatchSlots, sv);
  }
  return v;
}

std::unique_ptr<axd::lora::LoraAdapterStack> load_cli_lora_stack(const std::vector<std::string>& lora_specs,
                                                                 const axd::model::DenseModelSpec& mspec) {
  if (lora_specs.empty()) return nullptr;
  auto stack = std::make_unique<axd::lora::LoraAdapterStack>();
  for (const auto& spec : lora_specs) {
    const int before = stack->total_pairs;
    axd::lora::load_gguf_lora_into_stack(spec, mspec, *stack);
    const auto [path, scale] = axd::lora::parse_lora_spec(spec);
    std::printf("[LORA] Loaded '%s' (scale=%.3f, +%d pairs, max_rank=%d)\n",
                path.c_str(), scale, stack->total_pairs - before, stack->max_rank);
  }
  return stack;
}

// Reads a prompt (and optional `"json_schema"` + `"items"` batch) from a sparkDash JSON file or plain UTF-8 text file.
LoadedPrompt load_prompt_case(const std::string& path) {
  std::ifstream in(vx::platform::utf8_path(path), std::ios::binary);
  if (!in) vx::fail("Cannot open prompt file '{}'", path);
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string raw = ss.str();

  LoadedPrompt lp;
  const std::filesystem::path fsp = vx::platform::utf8_path(path);
  const std::string parent = fsp.has_parent_path() ? vx::platform::path_to_utf8(fsp.parent_path().filename()) : "";
  const std::string fname = vx::platform::path_to_utf8(fsp.filename());
  lp.label = parent.empty() ? fname : (parent + "/" + fname);

  if (!path.ends_with(".json")) {
    lp.text = raw;
    lp.batch_texts.push_back(raw);
    return lp;
  }

  const auto doc = axd::server::JsonValue::parse(raw);
  const axd::server::JsonValue* selected = &doc;
  const auto* p_val = doc.find("p");
  if (!p_val || !p_val->is_string()) {
    if (const auto* items = doc.find("items"); items && items->is_array() && !items->arr.empty()) {
      for (const auto& it : items->arr) {
        if (const auto* ip = it.find("p"); ip && ip->is_string()) {
          lp.batch_texts.push_back(ip->str);
        }
      }
      selected = &items->arr[0];
      p_val = selected->find("p");
    }
  }
  if (!p_val || !p_val->is_string()) vx::fail("Prompt JSON '{}' has no string \"p\" field", path);
  lp.text = p_val->str;
  if (lp.batch_texts.empty()) lp.batch_texts.push_back(lp.text);
  if (const auto* sch = selected->find("json_schema"); sch && sch->is_object()) {
    lp.json_schema = sch->dump();
  } else if (selected != &doc) {
    if (const auto* top_sch = doc.find("json_schema"); top_sch && top_sch->is_object()) {
      lp.json_schema = top_sch->dump();
    }
  }
  return lp;
}
#endif  // AXD_HAVE_CUDA

void print_usage() {
  std::printf(
      "VoltaXceed-Dense (`vxd` v0.2.0) - Volta sm_70 (V100 16GB/32GB, 1x / 2x / 4x NVLink TORQ & PCIe LL8 TP=2/4) & Ampere sm_86 VTQ/FITQ + DFlash-2 + Vision Engine\n"
      "\n"
      "Quick Start:\n"
      "  vxd pull hf:<org>/<repo>                    Download & SHA-256 verify a GGUF bundle into local cache\n"
      "  vxd serve ./my_model_dir                    Auto-discover GGUF + DFlash-2 + Vision + --ctx auto\n"
      "  vxd serve --models-dir ./models             Router Mode: on-demand multi-model swap\n"
      "  vxd chat  ./my_model_dir                    Interactive multi-turn REPL with KV prefix reuse\n"
      "\n"
      "Commands:\n"
      "  vxd --version | -v | version                Show version and build architecture ID.\n"
      "  vxd pull <hf:org/repo[:filter]> [--no-verify] [--quiet] [--cache-dir <dir>]\n"
      "      Download & SHA-256 verify a HuggingFace GGUF bundle (model + DFlash + Vision) into local cache.\n"
      "  vxd list [--models-dir <dir>] [--cache-dir <dir>]\n"
      "      List all locally cached and discovered runnable model bundles.\n"
      "  vxd rm <name|org/repo> [--cache-dir <dir>]  Remove a cached model bundle.\n"
      "  vxd probe\n"
      "      Measure local GPU (sm_70/sm_86), HBM2/GDDR6 BW, PCIe H2D/D2H BW, and Per-NUMA AVX2 RAM BW.\n"
      "  vxd plan [<model.gguf|dir> | --model <path> | --preset muse-glimmer-30b|gemma4-31b|gemma4-12b|qwen3-32b|llama3-70b]\n"
      "           [--card live|v100-16g|v100-32g|t4-16g|all-volta|all-sm86|rtx3060-12g|rtx3090-24g]\n"
      "           [--attn-type FITQ_T4] [--ffn-type FITQ_T3P5] [--global-ffn-type FITQ_T3P5] [--tp 1|2|4]\n"
      "           [--tensor-split auto|75,25] [--ctx auto|32768] [--max-slots 1..32] [--kv-pool-tokens <N>]\n"
      "           [--spec-m 16] [--vram-margin-mb 832] [--geglu-skip 0.0] [--kv-q8|--kv-q4|--kv-f16]\n"
      "      Compute exact Full-VRAM (V100 16GB!) or 3-Way Hybrid + Paged KV + DFlash-2 split & roofline tok/s.\n"
      "  vxd kcheck [--device 0 | --devices 0,1 | --devices 2,3,4,5] [--tp-link auto|p2p|pcie|host]\n"
      "      Run Volta sm_70 FP16 WMMA / sm_86 IMMA / Paged KV / Q4-FWHT / PLE / LoRA / Embeddings & TP=2/4 checks.\n"
      "  vxd vision-check --mmproj <vision.gguf> --image <img.png|url> [--allow-remote-images] [--device 0]\n"
      "                   [--vision-mode auto|vram|hybrid|stream] [--dump-f32 <out.bin>]\n"
      "      Encode an image with the Vision Encoder, inspect VRAM/RAM tier placement & stats, or dump FP32 features.\n"
      "  vxd speedbench [--preset muse-glimmer-30b] [--ffn-type FITQ_T3P5] [--steps 16] [--device 0]\n"
      "      Live physical full-footprint throughput benchmark on hardware.\n"
      "  vxd quantize <input.gguf> <output_fitq.gguf> [--attn-type FITQ_T4] [--ffn-type FITQ_T3P5]\n"
      "               [--global-ffn-type FITQ_T3P5] [--head-type FITQ_T4] [--device 0]\n"
      "      Native GPU-accelerated mixed-tier FITQ-128 GGUF converter.\n"
      "  vxd run [<model|dir|hf:...>] [--drafter <dflash2.gguf|suffix|none>] [--no-drafter] [--lora <adapter.gguf>[:scale]]\n"
      "          [--mmproj <vision.gguf>] [--no-vision] [--vision-mode auto|vram|hybrid|stream] [--vision-vram-layers <N>]\n"
      "          [--image <img.png|url>] [--allow-remote-images] [--prompt \"...\" | --prompt-file <sparkdash.json>]\n"
      "          [--chat|--no-chat] [--reasoning-effort auto|low|medium|high|xhigh|none] [--max-tokens 128] [--ctx auto|8192]\n"
      "          [--concurrency 1..32] [--max-slots auto|1..32] [--dflash-slots auto|off|1..16] [--kv-q8|--kv-q4|--kv-f16] [--kv-pool-tokens <N>]\n"
      "          [--temp 0.0] [--reps 1] [--cooldown-temp 0] [--cooldown-sec 0] [--vram-margin-mb <MiB>]\n"
      "          [--relax 0.30] [--relax-prose 0.10] [--no-relax] [--devices auto|0|0,1|2,3,4,5] [--tensor-split auto|75,25] [--tp-link auto|p2p|pcie|host]\n"
      "      Run end-to-end 1-GPU / 2-GPU / 4-GPU TP=2/4 + DFlash-2 + Continuous Batching + Vision + LoRA inference.\n"
      "  vxd chat [<model|dir|hf:...>] [--drafter <dflash2.gguf|suffix|none>] [--no-drafter] [--lora <adapter.gguf>[:scale]]\n"
      "           [--mmproj <vision.gguf>] [--no-vision] [--allow-remote-images] [--system \"...\"] [--ctx auto|8192] [--max-tokens 1024]\n"
      "           [--temp 0.7] [--reasoning-effort auto|low|medium|high|none] [--kv-q8|--kv-q4|--kv-f16]\n"
      "           [--device 0 | --devices 0,1 | --devices 2,3,4,5] [--tensor-split auto|75,25] [--tp-link auto|p2p|pcie|host]\n"
      "      Interactive multi-turn terminal REPL with KV prefix reuse, live streaming, and /commands.\n"
      "  vxd serve [<model|dir|hf:...>] [--alias <id>] [--config <file.toml|.json>] [--models-dir <dir>] [--models-max <N>]\n"
      "            [--drafter <dflash2.gguf|suffix|none>] [--no-drafter] [--lora <adapter.gguf>[:scale]]\n"
      "            [--mmproj <vision.gguf>] [--no-vision] [--vision-mode auto|vram|hybrid|stream] [--vision-vram-layers <N>]\n"
      "            [--allow-local-images] [--allow-remote-images] [--host 127.0.0.1] [--port 8080] [--ctx auto|32768]\n"
      "            [--max-slots auto|1..32] [--kv-q8|--kv-q4|--kv-f16] [--kv-pool-tokens <N>] [--chunked-prefill 512]\n"
      "            [--spec-m 16] [--vram-margin-mb <MiB>] [--relax <r>] [--relax-prose <r>] [--no-relax]\n"
      "            [--api-key <token>] [--cors-origin <origin>] [--geglu-skip 0.0]\n"
      "            [--device 0 | --devices 0,1 | --devices 2,3,4,5] [--tensor-split auto|75,25] [--tp-link auto|p2p|pcie|host]\n"
      "      Start multi-protocol local server: OpenAI (/v1/chat/completions, /v1/responses, /v1/completions,\n"
      "      /v1/embeddings), Anthropic (/v1/messages), Ollama (/api/chat, /api/generate, /api/tags),\n"
      "      Router Mode (/v1/models/load|unload), Telemetry (/health 503->200, /props, /slots, /metrics), and KO/EN WebUI (/).\n"
      "\n"
      "Run `vxd <command> --help` for detailed per-command flags and environment variables.\n");
}

int cmd_pull(int argc, char** argv) {
  std::string target;
  axd::cli::PullOptions popts;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: vxd pull <hf:org/repo[:filter]> [--no-verify] [--quiet] [--cache-dir <dir>]\n"
                  "Environment: HF_TOKEN (private repos), VXD_CACHE_DIR (override cache root)\n");
      return 0;
    }
    if (a == "--no-verify") popts.verify_sha256 = false;
    else if (a == "--quiet" || a == "-q") popts.quiet = true;
    else if (a == "--cache-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --cache-dir");
      popts.cache_dir = vx::platform::utf8_path(argv[++i]);
    } else if (!a.empty() && a[0] != '-' && target.empty()) {
      target = std::string(a);
    } else {
      static const std::vector<std::string_view> kPullFlags = {
          "--no-verify", "--quiet", "-q", "--cache-dir", "--help", "-h"};
      fail_unknown_flag("vxd pull", a, kPullFlags);
    }
  }
  if (target.empty()) vx::fail("vxd pull: specify a HuggingFace repo (e.g. `vxd pull hf:org/repo`)");
  const auto spec = axd::cli::parse_hf_spec(target, /*allow_bare=*/true);
  if (!spec.valid) vx::fail("vxd pull: invalid HuggingFace repo spec '{}'", target);
  const auto b = axd::cli::pull_hf_model(spec, popts);
  std::printf("[PULL] Ready: %s\n", vx::platform::path_to_utf8(b.main_path).c_str());
  if (!b.drafter_path.empty()) {
    std::printf("       DFlash : %s\n", vx::platform::path_to_utf8(b.drafter_path).c_str());
  }
  if (!b.mmproj_path.empty()) {
    std::printf("       Vision : %s\n", vx::platform::path_to_utf8(b.mmproj_path).c_str());
  }
  std::printf("       Run with: %s\n", axd::cli::format_pull_run_command(b).c_str());
  return 0;
}

int cmd_list(int argc, char** argv) {
  std::vector<std::filesystem::path> dirs;
  std::filesystem::path cache_dir;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: vxd list [--models-dir <dir>] [--cache-dir <dir>]\n");
      return 0;
    }
    if (a == "--models-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --models-dir");
      dirs.push_back(vx::platform::utf8_path(argv[++i]));
    } else if (a == "--cache-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --cache-dir");
      cache_dir = vx::platform::utf8_path(argv[++i]);
    } else if (!a.empty() && a[0] != '-') {
      dirs.push_back(vx::platform::utf8_path(a));
    } else {
      static const std::vector<std::string_view> kListFlags = {
          "--models-dir", "--cache-dir", "--help", "-h"};
      fail_unknown_flag("vxd list", a, kListFlags);
    }
  }
  if (dirs.empty()) {
    dirs.push_back(cache_dir.empty() ? axd::cli::default_vxd_cache_dir() : cache_dir);
  }
  const auto bundles = axd::cli::discover_all_models_in_dirs(dirs, 0);
  if (bundles.empty()) {
    std::printf("No models found in %s\n", vx::platform::path_to_utf8(dirs[0]).c_str());
    std::printf("Pull a model with: vxd pull hf:<org>/<repo>\n");
    return 0;
  }
  std::printf("%-36s  %-10s  %-8s  %-6s  %-6s  %s\n",
              "MODEL ID", "FAMILY", "SIZE", "DFLASH", "VISION", "PATH");
  for (const auto& b : bundles) {
    const double gib = static_cast<double>(b.main_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("%-36s  %-10s  %5.2f GB  %-6s  %-6s  %s\n",
                b.id.c_str(),
                b.family.empty() ? "-" : b.family.c_str(),
                gib,
                b.drafter_path.empty() ? "no" : "yes",
                b.mmproj_path.empty() ? "no" : "yes",
                vx::platform::path_to_utf8(b.main_path).c_str());
  }
  return 0;
}

int cmd_rm(int argc, char** argv) {
  std::string query;
  std::filesystem::path cache_dir;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: vxd rm <model_id|org/repo> [--cache-dir <dir>]\n");
      return 0;
    }
    if (a == "--cache-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --cache-dir");
      cache_dir = vx::platform::utf8_path(argv[++i]);
    } else if (!a.empty() && a[0] != '-' && query.empty()) {
      query = std::string(a);
    } else {
      static const std::vector<std::string_view> kRmFlags = {"--cache-dir", "--help", "-h"};
      fail_unknown_flag("vxd rm", a, kRmFlags);
    }
  }
  if (query.empty()) vx::fail("vxd rm: specify a cached model name (see `vxd list`)");
  if (!axd::cli::remove_cached_bundle(query, cache_dir)) {
    vx::fail("vxd rm: no cached bundle matched '{}'", query);
  }
  std::printf("[RM] Removed cached bundle '%s'\n", query.c_str());
  return 0;
}

int cmd_probe() {
  vx::probe::Options opts;
  auto res = vx::probe::probe_host(opts);
#if defined(AXD_HAVE_CUDA)
  vx::probe::probe_gpus(res, opts);
#else
  vx::probe::probe_gpus_driver_fallback(res, opts);
#endif
  vx::probe::print(res);
  return 0;
}

int cmd_plan(int argc, char** argv) {
  std::string model_path;
  std::string preset = "muse-glimmer-30b";
  std::string card = "live";
  uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  uint32_t global_ffn_type = 0;
  uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  std::string mmproj_path;
  bool no_vision = false;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  axd::plan::PlanOptions popts;
  popts.drafter_vram_bytes = 1380ull * 1024 * 1024;  // Official 5L DFlash-2 FITQ_T3P5 + Q8_0 Selector (~1.35 GiB)
  bool auto_ctx = false;
  std::vector<float> tensor_split;
  bool tensor_split_auto = true;

  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: vxd plan [<model.gguf|dir>] [--model <path>] [--preset <slug>]\n"
          "                [--card live|v100-16g|v100-32g|t4-16g|all-volta|all-sm86|rtx3060-12g|rtx3090-24g]\n"
          "                [--ctx auto|32768] [--tp 1|2] [--tensor-split auto|75,25] [--max-slots 1..32]\n"
          "                [--kv-pool-tokens <N>] [--spec-m 16] [--drafter-mib 1380] [--no-drafter]\n"
          "                [--mmproj <vision.gguf>] [--no-vision] [--vram-margin-mb 832] [--kv-q8|--kv-q4|--kv-f16]\n");
      return 0;
    }
    if (a == "--model") model_path = std::string(next());
    else if (a == "--preset") preset = std::string(next());
    else if (a == "--card") card = std::string(next());
    else if (a == "--attn-type") attn_type = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_type = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_type = parse_type_name(next());
    else if (a == "--head-type") head_type = parse_type_name(next());
    else if (a == "--ctx") {
      popts.max_context = axd::cli::parse_ctx_flag(next(), "--ctx", auto_ctx);
    } else if (a == "--spec-m") {
      popts.spec_window_m = axd::cli::parse_int_flag(next(), "--spec-m", 1, 32);
    } else if (a == "--drafter-mib") {
      popts.drafter_vram_bytes = axd::cli::parse_u64_flag(next(), "--drafter-mib", 0, 1048576) * 1024ull * 1024ull;
    } else if (a == "--no-drafter") {
      popts.drafter_vram_bytes = 0;
    } else if (a == "--vram-margin-mb") {
      const int64_t mb = vx::cli::parse_strict_i64(next(), "--vram-margin-mb");
      if (mb < 0) vx::fail("vxd plan: --vram-margin-mb must be >= 0");
      popts.vram_margin_mb_override = mb;
    } else if (a == "--mmproj") {
      mmproj_path = std::string(next());
    } else if (a == "--no-vision") {
      no_vision = true;
      mmproj_path.clear();
    } else if (a == "--vision-mode") {
      vision_mode = axd::vision::parse_vision_offload_mode(next());
    } else if (a == "--vision-vram-layers") {
      vision_vram_layers = axd::cli::parse_int_flag(next(), "--vision-vram-layers", 0, 256);
    } else if (a == "--geglu-skip") popts.cpu_geglu_skip_ratio = static_cast<double>(axd::cli::parse_float_flag(next(), "--geglu-skip", 0.0f, 0.99f));
    else if (a == "--kv-q8") { popts.kv_fp8_or_q8 = true; popts.kv_q4_fwht = false; }
    else if (a == "--kv-q4") { popts.kv_q4_fwht = true; popts.kv_fp8_or_q8 = false; }
    else if (a == "--kv-f16") { popts.kv_fp8_or_q8 = false; popts.kv_q4_fwht = false; }
    else if (a == "--max-slots") {
      popts.max_slots = axd::cli::parse_int_flag(next(), "--max-slots", 1, 32);
    } else if (a == "--kv-pool-tokens") {
      popts.kv_pool_tokens = axd::cli::parse_int_flag(next(), "--kv-pool-tokens", 0, 4194304);
    } else if (a == "--tp") {
      popts.tp_world = axd::cli::parse_int_flag(next(), "--tp", 1, 4);
      if (popts.tp_world != 1 && popts.tp_world != 2 && popts.tp_world != 4) {
        vx::fail("vxd plan: --tp must be 1, 2, or 4");
      }
    } else if (a == "--tensor-split" || a == "--gpu-share") {
      tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    } else if (a == "--no-dma") popts.enable_pcie_dma_overlap = false;
    else if (a == "--no-cpu") popts.enable_cpu_avx2_overlap = false;
    else if (!a.empty() && a[0] != '-' && model_path.empty()) model_path = std::string(a);
    else {
      static const std::vector<std::string_view> kPlanFlags = {
          "--model", "--preset", "--card", "--attn-type", "--ffn-type", "--local-ffn-type",
          "--global-ffn-type", "--head-type", "--ctx", "--spec-m", "--drafter-mib", "--no-drafter",
          "--vram-margin-mb", "--mmproj", "--no-vision", "--vision-mode", "--vision-vram-layers",
          "--geglu-skip", "--kv-q8", "--kv-q4", "--kv-f16", "--max-slots", "--kv-pool-tokens",
          "--tp", "--tensor-split", "--gpu-share", "--no-dma", "--no-cpu", "--help"};
      fail_unknown_flag("vxd plan", a, kPlanFlags);
    }
  }
  (void)tensor_split_auto;
  axd::plan::validate_tensor_split_for_tp_world(popts.tp_world, tensor_split, "vxd plan");

  axd::model::DenseModelSpec mspec;
  if (!model_path.empty()) {
    const auto lp = vx::platform::utf8_path(model_path);
    std::error_code ec;
    if (std::filesystem::is_directory(lp, ec)) {
      const auto db = axd::cli::discover_model_bundle(lp, 0, "", /*auto_drafter=*/true, /*auto_vision=*/!no_vision);
      model_path = vx::platform::path_to_utf8(db.main_path);
      if (mmproj_path.empty() && !no_vision && !db.mmproj_path.empty()) {
        mmproj_path = vx::platform::path_to_utf8(db.mmproj_path);
      }
    }
    auto mf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(model_path));
    mspec = axd::model::bind_dense_gguf(mf).spec;
  } else {
    mspec = axd::model::make_preset_spec(preset, attn_type, ffn_type, head_type, global_ffn_type);
  }
  if (!mmproj_path.empty()) {
    const auto mm_budget = estimate_mmproj_vram_budget(mmproj_path, vision_mode, vision_vram_layers);
    popts.mmproj_vram_bytes = mm_budget.mandatory_vram_bytes;
    popts.mmproj_optional_vram_bytes = mm_budget.optional_vram_bytes;
    popts.mmproj_offload_activation_bytes = mm_budget.offload_activation_bytes;
    popts.mmproj_post_engine_reserve_bytes = mm_budget.post_engine_reserve;
  }

  std::vector<axd::plan::HardwareEnvelope> cards;
  if (card == "live") {
    vx::probe::Options o;
    auto pr = vx::probe::probe_host(o);
#if defined(AXD_HAVE_CUDA)
    vx::probe::probe_gpus(pr, o);
#else
    vx::probe::probe_gpus_driver_fallback(pr, o);
#endif
    if (!pr.gpus.empty()) cards.push_back(axd::plan::envelope_from_probe(pr, 0));
    else cards.push_back(axd::plan::make_preset_card("v100-16g"));
  } else if (card == "all-volta") {
    for (std::string_view slug : {"t4-16g", "v100-16g", "v100-32g"}) {
      cards.push_back(axd::plan::make_preset_card(slug));
    }
  } else if (card == "all-sm86") {
    for (std::string_view slug : {"rtx3070-8g", "rtx3080-10g", "rtx3060-12g", "rtx3090-24g"}) {
      cards.push_back(axd::plan::make_preset_card(slug));
    }
  } else {
    cards.push_back(axd::plan::make_preset_card(card));
  }

  const bool multi_card = (cards.size() > 1);
  int feasible_cards = 0;
  for (const auto& hw : cards) {
    axd::plan::PlanOptions card_popts = popts;
    const int kv_fmt_plan = card_popts.kv_q4_fwht ? 2 : (card_popts.kv_fp8_or_q8 ? 1 : 0);
    const uint64_t df_v_plan =
        (card_popts.spec_window_m > 1 || card_popts.drafter_loaded) ? card_popts.drafter_vram_bytes : 0ull;
    const uint64_t g0_ex_plan = axd::plan::compute_tp2_rank0_extra_vram_bytes(
        df_v_plan, card_popts.mmproj_vram_bytes, card_popts.mmproj_post_engine_reserve_bytes, card_popts.lora_vram_bytes);
    const uint64_t g1_ex_plan = axd::plan::compute_tp2_rank1_extra_vram_bytes(
        df_v_plan, /*dflash_sharded_tp2=*/false, card_popts.lora_vram_bytes);
    auto tp2_plan_share = [&](int cand_ctx) -> double {
      if (card_popts.tp_world != 2) return 0.5;
      const auto dec = axd::plan::resolve_tp2_asymmetric_split(
          mspec, cand_ctx, kv_fmt_plan, card_popts.max_slots,
          hw.vram_free_bytes, hw.gddr_bw_gbs, hw.vram_free_bytes, hw.gddr_bw_gbs,
          tensor_split, g0_ex_plan, g1_ex_plan, card_popts.kv_pool_tokens,
          card_popts.tp_keep_full_head_on_rank0);
      return static_cast<double>(dec.ratio0);
    };
    auto tp2_plan_fits = [&](int cand_ctx) -> bool {
      if (card_popts.tp_world != 2) return true;
      const auto dec = axd::plan::resolve_tp2_asymmetric_split(
          mspec, cand_ctx, kv_fmt_plan, card_popts.max_slots,
          hw.vram_free_bytes, hw.gddr_bw_gbs, hw.vram_free_bytes, hw.gddr_bw_gbs,
          tensor_split, g0_ex_plan, g1_ex_plan, card_popts.kv_pool_tokens,
          card_popts.tp_keep_full_head_on_rank0);
      if (!dec.fits_both_gpus) return false;
      axd::plan::PlanOptions po = card_popts;
      po.max_context = cand_ctx;
      const bool is_asym = (std::abs(dec.ratio0 - 0.5f) > 0.01f);
      try {
        const auto plans = axd::plan::build_tp2_rank_split_plans(
            mspec, hw, hw, po, static_cast<double>(dec.ratio0), is_asym, /*dflash_sharded_tp2=*/false);
        return plans.rank0.attn_layers_in_vram == mspec.n_layer && plans.rank0.head_in_vram &&
               plans.rank0.drafter_vram_bytes >= df_v_plan && plans.rank0.ffn_vram_ratio >= 0.999 &&
               plans.rank1.attn_layers_in_vram == mspec.n_layer && plans.rank1.head_in_vram &&
               plans.rank1.ffn_vram_ratio >= 0.999;
      } catch (const std::exception&) {
        return false;
      }
    };
    auto build_card_plan = [&]() -> axd::plan::SplitPlan {
      if (card_popts.tp_world == 2) {
        const auto dec = axd::plan::resolve_tp2_asymmetric_split(
            mspec, card_popts.max_context, kv_fmt_plan, card_popts.max_slots,
            hw.vram_free_bytes, hw.gddr_bw_gbs, hw.vram_free_bytes, hw.gddr_bw_gbs,
            tensor_split, g0_ex_plan, g1_ex_plan, card_popts.kv_pool_tokens,
            card_popts.tp_keep_full_head_on_rank0);
        if (!dec.fits_both_gpus) {
          const double g = 1073741824.0;
          vx::fail("vxd plan: TP=2 split ({:.0f}:{:.0f}) at ctx={}, slots={} exceeds per-GPU VRAM "
                   "(GPU0 est {:.2f} GiB, GPU1 est {:.2f} GiB vs free {:.2f} GiB/GPU)",
                   dec.ratio0 * 100.0f, (1.0f - dec.ratio0) * 100.0f,
                   card_popts.max_context, card_popts.max_slots,
                   dec.est_gpu0_bytes / g, dec.est_gpu1_bytes / g, hw.vram_free_bytes / g);
        }
        const bool is_asym = (std::abs(dec.ratio0 - 0.5f) > 0.01f);
        const auto plans = axd::plan::build_tp2_rank_split_plans(
            mspec, hw, hw, card_popts, static_cast<double>(dec.ratio0), is_asym, /*dflash_sharded_tp2=*/false);
        return plans.rank0;
      }
      return axd::plan::build_split_plan(mspec, hw, card_popts);
    };
    if (!multi_card) {
      if (auto_ctx) {
        card_popts.max_context = axd::plan::recommend_auto_context_length(
            mspec, hw, card_popts, {}, 131072, tp2_plan_fits, 0, tp2_plan_share);
      }
      const auto sp = build_card_plan();
      const std::string txt = axd::plan::format_split_plan(mspec, sp);
      std::fwrite(txt.data(), 1, txt.size(), stdout);
      ++feasible_cards;
    } else {
      try {
        if (auto_ctx) {
          card_popts.max_context = axd::plan::recommend_auto_context_length(
              mspec, hw, card_popts, {}, 131072, tp2_plan_fits, 0, tp2_plan_share);
        }
        const auto sp = build_card_plan();
        const std::string txt = axd::plan::format_split_plan(mspec, sp);
        std::fwrite(txt.data(), 1, txt.size(), stdout);
        ++feasible_cards;
      } catch (const std::exception& e) {
        std::printf(
            "================================================================================\n"
            " Target GPU     : %dx %s [TP=%d] -> INFEASIBLE\n"
            " Reason         : %s\n"
            "================================================================================\n",
            card_popts.tp_world, hw.gpu_name.c_str(), card_popts.tp_world, e.what());
      }
    }
  }
  return (multi_card && feasible_cards == 0) ? 1 : 0;
}

#if defined(AXD_HAVE_CUDA)

// Builds a fast-initialized RawDenseWeights matching `mspec` (sharing read-only seed FITQ buffers on `RawDenseWeights`
// while `HybridDenseEngine` uploads/copies 60 independent physical layers into VRAM, PCIe Pinned, and Dual-NUMA RAM!).
struct SeedArena {
  std::vector<std::vector<uint8_t>> pools;
};

axd::ref::RawDenseWeights build_fast_physical_footprint_weights(const axd::model::DenseModelSpec& mspec,
                                                                int device,
                                                                SeedArena& arena) {
  axd::ref::RawDenseWeights rw;
  rw.spec = mspec;

  // Encode 4096 realistic FITQ blocks per needed type on GPU in < 20 ms, then tile into seed matrices.
  auto make_seed_matrix = [&](uint32_t tp, int nrows, int ncols) -> axd::ref::RawTensor {
    const size_t rb = vx::quant::row_bytes(tp, ncols);
    const size_t total_b = static_cast<size_t>(nrows) * rb;
    arena.pools.emplace_back(total_b);
    uint8_t* dst = arena.pools.back().data();

    const int seed_blks = 1024;
    std::mt19937 rng(42 + static_cast<uint32_t>(nrows ^ ncols ^ tp));
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> seed_f32(static_cast<size_t>(seed_blks) * 128);
    for (float& x : seed_f32) x = nd(rng);

    const size_t blk_b = vx::quant::row_bytes(tp, 128);
    std::vector<uint8_t> seed_q(static_cast<size_t>(seed_blks) * blk_b);
    if (vx::quant::fitq::is_fitq(static_cast<int>(tp))) {
      double sqnr = 0.0;
      (void)fitq128_encode_f32(device, static_cast<int>(tp), seed_f32.data(), seed_blks, seed_q.data(), &sqnr);
    } else if (vx::quant::vtq::is_vtq(static_cast<int>(tp))) {
      double sqnr = 0.0;
      (void)vtq128_encode_f32(device, static_cast<int>(tp), seed_f32.data(), seed_blks, seed_q.data(), &sqnr);
    } else {
      std::memset(seed_q.data(), 0, seed_q.size());
    }

    size_t copied = 0;
    while (copied < total_b) {
      const size_t chunk = std::min(seed_q.size(), total_b - copied);
      std::memcpy(dst + copied, seed_q.data(), chunk);
      copied += chunk;
    }

    axd::ref::RawTensor rt;
    rt.type = tp;
    rt.nrows = nrows;
    rt.ncols = ncols;
    rt.data = dst;
    return rt;
  };

  rw.token_embd = make_seed_matrix(mspec.embd_type, mspec.n_vocab, mspec.n_embd);
  rw.output_head = mspec.tied_lm_head ? rw.token_embd : make_seed_matrix(mspec.head_type, mspec.n_vocab, mspec.n_embd);
  rw.output_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);

  // Reuse seed tensors across identical-shape layers during `HybridDenseEngine` construction (`HybridDenseEngine`
  // allocates 60 completely separate physical GPU VRAM, PCIe DMA, and Dual-NUMA DDR4 buffers!).
  axd::ref::RawTensor loc_wq, loc_wk, loc_wv, loc_wg, loc_wo, loc_fg, loc_fu, loc_fd;
  axd::ref::RawTensor glb_wq, glb_wk, glb_wv, glb_wg, glb_wo, glb_fg, glb_fu, glb_fd;
  bool has_loc = false, has_glb = false;

  rw.layers.resize(mspec.n_layer);
  for (int l = 0; l < mspec.n_layer; ++l) {
    const auto& ls = mspec.layers[l];
    auto& lw = rw.layers[l];
    lw.attn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    lw.ffn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_post_attn_norm) lw.post_attn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_post_ffn_norm) lw.post_ffn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_qk_norm) {
      lw.q_norm.assign(static_cast<size_t>(ls.head_dim), ls.qk_scale_factor);
      lw.k_norm.assign(static_cast<size_t>(ls.head_dim), 0.25f);
    }
    lw.has_layer_scalar = ls.has_layer_scalar;
    lw.layer_scalar = 0.95f;

    if (ls.is_sliding) {
      if (!has_loc) {
        loc_wq = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        loc_wk = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (!ls.k_eq_v) loc_wv = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (ls.has_attn_gate) loc_wg = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        loc_wo = make_seed_matrix(ls.layer_attn_type, mspec.n_embd, ls.q_dim());
        loc_fg = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        loc_fu = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        loc_fd = make_seed_matrix(ls.layer_ffn_type, mspec.n_embd, ls.n_ff);
        has_loc = true;
      }
      lw.wq = loc_wq; lw.wk = loc_wk; lw.wv = loc_wv; lw.wgate = loc_wg; lw.wo = loc_wo;
      lw.ffn_gate = loc_fg; lw.ffn_up = loc_fu; lw.ffn_down = loc_fd;
    } else {
      if (!has_glb) {
        glb_wq = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        glb_wk = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (!ls.k_eq_v) glb_wv = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (ls.has_attn_gate) glb_wg = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        glb_wo = make_seed_matrix(ls.layer_attn_type, mspec.n_embd, ls.q_dim());
        glb_fg = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        glb_fu = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        glb_fd = make_seed_matrix(ls.layer_ffn_type, mspec.n_embd, ls.n_ff);
        has_glb = true;
      }
      lw.wq = glb_wq; lw.wk = glb_wk; lw.wv = glb_wv; lw.wgate = glb_wg; lw.wo = glb_wo;
      lw.ffn_gate = glb_fg; lw.ffn_up = glb_fu; lw.ffn_down = glb_fd;
    }
  }
  return rw;
}

int cmd_speedbench(int argc, char** argv) {
  std::string preset = "gemma4-31b";
  uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  uint32_t global_ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  double geglu_skip = 0.60;
  int ctx = 4096;
  int steps = 12;
  int device = 0;
  int threads = 0;
  int64_t vram_margin_mb = -1;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--preset") preset = std::string(next());
    else if (a == "--attn-type") attn_type = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_type = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_type = parse_type_name(next());
    else if (a == "--head-type") head_type = parse_type_name(next());
    else if (a == "--geglu-skip") geglu_skip = vx::cli::parse_strict_double(next(), "--geglu-skip");
    else if (a == "--ctx") {
      ctx = vx::cli::parse_strict_int(next(), "--ctx");
      if (ctx < 1) vx::fail("vxd speedbench: --ctx must be >= 1");
    } else if (a == "--steps") {
      steps = vx::cli::parse_strict_int(next(), "--steps");
      if (steps < 1) vx::fail("vxd speedbench: --steps must be >= 1");
    } else if (a == "--device") {
      device = vx::cli::parse_strict_int(next(), "--device");
      if (device < 0) vx::fail("vxd speedbench: --device must be >= 0");
    } else if (a == "--threads") {
      threads = vx::cli::parse_strict_int(next(), "--threads");
      if (threads < 0) vx::fail("vxd speedbench: --threads must be >= 0");
    } else if (a == "--vram-margin-mb") {
      vram_margin_mb = vx::cli::parse_strict_i64(next(), "--vram-margin-mb");
      if (vram_margin_mb < 0) vx::fail("vxd speedbench: --vram-margin-mb must be >= 0");
    } else vx::fail("vxd speedbench: unknown argument '{}'", a);
  }

  vx::probe::Options po;
  po.devices = {device};
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);

  const auto mspec = axd::model::make_preset_spec(preset, attn_type, ffn_type, head_type, global_ffn_type);
  SeedArena arena;
  const auto rw = build_fast_physical_footprint_weights(mspec, device, arena);

  struct ModeResult {
    std::string label;
    double ar_ms = 0.0;
    double ar_tok_s = 0.0;
    double tree16_ms = 0.0;
    double spec_prose_tok_s = 0.0;
    double spec_code_tok_s = 0.0;
    double prefill_tok_s = 0.0;
  };
  std::vector<ModeResult> results;

  for (double skip_r : {0.0, geglu_skip}) {
    if (skip_r > 0.0 && results.size() == 1 && mspec.act != axd::model::ActKind::GeGLU) continue;

    axd::plan::PlanOptions popts;
    popts.max_context = ctx;
    popts.spec_window_m = 16;
    popts.kv_fp8_or_q8 = true;
    popts.drafter_vram_bytes = 0;
    popts.vram_margin_mb_override = vram_margin_mb;
    popts.cpu_geglu_skip_ratio = skip_r;

    const auto sp = axd::plan::build_split_plan(mspec, hw, popts);
    const std::string plan_txt = axd::plan::format_split_plan(mspec, sp);
    std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

    axd::engine::EngineConfig ecfg;
    ecfg.device = device;
    ecfg.max_context = ctx;
    ecfg.cpu_threads = threads;
    ecfg.fast_bench_init = true;
    const auto ti0 = std::chrono::steady_clock::now();
    axd::engine::HybridDenseEngine eng(rw, sp, ecfg);
    const auto ti1 = std::chrono::steady_clock::now();
    std::printf(" [bench] Engine allocated & uploaded in %.1f ms (skip=%.2f, pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
                std::chrono::duration<double, std::milli>(ti1 - ti0).count(), skip_r,
                eng.stats().pf_pinned_layers, mspec.n_layer,
                eng.stats().unpacked_i8_layers, mspec.n_layer);

    // 1) Pure Prefill (512 tokens, 1 warmup + Best-of-3)
    std::vector<int32_t> pf_toks(512, 17);
    (void)eng.prefill(pf_toks, nullptr);
    double best_pf_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      eng.reset_kv();
      const auto t0 = std::chrono::steady_clock::now();
      (void)eng.prefill(pf_toks, nullptr);
      const auto t1 = std::chrono::steady_clock::now();
      best_pf_ms = std::min(best_pf_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::printf(" [bench] Prefill 512 best=%.1f ms (%.1f tok/s)\n", best_pf_ms, 512000.0 / best_pf_ms);

    // 2) Pure M=1 AR Decode (3 warmup steps + Best-of-3 x `steps` tokens!)
    eng.reset_kv();
    std::vector<int32_t> seed_pf(32, 7);
    int32_t tok = eng.prefill(seed_pf, nullptr);
    for (int w = 0; w < 3; ++w) tok = eng.decode_one((tok + w) % 1024 + 1, nullptr);

    double best_ar_step_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) {
        tok = eng.decode_one((tok + s) % 1024 + 1, nullptr);
      }
      const auto t1 = std::chrono::steady_clock::now();
      best_ar_step_ms = std::min(best_ar_step_ms,
                                 std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    }
    std::printf(" [bench] AR M=1 best=%.2f ms/tok (%.2f tok/s) [x_wait=%.1f ms, cpu_pool=%.1f ms]\n",
                best_ar_step_ms, 1000.0 / best_ar_step_ms,
                eng.stats().last_step_xwait_ms, eng.stats().last_step_cpu_ms);

    // 3) Speculative Tree Window Verification (`M = 16` nodes, 2 warmup + Best-of-3 x `steps` rounds!)
    axd::engine::TreeWindow tree16;
    tree16.tokens.resize(16);
    tree16.parent.resize(16);
    for (int m = 0; m < 16; ++m) {
      tree16.tokens[static_cast<size_t>(m)] = 10 + m;
      tree16.parent[static_cast<size_t>(m)] = (m == 0) ? -1 : (m - 1);
    }
    int32_t argmax16[16];
    const int32_t commit1[1] = {0};
    for (int w = 0; w < 2; ++w) {
      eng.evaluate_tree(tree16, argmax16, nullptr);
      eng.commit_tree_path(commit1);
    }
    double best_tree16_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) {
        eng.evaluate_tree(tree16, argmax16, nullptr);
        eng.commit_tree_path(commit1);
      }
      const auto t1 = std::chrono::steady_clock::now();
      best_tree16_ms = std::min(best_tree16_ms,
                                std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    }
    std::printf(" [bench] SpecTree M=16 best=%.2f ms/round [x_wait=%.1f ms, cpu_pool=%.1f ms]\n",
                best_tree16_ms, eng.stats().last_step_xwait_ms, eng.stats().last_step_cpu_ms);

    ModeResult mr;
    mr.label = (skip_r > 0.0) ? ("v0.2 GeGLU-MoE Sparse (skip=" + std::to_string(static_cast<int>(skip_r * 100)) + "%)")
                              : "v0.2 Dual-NUMA INT8-AVX2 Lossless (skip=0%)";
    mr.ar_ms = best_ar_step_ms;
    mr.ar_tok_s = 1000.0 / best_ar_step_ms;
    mr.tree16_ms = best_tree16_ms;
    mr.spec_prose_tok_s = 4.5 * 1000.0 / best_tree16_ms;
    mr.spec_code_tok_s = 8.5 * 1000.0 / best_tree16_ms;
    mr.prefill_tok_s = 512.0 * 1000.0 / best_pf_ms;
    results.push_back(mr);
    if (geglu_skip <= 0.0) break;
  }

  std::printf("\n================================================================================\n");
  std::printf(" LIVE HARDWARE SPEEDBENCH SUMMARY (%s, %.2fB params, %d layers)\n",
              mspec.name.c_str(), mspec.total_params() / 1e9, mspec.n_layer);
  std::printf(" GPU: %s | Active NUMA Cores: %d\n", hw.gpu_name.c_str(), hw.cpu_workers);
  std::printf("================================================================================\n");
  for (const auto& r : results) {
    std::printf(" [%s]\n", r.label.c_str());
    std::printf("   * Pure AR Decode (M=1)      : %6.2f tok/s  (%6.2f ms/tok)\n", r.ar_tok_s, r.ar_ms);
    std::printf("   * SpecTree Verify (M=16)    : %6.2f ms/round -> Prose(E[tau]=4.5): %6.1f tok/s | Code(E[tau]=8.5): %6.1f tok/s\n",
                r.tree16_ms, r.spec_prose_tok_s, r.spec_code_tok_s);
    std::printf("   * Chunked Prefill (chunk256): %6.1f tok/s\n", r.prefill_tok_s);
  }
  std::printf("================================================================================\n");
  return 0;
}

void write_u32(std::ofstream& out, uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& out, uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); }
void write_str(std::ofstream& out, std::string_view s) {
  write_u64(out, s.size());
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
}
void write_gguf_val(std::ofstream& out, const vx::gguf::Value& v) {
  using VT = vx::gguf::ValueType;
  write_u32(out, static_cast<uint32_t>(v.type));
  switch (v.type) {
    case VT::U8:  { uint8_t x = static_cast<uint8_t>(v.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::I8:  { int8_t x = static_cast<int8_t>(v.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::U16: { uint16_t x = static_cast<uint16_t>(v.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
    case VT::I16: { int16_t x = static_cast<int16_t>(v.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
    case VT::U32: { uint32_t x = static_cast<uint32_t>(v.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::I32: { int32_t x = static_cast<int32_t>(v.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::U64: { uint64_t x = static_cast<uint64_t>(v.i); out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::I64: { int64_t x = v.i; out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::BOOL:{ uint8_t x = v.i ? 1 : 0; out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::F32: { float x = static_cast<float>(v.f); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::F64: { double x = v.f; out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::STRING: write_str(out, v.s); break;
    case VT::ARRAY: {
      write_u32(out, static_cast<uint32_t>(v.elem));
      write_u64(out, v.count);
      for (uint64_t idx = 0; idx < v.count; ++idx) {
        vx::gguf::Value ev;
        ev.type = v.elem;
        if (v.elem == VT::STRING) ev.s = v.strings[idx];
        else if (v.elem == VT::F32 || v.elem == VT::F64) ev.f = v.floats[idx];
        else ev.i = v.ints[idx];
        switch (ev.type) {
          case VT::U8:  { uint8_t x = static_cast<uint8_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::I8:  { int8_t x = static_cast<int8_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::U16: { uint16_t x = static_cast<uint16_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
          case VT::I16: { int16_t x = static_cast<int16_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
          case VT::U32: { uint32_t x = static_cast<uint32_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::I32: { int32_t x = static_cast<int32_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::U64: { uint64_t x = static_cast<uint64_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::I64: { int64_t x = ev.i; out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::BOOL:{ uint8_t x = ev.i ? 1 : 0; out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::F32: { float x = static_cast<float>(ev.f); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::F64: { double x = ev.f; out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::STRING: write_str(out, ev.s); break;
          default: vx::fail("Unsupported nested GGUF array element");
        }
      }
      break;
    }
  }
}

int cmd_quantize(int argc, char** argv) {
  if (argc < 4) vx::fail("Usage: vxd quantize <input.gguf> <output_fitq.gguf> [--attn-type FITQ_T4] [--ffn-type FITQ_T3] [--global-ffn-type FITQ_T4]");
  const std::string in_path = argv[2];
  const std::string out_path = argv[3];
  uint32_t attn_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  uint32_t global_ffn_t = 0;
  uint32_t head_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  int dev = 0;

  for (int i = 4; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--attn-type") attn_t = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_t = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_t = parse_type_name(next());
    else if (a == "--head-type") head_t = parse_type_name(next());
    else if (a == "--device") {
      dev = vx::cli::parse_strict_int(next(), "--device");
      if (dev < 0) vx::fail("vxd quantize: --device must be >= 0");
    } else vx::fail("vxd quantize: unknown argument '{}'", a);
  }
  if (global_ffn_t == 0) global_ffn_t = attn_t;

  auto mf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(in_path));
  const auto all_tensors = mf.tensors();
  if (mf.shards().empty()) vx::fail("vxd quantize: empty input GGUF");
  const uint64_t align = mf.shards()[0].alignment;

  auto is_global_layer = [&](int l) -> bool {
    if (l < 0) return false;
    return mf.tensor("blk." + std::to_string(l) + ".attn_v.weight") == nullptr;
  };
  auto parse_blk_idx = [](const std::string& name) -> int {
    if (!name.starts_with("blk.")) return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return -1;
    return std::stoi(name.substr(4, dot - 4));
  };

  auto classify_target_type = [&](const vx::gguf::TensorInfo& t) -> uint32_t {
    if (t.shape.size() != 2 || (t.shape[0] % 128) != 0) return t.type;
    if (!vx::quant::can_dequant_type(t.type)) return t.type;
    if (t.name.find(".ffn_gate.weight") != std::string::npos ||
        t.name.find(".ffn_up.weight") != std::string::npos ||
        t.name.find(".ffn_down.weight") != std::string::npos) {
      const int l = parse_blk_idx(t.name);
      return is_global_layer(l) ? global_ffn_t : ffn_t;
    }
    if (t.name.find(".attn_q.weight") != std::string::npos ||
        t.name.find(".attn_k.weight") != std::string::npos ||
        t.name.find(".attn_v.weight") != std::string::npos ||
        t.name.find(".attn_gate.weight") != std::string::npos ||
        t.name.find(".attn_q_gate.weight") != std::string::npos ||
        t.name.find(".attn_output.weight") != std::string::npos) {
      return attn_t;
    }
    if (t.name == "token_embd.weight" || t.name == "output.weight") {
      return head_t;
    }
    return t.type;
  };

  struct OutTensorPlan {
    const vx::gguf::TensorInfo* src;
    uint32_t dst_type;
    uint64_t dst_bytes;
    uint64_t dst_offset;
  };
  std::vector<OutTensorPlan> plans;
  plans.reserve(all_tensors.size());
  uint64_t cur_off = 0;
  auto align_up = [&](uint64_t v) { return (v + align - 1) & ~(align - 1); };

  for (const auto* ti : all_tensors) {
    const uint32_t dt = classify_target_type(*ti);
    const uint64_t db = (dt == ti->type) ? ti->nbytes : vx::ggml_tensor_bytes(dt, ti->n_elems).value();
    cur_off = align_up(cur_off);
    plans.push_back(OutTensorPlan{ti, dt, db, cur_off});
    cur_off += db;
  }

  std::vector<std::pair<std::string, vx::gguf::Value>> kvs;
  for (const auto& sh : mf.shards()) {
    for (const auto& [k, v] : sh.kv) {
      if (k.starts_with("split.")) continue;
      bool exists = false;
      for (const auto& [ek, _] : kvs) if (ek == k) { exists = true; break; }
      if (!exists) kvs.emplace_back(k, v);
    }
  }

  std::ofstream out(vx::platform::utf8_path(out_path), std::ios::binary);
  if (!out) vx::fail("vxd quantize: cannot open '{}' for writing", out_path);

  out.write("GGUF", 4);
  write_u32(out, 3);
  write_u64(out, plans.size());
  write_u64(out, kvs.size());
  for (const auto& [k, v] : kvs) {
    write_str(out, k);
    write_gguf_val(out, v);
  }
  for (const auto& p : plans) {
    write_str(out, p.src->name);
    write_u32(out, static_cast<uint32_t>(p.src->shape.size()));
    for (uint64_t d : p.src->shape) write_u64(out, d);
    write_u32(out, p.dst_type);
    write_u64(out, p.dst_offset);
  }

  const uint64_t hdr_end = static_cast<uint64_t>(out.tellp());
  const uint64_t data_start = align_up(hdr_end);
  if (data_start > hdr_end) {
    std::vector<char> zeros(static_cast<size_t>(data_start - hdr_end), 0);
    out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  }

  uint64_t written_off = 0;
  for (size_t idx = 0; idx < plans.size(); ++idx) {
    const auto& p = plans[idx];
    if (p.dst_offset > written_off) {
      std::vector<char> pad(static_cast<size_t>(p.dst_offset - written_off), 0);
      out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
      written_off = p.dst_offset;
    }

    const uint8_t* src_ptr = mf.tensor_data(*p.src);
    if (p.dst_type == p.src->type) {
      out.write(reinterpret_cast<const char*>(src_ptr), static_cast<std::streamsize>(p.dst_bytes));
    } else {
      const int ncols = static_cast<int>(p.src->shape[0]);
      const int nrows = static_cast<int>(p.src->shape[1]);
      const size_t src_rb = vx::quant::row_bytes(p.src->type, ncols);
      const size_t dst_rb = vx::quant::row_bytes(p.dst_type, ncols);
      const int row_chunk = std::max(1, std::min(nrows, 2048));
      std::vector<float> f32_buf;
      std::vector<uint8_t> out_buf;
      double last_sqnr = 0.0;
      for (int r0 = 0; r0 < nrows; r0 += row_chunk) {
        const int rn = std::min(row_chunk, nrows - r0);
        const int64_t n_blks = (static_cast<int64_t>(rn) * ncols) / 128;
        out_buf.resize(static_cast<size_t>(rn) * dst_rb);
        int rc = 0;
        const bool dst_is_vtq = vx::quant::vtq::is_vtq(static_cast<int>(p.dst_type));
        if (p.src->type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
          rc = dst_is_vtq
                   ? vtq128_encode_q8_0(dev, static_cast<int>(p.dst_type),
                                        src_ptr + static_cast<size_t>(r0) * src_rb,
                                        n_blks, out_buf.data(), &last_sqnr)
                   : fitq128_encode_q8_0(dev, static_cast<int>(p.dst_type),
                                         src_ptr + static_cast<size_t>(r0) * src_rb,
                                         n_blks, out_buf.data(), &last_sqnr);
        } else if (dst_is_vtq && p.src->type == static_cast<uint32_t>(vx::GgmlType::BF16)) {
          rc = vtq128_encode_bf16(dev, static_cast<int>(p.dst_type),
                                  reinterpret_cast<const uint16_t*>(src_ptr + static_cast<size_t>(r0) * src_rb),
                                  n_blks, out_buf.data(), &last_sqnr);
        } else if (dst_is_vtq && p.src->type == static_cast<uint32_t>(vx::GgmlType::F16)) {
          rc = vtq128_encode_f16(dev, static_cast<int>(p.dst_type),
                                 reinterpret_cast<const uint16_t*>(src_ptr + static_cast<size_t>(r0) * src_rb),
                                 n_blks, out_buf.data(), &last_sqnr);
        } else {
          f32_buf.resize(static_cast<size_t>(rn) * ncols);
          for (int r = 0; r < rn; ++r) {
            vx::quant::dequant_row(p.src->type, src_ptr + static_cast<size_t>(r0 + r) * src_rb,
                                   ncols, f32_buf.data() + static_cast<size_t>(r) * ncols);
          }
          rc = dst_is_vtq
                   ? vtq128_encode_f32(dev, static_cast<int>(p.dst_type),
                                       f32_buf.data(), n_blks, out_buf.data(), &last_sqnr)
                   : fitq128_encode_f32(dev, static_cast<int>(p.dst_type),
                                        f32_buf.data(), n_blks, out_buf.data(), &last_sqnr);
        }
        if (rc != 0) vx::fail("trellis128_encode failed on '{}' with rc={}", p.src->name, rc);
        out.write(reinterpret_cast<const char*>(out_buf.data()), static_cast<std::streamsize>(out_buf.size()));
      }
      std::printf(" [%4zu/%4zu] %-36s %s -> %-9s (%6.2f MiB, SQNR=%5.2f dB)\n",
                  idx + 1, plans.size(), p.src->name.c_str(),
                  std::string(vx::ggml_type_name(p.src->type)).c_str(),
                  std::string(vx::ggml_type_name(p.dst_type)).c_str(),
                  p.dst_bytes / 1048576.0, last_sqnr);
    }
    written_off += p.dst_bytes;
  }
  out.close();
  std::printf("Saved FITQ-128 GGUF to '%s' (%.2f GiB)\n", out_path.c_str(), (data_start + written_off) / 1073741824.0);
  return 0;
}

int query_gpu_temp_c(const std::string& pci_bus_id, int device) {
  std::string id;
  for (char ch : pci_bus_id) {
    if ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F') || ch == ':' || ch == '.') {
      id.push_back(ch);
    }
  }
#if defined(_WIN32)
  {
    using FnInit = int (*)();
    using FnShutdown = int (*)();
    using FnByPci = int (*)(const char*, void**);
    using FnByIdx = int (*)(unsigned int, void**);
    using FnTemp = int (*)(void*, unsigned int, unsigned int*);
    HMODULE h = LoadLibraryA("nvml.dll");
    if (!h) h = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
    if (h) {
      struct Guard {
        HMODULE mod = nullptr;
        FnShutdown shut = nullptr;
        bool inited = false;
        ~Guard() {
          if (inited && shut) shut();
          if (mod) FreeLibrary(mod);
        }
      } g{h, reinterpret_cast<FnShutdown>(GetProcAddress(h, "nvmlShutdown")), false};
      auto fn_init = reinterpret_cast<FnInit>(GetProcAddress(h, "nvmlInit_v2"));
      auto fn_pci = reinterpret_cast<FnByPci>(GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2"));
      auto fn_idx = reinterpret_cast<FnByIdx>(GetProcAddress(h, "nvmlDeviceGetHandleByIndex_v2"));
      auto fn_tmp = reinterpret_cast<FnTemp>(GetProcAddress(h, "nvmlDeviceGetTemperature"));
      if (fn_init && fn_tmp && fn_init() == 0) {
        g.inited = true;
        void* dev = nullptr;
        int rc = -1;
        if (!id.empty() && fn_pci) rc = fn_pci(id.c_str(), &dev);
        else if (id.empty() && fn_idx) rc = fn_idx(static_cast<unsigned int>(std::max(0, device)), &dev);
        unsigned int t = 0;
        if (rc == 0 && dev && fn_tmp(dev, 0u /*NVML_TEMPERATURE_GPU*/, &t) == 0 && t > 0 && t < 150) {
          return static_cast<int>(t);
        }
      }
    }
  }
#endif
  if (id.empty()) id = std::to_string(std::max(0, device));
#if defined(_WIN32)
  std::string cmd = "nvidia-smi -i " + id + " --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>nul";
  FILE* fp = _popen(cmd.c_str(), "r");
#else
  std::string cmd = "nvidia-smi -i " + id + " --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null";
  FILE* fp = popen(cmd.c_str(), "r");
#endif
  if (!fp) return -1;
  char buf[64] = {};
  int temp = -1;
  if (std::fgets(buf, sizeof(buf), fp)) {
    char* endp = nullptr;
    long v = std::strtol(buf, &endp, 10);
    if (endp != buf && v > 0 && v < 150) temp = static_cast<int>(v);
  }
#if defined(_WIN32)
  _pclose(fp);
#else
  pclose(fp);
#endif
  return temp;
}

void cooldown_gpu(const std::string& pci_bus_id, int device, int target_temp_c, int min_sec, const char* tag) {
  if (target_temp_c <= 0 && min_sec <= 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  if (min_sec > 0) {
    std::this_thread::sleep_for(std::chrono::seconds(min_sec));
  }
  int temp = (target_temp_c > 0) ? query_gpu_temp_c(pci_bus_id, device) : -1;
  constexpr int kMaxWaitSec = 90;
  while (target_temp_c > 0 && temp > target_temp_c) {
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (elapsed >= kMaxWaitSec) break;
    std::this_thread::sleep_for(std::chrono::seconds(1));
    temp = query_gpu_temp_c(pci_bus_id, device);
  }
  const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[COOLDOWN] %s (dev=%d pci=%s): temp=%dC (target<=%dC, waited=%.1fs)\n",
              tag, device, pci_bus_id.empty() ? "idx" : pci_bus_id.c_str(), temp, target_temp_c, waited);
}

void cooldown_gpus(const std::vector<std::string>& pci_bus_ids,
                   const std::vector<int>& devices,
                   int target_temp_c, int min_sec, const char* tag) {
  if (target_temp_c <= 0 && min_sec <= 0) return;
  if (devices.size() <= 1) {
    const std::string pci = pci_bus_ids.empty() ? std::string() : pci_bus_ids[0];
    const int dev = devices.empty() ? 0 : devices[0];
    cooldown_gpu(pci, dev, target_temp_c, min_sec, tag);
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (min_sec > 0) {
    std::this_thread::sleep_for(std::chrono::seconds(min_sec));
  }
  auto max_temp = [&]() -> int {
    int mx = -1;
    for (size_t i = 0; i < devices.size(); ++i) {
      const std::string pci = (i < pci_bus_ids.size()) ? pci_bus_ids[i] : std::string();
      mx = std::max(mx, query_gpu_temp_c(pci, devices[i]));
    }
    return mx;
  };
  int temp = (target_temp_c > 0) ? max_temp() : -1;
  constexpr int kMaxWaitSec = 90;
  while (target_temp_c > 0 && temp > target_temp_c) {
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (elapsed >= kMaxWaitSec) break;
    std::this_thread::sleep_for(std::chrono::seconds(1));
    temp = max_temp();
  }
  const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::string devs_csv;
  for (size_t i = 0; i < devices.size(); ++i) {
    if (i > 0) devs_csv += ",";
    devs_csv += std::to_string(devices[i]);
  }
  std::printf("[COOLDOWN] %s (devs=%s): max_temp=%dC (target<=%dC, waited=%.1fs)\n",
              tag, devs_csv.c_str(), temp, target_temp_c, waited);
}

int cmd_vision_check(int argc, char** argv) {
  std::string mmproj_path;
  std::string image_path;
  std::string dump_path;
  int device = 0;
  axd::vision::VisionOffloadMode vmode = axd::vision::VisionOffloadMode::Auto;
  int explicit_vram_layers = -1;
  bool allow_remote_images = false;

  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--mmproj") mmproj_path = std::string(next());
    else if (a == "--image") image_path = std::string(next());
    else if (a == "--allow-remote-images") allow_remote_images = true;
    else if (a == "--dump-f32") dump_path = std::string(next());
    else if (a == "--device") {
      device = vx::cli::parse_strict_int(next(), "--device");
      if (device < 0) vx::fail("vxd vision-check: --device must be >= 0");
    } else if (a == "--vision-mode") vmode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") {
      explicit_vram_layers = vx::cli::parse_strict_int(next(), "--vision-vram-layers");
      if (explicit_vram_layers < 0) vx::fail("vxd vision-check: --vision-vram-layers must be >= 0");
    } else vx::fail("vxd vision-check: unknown argument '{}'", a);
  }
  if (mmproj_path.empty()) vx::fail("vxd vision-check: --mmproj <vision.gguf> is required");
  if (image_path.empty()) vx::fail("vxd vision-check: --image <path> is required");

  const auto tl0 = std::chrono::steady_clock::now();
  auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
  axd::vision::VisionEncoderConfig vcfg;
  vcfg.device = device;
  vcfg.offload_mode = vmode;
  vcfg.explicit_vram_layers = explicit_vram_layers;
  axd::vision::VisionEncoder venc(vmf, vcfg);
  const auto tl1 = std::chrono::steady_clock::now();
  std::printf("%s (loaded in %.2f s)\n", venc.format_summary().c_str(),
              std::chrono::duration<double>(tl1 - tl0).count());

  const auto rgb = axd::vision::load_image_from_source(image_path, /*allow_local_files=*/true, allow_remote_images);
  const auto res = venc.encode_rgb(rgb);
  double sum = 0.0, sq = 0.0;
  float mn = 1e30f, mx = -1e30f;
  for (float v : res.embeds_f32) {
    sum += v;
    sq += static_cast<double>(v) * v;
    mn = std::min(mn, v);
    mx = std::max(mx, v);
  }
  const double n = static_cast<double>(std::max<size_t>(1, res.embeds_f32.size()));
  std::printf("[VISION-CHECK] src=%s (%dx%d) -> grid=(1,%d,%d) patches=%d merged=%d dim=%d | pre=%.2f ms, enc=%.2f ms | mean=%.6f rms=%.6f min=%.4f max=%.4f\n",
              image_path.c_str(), rgb.width, rgb.height, res.grid_h, res.grid_w,
              res.num_patches, res.num_merged_tokens, res.text_hidden_size,
              res.preprocess_ms, res.encode_ms, sum / n, std::sqrt(sq / n), mn, mx);
  std::printf("[VISION-CHECK] tok0[0..7]:");
  for (int i = 0; i < std::min(8, static_cast<int>(res.embeds_f32.size())); ++i) {
    std::printf(" %.5f", res.embeds_f32[static_cast<size_t>(i)]);
  }
  std::printf("\n");

  if (!dump_path.empty()) {
    std::ofstream out(vx::platform::utf8_path(dump_path), std::ios::binary);
    if (!out) vx::fail("vxd vision-check: cannot open '{}' for writing", dump_path);
    int32_t hdr[4] = {res.grid_h, res.grid_w, res.num_merged_tokens, res.text_hidden_size};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(res.embeds_f32.data()),
              static_cast<std::streamsize>(res.embeds_f32.size() * sizeof(float)));
    std::printf("[VISION-CHECK] Dumped %zu floats to %s\n", res.embeds_f32.size(), dump_path.c_str());
  }
  return 0;
}

int cmd_run(int argc, char** argv) {
  std::string model_path;
  std::string drafter_arg = "suffix";
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  std::vector<std::string> image_paths;
  std::string prompt_text = "Write a fast binary search function in C++:";
  std::vector<std::string> prompt_files;
  std::vector<int> prefill_only_lens;
  std::vector<float> temps;
  int max_tokens = 128;
  int max_ctx = 4096;
  bool auto_ctx = false;
  bool explicit_ctx = false;
  bool cli_positional_model_seen = false;
  if (const char* v = getenv_nonempty("VXD_CTX")) {
    max_ctx = axd::cli::parse_ctx_flag(v, "VXD_CTX", auto_ctx);
  }
  std::vector<int> devices;  // Empty -> auto-select optimal 1-GPU or 2-GPU NVLink/P2P topology!
  std::vector<float> tensor_split;
  bool tensor_split_auto = true;
  std::string tp_link = "auto";
  int threads = 0;
  int spec_m = 16;
  int reps = 1;
  int cooldown_temp = 0;
  int cooldown_sec = 0;
  int64_t vram_margin_mb = -1;
  double geglu_skip = 0.0;
  float relax_r = 0.30f;
  float relax_r_prose = 0.10f;
  bool no_relax = false;
  bool explicit_relax_prose = false;
  int kv_fmt = 1;  // 0 = FP16, 1 = INT8, 2 = Q4-FWHT
  int kv_pool_tokens = 0;
  int max_slots_req = 0;     // 0 = auto (topology/VRAM-aware)
  int dflash_slots_req = 0;  // 0 = auto, -1 = off, 1..16 = explicit multi-slot DFlash-2 count
  int concurrency = 1;
  bool allow_remote_images = false;
  std::vector<std::string> lora_specs;
  int chat_mode = -1;  // -1 = auto (ON for MuseGlimmer & Gemma4 instruct), 0 = raw prompt, 1 = wrap chat template
  std::string reasoning_effort = "auto";  // MuseGlimmer default: `auto` (to=user for structured/code/JSON, to=self low for prose/Q&A)
  if (const char* env_re = std::getenv("VXD_REASONING_EFFORT"); env_re && env_re[0] != '\0') {
    reasoning_effort = env_re;
  } else if (const char* env_th = std::getenv("VXD_CHAT_THINK"); env_th && env_th[0] != '\0') {
    reasoning_effort = (std::atoi(env_th) != 0) ? "low" : "none";
  }

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: vxd run [<model.gguf|dir|hf:org/repo>] [options]\n"
          "  --model <path|dir|hf:...>    Primary GGUF, directory bundle, or HuggingFace repo\n"
          "  --drafter <path|suffix|none> Speculative drafter (auto-discovered unless --no-drafter)\n"
          "  --no-drafter                 Disable DFlash/companion drafter\n"
          "  --mmproj <vision.gguf>       Vision projector (auto-discovered unless --no-vision)\n"
          "  --no-vision                  Disable Vision encoder\n"
          "  --prompt \"...\" | --prompt-file <sparkdash.json> | --prefill-only <len>\n"
          "  --ctx <auto|N>               Context length (default: 4096; `auto` maximizes VRAM fit)\n"
          "  --max-tokens <N>             Max generated tokens (default: 128)\n"
          "  --devices <auto|0|0,1>       GPU selection (--tensor-split auto|75,25, --tp-link auto|p2p|host)\n"
          "  --concurrency <1..32>        Concurrent batch streams (--max-slots auto|1..32, --dflash-slots auto|off|1..16)\n"
          "  --kv-q8|--kv-q4|--kv-f16     KV cache quantization (--kv-pool-tokens <N>)\n"
          "  --temp <f> [--reps <N>] [--chat|--no-chat] [--reasoning-effort auto|low|medium|high|xhigh|none]\n");
      return 0;
    }
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") { drafter_arg = std::string(next()); no_drafter = (drafter_arg == "none"); explicit_drafter = true; }
    else if (a == "--no-drafter") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    else if (a == "--mmproj") { mmproj_path = std::string(next()); no_vision = mmproj_path.empty(); explicit_mmproj = true; }
    else if (a == "--no-vision") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") {
      vision_vram_layers = vx::cli::parse_strict_int(next(), "--vision-vram-layers");
      if (vision_vram_layers < 0) vx::fail("vxd run: --vision-vram-layers must be >= 0");
    } else if (a == "--image") image_paths.push_back(std::string(next()));
    else if (a == "--prompt") prompt_text = std::string(next());
    else if (a == "--prompt-file") prompt_files.push_back(std::string(next()));
    else if (a == "--max-tokens") {
      max_tokens = vx::cli::parse_strict_int(next(), "--max-tokens");
      if (max_tokens < 1) vx::fail("vxd run: --max-tokens must be >= 1");
    } else if (a == "--ctx") {
      max_ctx = axd::cli::parse_ctx_flag(next(), "--ctx", auto_ctx);
      explicit_ctx = true;
    } else if (a == "--device" || a == "--devices") {
      devices = parse_device_list(next(), a);
    } else if (a == "--tensor-split" || a == "--gpu-share") {
      tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    } else if (a == "--tp-link") {
      tp_link = std::string(next());
      if (tp_link != "auto" && tp_link != "p2p" && tp_link != "pcie" && tp_link != "host") {
        vx::fail("vxd run: --tp-link must be auto, p2p, pcie, or host (got '{}')", tp_link);
      }
    } else if (a == "--threads") {
      threads = vx::cli::parse_strict_int(next(), "--threads");
      if (threads < 0) vx::fail("vxd run: --threads must be >= 0");
    } else if (a == "--prefill-only") {
      const int pl = vx::cli::parse_strict_int(next(), "--prefill-only");
      if (pl < 1) vx::fail("vxd run: --prefill-only must be >= 1");
      prefill_only_lens.push_back(pl);
    } else if (a == "--spec-m") {
      spec_m = vx::cli::parse_strict_int(next(), "--spec-m");
      if (spec_m < 1 || spec_m > axd::engine::kMaxSpecWindow) {
        vx::fail("vxd run: --spec-m must be in [1, {}]", axd::engine::kMaxSpecWindow);
      }
    } else if (a == "--reps") {
      reps = vx::cli::parse_strict_int(next(), "--reps");
      if (reps < 1) vx::fail("vxd run: --reps must be >= 1");
    } else if (a == "--cooldown-temp") {
      cooldown_temp = vx::cli::parse_strict_int(next(), "--cooldown-temp");
      if (cooldown_temp < 0) vx::fail("vxd run: --cooldown-temp must be >= 0");
    } else if (a == "--cooldown-sec") {
      cooldown_sec = vx::cli::parse_strict_int(next(), "--cooldown-sec");
      if (cooldown_sec < 0) vx::fail("vxd run: --cooldown-sec must be >= 0");
    } else if (a == "--vram-margin-mb") {
      vram_margin_mb = vx::cli::parse_strict_i64(next(), "--vram-margin-mb");
      if (vram_margin_mb < 0) vx::fail("vxd run: --vram-margin-mb must be >= 0");
    } else if (a == "--temp") {
      temps.push_back(static_cast<float>(vx::cli::parse_strict_double(next(), "--temp")));
    } else if (a == "--relax") {
      relax_r = static_cast<float>(vx::cli::parse_strict_double(next(), "--relax"));
      no_relax = (relax_r <= 0.0f);
    } else if (a == "--relax-prose") {
      relax_r_prose = static_cast<float>(vx::cli::parse_strict_double(next(), "--relax-prose"));
      explicit_relax_prose = true;
    } else if (a == "--no-relax") {
      no_relax = true;
      relax_r = 0.0f;
      relax_r_prose = 0.0f;
    } else if (a == "--geglu-skip") geglu_skip = vx::cli::parse_strict_double(next(), "--geglu-skip");
    else if (a == "--kv-q8") kv_fmt = 1;
    else if (a == "--kv-q4") kv_fmt = 2;
    else if (a == "--kv-f16") kv_fmt = 0;
    else if (a == "--kv-pool-tokens") {
      kv_pool_tokens = vx::cli::parse_strict_int(next(), "--kv-pool-tokens");
      if (kv_pool_tokens < 0) vx::fail("vxd run: --kv-pool-tokens must be >= 0");
    } else if (a == "--max-slots") {
      max_slots_req = parse_max_slots_arg(next(), "--max-slots");
    } else if (a == "--dflash-slots") {
      dflash_slots_req = parse_dflash_slots_arg(next(), "--dflash-slots");
    } else if (a == "--concurrency" || a == "-c") {
      concurrency = vx::cli::parse_strict_int(next(), a);
      if (concurrency < 1 || concurrency > axd::engine::kMaxBatchSlots) {
        vx::fail("vxd run: --concurrency must be in [1, {}]", axd::engine::kMaxBatchSlots);
      }
    } else if (a == "--lora") {
      lora_specs.push_back(std::string(next()));
    } else if (a == "--allow-remote-images") {
      allow_remote_images = true;
    } else if (a == "--chat") chat_mode = 1;
    else if (a == "--no-chat") chat_mode = 0;
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) {
      model_path = std::string(a);
      cli_positional_model_seen = true;
    } else {
      static const std::vector<std::string_view> kRunFlags = {
          "--model", "--drafter", "--no-drafter", "--mmproj", "--no-vision", "--vision-mode",
          "--vision-vram-layers", "--image", "--prompt", "--prompt-file", "--max-tokens",
          "--ctx", "--device", "--devices", "--tensor-split", "--gpu-share", "--tp-link",
          "--threads", "--prefill-only", "--spec-m", "--reps", "--cooldown-temp",
          "--cooldown-sec", "--vram-margin-mb", "--temp", "--relax", "--relax-prose",
          "--no-relax", "--geglu-skip", "--kv-q8", "--kv-q4", "--kv-f16", "--kv-pool-tokens",
          "--max-slots", "--dflash-slots", "--concurrency", "--lora", "--allow-remote-images",
          "--chat", "--no-chat", "--reasoning-effort", "--help"};
      fail_unknown_flag("vxd run", a, kRunFlags);
    }
  }
  (void)tensor_split_auto;
  if (const char* nr = std::getenv("VXD_NO_RELAX"); nr && *nr && std::atoi(nr) != 0) {
    no_relax = true;
    relax_r = 0.0f;
    relax_r_prose = 0.0f;
  }
  if (no_relax) {
    relax_r = 0.0f;
    relax_r_prose = 0.0f;
  } else if (!explicit_relax_prose && relax_r <= 0.0f) {
    relax_r_prose = 0.0f;
  }
  if (model_path.empty()) vx::fail("vxd run: specify a model path, directory, or hf:org/repo (`--model <path>`)");
  (void)resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, no_drafter,
                                mmproj_path, explicit_mmproj, no_vision, /*avail_vram_bytes=*/0);
  if (temps.empty()) temps.push_back(0.0f);
  int min_pf_ctx = 0;
  for (int pf_len : prefill_only_lens) {
    // P1-4: Pure `--prefill-only N` resets KV every rep and engines check `needed_end_seq > max_context`,
    // so exact-length benchmarks (`--ctx 4096 --prefill-only 4096`) require `min_pf_ctx == pf_len`, NOT `pf_len + 64`!
    if (pf_len > 0) min_pf_ctx = std::max(min_pf_ctx, pf_len);
  }
  if (!auto_ctx && explicit_ctx && min_pf_ctx > max_ctx) {
    vx::fail("vxd run: --prefill-only requires context >= {} tokens, which exceeds explicit --ctx {}",
             min_pf_ctx, max_ctx);
  }
  if (!auto_ctx && !explicit_ctx && min_pf_ctx > max_ctx) max_ctx = min_pf_ctx;
  const int init_ctx = auto_ctx ? std::max(8192, min_pf_ctx) : max_ctx;

  std::vector<LoadedPrompt> cases;
  if (!prompt_files.empty()) {
    for (const auto& pf : prompt_files) cases.push_back(load_prompt_case(pf));
  } else {
    LoadedPrompt lp{"inline", prompt_text, "", {prompt_text}};
    cases.push_back(std::move(lp));
  }

  auto mf_holder = std::make_unique<vx::gguf::ModelFiles>(
      vx::gguf::ModelFiles::open(vx::platform::utf8_path(model_path)));
  const auto bound = axd::model::bind_dense_gguf(*mf_holder);
  for (int pf_len : prefill_only_lens) {
    if (bound.spec.ctx_train > 0 && pf_len > bound.spec.ctx_train) {
      vx::fail("vxd run: --prefill-only {} exceeds model ctx_train {}", pf_len, bound.spec.ctx_train);
    }
  }
  axd::tok::Tokenizer tok(axd::tok::load_vocab_from_gguf(*mf_holder));

  const axd::engine::TpLinkMode tp_link_mode = resolve_tp_link_mode(tp_link, "vxd run");
  const auto mm_budget = estimate_mmproj_vram_budget(mmproj_path, vision_mode, vision_vram_layers);
  auto lora_stack = load_cli_lora_stack(lora_specs, bound.spec);
  const uint64_t lora_vram_tp1 = lora_stack ? lora_stack->estimate_vram_bytes(1, 512, &bound.spec) : 0ull;
  const uint64_t lora_vram_tp2 = lora_stack ? lora_stack->estimate_vram_bytes(2, 512, &bound.spec) : 0ull;
  const uint64_t lora_vram_tp4 = lora_stack ? lora_stack->estimate_vram_bytes(4, 512, &bound.spec) : 0ull;

  axd::plan::PlanOptions base_popts;
  base_popts.max_context = init_ctx;
  base_popts.spec_window_m = (drafter_arg == "none") ? 1 : spec_m;
  base_popts.kv_fp8_or_q8 = (kv_fmt == 1);
  base_popts.kv_q4_fwht = (kv_fmt == 2);
  base_popts.kv_pool_tokens = kv_pool_tokens;
  base_popts.mmproj_vram_bytes = mm_budget.mandatory_vram_bytes;
  base_popts.mmproj_optional_vram_bytes = mm_budget.optional_vram_bytes;
  base_popts.mmproj_offload_activation_bytes = mm_budget.offload_activation_bytes;
  base_popts.mmproj_post_engine_reserve_bytes = mm_budget.post_engine_reserve;
  base_popts.lora_vram_bytes = lora_vram_tp1;
  base_popts.vram_margin_mb_override = vram_margin_mb;
  base_popts.cpu_geglu_skip_ratio = geglu_skip;
  const int req_slots_run = (max_slots_req > 0) ? std::max(concurrency, max_slots_req) : concurrency;
  const int eff_req_slots_run = (concurrency > 1 || max_slots_req > 0) ? std::clamp(req_slots_run, 1, 32) : 1;
  const int eff_req_dflash_slots_run =
      axd::plan::resolve_effective_dflash_slots(max_slots_req, dflash_slots_req, concurrency, /*allow_auto_slots=*/false);
  base_popts.max_slots = eff_req_slots_run;

  const auto gtopo = resolve_gpu_topology_for_model(
      devices, bound.spec, base_popts, drafter_arg, init_ctx, tp_link_mode, lora_vram_tp2,
      eff_req_dflash_slots_run, lora_vram_tp4, tensor_split, "vxd run", auto_ctx, min_pf_ctx);
  devices = gtopo.devices;
  const auto& pr = gtopo.pr;
  const auto& hw = gtopo.hw;
  const bool tp_p2p_active = gtopo.tp_p2p_active;
  const bool tp_nvlink = gtopo.tp_nvlink;
  const int device = devices[0];

  std::vector<std::string> gpu_pci_ids(devices.size());
  for (size_t di = 0; di < devices.size(); ++di) {
    for (const auto& g : pr.gpus) {
      if (g.index == devices[di]) {
        gpu_pci_ids[di] = g.pci_bus_id;
        break;
      }
    }
  }

  const bool use_chat = (chat_mode == 1) ||
                        (chat_mode == -1 && (bound.spec.family == axd::model::Family::Gemma4 ||
                                             bound.spec.family == axd::model::Family::MuseGlimmer ||
                                             bound.spec.family == axd::model::Family::Qwen ||
                                             bound.spec.family == axd::model::Family::Llama));

  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng_ptr;
  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;

  auto comp = prepare_companion_drafter(drafter_arg, devices, tp_p2p_active, init_ctx, eff_req_dflash_slots_run);
  auto& draft_mf = comp.draft_mf;
  auto& draft_rw = comp.draft_rw;
  const bool use_dflash = comp.use_dflash;
  const bool dflash_tp2_active = comp.dflash_tp2_active;
  const bool use_companion = (draft_mf != nullptr);

  axd::plan::PlanOptions popts = base_popts;
  popts.drafter_vram_bytes = comp.drafter_vram_reserve;
  popts.drafter_loaded = use_companion;
  popts.tp_world = static_cast<int>(devices.size());
  popts.tp_nvlink = tp_nvlink;
  popts.tp_rank_share = gtopo.tp_rank_share;
  popts.lora_vram_bytes = lora_stack ? lora_stack->estimate_vram_bytes(popts.tp_world, 512, &bound.spec) : 0ull;
  popts.tp_keep_full_head_on_rank0 = (devices.size() > 1) && use_dflash && !dflash_tp2_active;

  if (auto_ctx) {
    auto drafter_for_ctx = [&](int cand_ctx) -> uint64_t {
      return estimate_drafter_vram_for_ctx(comp, cand_ctx, eff_req_dflash_slots_run);
    };
    const int tp2_probe_slots = std::max(1, (max_slots_req > 0) ? std::max(concurrency, max_slots_req) : concurrency);
    auto tp2_ctx_share = [&](int cand_ctx) -> double {
      if (devices.size() != 2 || devices[0] == devices[1]) return 0.5;
      const uint64_t df_v = drafter_for_ctx(cand_ctx);
      const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
          df_v, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
      const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(df_v, dflash_tp2_active, popts.lora_vram_bytes);
      return static_cast<double>(evaluate_tp2_split_for_topology(
                                     gtopo, bound.spec, cand_ctx, kv_fmt, tp2_probe_slots, kv_pool_tokens, tensor_split,
                                     g0_ex, g1_ex, popts.tp_keep_full_head_on_rank0)
                                     .ratio0);
    };
    auto tp2_ctx_fits = [&](int cand_ctx) -> bool {
      if (min_pf_ctx > 0 && cand_ctx < min_pf_ctx) return false;
      if (devices.size() != 2 || devices[0] == devices[1]) return true;
      const uint64_t df_v = drafter_for_ctx(cand_ctx);
      const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
          df_v, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
      const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(df_v, dflash_tp2_active, popts.lora_vram_bytes);
      return tp2_candidate_fits_both_ranks(
          gtopo, bound.spec, popts, cand_ctx, kv_fmt, tp2_probe_slots, kv_pool_tokens, tensor_split,
          df_v, g0_ex, g1_ex, dflash_tp2_active);
    };
    max_ctx = axd::plan::recommend_auto_context_length(
        bound.spec, hw, popts, drafter_for_ctx, std::max(32768, min_pf_ctx), tp2_ctx_fits, min_pf_ctx, tp2_ctx_share);
    popts.max_context = max_ctx;
    if (use_dflash && draft_mf) {
      comp.dflash_kv_per_slot_bytes = axd::spec::estimate_dflash_kv_per_slot_bytes(*draft_mf, max_ctx, comp.dflash_tp_world);
      const uint64_t vram_1 = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, comp.dflash_tp_world, 1);
      comp.dflash_base_vram_bytes = (vram_1 > comp.dflash_kv_per_slot_bytes)
                                        ? (vram_1 - comp.dflash_kv_per_slot_bytes)
                                        : 0ull;
      comp.drafter_vram_reserve = estimate_drafter_vram_for_ctx(comp, max_ctx, eff_req_dflash_slots_run);
      popts.drafter_vram_bytes = comp.drafter_vram_reserve;
    }
    std::printf("[CTX] Auto-selected --ctx %d on %s\n", max_ctx, hw.gpu_name.c_str());
  }
  auto tp_slot_share_run = [&](int cand_slots, int cand_df_slots) -> double {
    if (devices.size() != 2 || devices[0] == devices[1]) return 0.5;
    const uint64_t df_v =
        (use_dflash && draft_mf && cand_df_slots > 0)
            ? axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, comp.dflash_tp_world, cand_df_slots)
            : comp.drafter_vram_reserve;
    const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
        df_v, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
    const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(df_v, dflash_tp2_active, popts.lora_vram_bytes);
    return static_cast<double>(evaluate_tp2_split_for_topology(
                                   gtopo, bound.spec, max_ctx, kv_fmt, cand_slots, kv_pool_tokens, tensor_split,
                                   g0_ex, g1_ex, popts.tp_keep_full_head_on_rank0)
                                   .ratio0);
  };
  auto tp_slot_fit_check_run = [&](int cand_slots, int cand_df_slots) -> bool {
    if (devices.size() != 2 || devices[0] == devices[1]) return true;
    const uint64_t df_v =
        (use_dflash && draft_mf && cand_df_slots > 0)
            ? axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, comp.dflash_tp_world, cand_df_slots)
            : comp.drafter_vram_reserve;
    const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
        df_v, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
    const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(df_v, dflash_tp2_active, popts.lora_vram_bytes);
    return tp2_candidate_fits_both_ranks(
        gtopo, bound.spec, popts, max_ctx, kv_fmt, cand_slots, kv_pool_tokens, tensor_split,
        df_v, g0_ex, g1_ex, dflash_tp2_active);
  };
  if (devices.size() == 2 && devices[0] != devices[1]) {
    const int probe_sl = std::max(1, (concurrency > 1 || max_slots_req > 0) ? req_slots_run : 1);
    const double pr0 = tp_slot_share_run(probe_sl, eff_req_dflash_slots_run);
    if (std::abs(pr0 - 0.5) > 0.01) {
      popts.tp_rank_share = pr0;
    }
  }
  const auto srv_topo = axd::plan::build_serving_topology_plan(
      bound.spec, hw, popts,
      (concurrency > 1 || max_slots_req > 0) ? req_slots_run : 1,
      (concurrency > 1 || max_slots_req > 0 || dflash_slots_req != 0) ? dflash_slots_req : 1,
      use_dflash, comp.dflash_base_vram_bytes, comp.dflash_kv_per_slot_bytes, tp_p2p_active,
      tp_slot_fit_check_run, tp_slot_share_run);
  const int eff_slots = std::max(concurrency, srv_topo.max_slots);
  const int eff_dflash_slots = use_dflash ? std::max(1, srv_topo.dflash_slots) : 0;
  const uint64_t drafter_vram_reserve =
      (use_dflash && draft_mf)
          ? axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, comp.dflash_tp_world, eff_dflash_slots)
          : comp.drafter_vram_reserve;
  popts.max_slots = eff_slots;
  popts.drafter_vram_bytes = drafter_vram_reserve;
  axd::plan::Tp2SplitDecision final_tp2_dec_run{};
  if (devices.size() == 2) {
    const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
        drafter_vram_reserve, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
    const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(
        drafter_vram_reserve, dflash_tp2_active, popts.lora_vram_bytes);
    final_tp2_dec_run = validate_tp2_fit_or_fail(gtopo, bound.spec, max_ctx, kv_fmt, eff_slots, kv_pool_tokens, tensor_split,
                                                 g0_ex, g1_ex, popts.tp_keep_full_head_on_rank0, "vxd run");
  }
  const auto splan = build_and_validate_final_split_plan(
      gtopo, bound.spec, popts, final_tp2_dec_run, tensor_split, dflash_tp2_active, "vxd run");
  std::printf("[TOPOLOGY] %s | %s\n", gtopo.sel.reason.c_str(), srv_topo.summary.c_str());
  const std::string plan_txt = axd::plan::format_split_plan(bound.spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  if (devices.size() > 1) {
    ecfg.tp_devices = devices;
    ecfg.tensor_split = tensor_split;
    ecfg.tp_link_mode = tp_link_mode;
    ecfg.tp_force_host_link = (tp_link_mode == axd::engine::TpLinkMode::Host);
    ecfg.keep_full_head_on_rank0 = use_dflash && !dflash_tp2_active;
    ecfg.keep_full_head_if_no_p2p = use_dflash;
    if (devices.size() == 2) {
      ecfg.tp2_dflash_sharded = dflash_tp2_active;
      ecfg.tp2_rank1_extra_vram_bytes = axd::plan::compute_tp2_rank1_extra_vram_bytes(
          drafter_vram_reserve, dflash_tp2_active, popts.lora_vram_bytes);
      ecfg.tp2_rank1_extra_vram_explicit = true;
    }
  }
  ecfg.max_context = max_ctx;
  ecfg.max_slots = eff_slots;
  ecfg.kv_format_override = kv_fmt;
  ecfg.kv_pool_tokens = kv_pool_tokens;
  ecfg.lora_stack = lora_stack.get();
  ecfg.cpu_threads = threads;
  ecfg.reserved_vram_after_engine = mm_budget.post_engine_reserve;
  if (const char* ef = std::getenv("VXD_EXACT_FP32"); ef && *ef && std::atoi(ef) != 0) {
    ecfg.exact_fp32_fitq = true;
  }
  {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, bound);
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
  }
  // Unmap the 13.75 GiB GGUF file mapping immediately after weights are uploaded/unpacked into VRAM & NUMA DRAM!
  mf_holder.reset();
  auto& target_eng = *target_eng_ptr;
  const auto t_load1 = std::chrono::steady_clock::now();
  std::printf("[ENGINE] Ready in %.2f s (pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
              std::chrono::duration<double>(t_load1 - t_load0).count(),
              target_eng.stats().pf_pinned_layers, bound.spec.n_layer,
              target_eng.stats().unpacked_i8_layers, bound.spec.n_layer);

  if (!prefill_only_lens.empty()) {
    std::vector<int32_t> warm(static_cast<size_t>(std::max(1, std::min(256, max_ctx))), 101);
    (void)target_eng.prefill(warm, nullptr);
    for (int pf_len : prefill_only_lens) {
      if (pf_len <= 0) continue;
      std::vector<int32_t> pf_toks(static_cast<size_t>(pf_len));
      for (int i = 0; i < pf_len; ++i) pf_toks[static_cast<size_t>(i)] = 100 + (i % 2048);
      double best_ms = 1e30;
      for (int r = 0; r < reps; ++r) {
        cooldown_gpus(gpu_pci_ids, devices, cooldown_temp, cooldown_sec, "prefill");
        target_eng.reset_kv();
        const auto t0 = std::chrono::steady_clock::now();
        (void)target_eng.prefill(pf_toks, nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best_ms = std::min(best_ms, ms);
      }
      std::printf("[PREFILL] tokens=%d best_of_%d_ms=%.2f tok_s=%.1f\n",
                  pf_len, reps, best_ms, pf_len * 1000.0 / best_ms);
    }
    if (prompt_files.empty()) return 0;
  }

  if (use_dflash && draft_mf) {
    const auto td0 = std::chrono::steady_clock::now();
    dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*draft_mf, target_eng, device, max_ctx, eff_dflash_slots);
    draft_mf.reset();
    const auto td1 = std::chrono::steady_clock::now();
    std::printf("[DFLASH] Ready '%s' (%dL, B=%d, slots=%d, TP=%d%s, mask=%d, reserve=%.1f MiB/GPU) in %.2f s\n",
                dflash_eng->spec().name.c_str(),
                dflash_eng->spec().n_layer,
                dflash_eng->block_size(),
                dflash_eng->max_slots(),
                dflash_eng->tp_world(),
                dflash_eng->tp_world() > 1 ? (tp_nvlink ? " NVLink" : " P2P") : "",
                dflash_eng->spec().mask_token_id,
                drafter_vram_reserve / 1048576.0,
                std::chrono::duration<double>(td1 - td0).count());
  } else if (use_companion && draft_rw) {
    draft_eng = create_companion_drafter_engine(*draft_rw, hw, target_eng.split_plan(), ecfg, max_ctx, kv_fmt);
    draft_rw.reset();
    draft_mf.reset();
  }

  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
  if (!mmproj_path.empty()) {
    if (bound.spec.family != axd::model::Family::MuseGlimmer) {
      vx::fail("vxd run: --mmproj vision encoder requires a Muse-Glimmer model (got family '{}')",
               axd::model::family_name(bound.spec.family));
    }
    const auto tv0 = std::chrono::steady_clock::now();
    auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = device;
    vcfg.offload_mode = vision_mode;
    vcfg.explicit_vram_layers = vision_vram_layers;
    vision_eng = std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
    if (vision_eng->spec().text_hidden_size != bound.spec.n_embd) {
      vx::fail("vxd run: --mmproj text_hidden_size ({}) != model n_embd ({})",
               vision_eng->spec().text_hidden_size, bound.spec.n_embd);
    }
    const auto tv1 = std::chrono::steady_clock::now();
    std::printf("%s (%.2f s)\n", vision_eng->format_summary().c_str(),
                std::chrono::duration<double>(tv1 - tv0).count());
  }
  if (!image_paths.empty() && !vision_eng) {
    vx::fail("vxd run: --image requires --mmproj <vision.gguf>");
  }

  std::vector<axd::vision::VisionEncodeResult> cli_encoded_images;
  std::vector<uint64_t> cli_img_hashes;
  if (vision_eng && !image_paths.empty()) {
    cli_encoded_images.reserve(image_paths.size());
    cli_img_hashes.reserve(image_paths.size());
    for (const auto& ip : image_paths) {
      const auto rgb = axd::vision::load_image_from_source(ip, /*allow_local_files=*/true, allow_remote_images);
      auto er = vision_eng->encode_rgb(rgb);
      std::printf("[VISION] Encoded '%s' (%dx%d -> grid %dx%d, %d tokens, pre=%.1f ms, enc=%.1f ms)\n",
                  ip.c_str(), rgb.width, rgb.height, er.grid_h, er.grid_w, er.num_merged_tokens,
                  er.preprocess_ms, er.encode_ms);
      cli_img_hashes.push_back(hash_vision_result(er));
      cli_encoded_images.push_back(std::move(er));
    }
  }

  std::vector<int32_t> extra_eos;
  auto add_special_eos = [&](std::string_view tag) {
    const int32_t id = tok.find_special_token_id(tag);
    if (id >= 0 && id != tok.bos_id() &&
        std::find(extra_eos.begin(), extra_eos.end(), id) == extra_eos.end()) {
      extra_eos.push_back(id);
    }
  };
  if (bound.spec.family == axd::model::Family::MuseGlimmer) {
    add_special_eos("<|eot|>");
  } else if (bound.spec.family == axd::model::Family::Gemma4) {
    add_special_eos("<turn|>");
    add_special_eos("<end_of_turn>");
  } else if (bound.spec.family == axd::model::Family::Qwen) {
    add_special_eos("<|im_end|>");
  } else if (bound.spec.family == axd::model::Family::Llama) {
    add_special_eos("<|eot_id|>");
  }
  std::vector<int32_t> all_end_toks = extra_eos;
  if (tok.eos_id() >= 0 && std::find(all_end_toks.begin(), all_end_toks.end(), tok.eos_id()) == all_end_toks.end()) {
    all_end_toks.push_back(tok.eos_id());
  }

  std::shared_ptr<const axd::spec::VocabByteTrie> vocab_trie;

  for (float temp : temps) {
    for (const auto& c : cases) {
      auto prepare_cli_prompt = [&](const std::string& raw_txt,
                                    std::vector<int32_t>& ids_out,
                                    std::vector<axd::engine::MultimodalEmbedSpan>& mm_spans_out,
                                    std::vector<uint64_t>& block_mm_tags_out,
                                    std::string& route_tag_out,
                                    bool& muse_chat_out,
                                    bool& muse_direct_out) {
        ids_out.clear();
        mm_spans_out.clear();
        block_mm_tags_out.clear();
        route_tag_out = "raw";
        muse_chat_out = false;
        muse_direct_out = false;

        if (use_chat) {
          if (bound.spec.family == axd::model::Family::MuseGlimmer &&
              raw_txt.find("<|start|>") == std::string::npos) {
            muse_chat_out = true;
            std::string user_body = raw_txt;
            if (!cli_encoded_images.empty()) {
              std::string prefix;
              for (size_t k = 0; k < cli_encoded_images.size(); ++k) {
                prefix += axd::server::kImagePlaceholderSentinel;
              }
              user_body = prefix + user_body;
            }
            std::vector<axd::server::ChatMessage> msgs = {{"user", user_body, "", image_paths}};
            const bool has_schema = !c.json_schema.empty();
            bool think_on = false;
            if (has_schema || reasoning_effort == "none" || reasoning_effort == "off") {
              think_on = false;
              muse_direct_out = true;
            } else if (reasoning_effort == "auto") {
              think_on = axd::server::should_use_muse_thinking_auto(msgs, has_schema);
            } else {
              think_on = true;
            }
            route_tag_out = think_on ? "to=self" : "to=user";
            ids_out = axd::server::encode_chat_messages(
                tok, axd::model::Family::MuseGlimmer, msgs, /*enable_thinking=*/think_on, reasoning_effort,
                {}, "auto", /*force_direct_user_prefill=*/muse_direct_out);
          } else if (bound.spec.family == axd::model::Family::Gemma4 &&
                     raw_txt.find("<|turn>") == std::string::npos) {
            route_tag_out = "gemma4";
            std::vector<axd::server::ChatMessage> msgs = {{"user", raw_txt, "", {}}};
            ids_out = axd::server::encode_chat_messages(tok, axd::model::Family::Gemma4, msgs, false);
          } else if (bound.spec.family == axd::model::Family::Qwen &&
                     raw_txt.find("<|im_start|>") == std::string::npos) {
            route_tag_out = "qwen";
            std::vector<axd::server::ChatMessage> msgs = {{"user", raw_txt, "", {}}};
            ids_out = axd::server::encode_chat_messages(
                tok, axd::model::Family::Qwen, msgs, false, "", {}, "auto", false, bound.spec.arch_str);
          } else if (bound.spec.family == axd::model::Family::Llama &&
                     raw_txt.find("<|start_header_id|>") == std::string::npos) {
            route_tag_out = "llama";
            std::vector<axd::server::ChatMessage> msgs = {{"user", raw_txt, "", {}}};
            ids_out = axd::server::encode_chat_messages(tok, axd::model::Family::Llama, msgs, false);
          } else {
            ids_out = tok.encode(raw_txt);
          }
        } else {
          ids_out = tok.encode(raw_txt);
        }

        if (vision_eng && !cli_encoded_images.empty()) {
          const int32_t img_tok = vision_eng->spec().image_token_id;
          const size_t existing_ph = static_cast<size_t>(std::count(ids_out.begin(), ids_out.end(), img_tok));
          if (existing_ph == 0) {
            // Under `--no-chat` or pre-formatted prompts without explicit `<|patch|>`, insert image placeholders after BOS.
            const size_t ins_pos = (!ids_out.empty() && tok.bos_id() >= 0 && ids_out[0] == tok.bos_id()) ? 1 : 0;
            ids_out.insert(ids_out.begin() + static_cast<std::ptrdiff_t>(ins_pos),
                           cli_encoded_images.size(), img_tok);
          }
          std::vector<int32_t> expanded_ids;
          axd::server::expand_vision_placeholders(ids_out, cli_encoded_images, vision_eng->spec(),
                                                  expanded_ids, mm_spans_out);
          ids_out = std::move(expanded_ids);
          std::vector<std::pair<int, int>> span_ranges;
          span_ranges.reserve(mm_spans_out.size());
          for (const auto& sp : mm_spans_out) span_ranges.emplace_back(sp.token_offset, sp.num_tokens);
          block_mm_tags_out =
              axd::engine::PagedKvPool::build_block_mm_tags(ids_out.size(), cli_img_hashes, span_ranges);
        }
      };

      std::string route_tag = "raw";
      bool muse_chat_active = false;
      bool muse_forced_user_prefill = false;
      std::vector<int32_t> prompt_ids;
      std::vector<axd::engine::MultimodalEmbedSpan> mm_spans;
      std::vector<uint64_t> block_mm_tags;
      prepare_cli_prompt(c.text, prompt_ids, mm_spans, block_mm_tags,
                         route_tag, muse_chat_active, muse_forced_user_prefill);

      const int prompt_len = static_cast<int>(prompt_ids.size());
      if (prompt_len <= 0) {
        vx::fail("vxd run: encoded prompt is empty");
      }
      if (prompt_len >= max_ctx) {
        vx::fail("vxd run: prompt length ({} tokens) >= --ctx {} (increase --ctx, e.g. --ctx {})",
                 prompt_len, max_ctx, prompt_len + std::max(64, max_tokens));
      }
      int eff_max_tokens = max_tokens;
      if (prompt_len + eff_max_tokens > max_ctx) {
        eff_max_tokens = max_ctx - prompt_len;
        std::fprintf(stderr, "[WARN] Clamping --max-tokens from %d to %d to fit within --ctx %d (prompt=%d tokens)\n",
                     max_tokens, eff_max_tokens, max_ctx, prompt_len);
      }

      std::unique_ptr<axd::spec::JsonSchemaGrammar> grammar;
      if (!c.json_schema.empty()) {
        if (!vocab_trie) vocab_trie = axd::spec::VocabByteTrie::build(tok);
        grammar = std::make_unique<axd::spec::JsonSchemaGrammar>(c.json_schema, vocab_trie, all_end_toks);
      }

      // =========================================================================
      // Multi-Slot Continuous Batching Benchmark Mode (`--concurrency C > 1`)
      // =========================================================================
      if (concurrency > 1) {
        const int C = concurrency;
        std::vector<std::vector<int32_t>> batch_prompts(static_cast<size_t>(C));
        std::vector<std::vector<axd::engine::MultimodalEmbedSpan>> batch_mm_spans(static_cast<size_t>(C));
        std::vector<std::vector<uint64_t>> batch_block_mm_tags(static_cast<size_t>(C));
        int max_plen = 0;
        for (int s = 0; s < C; ++s) {
          const std::string& ptxt = c.batch_texts.empty() ? c.text : c.batch_texts[static_cast<size_t>(s) % c.batch_texts.size()];
          std::string tmp_route;
          bool tmp_mc = false, tmp_md = false;
          prepare_cli_prompt(ptxt, batch_prompts[static_cast<size_t>(s)], batch_mm_spans[static_cast<size_t>(s)],
                             batch_block_mm_tags[static_cast<size_t>(s)], tmp_route, tmp_mc, tmp_md);
          if (batch_prompts[static_cast<size_t>(s)].empty()) {
            vx::fail("vxd run --concurrency {}: encoded prompt at index {} is empty", C, s);
          }
          max_plen = std::max(max_plen, static_cast<int>(batch_prompts[static_cast<size_t>(s)].size()));
        }
        if (max_plen >= max_ctx) {
          vx::fail("vxd run --concurrency {}: prompt length ({}) >= --ctx {}", C, max_plen, max_ctx);
        }
        const int batch_max_toks = std::min(max_tokens, max_ctx - max_plen);
        const int V = bound.spec.n_vocab;
        const int embd = bound.spec.n_embd;
        const bool need_logits = (temp > 0.0f) || (grammar != nullptr);

        auto slice_mm_spans = [&](const std::vector<axd::engine::MultimodalEmbedSpan>& full_spans,
                                  int lo_pos,
                                  int hi_pos) -> std::vector<axd::engine::MultimodalEmbedSpan> {
          std::vector<axd::engine::MultimodalEmbedSpan> out;
          if (full_spans.empty() || hi_pos <= lo_pos) return out;
          for (const auto& sp : full_spans) {
            if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
            const int lo = std::max(lo_pos, sp.token_offset);
            const int hi = std::min(hi_pos, sp.token_offset + sp.num_tokens);
            if (lo < hi) {
              out.push_back(axd::engine::MultimodalEmbedSpan{
                  lo - lo_pos,
                  hi - lo,
                  sp.embeds_f32 + static_cast<size_t>(lo - sp.token_offset) * static_cast<size_t>(embd),
              });
            }
          }
          return out;
        };

        auto is_stop_id = [&](int32_t tid) -> bool {
          if (tok.eos_id() >= 0 && tid == tok.eos_id()) return true;
          return std::find(extra_eos.begin(), extra_eos.end(), tid) != extra_eos.end();
        };

        struct BatchRunStats {
          int total_prompt_toks = 0;
          int total_reused_toks = 0;
          double prefill_ms = 0.0;
          int total_gen_toks = 0;
          int steps = 0;
          uint64_t slot_rounds = 0;
          uint64_t slot_accepted = 0;
          bool used_dflash = false;
          bool used_suffix = false;
          double decode_ms = 0.0;
          std::vector<int32_t> slot0_tokens;
          double agg_tok_s() const { return decode_ms > 0.0 ? (total_gen_toks * 1000.0 / decode_ms) : 0.0; }
          double mean_tau() const { return slot_rounds > 0 ? (static_cast<double>(slot_accepted) / slot_rounds) : 1.0; }
        };

        auto run_one_batch = [&](int lim_toks, uint64_t seed_base) -> BatchRunStats {
          BatchRunStats br;
          target_eng.reset_all_kv();
          const bool batch_spec_enabled = (drafter_arg != "none") && (spec_m > 1) && srv_topo.use_batched_spec;
          const int df_max_slots = (dflash_eng && batch_spec_enabled) ? dflash_eng->max_slots() : 0;
          const int df_top_k = (dflash_eng && dflash_eng->has_sparse_proposal()) ? dflash_eng->proposal_top_k() : 0;
          if (dflash_eng && df_max_slots > 0) {
            dflash_eng->reset_all_kv();
            target_eng.configure_target_taps_multi_slot(
                dflash_eng->spec().target_layer_ids,
                [&](int sid, const uint16_t* d_taps, int start_pos, int n_tok) {
                  if (sid >= 0 && sid < dflash_eng->max_slots()) {
                    dflash_eng->ingest_contiguous_taps_slot(sid, d_taps, start_pos, n_tok);
                  }
                });
          }

          std::vector<int32_t> next_tok(static_cast<size_t>(C), 0);
          std::vector<uint8_t> done(static_cast<size_t>(C), 0);
          std::vector<uint8_t> df_synced(static_cast<size_t>(C), 0);
          std::vector<std::vector<int32_t>> gen_toks(static_cast<size_t>(C));
          std::vector<axd::spec::SuffixTreeDrafter> suffix_drafters(static_cast<size_t>(C));
          std::vector<axd::spec::JsonGrammarState> g_states(static_cast<size_t>(C));
          std::vector<std::mt19937_64> rngs(static_cast<size_t>(C));
          axd::spec::SamplingParams sp;
          sp.temperature = temp;
          std::vector<float> logits_buf(
              need_logits ? static_cast<size_t>(axd::engine::kMaxSpecWindow) * static_cast<size_t>(V) : 0u);
          std::vector<float> probs_scratch;
          std::vector<int32_t> df_draft_out(static_cast<size_t>(axd::engine::kMaxSpecWindow), 0);
          std::vector<int32_t> df_cand_ids(
              static_cast<size_t>(axd::engine::kMaxSpecWindow) * static_cast<size_t>(std::max(1, df_top_k)), 0);
          std::vector<float> df_cand_probs(
              static_cast<size_t>(axd::engine::kMaxSpecWindow) * static_cast<size_t>(std::max(1, df_top_k)), 0.0f);

          for (int s = 0; s < C; ++s) {
            rngs[static_cast<size_t>(s)].seed(seed_base + static_cast<uint64_t>(s) * 1315423911ULL);
            if (grammar) g_states[static_cast<size_t>(s)] = grammar->start_state();
            suffix_drafters[static_cast<size_t>(s)].reset(batch_prompts[static_cast<size_t>(s)]);
          }

          const auto tp0 = std::chrono::steady_clock::now();
          for (int s = 0; s < C; ++s) {
            const auto& p = batch_prompts[static_cast<size_t>(s)];
            const auto& p_mm = batch_mm_spans[static_cast<size_t>(s)];
            const auto& p_tags = batch_block_mm_tags[static_cast<size_t>(s)];
            br.total_prompt_toks += static_cast<int>(p.size());
            int shared = 0;
            if (s > 0 && p.size() > 1) {
              int lcp0 = 0;
              const size_t mlen = std::min(p.size() - 1, batch_prompts[0].size());
              while (static_cast<size_t>(lcp0) < mlen && p[static_cast<size_t>(lcp0)] == batch_prompts[0][static_cast<size_t>(lcp0)]) {
                ++lcp0;
              }
              for (const auto& msp : p_mm) {
                const int s_lo = std::max(0, msp.token_offset);
                const int s_hi = s_lo + std::max(0, msp.num_tokens);
                if (lcp0 > s_lo && lcp0 < s_hi) lcp0 = s_lo;
              }
              shared = target_eng.try_attach_shared_prefix_slot(s, p, p_tags, lcp0 > 0 ? 0 : -1, lcp0);
              br.total_reused_toks += shared;
              if (shared > 0 && dflash_eng && s < df_max_slots && dflash_eng->committed_len_slot(0) >= shared) {
                dflash_eng->copy_kv_prefix_slot(s, 0, shared);
              }
            }
            const auto pf_sub = std::span<const int32_t>(p).subspan(static_cast<size_t>(shared));
            const auto sub_mm = slice_mm_spans(p_mm, shared, static_cast<int>(p.size()));
            float* row_l = need_logits ? logits_buf.data() : nullptr;
            int32_t t0 = target_eng.prefill_slot(s, pf_sub, row_l, sub_mm, p_tags);
            if (need_logits) {
              t0 = axd::spec::sample_token_from_logits(
                  row_l, V, sp, p, {}, grammar.get(), grammar ? &g_states[static_cast<size_t>(s)] : nullptr,
                  rngs[static_cast<size_t>(s)], probs_scratch);
            }
            if (dflash_eng && s < df_max_slots && dflash_eng->committed_len_slot(s) == target_eng.seq_len_slot(s)) {
              df_synced[static_cast<size_t>(s)] = 1;
            }
            gen_toks[static_cast<size_t>(s)].push_back(t0);
            suffix_drafters[static_cast<size_t>(s)].append(t0);
            br.total_gen_toks += 1;
            if (is_stop_id(t0) || lim_toks <= 1) {
              done[static_cast<size_t>(s)] = 1;
            } else {
              if (grammar) g_states[static_cast<size_t>(s)] = grammar->advance(g_states[static_cast<size_t>(s)], t0);
              next_tok[static_cast<size_t>(s)] = t0;
            }
          }
          const auto tp1 = std::chrono::steady_clock::now();
          br.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

          std::vector<int> active_slots;
          active_slots.reserve(static_cast<size_t>(C));
          std::vector<axd::engine::BatchDecodeItem> items;
          std::vector<int32_t> argmax_out(static_cast<size_t>(axd::engine::kMaxSpecWindow), 0);
          const auto td0 = std::chrono::steady_clock::now();
          while (true) {
            active_slots.clear();
            for (int s = 0; s < C; ++s) {
              if (!done[static_cast<size_t>(s)] && static_cast<int>(gen_toks[static_cast<size_t>(s)].size()) < lim_toks) {
                active_slots.push_back(s);
              }
            }
            if (active_slots.empty()) break;
            const int B = static_cast<int>(active_slots.size());
            const int k_budget = batch_spec_enabled ? (srv_topo.batch_spec_m_cap / B) : 1;

            struct RunSlotPlan {
              int slot_id = 0;
              int base_pos = 0;
              int row_off = 0;
              int draft_off = -1;
              bool use_dflash = false;
              std::vector<int32_t> chain;
            };
            std::vector<RunSlotPlan> plans;
            std::vector<axd::spec::BatchDraftItem> df_reqs;
            bool any_spec = false;

            if (k_budget >= 2) {
              plans.resize(static_cast<size_t>(B));
              const int df_blk = dflash_eng ? dflash_eng->block_size() : 4;
              int df_cur = 0;
              int m_used = 0;
              for (int bi = 0; bi < B; ++bi) {
                const int s = active_slots[static_cast<size_t>(bi)];
                auto& pl = plans[static_cast<size_t>(bi)];
                pl.slot_id = s;
                pl.base_pos = target_eng.seq_len_slot(s);
                pl.chain.push_back(next_tok[static_cast<size_t>(s)]);
                const int rem_gen = lim_toks - static_cast<int>(gen_toks[static_cast<size_t>(s)].size());
                const int rem_ctx = max_ctx - pl.base_pos - 2;
                const int max_k = std::min({k_budget, spec_m, rem_gen, rem_ctx,
                                            srv_topo.batch_spec_m_cap - m_used - (B - 1 - bi)});
                const bool has_df = (df_synced[static_cast<size_t>(s)] != 0) && dflash_eng != nullptr && s < df_max_slots &&
                                    (dflash_eng->committed_len_slot(s) == pl.base_pos);
                if (has_df && max_k >= 2) {
                  const int k_df = (B == 1)
                                       ? std::min(max_k, df_blk)
                                       : std::min(max_k, axd::plan::choose_batch_spec_window(B, srv_topo, df_blk, true, false));
                  if (k_df >= 2) {
                    pl.use_dflash = true;
                    pl.draft_off = df_cur;
                    df_reqs.push_back(axd::spec::BatchDraftItem{
                        s, next_tok[static_cast<size_t>(s)], k_df, temp,
                        (temp > 0.0f) ? rngs[static_cast<size_t>(s)]() : 0ull});
                    df_cur += (k_df - 1);
                    pl.chain.resize(static_cast<size_t>(k_df), 0);
                    any_spec = true;
                    br.used_dflash = true;
                  }
                } else if (max_k >= 2) {
                  const int k_suf = std::min(max_k, 4);
                  const auto stree = suffix_drafters[static_cast<size_t>(s)].draft_tree(
                      next_tok[static_cast<size_t>(s)], k_suf, /*linear_only=*/true);
                  if (stree.tokens.size() >= 2) {
                    pl.chain = stree.tokens;
                    any_spec = true;
                    br.used_suffix = true;
                  }
                }
                m_used += static_cast<int>(pl.chain.size());
              }
            }

            if (any_spec) {
              if (!df_reqs.empty()) {
                dflash_eng->propose_batch(
                    df_reqs,
                    df_draft_out.data(),
                    (df_top_k > 0 && temp > 0.0f) ? df_cand_ids.data() : nullptr,
                    (df_top_k > 0 && temp > 0.0f) ? df_cand_probs.data() : nullptr);
                for (auto& pl : plans) {
                  if (pl.use_dflash) {
                    const int nd = static_cast<int>(pl.chain.size()) - 1;
                    for (int j = 0; j < nd; ++j) {
                      pl.chain[static_cast<size_t>(j + 1)] = df_draft_out[static_cast<size_t>(pl.draft_off + j)];
                    }
                  }
                }
              }
              std::vector<axd::engine::BatchSpecItem> spec_items;
              spec_items.reserve(static_cast<size_t>(B));
              int M_total = 0;
              for (auto& pl : plans) {
                pl.row_off = M_total;
                spec_items.push_back(axd::engine::BatchSpecItem{
                    pl.slot_id, pl.chain.data(), static_cast<int32_t>(pl.chain.size())});
                M_total += static_cast<int>(pl.chain.size());
              }
              target_eng.evaluate_batch_spec(
                  spec_items, argmax_out.data(), need_logits ? logits_buf.data() : nullptr, nullptr,
                  /*capture_taps=*/!df_reqs.empty());
              br.steps += 1;

              std::vector<axd::engine::BatchSpecCommit> commits;
              commits.reserve(static_cast<size_t>(B));
              std::vector<axd::spec::BatchTapIngestItem> tap_ingests;
              tap_ingests.reserve(static_cast<size_t>(M_total));

              std::vector<axd::spec::BatchSpecChainVerifyResult> vr_list(static_cast<size_t>(B));
              auto run_verify_slot = [&](int bi, std::vector<float>& scratch) {
                const auto& pl = plans[static_cast<size_t>(bi)];
                const int s = pl.slot_id;
                const int rem_gen = std::max(1, lim_toks - static_cast<int>(gen_toks[static_cast<size_t>(s)].size()));
                const bool has_df_probs = pl.use_dflash && (df_top_k > 0) && (temp > 0.0f);
                vr_list[static_cast<size_t>(bi)] = axd::spec::verify_batch_spec_chain(
                    pl.chain,
                    argmax_out.data() + pl.row_off,
                    need_logits ? (logits_buf.data() + static_cast<size_t>(pl.row_off) * static_cast<size_t>(V)) : nullptr,
                    V, sp, batch_prompts[static_cast<size_t>(s)], gen_toks[static_cast<size_t>(s)],
                    grammar.get(), grammar ? &g_states[static_cast<size_t>(s)] : nullptr,
                    has_df_probs ? (df_cand_ids.data() + static_cast<size_t>(pl.draft_off) * static_cast<size_t>(df_top_k)) : nullptr,
                    has_df_probs ? (df_cand_probs.data() + static_cast<size_t>(pl.draft_off) * static_cast<size_t>(df_top_k)) : nullptr,
                    has_df_probs ? df_top_k : 0,
                    rem_gen, is_stop_id, rngs[static_cast<size_t>(s)], scratch);
              };
              // Race-free parallel batch verification (`OPT-9`): eliminates single-thread softmax bottleneck at C=16 T>0!
              if (need_logits && !grammar && B >= 4 && V >= 32768) {
                const int n_thr = std::min(B, 8);
                std::vector<std::thread> workers;
                std::vector<std::exception_ptr> worker_excs(static_cast<size_t>(n_thr));
                workers.reserve(static_cast<size_t>(n_thr));
                for (int t = 0; t < n_thr; ++t) {
                  workers.emplace_back([&, t, n_thr]() {
                    try {
                      std::vector<float> local_scratch;
                      for (int bi = t; bi < B; bi += n_thr) {
                        run_verify_slot(bi, local_scratch);
                      }
                    } catch (...) {
                      worker_excs[static_cast<size_t>(t)] = std::current_exception();
                    }
                  });
                }
                for (auto& w : workers) w.join();
                for (const auto& ep : worker_excs) {
                  if (ep) std::rethrow_exception(ep);
                }
              } else {
                for (int bi = 0; bi < B; ++bi) {
                  run_verify_slot(bi, probs_scratch);
                }
              }

              for (int bi = 0; bi < B; ++bi) {
                const auto& pl = plans[static_cast<size_t>(bi)];
                const int s = pl.slot_id;
                const auto& vr = vr_list[static_cast<size_t>(bi)];

                commits.push_back(axd::engine::BatchSpecCommit{s, pl.chain.data(), vr.accepted_count});
                if (!df_reqs.empty() && df_synced[static_cast<size_t>(s)] && s < df_max_slots && vr.accepted_count > 0) {
                  for (int j = 0; j < vr.accepted_count; ++j) {
                    tap_ingests.push_back(axd::spec::BatchTapIngestItem{s, pl.row_off + j, pl.base_pos + j});
                  }
                } else {
                  df_synced[static_cast<size_t>(s)] = 0;
                }
                if (grammar) g_states[static_cast<size_t>(s)] = vr.final_g_state;
                br.slot_rounds += 1;
                br.slot_accepted += static_cast<uint64_t>(vr.emitted_tokens.size());
                for (int32_t tk : vr.emitted_tokens) {
                  gen_toks[static_cast<size_t>(s)].push_back(tk);
                  suffix_drafters[static_cast<size_t>(s)].append(tk);
                  br.total_gen_toks += 1;
                }
                if (vr.hit_stop || static_cast<int>(gen_toks[static_cast<size_t>(s)].size()) >= lim_toks) {
                  done[static_cast<size_t>(s)] = 1;
                } else if (!vr.emitted_tokens.empty()) {
                  next_tok[static_cast<size_t>(s)] = vr.emitted_tokens.back();
                }
              }
              target_eng.commit_batch_spec(commits);
              if (!tap_ingests.empty() && dflash_eng) {
                dflash_eng->ingest_batch_taps(target_eng.tap_buffer_bf16(), tap_ingests, /*sync_after=*/true);
              }
              continue;
            }

            items.clear();
            for (int s : active_slots) {
              items.push_back(axd::engine::BatchDecodeItem{s, next_tok[static_cast<size_t>(s)]});
              df_synced[static_cast<size_t>(s)] = 0;
            }
            target_eng.decode_batch(items, argmax_out.data(), need_logits ? logits_buf.data() : nullptr);
            br.steps += 1;
            for (size_t bi = 0; bi < items.size(); ++bi) {
              const int s = items[bi].slot_id;
              int32_t tk = argmax_out[bi];
              if (need_logits) {
                float* row_l = logits_buf.data() + bi * static_cast<size_t>(V);
                tk = axd::spec::sample_token_from_logits(
                    row_l, V, sp, batch_prompts[static_cast<size_t>(s)], gen_toks[static_cast<size_t>(s)],
                    grammar.get(), grammar ? &g_states[static_cast<size_t>(s)] : nullptr,
                    rngs[static_cast<size_t>(s)], probs_scratch);
              }
              gen_toks[static_cast<size_t>(s)].push_back(tk);
              suffix_drafters[static_cast<size_t>(s)].append(tk);
              br.total_gen_toks += 1;
              br.slot_rounds += 1;
              br.slot_accepted += 1;
              if (is_stop_id(tk) || static_cast<int>(gen_toks[static_cast<size_t>(s)].size()) >= lim_toks) {
                done[static_cast<size_t>(s)] = 1;
              } else {
                if (grammar) g_states[static_cast<size_t>(s)] = grammar->advance(g_states[static_cast<size_t>(s)], tk);
                next_tok[static_cast<size_t>(s)] = tk;
              }
            }
          }
          const auto td1 = std::chrono::steady_clock::now();
          br.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
          br.slot0_tokens = std::move(gen_toks[0]);
          return br;
        };

        if (reps > 1) {
          (void)run_one_batch(std::min(12, batch_max_toks), 999);
        }
        BatchRunStats best_br;
        double best_agg = -1.0;
        for (int r = 0; r < reps; ++r) {
          cooldown_gpus(gpu_pci_ids, devices, cooldown_temp, cooldown_sec, c.label.c_str());
          auto br = run_one_batch(batch_max_toks, 42 + static_cast<uint64_t>(r));
          if (br.agg_tok_s() > best_agg) {
            best_agg = br.agg_tok_s();
            best_br = std::move(br);
          }
        }
        const double agg_tps = best_br.agg_tok_s();
        const double per_user_tps = agg_tps / static_cast<double>(C);
        const double itl_ms = best_br.steps > 0 ? (best_br.decode_ms / static_cast<double>(best_br.steps)) : 0.0;
        const auto kps = target_eng.kv_pool_stats();
        const char* kv_str = (kv_fmt == 2) ? "Q4-FWHT" : ((kv_fmt == 1) ? "INT8" : "FP16");
        const char* spec_str = best_br.used_dflash ? "DFlash2" : (best_br.used_suffix ? "Suffix" : "AR");
        std::string preview = tok.decode(best_br.slot0_tokens, true);
        if (preview.size() > 240) preview = preview.substr(0, 240) + "...";
        std::printf("\n--- Slot 0 Preview [C=%d | %s | KV=%s | Spec=%s] ---\n%s\n--------------\n",
                    C, c.label.c_str(), kv_str, spec_str, preview.c_str());
        std::printf("[BATCH RESULT] case=%s | C=%d | KV=%s | Spec=%s | E[tau]=%.2f | T=%.1f | prefill=%d tok (reused=%d) in %.2f ms (%.1f tok/s) | "
                    "decode_best_of_%d=%d tok in %.2f ms -> agg=%.2f tok/s | per_user=%.2f tok/s | ITL=%.2f ms/step | "
                    "kv_pool=%d/%d blks (shared=%d)\n",
                    c.label.c_str(), C, kv_str, spec_str, best_br.mean_tau(), temp,
                    best_br.total_prompt_toks, best_br.total_reused_toks, best_br.prefill_ms,
                    best_br.prefill_ms > 0.0 ? ((best_br.total_prompt_toks - best_br.total_reused_toks) * 1000.0 / best_br.prefill_ms) : 0.0,
                    reps, best_br.total_gen_toks, best_br.decode_ms, agg_tps, per_user_tps, itl_ms,
                    kps.allocated_blocks, kps.total_blocks, kps.shared_blocks);
        continue;
      }

      axd::spec::SpecConfig scfg;
      scfg.window_size = (drafter_arg == "none") ? 1 : spec_m;
      scfg.temperature = temp;
      const bool active_relax = (!no_relax) && (temp <= 0.0f) && (!grammar) && (drafter_arg != "none") && (relax_r > 0.0f || relax_r_prose > 0.0f);
      scfg.relax_r = active_relax ? relax_r : 0.0f;
      scfg.relax_r_prose = active_relax ? relax_r_prose : 0.0f;
      scfg.adaptive_relax = true;
      scfg.extra_eos_ids = extra_eos;
      scfg.grammar = grammar.get();
      scfg.tokenizer = &tok;
      scfg.mm_spans = mm_spans;
      scfg.block_mm_tags = block_mm_tags;

      if (reps > 1) {
        scfg.seed = 999;
        (void)axd::spec::generate_speculative(
            target_eng, draft_eng.get(), prompt_ids, std::min(16, eff_max_tokens), tok.eos_id(), scfg, dflash_eng.get());
      }

      axd::spec::SpecResult best_res;
      double best_tps = -1.0;
      for (int r = 0; r < reps; ++r) {
        cooldown_gpus(gpu_pci_ids, devices, cooldown_temp, cooldown_sec, c.label.c_str());
        scfg.seed = 42 + static_cast<uint64_t>(r);
        auto res = axd::spec::generate_speculative(
            target_eng, draft_eng.get(), prompt_ids, eff_max_tokens, tok.eos_id(), scfg, dflash_eng.get());
        if (res.tok_per_sec() > best_tps) {
          best_tps = res.tok_per_sec();
          best_res = std::move(res);
        }
      }

      std::string decoded;
      std::string reasoning_decoded;
      if (muse_chat_active) {
        const auto init_st = muse_forced_user_prefill
                                 ? axd::server::MuseStreamParser::State::BodyUser
                                 : axd::server::MuseStreamParser::State::HeaderAccum;
        axd::server::MuseStreamParser parser(tok, init_st,
                                             tok.find_special_token_id("<|start|>"),
                                             tok.find_special_token_id("<|message|>"),
                                             tok.find_special_token_id("<|eom|>"),
                                             tok.find_special_token_id("<|eot|>"));
        for (int32_t tid : best_res.tokens) {
          auto st_out = parser.push(tid);
          reasoning_decoded += st_out.reasoning_delta;
          decoded += st_out.content_delta;
          if (st_out.hit_foreign_turn_header) break;
        }
        auto fl = parser.flush(!best_res.hit_stop_token && !best_res.stopped_by_callback);
        reasoning_decoded += fl.reasoning_delta;
        decoded += fl.content_delta;
      } else {
        decoded = tok.decode(best_res.tokens, true);
      }
      bool schema_prefix_ok = false;
      bool schema_complete_ok = false;
      if (grammar) {
        auto st = grammar->start_state();
        schema_prefix_ok = grammar->step_bytes(st, decoded);
        schema_complete_ok = schema_prefix_ok && grammar->can_end(st);
      }

      std::string lossless_str = (geglu_skip > 0.0) ? "geglu-sparse-60%" : "yes";
      if (geglu_skip <= 0.0 && active_relax) {
        char rb[96];
        std::snprintf(rb, sizeof(rb), "relaxed(R=%.2f/%.2f,rel=%llu)",
                      scfg.relax_r, scfg.relax_r_prose,
                      static_cast<unsigned long long>(best_res.relaxed_accepts));
        lossless_str = rb;
      }
      if (!reasoning_decoded.empty()) {
        std::printf("\n--- Thinking [%s | T=%.1f] ---\n%s\n", c.label.c_str(), temp, reasoning_decoded.c_str());
      }
      std::printf("\n--- Output [%s | T=%.1f | guided=%s] ---\n%s\n--------------\n",
                  c.label.c_str(), temp, grammar ? "yes" : "no", decoded.c_str());
      std::printf("[RESULT] case=%s | route=%s | T=%.1f | guided=%s%s | prefill=%zu tok / %.2f ms (%.1f tok/s) | decode_best_of_%d=%zu tok / %.2f ms (%.2f tok/s) | E[tau]=%.2f (%llu rounds, draft=%.1f ms, sfx_byp=%llu, xw=%.1f ms, cpu=%.1f ms) | lossless=%s\n",
                  c.label.c_str(), route_tag.c_str(), temp,
                  grammar ? "yes" : "no",
                  grammar ? (schema_complete_ok ? "(valid-complete)" : (schema_prefix_ok ? "(valid-prefix)" : "(INVALID)")) : "",
                  prompt_ids.size(), best_res.prefill_ms,
                  best_res.prefill_ms > 0.0 ? (prompt_ids.size() * 1000.0 / best_res.prefill_ms) : 0.0,
                  reps, best_res.tokens.size(), best_res.gen_ms, best_res.tok_per_sec(),
                  best_res.mean_tau(), static_cast<unsigned long long>(best_res.rounds),
                  best_res.draft_ms,
                  static_cast<unsigned long long>(best_res.suffix_bypasses),
                  target_eng.stats().last_step_xwait_ms,
                  target_eng.stats().last_step_cpu_ms,
                  lossless_str.c_str());
    }
  }
  return 0;
}

std::atomic<axd::server::OpenAIServer*> g_active_server{nullptr};
void handle_shutdown_signal(int) {
  if (auto* s = g_active_server.load(std::memory_order_acquire)) s->request_stop();
}
#if defined(_WIN32)
BOOL WINAPI handle_win_ctrl(DWORD ctrl_type) {
  if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
    if (auto* s = g_active_server.load(std::memory_order_acquire)) s->request_stop();
    return TRUE;
  }
  return FALSE;
}
#endif

// Owns all loaded model/GPU objects for both Early-Bind Async Startup and Router Mode Dynamic Swap.
// Reverse destruction frees vision -> dflash -> companion -> target -> lora -> tok cleanly!
struct OwnedServerModelBundle {
  std::unique_ptr<axd::tok::Tokenizer> tok;
  std::unique_ptr<axd::lora::LoraAdapterStack> lora_stack;
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng;
  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
};

struct ServeLoadParams {
  std::vector<int> devices;
  std::vector<float> tensor_split;
  axd::engine::TpLinkMode tp_link_mode = axd::engine::TpLinkMode::Auto;
  int threads = 0;
  int max_ctx = 32768;
  bool auto_ctx = true;
  int spec_m = 16;
  int64_t vram_margin_mb = -1;
  double geglu_skip = 0.0;
  int kv_fmt = 1;  // 0 = FP16, 1 = INT8, 2 = Q4-FWHT
  int kv_pool_tokens = 0;
  int max_slots_req = 0;
  int dflash_slots_req = 0;
  std::vector<std::string> lora_specs;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
};

axd::server::LoadedModelRuntime load_owned_server_bundle(
    const std::string& model_path,
    const std::string& drafter_arg,
    const std::string& mmproj_path,
    const std::string& model_id,
    const std::string& quant_hint,
    uint64_t file_size_bytes,
    const ServeLoadParams& lp) {
  auto bundle = std::make_shared<OwnedServerModelBundle>();
  auto mf_holder = std::make_unique<vx::gguf::ModelFiles>(
      vx::gguf::ModelFiles::open(vx::platform::utf8_path(model_path)));
  const auto bound = axd::model::bind_dense_gguf(*mf_holder);
  bundle->tok = std::make_unique<axd::tok::Tokenizer>(axd::tok::load_vocab_from_gguf(*mf_holder));

  const auto mm_budget = estimate_mmproj_vram_budget(mmproj_path, lp.vision_mode, lp.vision_vram_layers);
  bundle->lora_stack = load_cli_lora_stack(lp.lora_specs, bound.spec);
  const uint64_t lora_vram_tp1 = bundle->lora_stack ? bundle->lora_stack->estimate_vram_bytes(1, 512, &bound.spec) : 0ull;
  const uint64_t lora_vram_tp2 = bundle->lora_stack ? bundle->lora_stack->estimate_vram_bytes(2, 512, &bound.spec) : 0ull;
  const uint64_t lora_vram_tp4 = bundle->lora_stack ? bundle->lora_stack->estimate_vram_bytes(4, 512, &bound.spec) : 0ull;

  const int eff_spec_m = (drafter_arg == "none") ? 1 : lp.spec_m;
  int max_ctx = lp.auto_ctx ? 8192 : lp.max_ctx;

  axd::plan::PlanOptions base_popts;
  base_popts.max_context = max_ctx;
  base_popts.spec_window_m = eff_spec_m;
  base_popts.kv_fp8_or_q8 = (lp.kv_fmt == 1);
  base_popts.kv_q4_fwht = (lp.kv_fmt == 2);
  base_popts.kv_pool_tokens = lp.kv_pool_tokens;
  base_popts.mmproj_vram_bytes = mm_budget.mandatory_vram_bytes;
  base_popts.mmproj_optional_vram_bytes = mm_budget.optional_vram_bytes;
  base_popts.mmproj_offload_activation_bytes = mm_budget.offload_activation_bytes;
  base_popts.mmproj_post_engine_reserve_bytes = mm_budget.post_engine_reserve;
  base_popts.lora_vram_bytes = lora_vram_tp1;
  base_popts.vram_margin_mb_override = lp.vram_margin_mb;
  base_popts.cpu_geglu_skip_ratio = lp.geglu_skip;
  const int eff_req_slots_srv = (lp.max_slots_req > 0) ? std::clamp(lp.max_slots_req, 1, 32) : 1;
  const int eff_req_dflash_slots_srv =
      axd::plan::resolve_effective_dflash_slots(lp.max_slots_req, lp.dflash_slots_req, 1, /*allow_auto_slots=*/true);
  base_popts.max_slots = eff_req_slots_srv;

  const auto gtopo = resolve_gpu_topology_for_model(
      lp.devices, bound.spec, base_popts, drafter_arg, max_ctx, lp.tp_link_mode,
      lora_vram_tp2, eff_req_dflash_slots_srv, lora_vram_tp4, lp.tensor_split, "vxd serve", lp.auto_ctx, 0);
  const auto& devices = gtopo.devices;
  const auto& hw = gtopo.hw;
  const bool tp_p2p_active = gtopo.tp_p2p_active;
  const bool tp_nvlink = gtopo.tp_nvlink;
  const int device = devices[0];

  auto comp = prepare_companion_drafter(drafter_arg, devices, tp_p2p_active, max_ctx, eff_req_dflash_slots_srv);
  auto& draft_mf = comp.draft_mf;
  auto& draft_rw = comp.draft_rw;
  const bool use_dflash = comp.use_dflash;
  const bool dflash_tp2_active = comp.dflash_tp2_active;
  const bool use_companion = (draft_mf != nullptr);

  axd::plan::PlanOptions popts = base_popts;
  popts.drafter_vram_bytes = comp.drafter_vram_reserve;
  popts.drafter_loaded = use_companion;
  popts.tp_world = static_cast<int>(devices.size());
  popts.tp_nvlink = tp_nvlink;
  popts.tp_rank_share = gtopo.tp_rank_share;
  popts.lora_vram_bytes = bundle->lora_stack ? bundle->lora_stack->estimate_vram_bytes(popts.tp_world, 512, &bound.spec) : 0ull;
  popts.tp_keep_full_head_on_rank0 = (devices.size() > 1) && use_dflash && !dflash_tp2_active;

  if (lp.auto_ctx) {
    auto drafter_for_ctx = [&](int cand_ctx) -> uint64_t {
      return estimate_drafter_vram_for_ctx(comp, cand_ctx, eff_req_dflash_slots_srv);
    };
    const int tp2_probe_slots = (lp.max_slots_req > 0) ? lp.max_slots_req : 1;
    auto tp2_ctx_share = [&](int cand_ctx) -> double {
      if (devices.size() != 2 || devices[0] == devices[1]) return 0.5;
      const uint64_t df_v = drafter_for_ctx(cand_ctx);
      const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
          df_v, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
      const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(df_v, dflash_tp2_active, popts.lora_vram_bytes);
      return static_cast<double>(evaluate_tp2_split_for_topology(
                                     gtopo, bound.spec, cand_ctx, lp.kv_fmt, tp2_probe_slots, lp.kv_pool_tokens, lp.tensor_split,
                                     g0_ex, g1_ex, popts.tp_keep_full_head_on_rank0)
                                     .ratio0);
    };
    auto tp2_ctx_fits = [&](int cand_ctx) -> bool {
      if (devices.size() != 2 || devices[0] == devices[1]) return true;
      const uint64_t df_v = drafter_for_ctx(cand_ctx);
      const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
          df_v, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
      const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(df_v, dflash_tp2_active, popts.lora_vram_bytes);
      return tp2_candidate_fits_both_ranks(
          gtopo, bound.spec, popts, cand_ctx, lp.kv_fmt, tp2_probe_slots, lp.kv_pool_tokens, lp.tensor_split,
          df_v, g0_ex, g1_ex, dflash_tp2_active);
    };
    max_ctx = axd::plan::recommend_auto_context_length(
        bound.spec, hw, popts, drafter_for_ctx, 32768, tp2_ctx_fits, 0, tp2_ctx_share);
    popts.max_context = max_ctx;
    if (use_dflash && draft_mf) {
      comp.dflash_kv_per_slot_bytes = axd::spec::estimate_dflash_kv_per_slot_bytes(*draft_mf, max_ctx, comp.dflash_tp_world);
      const uint64_t vram_1 = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, comp.dflash_tp_world, 1);
      comp.dflash_base_vram_bytes = (vram_1 > comp.dflash_kv_per_slot_bytes)
                                        ? (vram_1 - comp.dflash_kv_per_slot_bytes)
                                        : 0ull;
      comp.drafter_vram_reserve = estimate_drafter_vram_for_ctx(comp, max_ctx, eff_req_dflash_slots_srv);
      popts.drafter_vram_bytes = comp.drafter_vram_reserve;
    }
    std::printf("[CTX] Auto-selected --ctx %d for '%s' on %s (kv=%s)\n",
                max_ctx, model_id.c_str(), hw.gpu_name.c_str(),
                (lp.kv_fmt == 2) ? "q4_fwht" : ((lp.kv_fmt == 1) ? "int8" : "fp16"));
  }

  auto tp_slot_share_srv = [&](int cand_slots, int cand_df_slots) -> double {
    if (devices.size() != 2 || devices[0] == devices[1]) return 0.5;
    const uint64_t df_v =
        (use_dflash && draft_mf && cand_df_slots > 0)
            ? axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, comp.dflash_tp_world, cand_df_slots)
            : comp.drafter_vram_reserve;
    const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
        df_v, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
    const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(df_v, dflash_tp2_active, popts.lora_vram_bytes);
    return static_cast<double>(evaluate_tp2_split_for_topology(
                                   gtopo, bound.spec, max_ctx, lp.kv_fmt, cand_slots, lp.kv_pool_tokens, lp.tensor_split,
                                   g0_ex, g1_ex, popts.tp_keep_full_head_on_rank0)
                                   .ratio0);
  };
  auto tp_slot_fit_check_srv = [&](int cand_slots, int cand_df_slots) -> bool {
    if (devices.size() != 2 || devices[0] == devices[1]) return true;
    const uint64_t df_v =
        (use_dflash && draft_mf && cand_df_slots > 0)
            ? axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, comp.dflash_tp_world, cand_df_slots)
            : comp.drafter_vram_reserve;
    const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
        df_v, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
    const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(df_v, dflash_tp2_active, popts.lora_vram_bytes);
    return tp2_candidate_fits_both_ranks(
        gtopo, bound.spec, popts, max_ctx, lp.kv_fmt, cand_slots, lp.kv_pool_tokens, lp.tensor_split,
        df_v, g0_ex, g1_ex, dflash_tp2_active);
  };
  if (devices.size() == 2 && devices[0] != devices[1]) {
    const int probe_sl = (lp.max_slots_req > 0) ? lp.max_slots_req : 1;
    const double pr0 = tp_slot_share_srv(probe_sl, eff_req_dflash_slots_srv);
    if (std::abs(pr0 - 0.5) > 0.01) {
      popts.tp_rank_share = pr0;
    }
  }
  const auto srv_topo = axd::plan::build_serving_topology_plan(
      bound.spec, hw, popts, lp.max_slots_req, lp.dflash_slots_req,
      use_dflash, comp.dflash_base_vram_bytes, comp.dflash_kv_per_slot_bytes, tp_p2p_active,
      tp_slot_fit_check_srv, tp_slot_share_srv);
  const int eff_slots = srv_topo.max_slots;
  const int eff_dflash_slots = use_dflash ? std::max(1, srv_topo.dflash_slots) : 0;
  const uint64_t drafter_vram_reserve =
      (use_dflash && draft_mf)
          ? axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, comp.dflash_tp_world, eff_dflash_slots)
          : comp.drafter_vram_reserve;
  popts.max_slots = eff_slots;
  popts.drafter_vram_bytes = drafter_vram_reserve;
  axd::plan::Tp2SplitDecision final_tp2_dec_srv{};
  if (devices.size() == 2) {
    const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
        drafter_vram_reserve, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
    const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(
        drafter_vram_reserve, dflash_tp2_active, popts.lora_vram_bytes);
    final_tp2_dec_srv = validate_tp2_fit_or_fail(gtopo, bound.spec, max_ctx, lp.kv_fmt, eff_slots, lp.kv_pool_tokens, lp.tensor_split,
                                                 g0_ex, g1_ex, popts.tp_keep_full_head_on_rank0, "vxd serve");
  }
  const auto splan = build_and_validate_final_split_plan(
      gtopo, bound.spec, popts, final_tp2_dec_srv, lp.tensor_split, dflash_tp2_active, "vxd serve");
  std::printf("[TOPOLOGY] %s | %s\n", gtopo.sel.reason.c_str(), srv_topo.summary.c_str());
  const std::string plan_txt = axd::plan::format_split_plan(bound.spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  if (devices.size() > 1) {
    ecfg.tp_devices = devices;
    ecfg.tensor_split = lp.tensor_split;
    ecfg.tp_link_mode = lp.tp_link_mode;
    ecfg.tp_force_host_link = (lp.tp_link_mode == axd::engine::TpLinkMode::Host);
    ecfg.keep_full_head_on_rank0 = use_dflash && !dflash_tp2_active;
    ecfg.keep_full_head_if_no_p2p = use_dflash;
    if (devices.size() == 2) {
      ecfg.tp2_dflash_sharded = dflash_tp2_active;
      ecfg.tp2_rank1_extra_vram_bytes = axd::plan::compute_tp2_rank1_extra_vram_bytes(
          drafter_vram_reserve, dflash_tp2_active, popts.lora_vram_bytes);
      ecfg.tp2_rank1_extra_vram_explicit = true;
    }
  }
  ecfg.max_context = max_ctx;
  ecfg.max_slots = eff_slots;
  ecfg.kv_format_override = lp.kv_fmt;
  ecfg.kv_pool_tokens = lp.kv_pool_tokens;
  ecfg.lora_stack = bundle->lora_stack.get();
  ecfg.cpu_threads = lp.threads;
  ecfg.reserved_vram_after_engine = mm_budget.post_engine_reserve;
  if (const char* ef = std::getenv("VXD_EXACT_FP32"); ef && *ef && std::atoi(ef) != 0) {
    ecfg.exact_fp32_fitq = true;
  }
  {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, bound);
    bundle->target_eng = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
  }
  mf_holder.reset();
  auto& target_eng = *bundle->target_eng;
  const auto t_load1 = std::chrono::steady_clock::now();
  std::printf("[ENGINE] Ready '%s' in %.2f s (pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
              model_id.c_str(),
              std::chrono::duration<double>(t_load1 - t_load0).count(),
              target_eng.stats().pf_pinned_layers, bound.spec.n_layer,
              target_eng.stats().unpacked_i8_layers, bound.spec.n_layer);

  if (use_dflash && draft_mf) {
    const auto td0 = std::chrono::steady_clock::now();
    bundle->dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*draft_mf, target_eng, device, max_ctx, eff_dflash_slots);
    draft_mf.reset();
    const auto td1 = std::chrono::steady_clock::now();
    std::printf("[DFLASH] Ready '%s' (%dL, B=%d, slots=%d, TP=%d%s, mask=%d, reserve=%.1f MiB/GPU) in %.2f s\n",
                bundle->dflash_eng->spec().name.c_str(),
                bundle->dflash_eng->spec().n_layer,
                bundle->dflash_eng->block_size(),
                bundle->dflash_eng->max_slots(),
                bundle->dflash_eng->tp_world(),
                bundle->dflash_eng->tp_world() > 1 ? (tp_nvlink ? " NVLink" : " P2P") : "",
                bundle->dflash_eng->spec().mask_token_id,
                drafter_vram_reserve / 1048576.0,
                std::chrono::duration<double>(td1 - td0).count());
  } else if (use_companion && draft_rw) {
    bundle->draft_eng = create_companion_drafter_engine(*draft_rw, hw, target_eng.split_plan(), ecfg, max_ctx, lp.kv_fmt);
    draft_rw.reset();
    draft_mf.reset();
  }

  if (!mmproj_path.empty()) {
    if (bound.spec.family != axd::model::Family::MuseGlimmer) {
      vx::fail("vxd serve: --mmproj vision encoder requires a Muse-Glimmer model (got family '{}')",
               axd::model::family_name(bound.spec.family));
    }
    const auto tv0 = std::chrono::steady_clock::now();
    auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = device;
    vcfg.offload_mode = lp.vision_mode;
    vcfg.explicit_vram_layers = lp.vision_vram_layers;
    bundle->vision_eng = std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
    if (bundle->vision_eng->spec().text_hidden_size != bound.spec.n_embd) {
      vx::fail("vxd serve: --mmproj text_hidden_size ({}) != model n_embd ({})",
               bundle->vision_eng->spec().text_hidden_size, bound.spec.n_embd);
    }
    const auto tv1 = std::chrono::steady_clock::now();
    std::printf("%s (%.2f s)\n", bundle->vision_eng->format_summary().c_str(),
                std::chrono::duration<double>(tv1 - tv0).count());
  }

  axd::server::LoadedModelRuntime rt;
  rt.model_id = model_id;
  rt.target = bundle->target_eng.get();
  rt.companion_drafter = bundle->draft_eng.get();
  rt.dflash_drafter = bundle->dflash_eng.get();
  rt.vision_encoder = bundle->vision_eng.get();
  rt.tokenizer = bundle->tok.get();
  rt.max_context = max_ctx;
  rt.default_spec_window = eff_spec_m;
  rt.quant_hint = quant_hint;
  rt.size_bytes = file_size_bytes > 0 ? file_size_bytes : bound.spec.total_model_bytes();
  rt.vram_bytes = splan.total_vram_used_bytes;
  rt.batch_spec_m_cap = srv_topo.batch_spec_m_cap;
  rt.enable_batched_spec = ((drafter_arg != "none") && (eff_spec_m > 1) && srv_topo.use_batched_spec) ? 1 : 0;
  rt.owner_keepalive = std::move(bundle);
  return rt;
}

int cmd_serve(int argc, char** argv) {
  std::string config_path;
  if (const char* ec = getenv_nonempty("VXD_CONFIG")) config_path = ec;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: vxd serve [<model.gguf|dir|hf:org/repo>] [options]\n"
          "  Model & Router Mode:\n"
          "    --model <path|dir|hf:...>    Primary model GGUF, directory bundle, or HuggingFace repo\n"
          "    --alias / --model-id <name>  Public API model identifier\n"
          "    --drafter <path|suffix|none> Speculative drafter (auto-discovered in dir unless --no-drafter)\n"
          "    --no-drafter                 Disable DFlash/companion drafter\n"
          "    --mmproj <vision.gguf>       Vision projector (auto-discovered in dir unless --no-vision)\n"
          "    --no-vision                  Disable Vision encoder\n"
          "    --lora <adapter.gguf[:scale]> Runtime LoRA adapter(s)\n"
          "    --models-dir <dir>           Router Mode: discover & hot-swap models on demand (repeatable)\n"
          "    --models-max <N>             Max resident models in Router Mode (default: 1)\n"
          "    --config <file.toml|.json>   Load defaults from config file (CLI flags override, env: VXD_CONFIG)\n"
          "  Server & Security:\n"
          "    --host <addr>                Listen address (default: 127.0.0.1, env: VXD_HOST)\n"
          "    --port <port>                Listen port (default: 8080, env: VXD_PORT)\n"
          "    --api-key <key>              Require Bearer or x-api-key auth (env: VXD_API_KEY)\n"
          "    --cors-origin <origin>       Access-Control-Allow-Origin header (env: VXD_CORS_ORIGIN)\n"
          "    --allow-local-images         Permit local filesystem image URLs in API requests\n"
          "    --allow-remote-images        Permit remote HTTP(S) image fetches in API requests\n"
          "  Engine & Multi-GPU:\n"
          "    --ctx <auto|N>               Context length (default: auto up to 32768, env: VXD_CTX)\n"
          "    --max-slots <auto|1..32>     Concurrent continuous-batching slots (aliases: --parallel, --concurrency)\n"
          "    --dflash-slots <auto|off|N>  Multi-slot DFlash-2 concurrency\n"
          "    --kv-q8|--kv-q4|--kv-f16     KV cache quantization (--kv-pool-tokens <N>, --chunked-prefill 512)\n"
          "    --device 0 | --devices 0,1 [--tensor-split auto|75,25] [--tp-link auto|p2p|host]\n"
          "  Protocols served simultaneously: OpenAI (/v1/chat/completions, /v1/responses, /v1/completions,\n"
          "    /v1/embeddings), Anthropic (/v1/messages), Ollama (/api/chat, /api/generate, /api/tags),\n"
          "    Ops (/health 503->200, /props, /slots, /metrics), and KO/EN WebUI (/).\n");
      return 0;
    }
    if (a == "--config" && i + 1 < argc) config_path = argv[++i];
  }

  std::string model_path;
  std::string drafter_arg = "suffix";
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  std::vector<std::filesystem::path> models_dirs;
  axd::server::ServerConfig srv_cfg;
  srv_cfg.host = "127.0.0.1";
  srv_cfg.port = 8080;
  srv_cfg.model_id.clear();
  // Default `vxd serve` to 100% lossless decoding unless `--relax` is explicitly requested.
  srv_cfg.default_relax_r = 0.0f;
  srv_cfg.default_relax_r_prose = 0.0f;
  bool no_relax = false;
  bool explicit_relax_prose = false;
  int port_int = 8080;
  ServeLoadParams lp;
  lp.max_ctx = 32768;
  lp.auto_ctx = true;  // Default `--ctx auto`!
  std::string tp_link = "auto";
  bool tensor_split_auto = true;

  // 1. Load optional config file (.json / .toml):
  if (!config_path.empty()) {
    const auto kv = axd::cli::load_vxd_config_file(vx::platform::utf8_path(config_path));
    auto get_k = [&](const char* k) -> std::string {
      auto it = kv.find(k);
      return (it != kv.end()) ? it->second : std::string();
    };
    if (auto v = get_k("model"); !v.empty()) model_path = v;
    if (auto v = get_k("drafter"); !v.empty()) { drafter_arg = v; explicit_drafter = true; }
    if (auto v = get_k("no_drafter"); v == "true" || v == "1") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    if (auto v = get_k("mmproj"); !v.empty()) { mmproj_path = v; explicit_mmproj = true; }
    if (auto v = get_k("no_vision"); v == "true" || v == "1") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    if (auto v = get_k("host"); !v.empty()) srv_cfg.host = v;
    if (auto v = get_k("port"); !v.empty()) port_int = axd::cli::parse_int_flag(v, "config:port", 1, 65535);
    if (auto v = get_k("alias"); !v.empty()) srv_cfg.model_id = v;
    if (auto v = get_k("model_id"); !v.empty()) srv_cfg.model_id = v;
    if (auto v = get_k("api_key"); !v.empty()) srv_cfg.api_key = v;
    if (auto v = get_k("cors_origin"); !v.empty()) srv_cfg.cors_origin = v;
    if (auto v = get_k("ctx"); !v.empty()) lp.max_ctx = axd::cli::parse_ctx_flag(v, "config:ctx", lp.auto_ctx);
    if (auto v = get_k("max_slots"); !v.empty()) lp.max_slots_req = parse_max_slots_arg(v, "config:max_slots");
    if (auto v = get_k("parallel"); !v.empty()) lp.max_slots_req = parse_max_slots_arg(v, "config:parallel");
    if (auto v = get_k("kv_mode"); !v.empty()) {
      if (v == "q4" || v == "q4_fwht") lp.kv_fmt = 2;
      else if (v == "f16" || v == "fp16") lp.kv_fmt = 0;
      else lp.kv_fmt = 1;
    }
    if (auto v = get_k("devices"); !v.empty()) lp.devices = parse_device_list(v, "config:devices");
    if (auto v = get_k("tensor_split"); !v.empty()) lp.tensor_split = axd::cli::parse_tensor_split_flag(v, tensor_split_auto);
    if (auto v = get_k("tp_link"); !v.empty()) tp_link = v;
    if (auto v = get_k("models_dir"); !v.empty()) models_dirs.push_back(vx::platform::utf8_path(v));
  }

  // 2. Standard environment variables (override config file; CLI flags override env):
  if (const char* v = getenv_nonempty("VXD_MODEL")) model_path = v;
  if (const char* v = getenv_nonempty("VXD_HOST")) srv_cfg.host = v;
  if (const char* v = getenv_nonempty("VXD_PORT")) port_int = axd::cli::parse_int_flag(v, "VXD_PORT", 1, 65535);
  if (const char* v = getenv_nonempty("VXD_API_KEY")) srv_cfg.api_key = v;
  if (const char* v = getenv_nonempty("VXD_CORS_ORIGIN")) srv_cfg.cors_origin = v;
  if (const char* v = getenv_nonempty("VXD_CTX")) lp.max_ctx = axd::cli::parse_ctx_flag(v, "VXD_CTX", lp.auto_ctx);
  if (const char* v = getenv_nonempty("VXD_MODELS_DIR")) models_dirs.push_back(vx::platform::utf8_path(v));

  // 3. Parse CLI arguments (highest priority):
  bool cli_positional_model_seen = false;
  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--config") { (void)next(); }
    else if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") { drafter_arg = std::string(next()); no_drafter = (drafter_arg == "none"); explicit_drafter = true; }
    else if (a == "--no-drafter") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    else if (a == "--mmproj") { mmproj_path = std::string(next()); no_vision = mmproj_path.empty(); explicit_mmproj = true; }
    else if (a == "--no-vision") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    else if (a == "--models-dir") models_dirs.push_back(vx::platform::utf8_path(next()));
    else if (a == "--models-max") srv_cfg.models_max = axd::cli::parse_int_flag(next(), "--models-max", 1, 16);
    else if (a == "--vision-mode") lp.vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") {
      lp.vision_vram_layers = axd::cli::parse_int_flag(next(), "--vision-vram-layers", 0, 256);
    } else if (a == "--allow-local-images") srv_cfg.allow_local_images = true;
    else if (a == "--allow-remote-images") srv_cfg.allow_remote_images = true;
    else if (a == "--host") srv_cfg.host = std::string(next());
    else if (a == "--port") {
      port_int = axd::cli::parse_int_flag(next(), "--port", 1, 65535);
    } else if (a == "--model-id" || a == "--alias") srv_cfg.model_id = std::string(next());
    else if (a == "--api-key") srv_cfg.api_key = std::string(next());
    else if (a == "--cors-origin") srv_cfg.cors_origin = std::string(next());
    else if (a == "--ctx") {
      lp.max_ctx = axd::cli::parse_ctx_flag(next(), "--ctx", lp.auto_ctx);
    } else if (a == "--device" || a == "--devices") {
      lp.devices = parse_device_list(next(), a);
    } else if (a == "--tensor-split" || a == "--gpu-share") {
      lp.tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    } else if (a == "--tp-link") {
      tp_link = std::string(next());
      if (tp_link != "auto" && tp_link != "p2p" && tp_link != "pcie" && tp_link != "host") {
        vx::fail("vxd serve: --tp-link must be auto, p2p, pcie, or host (got '{}')", tp_link);
      }
    } else if (a == "--threads") {
      lp.threads = axd::cli::parse_int_flag(next(), "--threads", 0, 1024);
    } else if (a == "--spec-m") {
      lp.spec_m = axd::cli::parse_int_flag(next(), "--spec-m", 1, axd::engine::kMaxSpecWindow);
    } else if (a == "--max-slots" || a == "--parallel" || a == "--concurrency") {
      lp.max_slots_req = parse_max_slots_arg(next(), a);
    } else if (a == "--dflash-slots") {
      lp.dflash_slots_req = parse_dflash_slots_arg(next(), "--dflash-slots");
    } else if (a == "--kv-pool-tokens") {
      lp.kv_pool_tokens = axd::cli::parse_int_flag(next(), "--kv-pool-tokens", 0, 4194304);
    } else if (a == "--chunked-prefill" || a == "--prefill-chunk") {
      srv_cfg.chunked_prefill_size = axd::cli::parse_int_flag(next(), a, 64, 65536);
    } else if (a == "--lora") {
      lp.lora_specs.push_back(std::string(next()));
    } else if (a == "--vram-margin-mb") {
      lp.vram_margin_mb = vx::cli::parse_strict_i64(next(), "--vram-margin-mb");
      if (lp.vram_margin_mb < 0) vx::fail("vxd serve: --vram-margin-mb must be >= 0");
    } else if (a == "--relax") {
      srv_cfg.default_relax_r = static_cast<float>(vx::cli::parse_strict_double(next(), "--relax"));
      if (srv_cfg.default_relax_r <= 0.0f) {
        srv_cfg.default_relax_r = 0.0f;
        srv_cfg.default_relax_r_prose = 0.0f;
        no_relax = true;
      } else {
        no_relax = false;
      }
    } else if (a == "--relax-prose") {
      srv_cfg.default_relax_r_prose = static_cast<float>(vx::cli::parse_strict_double(next(), "--relax-prose"));
      explicit_relax_prose = true;
    } else if (a == "--no-relax") {
      no_relax = true;
      srv_cfg.default_relax_r = 0.0f;
      srv_cfg.default_relax_r_prose = 0.0f;
    } else if (a == "--geglu-skip") lp.geglu_skip = vx::cli::parse_strict_double(next(), "--geglu-skip");
    else if (a == "--kv-q8") lp.kv_fmt = 1;
    else if (a == "--kv-q4") lp.kv_fmt = 2;
    else if (a == "--kv-f16") lp.kv_fmt = 0;
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) {
      model_path = std::string(a);
      cli_positional_model_seen = true;
    } else {
      static const std::vector<std::string_view> kServeFlags = {
          "--model", "--alias", "--model-id", "--drafter", "--no-drafter", "--mmproj", "--no-vision",
          "--lora", "--models-dir", "--models-max", "--config", "--vision-mode", "--vision-vram-layers",
          "--allow-local-images", "--allow-remote-images", "--host", "--port", "--api-key",
          "--cors-origin", "--ctx", "--device", "--devices", "--tensor-split", "--gpu-share",
          "--tp-link", "--threads", "--spec-m", "--max-slots", "--parallel", "--concurrency",
          "--dflash-slots", "--kv-pool-tokens", "--chunked-prefill", "--prefill-chunk",
          "--vram-margin-mb", "--relax", "--relax-prose", "--no-relax", "--geglu-skip",
          "--kv-q8", "--kv-q4", "--kv-f16", "--help"};
      fail_unknown_flag("vxd serve", a, kServeFlags);
    }
  }
  (void)tensor_split_auto;
  if (const char* nr = std::getenv("VXD_NO_RELAX"); nr && *nr && std::atoi(nr) != 0) {
    no_relax = true;
    srv_cfg.default_relax_r = 0.0f;
    srv_cfg.default_relax_r_prose = 0.0f;
  }
  if (no_relax) {
    srv_cfg.default_relax_r = 0.0f;
    srv_cfg.default_relax_r_prose = 0.0f;
  } else if (!explicit_relax_prose && srv_cfg.default_relax_r <= 0.0f) {
    srv_cfg.default_relax_r_prose = 0.0f;
  }
  lp.tp_link_mode = resolve_tp_link_mode(tp_link, "vxd serve");
  if (srv_cfg.models_max != 1) {
    vx::fail("vxd serve: --models-max {} is not supported yet "
             "(Router Mode currently keeps 1 resident GPU model at a time with automatic VRAM drain/swap)",
             srv_cfg.models_max);
  }
  srv_cfg.port = static_cast<uint16_t>(port_int);
  srv_cfg.max_context = lp.auto_ctx ? 32768 : lp.max_ctx;
  srv_cfg.default_spec_window = (drafter_arg == "none") ? 1 : lp.spec_m;

  // Auto-enter Router Mode if zero model args given and local cache has downloaded models:
  if (model_path.empty() && models_dirs.empty()) {
    const auto cached = axd::cli::list_cached_bundles();
    if (!cached.empty()) {
      models_dirs.push_back(axd::cli::default_vxd_cache_dir());
    }
  }
  if (model_path.empty() && models_dirs.empty()) {
    vx::fail("vxd serve: specify a model path, directory, hf:org/repo, or --models-dir <dir> (or run `vxd pull hf:org/repo`)");
  }

  // Discover Router Mode catalog (if `--models-dir` active):
  std::vector<axd::cli::DiscoveredBundle> router_bundles;
  if (!models_dirs.empty()) {
    router_bundles = axd::cli::discover_all_models_in_dirs(models_dirs, 0);
    if (router_bundles.empty() && model_path.empty()) {
      vx::fail("vxd serve: no runnable GGUF bundles found in --models-dir");
    }
    srv_cfg.router_mode = true;
  }

  // Resolve primary model bundle (if provided):
  const std::string explicit_alias = srv_cfg.model_id;
  axd::cli::DiscoveredBundle primary_bundle;
  if (!model_path.empty()) {
    primary_bundle = resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, no_drafter,
                                             mmproj_path, explicit_mmproj, no_vision, /*avail_vram_bytes=*/0);
    if (srv_cfg.router_mode) {
      // P1-8: Match primary model against `--models-dir` catalog by OS canonical path FIRST so we reuse
      // its catalog ID and NEVER silently overwrite a different catalog model's ID!
      const std::string resolved_id =
          axd::cli::register_router_default_bundle(router_bundles, primary_bundle, explicit_alias);
      srv_cfg.model_id = resolved_id;
      primary_bundle.id = resolved_id;
    } else {
      if (srv_cfg.model_id.empty()) srv_cfg.model_id = primary_bundle.id;
      primary_bundle.id = srv_cfg.model_id;
    }
  } else if (!router_bundles.empty() && srv_cfg.model_id.empty()) {
    srv_cfg.model_id = router_bundles[0].id;
  }

  axd::server::OpenAIServer server(srv_cfg);

  // Populate Router Mode catalog & dynamic hot-swap loader (preserving explicit primary --drafter / --mmproj!).
  // In single-model mode (P1-9), ALSO register a reload loader for `srv_cfg.model_id` so `POST /v1/models/unload`
  // followed by `POST /v1/models/load` cleanly reloads the model instead of bricking the server!
  struct RouterEntry {
    axd::cli::DiscoveredBundle b;
    std::string drafter_arg;
    std::string mmproj_path;
  };
  auto bundle_map_sp = std::make_shared<std::unordered_map<std::string, RouterEntry>>();
  if (srv_cfg.router_mode) {
    std::vector<axd::server::ModelCatalogInfo> cat;
    for (const auto& rb : router_bundles) {
      const bool is_primary = (!model_path.empty() && rb.id == primary_bundle.id);
      axd::cli::DiscoveredBundle adj = rb;
      if (no_drafter) adj.drafter_path.clear();
      if (no_vision) adj.mmproj_path.clear();
      RouterEntry re;
      re.b = adj;
      re.drafter_arg = is_primary
                           ? drafter_arg
                           : (no_drafter ? std::string("none")
                                         : (adj.drafter_path.empty() ? std::string("suffix")
                                                                     : vx::platform::path_to_utf8(adj.drafter_path)));
      re.mmproj_path = is_primary
                           ? mmproj_path
                           : (no_vision ? std::string() : vx::platform::path_to_utf8(adj.mmproj_path));
      (*bundle_map_sp)[adj.id] = std::move(re);
      axd::server::ModelCatalogInfo mi;
      mi.id = adj.id;
      mi.family = adj.family;
      mi.quant = adj.quant_hint;
      mi.size_bytes = adj.main_bytes;
      mi.context_length = lp.auto_ctx ? 32768 : lp.max_ctx;
      mi.loaded = false;
      mi.has_vision = is_primary ? !mmproj_path.empty() : !adj.mmproj_path.empty();
      mi.has_drafter = is_primary
                           ? (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none")
                           : !adj.drafter_path.empty();
      if (is_primary) {
        cat.insert(cat.begin(), std::move(mi));
      } else {
        cat.push_back(std::move(mi));
      }
    }
    server.set_model_catalog(std::move(cat));
    server.set_model_loader([bundle_map_sp, lp](const std::string& req_id) {
      auto it = bundle_map_sp->find(req_id);
      if (it == bundle_map_sp->end()) vx::fail("Router Mode: unknown model '{}'", req_id);
      const auto& re = it->second;
      const std::string m_path = vx::platform::path_to_utf8(re.b.main_path);
      std::printf("[ROUTER] Loading model '%s' on demand...\n", req_id.c_str());
      return load_owned_server_bundle(m_path, re.drafter_arg, re.mmproj_path, re.b.id, re.b.quant_hint, re.b.main_bytes, lp);
    });
  } else if (!model_path.empty()) {
    axd::server::ModelCatalogInfo mi;
    mi.id = primary_bundle.id;
    mi.family = primary_bundle.family;
    mi.quant = primary_bundle.quant_hint;
    mi.size_bytes = primary_bundle.main_bytes;
    mi.context_length = lp.auto_ctx ? 32768 : lp.max_ctx;
    mi.loaded = false;
    mi.has_vision = !mmproj_path.empty();
    mi.has_drafter = (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none");
    server.set_model_catalog({std::move(mi)});
    RouterEntry single;
    single.b = primary_bundle;
    single.drafter_arg = drafter_arg;
    single.mmproj_path = mmproj_path;
    (*bundle_map_sp)[primary_bundle.id] = std::move(single);
    server.set_model_loader([bundle_map_sp, lp](const std::string& req_id) {
      auto it = bundle_map_sp->find(req_id);
      if (it == bundle_map_sp->end()) vx::fail("Unknown model '{}'", req_id);
      const auto& re = it->second;
      const std::string m_path = vx::platform::path_to_utf8(re.b.main_path);
      std::printf("[SERVER] Reloading model '%s'...\n", req_id.c_str());
      return load_owned_server_bundle(m_path, re.drafter_arg, re.mmproj_path, re.b.id, re.b.quant_hint, re.b.main_bytes, lp);
    });
  }

  // Bind HTTP socket EARLY so `/health` immediately answers `503 {"status":"loading"}` while weights load!
  if (!model_path.empty()) {
    server.set_loading_state(true, srv_cfg.model_id);
  }
  server.bind_listening_socket();

  g_active_server.store(&server, std::memory_order_release);
  auto prev_sigint = std::signal(SIGINT, handle_shutdown_signal);
#if defined(SIGTERM)
  auto prev_sigterm = std::signal(SIGTERM, handle_shutdown_signal);
#endif
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, TRUE);
#endif

  std::string async_load_error;
  std::thread loader_thread;
  if (!model_path.empty()) {
    loader_thread = std::thread([&]() {
      const bool ok = server.load_initial_runtime(
          srv_cfg.model_id,
          [&]() {
            return load_owned_server_bundle(
                model_path, drafter_arg, mmproj_path, srv_cfg.model_id,
                primary_bundle.quant_hint, primary_bundle.main_bytes, lp);
          },
          async_load_error);
      if (!ok) {
        if (srv_cfg.router_mode) {
          std::fprintf(stderr,
                       "[SERVER] Initial model '%s' failed to load (%s); Router Mode stays active for other models.\n",
                       srv_cfg.model_id.c_str(), async_load_error.c_str());
          async_load_error.clear();
        } else {
          server.request_stop();
        }
      }
    });
  }

  server.serve_forever();
  if (loader_thread.joinable()) loader_thread.join();

#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, FALSE);
#endif
  std::signal(SIGINT, prev_sigint);
#if defined(SIGTERM)
  std::signal(SIGTERM, prev_sigterm);
#endif
  g_active_server.store(nullptr, std::memory_order_release);
  if (!async_load_error.empty()) {
    vx::fail("{}", async_load_error);
  }
  return 0;
}

int cmd_chat(int argc, char** argv) {
  std::string model_path;
  std::string drafter_arg = "suffix";
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  bool allow_remote_images = false;
  std::string system_prompt;
  int max_ctx = 8192;
  bool auto_ctx = true;  // Default `--ctx auto` up to 32768!
  bool cli_positional_model_seen = false;
  if (const char* v = getenv_nonempty("VXD_CTX")) {
    max_ctx = axd::cli::parse_ctx_flag(v, "VXD_CTX", auto_ctx);
  }
  int max_tokens = 1024;
  float temp = 0.7f;
  std::vector<int> devices;  // Empty -> auto-select optimal 1-GPU or 2-GPU NVLink/P2P topology!
  std::vector<float> tensor_split;
  bool tensor_split_auto = true;
  std::string tp_link = "auto";
  int threads = 0;
  int spec_m = 16;
  int64_t vram_margin_mb = -1;
  double geglu_skip = 0.0;
  float relax_r = 0.0f;
  float relax_r_prose = 0.0f;
  int kv_fmt = 1;  // 0 = FP16, 1 = INT8, 2 = Q4-FWHT
  std::string reasoning_effort = "auto";
  std::vector<std::string> lora_specs;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: vxd chat [<model.gguf|dir|hf:org/repo>] [options]\n"
          "  --model <path|dir|hf:...>    Primary GGUF, directory bundle, or HuggingFace repo\n"
          "  --drafter <path|suffix|none> Speculative drafter (auto-discovered unless --no-drafter)\n"
          "  --no-drafter                 Disable DFlash/companion drafter\n"
          "  --mmproj <vision.gguf>       Vision projector (auto-discovered unless --no-vision)\n"
          "  --no-vision                  Disable Vision encoder\n"
          "  --system \"...\"               Initial system prompt\n"
          "  --ctx <auto|N>               Context length (default: auto up to 32768)\n"
          "  --max-tokens <N>             Max generated tokens per turn (default: 1024)\n"
          "  --temp <f>                   Sampling temperature (default: 0.7)\n"
          "  --devices <auto|0|0,1>       GPU selection (--tensor-split auto|75,25, --tp-link auto|p2p|host)\n"
          "  --kv-q8|--kv-q4|--kv-f16     KV cache quantization\n");
      return 0;
    }
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") { drafter_arg = std::string(next()); no_drafter = (drafter_arg == "none"); explicit_drafter = true; }
    else if (a == "--no-drafter") { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    else if (a == "--mmproj") { mmproj_path = std::string(next()); no_vision = mmproj_path.empty(); explicit_mmproj = true; }
    else if (a == "--no-vision") { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") {
      vision_vram_layers = vx::cli::parse_strict_int(next(), "--vision-vram-layers");
      if (vision_vram_layers < 0) vx::fail("vxd chat: --vision-vram-layers must be >= 0");
    } else if (a == "--allow-remote-images") allow_remote_images = true;
    else if (a == "--system") system_prompt = std::string(next());
    else if (a == "--ctx") {
      max_ctx = axd::cli::parse_ctx_flag(next(), "--ctx", auto_ctx);
    } else if (a == "--max-tokens") {
      max_tokens = vx::cli::parse_strict_int(next(), "--max-tokens");
      if (max_tokens < 1) vx::fail("vxd chat: --max-tokens must be >= 1");
    } else if (a == "--temp") {
      temp = static_cast<float>(vx::cli::parse_strict_double(next(), "--temp"));
      if (temp < 0.0f) vx::fail("vxd chat: --temp must be >= 0");
    } else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (a == "--device" || a == "--devices") devices = parse_device_list(next(), a);
    else if (a == "--tensor-split" || a == "--gpu-share") {
      tensor_split = axd::cli::parse_tensor_split_flag(next(), tensor_split_auto);
    } else if (a == "--tp-link") tp_link = std::string(next());
    else if (a == "--threads") threads = vx::cli::parse_strict_int(next(), "--threads");
    else if (a == "--spec-m") {
      spec_m = vx::cli::parse_strict_int(next(), "--spec-m");
      if (spec_m < 1 || spec_m > axd::engine::kMaxSpecWindow) vx::fail("vxd chat: --spec-m out of range");
    } else if (a == "--vram-margin-mb") vram_margin_mb = vx::cli::parse_strict_i64(next(), "--vram-margin-mb");
    else if (a == "--geglu-skip") geglu_skip = vx::cli::parse_strict_double(next(), "--geglu-skip");
    else if (a == "--relax") relax_r = static_cast<float>(vx::cli::parse_strict_double(next(), "--relax"));
    else if (a == "--relax-prose") relax_r_prose = static_cast<float>(vx::cli::parse_strict_double(next(), "--relax-prose"));
    else if (a == "--no-relax") { relax_r = 0.0f; relax_r_prose = 0.0f; }
    else if (a == "--kv-q8") kv_fmt = 1;
    else if (a == "--kv-q4") kv_fmt = 2;
    else if (a == "--kv-f16") kv_fmt = 0;
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) {
      model_path = std::string(a);
      cli_positional_model_seen = true;
    } else {
      static const std::vector<std::string_view> kChatFlags = {
          "--model", "--drafter", "--no-drafter", "--mmproj", "--no-vision", "--vision-mode",
          "--vision-vram-layers", "--allow-remote-images", "--system", "--ctx", "--max-tokens",
          "--temp", "--reasoning-effort", "--device", "--devices", "--tensor-split", "--gpu-share",
          "--tp-link", "--threads", "--spec-m", "--vram-margin-mb", "--geglu-skip", "--relax",
          "--relax-prose", "--no-relax", "--kv-q8", "--kv-q4", "--kv-f16", "--lora", "--help"};
      fail_unknown_flag("vxd chat", a, kChatFlags);
    }
  }
  (void)tensor_split_auto;
  if (model_path.empty()) vx::fail("vxd chat: specify a model path, directory, or hf:org/repo (`--model <path>`)");
  (void)resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, no_drafter,
                                mmproj_path, explicit_mmproj, no_vision, /*avail_vram_bytes=*/0);
  const int init_ctx = auto_ctx ? 8192 : max_ctx;

  auto mf_holder = std::make_unique<vx::gguf::ModelFiles>(
      vx::gguf::ModelFiles::open(vx::platform::utf8_path(model_path)));
  const auto bound = axd::model::bind_dense_gguf(*mf_holder);
  axd::tok::Tokenizer tok(axd::tok::load_vocab_from_gguf(*mf_holder));

  const axd::engine::TpLinkMode tp_link_mode = resolve_tp_link_mode(tp_link, "vxd chat");
  const auto mm_budget = estimate_mmproj_vram_budget(mmproj_path, vision_mode, vision_vram_layers);
  auto lora_stack = load_cli_lora_stack(lora_specs, bound.spec);
  const uint64_t lora_vram_tp1 = lora_stack ? lora_stack->estimate_vram_bytes(1, 512, &bound.spec) : 0ull;
  const uint64_t lora_vram_tp2 = lora_stack ? lora_stack->estimate_vram_bytes(2, 512, &bound.spec) : 0ull;
  const uint64_t lora_vram_tp4 = lora_stack ? lora_stack->estimate_vram_bytes(4, 512, &bound.spec) : 0ull;

  axd::plan::PlanOptions base_popts;
  base_popts.max_context = init_ctx;
  base_popts.spec_window_m = (drafter_arg == "none") ? 1 : spec_m;
  base_popts.kv_fp8_or_q8 = (kv_fmt == 1);
  base_popts.kv_q4_fwht = (kv_fmt == 2);
  base_popts.mmproj_vram_bytes = mm_budget.mandatory_vram_bytes;
  base_popts.mmproj_optional_vram_bytes = mm_budget.optional_vram_bytes;
  base_popts.mmproj_offload_activation_bytes = mm_budget.offload_activation_bytes;
  base_popts.mmproj_post_engine_reserve_bytes = mm_budget.post_engine_reserve;
  base_popts.lora_vram_bytes = lora_vram_tp1;
  base_popts.vram_margin_mb_override = vram_margin_mb;
  base_popts.cpu_geglu_skip_ratio = geglu_skip;
  base_popts.max_slots = 1;

  const auto gtopo = resolve_gpu_topology_for_model(
      devices, bound.spec, base_popts, drafter_arg, init_ctx, tp_link_mode, lora_vram_tp2, 1, lora_vram_tp4,
      tensor_split, "vxd chat", auto_ctx, 0);
  devices = gtopo.devices;
  const auto& hw = gtopo.hw;
  const bool tp_p2p_active = gtopo.tp_p2p_active;
  const bool tp_nvlink = gtopo.tp_nvlink;
  const int device = devices[0];

  auto comp = prepare_companion_drafter(drafter_arg, devices, tp_p2p_active, init_ctx, 1);

  axd::plan::PlanOptions popts = base_popts;
  popts.drafter_vram_bytes = comp.drafter_vram_reserve;
  popts.drafter_loaded = (comp.draft_mf != nullptr);
  popts.tp_world = static_cast<int>(devices.size());
  popts.tp_nvlink = tp_nvlink;
  popts.tp_rank_share = gtopo.tp_rank_share;
  popts.lora_vram_bytes = lora_stack ? lora_stack->estimate_vram_bytes(popts.tp_world, 512, &bound.spec) : 0ull;
  popts.tp_keep_full_head_on_rank0 = (devices.size() > 1) && comp.use_dflash && !comp.dflash_tp2_active;

  if (auto_ctx) {
    auto drafter_for_ctx = [&](int cand_ctx) -> uint64_t {
      if (comp.use_dflash && comp.draft_mf) {
        return axd::spec::estimate_dflash_vram_bytes(*comp.draft_mf, cand_ctx, comp.dflash_tp_world, 1);
      }
      return comp.drafter_vram_reserve;
    };
    auto tp2_ctx_share = [&](int cand_ctx) -> double {
      if (devices.size() != 2 || devices[0] == devices[1]) return 0.5;
      const uint64_t df_v = drafter_for_ctx(cand_ctx);
      const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
          df_v, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
      const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(
          df_v, comp.dflash_tp2_active, popts.lora_vram_bytes);
      return static_cast<double>(evaluate_tp2_split_for_topology(
                                     gtopo, bound.spec, cand_ctx, kv_fmt, 1, 0, tensor_split,
                                     g0_ex, g1_ex, popts.tp_keep_full_head_on_rank0)
                                     .ratio0);
    };
    auto tp2_ctx_fits = [&](int cand_ctx) -> bool {
      if (devices.size() != 2 || devices[0] == devices[1]) return true;
      const uint64_t df_v = drafter_for_ctx(cand_ctx);
      const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
          df_v, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
      const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(
          df_v, comp.dflash_tp2_active, popts.lora_vram_bytes);
      return tp2_candidate_fits_both_ranks(
          gtopo, bound.spec, popts, cand_ctx, kv_fmt, 1, 0, tensor_split,
          df_v, g0_ex, g1_ex, comp.dflash_tp2_active);
    };
    max_ctx = axd::plan::recommend_auto_context_length(
        bound.spec, hw, popts, drafter_for_ctx, 32768, tp2_ctx_fits, 0, tp2_ctx_share);
    popts.max_context = max_ctx;
    if (comp.use_dflash && comp.draft_mf) {
      popts.drafter_vram_bytes = axd::spec::estimate_dflash_vram_bytes(*comp.draft_mf, max_ctx, comp.dflash_tp_world, 1);
    }
    std::printf("[CTX] Auto-selected --ctx %d on %s\n", max_ctx, hw.gpu_name.c_str());
  }

  axd::plan::Tp2SplitDecision final_tp2_dec_chat{};
  if (devices.size() == 2) {
    const uint64_t g0_ex = axd::plan::compute_tp2_rank0_extra_vram_bytes(
        popts.drafter_vram_bytes, mm_budget.mandatory_vram_bytes, mm_budget.post_engine_reserve, popts.lora_vram_bytes);
    const uint64_t g1_ex = axd::plan::compute_tp2_rank1_extra_vram_bytes(
        popts.drafter_vram_bytes, comp.dflash_tp2_active, popts.lora_vram_bytes);
    final_tp2_dec_chat = validate_tp2_fit_or_fail(gtopo, bound.spec, max_ctx, kv_fmt, 1, 0, tensor_split,
                                                  g0_ex, g1_ex, popts.tp_keep_full_head_on_rank0, "vxd chat");
  }
  const auto splan = build_and_validate_final_split_plan(
      gtopo, bound.spec, popts, final_tp2_dec_chat, tensor_split, comp.dflash_tp2_active, "vxd chat");
  std::printf("[TOPOLOGY] %s\n", gtopo.sel.reason.c_str());

  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  if (devices.size() > 1) {
    ecfg.tp_devices = devices;
    ecfg.tensor_split = tensor_split;
    ecfg.tp_link_mode = tp_link_mode;
    ecfg.tp_force_host_link = (tp_link_mode == axd::engine::TpLinkMode::Host);
    ecfg.keep_full_head_on_rank0 = comp.use_dflash && !comp.dflash_tp2_active;
    ecfg.keep_full_head_if_no_p2p = comp.use_dflash;
    if (devices.size() == 2) {
      ecfg.tp2_dflash_sharded = comp.dflash_tp2_active;
      ecfg.tp2_rank1_extra_vram_bytes = axd::plan::compute_tp2_rank1_extra_vram_bytes(
          popts.drafter_vram_bytes, comp.dflash_tp2_active, popts.lora_vram_bytes);
      ecfg.tp2_rank1_extra_vram_explicit = true;
    }
  }
  ecfg.max_context = max_ctx;
  ecfg.max_slots = 1;
  ecfg.kv_format_override = kv_fmt;
  ecfg.lora_stack = lora_stack.get();
  ecfg.cpu_threads = threads;
  ecfg.reserved_vram_after_engine = mm_budget.post_engine_reserve;

  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng_ptr;
  {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, bound);
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
  }
  mf_holder.reset();
  auto& target_eng = *target_eng_ptr;

  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  if (comp.use_dflash && comp.draft_mf) {
    dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*comp.draft_mf, target_eng, device, max_ctx);
    comp.draft_mf.reset();
  } else if (comp.draft_rw) {
    draft_eng = create_companion_drafter_engine(*comp.draft_rw, hw, target_eng.split_plan(), ecfg, max_ctx, kv_fmt);
    comp.draft_rw.reset();
    comp.draft_mf.reset();
  }

  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
  if (!mmproj_path.empty()) {
    auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = device;
    vcfg.offload_mode = vision_mode;
    vcfg.explicit_vram_layers = vision_vram_layers;
    vision_eng = std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
  }

  std::vector<int32_t> extra_eos;
  auto add_eos = [&](std::string_view tag) {
    const int32_t id = tok.find_special_token_id(tag);
    if (id >= 0 && std::find(extra_eos.begin(), extra_eos.end(), id) == extra_eos.end()) extra_eos.push_back(id);
  };
  const auto fam = bound.spec.family;
  if (fam == axd::model::Family::MuseGlimmer) add_eos("<|eot|>");
  else if (fam == axd::model::Family::Gemma4) { add_eos("<turn|>"); add_eos("<end_of_turn>"); }
  else if (fam == axd::model::Family::Qwen) add_eos("<|im_end|>");
  else if (fam == axd::model::Family::Llama) add_eos("<|eot_id|>");

  const int32_t muse_start_id = tok.find_special_token_id("<|start|>");
  const int32_t muse_msg_id = tok.find_special_token_id("<|message|>");
  const int32_t muse_eom_id = tok.find_special_token_id("<|eom|>");
  const int32_t muse_eot_id = tok.find_special_token_id("<|eot|>");
  const int32_t gemma_think_end = tok.find_special_token_id("<channel|>");

  std::vector<axd::server::ChatMessage> history;
  if (!system_prompt.empty()) {
    history.push_back({"system", system_prompt, "", {}});
  }
  std::vector<std::string> pending_image_srcs;
  std::vector<axd::vision::VisionEncodeResult> pending_encoded_imgs;
  std::vector<uint64_t> pending_img_hashes;
  std::vector<axd::vision::VisionEncodeResult> all_encoded_imgs;
  std::vector<uint64_t> all_img_hashes;
  std::vector<int32_t> cached_kv_tokens;
  std::vector<uint64_t> cached_img_hashes;
  uint64_t turn_idx = 0;
  double last_tps = 0.0, last_tau = 0.0;
  int last_reused = 0, last_gen = 0;
  uint64_t total_gen_toks = 0;

  std::printf("\n================================================================================\n");
  std::printf(" VoltaXceed-Dense Interactive Chat (%s | TP=%d | ctx=%d | KV=%s%s)\n",
              bound.spec.name.c_str(), target_eng.tp_world(), max_ctx,
              (kv_fmt == 2) ? "Q4-FWHT" : ((kv_fmt == 1) ? "INT8" : "FP16"),
              dflash_eng ? " | DFlash-2" : "");
  std::printf(" Commands: /help  /reset  /system <msg>  /temp <f>  /effort <mode>  /image <path>  /stats  /exit\n");
  std::printf("================================================================================\n");

  auto reset_conversation = [&]() {
    history.clear();
    if (!system_prompt.empty()) history.push_back({"system", system_prompt, "", {}});
    pending_image_srcs.clear();
    pending_encoded_imgs.clear();
    pending_img_hashes.clear();
    all_encoded_imgs.clear();
    all_img_hashes.clear();
    cached_kv_tokens.clear();
    cached_img_hashes.clear();
    target_eng.reset_kv();
    if (dflash_eng) dflash_eng->reset_kv();
    if (draft_eng) draft_eng->reset_kv();
  };

  std::string line;
  while (true) {
    std::printf("\nYou> ");
    std::fflush(stdout);
    if (!std::getline(std::cin, line)) break;
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    if (line.empty()) continue;

    if (line == "/exit" || line == "/quit") break;
    if (line == "/help") {
      std::printf("  /help                 Show this help\n"
                  "  /reset  (/clear)      Reset conversation history and KV cache\n"
                  "  /system <text>        Set system prompt and reset KV cache\n"
                  "  /temp <float>         Set sampling temperature (currently %.2f)\n"
                  "  /effort <mode>        Set reasoning effort: auto|none|low|medium|high|xhigh (currently %s)\n"
                  "  /image <path|url>     Attach image to next user message (requires --mmproj)\n"
                  "  /stats                Show KV cache & generation throughput statistics\n"
                  "  /exit   (/quit)       Exit interactive chat\n",
                  temp, reasoning_effort.c_str());
      continue;
    }
    if (line == "/reset" || line == "/clear") {
      reset_conversation();
      std::printf("[CHAT] Conversation & KV cache cleared.\n");
      continue;
    }
    if (line.starts_with("/system ")) {
      system_prompt = line.substr(8);
      reset_conversation();
      std::printf("[CHAT] System prompt updated & KV cache reset.\n");
      continue;
    }
    if (line.starts_with("/temp ")) {
      try {
        const float nt = std::stof(line.substr(6));
        if (nt < 0.0f) throw std::runtime_error("negative");
        temp = nt;
        std::printf("[CHAT] Temperature set to %.2f\n", temp);
      } catch (...) {
        std::printf("[CHAT] Invalid temperature value.\n");
      }
      continue;
    }
    if (line.starts_with("/effort ")) {
      reasoning_effort = line.substr(8);
      std::printf("[CHAT] Reasoning effort set to '%s'\n", reasoning_effort.c_str());
      continue;
    }
    if (line.starts_with("/image ")) {
      if (!vision_eng) {
        std::printf("[CHAT] /image requires starting `vxd chat` with --mmproj <vision.gguf>\n");
        continue;
      }
      const std::string src = line.substr(7);
      try {
        const auto rgb = axd::vision::load_image_from_source(src, /*allow_local_files=*/true, allow_remote_images);
        auto er = vision_eng->encode_rgb(rgb);
        std::printf("[CHAT] Attached image '%s' (%dx%d -> %d vision tokens)\n",
                    src.c_str(), rgb.width, rgb.height, er.num_merged_tokens);
        pending_image_srcs.push_back(src);
        pending_img_hashes.push_back(hash_vision_result(er));
        pending_encoded_imgs.push_back(std::move(er));
      } catch (const std::exception& e) {
        std::printf("[CHAT] Failed to load image: %s\n", e.what());
      }
      continue;
    }
    if (line == "/stats") {
      std::printf("[STATS] turns=%llu | kv_len=%d/%d | last_reused=%d | last_gen=%d tok (%.2f tok/s, E[tau]=%.2f) | total_gen=%llu\n",
                  static_cast<unsigned long long>(turn_idx), target_eng.seq_len(), max_ctx,
                  last_reused, last_gen, last_tps, last_tau, static_cast<unsigned long long>(total_gen_toks));
      continue;
    }

    const size_t prev_img_count = all_encoded_imgs.size();
    std::string user_text = line;
    if (!pending_image_srcs.empty()) {
      std::string prefix;
      for (size_t k = 0; k < pending_image_srcs.size(); ++k) prefix += axd::server::kImagePlaceholderSentinel;
      user_text = prefix + user_text;
      for (auto& er : pending_encoded_imgs) all_encoded_imgs.push_back(std::move(er));
      for (uint64_t h : pending_img_hashes) all_img_hashes.push_back(h);
      pending_encoded_imgs.clear();
      pending_img_hashes.clear();
    }
    history.push_back({"user", user_text, "", pending_image_srcs});
    pending_image_srcs.clear();

    bool think_on = false;
    bool force_direct = false;
    if (fam == axd::model::Family::MuseGlimmer) {
      if (reasoning_effort == "none" || reasoning_effort == "off") {
        think_on = false;
        force_direct = true;
      } else if (reasoning_effort == "auto") {
        think_on = axd::server::should_use_muse_thinking_auto(history, false);
      } else {
        think_on = true;
      }
    }

    std::vector<int32_t> prompt_ids = axd::server::encode_chat_messages(
        tok, fam, history, think_on, reasoning_effort, {}, "auto", force_direct, bound.spec.arch_str);
    std::vector<axd::engine::MultimodalEmbedSpan> mm_spans;
    std::vector<uint64_t> block_mm_tags;
    if (vision_eng && !all_encoded_imgs.empty()) {
      std::vector<int32_t> expanded;
      axd::server::expand_vision_placeholders(prompt_ids, all_encoded_imgs, vision_eng->spec(), expanded, mm_spans);
      prompt_ids = std::move(expanded);
      std::vector<std::pair<int, int>> span_ranges;
      span_ranges.reserve(mm_spans.size());
      for (const auto& sp : mm_spans) span_ranges.emplace_back(sp.token_offset, sp.num_tokens);
      block_mm_tags = axd::engine::PagedKvPool::build_block_mm_tags(prompt_ids.size(), all_img_hashes, span_ranges);
    }

    const int plen = static_cast<int>(prompt_ids.size());
    if (plen + 16 >= max_ctx) {
      std::printf("[CHAT] Context window full (%d/%d tokens). Run `/reset` to start a fresh session.\n", plen, max_ctx);
      history.pop_back();
      all_encoded_imgs.resize(prev_img_count);
      all_img_hashes.resize(prev_img_count);
      continue;
    }
    const int eff_max = std::min(max_tokens, max_ctx - plen - 8);

    // Compute exact reusable KV prefix length against previous turn (respecting image hash boundaries!).
    size_t lcp = 0;
    size_t img_safe_lim = prompt_ids.size() > 0 ? prompt_ids.size() - 1 : 0;
    if (!all_img_hashes.empty() || !cached_img_hashes.empty()) {
      size_t m_imgs = 0;
      while (m_imgs < all_img_hashes.size() && m_imgs < cached_img_hashes.size() &&
             all_img_hashes[m_imgs] == cached_img_hashes[m_imgs]) {
        ++m_imgs;
      }
      if (m_imgs < mm_spans.size()) {
        img_safe_lim = std::min(img_safe_lim, static_cast<size_t>(std::max(0, mm_spans[m_imgs].token_offset - 1)));
      } else if (m_imgs < cached_img_hashes.size()) {
        img_safe_lim = 0;
      }
    }
    const size_t max_lcp = std::min(cached_kv_tokens.size(), img_safe_lim);
    while (lcp < max_lcp && cached_kv_tokens[lcp] == prompt_ids[lcp]) ++lcp;
    for (const auto& sp : mm_spans) {
      const size_t s_lo = static_cast<size_t>(std::max(0, sp.token_offset));
      const size_t s_hi = s_lo + static_cast<size_t>(std::max(0, sp.num_tokens));
      if (lcp > s_lo && lcp < s_hi) lcp = s_lo;
    }
    if (lcp > 0 && !target_eng.can_reuse_kv_prefix(static_cast<int>(lcp))) lcp = 0;

    std::string reply_content;
    std::string reply_reasoning;
    bool printed_think_hdr = false;
    bool printed_ans_hdr = false;

    std::unique_ptr<axd::server::MuseStreamParser> mparser;
    if (fam == axd::model::Family::MuseGlimmer) {
      mparser = std::make_unique<axd::server::MuseStreamParser>(
          tok,
          force_direct ? axd::server::MuseStreamParser::State::BodyUser : axd::server::MuseStreamParser::State::HeaderAccum,
          muse_start_id, muse_msg_id, muse_eom_id, muse_eot_id);
    }
    axd::tok::StreamDecoder plain_dec(tok);
    bool in_gemma_think = (fam == axd::model::Family::Gemma4 && think_on && gemma_think_end >= 0);

    std::printf("\nAssistant> ");
    std::fflush(stdout);

    axd::spec::SpecConfig scfg;
    scfg.window_size = (drafter_arg == "none") ? 1 : spec_m;
    scfg.temperature = temp;
    scfg.seed = (temp > 0.0f) ? static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) : 42;
    scfg.relax_r = (temp <= 0.0f) ? relax_r : 0.0f;
    scfg.relax_r_prose = (temp <= 0.0f) ? relax_r_prose : 0.0f;
    scfg.adaptive_relax = true;
    scfg.extra_eos_ids = extra_eos;
    scfg.tokenizer = &tok;
    scfg.reuse_prefix_len = static_cast<int>(lcp);
    scfg.preserve_kv_on_exit = true;
    scfg.mm_spans = mm_spans;
    scfg.block_mm_tags = std::move(block_mm_tags);
    scfg.on_token = [&](int32_t tid) -> bool {
      if (mparser) {
        auto step = mparser->push(tid);
        if (!step.reasoning_delta.empty()) {
          if (!printed_think_hdr) {
            std::printf("\x1b[2m[thinking] ");
            printed_think_hdr = true;
          }
          std::fwrite(step.reasoning_delta.data(), 1, step.reasoning_delta.size(), stdout);
          std::fflush(stdout);
          reply_reasoning += step.reasoning_delta;
        }
        if (!step.content_delta.empty()) {
          if (printed_think_hdr && !printed_ans_hdr) {
            std::printf("\x1b[0m\n");
            printed_ans_hdr = true;
          }
          std::fwrite(step.content_delta.data(), 1, step.content_delta.size(), stdout);
          std::fflush(stdout);
          reply_content += step.content_delta;
        }
        return !step.hit_foreign_turn_header;
      }
      if (in_gemma_think && tid == gemma_think_end) {
        in_gemma_think = false;
        if (printed_think_hdr) std::printf("\x1b[0m\n");
        return true;
      }
      const std::string piece = plain_dec.push(tid, true);
      if (!piece.empty()) {
        if (in_gemma_think) {
          if (!printed_think_hdr) { std::printf("\x1b[2m[thinking] "); printed_think_hdr = true; }
          reply_reasoning += piece;
        } else {
          reply_content += piece;
        }
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
      }
      return true;
    };

    const auto res = axd::spec::generate_speculative(
        target_eng, draft_eng.get(), prompt_ids, eff_max, tok.eos_id(), scfg, dflash_eng.get());
    if (mparser) {
      auto fl = mparser->flush(!res.hit_stop_token && !res.stopped_by_callback);
      if (!fl.content_delta.empty()) {
        if (printed_think_hdr && !printed_ans_hdr) std::printf("\x1b[0m\n");
        std::fwrite(fl.content_delta.data(), 1, fl.content_delta.size(), stdout);
        reply_content += fl.content_delta;
      }
    } else {
      const std::string tail = plain_dec.flush();
      if (!tail.empty()) {
        std::fwrite(tail.data(), 1, tail.size(), stdout);
        reply_content += tail;
      }
    }
    if (printed_think_hdr && !printed_ans_hdr) std::printf("\x1b[0m");
    std::printf("\n\x1b[2m[turn %llu | prompt=%d (reused=%d) | gen=%zu tok @ %.1f tok/s, E[tau]=%.2f]\x1b[0m\n",
                static_cast<unsigned long long>(++turn_idx), plen, res.reused_prefix_tokens,
                res.tokens.size(), res.tok_per_sec(), res.mean_tau());
    std::fflush(stdout);

    history.push_back({"assistant", reply_content, reply_reasoning, {}});
    cached_kv_tokens = prompt_ids;
    cached_kv_tokens.insert(cached_kv_tokens.end(), res.tokens.begin(), res.tokens.end());
    if (res.committed_kv_len >= 0 && static_cast<size_t>(res.committed_kv_len) <= cached_kv_tokens.size()) {
      cached_kv_tokens.resize(static_cast<size_t>(res.committed_kv_len));
      cached_img_hashes = all_img_hashes;
    } else {
      cached_kv_tokens.clear();
      cached_img_hashes.clear();
    }
    last_tps = res.tok_per_sec();
    last_tau = res.mean_tau();
    last_reused = res.reused_prefix_tokens;
    last_gen = static_cast<int>(res.tokens.size());
    total_gen_toks += res.tokens.size();
  }
  std::printf("\nBye!\n");
  return 0;
}

#endif  // AXD_HAVE_CUDA

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(_WIN32)
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  std::vector<std::string> utf8_arg_storage;
  std::vector<char*> utf8_argv;
  int wargc = 0;
  if (LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc); wargv != nullptr && wargc > 0) {
    utf8_arg_storage.reserve(static_cast<size_t>(wargc));
    utf8_argv.reserve(static_cast<size_t>(wargc) + 1);
    for (int i = 0; i < wargc; ++i) {
      const int need = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
      std::string s;
      if (need > 1) {
        s.resize(static_cast<size_t>(need));
        if (WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), need, nullptr, nullptr) > 0) {
          s.pop_back();
        } else {
          s.clear();
        }
      }
      utf8_arg_storage.push_back(std::move(s));
    }
    LocalFree(wargv);
    for (auto& s : utf8_arg_storage) utf8_argv.push_back(s.data());
    utf8_argv.push_back(nullptr);
    argc = wargc;
    argv = utf8_argv.data();
  }
#endif
  try {
    if (argc < 2) {
      print_usage();
      return 0;
    }
    const std::string_view cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      print_usage();
      return 0;
    }
    if (cmd == "--version" || cmd == "-v" || cmd == "-V" || cmd == "version") {
      std::printf("VoltaXceed-Dense (vxd) v0.2.0 (%s)\n", vx::platform::build_id());
      return 0;
    }
    if (cmd == "pull") return cmd_pull(argc, argv);
    if (cmd == "list" || cmd == "ls") return cmd_list(argc, argv);
    if (cmd == "rm" || cmd == "remove") return cmd_rm(argc, argv);
    if (cmd == "probe") return cmd_probe();
    if (cmd == "plan") return cmd_plan(argc, argv);
#if defined(AXD_HAVE_CUDA)
    if (cmd == "kcheck") {
      std::vector<int> devs = {0};
      std::string tp_link = "auto";
      for (int i = 2; i < argc; ++i) {
        std::string_view a = argv[i];
        if (a == "--help" || a == "-h") {
          std::printf("Usage: vxd kcheck [--device 0 | --devices 0,1] [--tp-link auto|p2p|host]\n");
          return 0;
        }
        auto next = [&]() -> std::string_view {
          if (i + 1 >= argc) vx::fail("Missing value after {}", a);
          return argv[++i];
        };
        if (a == "--device" || a == "--devices") {
          devs = parse_device_list(next(), a, /*allow_auto_or_multi=*/false);
        } else if (a == "--tp-link") {
          tp_link = std::string(next());
        } else {
          static const std::vector<std::string_view> kKcheckFlags = {"--device", "--devices", "--tp-link", "--help"};
          fail_unknown_flag("vxd kcheck", a, kKcheckFlags);
        }
      }
      const auto link_mode = resolve_tp_link_mode(tp_link, "vxd kcheck");
      return axd::cli::run_gpu_kcheck(devs, link_mode);
    }
    if (cmd == "vision-check") return cmd_vision_check(argc, argv);
    if (cmd == "speedbench") return cmd_speedbench(argc, argv);
    if (cmd == "quantize") return cmd_quantize(argc, argv);
    if (cmd == "run" || cmd == "bench" || cmd == "vx-prefill" || cmd == "prefill") return cmd_run(argc, argv);
    if (cmd == "chat" || cmd == "repl") return cmd_chat(argc, argv);
    if (cmd == "serve" || cmd == "server") return cmd_serve(argc, argv);
#endif
    static const std::vector<std::string_view> kCommands = {
        "pull", "list", "ls", "rm", "remove", "probe", "plan", "kcheck",
        "vision-check", "speedbench", "quantize", "run", "chat", "serve", "version", "help"};
    const std::string sug = axd::cli::suggest_closest_flag(cmd, kCommands);
    if (!sug.empty()) {
      vx::fail("Unknown command '{}' (did you mean '{}'? Run `vxd --help`)", cmd, sug);
    }
    vx::fail("Unknown command '{}' (run `vxd --help`)", cmd);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}
