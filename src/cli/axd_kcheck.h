#pragma once
#include <vector>

#include "engine/hybrid_engine.h"

namespace axd::cli {
// Runs the full sm_70/sm_86 CUDA + 8-wide AVX2 + 3-Way Hybrid + B=16 Tree Speculative verification suite.
// When `devices.size() == 2` or `devices.size() == 4`, also runs Suite 6..12 Tensor-Parallel (TP=2 / TP=4)
// Exact Parity vs 1-GPU across prefill, decode_one, multi-branch evaluate_tree + Top-20 + commit_tree_path +
// all-rank DFlash target tap symmetry + multi-slot batching + Q4-FWHT KV + PLE + LoRA + embeddings.
// Returns 0 on 100% PASS, non-zero on any failure.
int run_gpu_kcheck(const std::vector<int>& devices, engine::TpLinkMode tp_link_mode = engine::TpLinkMode::Auto);
int run_gpu_kcheck(int device, int tp_peer_device = -1, engine::TpLinkMode tp_link_mode = engine::TpLinkMode::Auto);
}  // namespace axd::cli
