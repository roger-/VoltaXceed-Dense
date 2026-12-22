#pragma once
// Raw in-memory model weights representation (populated either from a GGUF file or a synthetic generator)
// + Golden CPU FP32 Reference Forward Engine for bit-accuracy & speculative invariance verification.
#include <cstdint>
#include <string>
#include <vector>

#include "lora/lora_adapter.h"
#include "model/dense_model.h"

namespace axd::ref {

struct RawTensor {
  uint32_t type = 0;
  int nrows = 0;
  int ncols = 0;
  const uint8_t* data = nullptr;
  std::vector<uint8_t> owned;

  const uint8_t* ptr() const { return data ? data : owned.data(); }
  size_t row_bytes() const;
};

struct RawLayerWeights {
  std::vector<float> attn_norm;
  RawTensor wq, wk, wv, wgate, wo;
  std::vector<float> bq, bk, bv;
  std::vector<float> q_norm, k_norm;
  std::vector<float> post_attn_norm;
  std::vector<float> ffn_norm;
  RawTensor ffn_gate, ffn_up, ffn_down;
  std::vector<float> post_ffn_norm;
  float layer_scalar = 1.0f;
  bool has_layer_scalar = false;
  // Gemma-4 Small (E2B / E4B) Per-Layer Embeddings (PLE) layer tensors:
  std::vector<float> ple_inp_gate;   // [ple_dim, n_embd] row-major
  std::vector<float> ple_proj;       // [n_embd, ple_dim] row-major
  std::vector<float> ple_post_norm;  // [n_embd]
};

struct RawDenseWeights {
  model::DenseModelSpec spec;
  RawTensor token_embd;
  std::vector<float> output_norm;
  RawTensor output_head;
  // Gemma-4 Small (E2B / E4B) global PLE tensors:
  RawTensor ple_table;               // [n_vocab, n_layer * ple_dim]
  std::vector<float> ple_model_proj; // [n_layer * ple_dim, n_embd] row-major
  std::vector<float> ple_proj_norm;  // [ple_dim]
  std::vector<RawLayerWeights> layers;
};

RawDenseWeights load_raw_weights_from_gguf(const vx::gguf::ModelFiles& mf, const model::BoundDenseModel& bm);

RawDenseWeights make_synthetic_gemma4_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                           uint32_t fitq_type, int swa_window = 8, bool use_gpu_encoder = true);

RawDenseWeights make_synthetic_gemma4_ple_fitq(int n_layer, int n_embd, int n_ff, int n_vocab, int ple_dim,
                                               uint32_t fitq_type, int swa_window = 8, bool use_gpu_encoder = true);

RawDenseWeights make_synthetic_muse_glimmer_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                                 uint32_t fitq_type, int swa_window = 8, bool use_gpu_encoder = true);

// Golden single-token FP32 CPU reference runner with exact KV cache (supports FP16/INT8/Q4-FWHT, Muse Glimmer, Gemma 4, PLE & LoRA).
class GoldenCpuReference {
 public:
  explicit GoldenCpuReference(const RawDenseWeights& weights, int max_seq = 512, bool kv_int8 = false);

  void set_lora(const lora::LoraAdapterStack* lora) { lora_ = lora; }
  void set_kv_format(int kv_fmt) { kv_fmt_ = kv_fmt; }  // 0 = FP16, 1 = INT8, 2 = Q4-FWHT
  void reset();
  int seq_len() const { return seq_len_; }

  void forward_token(int32_t token_id, float* logits_out);

 private:
  const RawDenseWeights& w_;
  const lora::LoraAdapterStack* lora_ = nullptr;
  int max_seq_ = 512;
  int seq_len_ = 0;
  int kv_fmt_ = 0;
  std::vector<std::vector<float>> k_hist_;
  std::vector<std::vector<float>> v_hist_;
};

}  // namespace axd::ref
