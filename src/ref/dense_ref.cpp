#include "ref/dense_ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

#include "core/error.h"
#include "kern/cpu_fitq_avx2.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/vtq.h"
#if defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#include "quant/fitq_encoder_128.h"
#include "quant/vtq_encoder_sm70.h"
#endif

namespace axd::ref {

size_t RawTensor::row_bytes() const {
  return vx::quant::row_bytes(type, ncols);
}

namespace {

std::vector<float> read_norm_fp32(const vx::gguf::ModelFiles& mf, const vx::gguf::TensorInfo* ti) {
  if (!ti) return {};
  const int n = static_cast<int>(ti->n_elems);
  std::vector<float> out(static_cast<size_t>(n));
  vx::quant::dequant_row(ti->type, mf.tensor_data(*ti), n, out.data());
  return out;
}

RawTensor bind_raw_tensor(const vx::gguf::ModelFiles& mf, const vx::gguf::TensorInfo* ti) {
  RawTensor rt;
  if (!ti) return rt;
  rt.type = ti->type;
  rt.ncols = static_cast<int>(ti->shape.at(0));
  rt.nrows = static_cast<int>(ti->shape.size() >= 2 ? ti->shape.at(1) : 1);
  rt.data = mf.tensor_data(*ti);
  return rt;
}

void encode_matrix_fitq(uint32_t fitq_type, const std::vector<float>& f32, int nrows, int ncols,
                        RawTensor& out, bool use_gpu_encoder) {
  out.type = fitq_type;
  out.nrows = nrows;
  out.ncols = ncols;
  const size_t rb = vx::quant::row_bytes(fitq_type, ncols);
  out.owned.resize(static_cast<size_t>(nrows) * rb);
#if defined(AXD_HAVE_CUDA)
  int cur_dev = 0;
  (void)cudaGetDevice(&cur_dev);
  if (use_gpu_encoder && vx::quant::fitq::is_fitq(static_cast<int>(fitq_type))) {
    const int64_t n_blocks = (static_cast<int64_t>(nrows) * ncols) / 128;
    double sqnr = 0.0;
    if (fitq128_encode_f32(cur_dev, static_cast<int>(fitq_type), f32.data(), n_blocks, out.owned.data(), &sqnr) == 0) {
      return;
    }
  }
  if (use_gpu_encoder && vx::quant::vtq::is_vtq(static_cast<int>(fitq_type))) {
    const int64_t n_blocks = (static_cast<int64_t>(nrows) * ncols) / 128;
    double sqnr = 0.0;
    if (vtq128_encode_f32(cur_dev, static_cast<int>(fitq_type), f32.data(), n_blocks, out.owned.data(), &sqnr) == 0) {
      return;
    }
  }
#else
  (void)use_gpu_encoder;
#endif
  for (int r = 0; r < nrows; ++r) {
    vx::quant::encode_fitq128_host_test(fitq_type, f32.data() + static_cast<size_t>(r) * ncols,
                                        ncols, out.owned.data() + static_cast<size_t>(r) * rb);
  }
}

void ref_rmsnorm(const float* x, const std::vector<float>& w, int D, float eps, bool add_unit, float* y) {
  double sq = 0.0;
  for (int i = 0; i < D; ++i) sq += static_cast<double>(x[i]) * x[i];
  const float inv = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
  for (int i = 0; i < D; ++i) {
    float sc = inv;
    if (!w.empty()) sc *= (add_unit ? (1.0f + w[i]) : w[i]);
    y[i] = x[i] * sc;
  }
}

void ref_rope_inplace(float* vec, int head_dim, int rope_dim, int pos, float base, bool neox, bool proportional,
                      float llama3_factor = 1.0f, float llama3_low = 1.0f, float llama3_high = 4.0f,
                      int llama3_orig_ctx = 8192) {
  if (rope_dim <= 0) return;
  const int half = rope_dim / 2;
  const float denom = static_cast<float>(proportional ? head_dim : rope_dim);
  const int neox_stride = proportional ? (head_dim / 2) : half;
  constexpr float kTwoPi = 6.28318530717958647692f;
  for (int p = 0; p < half; ++p) {
    float freq = std::pow(base, -static_cast<float>(2 * p) / denom);
    if (llama3_factor > 1.0f && llama3_orig_ctx > 0 && llama3_high > llama3_low && freq > 0.0f) {
      const float f_orig = static_cast<float>(llama3_orig_ctx);
      const float wavelen = kTwoPi / freq;
      const float low_wl = f_orig / llama3_low;
      const float high_wl = f_orig / llama3_high;
      if (wavelen > low_wl) {
        freq /= llama3_factor;
      } else if (wavelen >= high_wl) {
        const float smooth = (f_orig / wavelen - llama3_low) / (llama3_high - llama3_low);
        freq = (1.0f - smooth) * (freq / llama3_factor) + smooth * freq;
      }
    }
    const float ang = static_cast<float>(pos) * freq;
    const float c = std::cos(ang);
    const float s = std::sin(ang);
    const int i0 = neox ? p : (2 * p);
    const int i1 = neox ? (p + neox_stride) : (2 * p + 1);
    const float x0 = vec[i0], x1 = vec[i1];
    vec[i0] = x0 * c - x1 * s;
    vec[i1] = x1 * c + x0 * s;
  }
}

void ref_matvec(const RawTensor& W, const float* x, float* y) {
  std::vector<float> row(static_cast<size_t>(W.ncols));
  const size_t rb = W.row_bytes();
  for (int r = 0; r < W.nrows; ++r) {
    vx::quant::dequant_row(W.type, W.ptr() + static_cast<size_t>(r) * rb, W.ncols, row.data());
    double s = 0.0;
    for (int k = 0; k < W.ncols; ++k) s += static_cast<double>(row[k]) * x[k];
    y[r] = static_cast<float>(s);
  }
}

}  // namespace

std::vector<float> read_matrix_fp32(const vx::gguf::ModelFiles& mf, const vx::gguf::TensorInfo* ti) {
  if (!ti) return {};
  if (ti->shape.size() < 2) return read_norm_fp32(mf, ti);
  const int ncols = static_cast<int>(ti->shape[0]);
  const int nrows = static_cast<int>(ti->shape[1]);
  const size_t rb = vx::quant::row_bytes(ti->type, ncols);
  const uint8_t* src = mf.tensor_data(*ti);
  std::vector<float> out(static_cast<size_t>(nrows) * static_cast<size_t>(ncols));
  for (int r = 0; r < nrows; ++r) {
    vx::quant::dequant_row(ti->type, src + static_cast<size_t>(r) * rb, ncols,
                           out.data() + static_cast<size_t>(r) * static_cast<size_t>(ncols));
  }
  return out;
}

RawDenseWeights load_raw_weights_from_gguf(const vx::gguf::ModelFiles& mf, const model::BoundDenseModel& bm) {
  RawDenseWeights rw;
  rw.spec = bm.spec;
  rw.token_embd = bind_raw_tensor(mf, bm.token_embd);
  rw.output_norm = read_norm_fp32(mf, bm.output_norm);
  rw.output_head = bind_raw_tensor(mf, bm.output_head);
  if (bm.ple_table) rw.ple_table = bind_raw_tensor(mf, bm.ple_table);
  if (bm.ple_model_proj) rw.ple_model_proj = read_matrix_fp32(mf, bm.ple_model_proj);
  if (bm.ple_proj_norm) rw.ple_proj_norm = read_norm_fp32(mf, bm.ple_proj_norm);

  rw.layers.resize(bm.spec.n_layer);
  for (int l = 0; l < bm.spec.n_layer; ++l) {
    const auto& lt = bm.layers[l];
    const auto& ls = bm.spec.layers[l];
    auto& dst = rw.layers[l];
    dst.attn_norm = read_norm_fp32(mf, lt.attn_norm);
    dst.wq = bind_raw_tensor(mf, lt.wq);
    dst.wk = bind_raw_tensor(mf, lt.wk);
    if (lt.wv) dst.wv = bind_raw_tensor(mf, lt.wv);
    if (lt.wgate) dst.wgate = bind_raw_tensor(mf, lt.wgate);
    dst.wo = bind_raw_tensor(mf, lt.wo);
    dst.bq = read_norm_fp32(mf, lt.bq);
    dst.bk = read_norm_fp32(mf, lt.bk);
    dst.bv = read_norm_fp32(mf, lt.bv);
    dst.q_norm = read_norm_fp32(mf, lt.q_norm);
    dst.k_norm = read_norm_fp32(mf, lt.k_norm);
    if (ls.has_qk_norm && dst.q_norm.empty()) {
      dst.q_norm.assign(static_cast<size_t>(ls.head_dim), ls.qk_scale_factor);
    }
    if (ls.has_qk_norm && dst.k_norm.empty()) {
      dst.k_norm.assign(static_cast<size_t>(ls.head_dim), 1.0f);
    }
    dst.post_attn_norm = read_norm_fp32(mf, lt.post_attn_norm);
    dst.ffn_norm = read_norm_fp32(mf, lt.ffn_norm);
    dst.ffn_gate = bind_raw_tensor(mf, lt.ffn_gate);
    dst.ffn_up = bind_raw_tensor(mf, lt.ffn_up);
    dst.ffn_down = bind_raw_tensor(mf, lt.ffn_down);
    dst.post_ffn_norm = read_norm_fp32(mf, lt.post_ffn_norm);
    if (lt.layer_scalar) {
      auto sc = read_norm_fp32(mf, lt.layer_scalar);
      if (!sc.empty()) {
        dst.layer_scalar = sc[0];
        dst.has_layer_scalar = true;
      }
    }
    if (lt.ple_inp_gate) dst.ple_inp_gate = read_matrix_fp32(mf, lt.ple_inp_gate);
    if (lt.ple_proj) dst.ple_proj = read_matrix_fp32(mf, lt.ple_proj);
    if (lt.ple_post_norm) dst.ple_post_norm = read_norm_fp32(mf, lt.ple_post_norm);
  }
  return rw;
}

RawDenseWeights make_synthetic_gemma4_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                           uint32_t fitq_type, int swa_window, bool use_gpu_encoder) {
  if (n_embd % 128 != 0 || n_ff % 128 != 0) {
    vx::fail("make_synthetic_gemma4_fitq: n_embd={} and n_ff={} must be multiples of 128", n_embd, n_ff);
  }
  RawDenseWeights rw;
  auto& s = rw.spec;
  s.name = "synthetic-gemma4-fitq";
  s.arch_str = "gemma4";
  s.family = model::Family::Gemma4;
  s.act = model::ActKind::GeGLU;
  s.n_layer = n_layer;
  s.n_embd = n_embd;
  s.n_vocab = n_vocab;
  s.ctx_train = 2048;
  s.rms_eps = 1e-6f;
  s.rope_neox = true;
  s.embd_scale = std::sqrt(static_cast<float>(n_embd));
  s.final_logit_softcap = 30.0f;
  s.tied_lm_head = true;
  s.embd_type = fitq_type;
  s.head_type = fitq_type;
  s.attn_type = fitq_type;
  s.ffn_type = fitq_type;

  std::mt19937 rng(20261213);
  auto rand_vec = [&](size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  auto rand_norm = [&](size_t n) {
    std::uniform_real_distribution<float> dist(0.85f, 1.15f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };

  const float emb_std = 1.0f / std::sqrt(static_cast<float>(n_embd));
  encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_vocab) * n_embd, emb_std),
                     n_vocab, n_embd, rw.token_embd, use_gpu_encoder);
  rw.output_head.type = fitq_type;
  rw.output_head.nrows = n_vocab;
  rw.output_head.ncols = n_embd;
  rw.output_head.data = rw.token_embd.ptr();
  rw.output_norm = rand_norm(static_cast<size_t>(n_embd));

  s.bytes_head = static_cast<uint64_t>(n_vocab) * rw.token_embd.row_bytes();
  s.bytes_norms = static_cast<uint64_t>(n_embd) * sizeof(float);
  s.layers.resize(n_layer);
  s.layer_attn_bytes.resize(n_layer, 0);
  s.layer_ffn_bytes.resize(n_layer, 0);
  rw.layers.resize(n_layer);

  for (int l = 0; l < n_layer; ++l) {
    const bool is_global = (l == n_layer - 1) || (((l + 1) % 3) == 0);
    auto& ls = s.layers[l];
    ls.layer_idx = l;
    ls.is_sliding = !is_global;
    ls.sliding_window = is_global ? 0 : swa_window;
    ls.k_eq_v = is_global;
    ls.has_v_norm = true;
    ls.head_dim = is_global ? 512 : 256;
    ls.n_head = std::max(2, n_embd / 256);
    ls.n_head_kv = is_global ? 1 : std::max(1, ls.n_head / 2);
    ls.rope_dim = is_global ? 128 : 256;
    ls.rope_proportional = is_global;
    ls.rope_base = is_global ? 1000000.0f : 10000.0f;
    ls.attn_scale = 1.0f;
    ls.n_ff = n_ff;
    ls.layer_attn_type = fitq_type;
    ls.layer_ffn_type = fitq_type;
    ls.has_qk_norm = true;
    ls.has_post_attn_norm = true;
    ls.has_post_ffn_norm = true;
    ls.has_layer_scalar = true;

    auto& lw = rw.layers[l];
    lw.attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.q_norm = rand_norm(static_cast<size_t>(ls.head_dim));
    lw.k_norm = rand_norm(static_cast<size_t>(ls.head_dim));
    const float k_temp = 1.0f / std::sqrt(static_cast<float>(ls.head_dim));
    for (float& kv : lw.k_norm) kv *= k_temp;
    lw.layer_scalar = 0.92f + 0.03f * static_cast<float>(l);
    lw.has_layer_scalar = true;

    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.q_dim()) * n_embd, emb_std),
                       ls.q_dim(), n_embd, lw.wq, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                       ls.kv_dim(), n_embd, lw.wk, use_gpu_encoder);
    if (!ls.k_eq_v) {
      encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                         ls.kv_dim(), n_embd, lw.wv, use_gpu_encoder);
    }
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_embd) * ls.q_dim(), 1.0f / std::sqrt(static_cast<float>(ls.q_dim()))),
                       n_embd, ls.q_dim(), lw.wo, use_gpu_encoder);

    const float ff_std = 1.0f / std::sqrt(static_cast<float>(n_ff));
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_gate, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_up, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_embd) * n_ff, ff_std),
                       n_embd, n_ff, lw.ffn_down, use_gpu_encoder);

    const uint64_t ab = lw.wq.owned.size() + lw.wk.owned.size() + lw.wv.owned.size() + lw.wo.owned.size();
    const uint64_t fb = lw.ffn_gate.owned.size() + lw.ffn_up.owned.size() + lw.ffn_down.owned.size();
    s.layer_attn_bytes[l] = ab;
    s.layer_ffn_bytes[l] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;
    s.bytes_norms += (4ull * n_embd + 2ull * ls.head_dim + 1ull) * sizeof(float);
  }
  return rw;
}

RawDenseWeights make_synthetic_gemma4_ple_fitq(int n_layer, int n_embd, int n_ff, int n_vocab, int ple_dim,
                                               uint32_t fitq_type, int swa_window, bool use_gpu_encoder) {
  RawDenseWeights rw = make_synthetic_gemma4_fitq(n_layer, n_embd, n_ff, n_vocab, fitq_type, swa_window, use_gpu_encoder);
  rw.spec.name = "Synthetic-Gemma4-E2B-PLE";
  rw.spec.ple_dim = ple_dim;
  std::mt19937 rng(20261222);
  auto rand_vec = [&](size_t n, float sc) {
    std::normal_distribution<float> dist(0.0f, sc);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  const int total_ple = n_layer * ple_dim;
  rw.ple_table.type = static_cast<uint32_t>(vx::GgmlType::F32);
  rw.ple_table.nrows = n_vocab;
  rw.ple_table.ncols = total_ple;
  const auto tbl_f32 = rand_vec(static_cast<size_t>(n_vocab) * static_cast<size_t>(total_ple), 0.05f);
  rw.ple_table.owned.resize(tbl_f32.size() * sizeof(float));
  std::memcpy(rw.ple_table.owned.data(), tbl_f32.data(), rw.ple_table.owned.size());
  rw.spec.bytes_ple_ram = rw.ple_table.owned.size();

  rw.ple_model_proj = rand_vec(static_cast<size_t>(total_ple) * static_cast<size_t>(n_embd),
                               1.0f / std::sqrt(static_cast<float>(n_embd)));
  rw.ple_proj_norm.assign(static_cast<size_t>(ple_dim), 0.1f);
  for (int l = 0; l < n_layer; ++l) {
    auto& lw = rw.layers[static_cast<size_t>(l)];
    lw.ple_inp_gate = rand_vec(static_cast<size_t>(ple_dim) * static_cast<size_t>(n_embd),
                               1.0f / std::sqrt(static_cast<float>(n_embd)));
    lw.ple_proj = rand_vec(static_cast<size_t>(n_embd) * static_cast<size_t>(ple_dim),
                           1.0f / std::sqrt(static_cast<float>(ple_dim)));
    lw.ple_post_norm.assign(static_cast<size_t>(n_embd), 0.05f);
  }
  return rw;
}

RawDenseWeights make_synthetic_muse_glimmer_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                                 uint32_t fitq_type, int swa_window, bool use_gpu_encoder) {
  if (n_embd % 128 != 0 || n_ff % 128 != 0) {
    vx::fail("make_synthetic_muse_glimmer_fitq: n_embd={} and n_ff={} must be multiples of 128", n_embd, n_ff);
  }
  RawDenseWeights rw;
  auto& s = rw.spec;
  s.name = "synthetic-muse-glimmer-fitq";
  s.arch_str = "muse_glimmer";
  s.family = model::Family::MuseGlimmer;
  s.act = model::ActKind::SwiGLU;
  s.n_layer = n_layer;
  s.n_embd = n_embd;
  s.n_vocab = n_vocab;
  s.ctx_train = 2048;
  s.rms_eps = 1e-5f;
  s.post_rms_eps = 1e-8f;
  s.has_embed_norm = true;
  s.rope_neox = true;
  s.embd_scale = 1.0f;
  s.output_multiplier = 0.19611613513818404f;
  s.final_logit_softcap = 20.0f;
  s.tied_lm_head = false;
  s.embd_type = fitq_type;
  s.head_type = fitq_type;
  s.attn_type = fitq_type;
  s.ffn_type = fitq_type;

  std::mt19937 rng(20261219);
  auto rand_vec = [&](size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  auto rand_norm = [&](size_t n) {
    std::uniform_real_distribution<float> dist(0.85f, 1.15f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };

  const float emb_std = 1.0f / std::sqrt(static_cast<float>(n_embd));
  encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_vocab) * n_embd, emb_std),
                     n_vocab, n_embd, rw.token_embd, use_gpu_encoder);
  encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_vocab) * n_embd, 0.06f),
                     n_vocab, n_embd, rw.output_head, use_gpu_encoder);
  rw.output_norm = rand_norm(static_cast<size_t>(n_embd));

  s.bytes_embd = static_cast<uint64_t>(n_vocab) * rw.token_embd.row_bytes();
  s.bytes_head = static_cast<uint64_t>(n_vocab) * rw.output_head.row_bytes();
  s.bytes_norms = static_cast<uint64_t>(n_embd) * sizeof(float);
  s.layers.resize(n_layer);
  s.layer_attn_bytes.resize(n_layer, 0);
  s.layer_ffn_bytes.resize(n_layer, 0);
  rw.layers.resize(n_layer);

  for (int l = 0; l < n_layer; ++l) {
    const bool is_global = ((l % 4) == 3) || (l == n_layer - 1);
    auto& ls = s.layers[l];
    ls.layer_idx = l;
    ls.is_sliding = !is_global;
    ls.sliding_window = is_global ? 0 : swa_window;
    ls.k_eq_v = false;
    ls.has_v_norm = false;
    ls.has_attn_gate = true;
    ls.head_dim = 128;
    ls.n_head = std::max(2, n_embd / 128);
    ls.n_head_kv = 2;
    ls.rope_dim = is_global ? 0 : 128;  // NoPE on global layers!
    ls.rope_proportional = false;
    ls.rope_base = is_global ? 0.0f : 500000.0f;
    ls.attn_scale = 1.0f / std::sqrt(128.0f);
    ls.qk_scale_factor = 3.87f;
    ls.n_ff = n_ff;
    ls.layer_attn_type = fitq_type;
    ls.layer_ffn_type = fitq_type;
    ls.has_qk_norm = true;
    ls.has_post_attn_norm = true;
    ls.has_post_ffn_norm = true;
    ls.has_layer_scalar = false;

    auto& lw = rw.layers[l];
    lw.attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.q_norm.assign(static_cast<size_t>(ls.head_dim), 3.87f);
    lw.k_norm.assign(static_cast<size_t>(ls.head_dim), 1.0f);

    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.q_dim()) * n_embd, emb_std),
                       ls.q_dim(), n_embd, lw.wq, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                       ls.kv_dim(), n_embd, lw.wk, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                       ls.kv_dim(), n_embd, lw.wv, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.q_dim()) * n_embd, emb_std),
                       ls.q_dim(), n_embd, lw.wgate, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_embd) * ls.q_dim(), 1.0f / std::sqrt(static_cast<float>(ls.q_dim()))),
                       n_embd, ls.q_dim(), lw.wo, use_gpu_encoder);

    const float ff_std = 1.0f / std::sqrt(static_cast<float>(n_ff));
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_gate, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_up, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_embd) * n_ff, ff_std),
                       n_embd, n_ff, lw.ffn_down, use_gpu_encoder);

    const uint64_t ab = lw.wq.owned.size() + lw.wk.owned.size() + lw.wv.owned.size() +
                        lw.wgate.owned.size() + lw.wo.owned.size();
    const uint64_t fb = lw.ffn_gate.owned.size() + lw.ffn_up.owned.size() + lw.ffn_down.owned.size();
    s.layer_attn_bytes[l] = ab;
    s.layer_ffn_bytes[l] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;
    s.bytes_norms += (4ull * n_embd + 2ull * ls.head_dim) * sizeof(float);
  }
  return rw;
}

GoldenCpuReference::GoldenCpuReference(const RawDenseWeights& weights, int max_seq, bool kv_int8)
    : w_(weights), max_seq_(max_seq), kv_fmt_(kv_int8 ? 1 : 0) {
  k_hist_.resize(w_.spec.n_layer);
  v_hist_.resize(w_.spec.n_layer);
  for (int l = 0; l < w_.spec.n_layer; ++l) {
    const size_t cap = static_cast<size_t>(max_seq_) * w_.spec.layers[l].kv_dim();
    k_hist_[l].assign(cap, 0.0f);
    v_hist_[l].assign(cap, 0.0f);
  }
}

void GoldenCpuReference::reset() {
  seq_len_ = 0;
}

void GoldenCpuReference::forward_token(int32_t token_id, float* logits_out) {
  const auto& s = w_.spec;
  if (seq_len_ >= max_seq_) vx::fail("GoldenCpuReference: seq_len {} >= max_seq {}", seq_len_, max_seq_);
  if (token_id < 0 || token_id >= s.n_vocab) vx::fail("GoldenCpuReference: invalid token_id={}", token_id);
  const int pos = seq_len_;
  const std::vector<float> empty_w;
  const float post_eps = s.effective_post_rms_eps();

  std::vector<float> x(static_cast<size_t>(s.n_embd));
  vx::quant::dequant_row(w_.token_embd.type,
                         w_.token_embd.ptr() + static_cast<size_t>(token_id) * w_.token_embd.row_bytes(),
                         s.n_embd, x.data());
  if (s.has_embed_norm) {
    ref_rmsnorm(x.data(), empty_w, s.n_embd, s.rms_eps, false, x.data());
  }
  for (float& v : x) v *= s.embd_scale;

  // Gemma-4 Small (E2B/E4B) Per-Layer Embeddings (PLE) precomputation:
  const bool use_ple = (s.ple_dim > 0) && (w_.ple_table.ptr() != nullptr) && !w_.ple_model_proj.empty();
  std::vector<float> ple_all;  // [n_layer * ple_dim]
  if (use_ple) {
    const int total_ple = s.n_layer * s.ple_dim;
    std::vector<float> tok_ple(static_cast<size_t>(total_ple));
    vx::quant::dequant_row(w_.ple_table.type,
                           w_.ple_table.ptr() + static_cast<size_t>(token_id) * w_.ple_table.row_bytes(),
                           total_ple, tok_ple.data());
    const float tok_sc = std::sqrt(static_cast<float>(s.ple_dim));
    for (float& v : tok_ple) v *= tok_sc;

    const float proj_inv_sc = 1.0f / std::sqrt(static_cast<float>(s.n_embd));
    std::vector<float> mod_proj(static_cast<size_t>(total_ple), 0.0f);
    for (int r = 0; r < total_ple; ++r) {
      const float* wr = w_.ple_model_proj.data() + static_cast<size_t>(r) * static_cast<size_t>(s.n_embd);
      double acc = 0.0;
      for (int k = 0; k < s.n_embd; ++k) acc += static_cast<double>(wr[k]) * x[k];
      mod_proj[static_cast<size_t>(r)] = static_cast<float>(acc) * proj_inv_sc;
    }
    ple_all.resize(static_cast<size_t>(total_ple));
    constexpr float kInvSqrt2 = 0.70710678118654752f;
    std::vector<float> tmp_norm(static_cast<size_t>(s.ple_dim));
    for (int l = 0; l < s.n_layer; ++l) {
      const size_t off = static_cast<size_t>(l) * static_cast<size_t>(s.ple_dim);
      ref_rmsnorm(mod_proj.data() + off, w_.ple_proj_norm, s.ple_dim, s.rms_eps, s.norm_add_unit_offset, tmp_norm.data());
      for (int d = 0; d < s.ple_dim; ++d) {
        ple_all[off + static_cast<size_t>(d)] = (tmp_norm[static_cast<size_t>(d)] + tok_ple[off + static_cast<size_t>(d)]) * kInvSqrt2;
      }
    }
  }

  std::vector<float> x_norm(static_cast<size_t>(s.n_embd));
  for (int l = 0; l < s.n_layer; ++l) {
    const auto& ls = s.layers[l];
    const auto& lw = w_.layers[l];
    const lora::LoraLayer* ll = (lora_ && l < static_cast<int>(lora_->layers.size())) ? &lora_->layers[static_cast<size_t>(l)] : nullptr;

    ref_rmsnorm(x.data(), lw.attn_norm, s.n_embd, s.rms_eps, s.norm_add_unit_offset, x_norm.data());

    std::vector<float> q(static_cast<size_t>(ls.q_dim()));
    std::vector<float> k_raw(static_cast<size_t>(ls.kv_dim()));
    std::vector<float> v_raw(static_cast<size_t>(ls.kv_dim()));
    std::vector<float> attn_gate;
    ref_matvec(lw.wq, x_norm.data(), q.data());
    if (ll) lora::apply_lora_vec_cpu(ll->wq, x_norm.data(), q.data());
    ref_matvec(lw.wk, x_norm.data(), k_raw.data());
    if (ll) lora::apply_lora_vec_cpu(ll->wk, x_norm.data(), k_raw.data());
    if (!ls.k_eq_v) {
      ref_matvec(lw.wv, x_norm.data(), v_raw.data());
      if (ll) lora::apply_lora_vec_cpu(ll->wv, x_norm.data(), v_raw.data());
    }
    if (ls.has_attn_gate) {
      attn_gate.resize(static_cast<size_t>(ls.q_dim()));
      ref_matvec(lw.wgate, x_norm.data(), attn_gate.data());
      if (ll) lora::apply_lora_vec_cpu(ll->wgate, x_norm.data(), attn_gate.data());
    }

    if (!lw.bq.empty()) for (int i = 0; i < ls.q_dim(); ++i) q[i] += lw.bq[i];
    if (!lw.bk.empty()) for (int i = 0; i < ls.kv_dim(); ++i) k_raw[i] += lw.bk[i];
    if (!ls.k_eq_v && !lw.bv.empty()) for (int i = 0; i < ls.kv_dim(); ++i) v_raw[i] += lw.bv[i];

    for (int h = 0; h < ls.n_head; ++h) {
      float* qh = q.data() + h * ls.head_dim;
      if (!lw.q_norm.empty()) {
        ref_rmsnorm(qh, lw.q_norm, ls.head_dim, s.rms_eps, s.norm_add_unit_offset, qh);
      }
      ref_rope_inplace(qh, ls.head_dim, ls.rope_dim, pos, ls.rope_base, s.rope_neox, ls.rope_proportional,
                       ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx);
    }

    float* k_dst = k_hist_[l].data() + static_cast<size_t>(pos) * ls.kv_dim();
    float* v_dst = v_hist_[l].data() + static_cast<size_t>(pos) * ls.kv_dim();
    for (int hkv = 0; hkv < ls.n_head_kv; ++hkv) {
      const float* kh_in = k_raw.data() + hkv * ls.head_dim;
      float* kh_out = k_dst + hkv * ls.head_dim;
      float* vh_out = v_dst + hkv * ls.head_dim;
      if (ls.k_eq_v) {
        ref_rmsnorm(kh_in, empty_w, ls.head_dim, s.rms_eps, false, vh_out);
      } else if (ls.has_v_norm) {
        ref_rmsnorm(v_raw.data() + hkv * ls.head_dim, empty_w, ls.head_dim, s.rms_eps, false, vh_out);
      } else {
        std::memcpy(vh_out, v_raw.data() + hkv * ls.head_dim, static_cast<size_t>(ls.head_dim) * sizeof(float));
      }
      if (!lw.k_norm.empty()) {
        ref_rmsnorm(kh_in, lw.k_norm, ls.head_dim, s.rms_eps, s.norm_add_unit_offset, kh_out);
      } else {
        std::memcpy(kh_out, kh_in, static_cast<size_t>(ls.head_dim) * sizeof(float));
      }
      ref_rope_inplace(kh_out, ls.head_dim, ls.rope_dim, pos, ls.rope_base, s.rope_neox, ls.rope_proportional,
                       ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx);
      if (kv_fmt_ == 2) {
        auto rademacher_sign = [](int d) -> float {
          constexpr uint32_t kMask[4] = {0x96A5C35Au, 0x695A3CA5u, 0xA5965AC3u, 0x5A69A53Cu};
          const uint32_t w = kMask[(d >> 5) & 3];
          return ((w >> (d & 31)) & 1u) ? -1.0f : 1.0f;
        };
        auto fwht_block_inplace = [](float* buf, int n) {
          for (int step = 1; step < n; step <<= 1) {
            for (int i = 0; i < n; i += (step << 1)) {
              for (int j = 0; j < step; ++j) {
                const float a = buf[i + j];
                const float b = buf[i + j + step];
                buf[i + j] = a + b;
                buf[i + j + step] = a - b;
              }
            }
          }
          const float inv_sq = 1.0f / std::sqrt(static_cast<float>(n));
          for (int i = 0; i < n; ++i) buf[i] *= inv_sq;
        };
        auto quant_deq_q4_fwht = [&](float* vec) {
          const int D = ls.head_dim;
          const int bs = ((D & 127) == 0) ? 128 : (((D & 31) == 0) ? 32 : 0);
          if (bs > 0) {
            for (int base = 0; base < D; base += bs) {
              for (int i = 0; i < bs; ++i) vec[base + i] *= rademacher_sign(i);
              fwht_block_inplace(vec + base, bs);
            }
          }
          float amax = 0.0f, sq_r = 0.0f;
          for (int d = 0; d < D; ++d) {
            amax = std::max(amax, std::fabs(vec[d]));
            sq_r += vec[d] * vec[d];
          }
          const float rms = std::sqrt(sq_r / static_cast<float>(D));
          const float clip = std::min(amax, std::max(2.55f * rms, 0.75f * amax));
          const float sc_f16 = vx::quant::fp16_to_fp32(vx::quant::fp32_to_fp16(clip * (1.0f / 16.0f)));
          const float inv = (clip > 1e-12f) ? (8.0f / clip) : 0.0f;
          for (int d = 0; d < D; ++d) {
            const int u = std::clamp(static_cast<int>(std::floor(vec[d] * inv + 8.0f)), 0, 15);
            vec[d] = static_cast<float>(2 * u - 15) * sc_f16;
          }
          if (bs > 0) {
            for (int base = 0; base < D; base += bs) {
              fwht_block_inplace(vec + base, bs);
              for (int i = 0; i < bs; ++i) vec[base + i] *= rademacher_sign(i);
            }
          }
        };
        quant_deq_q4_fwht(kh_out);
        quant_deq_q4_fwht(vh_out);
      } else if (kv_fmt_ == 1) {
        auto quant_deq_head = [&](float* vec) {
          float amax = 0.0f;
          for (int d = 0; d < ls.head_dim; ++d) amax = std::max(amax, std::fabs(vec[d]));
          const float sc_f16 = vx::quant::fp16_to_fp32(vx::quant::fp32_to_fp16(amax / 127.0f));
          const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
          for (int d = 0; d < ls.head_dim; ++d) {
            const int qv = static_cast<int>(std::nearbyint(std::clamp(vec[d] * inv, -127.0f, 127.0f)));
            vec[d] = static_cast<float>(qv) * sc_f16;
          }
        };
        quant_deq_head(kh_out);
        quant_deq_head(vh_out);
      } else {
        for (int d = 0; d < ls.head_dim; ++d) {
          kh_out[d] = vx::quant::fp16_to_fp32(vx::quant::fp32_to_fp16(kh_out[d]));
          vh_out[d] = vx::quant::fp16_to_fp32(vx::quant::fp32_to_fp16(vh_out[d]));
        }
      }
    }

    std::vector<float> attn_cat(static_cast<size_t>(ls.q_dim()), 0.0f);
    const int t_start = ls.is_sliding ? std::max(0, pos - ls.sliding_window + 1) : 0;
    for (int h = 0; h < ls.n_head; ++h) {
      const int hkv = (h * ls.n_head_kv) / ls.n_head;
      const float* qh = q.data() + h * ls.head_dim;
      std::vector<float> scores(static_cast<size_t>(pos - t_start + 1));
      float mx = -1e30f;
      for (int t = t_start; t <= pos; ++t) {
        const float* kt = k_hist_[l].data() + static_cast<size_t>(t) * ls.kv_dim() + hkv * ls.head_dim;
        double dot = 0.0;
        for (int d = 0; d < ls.head_dim; ++d) dot += static_cast<double>(qh[d]) * kt[d];
        float sc = static_cast<float>(dot) * ls.attn_scale;
        if (ls.attn_softcap > 0.0f) sc = ls.attn_softcap * std::tanh(sc / ls.attn_softcap);
        scores[static_cast<size_t>(t - t_start)] = sc;
        mx = std::max(mx, sc);
      }
      double sum_e = 0.0;
      for (float& sc : scores) {
        sc = std::exp(sc - mx);
        sum_e += sc;
      }
      float* oh = attn_cat.data() + h * ls.head_dim;
      for (int t = t_start; t <= pos; ++t) {
        const float p = static_cast<float>(scores[static_cast<size_t>(t - t_start)] / sum_e);
        const float* vt = v_hist_[l].data() + static_cast<size_t>(t) * ls.kv_dim() + hkv * ls.head_dim;
        for (int d = 0; d < ls.head_dim; ++d) oh[d] += p * vt[d];
      }
    }

    if (ls.has_attn_gate) {
      for (int i = 0; i < ls.q_dim(); ++i) {
        attn_cat[static_cast<size_t>(i)] *= 1.0f / (1.0f + std::exp(-attn_gate[static_cast<size_t>(i)]));
      }
    }

    std::vector<float> attn_proj(static_cast<size_t>(s.n_embd));
    ref_matvec(lw.wo, attn_cat.data(), attn_proj.data());
    if (ll) lora::apply_lora_vec_cpu(ll->wo, attn_cat.data(), attn_proj.data());
    if (ls.has_post_attn_norm && !lw.post_attn_norm.empty()) {
      ref_rmsnorm(attn_proj.data(), lw.post_attn_norm, s.n_embd, post_eps, s.norm_add_unit_offset, attn_proj.data());
    }
    for (int i = 0; i < s.n_embd; ++i) x[i] += attn_proj[i];

    ref_rmsnorm(x.data(), lw.ffn_norm, s.n_embd, s.rms_eps, s.norm_add_unit_offset, x_norm.data());
    std::vector<float> gate(static_cast<size_t>(ls.n_ff));
    std::vector<float> up(static_cast<size_t>(ls.n_ff));
    std::vector<float> h_ff(static_cast<size_t>(ls.n_ff));
    ref_matvec(lw.ffn_gate, x_norm.data(), gate.data());
    if (ll) lora::apply_lora_vec_cpu(ll->ffn_gate, x_norm.data(), gate.data());
    ref_matvec(lw.ffn_up, x_norm.data(), up.data());
    if (ll) lora::apply_lora_vec_cpu(ll->ffn_up, x_norm.data(), up.data());
    for (int i = 0; i < ls.n_ff; ++i) {
      h_ff[i] = kern::cpu::apply_glu_gate(s.act, gate[i], up[i]);
    }
    std::vector<float> ffn_out(static_cast<size_t>(s.n_embd));
    ref_matvec(lw.ffn_down, h_ff.data(), ffn_out.data());
    if (ll) lora::apply_lora_vec_cpu(ll->ffn_down, h_ff.data(), ffn_out.data());
    if (ls.has_post_ffn_norm && !lw.post_ffn_norm.empty()) {
      ref_rmsnorm(ffn_out.data(), lw.post_ffn_norm, s.n_embd, post_eps, s.norm_add_unit_offset, ffn_out.data());
    }
    for (int i = 0; i < s.n_embd; ++i) x[i] += ffn_out[i];

    // Gemma-4 Small (E2B / E4B) Per-Layer Embedding Injection:
    if (use_ple && !lw.ple_inp_gate.empty() && !lw.ple_proj.empty()) {
      const float* pl_inp = ple_all.data() + static_cast<size_t>(l) * static_cast<size_t>(s.ple_dim);
      std::vector<float> pgate(static_cast<size_t>(s.ple_dim), 0.0f);
      for (int d = 0; d < s.ple_dim; ++d) {
        const float* gr = lw.ple_inp_gate.data() + static_cast<size_t>(d) * static_cast<size_t>(s.n_embd);
        double acc = 0.0;
        for (int k = 0; k < s.n_embd; ++k) acc += static_cast<double>(gr[k]) * x[k];
        pgate[static_cast<size_t>(d)] = kern::cpu::apply_glu_gate(model::ActKind::GeGLU, static_cast<float>(acc), pl_inp[d]);
      }
      std::vector<float> pproj(static_cast<size_t>(s.n_embd), 0.0f);
      for (int o = 0; o < s.n_embd; ++o) {
        const float* pr = lw.ple_proj.data() + static_cast<size_t>(o) * static_cast<size_t>(s.ple_dim);
        double acc = 0.0;
        for (int d = 0; d < s.ple_dim; ++d) acc += static_cast<double>(pr[d]) * pgate[static_cast<size_t>(d)];
        pproj[static_cast<size_t>(o)] = static_cast<float>(acc);
      }
      if (!lw.ple_post_norm.empty()) {
        ref_rmsnorm(pproj.data(), lw.ple_post_norm, s.n_embd, post_eps, s.norm_add_unit_offset, pproj.data());
      }
      for (int i = 0; i < s.n_embd; ++i) x[i] += pproj[i];
    }

    if (lw.has_layer_scalar) {
      for (int i = 0; i < s.n_embd; ++i) x[i] *= lw.layer_scalar;
    }
  }

  ref_rmsnorm(x.data(), w_.output_norm, s.n_embd, s.rms_eps, s.norm_add_unit_offset, x_norm.data());
  ref_matvec(w_.output_head, x_norm.data(), logits_out);
  for (int i = 0; i < s.n_vocab; ++i) {
    float v = logits_out[i] * s.output_multiplier;
    if (s.final_logit_softcap > 0.0f) {
      v = s.final_logit_softcap * std::tanh(v / s.final_logit_softcap);
    }
    logits_out[i] = v;
  }
  ++seq_len_;
}

}  // namespace axd::ref
