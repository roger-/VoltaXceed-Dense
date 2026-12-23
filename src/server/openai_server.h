#pragma once
// Zero-dependency OpenAI-Compatible Local HTTP/1.1 + SSE Inference Server for VoltaXceed-Dense (`vxd serve`).
//
// Features:
//   - Endpoints:
//       * `GET /`                    : Built-in zero-dependency Dark-Mode Browser Chat Playground (live SSE + telemetry)
//       * `GET /health`, `HEAD /health` : Health & engine status JSON
//       * `GET /v1/models`, `GET /v1/models/{id}` : OpenAI-compatible model listing & lookup
//       * `POST /v1/chat/completions`, `POST /chat/completions` : Non-streaming & SSE streaming, Vision, Tools (ATEM), JSON Schema
//       * `POST /v1/completions`, `POST /completions` : Legacy OpenAI text completions (streaming & non-streaming)
//       * `OPTIONS *`                : CORS preflight (`204 No Content`)
//   - Multi-Turn Zero-Reprefill KV Prefix Cache Reuse:
//       * Computes Longest-Common-Prefix (`LCP`) against the synchronized target + DFlash KV cache state,
//         safely rewinding/reusing SWA circular ring + global KV slots and reporting `cached_tokens`.
//   - OpenAI Structured Outputs (`response_format`):
//       * Compiles `response_format.json_schema.schema` (or `json_object`) into `axd::spec::JsonSchemaGrammar`
//         for 100% lossless speculative Byte-Trie constrained decoding.
//   - Multi-family Chat Templates (`MuseGlimmer` 1.5 multi-segment + ATEM tool calling, `Gemma4`, `Gemma2/3`, `Qwen`, `Llama`).
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model/dense_model.h"
#include "spec/json_grammar.h"
#include "tokenizer/tokenizer.h"

#if defined(AXD_HAVE_CUDA)
#include "engine/hybrid_engine.h"
#include "plan/dense_planner.h"
#include "spec/dflash_drafter.h"
#include "spec/speculative.h"
#include "vision/vision_encoder.h"
#endif

namespace axd::server {

// Minimal RFC 8259 JSON DOM value + serializer (`parse` & `dump`) for HTTP request bodies and nested JSON Schemas.
struct JsonValue {
  enum class Kind : uint8_t {
    Null = 0,
    Bool = 1,
    Number = 2,
    String = 3,
    Array = 4,
    Object = 5,
  };

  Kind kind = Kind::Null;
  bool b = false;
  double num = 0.0;
  int64_t i64 = 0;
  bool is_int = false;
  std::string str;
  std::vector<JsonValue> arr;
  std::vector<std::pair<std::string, JsonValue>> obj;

  bool is_null() const { return kind == Kind::Null; }
  bool is_bool() const { return kind == Kind::Bool; }
  bool is_number() const { return kind == Kind::Number; }
  bool is_string() const { return kind == Kind::String; }
  bool is_array() const { return kind == Kind::Array; }
  bool is_object() const { return kind == Kind::Object; }

  const JsonValue* find(std::string_view key) const;
  std::string as_string(std::string_view def = "") const;
  double as_double(double def = 0.0) const;
  int64_t as_int64(int64_t def = 0) const;
  bool as_bool(bool def = false) const;

  std::string dump() const;
  static JsonValue parse(std::string_view src);
};

inline constexpr std::string_view kImagePlaceholderSentinel = "\x1F<VXD_IMG>\x1F";

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments;  // Canonical JSON object string
};

struct ToolDef {
  std::string name;
  std::string description;
  std::string parameters_json;  // JSON Schema object string
  bool strict = false;          // OpenAI Structured Tool Calling (`function.strict: true`)
};

enum class ToolChoiceMode : uint8_t {
  Auto = 0,
  None = 1,
  Required = 2,
  Specific = 3,
};

struct ToolCallPolicy {
  ToolChoiceMode mode = ToolChoiceMode::Auto;
  std::string forced_name;
  std::vector<std::string> allowed_names;
  bool parallel_tool_calls = true;

  bool allows_any_tool() const { return mode != ToolChoiceMode::None && !allowed_names.empty(); }
  bool requires_tool_call() const {
    return mode == ToolChoiceMode::Required || mode == ToolChoiceMode::Specific;
  }
  bool is_tool_allowed(std::string_view name) const;
};

bool parse_tool_choice_policy(const JsonValue* tool_choice_val,
                              const std::vector<ToolDef>& tools,
                              ToolCallPolicy& out,
                              std::string& err_out);

bool validate_tool_choice_runtime_support(model::Family family,
                                          const ToolCallPolicy& policy,
                                          bool has_response_format,
                                          std::string& err_out);

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
  std::vector<std::string> images;
  std::vector<ToolCall> tool_calls = {};
  std::string tool_call_id = {};
  std::string name = {};
};

// Automatic reasoning router for `MuseGlimmer` (`--reasoning-effort auto`):
// Only disables thinking automatically when `has_json_schema == true` (preserving model reasoning on code/debugging/prose).
bool should_use_muse_thinking_auto(const std::vector<ChatMessage>& messages,
                                   bool has_json_schema = false);

// Formats multi-turn chat messages according to the target model family (`MuseGlimmer`, `Gemma4`, `Gemma2/3`, `Qwen`, `Llama`).
// For `MuseGlimmer`, `reasoning_effort` accepts `"auto"`, `"low"` (8), `"medium"` (32), `"high"` (256), `"xhigh"` (512), or `"none"` (0 / direct `to=user`).
// For `Qwen`, pass `arch_str` (e.g. `"qwen3"` vs `"qwen2"`) so `<think>\n\n</think>\n\n` is only emitted for Qwen3 thinking-capable architectures.
std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 bool enable_thinking = false,
                                 std::string_view reasoning_effort = "",
                                 const std::vector<ToolDef>& tools = {},
                                 std::string_view tool_choice = "auto",
                                 bool force_direct_user_prefill = false,
                                 std::string_view arch_str = "");

// Injection-safe chat message tokenizer: encodes control framing with `parse_special = true` and untrusted
// message bodies with `parse_special = false` (preventing special-token & image-sentinel forgery across all families).
std::vector<int32_t> encode_chat_messages(const tok::Tokenizer& tok,
                                          model::Family family,
                                          const std::vector<ChatMessage>& messages,
                                          bool enable_thinking = false,
                                          std::string_view reasoning_effort = "",
                                          const std::vector<ToolDef>& tools = {},
                                          std::string_view tool_choice = "auto",
                                          bool force_direct_user_prefill = false,
                                          std::string_view arch_str = "");

// Parses Muse-Glimmer 1.5 ATEM `<atem:function_calls><atem:invoke name="..."><atem:parameter ...>` blocks
// (and raw JSON object fallback under `to=<tool_name>`) into OpenAI `ToolCall` records.
// Only confirmed closed tags (or explicit self-closing `/>`) are accepted; when `policy != nullptr`,
// only tool calls allowed by `policy` are returned.
std::vector<ToolCall> parse_atem_function_calls(std::string_view body,
                                                std::string_view default_recipient,
                                                uint64_t& call_seq,
                                                const std::vector<ToolDef>* tools = nullptr,
                                                const ToolCallPolicy* policy = nullptr);

// Stateful Multi-Segment Muse-Glimmer 1.5 Recipient & ATEM Tool Call Stream Parser.
// Reusable across both HTTP/SSE (`OpenAIServer`) and CLI (`vxd run`).
// Re-arms on every `<|eom|>` and `<|start|>`, strips `assistant to=<recipient>` headers 100%,
// routes `to=self` -> `reasoning_content`, `to=user`/`to=commentary` -> `content`,
// and `to=<tool_name>` -> parsed OpenAI `tool_calls`.
class MuseStreamParser {
 public:
  enum class State : uint8_t {
    HeaderWaitStart = 0,
    HeaderAccum = 1,
    BodySelf = 2,
    BodyUser = 3,
    BodyCommentary = 4,
    BodyTool = 5,
  };

  struct StepOutput {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<ToolCall> completed_tool_calls;
    bool is_content_token = false;
    bool exited_self_segment = false;
    bool hit_foreign_turn_header = false;
    bool discarded_incomplete_tool_call = false;
  };

  explicit MuseStreamParser(const tok::Tokenizer& tok,
                            State initial_state = State::HeaderAccum,
                            int32_t start_tok_id = -1,
                            int32_t message_tok_id = -1,
                            int32_t eom_tok_id = -1,
                            int32_t eot_tok_id = -1,
                            const std::vector<ToolDef>* tools = nullptr,
                            uint64_t initial_call_seq = 0,
                            const ToolCallPolicy* policy = nullptr);

  StepOutput push(int32_t tok_id);
  StepOutput flush(bool truncated = false);

  State state() const { return state_; }
  const std::string& current_recipient() const { return current_recipient_; }
  const std::string& tool_buf() const { return tool_buf_; }

 private:
  void finish_current_body(StepOutput& out, bool final_flush, bool truncated = false);
  bool transition_from_header(StepOutput& out);

  const tok::Tokenizer& tok_;
  State state_ = State::HeaderAccum;
  int32_t start_tok_id_ = -1;
  int32_t message_tok_id_ = -1;
  int32_t eom_tok_id_ = -1;
  int32_t eot_tok_id_ = -1;
  const std::vector<ToolDef>* tools_ = nullptr;
  const ToolCallPolicy* policy_ = nullptr;
  uint64_t call_seq_ = 0;
  size_t emitted_tool_calls_ = 0;

  tok::StreamDecoder header_dec_;
  tok::StreamDecoder reasoning_dec_;
  tok::StreamDecoder content_dec_;
  tok::StreamDecoder tool_dec_;

  std::string header_buf_;
  std::string current_recipient_;
  std::string tool_buf_;
};

// HTTP security, URI, prompt, and sampling helpers (unit-testable without sockets or CUDA).
struct ServerConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 8080;
  std::string model_id = "voltaxceed-dense";
  int default_spec_window = 16;
  int batch_spec_m_cap = 32;
  bool enable_batched_spec = true;
  int max_context = 4096;
  int chunked_prefill_size = 512;
  float default_relax_r = 0.0f;
  float default_relax_r_prose = 0.0f;
  std::string api_key;
  std::string cors_origin;   // Empty = localhost-only default; "*" or explicit origin overrides CORS header
  bool allow_local_images = false;
  bool allow_remote_images = false;
  int max_connections = 64;
  bool router_mode = false;
  int models_max = 1;
};

struct ModelCatalogInfo {
  std::string id;
  std::string family;
  std::string quant;
  uint64_t size_bytes = 0;
  uint64_t vram_bytes = 0;
  int context_length = 4096;
  bool loaded = false;
  bool has_vision = false;
  bool has_tools = false;
  bool has_thinking = false;
  bool has_drafter = false;
};

int resolve_default_max_tokens();

struct CompletionsPromptItem {
  bool is_tokens = false;
  std::string text;
  std::vector<int32_t> tokens;
};

struct TokenLogprobEntry {
  int32_t token_id = 0;
  std::string token;
  float logprob = 0.0f;
  std::vector<std::pair<std::string, float>> top_logprobs;
  int text_offset = 0;
};

struct ParsedSamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  float min_p = 0.0f;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  std::vector<std::pair<int32_t, float>> logit_bias;
  int max_tokens = 512;
  bool has_seed = false;
  uint64_t seed = 42;
};

bool is_auth_exempt_endpoint(std::string_view method, std::string_view path);
bool verify_bearer_auth(std::string_view api_key,
                        std::string_view method,
                        std::string_view path,
                        std::string_view authorization_header);
bool verify_x_api_key_auth(std::string_view api_key,
                           std::string_view method,
                           std::string_view path,
                           std::string_view x_api_key_header);
std::string resolve_cors_origin(std::string_view req_origin, bool has_api_key);
std::string resolve_cors_origin(std::string_view req_origin,
                                bool has_api_key,
                                std::string_view configured_cors_origin);
bool parse_strict_content_length(std::string_view sv, size_t max_bytes, size_t& out_len, bool& out_too_large);
bool should_http_keep_alive(std::string_view http_version, std::string_view connection_hdr);
std::string base64_encode(std::span<const uint8_t> data);
bool percent_decode_uri_segment(std::string_view raw, std::string& decoded_out);
bool parse_completions_prompt(const JsonValue& body, std::string& prompt_out, std::string& err_out);
bool parse_completions_prompts(const JsonValue& body,
                               int vocab_size,
                               std::vector<CompletionsPromptItem>& out,
                               std::string& err_out);
bool parse_sampling_params_from_json(const JsonValue& body,
                                     int max_context,
                                     int vocab_size,
                                     ParsedSamplingParams& out,
                                     std::string& err_out);
std::string_view playground_html_view();

// Streaming string stop-sequence holdback filter:
// Buffers only the shortest trailing suffix that is a proper prefix of any configured `stop` string,
// flushing safe bytes immediately and returning `true` the instant any stop sequence matches.
class StopSequenceFilter {
 public:
  explicit StopSequenceFilter(std::vector<std::string> stops);

  // Appends `chunk`, writes safe non-matching prefix bytes to `emit_out`, and returns `true` if a stop string matched.
  bool push(std::string_view chunk, std::string& emit_out);

  // Flushes any remaining held-back partial prefix when generation ends naturally without hitting a stop string.
  std::string flush();

  bool hit_stop() const { return hit_; }
  const std::string& matched_stop() const { return matched_stop_; }

 private:
  std::vector<std::string> stops_;
  std::string pending_;
  std::string matched_stop_;
  bool hit_ = false;
};

// Coordinates UTF-8 StreamDecoder buffering, StopSequenceFilter holdback, and TokenLogprobEntry emission
// across Completions, Muse Chat, and standard Chat so SSE chunks and non-streaming JSON never emit
// logprobs for stop-trimmed text or drop logprobs for multi-byte UTF-8 / held-back tokens.
class ContentStopLogprobFilter {
 public:
  explicit ContentStopLogprobFilter(std::vector<std::string> stops, int initial_text_offset = 0);

  void push_token_logprob(const TokenLogprobEntry& lp);
  bool push_decoded(std::string_view decoded_chunk,
                    std::string& emit_out,
                    std::vector<TokenLogprobEntry>& released_lps_out);
  void flush(std::string_view decoder_tail,
             std::string& emit_out,
             std::vector<TokenLogprobEntry>& released_lps_out);

  bool hit_stop() const { return stop_filter_.hit_stop(); }
  const std::string& matched_stop() const { return stop_filter_.matched_stop(); }

 private:
  struct HeldLogprob {
    size_t start_byte = 0;
    size_t end_byte = 0;
    TokenLogprobEntry lp;
  };

  void commit_decoded_lps(size_t seg_start, size_t seg_end);
  void release_confirmed_lps(std::vector<TokenLogprobEntry>& released_lps_out);

  StopSequenceFilter stop_filter_;
  int initial_text_offset_ = 0;
  size_t decoded_bytes_total_ = 0;
  size_t emitted_bytes_total_ = 0;
  std::vector<TokenLogprobEntry> utf8_pending_lps_;
  std::deque<HeldLogprob> stop_pending_lps_;
};

// Exact worst-case remaining physical KV pages needed by a request from `cur_seq_len` through
// completion (`prompt_len + max_tokens`), including +1 Copy-on-Write slack when mid-page.
inline int compute_remaining_kv_blocks_needed(int cur_seq_len,
                                              int prompt_len,
                                              int max_tokens,
                                              int page_size = 16) {
  const int ps = (page_size > 0) ? page_size : 16;
  const int cur = (cur_seq_len > 0) ? cur_seq_len : 0;
  const int cur_blks = (cur + ps - 1) / ps;
  const int target_len = (prompt_len > 0 ? prompt_len : 0) + (max_tokens > 0 ? max_tokens : 0);
  const int final_tokens = (target_len > cur) ? target_len : cur;
  const int final_blks = (final_tokens + ps - 1) / ps;
  const int cow_slack = (cur > 0 && (cur % ps) != 0) ? 1 : 0;
  const int growth = (final_blks > cur_blks) ? (final_blks - cur_blks) : 0;
  return growth + cow_slack;
}

inline bool can_admit_with_kv_reservation(int available_blocks,
                                          int active_reserved_blocks,
                                          int candidate_needed_blocks) {
  return available_blocks >= active_reserved_blocks + candidate_needed_blocks;
}

// Reusable thread-safe one-shot worker join guard shared by `ActiveRuntime::stop_scheduler()` and
// host unit tests (P1-6 + CX R2 P0-1): NEVER skips `join()` when `stop_requested_` was already set
// by a fatal worker exception, and serializes concurrent callers so `join()` runs at most once.
class SafeThreadStopper {
 public:
  void signal_and_join(std::atomic<bool>& stop_flag,
                       std::condition_variable* cv,
                       std::thread& th) {
    stop_flag.store(true, std::memory_order_release);
    if (cv) cv->notify_all();
    std::lock_guard<std::mutex> lk(join_mu_);
    if (th.joinable()) {
      th.join();
    }
  }

 private:
  std::mutex join_mu_;
};

// Host-testable Router Mode & Single-Model lifecycle / health state machine mirroring `OpenAIServer`'s
// exact locking & validation invariants (P1-9 unload guard, P1-10 unknown-model 404 before unload,
// P1-11 fatal scheduler exception -> /health 503, and CX P1 #7 atomic verify-to-lease lock holding).
struct RouterHealthSnapshot {
  int http_status = 200;
  std::string status;  // "ok", "loading", "error", "unloaded"
  std::string model;
  std::string error;
  bool loaded = false;
};

class RouterLifecycleController {
 public:
  struct Handle {
    std::string model_id;
    std::atomic<bool> active{true};
    mutable std::mutex fatal_mu;
    std::string fatal_error;
  };
  struct Lease {
    std::shared_lock<std::shared_mutex> lock;
    std::shared_ptr<Handle> handle;
  };
  using LoaderFn = std::function<std::shared_ptr<Handle>(const std::string& model_id)>;

  explicit RouterLifecycleController(bool router_mode = false) : router_mode_(router_mode) {}

  void set_catalog(std::vector<std::string> ids);
  void set_loader(LoaderFn loader);
  void install_initial(std::shared_ptr<Handle> h);
  void report_scheduler_fatal(const std::shared_ptr<Handle>& h, const std::string& err);

  // Refuses (`400`) when no `loader_` is registered (P1-9), preventing bricking single-model servers.
  bool try_unload(int& out_http, std::string& err_out);

  // Validates catalog BEFORE unloading active model (P1-10 -> `404`), and returns a pinned `Lease`
  // holding `shared_lock(runtime_mu_)` continuously from verification through inference (CX P1 #7)!
  bool acquire_lease(const std::string& requested_model,
                     bool strict_model_match,
                     Lease& out_lease,
                     int& out_http,
                     std::string& err_out);

  RouterHealthSnapshot health() const;
  std::string active_model_id() const;

 private:
  bool catalog_contains_unlocked(const std::string& id) const;

  bool router_mode_ = false;
  mutable std::shared_mutex runtime_mu_;
  std::mutex swap_mu_;
  std::shared_ptr<Handle> active_;
  std::vector<std::string> catalog_;
  LoaderFn loader_;
  bool loading_ = false;
  std::string loading_model_;
  std::string load_error_;
};

class ResponseStateStore;
struct CanonicalChatInput;
struct CanonicalChatOutcome;

// P1-1 / P1-3 / P1-8: Unified zero-allocation `noexcept` shared-sink & fatal request completion helpers!
//   - `complete_shared_sink_child_error_noexcept`: once `sink_child_completed.exchange(true)` is claimed,
//     ALL potentially-throwing operations (string copies, SSE finalize) are isolated inside try/catch so
//     `finished_children += 1` and `cv.notify_all()` ALWAYS execute `noexcept` (P1-1).
//   - `complete_batch_request_fatal_noexcept`: NEVER overwrites `error_status` on a request that ALREADY
//     completed/terminated (e.g. single SSE stream after headers + error + `[DONE]`, P1-3), while still
//     independently recovering any incomplete shared-sink child counter!
//   - `complete_embedding_request_fatal_noexcept`: ALWAYS sets `finished = true` & notifies `cv` even on `bad_alloc`.
template <typename BatchReqT, typename OnAllDoneLockedFn>
void complete_shared_sink_child_error_noexcept(BatchReqT& req,
                                               int status,
                                               std::string_view status_text,
                                               std::string_view message,
                                               OnAllDoneLockedFn&& on_all_done_locked) noexcept {
  if (!req.multi_choice || !req.shared_sink) return;
  if (req.sink_child_completed.exchange(true, std::memory_order_acq_rel)) return;
  {
    std::lock_guard<std::mutex> slk(req.shared_sink->mu);
    if (req.shared_sink->first_error_status == 0) {
      req.shared_sink->first_error_status = status;
      try {
        req.shared_sink->first_error_text.assign(status_text);
        req.shared_sink->first_error_msg.assign(message);
      } catch (...) {
      }
    }
    req.shared_sink->finished_children += 1;
    try {
      on_all_done_locked(*req.shared_sink);
    } catch (...) {
    }
  }
  req.shared_sink->cv.notify_all();
}

template <typename BatchReqT>
void complete_batch_request_fatal_noexcept(BatchReqT& req,
                                           int status,
                                           std::string_view status_text,
                                           std::string_view message) noexcept {
  bool need_notify_req = false;
  {
    std::lock_guard<std::mutex> lk(req.mu);
    // P1-3: NEVER mutate `error_status` if this request already completed OR already pushed HTTP 200 SSE
    // headers onto its single-stream socket (would append a corrupt `HTTP/1.1 500` after an active SSE body!).
    if (!req.finished) {
      const bool sse_committed = req.sse_headers_pushed.load(std::memory_order_acquire);
      if (!sse_committed && req.error_status == 0) {
        req.error_status = status;
        try {
          req.error_status_text.assign(status_text);
          req.error_msg.assign(message);
        } catch (...) {
        }
      }
      req.finished = true;
      need_notify_req = true;
    }
  }
  if (need_notify_req) req.cv.notify_all();

  // Decoupled from `req.finished`: if `fail()` threw AFTER setting `req.finished` but BEFORE claiming
  // the shared sink counter, still guarantee `finished_children += 1` + notify!
  complete_shared_sink_child_error_noexcept(req, status, status_text, message, [](auto&) {});
}

template <typename EmbedReqT>
void complete_embedding_request_fatal_noexcept(EmbedReqT& er,
                                               int status,
                                               std::string_view status_text,
                                               std::string_view message) noexcept {
  bool need_notify = false;
  {
    std::lock_guard<std::mutex> elk(er.mu);
    if (!er.finished) {
      if (er.error_status == 0) {
        er.error_status = status;
        try {
          er.error_status_text.assign(status_text);
          er.error_msg.assign(message);
        } catch (...) {
        }
      }
      er.finished = true;
      need_notify = true;
    }
  }
  if (need_notify) er.cv.notify_all();
}

#if defined(AXD_HAVE_CUDA)

// Expands each single `vision_spec.image_token_id` (`<|patch|>`) placeholder in `raw_prompt_ids` into
// `[image_start_token_id, N_merged x image_token_id, image_end_token_id]` and emits matching `MultimodalEmbedSpan`s.
void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<vision::VisionEncodeResult>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out);

struct LoadedModelRuntime {
  std::string model_id;
  engine::HybridDenseEngine* target = nullptr;
  engine::HybridDenseEngine* companion_drafter = nullptr;
  spec::DFlashDrafter* dflash_drafter = nullptr;
  vision::VisionEncoder* vision_encoder = nullptr;
  const tok::Tokenizer* tokenizer = nullptr;
  int max_context = 4096;
  int default_spec_window = 0;   // <= 0 = inherit ServerConfig::default_spec_window
  std::string quant_hint;
  uint64_t size_bytes = 0;
  uint64_t vram_bytes = 0;
  int batch_spec_m_cap = 0;
  int enable_batched_spec = -1;  // -1 = inherit ServerConfig, 0 = off, 1 = on
  std::shared_ptr<void> owner_keepalive;
};

using RouterModelLoader = std::function<LoadedModelRuntime(const std::string& model_id)>;

class OpenAIServer {
 public:
  // Classic synchronous constructor (backwards compatible): immediately installs a ready runtime.
  OpenAIServer(engine::HybridDenseEngine& target,
               engine::HybridDenseEngine* companion_drafter,
               spec::DFlashDrafter* dflash_drafter,
               const tok::Tokenizer& tokenizer,
               ServerConfig cfg,
               vision::VisionEncoder* vision_encoder = nullptr);

  // Async-loading / Router Mode constructor: binds socket immediately (`/health` returns `503 loading`)
  // until `install_runtime(...)` completes or a Router Mode client requests a model.
  explicit OpenAIServer(ServerConfig cfg);

  ~OpenAIServer();

  OpenAIServer(const OpenAIServer&) = delete;
  OpenAIServer& operator=(const OpenAIServer&) = delete;

  void set_model_catalog(std::vector<ModelCatalogInfo> catalog);
  void set_model_loader(RouterModelLoader loader);
  void set_loading_state(bool loading, std::string model_label = {}, std::string error_msg = {});
  bool load_initial_runtime(const std::string& model_id,
                            std::function<LoadedModelRuntime()> loader,
                            std::string& err_out);
  void install_runtime(LoadedModelRuntime rt);
  void unload_runtime();

  // Eagerly binds and listens on `cfg_.host:cfg_.port` (idempotent) so `/health` responds immediately while loading.
  void bind_listening_socket();

  // Serves HTTP/1.1 + SSE + NDJSON requests until `request_stop()` or process termination.
  void serve_forever();
  // Async-signal-safe stop trigger (safe to invoke directly from SIGINT/SIGTERM handlers).
  void request_stop();

  struct StreamSink;
  struct BatchRequest;
  struct EmbeddingRequest;
  struct ActiveRuntime;

 private:
  struct WorkerSlot {
    std::thread th;
    std::atomic<bool> done{false};
  };

  struct SlotSnapshot {
    int id = 0;
    std::string state = "idle";  // "idle", "prefilling", "decoding", "solo"
    uint64_t req_id = 0;
    int seq_len = 0;
    int n_decoded = 0;
    int cached_tokens = 0;
  };
  struct SlotKvCache {
    std::vector<int32_t> tokens;
    std::vector<uint64_t> img_hashes;
    std::vector<vision::VisionEncodeResult> img_results;
    uint64_t last_used_seq = 0;
  };

  struct RuntimeLease {
    std::shared_lock<std::shared_mutex> lock;
    std::shared_ptr<ActiveRuntime> rt;
  };

  void reap_finished_workers();
  void join_all_workers();
  void handle_client(uintptr_t sock_handle);
  bool acquire_runtime_lease(const std::string& requested_model,
                             bool strict_model_match,
                             RuntimeLease& out_lease,
                             int& out_http_status,
                             std::string& err_out);
  bool ensure_model_loaded(const std::string& requested_model,
                           bool strict_model_match,
                           int& out_http_status,
                           std::string& err_out);
  std::vector<ModelCatalogInfo> snapshot_catalog_unlocked() const;

  struct PreparedCanonicalPrompt {
    ToolCallPolicy tool_policy;
    std::string tool_choice = "auto";
    bool is_muse = false;
    bool has_json_schema = false;
    bool active_tools = false;
    bool enable_thinking = false;
    std::string reasoning_effort;
    bool force_direct_user_prefill = false;
    bool muse_direct_user_prefill = false;
    std::vector<int32_t> raw_prompt_ids;
    std::vector<std::vector<uint8_t>> raw_img_buffers;
    std::vector<uint64_t> req_img_hashes;
  };
  bool prepare_canonical_prompt(ActiveRuntime& ar,
                                const CanonicalChatInput& in,
                                PreparedCanonicalPrompt& out,
                                int& err_http,
                                std::string& err_msg);

  using CanonicalDeltaCallback =
      std::function<bool(std::string_view content_delta, std::string_view reasoning_delta, const ToolCall* tool_opt)>;
  using CanonicalStartCallback = std::function<bool(int prompt_tokens, int cached_prompt_tokens)>;
  bool run_canonical_chat(ActiveRuntime& ar,
                          const CanonicalChatInput& in,
                          uintptr_t sock_handle,
                          const std::string& req_id,
                          int64_t created_ts,
                          const CanonicalDeltaCallback& on_delta,
                          CanonicalChatOutcome& out,
                          int& err_http,
                          std::string& err_msg,
                          const CanonicalStartCallback& on_start = {});

  ServerConfig cfg_;
  int64_t server_start_unix_ = 0;
  std::unique_ptr<ResponseStateStore> response_store_;

  mutable std::shared_mutex runtime_mu_;
  std::mutex swap_mu_;
  std::shared_ptr<ActiveRuntime> active_rt_;
  std::vector<ModelCatalogInfo> catalog_;
  RouterModelLoader model_loader_;
  bool loading_ = false;
  std::string loading_model_;
  std::string load_error_;

  std::atomic<uint64_t> req_seq_{0};
  std::atomic<uint64_t> total_requests_{0};
  std::atomic<uint64_t> completed_requests_{0};
  std::atomic<uint64_t> failed_requests_{0};
  std::atomic<uint64_t> total_prompt_tokens_{0};
  std::atomic<uint64_t> total_cached_prompt_tokens_{0};
  std::atomic<uint64_t> total_generated_tokens_{0};

  std::mutex workers_mu_;
  std::vector<std::unique_ptr<WorkerSlot>> workers_;

  std::mutex listen_mu_;
  uintptr_t listen_sock_ = static_cast<uintptr_t>(-1);
  bool listen_sock_valid_ = false;
  std::atomic<bool> stop_requested_{false};
};

#endif  // AXD_HAVE_CUDA

}  // namespace axd::server
