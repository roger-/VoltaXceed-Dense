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
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "model/dense_model.h"
#include "spec/json_grammar.h"
#include "tokenizer/tokenizer.h"

#if defined(AXD_HAVE_CUDA)
#include "engine/hybrid_engine.h"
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
};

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
std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 bool enable_thinking = false,
                                 std::string_view reasoning_effort = "",
                                 const std::vector<ToolDef>& tools = {},
                                 std::string_view tool_choice = "auto",
                                 bool force_direct_user_prefill = false);

// Injection-safe chat message tokenizer: encodes control framing with `parse_special = true` and untrusted
// message bodies with `parse_special = false` (preventing special-token & image-sentinel forgery across all families).
std::vector<int32_t> encode_chat_messages(const tok::Tokenizer& tok,
                                          model::Family family,
                                          const std::vector<ChatMessage>& messages,
                                          bool enable_thinking = false,
                                          std::string_view reasoning_effort = "",
                                          const std::vector<ToolDef>& tools = {},
                                          std::string_view tool_choice = "auto",
                                          bool force_direct_user_prefill = false);

// Parses Muse-Glimmer 1.5 ATEM `<atem:function_calls><atem:invoke name="..."><atem:parameter ...>` blocks
// (and raw JSON object fallback under `to=<tool_name>`) into OpenAI `ToolCall` records.
std::vector<ToolCall> parse_atem_function_calls(std::string_view body,
                                                std::string_view default_recipient,
                                                uint64_t& call_seq,
                                                const std::vector<ToolDef>* tools = nullptr);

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
    bool exited_self_segment = false;
    bool hit_foreign_turn_header = false;
  };

  explicit MuseStreamParser(const tok::Tokenizer& tok,
                            State initial_state = State::HeaderAccum,
                            int32_t start_tok_id = -1,
                            int32_t message_tok_id = -1,
                            int32_t eom_tok_id = -1,
                            int32_t eot_tok_id = -1,
                            const std::vector<ToolDef>* tools = nullptr,
                            uint64_t initial_call_seq = 0);

  StepOutput push(int32_t tok_id);
  StepOutput flush();

  State state() const { return state_; }
  const std::string& current_recipient() const { return current_recipient_; }

 private:
  void finish_current_body(StepOutput& out, bool final_flush);
  bool transition_from_header(StepOutput& out);

  const tok::Tokenizer& tok_;
  State state_ = State::HeaderAccum;
  int32_t start_tok_id_ = -1;
  int32_t message_tok_id_ = -1;
  int32_t eom_tok_id_ = -1;
  int32_t eot_tok_id_ = -1;
  const std::vector<ToolDef>* tools_ = nullptr;
  uint64_t call_seq_ = 0;

  tok::StreamDecoder header_dec_;
  tok::StreamDecoder reasoning_dec_;
  tok::StreamDecoder content_dec_;
  tok::StreamDecoder tool_dec_;

  std::string header_buf_;
  std::string current_recipient_;
  std::string tool_buf_;
};

// HTTP security & protocol helpers (unit-testable without sockets).
bool is_auth_exempt_endpoint(std::string_view method, std::string_view path);
bool verify_bearer_auth(std::string_view api_key,
                        std::string_view method,
                        std::string_view path,
                        std::string_view authorization_header);
std::string resolve_cors_origin(std::string_view req_origin, bool has_api_key);
bool parse_strict_content_length(std::string_view sv, size_t max_bytes, size_t& out_len, bool& out_too_large);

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

 private:
  std::vector<std::string> stops_;
  std::string pending_;
  bool hit_ = false;
};

#if defined(AXD_HAVE_CUDA)

// Expands each single `vision_spec.image_token_id` (`<|patch|>`) placeholder in `raw_prompt_ids` into
// `[image_start_token_id, N_merged x image_token_id, image_end_token_id]` and emits matching `MultimodalEmbedSpan`s.
void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<vision::VisionEncodeResult>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out);

struct ServerConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 8080;
  std::string model_id = "voltaxceed-dense";
  int default_spec_window = 16;
  int max_context = 4096;
  float default_relax_r = 0.0f;
  float default_relax_r_prose = 0.0f;
  std::string api_key;
  bool allow_local_images = false;
  int max_connections = 64;
};

class OpenAIServer {
 public:
  OpenAIServer(engine::HybridDenseEngine& target,
               engine::HybridDenseEngine* companion_drafter,
               spec::DFlashDrafter* dflash_drafter,
               const tok::Tokenizer& tokenizer,
               ServerConfig cfg,
               vision::VisionEncoder* vision_encoder = nullptr);
  ~OpenAIServer();

  OpenAIServer(const OpenAIServer&) = delete;
  OpenAIServer& operator=(const OpenAIServer&) = delete;

  // Binds listening TCP socket and serves HTTP/1.1 + SSE requests until `request_stop()` or process termination.
  void serve_forever();
  // Async-signal-safe stop trigger (safe to invoke directly from SIGINT/SIGTERM handlers).
  void request_stop();

 private:
  struct WorkerSlot {
    std::thread th;
    std::atomic<bool> done{false};
  };

  void reap_finished_workers();
  void join_all_workers();
  void handle_client(uintptr_t sock_handle);

  engine::HybridDenseEngine& target_;
  engine::HybridDenseEngine* companion_drafter_ = nullptr;
  spec::DFlashDrafter* dflash_drafter_ = nullptr;
  vision::VisionEncoder* vision_encoder_ = nullptr;
  const tok::Tokenizer& tok_;
  ServerConfig cfg_;

  std::vector<int32_t> extra_eos_ids_;
  std::vector<int32_t> all_end_toks_;
  int32_t muse_start_tok_id_ = -1;     // `<|start|>` on Muse Glimmer
  int32_t muse_eot_tok_id_ = -1;       // `<|eot|>` on Muse Glimmer
  int32_t thought_end_tok_id_ = -1;    // `<channel|>` (Gemma 4) or `<|eom|>` (Muse Glimmer)
  int32_t content_start_tok_id_ = -1;  // `<|message|>` on Muse Glimmer
  std::shared_ptr<const spec::VocabByteTrie> vocab_trie_;

  std::mutex engine_mu_;
  std::vector<int32_t> cached_kv_tokens_;
  std::vector<uint64_t> cached_img_hashes_;
  std::vector<vision::VisionEncodeResult> cached_img_results_;
  uint64_t req_seq_ = 0;

  std::mutex workers_mu_;
  std::vector<std::unique_ptr<WorkerSlot>> workers_;

  std::atomic<bool> stop_requested_{false};
};

#endif  // AXD_HAVE_CUDA

}  // namespace axd::server
