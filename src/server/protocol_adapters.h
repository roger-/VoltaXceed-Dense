#pragma once
// Native Multi-Protocol API Adapters for VoltaXceed-Dense (`vxd serve`):
//   1. Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`) — zero-proxy Claude Code & SDK support
//   2. OpenAI Responses API (`POST /v1/responses`, `GET/DELETE /v1/responses/{id}`) — Codex CLI & agentic `previous_response_id` support
//   3. Ollama Compatibility API (`/api/tags`, `/api/show`, `/api/ps`, `/api/version`, `/api/chat`, `/api/generate`)
//
// Pure C++20 host module (compiled in `vxdhost`, zero external deps, 100% unit-testable without CUDA).
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "server/openai_server.h"

namespace axd::server {

// Canonical inference request produced by Anthropic, OpenAI Responses, and Ollama adapters.
struct CanonicalChatInput {
  std::string requested_model;
  std::vector<ChatMessage> messages;
  std::vector<ToolDef> tools;
  ToolChoiceMode tool_choice = ToolChoiceMode::Auto;
  std::string forced_tool_name;
  bool parallel_tool_calls = true;
  std::string response_schema_json;

  int max_tokens = 0;  // 0 -> caller fills default
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  float min_p = 0.0f;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  uint64_t seed = 42;
  bool has_seed = false;
  std::vector<std::string> stop_sequences;

  std::string reasoning_effort;  // "", "auto", "none", "low", "medium", "high"
  bool has_explicit_thinking = false;
  bool explicit_thinking = false;
  bool stream = false;
  bool store_response = true;
  std::string previous_response_id;
};

struct OrderedOutputItem {
  enum class Kind : uint8_t { Reasoning = 0, Message = 1, FunctionCall = 2 };
  Kind kind = Kind::Message;
  std::string item_id;
  std::string text;
  ToolCall tool_call;
};

struct CanonicalChatOutcome {
  std::string id;
  std::string model;
  int64_t created_unix = 0;
  std::string content;
  std::string reasoning;
  std::vector<ToolCall> tool_calls;
  std::vector<OrderedOutputItem> ordered_items;  // Optional exact interleaved item order (`Text A -> Tool -> Text B`)
  std::string stop_reason;  // "stop", "length", "stop_sequence", "tool_calls"
  std::string matched_stop_seq;
  bool hit_max_tokens = false;  // True whenever generation stopped at max_tokens/max_output_tokens (even after earlier tool calls)
  int prompt_tokens = 0;
  int cached_prompt_tokens = 0;
  int completion_tokens = 0;
  double prefill_ms = 0.0;
  double gen_ms = 0.0;
};

// Bounded thread-safe LRU store for OpenAI Responses API `previous_response_id` chaining + `GET/DELETE`.
struct StoredResponseRecord {
  std::string response_id;
  std::string model;
  std::vector<ChatMessage> conversation;  // Full message history including assistant output
  std::string response_json;
};

class ResponseStateStore {
 public:
  static constexpr size_t kMaxEntries = 256;

  bool get(const std::string& id, StoredResponseRecord& out) const;
  void put(StoredResponseRecord rec);
  bool erase(const std::string& id);

 private:
  mutable std::mutex mu_;
  std::deque<std::string> order_;
  std::unordered_map<std::string, StoredResponseRecord> map_;
};

// --- 1. Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`) ---
bool parse_anthropic_messages_request(const JsonValue& body,
                                      int default_max_tokens,
                                      CanonicalChatInput& out,
                                      std::string& err_out);

struct AnthropicUsageTokens {
  int input_tokens = 0;             // Non-cached input tokens (`total_prompt - cache_read`)
  int cache_read_input_tokens = 0;  // Prompt tokens served from KV prefix cache
  int output_tokens = 0;
};

// Computes Anthropic Messages API usage fields per Anthropic prompt-caching contract:
// `input_tokens = max(0, total_prompt_tokens - cache_read_input_tokens)` so total input == input + cache_read.
AnthropicUsageTokens compute_anthropic_usage(int total_prompt_tokens,
                                             int cached_prompt_tokens,
                                             int completion_tokens);

std::string format_anthropic_message_response(const CanonicalChatOutcome& o);

class AnthropicSseFormatter {
 public:
  AnthropicSseFormatter(std::string msg_id, std::string model, int input_tokens, int cached_input_tokens);

  std::string emit_start();
  std::string emit_thinking_delta(std::string_view delta);
  std::string emit_text_delta(std::string_view delta);
  std::string emit_tool_call(const ToolCall& tc);
  std::string emit_finish(std::string_view canonical_stop_reason,
                          int output_tokens,
                          std::string_view matched_stop_seq = "");
  std::string emit_error(std::string_view error_type, std::string_view message);

 private:
  std::string close_active_block();

  std::string msg_id_;
  std::string model_;
  int input_tokens_ = 0;
  int cached_input_tokens_ = 0;
  int next_block_idx_ = 0;
  int active_block_idx_ = -1;
  enum class BlockKind : uint8_t { None, Thinking, Text } active_kind_ = BlockKind::None;
  bool started_ = false;
  bool finished_ = false;
};

// --- 2. OpenAI Responses API (`/v1/responses`) ---
bool parse_openai_responses_request(const JsonValue& body,
                                    const ResponseStateStore& store,
                                    int default_max_tokens,
                                    CanonicalChatInput& out,
                                    int& err_http_code,
                                    std::string& err_out);

std::string format_openai_response_object(const CanonicalChatOutcome& o);

class ResponsesSseFormatter {
 public:
  ResponsesSseFormatter(std::string resp_id, std::string model, int64_t created_unix);

  std::string emit_start();
  std::string emit_reasoning_delta(std::string_view delta);
  std::string emit_text_delta(std::string_view delta);
  std::string emit_tool_call(const ToolCall& tc);
  std::string emit_completed(const CanonicalChatOutcome& final_outcome,
                             std::string* out_final_response_json = nullptr);

 private:
  std::string close_reasoning_if_open();
  std::string close_text_if_open();

  std::string resp_id_;
  std::string model_;
  int64_t created_unix_ = 0;
  int seq_ = 0;
  int next_output_idx_ = 0;
  int next_reasoning_idx_ = 0;
  int next_message_idx_ = 0;
  int next_tool_call_idx_ = 0;
  int reasoning_out_idx_ = -1;
  int message_out_idx_ = -1;
  std::string current_reasoning_id_;
  std::string current_message_id_;
  std::string current_reasoning_;
  std::string current_text_;
  std::vector<OrderedOutputItem> closed_items_;
  bool started_ = false;
};

// --- 3. Ollama Compatibility API (`/api/tags`, `/api/show`, `/api/ps`, `/api/chat`, `/api/generate`) ---
// `ModelCatalogInfo` is declared in `server/openai_server.h`.

bool parse_ollama_chat_request(const JsonValue& body,
                               int default_max_tokens,
                               CanonicalChatInput& out,
                               std::string& err_out);

bool parse_ollama_generate_request(const JsonValue& body,
                                   int default_max_tokens,
                                   CanonicalChatInput& out,
                                   std::string& err_out);

std::string format_ollama_chat_chunk_ndjson(std::string_view model,
                                            std::string_view content_delta,
                                            std::string_view thinking_delta,
                                            const std::vector<ToolCall>& tool_calls,
                                            bool done,
                                            const CanonicalChatOutcome* final_outcome = nullptr);

std::string format_ollama_generate_chunk_ndjson(std::string_view model,
                                                std::string_view response_delta,
                                                std::string_view thinking_delta,
                                                bool done,
                                                const CanonicalChatOutcome* final_outcome = nullptr);

std::string format_ollama_tags_json(const std::vector<ModelCatalogInfo>& models);
std::string format_ollama_ps_json(const std::vector<ModelCatalogInfo>& models);
std::string format_ollama_show_json(const ModelCatalogInfo& m);

// Resolves `POST /api/show` target model strictly (P1-8):
//   - when `want_name` is non-empty: matches ONLY exact catalog ID (returns nullptr -> HTTP 404 if missing)
//   - when `want_name` is empty: returns the loaded model if any, else `cat.front()` if non-empty.
const ModelCatalogInfo* resolve_ollama_show_model(const std::vector<ModelCatalogInfo>& catalog,
                                                  std::string_view want_name);

}  // namespace axd::server
