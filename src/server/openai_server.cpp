#include "server/openai_server.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>

#include "core/error.h"
#include "core/json.h"
#include "server/protocol_adapters.h"
#include "server/webui_html.h"
#include "vision/vision_image.h"

#if defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif
#endif

namespace axd::server {

namespace {

void append_utf8_cp(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

std::string ascii_lower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string_view trim_sv(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return sv;
}

class JsonDomParser {
 public:
  explicit JsonDomParser(std::string_view s) : s_(s) {}

  JsonValue parse_root() {
    skip_ws();
    if (pos_ >= s_.size()) throw std::runtime_error("Empty JSON payload");
    JsonValue v = parse_value(0);
    skip_ws();
    if (pos_ != s_.size()) {
      throw std::runtime_error("Trailing characters after JSON root at byte " + std::to_string(pos_));
    }
    return v;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  char peek() const {
    if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
    return s_[pos_];
  }

  uint32_t parse_hex4() {
    if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\uXXXX escape in JSON");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + (c - 'a'));
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + (c - 'A'));
      else throw std::runtime_error("Invalid hex digit in \\uXXXX escape");
    }
    return v;
  }

  std::string parse_string_raw() {
    if (peek() != '"') throw std::runtime_error("Expected '\"' at byte " + std::to_string(pos_));
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return out;
      if (static_cast<uint8_t>(c) < 0x20u) {
        throw std::runtime_error("Unescaped control character in JSON string");
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= s_.size()) throw std::runtime_error("Truncated escape sequence in JSON string");
      const char esc = s_[pos_++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = parse_hex4();
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
              const size_t saved = pos_;
              pos_ += 2;
              const uint32_t lo = parse_hex4();
              if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
              } else {
                // Lone high surrogate followed by non-low \uXXXX: preserve following escape and emit U+FFFD.
                pos_ = saved;
                cp = 0xFFFDu;
              }
            } else {
              cp = 0xFFFDu;
            }
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;  // Lone low surrogate -> U+FFFD
          }
          append_utf8_cp(out, cp);
          break;
        }
        default:
          throw std::runtime_error("Invalid JSON string escape");
      }
    }
    throw std::runtime_error("Unterminated JSON string");
  }

  JsonValue parse_number() {
    const size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      throw std::runtime_error("Invalid JSON number at byte " + std::to_string(start));
    }
    if (s_[pos_] == '0') {
      ++pos_;
    } else {
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    bool is_float = false;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::runtime_error("Invalid fractional number at byte " + std::to_string(start));
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::runtime_error("Invalid exponent in JSON number at byte " + std::to_string(start));
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    const std::string tok(s_.substr(start, pos_ - start));
    JsonValue v;
    v.kind = JsonValue::Kind::Number;
    v.num = std::strtod(tok.c_str(), nullptr);
    if (!is_float) {
      errno = 0;
      char* endp = nullptr;
      const long long iv = std::strtoll(tok.c_str(), &endp, 10);
      if (errno != ERANGE && endp && *endp == '\0') {
        v.is_int = true;
        v.i64 = static_cast<int64_t>(iv);
      }
    }
    return v;
  }

  JsonValue parse_value(int depth) {
    if (depth > 128) throw std::runtime_error("JSON nesting depth exceeds 128");
    skip_ws();
    const char c = peek();
    if (c == '"') {
      JsonValue v;
      v.kind = JsonValue::Kind::String;
      v.str = parse_string_raw();
      return v;
    }
    if (c == '{') {
      ++pos_;
      JsonValue v;
      v.kind = JsonValue::Kind::Object;
      skip_ws();
      if (peek() == '}') {
        ++pos_;
        return v;
      }
      while (true) {
        skip_ws();
        std::string k = parse_string_raw();
        skip_ws();
        if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
        ++pos_;
        JsonValue val = parse_value(depth + 1);
        v.obj.emplace_back(std::move(k), std::move(val));
        skip_ws();
        const char sep = peek();
        if (sep == '}') {
          ++pos_;
          break;
        }
        if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        ++pos_;
      }
      return v;
    }
    if (c == '[') {
      ++pos_;
      JsonValue v;
      v.kind = JsonValue::Kind::Array;
      skip_ws();
      if (peek() == ']') {
        ++pos_;
        return v;
      }
      while (true) {
        v.arr.push_back(parse_value(depth + 1));
        skip_ws();
        const char sep = peek();
        if (sep == ']') {
          ++pos_;
          break;
        }
        if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        ++pos_;
      }
      return v;
    }
    if (c == 't') {
      if (s_.substr(pos_, 4) != "true") throw std::runtime_error("Invalid token (expected true)");
      pos_ += 4;
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.b = true;
      return v;
    }
    if (c == 'f') {
      if (s_.substr(pos_, 5) != "false") throw std::runtime_error("Invalid token (expected false)");
      pos_ += 5;
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.b = false;
      return v;
    }
    if (c == 'n') {
      if (s_.substr(pos_, 4) != "null") throw std::runtime_error("Invalid token (expected null)");
      pos_ += 4;
      return JsonValue{};
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_number();
    }
    throw std::runtime_error("Unexpected character in JSON at byte " + std::to_string(pos_));
  }

  std::string_view s_;
  size_t pos_ = 0;
};

void dump_json_impl(const JsonValue& v, std::string& out) {
  switch (v.kind) {
    case JsonValue::Kind::Null:
      out += "null";
      break;
    case JsonValue::Kind::Bool:
      out += (v.b ? "true" : "false");
      break;
    case JsonValue::Kind::Number: {
      char buf[64];
      if (v.is_int) {
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v.i64));
      } else if (std::isfinite(v.num)) {
        std::snprintf(buf, sizeof(buf), "%.15g", v.num);
      } else {
        std::snprintf(buf, sizeof(buf), "null");
      }
      out += buf;
      break;
    }
    case JsonValue::Kind::String:
      out.push_back('"');
      out += vx::json_escape(v.str);
      out.push_back('"');
      break;
    case JsonValue::Kind::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        dump_json_impl(v.arr[i], out);
      }
      out.push_back(']');
      break;
    case JsonValue::Kind::Object:
      out.push_back('{');
      for (size_t i = 0; i < v.obj.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('"');
        out += vx::json_escape(v.obj[i].first);
        out += "\":";
        dump_json_impl(v.obj[i].second, out);
      }
      out.push_back('}');
      break;
  }
}

struct PromptSegment {
  std::string text;
  bool is_control = false;
};

void push_seg(std::vector<PromptSegment>& segs, std::string text, bool is_control) {
  if (text.empty()) return;
  if (!segs.empty() && segs.back().is_control == is_control) {
    segs.back().text.append(text);
  } else {
    segs.push_back(PromptSegment{std::move(text), is_control});
  }
}

// Escapes untrusted text for Muse-Glimmer:
//   - Only converts up to `max_image_placeholders` authentic `kImagePlaceholderSentinel` markers into `<|patch|>`
//     control segments (preventing forged image placeholders when `max_image_placeholders == 0`).
//   - Escapes user-typed `<|` into `< |` so control sequences cannot be spoofed in text output.
void push_muse_text_segments(std::vector<PromptSegment>& segs,
                             std::string_view s,
                             size_t max_image_placeholders) {
  std::string buf;
  buf.reserve(s.size() + 8);
  const size_t slen = kImagePlaceholderSentinel.size();
  size_t used_imgs = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    if (i + slen <= s.size() && s.substr(i, slen) == kImagePlaceholderSentinel) {
      if (used_imgs < max_image_placeholders) {
        if (!buf.empty()) {
          push_seg(segs, std::move(buf), false);
          buf.clear();
        }
        push_seg(segs, "<|patch|>", true);
        ++used_imgs;
      } else {
        buf += "<VXD_IMG>";
      }
      i += slen - 1;
    } else if (i + 1 < s.size() && s[i] == '<' && s[i + 1] == '|') {
      buf += "< |";
      ++i;
    } else {
      buf.push_back(s[i]);
    }
  }
  if (!buf.empty()) {
    push_seg(segs, std::move(buf), false);
  }
}

#if defined(AXD_HAVE_CUDA)
std::string strip_sentinel_from_user_text(std::string_view s) {
  const size_t slen = kImagePlaceholderSentinel.size();
  if (s.find(kImagePlaceholderSentinel) == std::string_view::npos) {
    return std::string(s);
  }
  std::string out;
  out.reserve(s.size());
  size_t pos = 0;
  while (pos < s.size()) {
    const size_t hit = s.find(kImagePlaceholderSentinel, pos);
    if (hit == std::string_view::npos) {
      out.append(s.substr(pos));
      break;
    }
    out.append(s.substr(pos, hit - pos));
    out += "<VXD_IMG>";
    pos = hit + slen;
  }
  return out;
}
#endif  // AXD_HAVE_CUDA

std::string lookup_tool_name_for_msg(const std::vector<ChatMessage>& messages, size_t idx) {
  if (!messages[idx].name.empty()) return messages[idx].name;
  const std::string& cid = messages[idx].tool_call_id;
  if (!cid.empty()) {
    for (size_t j = idx; j > 0; --j) {
      const auto& prev = messages[j - 1];
      if (prev.role == "assistant" || prev.role == "model") {
        for (const auto& tc : prev.tool_calls) {
          if (tc.id == cid && !tc.name.empty()) return tc.name;
        }
      }
    }
  }
  return "tool";
}

std::string format_tool_schema_line(const ToolDef& td) {
  std::string out = "{\"name\":\"" + vx::json_escape(td.name) + "\"";
  if (!td.description.empty()) {
    out += ",\"description\":\"" + vx::json_escape(td.description) + "\"";
  }
  if (!td.parameters_json.empty()) {
    try {
      const JsonValue pv = JsonValue::parse(td.parameters_json);
      out += ",\"parameters\":" + pv.dump();
    } catch (...) {
      out += ",\"parameters\":{\"type\":\"object\",\"properties\":{}}";
    }
  } else {
    out += ",\"parameters\":{\"type\":\"object\",\"properties\":{}}";
  }
  out.push_back('}');
  return out;
}

std::string escape_xml_attr(std::string_view s) {
  std::string o;
  o.reserve(s.size());
  for (char c : s) {
    if (c == '"') o += "&quot;";
    else if (c == '&') o += "&amp;";
    else if (c == '<') o += "&lt;";
    else if (c == '>') o += "&gt;";
    else o.push_back(c);
  }
  return o;
}

std::string format_atem_invoke_xml(const ToolCall& tc) {
  std::string out = "<atem:function_calls>\n<atem:invoke name=\"";
  out += escape_xml_attr(tc.name);
  out += "\">\n";
  bool emitted_params = false;
  if (!tc.arguments.empty()) {
    try {
      const JsonValue av = JsonValue::parse(tc.arguments);
      if (av.is_object()) {
        emitted_params = true;
        for (const auto& [k, v] : av.obj) {
          out += "<atem:parameter name=\"";
          out += escape_xml_attr(k);
          out += "\">";
          if (v.is_string()) {
            out += v.str;
          } else {
            out += v.dump();
          }
          out += "</atem:parameter>\n";
        }
      }
    } catch (...) {
    }
  }
  if (!emitted_params && !tc.arguments.empty() && tc.arguments != "{}") {
    out += "<atem:parameter name=\"input\">";
    out += tc.arguments;
    out += "</atem:parameter>\n";
  }
  out += "</atem:invoke>\n</atem:function_calls>";
  return out;
}

std::string unescape_xml_attr(std::string_view s) {
  std::string o;
  o.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '&') {
      const std::string_view rem = s.substr(i);
      if (rem.starts_with("&quot;")) { o.push_back('"'); i += 5; continue; }
      if (rem.starts_with("&apos;")) { o.push_back('\''); i += 5; continue; }
      if (rem.starts_with("&amp;"))  { o.push_back('&'); i += 4; continue; }
      if (rem.starts_with("&lt;"))   { o.push_back('<'); i += 3; continue; }
      if (rem.starts_with("&gt;"))   { o.push_back('>'); i += 3; continue; }
    }
    o.push_back(s[i]);
  }
  return o;
}

bool is_qwen3_thinking_arch(std::string_view arch_str) {
  return arch_str == "qwen3" || arch_str.starts_with("qwen3");
}

std::vector<PromptSegment> build_chat_segments(model::Family family,
                                               const std::vector<ChatMessage>& messages,
                                               bool enable_thinking,
                                               std::string_view reasoning_effort,
                                               const std::vector<ToolDef>& tools,
                                               std::string_view tool_choice,
                                               bool force_direct_user_prefill,
                                               bool emit_qwen_nothink_prefix) {
  std::vector<PromptSegment> segs;
  const bool active_tools = !tools.empty() && tool_choice != "none";

  if (family == model::Family::MuseGlimmer) {
    size_t idx = 0;
    const ChatMessage* first_sys = nullptr;
    if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
      first_sys = &messages[0];
      idx = 1;
    }

    const bool effort_explicit_none = (reasoning_effort == "none" || reasoning_effort == "off");
    const bool thinking_disabled = (!enable_thinking) || effort_explicit_none;
    const char* strength = "0";
    if (!thinking_disabled) {
      if (reasoning_effort == "xhigh") strength = "512";
      else if (reasoning_effort == "high") strength = "256";
      else if (reasoning_effort == "medium") strength = "32";
      else strength = "8";  // "auto", "low", or default enabled
    }

    push_seg(segs, "<|start|>", true);
    push_seg(segs, "system", false);
    push_seg(segs, "<|message|>", true);
    push_seg(segs,
             "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
             "Knowledge cutoff: 2026-02-28.",
             false);
    if (first_sys && !first_sys->content.empty()) {
      push_seg(segs, "\n\n", false);
      push_muse_text_segments(segs, first_sys->content, first_sys->images.size());
    }

    std::string sys_tail;
    sys_tail += "\n\nReasoning strength: ";
    sys_tail += strength;
    sys_tail += ".\n\nUse the appropriate recipient for each message:\n\n";
    if (!thinking_disabled) {
      sys_tail += "- \"self\": private reasoning and tool planning.\n";
    }
    sys_tail += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    sys_tail += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n";

    sys_tail += "# Valid recipients: ";
    bool first_recip = true;
    auto add_recip = [&](std::string_view r) {
      if (!first_recip) sys_tail += ", ";
      first_recip = false;
      sys_tail.push_back('"');
      sys_tail.append(r);
      sys_tail.push_back('"');
    };
    if (!thinking_disabled) add_recip("self");
    add_recip("commentary");
    add_recip("user");
    if (active_tools) {
      const bool specific_choice =
          !tool_choice.empty() && tool_choice != "auto" && tool_choice != "none" && tool_choice != "required";
      for (const auto& td : tools) {
        if (td.name.empty()) continue;
        if (specific_choice && td.name != tool_choice) continue;
        add_recip(td.name);
      }
    }
    sys_tail += ".";

    if (active_tools) {
      const bool specific_choice =
          !tool_choice.empty() && tool_choice != "auto" && tool_choice != "none" && tool_choice != "required";
      bool any_strict_tool = false;
      for (const auto& td : tools) {
        if (td.strict && (!specific_choice || td.name == tool_choice)) {
          any_strict_tool = true;
          break;
        }
      }
      if (any_strict_tool) {
        sys_tail += "\n\n// Tool metadata\n"
                    "To invoke a strict-schema tool, set the recipient to the tool name (`to=<tool_name>`) "
                    "and emit a single raw JSON object matching its parameter schema directly (without XML tags).\n"
                    "For non-strict tools you may also emit:\n"
                    "<atem:function_calls>\n"
                    "<atem:invoke name=\"<tool_name>\">\n"
                    "<atem:parameter name=\"<param_name>\"><param_value></atem:parameter>\n"
                    "</atem:invoke>\n"
                    "</atem:function_calls>\n\n"
                    "// Function schemas\n";
      } else {
        sys_tail += "\n\n// Tool metadata\n"
                    "To invoke a tool, set the recipient to the tool name (`to=<tool_name>`) and emit:\n"
                    "<atem:function_calls>\n"
                    "<atem:invoke name=\"<tool_name>\">\n"
                    "<atem:parameter name=\"<param_name>\"><param_value></atem:parameter>\n"
                    "</atem:invoke>\n"
                    "</atem:function_calls>\n\n"
                    "// Function schemas\n";
      }
      for (const auto& td : tools) {
        if (td.name.empty()) continue;
        if (specific_choice && td.name != tool_choice) continue;
        sys_tail += format_tool_schema_line(td);
        sys_tail.push_back('\n');
      }
      if (tool_choice == "required") {
        sys_tail += "\nYou must call at least one available tool before responding to the user.";
      } else if (specific_choice) {
        sys_tail += "\nYou must invoke the tool \"" + std::string(tool_choice) + "\".";
      }
    }
    push_seg(segs, std::move(sys_tail), false);
    push_seg(segs, "<|eot|>", true);

    for (; idx < messages.size(); ++idx) {
      const auto& m = messages[idx];
      if (m.role == "system" || m.role == "developer") {
        push_seg(segs, "<|start|>", true);
        push_seg(segs, m.role, false);
        push_seg(segs, "<|message|>", true);
        push_muse_text_segments(segs, m.content, m.images.size());
        push_seg(segs, "<|eot|>", true);
      } else if (m.role == "assistant" || m.role == "model") {
        if (!m.reasoning_content.empty()) {
          push_seg(segs, "<|start|>", true);
          push_seg(segs, "assistant to=self", false);
          push_seg(segs, "<|message|>", true);
          push_muse_text_segments(segs, m.reasoning_content, 0);
          push_seg(segs, "<|eom|>", true);
        }
        if (!m.tool_calls.empty()) {
          if (!m.content.empty()) {
            push_seg(segs, "<|start|>", true);
            push_seg(segs, "assistant to=commentary", false);
            push_seg(segs, "<|message|>", true);
            push_muse_text_segments(segs, m.content, 0);
            push_seg(segs, "<|eom|>", true);
          }
          for (const auto& tc : m.tool_calls) {
            push_seg(segs, "<|start|>", true);
            push_seg(segs, "assistant to=" + tc.name, false);
            push_seg(segs, "<|message|>", true);
            push_muse_text_segments(segs, format_atem_invoke_xml(tc), 0);
            push_seg(segs, "<|eom|>", true);
          }
        } else {
          push_seg(segs, "<|start|>", true);
          push_seg(segs, "assistant to=user", false);
          push_seg(segs, "<|message|>", true);
          push_muse_text_segments(segs, m.content, m.images.size());
          push_seg(segs, "<|eot|>", true);
        }
      } else if (m.role == "tool") {
        const std::string tname = lookup_tool_name_for_msg(messages, idx);
        push_seg(segs, "<|start|>", true);
        push_seg(segs, "tool " + tname, false);
        push_seg(segs, "<|message|>", true);
        std::string open_tag = "<tool_output";
        if (!m.tool_call_id.empty()) {
          open_tag += " id=\"" + escape_xml_attr(m.tool_call_id) + "\"";
        }
        open_tag += " name=\"" + escape_xml_attr(tname) + "\">";
        push_seg(segs, std::move(open_tag), false);
        push_muse_text_segments(segs, m.content, m.images.size());
        push_seg(segs, "</tool_output>", false);
        push_seg(segs, "<|eom|>", true);
      } else {
        push_seg(segs, "<|start|>", true);
        push_seg(segs, "user", false);
        push_seg(segs, "<|message|>", true);
        push_muse_text_segments(segs, m.content, m.images.size());
        push_seg(segs, "<|eot|>", true);
      }
    }

    const bool direct_prefill = force_direct_user_prefill || (thinking_disabled && !active_tools);
    if (direct_prefill) {
      push_seg(segs, "<|start|>", true);
      push_seg(segs, "assistant to=user", false);
      push_seg(segs, "<|message|>", true);
    } else {
      push_seg(segs, "<|start|>", true);
      push_seg(segs, "assistant", false);
    }
    return segs;
  }

  auto build_generic_tools_block = [&]() -> std::string {
    if (!active_tools) return {};
    const bool specific_choice =
        !tool_choice.empty() && tool_choice != "auto" && tool_choice != "none" && tool_choice != "required";
    std::string blk = "\n\nAvailable tools (JSON schemas):\n";
    for (const auto& td : tools) {
      if (td.name.empty()) continue;
      if (specific_choice && td.name != tool_choice) continue;
      blk += format_tool_schema_line(td);
      blk.push_back('\n');
    }
    if (tool_choice == "required") {
      blk += "\nYou must call at least one available tool before responding.\n";
    } else if (specific_choice) {
      blk += "\nYou must invoke the tool \"" + std::string(tool_choice) + "\".\n";
    }
    return blk;
  };
  const std::string tools_blk = build_generic_tools_block();

  if (family == model::Family::Gemma4) {
    bool injected_tools = false;
    for (size_t idx = 0; idx < messages.size(); ++idx) {
      const auto& m = messages[idx];
      if (m.role == "system" || m.role == "developer") {
        push_seg(segs, "<|turn>system\n", true);
        push_seg(segs, m.content, false);
        if (!injected_tools && !tools_blk.empty()) {
          push_seg(segs, tools_blk, false);
          injected_tools = true;
        }
        push_seg(segs, "<turn|>\n", true);
      } else if (m.role == "assistant" || m.role == "model") {
        push_seg(segs, "<|turn>model\n<|channel>thought\n", true);
        push_seg(segs, m.reasoning_content, false);
        push_seg(segs, "<channel|>", true);
        push_seg(segs, m.content, false);
        for (const auto& tc : m.tool_calls) {
          push_seg(segs, "\n<tool_call>{\"name\":\"" + vx::json_escape(tc.name) +
                             "\",\"arguments\":" + (tc.arguments.empty() ? "{}" : tc.arguments) +
                             "}</tool_call>",
                   false);
        }
        push_seg(segs, "<turn|>\n", true);
      } else if (m.role == "tool") {
        const std::string tname = lookup_tool_name_for_msg(messages, idx);
        push_seg(segs, "<|turn>tool\n", true);
        push_seg(segs, "<tool_response name=\"" + escape_xml_attr(tname) + "\">\n" + m.content + "\n</tool_response>",
                 false);
        push_seg(segs, "<turn|>\n", true);
      } else {
        if (!injected_tools && !tools_blk.empty()) {
          push_seg(segs, "<|turn>system\n", true);
          push_seg(segs, tools_blk, false);
          push_seg(segs, "<turn|>\n", true);
          injected_tools = true;
        }
        push_seg(segs, "<|turn>user\n", true);
        push_seg(segs, m.content, false);
        push_seg(segs, "<turn|>\n", true);
      }
    }
    push_seg(segs, enable_thinking ? "<|turn>model\n<|channel>thought\n"
                                   : "<|turn>model\n<|channel>thought\n<channel|>",
             true);
    return segs;
  }

  if (family == model::Family::Gemma2 || family == model::Family::Gemma3) {
    std::string pending_sys;
    for (size_t idx = 0; idx < messages.size(); ++idx) {
      const auto& m = messages[idx];
      if (m.role == "system" || m.role == "developer") {
        if (!pending_sys.empty()) pending_sys += "\n\n";
        pending_sys += m.content;
      } else if (m.role == "assistant" || m.role == "model") {
        push_seg(segs, "<start_of_turn>model\n", true);
        push_seg(segs, m.content, false);
        for (const auto& tc : m.tool_calls) {
          push_seg(segs, "\n<tool_call>{\"name\":\"" + vx::json_escape(tc.name) +
                             "\",\"arguments\":" + (tc.arguments.empty() ? "{}" : tc.arguments) +
                             "}</tool_call>",
                   false);
        }
        push_seg(segs, "<end_of_turn>\n", true);
      } else if (m.role == "tool") {
        const std::string tname = lookup_tool_name_for_msg(messages, idx);
        push_seg(segs, "<start_of_turn>user\n", true);
        push_seg(segs, "<tool_response name=\"" + escape_xml_attr(tname) + "\">\n" + m.content + "\n</tool_response>",
                 false);
        push_seg(segs, "<end_of_turn>\n", true);
      } else {
        push_seg(segs, "<start_of_turn>user\n", true);
        if (!pending_sys.empty()) {
          push_seg(segs, pending_sys + "\n\n", false);
          pending_sys.clear();
        }
        push_seg(segs, m.content, false);
        push_seg(segs, "<end_of_turn>\n", true);
      }
    }
    if (!pending_sys.empty()) {
      push_seg(segs, "<start_of_turn>user\n", true);
      push_seg(segs, pending_sys, false);
      push_seg(segs, "<end_of_turn>\n", true);
    }
    push_seg(segs, "<start_of_turn>model\n", true);
    return segs;
  }

  if (family == model::Family::Llama) {
    bool injected_tools = false;
    for (size_t idx = 0; idx < messages.size(); ++idx) {
      const auto& m = messages[idx];
      if (m.role == "tool") {
        push_seg(segs, "<|start_header_id|>ipython<|end_header_id|>\n\n", true);
        push_seg(segs, m.content, false);
        push_seg(segs, "<|eot_id|>", true);
        continue;
      }
      const std::string role = (m.role == "developer") ? "system" : m.role;
      push_seg(segs, "<|start_header_id|>", true);
      push_seg(segs, role, false);
      push_seg(segs, "<|end_header_id|>\n\n", true);
      push_seg(segs, m.content, false);
      if (role == "system" && !injected_tools && !tools_blk.empty()) {
        push_seg(segs, tools_blk, false);
        injected_tools = true;
      }
      if (role == "assistant" || role == "model") {
        for (const auto& tc : m.tool_calls) {
          push_seg(segs, "{\"name\":\"" + vx::json_escape(tc.name) +
                             "\",\"parameters\":" + (tc.arguments.empty() ? "{}" : tc.arguments) + "}",
                   false);
        }
      }
      push_seg(segs, "<|eot_id|>", true);
    }
    push_seg(segs, "<|start_header_id|>assistant<|end_header_id|>\n\n", true);
    return segs;
  }

  // Qwen / Mistral / Generic ChatML:
  bool injected_tools = false;
  for (size_t idx = 0; idx < messages.size(); ++idx) {
    const auto& m = messages[idx];
    if (m.role == "tool") {
      push_seg(segs, "<|im_start|>tool\n", true);
      push_seg(segs, "<tool_response>\n" + m.content + "\n</tool_response>", false);
      push_seg(segs, "<|im_end|>\n", true);
      continue;
    }
    const std::string role = (m.role == "developer") ? "system" : m.role;
    if (role == "user" && !injected_tools && !tools_blk.empty()) {
      push_seg(segs, "<|im_start|>system\n", true);
      push_seg(segs, tools_blk, false);
      push_seg(segs, "<|im_end|>\n", true);
      injected_tools = true;
    }
    push_seg(segs, "<|im_start|>", true);
    push_seg(segs, role + "\n", false);
    push_seg(segs, m.content, false);
    if (role == "system" && !injected_tools && !tools_blk.empty()) {
      push_seg(segs, tools_blk, false);
      injected_tools = true;
    }
    if (role == "assistant" || role == "model") {
      for (const auto& tc : m.tool_calls) {
        push_seg(segs, "\n<tool_call>\n{\"name\":\"" + vx::json_escape(tc.name) +
                           "\",\"arguments\":" + (tc.arguments.empty() ? "{}" : tc.arguments) +
                           "}\n</tool_call>",
                 false);
      }
    }
    push_seg(segs, "<|im_end|>\n", true);
  }
  push_seg(segs, "<|im_start|>assistant\n", true);
  if (family == model::Family::Qwen && !enable_thinking && emit_qwen_nothink_prefix) {
    push_seg(segs, "<think>\n\n</think>\n\n", true);
  }
  return segs;
}

std::string extract_xml_attr(std::string_view tag_attrs, std::string_view attr_name) {
  size_t pos = 0;
  while (pos < tag_attrs.size()) {
    const size_t hit = tag_attrs.find(attr_name, pos);
    if (hit == std::string_view::npos) return {};
    const bool left_ok = (hit == 0 || std::isspace(static_cast<unsigned char>(tag_attrs[hit - 1])));
    size_t p = hit + attr_name.size();
    while (p < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[p]))) ++p;
    if (!left_ok || p >= tag_attrs.size() || tag_attrs[p] != '=') {
      pos = hit + attr_name.size();
      continue;
    }
    ++p;
    while (p < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[p]))) ++p;
    if (p >= tag_attrs.size()) return {};
    const char q = tag_attrs[p];
    if (q == '"' || q == '\'') {
      ++p;
      const size_t endq = tag_attrs.find(q, p);
      if (endq == std::string_view::npos) return {};
      return unescape_xml_attr(tag_attrs.substr(p, endq - p));
    }
    const size_t start = p;
    while (p < tag_attrs.size() && !std::isspace(static_cast<unsigned char>(tag_attrs[p])) &&
           tag_attrs[p] != '/' && tag_attrs[p] != '>') {
      ++p;
    }
    return unescape_xml_attr(tag_attrs.substr(start, p - start));
  }
  return {};
}

enum ParamTypeBits : uint8_t {
  kParamTypeNull   = 1u << 0,
  kParamTypeBool   = 1u << 1,
  kParamTypeInt    = 1u << 2,
  kParamTypeNumber = 1u << 3,
  kParamTypeString = 1u << 4,
  kParamTypeArray  = 1u << 5,
  kParamTypeObject = 1u << 6,
};

struct ParamSchemaInfo {
  bool schema_declared = false;
  uint8_t allowed_types = 0;  // bitmask of ParamTypeBits
  bool has_unresolved = false;
};

const JsonValue* resolve_json_schema_ptr(const JsonValue& root, std::string_view ref) {
  if (ref == "#") return &root;
  if (!ref.starts_with("#/")) return nullptr;
  const JsonValue* cur = &root;
  size_t p = 2;
  while (p <= ref.size()) {
    const size_t slash = ref.find('/', p);
    const std::string_view raw_seg =
        (slash == std::string_view::npos) ? ref.substr(p) : ref.substr(p, slash - p);
    std::string seg;
    seg.reserve(raw_seg.size());
    for (size_t i = 0; i < raw_seg.size(); ++i) {
      if (raw_seg[i] == '~' && i + 1 < raw_seg.size()) {
        if (raw_seg[i + 1] == '1') { seg.push_back('/'); ++i; continue; }
        if (raw_seg[i + 1] == '0') { seg.push_back('~'); ++i; continue; }
      }
      seg.push_back(raw_seg[i]);
    }
    if (cur->is_object()) {
      cur = cur->find(seg);
      if (!cur) return nullptr;
    } else if (cur->is_array()) {
      if (seg.empty()) return nullptr;
      size_t idx = 0;
      for (char ch : seg) {
        if (ch < '0' || ch > '9') return nullptr;
        idx = idx * 10 + static_cast<size_t>(ch - '0');
      }
      if (idx >= cur->arr.size()) return nullptr;
      cur = &cur->arr[idx];
    } else {
      return nullptr;
    }
    if (slash == std::string_view::npos) break;
    p = slash + 1;
  }
  return cur;
}

void collect_param_schema_types(const JsonValue& node,
                                const JsonValue& root,
                                int depth,
                                uint8_t& allowed_types,
                                bool& has_unresolved) {
  if (depth > 16 || !node.is_object()) {
    has_unresolved = true;
    return;
  }
  if (const JsonValue* nb = node.find("nullable"); nb && nb->is_bool() && nb->b) {
    allowed_types |= kParamTypeNull;
  }
  if (const JsonValue* refv = node.find("$ref"); refv && refv->is_string()) {
    const JsonValue* target = resolve_json_schema_ptr(root, refv->str);
    if (!target) {
      has_unresolved = true;
      return;
    }
    collect_param_schema_types(*target, root, depth + 1, allowed_types, has_unresolved);
    return;
  }

  auto add_type = [&](std::string_view t) {
    if (t == "null") allowed_types |= kParamTypeNull;
    else if (t == "boolean") allowed_types |= kParamTypeBool;
    else if (t == "integer") allowed_types |= kParamTypeInt;
    else if (t == "number") allowed_types |= kParamTypeNumber;
    else if (t == "string") allowed_types |= kParamTypeString;
    else if (t == "array") allowed_types |= kParamTypeArray;
    else if (t == "object") allowed_types |= kParamTypeObject;
    else has_unresolved = true;
  };

  bool recognized_any = false;
  bool has_explicit_type = false;
  if (const JsonValue* tp = node.find("type")) {
    recognized_any = true;
    if (tp->is_string()) {
      add_type(tp->str);
      has_explicit_type = true;
    } else if (tp->is_array() && !tp->arr.empty()) {
      for (const auto& elem : tp->arr) {
        if (elem.is_string()) add_type(elem.str);
        else has_unresolved = true;
      }
      has_explicit_type = true;
    } else {
      has_unresolved = true;
    }
  }

  // In JSON Schema, sibling `type` + `anyOf`/`oneOf` is an intersection (`type` already bounds the
  // allowed JSON kinds); only collect union types from `anyOf`/`oneOf` when `type` is absent so
  // untyped refinement branches (e.g. `{"minimum": 0}`) do not falsely mark the type unresolved.
  if (!has_explicit_type) {
    for (const char* ukey : {"anyOf", "oneOf"}) {
      if (const JsonValue* ukw = node.find(ukey)) {
        recognized_any = true;
        if (ukw->is_array() && !ukw->arr.empty()) {
          for (const auto& sub : ukw->arr) {
            collect_param_schema_types(sub, root, depth + 1, allowed_types, has_unresolved);
          }
        } else {
          has_unresolved = true;
        }
      }
    }
  }

  if (!recognized_any) {
    auto add_val_kind = [&](const JsonValue& v) {
      switch (v.kind) {
        case JsonValue::Kind::Null: allowed_types |= kParamTypeNull; break;
        case JsonValue::Kind::Bool: allowed_types |= kParamTypeBool; break;
        case JsonValue::Kind::Number: allowed_types |= (v.is_int ? kParamTypeInt : kParamTypeNumber); break;
        case JsonValue::Kind::String: allowed_types |= kParamTypeString; break;
        case JsonValue::Kind::Array: allowed_types |= kParamTypeArray; break;
        case JsonValue::Kind::Object: allowed_types |= kParamTypeObject; break;
      }
    };
    if (const JsonValue* cv = node.find("const")) {
      recognized_any = true;
      add_val_kind(*cv);
    } else if (const JsonValue* ev = node.find("enum"); ev && ev->is_array() && !ev->arr.empty()) {
      recognized_any = true;
      for (const auto& elem : ev->arr) add_val_kind(elem);
    } else if (const JsonValue* aov = node.find("allOf"); aov && aov->is_array() && aov->arr.size() == 1) {
      recognized_any = true;
      collect_param_schema_types(aov->arr[0], root, depth + 1, allowed_types, has_unresolved);
    } else if (node.find("properties") || node.find("additionalProperties") || node.find("required")) {
      recognized_any = true;
      allowed_types |= kParamTypeObject;
    } else if (node.find("items") || node.find("prefixItems")) {
      recognized_any = true;
      allowed_types |= kParamTypeArray;
    }
  }

  if (!recognized_any) {
    has_unresolved = true;
  }
}

ParamSchemaInfo lookup_param_schema_info(const std::vector<ToolDef>* tools,
                                         std::string_view tool_name,
                                         std::string_view param_name) {
  ParamSchemaInfo info;
  if (!tools) return info;
  for (const auto& td : *tools) {
    if (td.name != tool_name || td.parameters_json.empty()) continue;
    try {
      const JsonValue schema = JsonValue::parse(td.parameters_json);
      const JsonValue* props = schema.find("properties");
      if (!props || !props->is_object()) return info;
      const JsonValue* pdef = props->find(param_name);
      if (!pdef || !pdef->is_object()) return info;
      info.schema_declared = true;
      collect_param_schema_types(*pdef, schema, 0, info.allowed_types, info.has_unresolved);
    } catch (...) {
    }
    break;
  }
  return info;
}

JsonValue coerce_atem_param_value(std::string_view raw_val, const ParamSchemaInfo& info) {
  const std::string_view trimmed = trim_sv(raw_val);
  auto make_str = [&](std::string_view s) {
    JsonValue v;
    v.kind = JsonValue::Kind::String;
    v.str.assign(s);
    return v;
  };
  if ((info.allowed_types & kParamTypeNull) != 0 && trimmed == "null") {
    return JsonValue{};
  }
  if (info.schema_declared) {
    // If string is allowed (including ["string","null"] or anyOf:[string, integer]) OR the declared
    // schema has unresolved/empty type constraints, preserve the raw string so numeric/boolean-looking
    // strings (ZIP codes "12345", identifiers "007", literal "true") are never silently corrupted.
    if ((info.allowed_types & kParamTypeString) != 0 || info.has_unresolved || info.allowed_types == 0) {
      return make_str(raw_val);
    }
    // String is explicitly disallowed by the schema (e.g. integer, boolean, or anyOf:[integer, array]):
    // parse as JSON and accept any value matching an allowed_types bit.
    if ((info.allowed_types & kParamTypeBool) != 0) {
      if (trimmed == "true") {
        JsonValue v;
        v.kind = JsonValue::Kind::Bool;
        v.b = true;
        return v;
      }
      if (trimmed == "false") {
        JsonValue v;
        v.kind = JsonValue::Kind::Bool;
        v.b = false;
        return v;
      }
    }
    if (!trimmed.empty()) {
      try {
        JsonValue parsed = JsonValue::parse(trimmed);
        if (parsed.is_null() && (info.allowed_types & kParamTypeNull) != 0) return parsed;
        if (parsed.is_bool() && (info.allowed_types & kParamTypeBool) != 0) return parsed;
        if (parsed.is_number()) {
          if ((info.allowed_types & kParamTypeNumber) != 0) return parsed;
          if ((info.allowed_types & kParamTypeInt) != 0 && parsed.is_int) return parsed;
        }
        if (parsed.is_array() && (info.allowed_types & kParamTypeArray) != 0) return parsed;
        if (parsed.is_object() && (info.allowed_types & kParamTypeObject) != 0) return parsed;
      } catch (...) {
      }
    }
    return make_str(raw_val);
  }
  // Untyped / schema-free smart coercion:
  if (trimmed == "true") {
    JsonValue v; v.kind = JsonValue::Kind::Bool; v.b = true; return v;
  }
  if (trimmed == "false") {
    JsonValue v; v.kind = JsonValue::Kind::Bool; v.b = false; return v;
  }
  if (trimmed == "null") {
    return JsonValue{};
  }
  if (!trimmed.empty()) {
    const char c0 = trimmed.front();
    if (c0 == '{' || c0 == '[' || c0 == '-' || (c0 >= '0' && c0 <= '9')) {
      try {
        JsonValue parsed = JsonValue::parse(trimmed);
        if (parsed.is_object() || parsed.is_array() || parsed.is_number()) {
          return parsed;
        }
      } catch (...) {
      }
    }
  }
  return make_str(raw_val);
}

bool parse_strict_json_int64(const JsonValue& v, int64_t& out) {
  if (!v.is_number()) return false;
  if (v.is_int) {
    out = v.i64;
    return true;
  }
  if (!std::isfinite(v.num) || std::trunc(v.num) != v.num) return false;
  if (v.num < static_cast<double>(std::numeric_limits<int64_t>::min()) ||
      v.num >= 9223372036854775808.0) {
    return false;
  }
  out = static_cast<int64_t>(v.num);
  return true;
}

std::string extract_muse_recipient(std::string_view header) {
  const std::string_view h = trim_sv(header);
  size_t pos = 0;
  while (pos < h.size()) {
    const size_t hit = h.find("to=", pos);
    if (hit == std::string_view::npos) return {};
    const bool boundary = (hit == 0 || std::isspace(static_cast<unsigned char>(h[hit - 1])));
    if (!boundary) {
      pos = hit + 3;
      continue;
    }
    std::string_view rest = h.substr(hit + 3);
    size_t end = 0;
    while (end < rest.size() && !std::isspace(static_cast<unsigned char>(rest[end]))) ++end;
    rest = rest.substr(0, end);
    if (rest.size() >= 2 && ((rest.front() == '"' && rest.back() == '"') ||
                             (rest.front() == '\'' && rest.back() == '\''))) {
      rest = rest.substr(1, rest.size() - 2);
    }
    return std::string(rest);
  }
  return {};
}

bool is_local_http_origin(std::string_view origin) {
  const std::string low = ascii_lower(trim_sv(origin));
  std::string_view rest = low;
  if (rest.starts_with("http://")) rest.remove_prefix(7);
  else if (rest.starts_with("https://")) rest.remove_prefix(8);
  else return false;

  auto check_host_tail = [](std::string_view tail) -> bool {
    if (tail.empty()) return true;
    if (tail[0] != ':') return false;
    tail.remove_prefix(1);
    if (tail.empty() || tail.size() > 5) return false;
    for (char c : tail) {
      if (c < '0' || c > '9') return false;
    }
    return true;
  };
  if (rest.starts_with("localhost")) return check_host_tail(rest.substr(9));
  if (rest.starts_with("127.0.0.1")) return check_host_tail(rest.substr(9));
  if (rest.starts_with("[::1]")) return check_host_tail(rest.substr(5));
  return false;
}

}  // namespace

const JsonValue* JsonValue::find(std::string_view key) const {
  if (kind != Kind::Object) return nullptr;
  for (const auto& kv : obj) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

std::string JsonValue::as_string(std::string_view def) const {
  return (kind == Kind::String) ? str : std::string(def);
}

double JsonValue::as_double(double def) const {
  if (kind == Kind::Number) return is_int ? static_cast<double>(i64) : num;
  return def;
}

int64_t JsonValue::as_int64(int64_t def) const {
  if (kind == Kind::Number) return is_int ? i64 : static_cast<int64_t>(num);
  return def;
}

bool JsonValue::as_bool(bool def) const {
  return (kind == Kind::Bool) ? b : def;
}

std::string JsonValue::dump() const {
  std::string out;
  dump_json_impl(*this, out);
  return out;
}

JsonValue JsonValue::parse(std::string_view src) {
  return JsonDomParser(src).parse_root();
}

bool should_use_muse_thinking_auto(const std::vector<ChatMessage>& messages,
                                   bool has_json_schema) {
  (void)messages;
  return !has_json_schema;
}

std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 bool enable_thinking,
                                 std::string_view reasoning_effort,
                                 const std::vector<ToolDef>& tools,
                                 std::string_view tool_choice,
                                 bool force_direct_user_prefill,
                                 std::string_view arch_str) {
  const bool emit_qwen_nothink = (family == model::Family::Qwen) && is_qwen3_thinking_arch(arch_str);
  const auto segs = build_chat_segments(
      family, messages, enable_thinking, reasoning_effort, tools, tool_choice,
      force_direct_user_prefill, emit_qwen_nothink);
  size_t total = 0;
  for (const auto& seg : segs) total += seg.text.size();
  std::string out;
  out.reserve(total);
  for (const auto& seg : segs) out.append(seg.text);
  return out;
}

std::vector<int32_t> encode_chat_messages(const tok::Tokenizer& tok,
                                          model::Family family,
                                          const std::vector<ChatMessage>& messages,
                                          bool enable_thinking,
                                          std::string_view reasoning_effort,
                                          const std::vector<ToolDef>& tools,
                                          std::string_view tool_choice,
                                          bool force_direct_user_prefill,
                                          std::string_view arch_str) {
  const bool emit_qwen_nothink =
      (family == model::Family::Qwen) &&
      (is_qwen3_thinking_arch(arch_str) ||
       (arch_str.empty() && tok.find_special_token_id("<think>") >= 0 &&
        tok.find_special_token_id("</think>") >= 0));
  const auto segs = build_chat_segments(
      family, messages, enable_thinking, reasoning_effort, tools, tool_choice,
      force_direct_user_prefill, emit_qwen_nothink);
  std::vector<int32_t> out;
  const bool strip_extra_bos = tok.add_bos_default() && tok.bos_id() >= 0;
  bool emitted_first = false;
  for (const auto& seg : segs) {
    if (seg.text.empty()) continue;
    const auto chunk = tok.encode(seg.text, /*add_bos_override=*/false, /*parse_special=*/seg.is_control);
    size_t start = 0;
    if (emitted_first && strip_extra_bos && !chunk.empty() && chunk[0] == tok.bos_id()) {
      start = 1;
    }
    if (start < chunk.size()) {
      out.insert(out.end(), chunk.begin() + static_cast<std::ptrdiff_t>(start), chunk.end());
      emitted_first = true;
    } else if (!emitted_first && !chunk.empty()) {
      out.insert(out.end(), chunk.begin(), chunk.end());
      emitted_first = true;
    }
  }
  return out;
}

bool ToolCallPolicy::is_tool_allowed(std::string_view name) const {
  if (mode == ToolChoiceMode::None || name.empty()) return false;
  if (mode == ToolChoiceMode::Specific) return name == forced_name;
  for (const auto& a : allowed_names) {
    if (a == name) return true;
  }
  return false;
}

bool parse_tool_choice_policy(const JsonValue* tool_choice_val,
                              const std::vector<ToolDef>& tools,
                              ToolCallPolicy& out,
                              std::string& err_out) {
  out = ToolCallPolicy{};
  std::vector<std::string> all_names;
  all_names.reserve(tools.size());
  for (const auto& td : tools) {
    if (!td.name.empty() &&
        std::find(all_names.begin(), all_names.end(), td.name) == all_names.end()) {
      all_names.push_back(td.name);
    }
  }

  if (!tool_choice_val || tool_choice_val->is_null()) {
    out.mode = all_names.empty() ? ToolChoiceMode::None : ToolChoiceMode::Auto;
    out.allowed_names = std::move(all_names);
    return true;
  }

  if (tool_choice_val->is_string()) {
    const std::string& tc = tool_choice_val->str;
    if (tc == "none") {
      out.mode = ToolChoiceMode::None;
      return true;
    }
    if (tc == "auto") {
      out.mode = all_names.empty() ? ToolChoiceMode::None : ToolChoiceMode::Auto;
      out.allowed_names = std::move(all_names);
      return true;
    }
    if (tc == "required") {
      if (all_names.empty()) {
        err_out = "'tool_choice'=\"required\" requires at least one tool in 'tools'";
        return false;
      }
      out.mode = ToolChoiceMode::Required;
      out.allowed_names = std::move(all_names);
      return true;
    }
    err_out = "Unsupported string 'tool_choice': '" + tc + "' (expected 'none', 'auto', or 'required')";
    return false;
  }

  if (tool_choice_val->is_object()) {
    if (const JsonValue* tp = tool_choice_val->find("type"); tp && !tp->is_null()) {
      if (!tp->is_string() || tp->str != "function") {
        err_out = "'tool_choice.type' must be 'function'";
        return false;
      }
    }
    const JsonValue* fn = tool_choice_val->find("function");
    if (!fn || !fn->is_object()) {
      err_out = "Object 'tool_choice' requires a 'function' object with 'name'";
      return false;
    }
    const JsonValue* nm = fn->find("name");
    if (!nm || !nm->is_string() || nm->str.empty()) {
      err_out = "'tool_choice.function.name' must be a non-empty string";
      return false;
    }
    if (all_names.empty()) {
      err_out = "'tool_choice' specifies function '" + nm->str + "' but no 'tools' were provided";
      return false;
    }
    if (std::find(all_names.begin(), all_names.end(), nm->str) == all_names.end()) {
      err_out = "'tool_choice' function '" + nm->str + "' is not declared in 'tools'";
      return false;
    }
    out.mode = ToolChoiceMode::Specific;
    out.forced_name = nm->str;
    out.allowed_names = {nm->str};
    return true;
  }

  err_out = "'tool_choice' must be a string ('none'|'auto'|'required') or function object";
  return false;
}

bool validate_tool_choice_runtime_support(model::Family family,
                                          const ToolCallPolicy& policy,
                                          bool has_response_format,
                                          std::string& err_out) {
  (void)has_response_format;
  err_out.clear();
  if (!policy.requires_tool_call()) return true;
  if (family != model::Family::MuseGlimmer) {
    err_out = "tool_choice 'required' or specific function is only supported for Muse-Glimmer models";
    return false;
  }
  return true;
}

std::vector<ToolCall> parse_atem_function_calls(std::string_view body,
                                                std::string_view default_recipient,
                                                uint64_t& call_seq,
                                                const std::vector<ToolDef>* tools,
                                                const ToolCallPolicy* policy) {
  std::vector<ToolCall> calls;
  if (policy && !policy->allows_any_tool()) return calls;

  bool saw_invoke_tag = false;
  size_t pos = 0;
  while (pos < body.size()) {
    const size_t p_atem = body.find("<atem:invoke", pos);
    const size_t p_plain = body.find("<invoke", pos);
    size_t inv_pos = std::string_view::npos;
    bool has_atem_prefix = true;
    if (p_atem != std::string_view::npos && (p_plain == std::string_view::npos || p_atem <= p_plain)) {
      inv_pos = p_atem;
      has_atem_prefix = true;
    } else if (p_plain != std::string_view::npos) {
      inv_pos = p_plain;
      has_atem_prefix = false;
    }
    if (inv_pos == std::string_view::npos) break;

    const size_t tag_name_len = has_atem_prefix ? 12u : 7u;
    if (inv_pos + tag_name_len < body.size()) {
      const char after = body[inv_pos + tag_name_len];
      if (!std::isspace(static_cast<unsigned char>(after)) && after != '>' && after != '/') {
        pos = inv_pos + tag_name_len;
        continue;
      }
    }
    saw_invoke_tag = true;

    const size_t gt = body.find('>', inv_pos + tag_name_len);
    if (gt == std::string_view::npos) break;
    const bool self_closing = (gt > inv_pos + tag_name_len && body[gt - 1] == '/');
    const std::string_view attr_sv = body.substr(inv_pos + tag_name_len,
                                                 gt - (inv_pos + tag_name_len) - (self_closing ? 1u : 0u));
    std::string fn_name = extract_xml_attr(attr_sv, "name");
    if (fn_name.empty()) fn_name = std::string(default_recipient);

    std::string_view inner_sv;
    size_t next_pos = gt + 1;
    if (!self_closing) {
      const std::string_view close_tag = has_atem_prefix ? "</atem:invoke>" : "</invoke>";
      const size_t close_pos = body.find(close_tag, gt + 1);
      if (close_pos == std::string_view::npos) {
        // Unclosed / truncated `<atem:invoke>` must NOT be finalized as a valid tool call.
        break;
      }
      inner_sv = body.substr(gt + 1, close_pos - (gt + 1));
      next_pos = close_pos + close_tag.size();
    }

    JsonValue args_obj;
    args_obj.kind = JsonValue::Kind::Object;
    bool invoke_valid = true;

    size_t pp = 0;
    while (pp < inner_sv.size()) {
      const size_t pa = inner_sv.find("<atem:parameter", pp);
      const size_t pb = inner_sv.find("<parameter", pp);
      size_t ppos = std::string_view::npos;
      bool p_atem_pfx = true;
      if (pa != std::string_view::npos && (pb == std::string_view::npos || pa <= pb)) {
        ppos = pa;
        p_atem_pfx = true;
      } else if (pb != std::string_view::npos) {
        ppos = pb;
        p_atem_pfx = false;
      }
      if (ppos == std::string_view::npos) break;

      const size_t ptag_len = p_atem_pfx ? 15u : 10u;
      if (ppos + ptag_len < inner_sv.size()) {
        const char after = inner_sv[ppos + ptag_len];
        if (!std::isspace(static_cast<unsigned char>(after)) && after != '>' && after != '/') {
          pp = ppos + ptag_len;
          continue;
        }
      }
      const size_t pgt = inner_sv.find('>', ppos + ptag_len);
      if (pgt == std::string_view::npos) {
        invoke_valid = false;
        break;
      }
      const bool p_self_close = (pgt > ppos + ptag_len && inner_sv[pgt - 1] == '/');
      const std::string_view pattr = inner_sv.substr(ppos + ptag_len,
                                                     pgt - (ppos + ptag_len) - (p_self_close ? 1u : 0u));
      const std::string pname = extract_xml_attr(pattr, "name");

      std::string_view pval_sv;
      if (p_self_close) {
        pp = pgt + 1;
      } else {
        const std::string_view pclose = p_atem_pfx ? "</atem:parameter>" : "</parameter>";
        const size_t pend = inner_sv.find(pclose, pgt + 1);
        if (pend == std::string_view::npos) {
          // Unclosed / truncated `<atem:parameter>` invalidates this invoke.
          invoke_valid = false;
          break;
        }
        pval_sv = inner_sv.substr(pgt + 1, pend - (pgt + 1));
        pp = pend + pclose.size();
      }

      if (!pname.empty()) {
        const ParamSchemaInfo schema_info = lookup_param_schema_info(tools, fn_name, pname);
        args_obj.obj.emplace_back(pname, coerce_atem_param_value(pval_sv, schema_info));
      }
    }

    if (invoke_valid && !fn_name.empty() && (!policy || policy->is_tool_allowed(fn_name))) {
      ToolCall tc;
      tc.id = "call_" + std::to_string(++call_seq);
      tc.name = std::move(fn_name);
      tc.arguments = args_obj.dump();
      calls.push_back(std::move(tc));
      if (policy && !policy->parallel_tool_calls) {
        break;
      }
    }
    pos = next_pos;
  }

  // Fallback: raw JSON object directly emitted inside `to=<tool_name>` without ATEM XML wrapper.
  if (calls.empty() && !saw_invoke_tag && !default_recipient.empty() &&
      (!policy || policy->is_tool_allowed(default_recipient))) {
    const std::string_view trimmed = trim_sv(body);
    if (trimmed.size() >= 2 && trimmed.front() == '{' && trimmed.back() == '}') {
      try {
        const JsonValue parsed = JsonValue::parse(trimmed);
        if (parsed.is_object()) {
          ToolCall tc;
          tc.id = "call_" + std::to_string(++call_seq);
          tc.name = std::string(default_recipient);
          tc.arguments = parsed.dump();
          calls.push_back(std::move(tc));
        }
      } catch (...) {
      }
    }
  }
  return calls;
}

MuseStreamParser::MuseStreamParser(const tok::Tokenizer& tok,
                                   State initial_state,
                                   int32_t start_tok_id,
                                   int32_t message_tok_id,
                                   int32_t eom_tok_id,
                                   int32_t eot_tok_id,
                                   const std::vector<ToolDef>* tools,
                                   uint64_t initial_call_seq,
                                   const ToolCallPolicy* policy)
    : tok_(tok),
      state_(initial_state),
      start_tok_id_(start_tok_id >= 0 ? start_tok_id : tok.find_special_token_id("<|start|>")),
      message_tok_id_(message_tok_id >= 0 ? message_tok_id : tok.find_special_token_id("<|message|>")),
      eom_tok_id_(eom_tok_id >= 0 ? eom_tok_id : tok.find_special_token_id("<|eom|>")),
      eot_tok_id_(eot_tok_id >= 0 ? eot_tok_id : tok.find_special_token_id("<|eot|>")),
      tools_(tools),
      policy_(policy),
      call_seq_(initial_call_seq),
      header_dec_(tok),
      reasoning_dec_(tok),
      content_dec_(tok),
      tool_dec_(tok) {}

void MuseStreamParser::finish_current_body(StepOutput& out, bool final_flush, bool truncated) {
  if (state_ == State::BodySelf) {
    const std::string tail = reasoning_dec_.flush();
    if (!tail.empty()) out.reasoning_delta.append(tail);
    out.exited_self_segment = true;
  } else if (state_ == State::BodyUser || state_ == State::BodyCommentary) {
    const std::string tail = content_dec_.flush();
    if (!tail.empty()) out.content_delta.append(tail);
  } else if (state_ == State::BodyTool) {
    const std::string tail = tool_dec_.flush();
    if (!tail.empty()) tool_buf_.append(tail);
    if (truncated) {
      // Truncated on max_tokens before `<|eom|>`/`<|eot|>`: discard any unclosed/incomplete tool segment.
      if (!tool_buf_.empty()) out.discarded_incomplete_tool_call = true;
      tool_buf_.clear();
    } else if (!tool_buf_.empty()) {
      auto parsed = parse_atem_function_calls(tool_buf_, current_recipient_, call_seq_, tools_, policy_);
      if (parsed.empty() &&
          (tool_buf_.find("<atem:invoke") != std::string::npos || tool_buf_.find("<invoke") != std::string::npos)) {
        out.discarded_incomplete_tool_call = true;
      }
      for (auto& tc : parsed) {
        if (policy_ && !policy_->parallel_tool_calls && emitted_tool_calls_ >= 1) {
          break;
        }
        ++emitted_tool_calls_;
        out.completed_tool_calls.push_back(std::move(tc));
      }
      tool_buf_.clear();
    }
  } else if (final_flush && state_ == State::HeaderAccum) {
    const std::string htail = header_dec_.flush();
    if (!htail.empty()) header_buf_.append(htail);
    // Drop incomplete routing header without leaking `assistant to=...` into user content.
    header_buf_.clear();
  }
}

bool MuseStreamParser::transition_from_header(StepOutput& out) {
  const std::string htail = header_dec_.flush();
  if (!htail.empty()) header_buf_.append(htail);
  const std::string_view hdr = trim_sv(header_buf_);

  // Guard against model hallucinating a user or tool role turn instead of stopping at `<|eot|>`.
  if (hdr == "user" || hdr.starts_with("user ") || hdr == "tool" || hdr.starts_with("tool ")) {
    header_buf_.clear();
    state_ = State::HeaderWaitStart;
    out.hit_foreign_turn_header = true;
    return false;
  }

  current_recipient_ = extract_muse_recipient(hdr);
  header_buf_.clear();
  tool_buf_.clear();

  if (current_recipient_ == "self") {
    state_ = State::BodySelf;
  } else if (current_recipient_.empty() || current_recipient_ == "user") {
    state_ = State::BodyUser;
  } else if (current_recipient_ == "commentary") {
    state_ = State::BodyCommentary;
  } else {
    state_ = State::BodyTool;
  }
  return true;
}

MuseStreamParser::StepOutput MuseStreamParser::push(int32_t tok_id) {
  StepOutput out;
  if (tok_id == eot_tok_id_ && eot_tok_id_ >= 0) {
    finish_current_body(out, /*final_flush=*/false);
    state_ = State::HeaderWaitStart;
    return out;
  }
  if (tok_id == eom_tok_id_ && eom_tok_id_ >= 0) {
    finish_current_body(out, /*final_flush=*/false);
    header_buf_.clear();
    state_ = State::HeaderWaitStart;
    return out;
  }
  if (tok_id == start_tok_id_ && start_tok_id_ >= 0) {
    finish_current_body(out, /*final_flush=*/false);
    header_buf_.clear();
    (void)header_dec_.flush();
    state_ = State::HeaderAccum;
    return out;
  }
  if (tok_id == message_tok_id_ && message_tok_id_ >= 0) {
    if (state_ == State::HeaderAccum || state_ == State::HeaderWaitStart) {
      (void)transition_from_header(out);
    }
    return out;
  }

  switch (state_) {
    case State::HeaderWaitStart: {
      if (tok_.is_special(tok_id)) return out;
      const std::string piece = header_dec_.push(tok_id, /*skip_special=*/true);
      if (!piece.empty()) {
        header_buf_.append(piece);
        state_ = State::HeaderAccum;
      }
      return out;
    }
    case State::HeaderAccum: {
      if (tok_.is_special(tok_id)) return out;
      const std::string piece = header_dec_.push(tok_id, /*skip_special=*/true);
      header_buf_.append(piece);
      // Safety valve: if model outputs degenerate prose with no `<|message|>`, stop buffering after 256 bytes.
      if (header_buf_.size() > 256 && header_buf_.find("to=") == std::string::npos) {
        out.content_delta.append(header_buf_);
        header_buf_.clear();
        state_ = State::BodyUser;
      }
      return out;
    }
    case State::BodySelf: {
      out.reasoning_delta = reasoning_dec_.push(tok_id, /*skip_special=*/true);
      return out;
    }
    case State::BodyUser:
    case State::BodyCommentary: {
      if (!tok_.is_special(tok_id)) out.is_content_token = true;
      out.content_delta = content_dec_.push(tok_id, /*skip_special=*/true);
      return out;
    }
    case State::BodyTool: {
      const std::string piece = tool_dec_.push(tok_id, /*skip_special=*/true);
      tool_buf_.append(piece);
      return out;
    }
  }
  return out;
}

MuseStreamParser::StepOutput MuseStreamParser::flush(bool truncated) {
  StepOutput out;
  finish_current_body(out, /*final_flush=*/true, truncated);
  state_ = State::HeaderWaitStart;
  return out;
}

int resolve_default_max_tokens() {
  if (const char* env = std::getenv("VXD_DEFAULT_MAX_TOKENS"); env && *env) {
    char* endp = nullptr;
    errno = 0;
    const long long v = std::strtoll(env, &endp, 10);
    if (errno == 0 && endp && endp != env && *endp == '\0' && v >= 16) {
      return static_cast<int>(std::clamp<long long>(v, 16, 1048576));
    }
  }
  return 4096;
}

bool is_auth_exempt_endpoint(std::string_view method, std::string_view path) {
  if (method == "OPTIONS") return true;
  if (method == "GET" && (path == "/" || path == "/index.html" || path == "/ui" || path == "/api/version")) {
    return true;
  }
  if ((method == "GET" || method == "HEAD") && (path == "/health" || path == "/v1/health")) return true;
  return false;
}

bool verify_bearer_auth(std::string_view api_key,
                        std::string_view method,
                        std::string_view path,
                        std::string_view authorization_header) {
  if (api_key.empty() || is_auth_exempt_endpoint(method, path)) return true;
  const std::string_view hdr = trim_sv(authorization_header);
  if (hdr.size() < 7) return false;
  if (ascii_lower(hdr.substr(0, 7)) != "bearer ") return false;
  const std::string_view provided = trim_sv(hdr.substr(7));
  if (provided.size() != api_key.size()) return false;
  uint8_t diff = 0;
  for (size_t i = 0; i < api_key.size(); ++i) {
    diff |= static_cast<uint8_t>(provided[i] ^ api_key[i]);
  }
  return diff == 0;
}

bool verify_x_api_key_auth(std::string_view api_key,
                           std::string_view method,
                           std::string_view path,
                           std::string_view x_api_key_header) {
  if (api_key.empty() || is_auth_exempt_endpoint(method, path)) return true;
  const std::string_view provided = trim_sv(x_api_key_header);
  if (provided.size() != api_key.size()) return false;
  uint8_t diff = 0;
  for (size_t i = 0; i < api_key.size(); ++i) {
    diff |= static_cast<uint8_t>(provided[i] ^ api_key[i]);
  }
  return diff == 0;
}

std::string resolve_cors_origin(std::string_view req_origin, bool has_api_key) {
  (void)has_api_key;
  const std::string_view trimmed = trim_sv(req_origin);
  if (trimmed.empty()) return {};
  if (is_local_http_origin(trimmed)) return std::string(trimmed);
  return {};
}

std::string resolve_cors_origin(std::string_view req_origin,
                                bool has_api_key,
                                std::string_view configured_cors_origin) {
  const std::string_view cfg = trim_sv(configured_cors_origin);
  if (!cfg.empty()) {
    return std::string(cfg);
  }
  return resolve_cors_origin(req_origin, has_api_key);
}

bool parse_strict_content_length(std::string_view sv, size_t max_bytes, size_t& out_len, bool& out_too_large) {
  out_len = 0;
  out_too_large = false;
  const std::string_view t = trim_sv(sv);
  if (t.empty()) return false;
  uint64_t val = 0;
  for (char c : t) {
    if (c < '0' || c > '9') return false;
    const uint64_t d = static_cast<uint64_t>(c - '0');
    if (d > static_cast<uint64_t>(max_bytes) || val > (static_cast<uint64_t>(max_bytes) - d) / 10ull) {
      out_too_large = true;
      return false;
    }
    val = val * 10ull + d;
  }
  out_len = static_cast<size_t>(val);
  return true;
}

bool should_http_keep_alive(std::string_view http_version, std::string_view connection_hdr) {
  const std::string low_conn = ascii_lower(connection_hdr);
  auto has_token = [&](std::string_view tok) -> bool {
    size_t pos = 0;
    while (pos < low_conn.size()) {
      const size_t comma = low_conn.find(',', pos);
      const std::string_view part =
          trim_sv((comma == std::string::npos) ? std::string_view(low_conn).substr(pos)
                                               : std::string_view(low_conn).substr(pos, comma - pos));
      if (part == tok) return true;
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
    return false;
  };
  if (has_token("close")) return false;
  if (http_version == "HTTP/1.1" || http_version == "http/1.1") return true;
  return has_token("keep-alive");
}

std::string base64_encode(std::span<const uint8_t> data) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((data.size() + 2u) / 3u) * 4u);
  size_t i = 0;
  while (i + 3u <= data.size()) {
    const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                       (static_cast<uint32_t>(data[i + 1u]) << 8) |
                       static_cast<uint32_t>(data[i + 2u]);
    out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
    out.push_back(kAlphabet[(v >> 6) & 0x3Fu]);
    out.push_back(kAlphabet[v & 0x3Fu]);
    i += 3u;
  }
  const size_t rem = data.size() - i;
  if (rem == 1u) {
    const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
    out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
    out.push_back('=');
    out.push_back('=');
  } else if (rem == 2u) {
    const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) | (static_cast<uint32_t>(data[i + 1u]) << 8);
    out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
    out.push_back(kAlphabet[(v >> 6) & 0x3Fu]);
    out.push_back('=');
  }
  return out;
}

bool percent_decode_uri_segment(std::string_view raw, std::string& decoded_out) {
  decoded_out.clear();
  decoded_out.reserve(raw.size());
  auto hex_val = [](char c, int& v) -> bool {
    if (c >= '0' && c <= '9') { v = c - '0'; return true; }
    if (c >= 'a' && c <= 'f') { v = 10 + (c - 'a'); return true; }
    if (c >= 'A' && c <= 'F') { v = 10 + (c - 'A'); return true; }
    return false;
  };
  for (size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] == '%') {
      if (i + 2 >= raw.size()) return false;
      int hi = 0, lo = 0;
      if (!hex_val(raw[i + 1], hi) || !hex_val(raw[i + 2], lo)) return false;
      const uint8_t byte = static_cast<uint8_t>((hi << 4) | lo);
      if (byte == 0) return false;
      decoded_out.push_back(static_cast<char>(byte));
      i += 2;
    } else {
      decoded_out.push_back(raw[i]);
    }
  }
  return true;
}

bool parse_completions_prompt(const JsonValue& body, std::string& prompt_out, std::string& err_out) {
  prompt_out.clear();
  const JsonValue* pval = body.find("prompt");
  if (!pval || pval->is_null()) {
    err_out = "'prompt' must be a non-empty string or 1-element string array";
    return false;
  }
  if (pval->is_string()) {
    if (pval->str.empty()) {
      err_out = "'prompt' must be non-empty";
      return false;
    }
    prompt_out = pval->str;
    return true;
  }
  if (pval->is_array()) {
    if (pval->arr.empty()) {
      err_out = "'prompt' array must not be empty";
      return false;
    }
    if (pval->arr.size() > 1) {
      err_out = "multiple prompts in a single /v1/completions request are not supported yet; "
                "pass a single string or 1-element array";
      return false;
    }
    if (!pval->arr[0].is_string() || pval->arr[0].str.empty()) {
      err_out = "'prompt' array element must be a non-empty string";
      return false;
    }
    prompt_out = pval->arr[0].str;
    return true;
  }
  err_out = "'prompt' must be a non-empty string or 1-element string array";
  return false;
}

bool parse_completions_prompts(const JsonValue& body,
                               int vocab_size,
                               std::vector<CompletionsPromptItem>& out,
                               std::string& err_out) {
  out.clear();
  err_out.clear();
  const JsonValue* pval = body.find("prompt");
  if (!pval || pval->is_null()) {
    err_out = "'prompt' must be a non-empty string, string array, token-ID array, or array of token-ID arrays";
    return false;
  }
  constexpr size_t kMaxBatchPrompts = 32;
  if (pval->is_string()) {
    if (pval->str.empty()) {
      err_out = "'prompt' must be non-empty";
      return false;
    }
    CompletionsPromptItem item;
    item.is_tokens = false;
    item.text = pval->str;
    out.push_back(std::move(item));
    return true;
  }
  if (pval->is_array()) {
    if (pval->arr.empty()) {
      err_out = "'prompt' array must not be empty";
      return false;
    }
    const auto& first = pval->arr[0];
    if (first.is_string()) {
      if (pval->arr.size() > kMaxBatchPrompts) {
        err_out = "'prompt' array exceeds maximum batch size of 32";
        return false;
      }
      for (const auto& elem : pval->arr) {
        if (!elem.is_string() || elem.str.empty()) {
          err_out = "all elements of string 'prompt' array must be non-empty strings";
          return false;
        }
        CompletionsPromptItem item;
        item.is_tokens = false;
        item.text = elem.str;
        out.push_back(std::move(item));
      }
      return true;
    }
    auto parse_tok_array = [&](const std::vector<JsonValue>& arr, std::vector<int32_t>& toks) -> bool {
      if (arr.empty()) {
        err_out = "token-ID 'prompt' array must not be empty";
        return false;
      }
      toks.clear();
      toks.reserve(arr.size());
      for (const auto& ev : arr) {
        int64_t tid = 0;
        if (!parse_strict_json_int64(ev, tid) || tid < 0 || (vocab_size > 0 && tid >= vocab_size)) {
          err_out = "invalid token ID in 'prompt' array";
          return false;
        }
        toks.push_back(static_cast<int32_t>(tid));
      }
      return true;
    };
    if (first.is_number()) {
      CompletionsPromptItem item;
      item.is_tokens = true;
      if (!parse_tok_array(pval->arr, item.tokens)) return false;
      out.push_back(std::move(item));
      return true;
    }
    if (first.is_array()) {
      if (pval->arr.size() > kMaxBatchPrompts) {
        err_out = "'prompt' array exceeds maximum batch size of 32";
        return false;
      }
      for (const auto& elem : pval->arr) {
        if (!elem.is_array()) {
          err_out = "nested 'prompt' array elements must be integer token-ID arrays";
          return false;
        }
        CompletionsPromptItem item;
        item.is_tokens = true;
        if (!parse_tok_array(elem.arr, item.tokens)) return false;
        out.push_back(std::move(item));
      }
      return true;
    }
  }
  err_out = "'prompt' must be a non-empty string, string array, token-ID array, or array of token-ID arrays";
  return false;
}

bool parse_sampling_params_from_json(const JsonValue& body,
                                     int max_context,
                                     int vocab_size,
                                     ParsedSamplingParams& out,
                                     std::string& err_out) {
  out = ParsedSamplingParams{};

  if (const JsonValue* tv = body.find("temperature"); tv && !tv->is_null()) {
    if (!tv->is_number()) { err_out = "'temperature' must be a number"; return false; }
    const double d = tv->as_double(0.0);
    if (!std::isfinite(d) || d < 0.0 || d > 100.0) {
      err_out = "'temperature' must be finite and in [0, 100]";
      return false;
    }
    out.temperature = static_cast<float>(d);
  }

  if (const JsonValue* pv = body.find("top_p"); pv && !pv->is_null()) {
    if (!pv->is_number()) { err_out = "'top_p' must be a number"; return false; }
    const double d = pv->as_double(1.0);
    if (!std::isfinite(d) || d <= 0.0 || d > 1.0) {
      err_out = "'top_p' must be finite and in (0, 1]";
      return false;
    }
    out.top_p = static_cast<float>(d);
  }

  if (const JsonValue* kv = body.find("top_k"); kv && !kv->is_null()) {
    int64_t k64 = 0;
    if (!parse_strict_json_int64(*kv, k64) || k64 < 0) {
      err_out = "'top_k' must be an integer >= 0";
      return false;
    }
    out.top_k = static_cast<int>(std::min<int64_t>(k64, static_cast<int64_t>(vocab_size)));
  }

  if (const JsonValue* mv = body.find("min_p"); mv && !mv->is_null()) {
    if (!mv->is_number()) { err_out = "'min_p' must be a number"; return false; }
    const double d = mv->as_double(0.0);
    if (!std::isfinite(d) || d < 0.0 || d > 1.0) {
      err_out = "'min_p' must be finite and in [0, 1]";
      return false;
    }
    out.min_p = static_cast<float>(d);
  }

  const JsonValue* rv = body.find("repetition_penalty");
  if (!rv || rv->is_null()) rv = body.find("repeat_penalty");
  if (rv && !rv->is_null()) {
    if (!rv->is_number()) { err_out = "'repetition_penalty' must be a number"; return false; }
    const double d = rv->as_double(1.0);
    if (!std::isfinite(d) || d <= 0.0 || d > 100.0) {
      err_out = "'repetition_penalty' must be finite and in (0, 100]";
      return false;
    }
    out.repetition_penalty = static_cast<float>(d);
  }

  if (const JsonValue* ppv = body.find("presence_penalty"); ppv && !ppv->is_null()) {
    if (!ppv->is_number()) { err_out = "'presence_penalty' must be a number"; return false; }
    const double d = ppv->as_double(0.0);
    if (!std::isfinite(d) || d < -10.0 || d > 10.0) {
      err_out = "'presence_penalty' must be finite and in [-10, 10]";
      return false;
    }
    out.presence_penalty = static_cast<float>(d);
  }

  if (const JsonValue* fpv = body.find("frequency_penalty"); fpv && !fpv->is_null()) {
    if (!fpv->is_number()) { err_out = "'frequency_penalty' must be a number"; return false; }
    const double d = fpv->as_double(0.0);
    if (!std::isfinite(d) || d < -10.0 || d > 10.0) {
      err_out = "'frequency_penalty' must be finite and in [-10, 10]";
      return false;
    }
    out.frequency_penalty = static_cast<float>(d);
  }

  if (const JsonValue* lb = body.find("logit_bias"); lb && !lb->is_null()) {
    if (!lb->is_object()) { err_out = "'logit_bias' must be an object"; return false; }
    for (const auto& [k, v] : lb->obj) {
      if (!v.is_number()) { err_out = "'logit_bias' values must be numbers"; return false; }
      const double b = v.as_double(0.0);
      if (!std::isfinite(b) || b < -100.0 || b > 100.0) {
        err_out = "'logit_bias' values must be finite and in [-100, 100]";
        return false;
      }
      char* endp = nullptr;
      errno = 0;
      const long long tid = std::strtoll(k.c_str(), &endp, 10);
      if (errno == ERANGE || !endp || endp == k.c_str() || *endp != '\0') {
        err_out = "'logit_bias' keys must be integer token IDs";
        return false;
      }
      if (tid >= 0 && tid < vocab_size) {
        out.logit_bias.emplace_back(static_cast<int32_t>(tid), static_cast<float>(b));
      }
    }
  }

  const JsonValue* mt = body.find("max_completion_tokens");
  if (!mt || mt->is_null()) mt = body.find("max_tokens");
  if (mt && !mt->is_null()) {
    int64_t mt64 = 0;
    if (!parse_strict_json_int64(*mt, mt64)) {
      err_out = "'max_tokens' must be a positive integer";
      return false;
    }
    if (mt64 < 1) {
      err_out = "'max_tokens' must be >= 1";
      return false;
    }
    out.max_tokens = static_cast<int>(std::clamp<int64_t>(mt64, 1, static_cast<int64_t>(max_context)));
  } else {
    out.max_tokens = std::min(resolve_default_max_tokens(), std::max(1, max_context));
  }

  if (const JsonValue* sv = body.find("seed"); sv && !sv->is_null()) {
    int64_t s64 = 0;
    if (!parse_strict_json_int64(*sv, s64)) {
      err_out = "'seed' must be an integer";
      return false;
    }
    out.has_seed = true;
    out.seed = static_cast<uint64_t>(s64);
  }
  return true;
}

std::string_view playground_html_view() {
  return webui_playground_html();
}

StopSequenceFilter::StopSequenceFilter(std::vector<std::string> stops) {
  for (auto& s : stops) {
    if (!s.empty()) stops_.push_back(std::move(s));
  }
}

bool StopSequenceFilter::push(std::string_view chunk, std::string& emit_out) {
  emit_out.clear();
  if (hit_) return true;
  if (stops_.empty()) {
    emit_out.assign(chunk);
    return false;
  }
  pending_.append(chunk);

  size_t best_pos = std::string::npos;
  const std::string* best_stop = nullptr;
  for (const auto& st : stops_) {
    const size_t p = pending_.find(st);
    if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
      best_pos = p;
      best_stop = &st;
    }
  }
  if (best_pos != std::string::npos) {
    emit_out = pending_.substr(0, best_pos);
    pending_.clear();
    if (best_stop) matched_stop_ = *best_stop;
    hit_ = true;
    return true;
  }

  size_t max_hold = 0;
  for (const auto& st : stops_) {
    const size_t lim = std::min(pending_.size(), st.size() - 1);
    for (size_t h = lim; h > max_hold; --h) {
      if (std::memcmp(pending_.data() + (pending_.size() - h), st.data(), h) == 0) {
        max_hold = h;
        break;
      }
    }
  }

  const size_t safe_len = pending_.size() - max_hold;
  if (safe_len > 0) {
    emit_out = pending_.substr(0, safe_len);
    pending_.erase(0, safe_len);
  }
  return false;
}

std::string StopSequenceFilter::flush() {
  if (hit_) return {};
  std::string out = std::move(pending_);
  pending_.clear();
  return out;
}

ContentStopLogprobFilter::ContentStopLogprobFilter(std::vector<std::string> stops, int initial_text_offset)
    : stop_filter_(std::move(stops)), initial_text_offset_(initial_text_offset) {}

void ContentStopLogprobFilter::push_token_logprob(const TokenLogprobEntry& lp) {
  if (stop_filter_.hit_stop()) return;
  utf8_pending_lps_.push_back(lp);
}

void ContentStopLogprobFilter::commit_decoded_lps(size_t seg_start, size_t seg_end) {
  for (auto& lp : utf8_pending_lps_) {
    lp.text_offset = initial_text_offset_ + static_cast<int>(seg_start);
    stop_pending_lps_.push_back(HeldLogprob{seg_start, seg_end, std::move(lp)});
  }
  utf8_pending_lps_.clear();
}

void ContentStopLogprobFilter::release_confirmed_lps(std::vector<TokenLogprobEntry>& released_lps_out) {
  while (!stop_pending_lps_.empty() && stop_pending_lps_.front().start_byte < emitted_bytes_total_) {
    released_lps_out.push_back(std::move(stop_pending_lps_.front().lp));
    stop_pending_lps_.pop_front();
  }
}

bool ContentStopLogprobFilter::push_decoded(std::string_view decoded_chunk,
                                            std::string& emit_out,
                                            std::vector<TokenLogprobEntry>& released_lps_out) {
  emit_out.clear();
  released_lps_out.clear();
  if (stop_filter_.hit_stop()) {
    utf8_pending_lps_.clear();
    stop_pending_lps_.clear();
    return true;
  }
  if (decoded_chunk.empty()) return false;

  const size_t seg_start = decoded_bytes_total_;
  const size_t seg_end = seg_start + decoded_chunk.size();
  decoded_bytes_total_ = seg_end;
  commit_decoded_lps(seg_start, seg_end);

  const bool matched_stop = stop_filter_.push(decoded_chunk, emit_out);
  emitted_bytes_total_ += emit_out.size();
  release_confirmed_lps(released_lps_out);
  if (matched_stop) {
    utf8_pending_lps_.clear();
    stop_pending_lps_.clear();
  }
  return matched_stop;
}

void ContentStopLogprobFilter::flush(std::string_view decoder_tail,
                                     std::string& emit_out,
                                     std::vector<TokenLogprobEntry>& released_lps_out) {
  emit_out.clear();
  released_lps_out.clear();
  if (stop_filter_.hit_stop()) {
    utf8_pending_lps_.clear();
    stop_pending_lps_.clear();
    return;
  }
  if (!decoder_tail.empty()) {
    std::string emit1;
    std::vector<TokenLogprobEntry> lps1;
    const bool matched_stop = push_decoded(decoder_tail, emit1, lps1);
    emit_out.append(emit1);
    for (auto& lp : lps1) released_lps_out.push_back(std::move(lp));
    if (matched_stop) return;
  }
  const std::string held = stop_filter_.flush();
  if (!held.empty()) {
    emit_out.append(held);
    emitted_bytes_total_ += held.size();
    release_confirmed_lps(released_lps_out);
  }
  utf8_pending_lps_.clear();
  stop_pending_lps_.clear();
}

void RouterLifecycleController::set_catalog(std::vector<std::string> ids) {
  std::unique_lock<std::shared_mutex> lk(runtime_mu_);
  catalog_ = std::move(ids);
}

void RouterLifecycleController::set_loader(LoaderFn loader) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  loader_ = std::move(loader);
}

void RouterLifecycleController::install_initial(std::shared_ptr<Handle> h) {
  std::unique_lock<std::shared_mutex> lk(runtime_mu_);
  active_ = std::move(h);
  loading_ = false;
  loading_model_.clear();
  load_error_.clear();
  if (active_ && !catalog_contains_unlocked(active_->model_id)) {
    catalog_.push_back(active_->model_id);
  }
}

void RouterLifecycleController::report_scheduler_fatal(const std::shared_ptr<Handle>& h,
                                                       const std::string& err) {
  if (!h) return;
  std::lock_guard<std::mutex> flk(h->fatal_mu);
  h->fatal_error = err;
}

bool RouterLifecycleController::catalog_contains_unlocked(const std::string& id) const {
  return std::find(catalog_.begin(), catalog_.end(), id) != catalog_.end();
}

bool RouterLifecycleController::try_unload(int& out_http, std::string& err_out) {
  out_http = 200;
  err_out.clear();
  std::lock_guard<std::mutex> slk(swap_mu_);
  if (!loader_) {
    out_http = 400;
    err_out = "Cannot unload model: server has no model loader configured to reload it";
    return false;
  }
  std::shared_ptr<Handle> old;
  {
    std::unique_lock<std::shared_mutex> lk(runtime_mu_);
    old = std::move(active_);
  }
  if (old) old->active.store(false, std::memory_order_release);
  return true;
}

bool RouterLifecycleController::acquire_lease(const std::string& requested_model,
                                              bool strict_model_match,
                                              Lease& out_lease,
                                              int& out_http,
                                              std::string& err_out) {
  out_lease = Lease{};
  out_http = 200;
  err_out.clear();

  auto matches_active = [&](const std::shared_ptr<Handle>& h) -> bool {
    if (!h) return false;
    if (requested_model.empty()) return true;
    if (h->model_id == requested_model) return true;
    return !router_mode_ && !strict_model_match;
  };

  while (true) {
    bool wait_for_load = false;
    {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (matches_active(active_)) {
        out_lease.handle = active_;
        out_lease.lock = std::move(rlk);
        return true;
      }
      if (loading_) {
        if (!router_mode_ && !strict_model_match) {
          out_http = 503;
          err_out = "Model '" + loading_model_ + "' is still loading; retry shortly";
          return false;
        }
        wait_for_load = true;
      }
    }
    if (wait_for_load) {
      std::lock_guard<std::mutex> slk(swap_mu_);
      continue;
    }

    std::lock_guard<std::mutex> slk(swap_mu_);
    {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (matches_active(active_)) {
        out_lease.handle = active_;
        out_lease.lock = std::move(rlk);
        return true;
      }
      if (!loader_) {
        if (!catalog_.empty() && !requested_model.empty() &&
            (router_mode_ || strict_model_match) && !catalog_contains_unlocked(requested_model)) {
          out_http = 404;
          err_out = "Model '" + requested_model + "' not found in server model catalog";
          return false;
        }
        out_http = 503;
        err_out = load_error_.empty() ? "No model is currently loaded" : ("Model failed to load: " + load_error_);
        return false;
      }
    }

    std::string target_id = requested_model;
    {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (target_id.empty() && !catalog_.empty()) target_id = catalog_.front();
      if (target_id.empty()) {
        out_http = 503;
        err_out = "No model specified and model catalog is empty";
        return false;
      }
      if (!catalog_.empty() && !catalog_contains_unlocked(target_id)) {
        out_http = 404;
        err_out = "Model '" + target_id + "' not found in server model catalog";
        return false;
      }
    }

    std::shared_ptr<Handle> old;
    {
      std::unique_lock<std::shared_mutex> lk(runtime_mu_);
      old = std::move(active_);
      loading_ = true;
      loading_model_ = target_id;
      load_error_.clear();
    }
    if (old) old->active.store(false, std::memory_order_release);

    try {
      std::shared_ptr<Handle> loaded = loader_(target_id);
      if (!loaded) vx::fail("Loader returned null runtime for '{}'", target_id);
      {
        std::unique_lock<std::shared_mutex> lk(runtime_mu_);
        active_ = std::move(loaded);
        loading_ = false;
        loading_model_.clear();
        load_error_.clear();
        if (!catalog_contains_unlocked(active_->model_id)) catalog_.push_back(active_->model_id);
      }
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      out_lease.handle = active_;
      out_lease.lock = std::move(rlk);
      return true;
    } catch (const std::exception& e) {
      {
        std::unique_lock<std::shared_mutex> lk(runtime_mu_);
        loading_ = false;
        loading_model_.clear();
        load_error_ = e.what();
      }
      out_http = 503;
      err_out = std::string("Failed loading model '") + target_id + "': " + e.what();
      return false;
    }
  }
}

RouterHealthSnapshot RouterLifecycleController::health() const {
  RouterHealthSnapshot snap;
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  if (!active_) {
    if (loading_) {
      snap.http_status = 503;
      snap.status = "loading";
      snap.model = loading_model_;
      return snap;
    }
    if (!load_error_.empty()) {
      snap.http_status = 503;
      snap.status = "error";
      snap.error = load_error_;
      return snap;
    }
    if (router_mode_) {
      snap.http_status = 200;
      snap.status = "ok";
      snap.loaded = false;
      return snap;
    }
    snap.http_status = 503;
    snap.status = "unloaded";
    return snap;
  }
  std::string fatal;
  {
    std::lock_guard<std::mutex> flk(active_->fatal_mu);
    fatal = active_->fatal_error;
  }
  if (!fatal.empty()) {
    snap.http_status = 503;
    snap.status = "error";
    snap.model = active_->model_id;
    snap.error = "Scheduler fatal error: " + fatal;
    return snap;
  }
  snap.http_status = 200;
  snap.status = "ok";
  snap.model = active_->model_id;
  snap.loaded = true;
  return snap;
}

std::string RouterLifecycleController::active_model_id() const {
  std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
  return active_ ? active_->model_id : std::string();
}

#if defined(AXD_HAVE_CUDA)

namespace {

#if defined(_WIN32)
using NativeSock = SOCKET;
constexpr NativeSock kInvalidSock = INVALID_SOCKET;
void close_native_sock(NativeSock s) {
  if (s != kInvalidSock) ::closesocket(s);
}
struct WsaGuard {
  WsaGuard() {
    WSADATA wsa{};
    if (::WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
      vx::fail("WSAStartup(2.2) failed");
    }
  }
  ~WsaGuard() { ::WSACleanup(); }
};
void ensure_sockets_init() {
  static WsaGuard guard;
  (void)guard;
}
#else
using NativeSock = int;
constexpr NativeSock kInvalidSock = -1;
void close_native_sock(NativeSock s) {
  if (s >= 0) ::close(s);
}
void ensure_sockets_init() {
  static bool sigpipe_ignored = []() {
    std::signal(SIGPIPE, SIG_IGN);
    return true;
  }();
  (void)sigpipe_ignored;
}
#endif

constexpr size_t kMaxHttpBodyBytes = 64u << 20;  // 64 MiB

bool send_all(NativeSock s, std::string_view data) {
  size_t off = 0;
  while (off < data.size()) {
    const size_t rem = data.size() - off;
#if defined(_WIN32)
    const int chunk = static_cast<int>(std::min<size_t>(rem, 1u << 20));
    const int n = ::send(s, data.data() + off, chunk, 0);
#elif defined(MSG_NOSIGNAL)
    const ssize_t n = ::send(s, data.data() + off, rem, MSG_NOSIGNAL);
#else
    const ssize_t n = ::send(s, data.data() + off, rem, 0);
#endif
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::string http_version = "HTTP/1.1";
  bool keep_alive = false;
  std::vector<std::pair<std::string, std::string>> headers;
  std::string body;

  std::string header(std::string_view key_lower) const {
    for (const auto& kv : headers) {
      if (kv.first == key_lower) return kv.second;
    }
    return {};
  }
};

enum class HttpReadStatus : uint8_t {
  Ok = 0,
  Closed = 1,
  BadRequest = 2,
  PayloadTooLarge = 3,
};

bool is_client_socket_disconnected(NativeSock s) {
#if defined(_WIN32)
  WSAPOLLFD pfd{};
  pfd.fd = s;
  pfd.events = POLLRDNORM;
  const int rc = ::WSAPoll(&pfd, 1, 0);
  if (rc < 0) return true;
  if (rc == 0) return false;
  if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) return true;
  if ((pfd.revents & POLLRDNORM) != 0) {
    char peek_b = 0;
    const int n = ::recv(s, &peek_b, 1, MSG_PEEK);
    if (n == 0) return true;
    if (n < 0) {
      const int err = ::WSAGetLastError();
      if (err != WSAEWOULDBLOCK) return true;
    }
  }
  return false;
#else
  pollfd pfd{};
  pfd.fd = s;
  pfd.events = POLLIN;
  const int rc = ::poll(&pfd, 1, 0);
  if (rc < 0) return (errno != EINTR);
  if (rc == 0) return false;
  if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) return true;
  if ((pfd.revents & POLLIN) != 0) {
    char peek_b = 0;
    const ssize_t n = ::recv(s, &peek_b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
  }
  return false;
#endif
}

bool wait_socket_readable(NativeSock s, int timeout_ms, const std::atomic<bool>& stop_flag) {
  int elapsed = 0;
  while (elapsed < timeout_ms && !stop_flag.load(std::memory_order_acquire)) {
    const int step = std::min(200, timeout_ms - elapsed);
#if defined(_WIN32)
    WSAPOLLFD pfd{};
    pfd.fd = s;
    pfd.events = POLLRDNORM;
    const int rc = ::WSAPoll(&pfd, 1, step);
    if (rc < 0) return false;
    if (rc > 0) return (pfd.revents & (POLLERR | POLLNVAL)) == 0;
#else
    pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLIN;
    const int rc = ::poll(&pfd, 1, step);
    if (rc < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (rc > 0) return (pfd.revents & (POLLERR | POLLNVAL)) == 0;
#endif
    elapsed += step;
  }
  return false;
}

HttpReadStatus read_http_request(NativeSock s, HttpRequest& req, std::string& io_buf) {
  req = HttpRequest{};
  char buf[8192];
  size_t hdr_end = io_buf.find("\r\n\r\n");

  while (hdr_end == std::string::npos) {
    if (io_buf.size() > 65536) return HttpReadStatus::BadRequest;
#if defined(_WIN32)
    const int n = ::recv(s, buf, sizeof(buf), 0);
#else
    const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
    if (n <= 0) return io_buf.empty() ? HttpReadStatus::Closed : HttpReadStatus::BadRequest;
    io_buf.append(buf, static_cast<size_t>(n));
    hdr_end = io_buf.find("\r\n\r\n");
  }

  const std::string_view hdr_block(io_buf.data(), hdr_end);
  const size_t line0_end = hdr_block.find("\r\n");
  const std::string_view req_line = (line0_end == std::string_view::npos) ? hdr_block : hdr_block.substr(0, line0_end);
  const size_t sp1 = req_line.find(' ');
  if (sp1 == std::string_view::npos) return HttpReadStatus::BadRequest;
  const size_t sp2 = req_line.find(' ', sp1 + 1);
  if (sp2 == std::string_view::npos) return HttpReadStatus::BadRequest;

  req.method = std::string(req_line.substr(0, sp1));
  std::string_view target_uri = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const size_t qpos = target_uri.find('?');
  if (qpos != std::string_view::npos) target_uri = target_uri.substr(0, qpos);
  req.path = std::string(target_uri);
  req.http_version = std::string(trim_sv(req_line.substr(sp2 + 1)));

  size_t cur = (line0_end == std::string_view::npos) ? hdr_block.size() : (line0_end + 2);
  while (cur < hdr_block.size()) {
    const size_t nl = hdr_block.find("\r\n", cur);
    const std::string_view line = (nl == std::string_view::npos) ? hdr_block.substr(cur) : hdr_block.substr(cur, nl - cur);
    const size_t colon = line.find(':');
    if (colon != std::string_view::npos) {
      req.headers.emplace_back(ascii_lower(trim_sv(line.substr(0, colon))),
                               std::string(trim_sv(line.substr(colon + 1))));
    }
    if (nl == std::string_view::npos) break;
    cur = nl + 2;
  }
  req.keep_alive = should_http_keep_alive(req.http_version, req.header("connection"));

  io_buf.erase(0, hdr_end + 4);
  const std::string te = ascii_lower(req.header("transfer-encoding"));
  const bool is_chunked = (te.find("chunked") != std::string::npos);

  // Validate Content-Length strictly before sending any `100 Continue`.
  bool has_cl = false;
  size_t target_len = 0;
  if (!is_chunked) {
    for (const auto& [k, v] : req.headers) {
      if (k != "content-length") continue;
      size_t parsed_cl = 0;
      bool too_large = false;
      if (!parse_strict_content_length(v, kMaxHttpBodyBytes, parsed_cl, too_large)) {
        return too_large ? HttpReadStatus::PayloadTooLarge : HttpReadStatus::BadRequest;
      }
      if (has_cl && parsed_cl != target_len) return HttpReadStatus::BadRequest;
      has_cl = true;
      target_len = parsed_cl;
    }
  }

  // RFC 9110 `Expect: 100-continue` support (required by curl and large base64 image uploads).
  const std::string expect_hdr = ascii_lower(req.header("expect"));
  if (expect_hdr.find("100-continue") != std::string::npos) {
    const bool need_more_body = is_chunked || (has_cl && io_buf.size() < target_len);
    if (need_more_body) {
      if (!send_all(s, "HTTP/1.1 100 Continue\r\n\r\n")) return HttpReadStatus::Closed;
    }
  }

  if (is_chunked) {
    size_t p = 0;
    auto compact = [&]() {
      if (p > 0) {
        io_buf.erase(0, p);
        p = 0;
      }
    };
    auto recv_more = [&]() -> bool {
      if (io_buf.size() - p > kMaxHttpBodyBytes + 65536u) return false;
#if defined(_WIN32)
      const int n = ::recv(s, buf, sizeof(buf), 0);
#else
      const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
      if (n <= 0) return false;
      io_buf.append(buf, static_cast<size_t>(n));
      return true;
    };
    while (true) {
      size_t crlf = io_buf.find("\r\n", p);
      while (crlf == std::string::npos) {
        if (io_buf.size() - p > 4096u) return HttpReadStatus::BadRequest;
        if (!recv_more()) return HttpReadStatus::BadRequest;
        crlf = io_buf.find("\r\n", p);
      }
      std::string_view size_line = std::string_view(io_buf).substr(p, crlf - p);
      const size_t semi = size_line.find(';');
      if (semi != std::string_view::npos) size_line = size_line.substr(0, semi);
      size_line = trim_sv(size_line);
      if (size_line.empty()) return HttpReadStatus::BadRequest;
      uint64_t chunk_sz = 0;
      for (char c : size_line) {
        uint64_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(10 + (c - 'a'));
        else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(10 + (c - 'A'));
        else return HttpReadStatus::BadRequest;
        if (chunk_sz > (static_cast<uint64_t>(kMaxHttpBodyBytes) >> 4)) {
          return HttpReadStatus::PayloadTooLarge;
        }
        chunk_sz = (chunk_sz << 4) | d;
      }
      if (chunk_sz > kMaxHttpBodyBytes) return HttpReadStatus::PayloadTooLarge;
      p = crlf + 2;

      if (chunk_sz == 0) {
        // Consume optional trailer section ending with `\r\n` while preserving any pipelined next request in `io_buf`.
        while (io_buf.size() < p + 2) {
          if (!recv_more()) return HttpReadStatus::BadRequest;
        }
        if (io_buf[p] == '\r' && io_buf[p + 1] == '\n') {
          p += 2;
          compact();
          break;
        }
        size_t tr_end = io_buf.find("\r\n\r\n", p);
        while (tr_end == std::string::npos) {
          if (io_buf.size() - p > 16384u) return HttpReadStatus::BadRequest;
          if (!recv_more()) return HttpReadStatus::BadRequest;
          tr_end = io_buf.find("\r\n\r\n", p);
        }
        p = tr_end + 4;
        compact();
        break;
      }

      if (req.body.size() + static_cast<size_t>(chunk_sz) > kMaxHttpBodyBytes) {
        return HttpReadStatus::PayloadTooLarge;
      }
      while (io_buf.size() < p + static_cast<size_t>(chunk_sz) + 2u) {
        if (!recv_more()) return HttpReadStatus::BadRequest;
      }
      if (io_buf[p + static_cast<size_t>(chunk_sz)] != '\r' ||
          io_buf[p + static_cast<size_t>(chunk_sz) + 1u] != '\n') {
        return HttpReadStatus::BadRequest;
      }
      req.body.append(io_buf.data() + p, static_cast<size_t>(chunk_sz));
      p += static_cast<size_t>(chunk_sz) + 2u;
      compact();
    }
    return HttpReadStatus::Ok;
  }

  if (has_cl) {
    while (io_buf.size() < target_len) {
#if defined(_WIN32)
      const int n = ::recv(s, buf, sizeof(buf), 0);
#else
      const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
      if (n <= 0) return HttpReadStatus::BadRequest;
      io_buf.append(buf, static_cast<size_t>(n));
    }
    req.body = io_buf.substr(0, target_len);
    io_buf.erase(0, target_len);
  }
  return HttpReadStatus::Ok;
}

void append_cors_headers(std::string& hdr, std::string_view cors_origin) {
  if (!cors_origin.empty()) {
    hdr += "Access-Control-Allow-Origin: " + std::string(cors_origin) + "\r\n";
    hdr += "Vary: Origin\r\n";
    hdr += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n";
    hdr += "Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n";
  }
}

void send_http_response(NativeSock s,
                        int status_code,
                        std::string_view status_text,
                        std::string_view content_type,
                        std::string_view body,
                        std::string_view cors_origin = {},
                        bool head_only = false,
                        bool keep_alive = false) {
  std::string hdr;
  hdr.reserve(360 + (head_only ? 0u : body.size()));
  hdr += "HTTP/1.1 " + std::to_string(status_code) + " " + std::string(status_text) + "\r\n";
  hdr += "Content-Type: " + std::string(content_type) + "\r\n";
  hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  if (keep_alive) {
    hdr += "Connection: keep-alive\r\nKeep-Alive: timeout=30, max=128\r\n";
  } else {
    hdr += "Connection: close\r\n";
  }
  append_cors_headers(hdr, cors_origin);
  hdr += "\r\n";
  if (!head_only) hdr.append(body);
  (void)send_all(s, hdr);
}

void send_json_error(NativeSock s,
                     int status_code,
                     std::string_view status_text,
                     std::string_view message,
                     std::string_view cors_origin = {},
                     bool keep_alive = false) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("error").begin_object();
  jw.key("message").value(message);
  jw.key("type").value(status_code >= 500 ? "server_error" : "invalid_request_error");
  jw.key("code").value(status_code);
  jw.end_object();
  jw.end_object();
  send_http_response(s, status_code, status_text, "application/json; charset=utf-8", jw.str(), cors_origin, false, keep_alive);
}

TokenLogprobEntry compute_token_logprob_entry(const float* logits,
                                              int V,
                                              int32_t sampled_tok,
                                              float temperature,
                                              int top_k,
                                              const tok::Tokenizer& tok,
                                              int text_offset = 0) {
  TokenLogprobEntry entry;
  entry.token_id = sampled_tok;
  entry.text_offset = text_offset;
  if (sampled_tok >= 0 && sampled_tok < V) {
    entry.token = tok.decode(std::vector<int32_t>{sampled_tok}, /*skip_special=*/false);
  }
  if (!logits || V <= 0) return entry;

  const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
  float max_v = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < V; ++i) {
    const float v = logits[i];
    if (std::isfinite(v) && v > max_v) max_v = v;
  }
  if (!std::isfinite(max_v)) return entry;
  const float scaled_max = max_v * inv_t;
  double sum_exp = 0.0;
  for (int i = 0; i < V; ++i) {
    const float v = logits[i];
    if (std::isfinite(v)) {
      sum_exp += std::exp(static_cast<double>(v * inv_t - scaled_max));
    }
  }
  const double lse = static_cast<double>(scaled_max) + std::log(std::max(1e-30, sum_exp));
  if (sampled_tok >= 0 && sampled_tok < V && std::isfinite(logits[sampled_tok])) {
    entry.logprob = static_cast<float>(static_cast<double>(logits[sampled_tok] * inv_t) - lse);
  } else {
    entry.logprob = -100.0f;
  }

  const int k = std::clamp(top_k, 0, 20);
  if (k > 0) {
    std::vector<std::pair<float, int32_t>> best;
    best.reserve(static_cast<size_t>(k + 1));
    for (int i = 0; i < V; ++i) {
      const float v = logits[i];
      if (!std::isfinite(v)) continue;
      if (static_cast<int>(best.size()) < k || v > best.back().first) {
        best.emplace_back(v, static_cast<int32_t>(i));
        for (size_t j = best.size() - 1; j > 0 && best[j].first > best[j - 1].first; --j) {
          std::swap(best[j], best[j - 1]);
        }
        if (static_cast<int>(best.size()) > k) best.pop_back();
      }
    }
    entry.top_logprobs.reserve(best.size());
    for (const auto& [v, id] : best) {
      const std::string tstr = tok.decode(std::vector<int32_t>{id}, /*skip_special=*/false);
      const float lp = static_cast<float>(static_cast<double>(v * inv_t) - lse);
      entry.top_logprobs.emplace_back(tstr, lp);
    }
  }
  return entry;
}

void write_utf8_bytes_array(vx::JsonWriter& jw, std::string_view s) {
  jw.key("bytes").begin_array();
  for (unsigned char b : s) jw.value(static_cast<int64_t>(b));
  jw.end_array();
}

void write_chat_token_logprob_obj(vx::JsonWriter& jw, const TokenLogprobEntry& e) {
  jw.begin_object();
  jw.key("token").value(e.token);
  jw.key("logprob").value(static_cast<double>(e.logprob));
  write_utf8_bytes_array(jw, e.token);
  jw.key("top_logprobs").begin_array();
  for (const auto& [ts, lp] : e.top_logprobs) {
    jw.begin_object();
    jw.key("token").value(ts);
    jw.key("logprob").value(static_cast<double>(lp));
    write_utf8_bytes_array(jw, ts);
    jw.end_object();
  }
  jw.end_array();
  jw.end_object();
}

void write_chat_logprobs_field(vx::JsonWriter& jw, std::span<const TokenLogprobEntry> entries) {
  jw.key("logprobs").begin_object();
  jw.key("content").begin_array();
  for (const auto& e : entries) write_chat_token_logprob_obj(jw, e);
  jw.end_array();
  jw.end_object();
}

void write_cmpl_logprobs_field(vx::JsonWriter& jw, std::span<const TokenLogprobEntry> entries) {
  jw.key("logprobs").begin_object();
  jw.key("tokens").begin_array();
  for (const auto& e : entries) jw.value(e.token);
  jw.end_array();
  jw.key("token_logprobs").begin_array();
  for (const auto& e : entries) jw.value(static_cast<double>(e.logprob));
  jw.end_array();
  jw.key("top_logprobs").begin_array();
  for (const auto& e : entries) {
    jw.begin_object();
    for (const auto& [ts, lp] : e.top_logprobs) jw.key(ts).value(static_cast<double>(lp));
    jw.end_object();
  }
  jw.end_array();
  jw.key("text_offset").begin_array();
  for (const auto& e : entries) jw.value(e.text_offset);
  jw.end_array();
  jw.end_object();
}

void write_usage_and_telemetry(vx::JsonWriter& jw,
                               int prompt_tokens,
                               int completion_tokens,
                               const spec::SpecResult& res) {
  jw.key("usage").begin_object();
  jw.key("prompt_tokens").value(prompt_tokens);
  jw.key("completion_tokens").value(completion_tokens);
  jw.key("total_tokens").value(prompt_tokens + completion_tokens);
  jw.key("prompt_tokens_details").begin_object();
  jw.key("cached_tokens").value(res.reused_prefix_tokens);
  jw.end_object();
  jw.end_object();

  jw.key("timings").begin_object();
  jw.key("cache_n").value(res.reused_prefix_tokens);
  jw.key("prompt_n").value(res.prefilled_tokens);
  jw.key("prompt_ms").value(res.prefill_ms);
  jw.key("predicted_n").value(completion_tokens);
  jw.key("predicted_ms").value(res.gen_ms);
  jw.key("predicted_per_second").value(res.tok_per_sec());
  jw.end_object();

  jw.key("meta_info").begin_object();
  jw.key("reused_prefix_tokens").value(res.reused_prefix_tokens);
  jw.key("prefilled_tokens").value(res.prefilled_tokens);
  jw.key("prefill_ms").value(res.prefill_ms);
  jw.key("decode_ms").value(res.gen_ms);
  jw.key("draft_ms").value(res.draft_ms);
  jw.key("decode_tok_per_s").value(res.tok_per_sec());
  jw.key("spec_verify_ct").value(res.rounds);
  jw.key("spec_accept_length").value(res.mean_tau());
  jw.end_object();
}

std::string build_sse_http_headers(std::string_view cors_origin,
                                   std::string_view initial_frame = {}) {
  std::string hdr =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/event-stream; charset=utf-8\r\n"
      "Cache-Control: no-cache\r\n"
      "Connection: close\r\n"
      "X-Accel-Buffering: no\r\n";
  append_cors_headers(hdr, cors_origin);
  hdr += "\r\n";
  if (!initial_frame.empty()) hdr.append(initial_frame);
  return hdr;
}

std::string build_sse_error_and_done(int status_code, std::string_view message) {
  vx::JsonWriter ejw;
  ejw.begin_object();
  ejw.key("error").begin_object();
  ejw.key("message").value(message);
  ejw.key("type").value(status_code >= 500 ? "server_error" : "invalid_request_error");
  ejw.key("code").value(status_code);
  ejw.end_object();
  ejw.end_object();
  return "data: " + ejw.str() + "\n\ndata: [DONE]\n\n";
}

std::string build_sse_usage_and_done(std::string_view id,
                                     std::string_view object_type,
                                     int64_t created_ts,
                                     std::string_view model_id,
                                     bool include_usage,
                                     int prompt_tokens,
                                     int completion_tokens,
                                     const spec::SpecResult& res) {
  std::string tail_frames;
  if (include_usage) {
    vx::JsonWriter ujw;
    ujw.begin_object();
    ujw.key("id").value(id);
    ujw.key("object").value(object_type);
    ujw.key("created").value(created_ts);
    ujw.key("model").value(model_id);
    ujw.key("choices").begin_array().end_array();
    write_usage_and_telemetry(ujw, prompt_tokens, completion_tokens, res);
    ujw.end_object();
    tail_frames += "data: " + ujw.str() + "\n\n";
  }
  tail_frames += "data: [DONE]\n\n";
  return tail_frames;
}

uint64_t fnv1a_hash_bytes(std::span<const uint8_t> data) {
  uint64_t h = 14695981039346656037ull;
  for (uint8_t b : data) {
    h ^= static_cast<uint64_t>(b);
    h *= 1099511628211ull;
  }
  h ^= static_cast<uint64_t>(data.size());
  h *= 1099511628211ull;
  return h;
}

void extract_message_content(const JsonValue* content_val,
                             std::string& out_text,
                             std::vector<std::string>& out_images) {
  out_text.clear();
  out_images.clear();
  if (!content_val || content_val->is_null()) return;
  if (content_val->is_string()) {
    out_text = strip_sentinel_from_user_text(content_val->str);
    return;
  }
  if (content_val->is_array()) {
    for (const auto& part : content_val->arr) {
      if (part.is_string()) {
        out_text += strip_sentinel_from_user_text(part.str);
      } else if (part.is_object()) {
        const auto* tp = part.find("type");
        const std::string tstr = tp ? tp->as_string("text") : "text";
        if (tstr == "text" || tstr == "input_text" || tstr == "output_text") {
          const auto* tx = part.find("text");
          if (tx && tx->is_string()) out_text += strip_sentinel_from_user_text(tx->str);
        } else if (tstr == "image_url" || tstr == "image" || tstr == "input_image") {
          std::string src;
          if (const auto* iu = part.find("image_url")) {
            if (iu->is_string()) src = iu->str;
            else if (iu->is_object()) {
              if (const auto* u = iu->find("url"); u && u->is_string()) src = u->str;
            }
          }
          if (src.empty()) {
            if (const auto* u = part.find("url"); u && u->is_string()) src = u->str;
            else if (const auto* im = part.find("image"); im && im->is_string()) src = im->str;
          }
          if (!src.empty()) {
            out_text += kImagePlaceholderSentinel;
            out_images.push_back(std::move(src));
          }
        }
      }
    }
  }
}

bool parse_sampling_from_json(const JsonValue& body,
                              int max_context,
                              int vocab_size,
                              spec::SpecConfig& scfg,
                              int& max_tokens_out,
                              std::string& err_out) {
  ParsedSamplingParams parsed;
  if (!parse_sampling_params_from_json(body, max_context, vocab_size, parsed, err_out)) {
    return false;
  }
  scfg.temperature = parsed.temperature;
  scfg.top_p = parsed.top_p;
  scfg.top_k = parsed.top_k;
  scfg.min_p = parsed.min_p;
  scfg.repetition_penalty = parsed.repetition_penalty;
  scfg.presence_penalty = parsed.presence_penalty;
  scfg.frequency_penalty = parsed.frequency_penalty;
  scfg.logit_bias = std::move(parsed.logit_bias);
  max_tokens_out = parsed.max_tokens;
  if (parsed.has_seed) {
    scfg.seed = parsed.seed;
  } else if (scfg.temperature > 0.0f) {
    scfg.seed = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
  } else {
    scfg.seed = 42;
  }
  return true;
}

std::vector<std::string> parse_stop_sequences(const JsonValue& body) {
  std::vector<std::string> stop_seqs;
  if (const JsonValue* st = body.find("stop")) {
    if (st->is_string() && !st->str.empty()) {
      stop_seqs.push_back(st->str);
    } else if (st->is_array()) {
      for (const auto& elem : st->arr) {
        if (elem.is_string() && !elem.str.empty()) stop_seqs.push_back(elem.str);
      }
    }
  }
  return stop_seqs;
}

void write_tool_calls_array(vx::JsonWriter& jw, const std::vector<ToolCall>& calls, bool with_index) {
  jw.key("tool_calls").begin_array();
  for (size_t i = 0; i < calls.size(); ++i) {
    jw.begin_object();
    if (with_index) jw.key("index").value(static_cast<int64_t>(i));
    jw.key("id").value(calls[i].id);
    jw.key("type").value("function");
    jw.key("function").begin_object();
    jw.key("name").value(calls[i].name);
    jw.key("arguments").value(calls[i].arguments);
    jw.end_object();
    jw.end_object();
  }
  jw.end_array();
}

}  // namespace

void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<vision::VisionEncodeResult>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out) {
  expanded_ids_out.clear();
  mm_spans_out.clear();
  size_t total_extra = 0;
  for (const auto& img : encoded_images) total_extra += static_cast<size_t>(img.num_merged_tokens + 2);
  expanded_ids_out.reserve(raw_prompt_ids.size() + total_extra);

  size_t img_cursor = 0;
  for (int32_t id : raw_prompt_ids) {
    if (id == vspec.image_token_id && img_cursor < encoded_images.size()) {
      const auto& img = encoded_images[img_cursor++];
      expanded_ids_out.push_back(vspec.image_start_token_id);
      const int span_off = static_cast<int>(expanded_ids_out.size());
      expanded_ids_out.insert(expanded_ids_out.end(), static_cast<size_t>(img.num_merged_tokens), vspec.image_token_id);
      expanded_ids_out.push_back(vspec.image_end_token_id);
      mm_spans_out.push_back(engine::MultimodalEmbedSpan{
          span_off,
          img.num_merged_tokens,
          img.embeds_f32.data(),
      });
    } else {
      expanded_ids_out.push_back(id);
    }
  }
  if (img_cursor != encoded_images.size()) {
    vx::fail("vision: placeholder count ({}) != attached image count ({})", img_cursor, encoded_images.size());
  }
}

struct OpenAIServer::StreamSink {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> out_frames;
  bool headers_sent = false;
  int total_children = 0;
  int finished_children = 0;
  int first_error_status = 0;
  std::string first_error_text;
  std::string first_error_msg;
  std::atomic<bool> cancelled{false};

  int sum_prompt_tokens = 0;
  int sum_completion_tokens = 0;
  int sum_reused_prefix = 0;
  int sum_prefilled = 0;
  double max_prefill_ms = 0.0;
  double max_gen_ms = 0.0;
  uint64_t sum_rounds = 0;
  uint64_t sum_accepted = 0;
};

struct OpenAIServer::EmbeddingRequest {
  std::vector<std::vector<int32_t>> inputs;
  bool mean_pool = true;
  bool l2_normalize = true;

  // Owned exclusively by `scheduler_thread_` for incremental 1-input-per-tick interleaving:
  size_t next_input_idx = 0;
  uint64_t processed_tokens = 0;

  std::mutex mu;
  std::condition_variable cv;
  std::vector<std::vector<float>> embeddings_out;
  int error_status = 0;
  std::string error_status_text;
  std::string error_msg;
  bool finished = false;
  std::atomic<bool> cancelled{false};
};

struct OpenAIServer::BatchRequest {
  uint64_t req_num = 0;
  std::string cmpl_id;
  int64_t created_ts = 0;
  bool is_chat = true;
  bool stream = false;
  bool include_usage_chunk = false;
  bool echo = false;
  std::string echo_prompt_str;
  std::string cors_origin;
  int max_tokens = 512;

  int choice_index = 0;
  bool multi_choice = false;
  std::shared_ptr<StreamSink> shared_sink;
  std::atomic<bool> sink_child_completed{false};
  std::atomic<bool> sse_headers_pushed{false};  // P1-3: Persists HTTP 200 SSE commit state across RequestStreamState lifetimes
  bool want_logprobs = false;
  int top_logprobs = 0;

  spec::SpecConfig scfg;
  std::vector<std::string> stop_seqs;
  std::vector<int32_t> raw_prompt_ids;
  std::vector<std::vector<uint8_t>> raw_img_buffers;
  std::vector<uint64_t> req_img_hashes;
  std::vector<vision::VisionEncodeResult> cached_img_results;

  // Chat-specific metadata:
  std::vector<ToolDef> tools;
  ToolCallPolicy tool_policy;
  bool enable_thinking = false;
  bool muse_direct_user_prefill = false;
  bool active_tools = false;
  std::shared_ptr<spec::JsonSchemaGrammar> grammar;
  std::unordered_map<std::string, std::shared_ptr<spec::JsonSchemaGrammar>> tool_grammars;
  bool any_strict_tool = false;

  // Optional canonical-adapter mode (used by Anthropic / Responses / Ollama handlers):
  struct CanonicalEvent {
    enum class Kind : uint8_t { Start = 0, Content = 1, Reasoning = 2, Tool = 3 };
    Kind kind = Kind::Content;
    std::string text;
    ToolCall tool;
    int prompt_tokens = 0;
    int cached_prompt_tokens = 0;
  };
  bool canonical_mode = false;
  std::deque<CanonicalEvent> canonical_events;
  std::string canonical_content;
  std::string canonical_reasoning;
  std::vector<ToolCall> canonical_tool_calls;
  std::vector<OrderedOutputItem> canonical_ordered_items;
  std::string canonical_stop_reason;
  std::string canonical_matched_stop_seq;
  bool canonical_hit_max_tokens = false;

  // Scheduler -> HTTP worker thread outbound queue (keeps socket I/O off GPU thread!):
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> out_frames;
  std::string final_http_body;
  std::string choice_json;
  int reported_prompt_tokens = 0;
  int reported_completion_tokens = 0;
  spec::SpecResult final_res;
  int error_status = 0;
  std::string error_status_text;
  std::string error_msg;
  bool finished = false;
  std::atomic<bool> cancelled{false};
};

namespace {

// Unified per-request stream/parser/JSON formatter shared seamlessly across Solo DFlash-2 and Continuous Batching.
struct RequestStreamState {
  struct BufferedSseDelta {
    std::string field;
    std::string text;
    std::vector<TokenLogprobEntry> lps;
  };

  std::shared_ptr<OpenAIServer::BatchRequest> req;
  const tok::Tokenizer& tok;
  const ServerConfig& cfg;
  bool is_muse = false;
  int32_t thought_end_tok_id = -1;

  bool role_chunk_pushed = false;
  bool hit_foreign_turn = false;
  bool stopped_single_tool_call = false;
  bool canonical_started = false;
  bool in_thinking = false;
  bool sse_released = true;
  std::vector<BufferedSseDelta> buffered_sse;

  std::string acc_content;
  std::string acc_reasoning;
  std::vector<ToolCall> all_tool_calls;
  std::vector<OrderedOutputItem> ordered_items;
  std::vector<TokenLogprobEntry> token_logprobs;

  void append_ordered_text(OrderedOutputItem::Kind kind, std::string_view text) {
    if (text.empty() || !req->canonical_mode) return;
    if (!ordered_items.empty() && ordered_items.back().kind == kind) {
      ordered_items.back().text.append(text.data(), text.size());
    } else {
      OrderedOutputItem it;
      it.kind = kind;
      it.text.assign(text.data(), text.size());
      ordered_items.push_back(std::move(it));
    }
  }
  void append_ordered_tool(const ToolCall& tc) {
    if (!req->canonical_mode) return;
    OrderedOutputItem it;
    it.kind = OrderedOutputItem::Kind::FunctionCall;
    it.tool_call = tc;
    ordered_items.push_back(std::move(it));
  }
  // P1-9: Unified canonical text/reasoning accumulator shared across Muse & non-Muse deltas and end-of-stream flushes.
  void emit_canonical_text(OrderedOutputItem::Kind kind, std::string_view delta) {
    if (delta.empty() || !req->canonical_mode) return;
    append_ordered_text(kind, delta);
    if (req->stream) {
      OpenAIServer::BatchRequest::CanonicalEvent ev;
      ev.kind = (kind == OrderedOutputItem::Kind::Reasoning)
                    ? OpenAIServer::BatchRequest::CanonicalEvent::Kind::Reasoning
                    : OpenAIServer::BatchRequest::CanonicalEvent::Kind::Content;
      ev.text.assign(delta.data(), delta.size());
      push_canonical_event(std::move(ev));
    }
  }
  // P1-10: Deliver exact prompt + cached prefix token counts to streaming adapters BEFORE first delta!
  void notify_canonical_start(int prompt_tokens, int cached_prompt_tokens) {
    if (!req->canonical_mode || !req->stream || canonical_started) return;
    canonical_started = true;
    OpenAIServer::BatchRequest::CanonicalEvent ev;
    ev.kind = OpenAIServer::BatchRequest::CanonicalEvent::Kind::Start;
    ev.prompt_tokens = prompt_tokens;
    ev.cached_prompt_tokens = cached_prompt_tokens;
    push_canonical_event(std::move(ev));
  }

  tok::StreamDecoder content_dec;
  tok::StreamDecoder reasoning_dec;
  ContentStopLogprobFilter content_pipe;
  std::unique_ptr<MuseStreamParser> muse_parser;

  RequestStreamState(std::shared_ptr<OpenAIServer::BatchRequest> r,
                     const tok::Tokenizer& tokenizer,
                     const ServerConfig& scfg,
                     bool muse_family,
                     int32_t muse_start_id,
                     int32_t content_start_id,
                     int32_t thought_end_id,
                     int32_t muse_eot_id)
      : req(std::move(r)),
        tok(tokenizer),
        cfg(scfg),
        is_muse(muse_family),
        thought_end_tok_id(thought_end_id),
        in_thinking(req->is_chat && (!muse_family) && req->enable_thinking && (thought_end_id >= 0)),
        sse_released(!(req->stream && req->is_chat && req->tool_policy.requires_tool_call())),
        acc_content((!req->is_chat && req->echo) ? req->echo_prompt_str : std::string{}),
        content_dec(tokenizer),
        reasoning_dec(tokenizer),
        content_pipe(req->stop_seqs, (!req->is_chat && req->echo) ? static_cast<int>(req->echo_prompt_str.size()) : 0) {
    if (req->is_chat && muse_family) {
      muse_parser = std::make_unique<MuseStreamParser>(
          tok,
          req->muse_direct_user_prefill ? MuseStreamParser::State::BodyUser : MuseStreamParser::State::HeaderAccum,
          muse_start_id,
          content_start_id,
          thought_end_id,
          muse_eot_id,
          req->active_tools ? &req->tools : nullptr,
          /*initial_call_seq=*/req->req_num * 1000ull + static_cast<uint64_t>(req->choice_index) * 100ull,
          &req->tool_policy);
    }
  }

  bool is_cancelled() const {
    return req->cancelled.load(std::memory_order_acquire) ||
           (req->shared_sink && req->shared_sink->cancelled.load(std::memory_order_acquire));
  }

  // Dynamically selects the active constrained grammar for the current Muse-Glimmer / Chat segment:
  //   - `BodyUser` (or non-Muse Chat): `req->grammar` (`response_format`)
  //   - `BodyTool`: per-tool `parameters` grammar if `strict: true` or JSON `{` body already began
  //   - `HeaderAccum` / `BodySelf` / `BodyCommentary` / ATEM XML `<...`: `nullptr`
  const spec::JsonSchemaGrammar* resolve_active_grammar(bool& is_tool_grammar_out, bool& started_json_body_out) const {
    is_tool_grammar_out = false;
    started_json_body_out = false;
    if (!req->is_chat) return nullptr;
    if (!muse_parser) {
      return req->grammar.get();
    }
    const auto st = muse_parser->state();
    if (st == MuseStreamParser::State::BodyUser) {
      return req->grammar.get();
    }
    if (st == MuseStreamParser::State::BodyTool && !req->tool_grammars.empty()) {
      const std::string& recip = muse_parser->current_recipient();
      auto it = req->tool_grammars.find(recip);
      if (it != req->tool_grammars.end() && it->second) {
        bool is_strict = false;
        for (const auto& td : req->tools) {
          if (td.name == recip && td.strict) {
            is_strict = true;
            break;
          }
        }
        const std::string& tbuf = muse_parser->tool_buf();
        bool started_json = false;
        for (char c : tbuf) {
          if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
          if (c == '{') started_json = true;
          break;
        }
        if (is_strict || started_json) {
          is_tool_grammar_out = true;
          started_json_body_out = started_json;
          return it->second.get();
        }
      }
    }
    return nullptr;
  }

  void push_frame(std::string frame) {
    if (frame.empty() || is_cancelled()) return;
    if (req->multi_choice && req->shared_sink) {
      {
        std::lock_guard<std::mutex> lk(req->shared_sink->mu);
        req->shared_sink->out_frames.push_back(std::move(frame));
      }
      req->shared_sink->cv.notify_one();
      return;
    }
    {
      std::lock_guard<std::mutex> lk(req->mu);
      req->out_frames.push_back(std::move(frame));
    }
    req->cv.notify_one();
  }

  void finalize_shared_sink_locked(OpenAIServer::StreamSink& sink) {
    if (sink.finished_children != sink.total_children || is_cancelled()) return;
    if (sink.first_error_status != 0) {
      if (sink.headers_sent) {
        sink.out_frames.push_back(build_sse_error_and_done(sink.first_error_status, sink.first_error_msg));
      }
      return;
    }
    spec::SpecResult agg;
    agg.reused_prefix_tokens = sink.sum_reused_prefix;
    agg.prefilled_tokens = sink.sum_prefilled;
    agg.prefill_ms = sink.max_prefill_ms;
    agg.gen_ms = sink.max_gen_ms;
    agg.rounds = sink.sum_rounds;
    agg.total_accepted = sink.sum_accepted;
    const std::string_view obj = req->is_chat ? "chat.completion.chunk" : "text_completion";
    sink.out_frames.push_back(build_sse_usage_and_done(
        req->cmpl_id, obj, req->created_ts, cfg.model_id, req->include_usage_chunk,
        sink.sum_prompt_tokens, sink.sum_completion_tokens, agg));
  }

  void fail(int status, std::string_view status_text, std::string_view message) {
    if (req->multi_choice && req->shared_sink) {
      {
        std::lock_guard<std::mutex> lk(req->mu);
        if (req->finished) return;
        req->error_status = status;
        try {
          req->error_status_text.assign(status_text);
          req->error_msg.assign(message);
        } catch (...) {
        }
        req->finished = true;
      }
      req->cv.notify_all();
      // P1-1: Unified exception-safe shared-sink child completion (always increments `finished_children` & notifies!).
      complete_shared_sink_child_error_noexcept(
          *req, status, status_text, message,
          [&](OpenAIServer::StreamSink& sink) { finalize_shared_sink_locked(sink); });
      return;
    }
    {
      std::lock_guard<std::mutex> lk(req->mu);
      if (req->finished) return;
      // P1-3: Check `req->sse_headers_pushed` (persisted on `BatchRequest`) so even temporary cleanup states
      // never overwrite `error_status` after HTTP 200 SSE headers were already sent!
      const bool hdrs_pushed = req->sse_headers_pushed.load(std::memory_order_acquire);
      if (!req->stream || !hdrs_pushed) {
        req->error_status = status;
        try {
          req->error_status_text.assign(status_text);
          req->error_msg.assign(message);
        } catch (...) {
        }
      } else if (!is_cancelled()) {
        try {
          req->out_frames.push_back(build_sse_error_and_done(status, message));
        } catch (...) {
        }
      }
      req->finished = true;
    }
    req->cv.notify_one();
  }

  void finish_cancelled() {
    bool was_finished = false;
    {
      std::lock_guard<std::mutex> lk(req->mu);
      was_finished = req->finished;
      req->finished = true;
    }
    req->cv.notify_one();
    if (!was_finished && req->multi_choice && req->shared_sink &&
        !req->sink_child_completed.exchange(true, std::memory_order_acq_rel)) {
      {
        std::lock_guard<std::mutex> slk(req->shared_sink->mu);
        req->shared_sink->finished_children += 1;
        try {
          finalize_shared_sink_locked(*req->shared_sink);
        } catch (...) {
        }
      }
      req->shared_sink->cv.notify_all();
    }
  }

  void finish_shared_stream_child(int prompt_len, int reported_completion_tokens, const spec::SpecResult& res) {
    {
      std::lock_guard<std::mutex> lk(req->mu);
      req->reported_prompt_tokens = prompt_len;
      req->reported_completion_tokens = reported_completion_tokens;
      req->final_res = res;
      req->finished = true;
    }
    req->cv.notify_one();
    if (req->shared_sink && !req->sink_child_completed.exchange(true, std::memory_order_acq_rel)) {
      {
        std::lock_guard<std::mutex> slk(req->shared_sink->mu);
        req->shared_sink->sum_prompt_tokens += prompt_len;
        req->shared_sink->sum_completion_tokens += reported_completion_tokens;
        req->shared_sink->sum_reused_prefix += res.reused_prefix_tokens;
        req->shared_sink->sum_prefilled += res.prefilled_tokens;
        req->shared_sink->max_prefill_ms = std::max(req->shared_sink->max_prefill_ms, res.prefill_ms);
        req->shared_sink->max_gen_ms = std::max(req->shared_sink->max_gen_ms, res.gen_ms);
        req->shared_sink->sum_rounds += res.rounds;
        req->shared_sink->sum_accepted += res.total_accepted;
        req->shared_sink->finished_children += 1;
        finalize_shared_sink_locked(*req->shared_sink);
      }
      req->shared_sink->cv.notify_one();
    }
  }

  bool ensure_sse_headers() {
    if (is_cancelled()) return false;
    if (req->multi_choice && req->shared_sink) {
      if (!req->sse_headers_pushed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> slk(req->shared_sink->mu);
        if (!req->shared_sink->headers_sent) {
          req->shared_sink->out_frames.push_back(build_sse_http_headers(req->cors_origin));
          req->shared_sink->headers_sent = true;
          req->shared_sink->cv.notify_one();
        }
        req->sse_headers_pushed.store(true, std::memory_order_release);
      }
      if (req->is_chat && !role_chunk_pushed) {
        role_chunk_pushed = true;
        vx::JsonWriter jw;
        jw.begin_object();
        jw.key("id").value(req->cmpl_id);
        jw.key("object").value("chat.completion.chunk");
        jw.key("created").value(req->created_ts);
        jw.key("model").value(cfg.model_id);
        jw.key("choices").begin_array();
        jw.begin_object();
        jw.key("index").value(req->choice_index);
        jw.key("delta").begin_object();
        jw.key("role").value("assistant");
        jw.key("content").value("");
        jw.end_object();
        jw.key("finish_reason").null();
        jw.end_object();
        jw.end_array();
        jw.end_object();
        push_frame("data: " + jw.str() + "\n\n");
      }
      return !is_cancelled();
    }

    if (req->sse_headers_pushed.load(std::memory_order_acquire)) return true;

    if (!req->is_chat) {
      std::string hdr = build_sse_http_headers(req->cors_origin);
      {
        std::lock_guard<std::mutex> lk(req->mu);
        req->out_frames.push_back(std::move(hdr));
        req->sse_headers_pushed.store(true, std::memory_order_release);
      }
      req->cv.notify_one();
      return true;
    }

    role_chunk_pushed = true;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(req->cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(req->created_ts);
    jw.key("model").value(cfg.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(req->choice_index);
    jw.key("delta").begin_object();
    jw.key("role").value("assistant");
    jw.key("content").value("");
    jw.end_object();
    jw.key("finish_reason").null();
    jw.end_object();
    jw.end_array();
    jw.end_object();

    std::string hdr = build_sse_http_headers(req->cors_origin, "data: " + jw.str() + "\n\n");
    {
      std::lock_guard<std::mutex> lk(req->mu);
      req->out_frames.push_back(std::move(hdr));
      req->sse_headers_pushed.store(true, std::memory_order_release);
    }
    req->cv.notify_one();
    return true;
  }

  bool send_cmpl_sse(std::string_view text,
                     const char* finish_reason_opt,
                     std::span<const TokenLogprobEntry> lps = {}) {
    if (!ensure_sse_headers()) return false;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(req->cmpl_id);
    jw.key("object").value("text_completion");
    jw.key("created").value(req->created_ts);
    jw.key("model").value(cfg.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("text").value(text);
    jw.key("index").value(req->choice_index);
    if (req->want_logprobs && !lps.empty()) {
      write_cmpl_logprobs_field(jw, lps);
    } else if (req->want_logprobs) {
      jw.key("logprobs").null();
    }
    if (finish_reason_opt) jw.key("finish_reason").value(finish_reason_opt);
    else jw.key("finish_reason").null();
    jw.end_object();
    jw.end_array();
    jw.end_object();
    push_frame("data: " + jw.str() + "\n\n");
    return !is_cancelled();
  }

  bool send_chat_sse_delta_now(std::string_view field_name,
                               std::string_view text,
                               std::span<const TokenLogprobEntry> lps = {}) {
    if (text.empty()) return true;
    if (!ensure_sse_headers()) return false;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(req->cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(req->created_ts);
    jw.key("model").value(cfg.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(req->choice_index);
    jw.key("delta").begin_object();
    jw.key(field_name).value(text);
    jw.end_object();
    if (req->want_logprobs && field_name == "content" && !lps.empty()) {
      write_chat_logprobs_field(jw, lps);
    }
    jw.key("finish_reason").null();
    jw.end_object();
    jw.end_array();
    jw.end_object();
    push_frame("data: " + jw.str() + "\n\n");
    return !is_cancelled();
  }

  bool flush_buffered_sse() {
    if (sse_released) return !is_cancelled();
    sse_released = true;
    for (const auto& item : buffered_sse) {
      if (!send_chat_sse_delta_now(item.field, item.text, item.lps)) return false;
    }
    buffered_sse.clear();
    return true;
  }

  bool send_chat_sse_delta(std::string_view field_name,
                           std::string_view text,
                           std::span<const TokenLogprobEntry> lps = {}) {
    if (text.empty()) return true;
    if (!sse_released) {
      BufferedSseDelta d;
      d.field = std::string(field_name);
      d.text = std::string(text);
      if (!lps.empty()) {
        d.lps.assign(lps.begin(), lps.end());
      }
      buffered_sse.push_back(std::move(d));
      return true;
    }
    return send_chat_sse_delta_now(field_name, text, lps);
  }

  bool send_chat_sse_tool_call(size_t tc_index, const ToolCall& tc) {
    if (!flush_buffered_sse()) return false;
    if (!ensure_sse_headers()) return false;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(req->cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(req->created_ts);
    jw.key("model").value(cfg.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(req->choice_index);
    jw.key("delta").begin_object();
    jw.key("tool_calls").begin_array();
    jw.begin_object();
    jw.key("index").value(static_cast<int64_t>(tc_index));
    jw.key("id").value(tc.id);
    jw.key("type").value("function");
    jw.key("function").begin_object();
    jw.key("name").value(tc.name);
    jw.key("arguments").value(tc.arguments);
    jw.end_object();
    jw.end_object();
    jw.end_array();
    jw.end_object();
    jw.key("finish_reason").null();
    jw.end_object();
    jw.end_array();
    jw.end_object();
    push_frame("data: " + jw.str() + "\n\n");
    return !is_cancelled();
  }

  void push_canonical_event(OpenAIServer::BatchRequest::CanonicalEvent ev) {
    if (is_cancelled()) return;
    {
      std::lock_guard<std::mutex> lk(req->mu);
      req->canonical_events.push_back(std::move(ev));
    }
    req->cv.notify_one();
  }

  bool emit_muse_step(const MuseStreamParser::StepOutput& step, const TokenLogprobEntry* lp_opt = nullptr) {
    if (!step.reasoning_delta.empty()) {
      acc_reasoning += step.reasoning_delta;
      if (req->canonical_mode) {
        emit_canonical_text(OrderedOutputItem::Kind::Reasoning, step.reasoning_delta);
      } else if (req->stream && !send_chat_sse_delta("reasoning_content", step.reasoning_delta)) {
        return false;
      }
    }
    if (req->want_logprobs && lp_opt && step.is_content_token) {
      content_pipe.push_token_logprob(*lp_opt);
    }
    if (!step.content_delta.empty()) {
      std::string emit_chunk;
      std::vector<TokenLogprobEntry> released_lps;
      const bool matched_stop = content_pipe.push_decoded(step.content_delta, emit_chunk, released_lps);
      if (!released_lps.empty()) {
        token_logprobs.insert(token_logprobs.end(), released_lps.begin(), released_lps.end());
      }
      if (!emit_chunk.empty()) {
        acc_content += emit_chunk;
        if (req->canonical_mode) {
          emit_canonical_text(OrderedOutputItem::Kind::Message, emit_chunk);
        } else if (req->stream && !send_chat_sse_delta("content", emit_chunk, released_lps)) {
          return false;
        }
      }
      if (matched_stop) return false;
    }
    if (!step.completed_tool_calls.empty()) {
      // CX R2 P1-6: Flush any held partial stop-prefix text BEFORE emitting inline tool call so
      // `Text A -> Tool -> Text B` stays strictly chronological even when stop sequences are configured!
      std::string held_before_tool;
      std::vector<TokenLogprobEntry> held_lps;
      content_pipe.flush("", held_before_tool, held_lps);
      if (!held_lps.empty()) {
        token_logprobs.insert(token_logprobs.end(), held_lps.begin(), held_lps.end());
      }
      if (!held_before_tool.empty()) {
        acc_content += held_before_tool;
        if (req->canonical_mode) {
          emit_canonical_text(OrderedOutputItem::Kind::Message, held_before_tool);
        } else if (req->stream && !send_chat_sse_delta("content", held_before_tool, held_lps)) {
          return false;
        }
      }
    }
    for (const auto& tc : step.completed_tool_calls) {
      if (!req->tool_policy.is_tool_allowed(tc.name)) continue;
      if (!req->tool_policy.parallel_tool_calls && !all_tool_calls.empty()) continue;
      const size_t tc_idx = all_tool_calls.size();
      all_tool_calls.push_back(tc);
      if (req->canonical_mode) {
        append_ordered_tool(tc);
        if (req->stream) {
          OpenAIServer::BatchRequest::CanonicalEvent ev;
          ev.kind = OpenAIServer::BatchRequest::CanonicalEvent::Kind::Tool;
          ev.tool = tc;
          push_canonical_event(std::move(ev));
        }
      } else if (req->stream && !send_chat_sse_tool_call(tc_idx, tc)) {
        return false;
      }
      if (!req->tool_policy.parallel_tool_calls) {
        stopped_single_tool_call = true;
        return false;
      }
    }
    if (step.hit_foreign_turn_header) {
      hit_foreign_turn = true;
      return false;
    }
    return !is_cancelled();
  }

  bool emit_echo_if_needed() {
    if (req->stream && !req->is_chat && req->echo && !req->echo_prompt_str.empty()) {
      return send_cmpl_sse(req->echo_prompt_str, nullptr);
    }
    return !is_cancelled();
  }

  bool on_token(int32_t tok_id, const TokenLogprobEntry* lp_opt = nullptr) {
    if (is_cancelled()) return false;
    if (!req->is_chat) {
      const bool is_spec = tok.is_special(tok_id);
      if (req->want_logprobs && lp_opt && !is_spec) {
        content_pipe.push_token_logprob(*lp_opt);
      }
      const std::string piece = content_dec.push(tok_id, /*skip_special=*/true);
      if (piece.empty()) return true;
      std::string emit_chunk;
      std::vector<TokenLogprobEntry> released_lps;
      const bool matched_stop = content_pipe.push_decoded(piece, emit_chunk, released_lps);
      if (!released_lps.empty()) {
        token_logprobs.insert(token_logprobs.end(), released_lps.begin(), released_lps.end());
      }
      if (!emit_chunk.empty()) {
        acc_content += emit_chunk;
        if (req->stream && !send_cmpl_sse(emit_chunk, nullptr, released_lps)) return false;
      }
      return !matched_stop;
    }

    if (muse_parser) {
      const auto step = muse_parser->push(tok_id);
      return emit_muse_step(step, lp_opt);
    }
    if (in_thinking) {
      if (tok_id == thought_end_tok_id) {
        const std::string tail = reasoning_dec.flush();
        if (!tail.empty()) {
          acc_reasoning += tail;
          if (req->canonical_mode) {
            emit_canonical_text(OrderedOutputItem::Kind::Reasoning, tail);
          } else if (req->stream && !send_chat_sse_delta("reasoning_content", tail)) {
            return false;
          }
        }
        in_thinking = false;
        return !is_cancelled();
      }
      const std::string piece = reasoning_dec.push(tok_id, /*skip_special=*/true);
      if (!piece.empty()) {
        acc_reasoning += piece;
        if (req->canonical_mode) {
          emit_canonical_text(OrderedOutputItem::Kind::Reasoning, piece);
        } else if (req->stream && !send_chat_sse_delta("reasoning_content", piece)) {
          return false;
        }
      }
      return !is_cancelled();
    }

    if (req->want_logprobs && lp_opt && !tok.is_special(tok_id)) {
      content_pipe.push_token_logprob(*lp_opt);
    }
    const std::string piece = content_dec.push(tok_id, /*skip_special=*/true);
    if (piece.empty()) return true;
    std::string emit_chunk;
    std::vector<TokenLogprobEntry> released_lps;
    const bool matched_stop = content_pipe.push_decoded(piece, emit_chunk, released_lps);
    if (!released_lps.empty()) {
      token_logprobs.insert(token_logprobs.end(), released_lps.begin(), released_lps.end());
    }
    if (!emit_chunk.empty()) {
      acc_content += emit_chunk;
      if (req->canonical_mode) {
        emit_canonical_text(OrderedOutputItem::Kind::Message, emit_chunk);
      } else if (req->stream && !send_chat_sse_delta("content", emit_chunk, released_lps)) {
        return false;
      }
    }
    return !matched_stop && !is_cancelled();
  }

  void finalize(const spec::SpecResult& res, int prompt_len, bool batched_mode, int slot_id) {
    if (is_cancelled()) {
      finish_cancelled();
      return;
    }

    if (!req->is_chat) {
      const std::string ctail = content_dec.flush();
      std::string final_tail;
      std::vector<TokenLogprobEntry> tail_lps;
      content_pipe.flush(ctail, final_tail, tail_lps);
      if (!tail_lps.empty()) {
        token_logprobs.insert(token_logprobs.end(), tail_lps.begin(), tail_lps.end());
      }
      if (!final_tail.empty()) {
        acc_content += final_tail;
        if (req->stream) (void)send_cmpl_sse(final_tail, nullptr, tail_lps);
      }

      const int reported_completion_tokens =
          std::max(0, static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0));
      const char* finish_reason = (res.hit_stop_token || content_pipe.hit_stop()) ? "stop" : "length";

      if (req->stream) {
        if (!is_cancelled()) {
          (void)send_cmpl_sse("", finish_reason);
        }
        if (req->multi_choice) {
          finish_shared_stream_child(prompt_len, reported_completion_tokens, res);
          return;
        }
        if (!is_cancelled()) {
          push_frame(build_sse_usage_and_done(req->cmpl_id, "text_completion", req->created_ts, cfg.model_id,
                                              req->include_usage_chunk, prompt_len, reported_completion_tokens, res));
        }
        {
          std::lock_guard<std::mutex> lk(req->mu);
          req->reported_prompt_tokens = prompt_len;
          req->reported_completion_tokens = reported_completion_tokens;
          req->final_res = res;
          req->finished = true;
        }
        req->cv.notify_one();
        return;
      }

      auto write_cmpl_choice = [&](vx::JsonWriter& cjw) {
        cjw.begin_object();
        cjw.key("text").value(acc_content);
        cjw.key("index").value(req->choice_index);
        if (req->want_logprobs) {
          write_cmpl_logprobs_field(cjw, token_logprobs);
        } else {
          cjw.key("logprobs").null();
        }
        cjw.key("finish_reason").value(finish_reason);
        cjw.end_object();
      };

      if (req->multi_choice) {
        vx::JsonWriter cjw;
        write_cmpl_choice(cjw);
        {
          std::lock_guard<std::mutex> lk(req->mu);
          req->choice_json = cjw.str();
          req->reported_prompt_tokens = prompt_len;
          req->reported_completion_tokens = reported_completion_tokens;
          req->final_res = res;
          req->finished = true;
        }
        req->cv.notify_one();
        return;
      }

      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("id").value(req->cmpl_id);
      jw.key("object").value("text_completion");
      jw.key("created").value(req->created_ts);
      jw.key("model").value(cfg.model_id);
      jw.key("choices").begin_array();
      write_cmpl_choice(jw);
      jw.end_array();
      write_usage_and_telemetry(jw, prompt_len, reported_completion_tokens, res);
      jw.end_object();
      {
        std::lock_guard<std::mutex> lk(req->mu);
        req->final_http_body = jw.str();
        req->reported_prompt_tokens = prompt_len;
        req->reported_completion_tokens = reported_completion_tokens;
        req->final_res = res;
        req->finished = true;
      }
      req->cv.notify_one();
      return;
    }

    // Chat Completions finalization:
    const bool hit_length = !res.hit_stop_token && !content_pipe.hit_stop() &&
                            !hit_foreign_turn && !stopped_single_tool_call && !res.stopped_by_callback;

    if (muse_parser) {
      const auto tail_step = muse_parser->flush(/*truncated=*/hit_length);
      (void)emit_muse_step(tail_step);
      std::string held_tail;
      std::vector<TokenLogprobEntry> tail_lps;
      content_pipe.flush("", held_tail, tail_lps);
      if (!tail_lps.empty()) {
        token_logprobs.insert(token_logprobs.end(), tail_lps.begin(), tail_lps.end());
      }
      if (!held_tail.empty()) {
        acc_content += held_tail;
        if (req->canonical_mode) {
          emit_canonical_text(OrderedOutputItem::Kind::Message, held_tail);
        } else if (req->stream) {
          (void)send_chat_sse_delta("content", held_tail, tail_lps);
        }
      }
    } else if (in_thinking) {
      const std::string rtail = reasoning_dec.flush();
      if (!rtail.empty()) {
        acc_reasoning += rtail;
        if (req->canonical_mode) {
          emit_canonical_text(OrderedOutputItem::Kind::Reasoning, rtail);
        } else if (req->stream) {
          (void)send_chat_sse_delta("reasoning_content", rtail);
        }
      }
    } else {
      const std::string ctail = content_dec.flush();
      std::string final_tail;
      std::vector<TokenLogprobEntry> tail_lps;
      content_pipe.flush(ctail, final_tail, tail_lps);
      if (!tail_lps.empty()) {
        token_logprobs.insert(token_logprobs.end(), tail_lps.begin(), tail_lps.end());
      }
      if (!final_tail.empty()) {
        acc_content += final_tail;
        if (req->canonical_mode) {
          emit_canonical_text(OrderedOutputItem::Kind::Message, final_tail);
        } else if (req->stream) {
          (void)send_chat_sse_delta("content", final_tail, tail_lps);
        }
      }
    }

    if (!hit_length && req->tool_policy.requires_tool_call() && all_tool_calls.empty()) {
      const std::string req_msg =
          (req->tool_policy.mode == ToolChoiceMode::Specific)
              ? ("Required tool '" + req->tool_policy.forced_name + "' was not called by the model")
              : "Model did not produce a required tool call";
      fail(500, "Internal Server Error", req_msg);
      return;
    }

    const int completion_tokens = static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0);
    const int reported_completion_tokens = std::max(0, completion_tokens);
    const std::string_view finish_reason =
        hit_length
            ? "length"
            : (!all_tool_calls.empty() ? "tool_calls" : (content_pipe.hit_stop() ? "stop_sequence" : "stop"));

    if (req->canonical_mode) {
      notify_canonical_start(prompt_len, res.reused_prefix_tokens);
      std::printf("[REQ #%llu slot=%d%s] prompt=%d (reused=%d, prefill=%d in %.1f ms) | gen=%d tok in %.1f ms (%.2f tok/s, E[tau]=%.2f) | stream=%s [canonical]%s%s\n",
                  static_cast<unsigned long long>(req->req_num),
                  slot_id,
                  batched_mode ? " batch" : " solo",
                  prompt_len,
                  res.reused_prefix_tokens,
                  res.prefilled_tokens,
                  res.prefill_ms,
                  reported_completion_tokens,
                  res.gen_ms,
                  res.tok_per_sec(),
                  res.mean_tau(),
                  req->stream ? "yes" : "no",
                  req->grammar ? " | json_schema" : "",
                  !all_tool_calls.empty() ? " | tool_calls" : "");
      {
        std::lock_guard<std::mutex> lk(req->mu);
        req->canonical_content = std::move(acc_content);
        req->canonical_reasoning = std::move(acc_reasoning);
        req->canonical_tool_calls = std::move(all_tool_calls);
        req->canonical_ordered_items = std::move(ordered_items);
        req->canonical_stop_reason = std::string(finish_reason);
        req->canonical_matched_stop_seq = content_pipe.matched_stop();
        req->canonical_hit_max_tokens = hit_length;
        req->reported_prompt_tokens = prompt_len;
        req->reported_completion_tokens = reported_completion_tokens;
        req->final_res = res;
        req->finished = true;
      }
      req->cv.notify_one();
      return;
    }

    const std::string_view oai_finish_reason =
        (finish_reason == "stop_sequence") ? "stop" : finish_reason;

    std::printf("[REQ #%llu slot=%d%s] prompt=%d (reused=%d, prefill=%d in %.1f ms) | gen=%d tok in %.1f ms (%.2f tok/s, E[tau]=%.2f) | stream=%s%s%s\n",
                static_cast<unsigned long long>(req->req_num),
                slot_id,
                batched_mode ? " batch" : " solo",
                prompt_len,
                res.reused_prefix_tokens,
                res.prefilled_tokens,
                res.prefill_ms,
                reported_completion_tokens,
                res.gen_ms,
                res.tok_per_sec(),
                res.mean_tau(),
                req->stream ? "yes" : "no",
                req->grammar ? " | json_schema" : "",
                !all_tool_calls.empty() ? " | tool_calls" : "");

    if (req->stream) {
      if (!is_cancelled() && flush_buffered_sse() && ensure_sse_headers()) {
        vx::JsonWriter jw;
        jw.begin_object();
        jw.key("id").value(req->cmpl_id);
        jw.key("object").value("chat.completion.chunk");
        jw.key("created").value(req->created_ts);
        jw.key("model").value(cfg.model_id);
        jw.key("choices").begin_array();
        jw.begin_object();
        jw.key("index").value(req->choice_index);
        jw.key("delta").begin_object().end_object();
        jw.key("finish_reason").value(oai_finish_reason);
        jw.end_object();
        jw.end_array();
        jw.end_object();
        push_frame("data: " + jw.str() + "\n\n");
      }
      if (req->multi_choice) {
        finish_shared_stream_child(prompt_len, reported_completion_tokens, res);
        return;
      }
      if (!is_cancelled()) {
        push_frame(build_sse_usage_and_done(req->cmpl_id, "chat.completion.chunk", req->created_ts, cfg.model_id,
                                            req->include_usage_chunk, prompt_len, reported_completion_tokens, res));
      }
      {
        std::lock_guard<std::mutex> lk(req->mu);
        req->reported_prompt_tokens = prompt_len;
        req->reported_completion_tokens = reported_completion_tokens;
        req->final_res = res;
        req->finished = true;
      }
      req->cv.notify_one();
      return;
    }

    auto write_chat_choice = [&](vx::JsonWriter& cjw) {
      cjw.begin_object();
      cjw.key("index").value(req->choice_index);
      cjw.key("message").begin_object();
      cjw.key("role").value("assistant");
      if (!all_tool_calls.empty() && acc_content.empty()) {
        cjw.key("content").null();
      } else {
        cjw.key("content").value(acc_content);
      }
      if (!acc_reasoning.empty()) {
        cjw.key("reasoning_content").value(acc_reasoning);
      }
      if (!all_tool_calls.empty()) {
        write_tool_calls_array(cjw, all_tool_calls, /*with_index=*/false);
      }
      cjw.end_object();
      if (req->want_logprobs) {
        write_chat_logprobs_field(cjw, token_logprobs);
      } else {
        cjw.key("logprobs").null();
      }
      cjw.key("finish_reason").value(oai_finish_reason);
      cjw.end_object();
    };

    if (req->multi_choice) {
      vx::JsonWriter cjw;
      write_chat_choice(cjw);
      {
        std::lock_guard<std::mutex> lk(req->mu);
        req->choice_json = cjw.str();
        req->reported_prompt_tokens = prompt_len;
        req->reported_completion_tokens = reported_completion_tokens;
        req->final_res = res;
        req->finished = true;
      }
      req->cv.notify_one();
      return;
    }

    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(req->cmpl_id);
    jw.key("object").value("chat.completion");
    jw.key("created").value(req->created_ts);
    jw.key("model").value(cfg.model_id);
    jw.key("choices").begin_array();
    write_chat_choice(jw);
    jw.end_array();
    write_usage_and_telemetry(jw, prompt_len, reported_completion_tokens, res);
    jw.end_object();
    {
      std::lock_guard<std::mutex> lk(req->mu);
      req->final_http_body = jw.str();
      req->reported_prompt_tokens = prompt_len;
      req->reported_completion_tokens = reported_completion_tokens;
      req->final_res = res;
      req->finished = true;
    }
    req->cv.notify_one();
  }
};

struct ActiveBatchSlot {
  int slot_id = -1;
  std::unique_ptr<RequestStreamState> st;
  std::vector<int32_t> prompt_ids;
  std::vector<uint64_t> img_hashes;
  std::vector<vision::VisionEncodeResult> img_results;
  std::vector<engine::MultimodalEmbedSpan> full_mm_spans;
  std::vector<uint64_t> block_mm_tags;
  std::vector<int32_t> history_tokens;  // Maintained only when `repetition_penalty != 1.0f`
  int max_tokens = 0;

  // Chunked Prefill Interleaving state:
  bool prefilling = false;
  int prefill_cursor = 0;
  std::chrono::steady_clock::time_point prefill_start;

  spec::SamplingParams sampling;
  bool need_logits = false;
  std::mt19937_64 rng;
  const spec::JsonSchemaGrammar* active_grammar = nullptr;
  spec::JsonGrammarState g_state{};

  int32_t next_token = -1;
  bool dflash_synced = false;
  int df_valid_len = 0;  // Contiguous prefix [0, df_valid_len) valid in DFlash KV for this slot
  spec::SuffixTreeDrafter suffix_drafter;
  spec::SpecResult res;
  double base_gen_ms = 0.0;
  std::chrono::steady_clock::time_point gen_start;
  bool finished = false;
};

const char* kv_format_name(int fmt) {
  if (fmt == 2) return "q4_fwht";
  if (fmt == 1) return "int8";
  return "fp16";
}

std::string build_ndjson_http_headers(std::string_view cors_origin) {
  std::string hdr =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: application/x-ndjson; charset=utf-8\r\n"
      "Cache-Control: no-cache\r\n"
      "Connection: close\r\n"
      "X-Accel-Buffering: no\r\n";
  append_cors_headers(hdr, cors_origin);
  hdr += "\r\n";
  return hdr;
}

}  // namespace

struct OpenAIServer::ActiveRuntime {
  // Declared FIRST so `~ActiveRuntime()` joins `scheduler_thread_` BEFORE `rt.owner_keepalive` destroys GPU engines!
  LoadedModelRuntime rt;
  engine::HybridDenseEngine& target_;
  engine::HybridDenseEngine* companion_drafter_ = nullptr;
  spec::DFlashDrafter* dflash_drafter_ = nullptr;
  vision::VisionEncoder* vision_encoder_ = nullptr;
  const tok::Tokenizer& tok_;
  ServerConfig cfg_;

  std::atomic<uint64_t>& completed_requests_;
  std::atomic<uint64_t>& failed_requests_;
  std::atomic<uint64_t>& total_prompt_tokens_;
  std::atomic<uint64_t>& total_cached_prompt_tokens_;
  std::atomic<uint64_t>& total_generated_tokens_;

  std::vector<int32_t> extra_eos_ids_;
  std::vector<int32_t> all_end_toks_;
  int32_t muse_start_tok_id_ = -1;
  int32_t muse_eot_tok_id_ = -1;
  int32_t thought_end_tok_id_ = -1;
  int32_t content_start_tok_id_ = -1;

  std::mutex vocab_trie_mu_;
  std::shared_ptr<const spec::VocabByteTrie> vocab_trie_;

  std::vector<SlotKvCache> slot_caches_;
  bool slot0_drafters_synced_ = false;
  bool multislot_taps_armed_ = false;

  std::mutex sched_mu_;
  std::condition_variable sched_cv_;
  std::deque<std::shared_ptr<BatchRequest>> pending_queue_;
  std::deque<std::shared_ptr<EmbeddingRequest>> pending_embed_queue_;
  bool scheduler_stopped_ = false;
  std::atomic<int> active_slot_count_{0};
  std::atomic<int> pending_req_count_{0};
  std::atomic<bool> stop_requested_{false};

  mutable std::mutex slots_snap_mu_;
  std::vector<SlotSnapshot> slots_snap_;
  engine::KvPoolStats kv_pool_snap_;

  SafeThreadStopper sched_stopper_;
  std::thread scheduler_thread_;

  ActiveRuntime(LoadedModelRuntime loaded,
                const ServerConfig& server_cfg,
                std::atomic<uint64_t>& completed_requests,
                std::atomic<uint64_t>& failed_requests,
                std::atomic<uint64_t>& total_prompt_tokens,
                std::atomic<uint64_t>& total_cached_prompt_tokens,
                std::atomic<uint64_t>& total_generated_tokens)
      : rt(std::move(loaded)),
        target_(*rt.target),
        companion_drafter_(rt.companion_drafter),
        dflash_drafter_(rt.dflash_drafter),
        vision_encoder_(rt.vision_encoder),
        tok_(*rt.tokenizer),
        cfg_(server_cfg),
        completed_requests_(completed_requests),
        failed_requests_(failed_requests),
        total_prompt_tokens_(total_prompt_tokens),
        total_cached_prompt_tokens_(total_cached_prompt_tokens),
        total_generated_tokens_(total_generated_tokens) {
    if (!rt.model_id.empty()) cfg_.model_id = rt.model_id;
    if (rt.max_context > 0) cfg_.max_context = rt.max_context;
    if (rt.default_spec_window > 0) cfg_.default_spec_window = rt.default_spec_window;
    if (rt.batch_spec_m_cap > 0) cfg_.batch_spec_m_cap = rt.batch_spec_m_cap;
    if (rt.enable_batched_spec >= 0) cfg_.enable_batched_spec = (rt.enable_batched_spec != 0);

    const auto fam = target_.spec().family;
    if (fam == model::Family::MuseGlimmer) {
      muse_start_tok_id_ = tok_.find_special_token_id("<|start|>");
      muse_eot_tok_id_ = tok_.find_special_token_id("<|eot|>");
      thought_end_tok_id_ = tok_.find_special_token_id("<|eom|>");
      content_start_tok_id_ = tok_.find_special_token_id("<|message|>");
      if (muse_eot_tok_id_ >= 0) extra_eos_ids_.push_back(muse_eot_tok_id_);
    } else if (fam == model::Family::Gemma4) {
      const int32_t turn_end = tok_.find_special_token_id("<turn|>");
      if (turn_end >= 0) extra_eos_ids_.push_back(turn_end);
      thought_end_tok_id_ = tok_.find_special_token_id("<channel|>");
    } else if (fam == model::Family::Gemma2 || fam == model::Family::Gemma3) {
      const int32_t eot = tok_.find_special_token_id("<end_of_turn>");
      if (eot >= 0) extra_eos_ids_.push_back(eot);
    } else if (fam == model::Family::Qwen) {
      const int32_t ime = tok_.find_special_token_id("<|im_end|>");
      if (ime >= 0) extra_eos_ids_.push_back(ime);
    } else if (fam == model::Family::Llama) {
      const int32_t eot = tok_.find_special_token_id("<|eot_id|>");
      if (eot >= 0) extra_eos_ids_.push_back(eot);
    }

    all_end_toks_ = extra_eos_ids_;
    if (tok_.eos_id() >= 0 &&
        std::find(all_end_toks_.begin(), all_end_toks_.end(), tok_.eos_id()) == all_end_toks_.end()) {
      all_end_toks_.push_back(tok_.eos_id());
    }

    const int ns = std::max(1, target_.max_slots());
    slot_caches_.resize(static_cast<size_t>(ns));
    slots_snap_.resize(static_cast<size_t>(ns));
    for (int s = 0; s < ns; ++s) {
      slots_snap_[static_cast<size_t>(s)].id = s;
      slots_snap_[static_cast<size_t>(s)].state = "idle";
    }
    kv_pool_snap_ = target_.kv_pool_stats();

    // Validate & arm multi-slot DFlash taps synchronously BEFORE spawning scheduler thread.
    if (dflash_drafter_ && dflash_drafter_->max_slots() > 1) {
      if (const cudaError_t dev_err = cudaSetDevice(target_.device_id()); dev_err != cudaSuccess) {
        (void)cudaGetLastError();
        vx::fail("OpenAIServer: CUDA device selection failed (device={}): {}",
                 target_.device_id(), cudaGetErrorString(dev_err));
      }
      arm_multislot_taps();
    }
    scheduler_thread_ = std::thread([this]() noexcept {
      try {
        this->scheduler_loop();
      } catch (...) {
        stop_requested_.store(true, std::memory_order_release);
      }
    });
  }

  ~ActiveRuntime() {
    try {
      stop_scheduler();
    } catch (...) {
    }
  }

  void stop_scheduler() {
    sched_stopper_.signal_and_join(stop_requested_, &sched_cv_, scheduler_thread_);
  }

  bool is_stop_tok(int32_t tok_id) const {
    if (tok_.eos_id() >= 0 && tok_id == tok_.eos_id()) return true;
    for (int32_t e : extra_eos_ids_) {
      if (e >= 0 && tok_id == e) return true;
    }
    return false;
  }

  std::shared_ptr<const spec::VocabByteTrie> get_or_build_vocab_trie() {
    std::lock_guard<std::mutex> lk(vocab_trie_mu_);
    if (!vocab_trie_) {
      vocab_trie_ = spec::VocabByteTrie::build(tok_);
    }
    return vocab_trie_;
  }

  void arm_multislot_taps() {
    if (!dflash_drafter_ || dflash_drafter_->max_slots() <= 0) return;
    if (multislot_taps_armed_) return;
    target_.configure_target_taps_multi_slot(
        dflash_drafter_->spec().target_layer_ids,
        [this](int sid, const uint16_t* d_taps, int start_pos, int n_tok) {
          if (dflash_drafter_ && sid >= 0 && sid < dflash_drafter_->max_slots()) {
            dflash_drafter_->ingest_contiguous_taps_slot(sid, d_taps, start_pos, n_tok);
          }
        });
    multislot_taps_armed_ = true;
  }

  mutable std::mutex fatal_mu_;
  std::string fatal_error_;

  void set_fatal_error(const std::string& err) {
    std::lock_guard<std::mutex> lk(fatal_mu_);
    fatal_error_ = err;
  }
  std::string get_fatal_error() const {
    std::lock_guard<std::mutex> lk(fatal_mu_);
    return fatal_error_;
  }

  size_t compute_slot_prefix_lcp(int slot_id,
                                 std::span<const int32_t> prompt_ids,
                                 std::span<const uint64_t> req_img_hashes,
                                 std::span<const engine::MultimodalEmbedSpan> mm_spans) const;
  void scheduler_loop();
};

OpenAIServer::OpenAIServer(ServerConfig cfg)
    : cfg_(std::move(cfg)),
      server_start_unix_(static_cast<int64_t>(std::time(nullptr))),
      response_store_(std::make_unique<ResponseStateStore>()) {}

OpenAIServer::OpenAIServer(engine::HybridDenseEngine& target,
                           engine::HybridDenseEngine* companion_drafter,
                           spec::DFlashDrafter* dflash_drafter,
                           const tok::Tokenizer& tokenizer,
                           ServerConfig cfg,
                           vision::VisionEncoder* vision_encoder)
    : OpenAIServer(std::move(cfg)) {
  LoadedModelRuntime rt;
  rt.model_id = cfg_.model_id;
  rt.target = &target;
  rt.companion_drafter = companion_drafter;
  rt.dflash_drafter = dflash_drafter;
  rt.vision_encoder = vision_encoder;
  rt.tokenizer = &tokenizer;
  rt.max_context = cfg_.max_context;
  rt.default_spec_window = cfg_.default_spec_window;
  rt.size_bytes = target.spec().total_model_bytes();
  rt.vram_bytes = target.split_plan().total_vram_used_bytes;
  install_runtime(std::move(rt));
}

OpenAIServer::~OpenAIServer() {
  request_stop();
  {
    std::lock_guard<std::mutex> llk(listen_mu_);
    if (listen_sock_valid_) {
      close_native_sock(static_cast<NativeSock>(listen_sock_));
      listen_sock_ = static_cast<uintptr_t>(kInvalidSock);
      listen_sock_valid_ = false;
    }
  }
  // Wake & stop any active scheduler first so blocked workers unblock before joining!
  {
    std::shared_ptr<ActiveRuntime> ar;
    {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      ar = active_rt_;
    }
    if (ar) ar->stop_scheduler();
  }
  join_all_workers();
  unload_runtime();
}

void OpenAIServer::request_stop() {
  stop_requested_.store(true, std::memory_order_release);
}

void OpenAIServer::set_model_catalog(std::vector<ModelCatalogInfo> catalog) {
  std::unique_lock<std::shared_mutex> lk(runtime_mu_);
  catalog_ = std::move(catalog);
  if (active_rt_) {
    const std::string& aid = active_rt_->rt.model_id;
    for (auto& m : catalog_) {
      m.loaded = (m.id == aid);
    }
  }
}

void OpenAIServer::set_model_loader(RouterModelLoader loader) {
  std::lock_guard<std::mutex> slk(swap_mu_);
  model_loader_ = std::move(loader);
}

void OpenAIServer::set_loading_state(bool loading, std::string model_label, std::string error_msg) {
  std::unique_lock<std::shared_mutex> lk(runtime_mu_);
  loading_ = loading;
  loading_model_ = std::move(model_label);
  load_error_ = std::move(error_msg);
}

bool OpenAIServer::load_initial_runtime(const std::string& model_id,
                                        std::function<LoadedModelRuntime()> loader,
                                        std::string& err_out) {
  err_out.clear();
  std::lock_guard<std::mutex> slk(swap_mu_);
  if (stop_requested_.load(std::memory_order_acquire)) {
    set_loading_state(false, {}, {});
    err_out = "Server stopping";
    return false;
  }
  set_loading_state(true, model_id, {});
  try {
    LoadedModelRuntime loaded = loader();
    if (stop_requested_.load(std::memory_order_acquire)) {
      set_loading_state(false, {}, {});
      err_out = "Server stopping";
      return false;
    }
    install_runtime(std::move(loaded));
    return true;
  } catch (const std::exception& e) {
    err_out = e.what();
    set_loading_state(false, {}, err_out);
    return false;
  }
}

void OpenAIServer::install_runtime(LoadedModelRuntime rt) {
  if (!rt.target || !rt.tokenizer) {
    vx::fail("OpenAIServer::install_runtime: target engine and tokenizer must be non-null");
  }
  if (rt.model_id.empty()) rt.model_id = cfg_.model_id;
  if (rt.max_context <= 0) rt.max_context = cfg_.max_context;
  if (rt.size_bytes == 0) rt.size_bytes = rt.target->spec().total_model_bytes();
  if (rt.vram_bytes == 0) rt.vram_bytes = rt.target->split_plan().total_vram_used_bytes;

  auto new_rt = std::make_shared<ActiveRuntime>(
      std::move(rt), cfg_,
      completed_requests_, failed_requests_,
      total_prompt_tokens_, total_cached_prompt_tokens_, total_generated_tokens_);

  std::shared_ptr<ActiveRuntime> old_rt;
  {
    std::unique_lock<std::shared_mutex> lk(runtime_mu_);
    old_rt = std::move(active_rt_);
    active_rt_ = std::move(new_rt);
    loading_ = false;
    loading_model_.clear();
    load_error_.clear();

    const std::string& mid = active_rt_->rt.model_id;
    bool found_in_cat = false;
    for (auto& m : catalog_) {
      if (m.id == mid) {
        m.loaded = true;
        m.context_length = active_rt_->cfg_.max_context;
        m.has_vision = (active_rt_->vision_encoder_ != nullptr);
        m.has_drafter = (active_rt_->dflash_drafter_ != nullptr || active_rt_->companion_drafter_ != nullptr);
        m.has_tools = (active_rt_->target_.spec().family == model::Family::MuseGlimmer);
        m.has_thinking = (active_rt_->target_.spec().family == model::Family::MuseGlimmer ||
                          active_rt_->target_.spec().family == model::Family::Gemma4 ||
                          active_rt_->target_.spec().family == model::Family::Qwen);
        if (m.family.empty()) m.family = model::family_name(active_rt_->target_.spec().family);
        if (m.quant.empty() && !active_rt_->rt.quant_hint.empty()) m.quant = active_rt_->rt.quant_hint;
        if (m.size_bytes == 0) m.size_bytes = active_rt_->rt.size_bytes;
        m.vram_bytes = active_rt_->rt.vram_bytes;
        found_in_cat = true;
      } else {
        m.loaded = false;
      }
    }
    if (!found_in_cat) {
      ModelCatalogInfo info;
      info.id = mid;
      info.family = model::family_name(active_rt_->target_.spec().family);
      info.quant = !active_rt_->rt.quant_hint.empty()
                       ? active_rt_->rt.quant_hint
                       : std::string(vx::ggml_type_name(active_rt_->target_.spec().ffn_type));
      info.size_bytes = active_rt_->rt.size_bytes;
      info.vram_bytes = active_rt_->rt.vram_bytes;
      info.context_length = active_rt_->cfg_.max_context;
      info.loaded = true;
      info.has_vision = (active_rt_->vision_encoder_ != nullptr);
      info.has_drafter = (active_rt_->dflash_drafter_ != nullptr || active_rt_->companion_drafter_ != nullptr);
      info.has_tools = (active_rt_->target_.spec().family == model::Family::MuseGlimmer);
      info.has_thinking = (active_rt_->target_.spec().family == model::Family::MuseGlimmer ||
                           active_rt_->target_.spec().family == model::Family::Gemma4 ||
                           active_rt_->target_.spec().family == model::Family::Qwen);
      catalog_.push_back(std::move(info));
    }
  }
  if (old_rt) {
    old_rt->stop_scheduler();
    old_rt.reset();
  }
}

void OpenAIServer::unload_runtime() {
  std::shared_ptr<ActiveRuntime> old_rt;
  {
    std::unique_lock<std::shared_mutex> lk(runtime_mu_);
    old_rt = std::move(active_rt_);
    for (auto& m : catalog_) m.loaded = false;
  }
  if (old_rt) {
    old_rt->stop_scheduler();
    old_rt.reset();
  }
}

std::vector<ModelCatalogInfo> OpenAIServer::snapshot_catalog_unlocked() const {
  if (!catalog_.empty()) return catalog_;
  std::vector<ModelCatalogInfo> out;
  if (active_rt_) {
    ModelCatalogInfo info;
    info.id = active_rt_->rt.model_id;
    info.family = model::family_name(active_rt_->target_.spec().family);
    info.quant = !active_rt_->rt.quant_hint.empty()
                     ? active_rt_->rt.quant_hint
                     : std::string(vx::ggml_type_name(active_rt_->target_.spec().ffn_type));
    info.size_bytes = active_rt_->rt.size_bytes;
    info.vram_bytes = active_rt_->rt.vram_bytes;
    info.context_length = active_rt_->cfg_.max_context;
    info.loaded = true;
    info.has_vision = (active_rt_->vision_encoder_ != nullptr);
    info.has_drafter = (active_rt_->dflash_drafter_ != nullptr || active_rt_->companion_drafter_ != nullptr);
    info.has_tools = (active_rt_->target_.spec().family == model::Family::MuseGlimmer);
    info.has_thinking = (active_rt_->target_.spec().family == model::Family::MuseGlimmer ||
                         active_rt_->target_.spec().family == model::Family::Gemma4 ||
                         active_rt_->target_.spec().family == model::Family::Qwen);
    out.push_back(std::move(info));
  } else if (loading_ && !loading_model_.empty()) {
    ModelCatalogInfo info;
    info.id = loading_model_;
    info.context_length = cfg_.max_context;
    info.loaded = false;
    out.push_back(std::move(info));
  }
  return out;
}

bool OpenAIServer::acquire_runtime_lease(const std::string& requested_model,
                                         bool strict_model_match,
                                         RuntimeLease& out_lease,
                                         int& out_http_status,
                                         std::string& err_out) {
  out_lease = RuntimeLease{};
  out_http_status = 200;
  err_out.clear();

  auto matches_active = [&](const std::shared_ptr<ActiveRuntime>& rt) -> bool {
    if (!rt) return false;
    if (requested_model.empty()) return true;
    if (rt->rt.model_id == requested_model) return true;
    return !cfg_.router_mode && !strict_model_match;
  };
  auto catalog_has_unlocked = [&](const std::string& id) -> bool {
    for (const auto& m : catalog_) {
      if (m.id == id) return true;
    }
    return false;
  };

  while (true) {
    if (stop_requested_.load(std::memory_order_acquire)) {
      out_http_status = 503;
      err_out = "Server shutting down";
      return false;
    }

    bool wait_for_active_load = false;
    {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (matches_active(active_rt_)) {
        out_lease.rt = active_rt_;
        out_lease.lock = std::move(rlk);
        return true;
      }
      if (loading_) {
        if (!cfg_.router_mode && !strict_model_match) {
          out_http_status = 503;
          err_out = "Model '" + loading_model_ + "' is still loading into GPU VRAM; retry shortly";
          return false;
        }
        wait_for_active_load = true;
      }
    }
    if (wait_for_active_load) {
      std::lock_guard<std::mutex> slk(swap_mu_);
      continue;
    }

    std::lock_guard<std::mutex> slk(swap_mu_);
    if (stop_requested_.load(std::memory_order_acquire)) {
      out_http_status = 503;
      err_out = "Server shutting down";
      return false;
    }
    {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (matches_active(active_rt_)) {
        out_lease.rt = active_rt_;
        out_lease.lock = std::move(rlk);
        return true;
      }
      if (!model_loader_) {
        if (!catalog_.empty() && !requested_model.empty() &&
            (cfg_.router_mode || strict_model_match) && !catalog_has_unlocked(requested_model)) {
          out_http_status = 404;
          err_out = "Model '" + requested_model + "' not found in server model catalog";
          return false;
        }
        out_http_status = 503;
        if (!load_error_.empty()) {
          err_out = "Model failed to load: " + load_error_;
        } else {
          err_out = "No model is currently loaded";
        }
        return false;
      }
    }

    std::string target_id = requested_model;
    {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (target_id.empty() && !catalog_.empty()) target_id = catalog_.front().id;
      if (target_id.empty()) {
        out_http_status = 503;
        err_out = "No model specified and model catalog is empty";
        return false;
      }
      if (!catalog_.empty() && !catalog_has_unlocked(target_id)) {
        out_http_status = 404;
        err_out = "Model '" + target_id + "' not found in server model catalog";
        return false;
      }
    }

    unload_runtime();
    set_loading_state(true, target_id, {});
    try {
      LoadedModelRuntime loaded = model_loader_(target_id);
      if (stop_requested_.load(std::memory_order_acquire)) {
        set_loading_state(false, {}, {});
        out_http_status = 503;
        err_out = "Server shutting down";
        return false;
      }
      install_runtime(std::move(loaded));
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (!active_rt_) {
        out_http_status = 503;
        err_out = "Model runtime unavailable after load";
        return false;
      }
      out_lease.rt = active_rt_;
      out_lease.lock = std::move(rlk);
      return true;
    } catch (const std::exception& e) {
      set_loading_state(false, {}, e.what());
      out_http_status = 503;
      err_out = std::string("Failed loading model '") + target_id + "': " + e.what();
      return false;
    }
  }
}

bool OpenAIServer::ensure_model_loaded(const std::string& requested_model,
                                       bool strict_model_match,
                                       int& out_http_status,
                                       std::string& err_out) {
  RuntimeLease lease;
  return acquire_runtime_lease(requested_model, strict_model_match, lease, out_http_status, err_out);
}

void OpenAIServer::reap_finished_workers() {
  std::lock_guard<std::mutex> lk(workers_mu_);
  auto it = workers_.begin();
  while (it != workers_.end()) {
    if ((*it)->done.load(std::memory_order_acquire)) {
      if ((*it)->th.joinable()) (*it)->th.join();
      it = workers_.erase(it);
    } else {
      ++it;
    }
  }
}

void OpenAIServer::join_all_workers() {
  std::vector<std::unique_ptr<WorkerSlot>> to_join;
  {
    std::lock_guard<std::mutex> lk(workers_mu_);
    to_join.swap(workers_);
  }
  for (auto& slot : to_join) {
    if (slot && slot->th.joinable()) slot->th.join();
  }
}

void OpenAIServer::bind_listening_socket() {
  ensure_sockets_init();
  std::lock_guard<std::mutex> llk(listen_mu_);
  if (listen_sock_valid_) return;

  const std::string port_str = std::to_string(cfg_.port);
  const bool wildcard = (cfg_.host.empty() || cfg_.host == "*");
  addrinfo hints{};
  hints.ai_family = wildcard ? AF_INET : AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;
  hints.ai_flags = AI_PASSIVE;

  addrinfo* res = nullptr;
  const int gai_rc = ::getaddrinfo(wildcard ? nullptr : cfg_.host.c_str(), port_str.c_str(), &hints, &res);
  if (gai_rc != 0 || !res) {
    vx::fail("OpenAIServer: getaddrinfo({}:{}) failed", cfg_.host, cfg_.port);
  }

  NativeSock lsock = kInvalidSock;
  for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
    NativeSock cand = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (cand == kInvalidSock) continue;

    int opt = 1;
#if defined(_WIN32)
    (void)::setsockopt(cand, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    (void)::setsockopt(cand, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif
    if (ai->ai_family == AF_INET6) {
      int v6only = 0;
#if defined(_WIN32)
      (void)::setsockopt(cand, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&v6only), sizeof(v6only));
#else
      (void)::setsockopt(cand, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
#endif
    }
    if (::bind(cand, ai->ai_addr, static_cast<socklen_t>(ai->ai_addrlen)) == 0 && ::listen(cand, 64) == 0) {
      lsock = cand;
      break;
    }
    close_native_sock(cand);
  }
  ::freeaddrinfo(res);

  if (lsock == kInvalidSock) {
    vx::fail("OpenAIServer: bind/listen({}:{}) failed (port already in use?)", cfg_.host, cfg_.port);
  }
  listen_sock_ = static_cast<uintptr_t>(lsock);
  listen_sock_valid_ = true;
}

void OpenAIServer::serve_forever() {
  bind_listening_socket();
  // P1-5: Do NOT reset `stop_requested_` here — it initializes to `false` on construction,
  // and resetting here would discard an early `request_stop()` from a failing async loader or signal handler!

  NativeSock lsock = kInvalidSock;
  {
    std::lock_guard<std::mutex> llk(listen_mu_);
    lsock = static_cast<NativeSock>(listen_sock_);
  }

  std::printf("[SERVER] VoltaXceed-Dense HTTP/1.1 Keep-Alive + Multi-Protocol Server listening on http://%s:%u\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  {
    std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
    if (active_rt_) {
      const auto pool_st = active_rt_->target_.kv_pool_stats();
      std::printf("[SERVER]   * Continuous Batching: %d KV slot(s) x %d ctx | KV=%s (Paged %d blks / %d tok, chunk=%d)\n",
                  active_rt_->target_.max_slots(),
                  active_rt_->cfg_.max_context,
                  kv_format_name(active_rt_->target_.kv_format()),
                  pool_st.total_blocks,
                  pool_st.total_token_capacity,
                  std::max(64, active_rt_->cfg_.chunked_prefill_size));
    } else if (loading_) {
      std::printf("[SERVER]   * Startup Mode   : Async loading (%s) — /health returns 503 until ready\n",
                  loading_model_.c_str());
    } else if (cfg_.router_mode) {
      std::printf("[SERVER]   * Router Mode    : %zu model(s) cataloged (on-demand load/unload)\n",
                  catalog_.size());
    }
  }
  std::printf("[SERVER]   * WebUI          : http://%s:%u/  (or /ui)\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  std::printf("[SERVER]   * OpenAI API     : /v1/models  /v1/chat/completions  /v1/completions  /v1/responses  /v1/embeddings\n");
  std::printf("[SERVER]   * Anthropic API  : /v1/messages  /v1/messages/count_tokens\n");
  std::printf("[SERVER]   * Ollama API     : /api/tags  /api/ps  /api/show  /api/chat  /api/generate  /api/version\n");
  std::printf("[SERVER]   * Ops & Utility  : /health  /props  /slots  /metrics  /tokenize  /detokenize  /v1/models/load|unload\n");

  const int max_conns = std::max(1, cfg_.max_connections);

  while (!stop_requested_.load(std::memory_order_acquire)) {
    reap_finished_workers();

#if defined(_WIN32)
    WSAPOLLFD pfd{};
    pfd.fd = lsock;
    pfd.events = POLLRDNORM;
    const int prc = ::WSAPoll(&pfd, 1, 200);
#else
    pollfd pfd{};
    pfd.fd = lsock;
    pfd.events = POLLIN;
    const int prc = ::poll(&pfd, 1, 200);
#endif
    if (prc <= 0) continue;
    if (stop_requested_.load(std::memory_order_acquire)) break;

    sockaddr_storage cli_addr{};
#if defined(_WIN32)
    int cli_len = sizeof(cli_addr);
#else
    socklen_t cli_len = sizeof(cli_addr);
#endif
    const NativeSock csock = ::accept(lsock, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
    if (csock == kInvalidSock) continue;

    int nodelay = 1;
#if defined(_WIN32)
    (void)::setsockopt(csock, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
    DWORD timeout_ms = 30000;
    (void)::setsockopt(csock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
    (void)::setsockopt(csock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
#else
    (void)::setsockopt(csock, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    timeval tv{};
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    (void)::setsockopt(csock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(csock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

    reap_finished_workers();
    {
      std::lock_guard<std::mutex> lk(workers_mu_);
      if (static_cast<int>(workers_.size()) >= max_conns) {
        send_json_error(csock, 503, "Service Unavailable",
                        "Server busy: maximum concurrent connection limit reached", cfg_.cors_origin);
        close_native_sock(csock);
        continue;
      }
      auto slot = std::make_unique<WorkerSlot>();
      WorkerSlot* raw_slot = slot.get();
      slot->th = std::thread([this, csock, raw_slot]() {
        struct DoneGuard {
          WorkerSlot* s;
          ~DoneGuard() { s->done.store(true, std::memory_order_release); }
        } guard{raw_slot};
        try {
          this->handle_client(static_cast<uintptr_t>(csock));
        } catch (const std::exception& e) {
          std::fprintf(stderr, "[SERVER] client worker unhandled exception: %s\n", e.what());
        } catch (...) {
          std::fprintf(stderr, "[SERVER] client worker unhandled non-std exception\n");
        }
      });
      workers_.push_back(std::move(slot));
    }
  }

  {
    std::lock_guard<std::mutex> llk(listen_mu_);
    if (listen_sock_valid_) {
      close_native_sock(static_cast<NativeSock>(listen_sock_));
      listen_sock_ = static_cast<uintptr_t>(kInvalidSock);
      listen_sock_valid_ = false;
    }
  }
  {
    std::shared_ptr<ActiveRuntime> ar;
    {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      ar = active_rt_;
    }
    if (ar) ar->stop_scheduler();
  }
  join_all_workers();
  unload_runtime();
}

bool OpenAIServer::prepare_canonical_prompt(ActiveRuntime& ar,
                                            const CanonicalChatInput& in,
                                            PreparedCanonicalPrompt& out,
                                            int& err_http,
                                            std::string& err_msg) {
  out = PreparedCanonicalPrompt{};
  err_http = 400;
  err_msg.clear();

  out.tool_policy.mode = in.tool_choice;
  out.tool_policy.forced_name = in.forced_tool_name;
  out.tool_policy.parallel_tool_calls = in.parallel_tool_calls;
  for (const auto& td : in.tools) out.tool_policy.allowed_names.push_back(td.name);
  if (out.tool_policy.mode == ToolChoiceMode::Specific &&
      std::find(out.tool_policy.allowed_names.begin(), out.tool_policy.allowed_names.end(),
                out.tool_policy.forced_name) == out.tool_policy.allowed_names.end()) {
    err_http = 400;
    err_msg = "Forced tool '" + out.tool_policy.forced_name + "' is not declared in 'tools'";
    return false;
  }

  out.tool_choice = "auto";
  if (out.tool_policy.mode == ToolChoiceMode::None) out.tool_choice = "none";
  else if (out.tool_policy.mode == ToolChoiceMode::Required) out.tool_choice = "required";
  else if (out.tool_policy.mode == ToolChoiceMode::Specific) out.tool_choice = out.tool_policy.forced_name;

  out.is_muse = (ar.target_.spec().family == model::Family::MuseGlimmer);
  out.has_json_schema = !in.response_schema_json.empty();
  out.active_tools = out.tool_policy.allows_any_tool();

  out.enable_thinking = in.has_explicit_thinking ? in.explicit_thinking : false;
  out.reasoning_effort = !in.reasoning_effort.empty() ? in.reasoning_effort : (out.is_muse ? "auto" : "");
  if (out.has_json_schema && !out.active_tools) {
    out.enable_thinking = false;
    if (out.is_muse) out.reasoning_effort = "none";
  }
  if (!validate_tool_choice_runtime_support(ar.target_.spec().family, out.tool_policy, out.has_json_schema, err_msg)) {
    err_http = 400;
    return false;
  }
  if (out.is_muse && !in.has_explicit_thinking && (!out.has_json_schema || out.active_tools)) {
    out.enable_thinking =
        should_use_muse_thinking_auto(in.messages, /*has_json_schema=*/(out.has_json_schema && !out.active_tools));
  }

  std::vector<std::string> all_image_sources;
  for (const auto& m : in.messages) {
    for (const auto& src : m.images) all_image_sources.push_back(src);
  }
  if (!all_image_sources.empty() && !ar.vision_encoder_) {
    err_http = 400;
    err_msg = "Image inputs require starting vxd serve with --mmproj <vision.gguf>";
    return false;
  }

  const bool muse_thinking_disabled =
      (!out.enable_thinking) || (out.reasoning_effort == "none" || out.reasoning_effort == "off");
  out.force_direct_user_prefill = out.has_json_schema && !out.active_tools;
  out.muse_direct_user_prefill =
      out.is_muse && (out.force_direct_user_prefill || (muse_thinking_disabled && !out.active_tools));

  out.raw_prompt_ids = encode_chat_messages(
      ar.tok_, ar.target_.spec().family, in.messages, out.enable_thinking, out.reasoning_effort,
      in.tools, out.tool_choice, out.force_direct_user_prefill, ar.target_.spec().arch_str);
  if (out.raw_prompt_ids.empty()) {
    err_http = 400;
    err_msg = "Encoded prompt is empty";
    return false;
  }

  if (!all_image_sources.empty()) {
    out.raw_img_buffers.reserve(all_image_sources.size());
    out.req_img_hashes.reserve(all_image_sources.size());
    try {
      for (const auto& src : all_image_sources) {
        auto bytes = vision::load_image_bytes_from_source(src, ar.cfg_.allow_local_images, ar.cfg_.allow_remote_images);
        out.req_img_hashes.push_back(fnv1a_hash_bytes(bytes));
        out.raw_img_buffers.push_back(std::move(bytes));
      }
    } catch (const std::exception& e) {
      err_http = 400;
      err_msg = std::string("Image load rejected: ") + e.what();
      return false;
    }
  }
  return true;
}

bool OpenAIServer::run_canonical_chat(ActiveRuntime& ar,
                                      const CanonicalChatInput& in,
                                      uintptr_t sock_handle,
                                      const std::string& req_id,
                                      int64_t created_ts,
                                      const CanonicalDeltaCallback& on_delta,
                                      CanonicalChatOutcome& out,
                                      int& err_http,
                                      std::string& err_msg,
                                      const CanonicalStartCallback& on_start) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  out = CanonicalChatOutcome{};
  out.id = req_id;
  out.model = ar.cfg_.model_id;
  out.created_unix = created_ts;
  err_http = 400;
  err_msg.clear();

  PreparedCanonicalPrompt prep;
  if (!prepare_canonical_prompt(ar, in, prep, err_http, err_msg)) {
    return false;
  }
  const bool is_muse = prep.is_muse;
  const bool has_json_schema = prep.has_json_schema;
  const bool active_tools = prep.active_tools;

  std::shared_ptr<spec::JsonSchemaGrammar> grammar;
  std::unordered_map<std::string, std::shared_ptr<spec::JsonSchemaGrammar>> tool_grammars;
  std::shared_ptr<const spec::VocabByteTrie> trie;
  auto need_trie = [&]() -> std::shared_ptr<const spec::VocabByteTrie> {
    if (!trie) trie = ar.get_or_build_vocab_trie();
    return trie;
  };
  if (has_json_schema) {
    std::vector<int32_t> rf_end_toks = ar.all_end_toks_;
    if (is_muse && active_tools && ar.thought_end_tok_id_ >= 0 &&
        std::find(rf_end_toks.begin(), rf_end_toks.end(), ar.thought_end_tok_id_) == rf_end_toks.end()) {
      rf_end_toks.push_back(ar.thought_end_tok_id_);
    }
    try {
      grammar = std::make_shared<spec::JsonSchemaGrammar>(in.response_schema_json, need_trie(), rf_end_toks);
    } catch (const std::exception& e) {
      err_http = 400;
      err_msg = std::string("Invalid JSON Schema: ") + e.what();
      return false;
    }
  }
  bool any_strict_tool = false;
  if (is_muse && active_tools) {
    std::vector<int32_t> tool_end_toks = ar.all_end_toks_;
    if (ar.thought_end_tok_id_ >= 0 &&
        std::find(tool_end_toks.begin(), tool_end_toks.end(), ar.thought_end_tok_id_) == tool_end_toks.end()) {
      tool_end_toks.push_back(ar.thought_end_tok_id_);
    }
    for (const auto& td : in.tools) {
      if (td.strict) any_strict_tool = true;
      if (!prep.tool_policy.is_tool_allowed(td.name) || td.parameters_json.empty()) continue;
      try {
        tool_grammars[td.name] =
            std::make_shared<spec::JsonSchemaGrammar>(td.parameters_json, need_trie(), tool_end_toks);
      } catch (const std::exception& e) {
        if (td.strict) {
          err_http = 400;
          err_msg = "Invalid strict tool '" + td.name + "' parameters JSON Schema: " + e.what();
          return false;
        }
      }
    }
  }

  spec::SpecConfig scfg;
  scfg.window_size = ar.cfg_.default_spec_window;
  scfg.temperature = in.temperature;
  scfg.top_p = in.top_p;
  scfg.top_k = in.top_k;
  scfg.min_p = in.min_p;
  scfg.repetition_penalty = in.repetition_penalty;
  scfg.presence_penalty = in.presence_penalty;
  scfg.frequency_penalty = in.frequency_penalty;
  scfg.seed = in.has_seed ? in.seed
                          : ((in.temperature > 0.0f)
                                 ? static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count())
                                 : 42ull);
  scfg.relax_r = (scfg.temperature <= 0.0f && !grammar && tool_grammars.empty()) ? ar.cfg_.default_relax_r : 0.0f;
  scfg.relax_r_prose =
      (scfg.temperature <= 0.0f && !grammar && tool_grammars.empty()) ? ar.cfg_.default_relax_r_prose : 0.0f;
  scfg.adaptive_relax = true;

  const int eff_max_tok =
      (in.max_tokens > 0) ? std::min(in.max_tokens, ar.cfg_.max_context)
                          : std::min(resolve_default_max_tokens(), ar.cfg_.max_context);

  auto breq = std::make_shared<BatchRequest>();
  breq->req_num = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
  breq->cmpl_id = req_id;
  breq->created_ts = created_ts;
  breq->is_chat = true;
  breq->stream = in.stream;
  breq->canonical_mode = true;
  breq->max_tokens = std::max(1, eff_max_tok);
  breq->scfg = std::move(scfg);
  breq->stop_seqs = in.stop_sequences;
  breq->raw_prompt_ids = std::move(prep.raw_prompt_ids);
  breq->raw_img_buffers = std::move(prep.raw_img_buffers);
  breq->req_img_hashes = std::move(prep.req_img_hashes);
  breq->tools = in.tools;
  breq->tool_policy = std::move(prep.tool_policy);
  breq->enable_thinking = prep.enable_thinking;
  breq->muse_direct_user_prefill = prep.muse_direct_user_prefill;
  breq->active_tools = active_tools;
  breq->grammar = std::move(grammar);
  breq->tool_grammars = std::move(tool_grammars);
  breq->any_strict_tool = any_strict_tool;

  total_requests_.fetch_add(1, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lk(ar.sched_mu_);
    if (ar.scheduler_stopped_ || ar.stop_requested_.load(std::memory_order_acquire) ||
        stop_requested_.load(std::memory_order_acquire)) {
      err_http = 503;
      err_msg = "Server shutting down or switching models";
      return false;
    }
    ar.pending_queue_.push_back(breq);
    ar.pending_req_count_.store(static_cast<int>(ar.pending_queue_.size() + ar.pending_embed_queue_.size()),
                                std::memory_order_release);
  }
  ar.sched_cv_.notify_one();

  while (true) {
    std::deque<BatchRequest::CanonicalEvent> events;
    bool done = false;
    {
      std::unique_lock<std::mutex> lk(breq->mu);
      while (breq->canonical_events.empty() && !breq->finished) {
        breq->cv.wait_for(lk, std::chrono::milliseconds(50),
                          [&]() { return !breq->canonical_events.empty() || breq->finished; });
        if (breq->canonical_events.empty() && !breq->finished && is_client_socket_disconnected(csock)) {
          breq->cancelled.store(true, std::memory_order_release);
          err_http = 499;
          err_msg = "Client disconnected";
          return false;
        }
      }
      events.swap(breq->canonical_events);
      done = breq->finished;
    }
    if (on_delta || on_start) {
      for (const auto& ev : events) {
        bool ok = true;
        if (ev.kind == BatchRequest::CanonicalEvent::Kind::Start) {
          if (on_start) ok = on_start(ev.prompt_tokens, ev.cached_prompt_tokens);
        } else if (on_delta) {
          if (ev.kind == BatchRequest::CanonicalEvent::Kind::Content) {
            ok = on_delta(ev.text, {}, nullptr);
          } else if (ev.kind == BatchRequest::CanonicalEvent::Kind::Reasoning) {
            ok = on_delta({}, ev.text, nullptr);
          } else if (ev.kind == BatchRequest::CanonicalEvent::Kind::Tool) {
            ok = on_delta({}, {}, &ev.tool);
          }
        }
        if (!ok) {
          breq->cancelled.store(true, std::memory_order_release);
          err_http = 499;
          err_msg = "Client disconnected";
          return false;
        }
      }
    }
    if (done) break;
  }

  if (breq->error_status != 0) {
    err_http = breq->error_status;
    err_msg = breq->error_msg;
    return false;
  }

  out.content = std::move(breq->canonical_content);
  out.reasoning = std::move(breq->canonical_reasoning);
  out.tool_calls = std::move(breq->canonical_tool_calls);
  out.ordered_items = std::move(breq->canonical_ordered_items);
  out.stop_reason = std::move(breq->canonical_stop_reason);
  out.matched_stop_seq = std::move(breq->canonical_matched_stop_seq);
  out.hit_max_tokens = breq->canonical_hit_max_tokens;
  out.prompt_tokens = breq->reported_prompt_tokens;
  out.cached_prompt_tokens = breq->final_res.reused_prefix_tokens;
  out.completion_tokens = breq->reported_completion_tokens;
  out.prefill_ms = breq->final_res.prefill_ms;
  out.gen_ms = breq->final_res.gen_ms;
  return true;
}

size_t OpenAIServer::ActiveRuntime::compute_slot_prefix_lcp(
    int slot_id,
    std::span<const int32_t> prompt_ids,
    std::span<const uint64_t> req_img_hashes,
    std::span<const engine::MultimodalEmbedSpan> mm_spans) const {
  if (prompt_ids.empty() || slot_id < 0 || static_cast<size_t>(slot_id) >= slot_caches_.size()) return 0;
  const auto& sc = slot_caches_[static_cast<size_t>(slot_id)];
  if (sc.tokens.empty()) return 0;

  size_t img_safe_limit = prompt_ids.size() - 1;
  if (!req_img_hashes.empty() || !sc.img_hashes.empty()) {
    size_t match_imgs = 0;
    while (match_imgs < req_img_hashes.size() && match_imgs < sc.img_hashes.size() &&
           req_img_hashes[match_imgs] == sc.img_hashes[match_imgs]) {
      ++match_imgs;
    }
    if (match_imgs < mm_spans.size()) {
      img_safe_limit =
          std::min(img_safe_limit, static_cast<size_t>(std::max(0, mm_spans[match_imgs].token_offset - 1)));
    } else if (match_imgs < sc.img_hashes.size()) {
      img_safe_limit = 0;
    }
  }
  const size_t max_lcp = std::min(sc.tokens.size(), img_safe_limit);
  size_t lcp = 0;
  while (lcp < max_lcp && sc.tokens[lcp] == prompt_ids[lcp]) {
    ++lcp;
  }
  // Never split strictly inside a multimodal embedding span.
  for (const auto& sp : mm_spans) {
    const size_t s_lo = static_cast<size_t>(std::max(0, sp.token_offset));
    const size_t s_hi = s_lo + static_cast<size_t>(std::max(0, sp.num_tokens));
    if (lcp > s_lo && lcp < s_hi) {
      lcp = s_lo;
    }
  }
  return lcp;
}

void OpenAIServer::ActiveRuntime::scheduler_loop() {
  const int num_slots = std::max(1, target_.max_slots());
  const int V = target_.spec().n_vocab;
  const int embd = target_.spec().n_embd;
  const int chunk_sz = std::max(64, cfg_.chunked_prefill_size);
  const bool is_muse = (target_.spec().family == model::Family::MuseGlimmer);
  const bool has_spec_path =
      (dflash_drafter_ != nullptr || companion_drafter_ != nullptr || cfg_.default_spec_window > 1);
  const int df_max_slots = dflash_drafter_ ? dflash_drafter_->max_slots() : 0;
  const int df_top_k = (dflash_drafter_ && dflash_drafter_->has_sparse_proposal())
                           ? dflash_drafter_->proposal_top_k()
                           : 0;
  const int total_pool_blocks = std::max(1, target_.kv_pool_stats().total_blocks);
  plan::ServingTopologyPlan topo_plan;
  topo_plan.tp_world = target_.tp_world();
  topo_plan.tp_p2p = target_.tp_p2p_active();
  topo_plan.tp_nvlink = target_.split_plan().tp_nvlink;
  topo_plan.max_slots = num_slots;
  topo_plan.dflash_slots = df_max_slots;
  topo_plan.batch_spec_m_cap = std::clamp(cfg_.batch_spec_m_cap, 1, engine::kMaxSpecWindow);
  topo_plan.use_batched_spec =
      cfg_.enable_batched_spec && (cfg_.default_spec_window > 1) && (num_slots >= 2) && (topo_plan.batch_spec_m_cap >= 4);

  std::vector<uint8_t> slot_in_use(static_cast<size_t>(num_slots), 0);
  std::vector<int> slot_df_valid_len(static_cast<size_t>(num_slots), 0);
  std::vector<ActiveBatchSlot> active;
  active.reserve(static_cast<size_t>(num_slots));
  std::shared_ptr<BatchRequest> active_solo_req;
  std::shared_ptr<BatchRequest> inflight_admit_req;  // P1-2: owns popped batch req across admission/StreamState init
  std::shared_ptr<EmbeddingRequest> active_embed;
  std::shared_ptr<EmbeddingRequest> inflight_embed_req;  // P1-2: owns popped embedding req across reserve()/init
  bool had_fatal_err = false;
  char fatal_msg_buf[256] = {};

  try {
    std::vector<engine::BatchDecodeItem> batch_items;
    batch_items.reserve(static_cast<size_t>(num_slots));
    std::vector<size_t> decode_indices;
    decode_indices.reserve(static_cast<size_t>(num_slots));
    std::vector<int32_t> batch_argmax(static_cast<size_t>(engine::kMaxSpecWindow), 0);
    std::vector<float> batch_logits_buf;
    std::vector<float> pf_logits_buf;
    std::vector<float> probs_scratch;
    std::vector<int32_t> df_batch_draft_out(static_cast<size_t>(engine::kMaxSpecWindow), 0);
    std::vector<int32_t> df_batch_cand_ids(static_cast<size_t>(engine::kMaxSpecWindow) * static_cast<size_t>(std::max(1, df_top_k)), 0);
    std::vector<float> df_batch_cand_probs(static_cast<size_t>(engine::kMaxSpecWindow) * static_cast<size_t>(std::max(1, df_top_k)), 0.0f);

    if (dflash_drafter_ && df_max_slots > 1) {
      arm_multislot_taps();
    }

    auto compute_active_reserved_blocks = [&]() -> int {
      int sum = 0;
      for (const auto& act : active) {
        if (act.finished) continue;
        const int cur_s = target_.seq_len_slot(act.slot_id);
        const int target_len = static_cast<int>(act.prompt_ids.size()) + act.max_tokens;
        sum += target_.kv_pool_additional_blocks_needed(act.slot_id, cur_s, std::max(0, target_len - cur_s));
      }
      return sum;
    };

    auto evict_idle_slots_for_blocks = [&](int needed_blocks, int protected_slot, int protected_slot2) -> bool {
      if (needed_blocks <= 0 || target_.kv_pool_available_blocks() >= needed_blocks) return true;
      while (target_.kv_pool_available_blocks() < needed_blocks) {
        int victim = -1;
        uint64_t victim_lru = std::numeric_limits<uint64_t>::max();
        for (int s = 0; s < num_slots; ++s) {
          if (s == protected_slot || s == protected_slot2 || slot_in_use[static_cast<size_t>(s)]) continue;
          if (target_.seq_len_slot(s) <= 0 && slot_caches_[static_cast<size_t>(s)].tokens.empty()) continue;
          const uint64_t lru = slot_caches_[static_cast<size_t>(s)].last_used_seq;
          if (victim < 0 || lru < victim_lru) {
            victim = s;
            victim_lru = lru;
          }
        }
        if (victim < 0) break;
        target_.reset_kv_slot(victim);
        if (dflash_drafter_ && victim < df_max_slots) {
          dflash_drafter_->reset_kv_slot(victim);
        }
        slot_caches_[static_cast<size_t>(victim)] = SlotKvCache{};
        slot_df_valid_len[static_cast<size_t>(victim)] = 0;
        if (victim == 0) slot0_drafters_synced_ = false;
      }
      return target_.kv_pool_available_blocks() >= needed_blocks;
    };

    auto refresh_telemetry_snapshot = [&](bool solo_running, uint64_t solo_req_id) {
      std::vector<SlotSnapshot> snap(static_cast<size_t>(num_slots));
      for (int s = 0; s < num_slots; ++s) {
        snap[static_cast<size_t>(s)].id = s;
        snap[static_cast<size_t>(s)].state = "idle";
        snap[static_cast<size_t>(s)].seq_len = target_.seq_len_slot(s);
      }
      if (solo_running && num_slots > 0) {
        snap[0].state = "solo";
        snap[0].req_id = solo_req_id;
      }
      for (const auto& as : active) {
        if (as.slot_id < 0 || as.slot_id >= num_slots) continue;
        auto& ss = snap[static_cast<size_t>(as.slot_id)];
        ss.state = as.prefilling ? "prefilling" : "decoding";
        ss.req_id = as.st->req->req_num;
        ss.seq_len = target_.seq_len_slot(as.slot_id);
        ss.n_decoded = static_cast<int>(as.res.tokens.size());
        ss.cached_tokens = as.res.reused_prefix_tokens;
      }
      const auto pool_st = target_.kv_pool_stats();
      std::lock_guard<std::mutex> lk(slots_snap_mu_);
      slots_snap_ = std::move(snap);
      kv_pool_snap_ = pool_st;
    };

    auto record_completed_stats = [&](int prompt_len, const spec::SpecResult& res, bool failed) {
      if (failed) {
        failed_requests_.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      completed_requests_.fetch_add(1, std::memory_order_relaxed);
      total_prompt_tokens_.fetch_add(static_cast<uint64_t>(std::max(0, prompt_len)), std::memory_order_relaxed);
      total_cached_prompt_tokens_.fetch_add(static_cast<uint64_t>(std::max(0, res.reused_prefix_tokens)),
                                            std::memory_order_relaxed);
      const int gen_n = std::max(0, static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0));
      total_generated_tokens_.fetch_add(static_cast<uint64_t>(gen_n), std::memory_order_relaxed);
    };

    auto update_active_grammar = [](ActiveBatchSlot& as,
                                    int32_t last_tok_id,
                                    bool had_last_tok,
                                    bool already_advanced_active = false) {
      bool is_tool_g = false;
      bool started_json = false;
      const spec::JsonSchemaGrammar* desired = as.st->resolve_active_grammar(is_tool_g, started_json);
      if (desired == as.active_grammar) {
        if (desired != nullptr && had_last_tok && !already_advanced_active) {
          as.g_state = desired->advance(as.g_state, last_tok_id);
        }
        return;
      }
      as.active_grammar = desired;
      if (desired != nullptr) {
        as.g_state = desired->start_state();
        if (is_tool_g && started_json && had_last_tok) {
          as.g_state = desired->advance(as.g_state, last_tok_id);
        }
      }
    };

  auto build_mm_spans_for_range = [&](const std::vector<engine::MultimodalEmbedSpan>& full_spans,
                                      int lo_pos,
                                      int hi_pos) -> std::vector<engine::MultimodalEmbedSpan> {
    std::vector<engine::MultimodalEmbedSpan> out;
    if (full_spans.empty() || hi_pos <= lo_pos) return out;
    for (const auto& sp : full_spans) {
      if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
      const int lo = std::max(lo_pos, sp.token_offset);
      const int hi = std::min(hi_pos, sp.token_offset + sp.num_tokens);
      if (lo < hi) {
        out.push_back(engine::MultimodalEmbedSpan{
            lo - lo_pos,
            hi - lo,
            sp.embeds_f32 + static_cast<size_t>(lo - sp.token_offset) * static_cast<size_t>(embd),
        });
      }
    }
    return out;
  };

  auto find_cached_image_result = [&](uint64_t hash) -> const vision::VisionEncodeResult* {
    for (const auto& sc : slot_caches_) {
      for (size_t i = 0; i < sc.img_hashes.size() && i < sc.img_results.size(); ++i) {
        if (sc.img_hashes[i] == hash) return &sc.img_results[i];
      }
    }
    for (const auto& as : active) {
      for (size_t i = 0; i < as.img_hashes.size() && i < as.img_results.size(); ++i) {
        if (as.img_hashes[i] == hash) return &as.img_results[i];
      }
    }
    return nullptr;
  };

  auto compute_token_lcp = [](std::span<const int32_t> a,
                              std::span<const uint64_t> a_imgs,
                              std::span<const int32_t> prompt_ids,
                              std::span<const uint64_t> req_imgs,
                              std::span<const engine::MultimodalEmbedSpan> mm_spans) -> size_t {
    if (a.empty() || prompt_ids.size() <= 1) return 0;
    size_t img_safe = prompt_ids.size() - 1;
    if (!req_imgs.empty() || !a_imgs.empty()) {
      size_t m = 0;
      while (m < req_imgs.size() && m < a_imgs.size() && req_imgs[m] == a_imgs[m]) ++m;
      if (m < mm_spans.size()) {
        img_safe = std::min(img_safe, static_cast<size_t>(std::max(0, mm_spans[m].token_offset - 1)));
      } else if (m < a_imgs.size()) {
        img_safe = 0;
      }
    }
    const size_t lim = std::min(a.size(), img_safe);
    size_t lcp = 0;
    while (lcp < lim && a[lcp] == prompt_ids[lcp]) ++lcp;
    for (const auto& sp : mm_spans) {
      const size_t s_lo = static_cast<size_t>(std::max(0, sp.token_offset));
      const size_t s_hi = s_lo + static_cast<size_t>(std::max(0, sp.num_tokens));
      if (lcp > s_lo && lcp < s_hi) lcp = s_lo;
    }
    return lcp;
  };

  auto prepare_request_prompt = [&](const std::shared_ptr<BatchRequest>& req,
                                    RequestStreamState& st,
                                    std::vector<int32_t>& prompt_ids_out,
                                    std::vector<vision::VisionEncodeResult>& img_results_out,
                                    std::vector<engine::MultimodalEmbedSpan>& mm_spans_out,
                                    int& max_tokens_out) -> bool {
    prompt_ids_out.clear();
    img_results_out.clear();
    mm_spans_out.clear();

    if (!req->raw_img_buffers.empty()) {
      if (!vision_encoder_) {
        failed_requests_.fetch_add(1, std::memory_order_relaxed);
        st.fail(400, "Bad Request", "Image inputs require starting vxd serve with --mmproj <vision.gguf>");
        return false;
      }
      img_results_out.reserve(req->raw_img_buffers.size());
      try {
        if (req->cached_img_results.size() == req->raw_img_buffers.size()) {
          img_results_out = std::move(req->cached_img_results);
        } else {
          for (size_t i = 0; i < req->raw_img_buffers.size(); ++i) {
            if (const auto* cached = find_cached_image_result(req->req_img_hashes[i])) {
              img_results_out.push_back(*cached);
            } else {
              const auto rgb = vision::decode_image_bytes(req->raw_img_buffers[i]);
              img_results_out.push_back(vision_encoder_->encode_rgb(rgb));
            }
          }
        }
        expand_vision_placeholders(
            req->raw_prompt_ids, img_results_out, vision_encoder_->spec(), prompt_ids_out, mm_spans_out);
      } catch (const std::exception& e) {
        failed_requests_.fetch_add(1, std::memory_order_relaxed);
        st.fail(400, "Bad Request", std::string("Vision encoding failed: ") + e.what());
        return false;
      }
    } else {
      prompt_ids_out = req->raw_prompt_ids;
    }

    const int prompt_len = static_cast<int>(prompt_ids_out.size());
    const int pool_token_cap = total_pool_blocks * engine::kKvPageSize;
    const int avail_gen_ctx = cfg_.max_context - prompt_len - 16;
    const int avail_gen_pool = pool_token_cap - prompt_len - engine::kKvPageSize;
    const int avail_gen = std::min(avail_gen_ctx, avail_gen_pool);
    if (avail_gen < 1) {
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      if (avail_gen_ctx < 1) {
        st.fail(400, "Bad Request",
                "Prompt length (" + std::to_string(prompt_len) + " tokens) exceeds server --ctx " +
                    std::to_string(cfg_.max_context));
      } else {
        st.fail(400, "Bad Request",
                "Prompt length (" + std::to_string(prompt_len) + " tokens) exceeds server KV pool capacity (" +
                    std::to_string(pool_token_cap) + " tokens)");
      }
      return false;
    }
    max_tokens_out = std::min(req->max_tokens, avail_gen);
    return true;
  };

  auto save_slot_kv_cache = [&](int slot_id,
                                uint64_t req_num,
                                const std::vector<int32_t>& prompt_ids,
                                const std::vector<int32_t>& gen_tokens,
                                int committed_kv_len,
                                std::vector<uint64_t>&& img_hashes,
                                std::vector<vision::VisionEncodeResult>&& img_results) {
    auto& sc = slot_caches_[static_cast<size_t>(slot_id)];
    sc.tokens.clear();
    sc.img_hashes.clear();
    sc.img_results.clear();
    sc.last_used_seq = req_num;
    if (committed_kv_len <= 0) return;
    sc.tokens.reserve(prompt_ids.size() + gen_tokens.size());
    sc.tokens.assign(prompt_ids.begin(), prompt_ids.end());
    sc.tokens.insert(sc.tokens.end(), gen_tokens.begin(), gen_tokens.end());
    if (static_cast<size_t>(committed_kv_len) <= sc.tokens.size()) {
      sc.tokens.resize(static_cast<size_t>(committed_kv_len));
      sc.img_hashes = std::move(img_hashes);
      sc.img_results = std::move(img_results);
    } else {
      sc.tokens.clear();
    }
  };

  auto extract_sampling_params = [](const spec::SpecConfig& scfg) -> spec::SamplingParams {
    spec::SamplingParams sp;
    sp.temperature = scfg.temperature;
    sp.top_p = scfg.top_p;
    sp.top_k = scfg.top_k;
    sp.min_p = scfg.min_p;
    sp.repetition_penalty = scfg.repetition_penalty;
    sp.presence_penalty = scfg.presence_penalty;
    sp.frequency_penalty = scfg.frequency_penalty;
    sp.logit_bias = scfg.logit_bias;
    return sp;
  };

  // Processes at most ONE embedding input per scheduler tick so multi-input `/v1/embeddings`
  // requests interleave smoothly with active SSE decode streams instead of stalling them.
  auto step_pending_embeddings = [&]() {
    while (!active_embed) {
      {
        std::lock_guard<std::mutex> lk(sched_mu_);
        if (pending_embed_queue_.empty()) return;
        inflight_embed_req = std::move(pending_embed_queue_.front());
        pending_embed_queue_.pop_front();
        pending_req_count_.store(static_cast<int>(pending_queue_.size() + pending_embed_queue_.size()),
                                 std::memory_order_release);
      }
      if (!inflight_embed_req || inflight_embed_req->cancelled.load(std::memory_order_acquire)) {
        if (inflight_embed_req) {
          {
            std::lock_guard<std::mutex> elk(inflight_embed_req->mu);
            inflight_embed_req->finished = true;
          }
          inflight_embed_req->cv.notify_all();
          inflight_embed_req.reset();
        }
        continue;
      }
      inflight_embed_req->embeddings_out.reserve(inflight_embed_req->inputs.size());
      active_embed = std::move(inflight_embed_req);
    }

    if (active_embed->cancelled.load(std::memory_order_acquire) ||
        active_embed->next_input_idx >= active_embed->inputs.size()) {
      const bool cancelled = active_embed->cancelled.load(std::memory_order_acquire);
      if (!cancelled) {
        completed_requests_.fetch_add(1, std::memory_order_relaxed);
        total_prompt_tokens_.fetch_add(active_embed->processed_tokens, std::memory_order_relaxed);
      }
      {
        std::lock_guard<std::mutex> elk(active_embed->mu);
        active_embed->finished = true;
      }
      active_embed->cv.notify_all();
      active_embed.reset();
      return;
    }

    int free_slot = -1;
    for (int s = num_slots - 1; s >= 0; --s) {
      if (!slot_in_use[static_cast<size_t>(s)]) {
        free_slot = s;
        break;
      }
    }
    if (free_slot < 0) return;

    const auto& toks = active_embed->inputs[active_embed->next_input_idx];
    const int emb_blocks = (static_cast<int>(toks.size()) + engine::kKvPageSize - 1) / engine::kKvPageSize;
    if (emb_blocks > total_pool_blocks) {
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      char msg_buf[192];
      std::snprintf(msg_buf, sizeof(msg_buf),
                    "Embedding input requires %d KV pages, exceeding server KV pool capacity (%d)",
                    emb_blocks, total_pool_blocks);
      complete_embedding_request_fatal_noexcept(*active_embed, 400, "Bad Request", msg_buf);
      active_embed.reset();
      return;
    }

    if (!evict_idle_slots_for_blocks(emb_blocks, -1, -1)) {
      if (!active.empty()) return;  // Wait for active decode slots to free KV pages.
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      char msg_buf[192];
      std::snprintf(msg_buf, sizeof(msg_buf),
                    "Embedding extraction failed: insufficient KV pool pages (%d available, %d needed)",
                    target_.kv_pool_available_blocks(), emb_blocks);
      complete_embedding_request_fatal_noexcept(*active_embed, 500, "Internal Server Error", msg_buf);
      active_embed.reset();
      return;
    }

    slot_in_use[static_cast<size_t>(free_slot)] = 1;
    slot_caches_[static_cast<size_t>(free_slot)] = SlotKvCache{};
    slot_df_valid_len[static_cast<size_t>(free_slot)] = 0;
    if (free_slot == 0) slot0_drafters_synced_ = false;

    try {
      if (const cudaError_t dev_err = cudaSetDevice(target_.device_id()); dev_err != cudaSuccess) {
        (void)cudaGetLastError();
        vx::fail("CUDA device selection failed (device={}): {}", target_.device_id(), cudaGetErrorString(dev_err));
      }
      active_embed->embeddings_out.push_back(
          target_.extract_embeddings(toks, active_embed->mean_pool, active_embed->l2_normalize, free_slot));
      active_embed->processed_tokens += static_cast<uint64_t>(toks.size());
      active_embed->next_input_idx += 1;
      target_.reset_kv_slot(free_slot);
      slot_in_use[static_cast<size_t>(free_slot)] = 0;

      if (active_embed->next_input_idx >= active_embed->inputs.size() ||
          active_embed->cancelled.load(std::memory_order_acquire)) {
        const bool cancelled = active_embed->cancelled.load(std::memory_order_acquire);
        if (!cancelled) {
          completed_requests_.fetch_add(1, std::memory_order_relaxed);
          total_prompt_tokens_.fetch_add(active_embed->processed_tokens, std::memory_order_relaxed);
        }
        {
          std::lock_guard<std::mutex> elk(active_embed->mu);
          active_embed->finished = true;
        }
        active_embed->cv.notify_all();
        active_embed.reset();
      }
    } catch (const std::exception& e) {
      try {
        target_.reset_kv_slot(free_slot);
      } catch (...) {
      }
      slot_in_use[static_cast<size_t>(free_slot)] = 0;
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      char msg_buf[256];
      std::snprintf(msg_buf, sizeof(msg_buf), "Embedding extraction failed: %.210s", e.what());
      complete_embedding_request_fatal_noexcept(*active_embed, 500, "Internal Server Error", msg_buf);
      active_embed.reset();
    }
  };

  auto step_prefill_chunk = [&](ActiveBatchSlot& as) {
    const int prompt_len = static_cast<int>(as.prompt_ids.size());
    const int rem = prompt_len - as.prefill_cursor;
    if (rem <= 0) {
      as.prefilling = false;
      return;
    }
    const int take = std::min(chunk_sz, rem);
    const bool is_last = (as.prefill_cursor + take >= prompt_len);

    int32_t first_tok = 0;
    TokenLogprobEntry first_lp;
    bool has_first_lp = false;
    try {
      if (const cudaError_t dev_err = cudaSetDevice(target_.device_id()); dev_err != cudaSuccess) {
        (void)cudaGetLastError();
        vx::fail("CUDA device selection failed (device={}): {}", target_.device_id(), cudaGetErrorString(dev_err));
      }
      if (is_last && as.need_logits && static_cast<int>(pf_logits_buf.size()) < V) {
        pf_logits_buf.resize(static_cast<size_t>(V));
      }
      const auto pf_span = std::span<const int32_t>(as.prompt_ids)
                               .subspan(static_cast<size_t>(as.prefill_cursor), static_cast<size_t>(take));
      const auto chunk_mm = build_mm_spans_for_range(as.full_mm_spans, as.prefill_cursor, as.prefill_cursor + take);
      const int cur_seq = target_.seq_len_slot(as.slot_id);
      const int chunk_need = target_.kv_pool_additional_blocks_needed(as.slot_id, cur_seq, take);
      if (!evict_idle_slots_for_blocks(chunk_need, -1, -1)) {
        bool other_decoding = false;
        for (const auto& o : active) {
          if (o.slot_id != as.slot_id && !o.finished && !o.prefilling) {
            other_decoding = true;
            break;
          }
        }
        if (other_decoding) {
          return;  // Defer prefill chunk until active decode finishes and frees KV pages.
        }
        vx::fail("insufficient KV pool pages for prefill chunk ({} available, {} needed)",
                 target_.kv_pool_available_blocks(), chunk_need);
      }
      if (as.dflash_synced && dflash_drafter_ && as.slot_id < df_max_slots) {
        arm_multislot_taps();
      }
      first_tok = target_.prefill_slot_chunk(
          as.slot_id,
          pf_span,
          /*compute_last_logits=*/is_last,
          (is_last && as.need_logits) ? pf_logits_buf.data() : nullptr,
          chunk_mm,
          as.block_mm_tags);
      as.prefill_cursor += take;
      if (as.dflash_synced && dflash_drafter_ && as.slot_id < df_max_slots) {
        as.df_valid_len = dflash_drafter_->committed_len_slot(as.slot_id);
        as.dflash_synced = (as.df_valid_len == target_.seq_len_slot(as.slot_id));
      }

      if (!is_last) return;

      if (as.need_logits) {
        const std::span<const int32_t> hist_span =
            !as.history_tokens.empty() ? std::span<const int32_t>(as.history_tokens)
                                       : std::span<const int32_t>(as.prompt_ids);
        first_tok = spec::sample_token_from_logits(
            pf_logits_buf.data(), V, as.sampling, hist_span, {},
            as.active_grammar, as.active_grammar ? &as.g_state : nullptr, as.rng, probs_scratch);
        if (as.st->req->want_logprobs) {
          first_lp = compute_token_logprob_entry(
              pf_logits_buf.data(), V, first_tok, as.sampling.temperature, as.st->req->top_logprobs, tok_);
          has_first_lp = true;
        }
      }
    } catch (const std::exception& e) {
      target_.reset_kv_slot(as.slot_id);
      if (dflash_drafter_ && as.slot_id < df_max_slots) {
        dflash_drafter_->reset_kv_slot(as.slot_id);
        slot_df_valid_len[static_cast<size_t>(as.slot_id)] = 0;
      }
      slot_in_use[static_cast<size_t>(as.slot_id)] = 0;
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      as.st->fail(500, "Internal Server Error", std::string("Inference prefill failed: ") + e.what());
      as.finished = true;
      return;
    }

    const auto tp1 = std::chrono::steady_clock::now();
    as.prefilling = false;
    as.res.prefilled_tokens = prompt_len - as.res.reused_prefix_tokens;
    as.res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - as.prefill_start).count();
    as.res.rounds = 1;
    as.res.total_accepted = 1;
    as.res.tokens.push_back(first_tok);
    as.suffix_drafter.append(first_tok);
    if (!as.history_tokens.empty()) as.history_tokens.push_back(first_tok);
    as.gen_start = tp1;
    if (as.dflash_synced && dflash_drafter_ && as.slot_id < df_max_slots) {
      as.df_valid_len = dflash_drafter_->committed_len_slot(as.slot_id);
      as.dflash_synced = (as.df_valid_len == target_.seq_len_slot(as.slot_id));
    }

    as.st->notify_canonical_start(prompt_len, as.res.reused_prefix_tokens);
    bool done_now = false;
    if (!as.st->emit_echo_if_needed()) {
      as.res.stopped_by_callback = true;
      done_now = true;
    } else if (is_stop_tok(first_tok)) {
      as.res.hit_stop_token = true;
      done_now = true;
    } else if (!as.st->on_token(first_tok, has_first_lp ? &first_lp : nullptr)) {
      as.res.stopped_by_callback = true;
      done_now = true;
    } else if (static_cast<int>(as.res.tokens.size()) >= as.max_tokens) {
      done_now = true;
    }

    if (done_now) {
      as.res.committed_kv_len = target_.seq_len_slot(as.slot_id);
      save_slot_kv_cache(as.slot_id, as.st->req->req_num, as.prompt_ids, as.res.tokens,
                         as.res.committed_kv_len, std::move(as.img_hashes), std::move(as.img_results));
      slot_df_valid_len[static_cast<size_t>(as.slot_id)] =
          (dflash_drafter_ && as.slot_id < df_max_slots)
              ? std::clamp(as.df_valid_len, 0,
                           std::min(as.res.committed_kv_len, dflash_drafter_->committed_len_slot(as.slot_id)))
              : 0;
      if (as.slot_id == 0) {
        slot0_drafters_synced_ =
            (dflash_drafter_ != nullptr && slot_df_valid_len[0] == as.res.committed_kv_len);
      }
      record_completed_stats(prompt_len, as.res, /*failed=*/false);
      as.st->finalize(as.res, prompt_len, /*batched_mode=*/true, as.slot_id);
      slot_in_use[static_cast<size_t>(as.slot_id)] = 0;
      as.finished = true;
      return;
    }

    update_active_grammar(as, first_tok, /*had_last_tok=*/true);
    as.next_token = first_tok;
  };

  auto admit_to_free_slot = [&](std::shared_ptr<BatchRequest> req) -> bool {
    if (!req) return true;
    auto st = std::make_unique<RequestStreamState>(
        req, tok_, cfg_, is_muse, muse_start_tok_id_, content_start_tok_id_, thought_end_tok_id_, muse_eot_tok_id_);

    if (st->is_cancelled()) {
      st->finish_cancelled();
      return true;
    }

    if (const cudaError_t dev_err = cudaSetDevice(target_.device_id()); dev_err != cudaSuccess) {
      (void)cudaGetLastError();
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      st->fail(500, "Internal Server Error",
               std::string("CUDA device selection failed (device=") + std::to_string(target_.device_id()) +
                   "): " + cudaGetErrorString(dev_err));
      return true;
    }

    std::vector<int32_t> prompt_ids;
    std::vector<vision::VisionEncodeResult> img_results;
    std::vector<engine::MultimodalEmbedSpan> mm_spans;
    int max_tokens = 0;
    if (!prepare_request_prompt(req, *st, prompt_ids, img_results, mm_spans, max_tokens)) {
      return true;
    }

    std::vector<std::pair<int, int>> span_ranges;
    span_ranges.reserve(mm_spans.size());
    for (const auto& sp : mm_spans) span_ranges.emplace_back(sp.token_offset, sp.num_tokens);
    std::vector<uint64_t> block_mm_tags =
        engine::PagedKvPool::build_block_mm_tags(prompt_ids.size(), req->req_img_hashes, span_ranges);

    // 1) Choose free KV slot with longest same-slot LCP (tie-broken by LRU).
    int best_slot = -1;
    size_t best_lcp = 0;
    uint64_t best_lru = std::numeric_limits<uint64_t>::max();
    for (int s = 0; s < num_slots; ++s) {
      if (slot_in_use[static_cast<size_t>(s)]) continue;
      size_t lcp = compute_slot_prefix_lcp(s, prompt_ids, req->req_img_hashes, mm_spans);
      if (lcp > 0 && !target_.can_reuse_kv_prefix_slot(s, static_cast<int>(lcp))) {
        lcp = 0;
      }
      const uint64_t lru = slot_caches_[static_cast<size_t>(s)].last_used_seq;
      if (best_slot < 0 || lcp > best_lcp || (lcp == best_lcp && lru < best_lru)) {
        best_slot = s;
        best_lcp = lcp;
        best_lru = lru;
      }
    }
    if (best_slot < 0) {
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      st->fail(500, "Internal Server Error", "Scheduler internal error: no free KV slot available");
      return true;
    }

    // 2) Also check ALL active & idle slots as potential SWA donors for Zero-Copy Paged Prefix-Block Sharing,
    //    tracking both longest general donor and longest DFlash-KV-synced donor so we never lose DFlash-2 sync!
    const spec::SamplingParams req_sp = extract_sampling_params(req->scfg);
    const bool req_wants_dflash =
        (dflash_drafter_ != nullptr && best_slot < df_max_slots && !req->want_logprobs &&
         req->tool_grammars.empty() && !req_sp.has_penalties_or_bias());
    int swa_donor_slot = -1;
    size_t swa_donor_lcp = 0;
    int df_donor_slot = -1;
    size_t df_donor_lcp = 0;
    auto consider_donor = [&](int s, size_t cand, int committed, int donor_df_len) {
      const size_t usable = std::min(cand, static_cast<size_t>(std::max(0, committed)));
      if (usable == 0 || !target_.can_reuse_kv_prefix_slot(s, static_cast<int>(usable))) return;
      if (usable > swa_donor_lcp) {
        swa_donor_lcp = usable;
        swa_donor_slot = s;
      }
      if (dflash_drafter_ && s >= 0 && s < df_max_slots && donor_df_len > 0) {
        const int df_comm = dflash_drafter_->committed_len_slot(s);
        const size_t usable_df = std::min(usable, static_cast<size_t>(std::max(0, std::min(donor_df_len, df_comm))));
        if (usable_df > df_donor_lcp) {
          df_donor_lcp = usable_df;
          df_donor_slot = s;
        }
      }
    };
    for (int s = 0; s < num_slots; ++s) {
      if (s == best_slot || slot_in_use[static_cast<size_t>(s)]) continue;
      consider_donor(s, compute_slot_prefix_lcp(s, prompt_ids, req->req_img_hashes, mm_spans),
                     target_.seq_len_slot(s), slot_df_valid_len[static_cast<size_t>(s)]);
    }
    for (const auto& as : active) {
      if (as.slot_id == best_slot) continue;
      consider_donor(as.slot_id,
                     compute_token_lcp(as.prompt_ids, as.img_hashes, prompt_ids, req->req_img_hashes, mm_spans),
                     target_.seq_len_slot(as.slot_id), as.df_valid_len);
    }

    int prev_best_df_len = slot_df_valid_len[static_cast<size_t>(best_slot)];
    int chosen_donor_slot = swa_donor_slot;
    size_t chosen_donor_lcp = swa_donor_lcp;
    bool own_df_ok =
        (dflash_drafter_ && best_slot < df_max_slots && best_lcp > 0 &&
         prev_best_df_len >= static_cast<int>(best_lcp) &&
         dflash_drafter_->committed_len_slot(best_slot) >= static_cast<int>(best_lcp));
    if (req_wants_dflash && df_donor_slot >= 0 && df_donor_lcp >= static_cast<size_t>(engine::kKvPageSize)) {
      if (!own_df_ok || df_donor_lcp >= swa_donor_lcp ||
          df_donor_lcp >= best_lcp + static_cast<size_t>(engine::kKvPageSize)) {
        chosen_donor_slot = df_donor_slot;
        chosen_donor_lcp = df_donor_lcp;
      }
    }
    bool prefer_cross_slot_share =
        (best_lcp < static_cast<size_t>(engine::kKvPageSize)) ||
        (chosen_donor_lcp >= best_lcp + static_cast<size_t>(engine::kKvPageSize)) ||
        (req_wants_dflash && !own_df_ok && df_donor_slot >= 0 &&
         df_donor_lcp >= static_cast<size_t>(engine::kKvPageSize));

    // 3) Reserve exact remaining KV pages for ALL active requests + this candidate's full lifetime (prompt + max_tokens)!
    const int active_reserved = compute_active_reserved_blocks();
    const int est_reused_toks =
        (prefer_cross_slot_share && chosen_donor_slot >= 0 && chosen_donor_lcp >= static_cast<size_t>(engine::kKvPageSize))
            ? static_cast<int>((chosen_donor_lcp / static_cast<size_t>(engine::kKvPageSize)) *
                               static_cast<size_t>(engine::kKvPageSize))
            : static_cast<int>(best_lcp);
    const int cand_reused_need = compute_remaining_kv_blocks_needed(
        est_reused_toks, static_cast<int>(prompt_ids.size()), max_tokens, engine::kKvPageSize);
    const int cand_full_need = compute_remaining_kv_blocks_needed(
        0, static_cast<int>(prompt_ids.size()), max_tokens, engine::kKvPageSize);
    const int total_needed = active_reserved + cand_reused_need;
    const int prot1 = (!prefer_cross_slot_share && best_lcp > 0) ? best_slot : -1;
    const int prot2 = (prefer_cross_slot_share && chosen_donor_slot >= 0) ? chosen_donor_slot : -1;

    if (!evict_idle_slots_for_blocks(total_needed, prot1, prot2)) {
      if (prot1 == best_slot && target_.seq_len_slot(best_slot) > static_cast<int>(best_lcp)) {
        // Free dead tail blocks on best_slot while preserving its matching prefix!
        target_.truncate_kv_slot(best_slot, static_cast<int>(best_lcp));
        if (own_df_ok && dflash_drafter_ && best_slot < df_max_slots) {
          dflash_drafter_->truncate_kv_slot(best_slot, static_cast<int>(best_lcp));
          slot_df_valid_len[static_cast<size_t>(best_slot)] = static_cast<int>(best_lcp);
          prev_best_df_len = static_cast<int>(best_lcp);
        }
        auto& sc_best = slot_caches_[static_cast<size_t>(best_slot)];
        if (sc_best.tokens.size() > best_lcp) sc_best.tokens.resize(best_lcp);
      }
      if (!can_admit_with_kv_reservation(target_.kv_pool_available_blocks(), active_reserved, cand_reused_need)) {
        if (!active.empty()) {
          // Back-pressure: leave queued until active slots finish and release physical KV pages!
          req->cached_img_results = std::move(img_results);
          return false;
        }
        // No active slots: evict ALL remaining idle slots so this request's full prompt + decode always fits!
        (void)evict_idle_slots_for_blocks(cand_full_need, -1, -1);
        best_lcp = 0;
        chosen_donor_slot = -1;
        chosen_donor_lcp = 0;
        prev_best_df_len = 0;
        own_df_ok = false;
        prefer_cross_slot_share = false;
      }
    }
    if (best_lcp > 0 && target_.seq_len_slot(best_slot) < static_cast<int>(best_lcp)) {
      best_lcp = 0;
      prev_best_df_len = 0;
      own_df_ok = false;
    }
    if (chosen_donor_slot >= 0 && !slot_in_use[static_cast<size_t>(chosen_donor_slot)] &&
        target_.seq_len_slot(chosen_donor_slot) < static_cast<int>(chosen_donor_lcp)) {
      chosen_donor_slot = -1;
      chosen_donor_lcp = 0;
    }

    slot_in_use[static_cast<size_t>(best_slot)] = 1;
    slot_caches_[static_cast<size_t>(best_slot)] = SlotKvCache{};
    slot_df_valid_len[static_cast<size_t>(best_slot)] = 0;
    if (best_slot == 0) {
      slot0_drafters_synced_ = false;
    }

    size_t attached_lcp = 0;
    bool used_cross_slot_share = false;
    bool slot_has_df_sync = false;
    int init_df_len = 0;
    try {
      if (!prefer_cross_slot_share && best_lcp > 0) {
        target_.truncate_kv_slot(best_slot, static_cast<int>(best_lcp));
        attached_lcp = best_lcp;
      } else {
        const int shared = target_.try_attach_shared_prefix_slot(
            best_slot, prompt_ids, block_mm_tags, chosen_donor_slot, static_cast<int>(chosen_donor_lcp));
        if (shared > 0) {
          attached_lcp = static_cast<size_t>(shared);
          used_cross_slot_share = true;
        } else if (best_lcp > 0) {
          target_.truncate_kv_slot(best_slot, static_cast<int>(best_lcp));
          attached_lcp = best_lcp;
        } else {
          target_.reset_kv_slot(best_slot);
          attached_lcp = 0;
        }
      }

      // Synchronize Multi-Slot DFlash-2 KV cache with attached target KV prefix (O(1) truncate or <0.1 ms D2D copy!).
      if (dflash_drafter_ && best_slot < df_max_slots) {
        if (attached_lcp == 0) {
          dflash_drafter_->reset_kv_slot(best_slot);
          slot_has_df_sync = true;
          init_df_len = 0;
        } else if (!used_cross_slot_share && prev_best_df_len >= static_cast<int>(attached_lcp) &&
                   dflash_drafter_->committed_len_slot(best_slot) >= static_cast<int>(attached_lcp)) {
          dflash_drafter_->truncate_kv_slot(best_slot, static_cast<int>(attached_lcp));
          slot_has_df_sync = true;
          init_df_len = static_cast<int>(attached_lcp);
        } else if (used_cross_slot_share && chosen_donor_slot >= 0 && chosen_donor_slot < df_max_slots) {
          int donor_df_len = slot_df_valid_len[static_cast<size_t>(chosen_donor_slot)];
          if (donor_df_len == 0) {
            for (const auto& act : active) {
              if (act.slot_id == chosen_donor_slot) {
                donor_df_len = act.df_valid_len;
                break;
              }
            }
          }
          if (donor_df_len >= static_cast<int>(attached_lcp) &&
              dflash_drafter_->committed_len_slot(chosen_donor_slot) >= static_cast<int>(attached_lcp)) {
            dflash_drafter_->copy_kv_prefix_slot(best_slot, chosen_donor_slot, static_cast<int>(attached_lcp));
            slot_has_df_sync = true;
            init_df_len = static_cast<int>(attached_lcp);
          } else {
            dflash_drafter_->reset_kv_slot(best_slot);
          }
        } else {
          dflash_drafter_->reset_kv_slot(best_slot);
        }

        // Never sacrifice 4-8x DFlash-2 decode acceleration to save a small (<1024 tok) unsynced prefill prefix!
        if (!slot_has_df_sync && req_wants_dflash && attached_lcp > 0 && attached_lcp <= 1024u && max_tokens >= 16) {
          target_.reset_kv_slot(best_slot);
          dflash_drafter_->reset_kv_slot(best_slot);
          attached_lcp = 0;
          slot_has_df_sync = true;
          init_df_len = 0;
        }
      }
    } catch (const std::exception& e) {
      target_.reset_kv_slot(best_slot);
      if (dflash_drafter_ && best_slot < df_max_slots) {
        dflash_drafter_->reset_kv_slot(best_slot);
      }
      slot_in_use[static_cast<size_t>(best_slot)] = 0;
      failed_requests_.fetch_add(1, std::memory_order_relaxed);
      st->fail(500, "Internal Server Error", std::string("KV prefix attach failed: ") + e.what());
      return true;
    }

    // Phase-2 exact post-attach verification: query actual PagedKvPool write requirement (exact CoW + new pages)!
    const int post_rem_toks =
        std::max(0, static_cast<int>(prompt_ids.size()) + max_tokens - static_cast<int>(attached_lcp));
    const int actual_cand_need =
        target_.kv_pool_additional_blocks_needed(best_slot, static_cast<int>(attached_lcp), post_rem_toks);
    if (!evict_idle_slots_for_blocks(active_reserved + actual_cand_need, best_slot, -1)) {
      if (!active.empty()) {
        target_.reset_kv_slot(best_slot);
        if (dflash_drafter_ && best_slot < df_max_slots) {
          dflash_drafter_->reset_kv_slot(best_slot);
        }
        slot_in_use[static_cast<size_t>(best_slot)] = 0;
        req->cached_img_results = std::move(img_results);
        return false;
      }
    }

    ActiveBatchSlot aslot;
    aslot.slot_id = best_slot;
    aslot.st = std::move(st);
    aslot.prompt_ids = std::move(prompt_ids);
    aslot.suffix_drafter.reset(aslot.prompt_ids);
    aslot.dflash_synced = slot_has_df_sync;
    aslot.df_valid_len = init_df_len;
    aslot.img_hashes = req->req_img_hashes;
    aslot.img_results = std::move(img_results);
    aslot.full_mm_spans = std::move(mm_spans);
    aslot.block_mm_tags = std::move(block_mm_tags);
    aslot.max_tokens = max_tokens;
    aslot.sampling = extract_sampling_params(req->scfg);
    aslot.need_logits = (aslot.sampling.temperature > 0.0f) || (req->grammar != nullptr) ||
                        !req->tool_grammars.empty() || req->want_logprobs ||
                        aslot.sampling.has_penalties_or_bias();
    aslot.rng.seed(req->scfg.seed);
    update_active_grammar(aslot, 0, /*had_last_tok=*/false);
    if (aslot.sampling.repetition_penalty != 1.0f && aslot.sampling.repetition_penalty > 0.0f) {
      aslot.history_tokens.reserve(aslot.prompt_ids.size() + static_cast<size_t>(std::min(max_tokens, 2048)));
      aslot.history_tokens = aslot.prompt_ids;
    }

    aslot.prefilling = true;
    aslot.prefill_cursor = static_cast<int>(attached_lcp);
    aslot.res.reused_prefix_tokens = static_cast<int>(attached_lcp);
    aslot.prefill_start = std::chrono::steady_clock::now();

    const int remaining = static_cast<int>(aslot.prompt_ids.size()) - aslot.prefill_cursor;
    if (remaining <= chunk_sz) {
      // Short prompt (<= 1 prefill chunk): complete prefill right away!
      step_prefill_chunk(aslot);
      if (!aslot.finished) {
        active.push_back(std::move(aslot));
      }
    } else {
      // Long prompt (> 1 prefill chunk): enqueue in chunked-prefill state so 512-tok chunks interleave with `decode_batch`!
      active.push_back(std::move(aslot));
    }
    return true;
  };

  while (!stop_requested_.load(std::memory_order_acquire)) {
    step_pending_embeddings();

    // 1) Wait for work when idle.
    if (active.empty()) {
      std::unique_lock<std::mutex> lk(sched_mu_);
      sched_cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() {
        return !pending_queue_.empty() || !pending_embed_queue_.empty() || active_embed != nullptr ||
               stop_requested_.load(std::memory_order_acquire);
      });
      if (stop_requested_.load(std::memory_order_acquire)) break;
      if (pending_queue_.empty()) {
        const bool have_emb = (active_embed != nullptr) || !pending_embed_queue_.empty();
        lk.unlock();
        if (have_emb) {
          continue;  // Top of loop advances 1 embedding input per tick!
        }
        refresh_telemetry_snapshot(/*solo_running=*/false, 0);
        continue;
      }

      // 2) Solo Request Speculative Fast Path (preserves full 478 tok/s DFlash-2 at C=1!):
      //    Bypass only for features requiring per-token full logits/multi-choice/dynamic tool grammars/embeddings.
      const auto& front_req = pending_queue_.front();
      const bool solo_eligible =
          pending_queue_.size() == 1 && pending_embed_queue_.empty() && active_embed == nullptr &&
          (has_spec_path || num_slots == 1) && !front_req->multi_choice && !front_req->want_logprobs &&
          front_req->tool_grammars.empty() && !(front_req->active_tools && front_req->grammar != nullptr);

      if (solo_eligible) {
        auto req = std::move(pending_queue_.front());
        pending_queue_.pop_front();
        active_solo_req = req;
        struct SoloCleanupGuard {
          std::shared_ptr<BatchRequest>& slot_ref;
          ~SoloCleanupGuard() {
            if (slot_ref) {
              std::lock_guard<std::mutex> glk(slot_ref->mu);
              if (slot_ref->finished) slot_ref.reset();
            }
          }
        } solo_guard{active_solo_req};
        pending_req_count_.store(static_cast<int>(pending_queue_.size() + pending_embed_queue_.size()),
                                 std::memory_order_release);
        lk.unlock();

        if (req->cancelled.load(std::memory_order_acquire)) {
          std::lock_guard<std::mutex> rlk(req->mu);
          req->finished = true;
          req->cv.notify_one();
          continue;
        }

        auto st = std::make_unique<RequestStreamState>(
            req, tok_, cfg_, is_muse, muse_start_tok_id_, content_start_tok_id_, thought_end_tok_id_, muse_eot_tok_id_);

        if (const cudaError_t dev_err = cudaSetDevice(target_.device_id()); dev_err != cudaSuccess) {
          (void)cudaGetLastError();
          failed_requests_.fetch_add(1, std::memory_order_relaxed);
          st->fail(500, "Internal Server Error",
                   std::string("CUDA device selection failed (device=") + std::to_string(target_.device_id()) +
                       "): " + cudaGetErrorString(dev_err));
          continue;
        }

        std::vector<int32_t> prompt_ids;
        std::vector<vision::VisionEncodeResult> img_results;
        std::vector<engine::MultimodalEmbedSpan> mm_spans;
        int max_tokens = 0;
        if (!prepare_request_prompt(req, *st, prompt_ids, img_results, mm_spans, max_tokens)) {
          continue;
        }

        if (!st->emit_echo_if_needed()) {
          st->finish_cancelled();
          continue;
        }

        size_t lcp = 0;
        const bool have_external_drafter = (dflash_drafter_ != nullptr || companion_drafter_ != nullptr);
        if (!have_external_drafter || slot0_drafters_synced_) {
          lcp = compute_slot_prefix_lcp(0, prompt_ids, req->req_img_hashes, mm_spans);
          if (lcp > 0 &&
              (!target_.can_reuse_kv_prefix_slot(0, static_cast<int>(lcp)) ||
               (companion_drafter_ && !companion_drafter_->can_reuse_kv_prefix(static_cast<int>(lcp))) ||
               (dflash_drafter_ && !dflash_drafter_->can_reuse_kv_prefix(static_cast<int>(lcp))))) {
            lcp = 0;
          }
        }
        if (lcp > 0) {
          // Free any dead tail blocks on slot 0 BEFORE sizing eviction so peer caches aren't unnecessarily evicted.
          target_.truncate_kv_slot(0, static_cast<int>(lcp));
          if (companion_drafter_) companion_drafter_->truncate_kv(static_cast<int>(lcp));
          if (dflash_drafter_) dflash_drafter_->truncate_kv_slot(0, static_cast<int>(lcp));
        } else {
          if (target_.seq_len_slot(0) > 0 || !slot_caches_[0].tokens.empty()) {
            target_.reset_kv_slot(0);
            slot_caches_[0] = SlotKvCache{};
            slot_df_valid_len[0] = 0;
            slot0_drafters_synced_ = false;
          }
          if (dflash_drafter_) dflash_drafter_->reset_kv();
          if (companion_drafter_) companion_drafter_->reset_kv();
        }
        // Evict LRU idle peer slots for the ENTIRE solo lifetime (exact PagedKvPool write requirement)!
        const int solo_rem_toks =
            std::max(0, static_cast<int>(prompt_ids.size()) + max_tokens - static_cast<int>(lcp));
        const int solo_need_blks = std::min(
            total_pool_blocks,
            target_.kv_pool_additional_blocks_needed(0, static_cast<int>(lcp), solo_rem_toks));
        if (!evict_idle_slots_for_blocks(solo_need_blks, (lcp > 0) ? 0 : -1, -1)) {
          if (lcp > 0) {
            target_.reset_kv_slot(0);
            if (dflash_drafter_) dflash_drafter_->reset_kv();
            if (companion_drafter_) companion_drafter_->reset_kv();
            slot_caches_[0] = SlotKvCache{};
            slot_df_valid_len[0] = 0;
            slot0_drafters_synced_ = false;
            lcp = 0;
          }
          const int full_solo_blks = std::min(
              total_pool_blocks,
              target_.kv_pool_additional_blocks_needed(0, 0, static_cast<int>(prompt_ids.size()) + max_tokens));
          (void)evict_idle_slots_for_blocks(full_solo_blks, -1, -1);
        }

        std::vector<std::pair<int, int>> solo_span_ranges;
        solo_span_ranges.reserve(mm_spans.size());
        for (const auto& sp : mm_spans) solo_span_ranges.emplace_back(sp.token_offset, sp.num_tokens);
        std::vector<uint64_t> solo_block_mm_tags =
            engine::PagedKvPool::build_block_mm_tags(prompt_ids.size(), req->req_img_hashes, solo_span_ranges);

        spec::SpecConfig scfg = req->scfg;
        scfg.extra_eos_ids = extra_eos_ids_;
        scfg.grammar = req->grammar.get();
        scfg.tokenizer = &tok_;
        scfg.reuse_prefix_len = static_cast<int>(lcp);
        scfg.preserve_kv_on_exit = true;
        scfg.mm_spans = std::move(mm_spans);
        scfg.block_mm_tags = std::move(solo_block_mm_tags);
        if (req->is_chat) {
          if (thought_end_tok_id_ >= 0) scfg.prose_reset_token_ids.push_back(thought_end_tok_id_);
          if (content_start_tok_id_ >= 0) scfg.prose_reset_token_ids.push_back(content_start_tok_id_);
          if (muse_start_tok_id_ >= 0) scfg.prose_reset_token_ids.push_back(muse_start_tok_id_);
        }
        scfg.on_token = [&](int32_t tok_id) -> bool {
          if (stop_requested_.load(std::memory_order_acquire)) return false;
          return st->on_token(tok_id);
        };
        st->notify_canonical_start(static_cast<int>(prompt_ids.size()), static_cast<int>(lcp));
        if (num_slots > 1) {
          scfg.should_yield = [&]() -> bool {
            return pending_req_count_.load(std::memory_order_acquire) > 0;
          };
        }

        slot_caches_[0] = SlotKvCache{};
        slot_df_valid_len[0] = 0;
        slot_in_use[0] = 1;
        multislot_taps_armed_ = false;  // generate_speculative installs single-slot tap callback
        active_slot_count_.store(1, std::memory_order_release);
        refresh_telemetry_snapshot(/*solo_running=*/true, req->req_num);

        spec::SpecResult res;
        bool ok = true;
        try {
          res = spec::generate_speculative(
              target_, companion_drafter_, prompt_ids, max_tokens, tok_.eos_id(), scfg, dflash_drafter_);
        } catch (const std::exception& e) {
          ok = false;
          slot0_drafters_synced_ = false;
          slot_df_valid_len[0] = 0;
          slot_in_use[0] = 0;
          active_slot_count_.store(0, std::memory_order_release);
          failed_requests_.fetch_add(1, std::memory_order_relaxed);
          st->fail(500, "Internal Server Error", std::string("Inference failed: ") + e.what());
        }
        if (!ok) {
          refresh_telemetry_snapshot(/*solo_running=*/false, 0);
          continue;
        }

        if (!res.yielded) {
          save_slot_kv_cache(0, req->req_num, prompt_ids, res.tokens, res.committed_kv_len,
                             std::vector<uint64_t>(req->req_img_hashes), std::move(img_results));
          slot0_drafters_synced_ = true;
          slot_df_valid_len[0] =
              (dflash_drafter_ != nullptr)
                  ? std::clamp(dflash_drafter_->committed_len_slot(0), 0, res.committed_kv_len)
                  : 0;
          slot_in_use[0] = 0;
          active_slot_count_.store(0, std::memory_order_release);
          record_completed_stats(static_cast<int>(prompt_ids.size()), res, /*failed=*/false);
          st->finalize(res, static_cast<int>(prompt_ids.size()), /*batched_mode=*/false, 0);
          refresh_telemetry_snapshot(/*solo_running=*/false, 0);
          continue;
        }

        // Seamless handoff of Slot 0 into Continuous Batching (preserving warm DFlash-2 KV on Slot 0!):
        slot0_drafters_synced_ = false;
        ActiveBatchSlot slot0;
        slot0.slot_id = 0;
        slot0.st = std::move(st);
        slot0.prompt_ids = std::move(prompt_ids);
        slot0.suffix_drafter.reset(slot0.prompt_ids);
        for (int32_t gt : res.tokens) slot0.suffix_drafter.append(gt);
        slot0.dflash_synced =
            (dflash_drafter_ != nullptr && dflash_drafter_->committed_len_slot(0) == target_.seq_len_slot(0));
        slot0.df_valid_len =
            dflash_drafter_ ? std::clamp(dflash_drafter_->committed_len_slot(0), 0, target_.seq_len_slot(0)) : 0;
        if (dflash_drafter_ && df_max_slots > 0) arm_multislot_taps();
        slot0.img_hashes = req->req_img_hashes;
        slot0.img_results = std::move(img_results);
        slot0.max_tokens = max_tokens;
        slot0.sampling = extract_sampling_params(req->scfg);
        slot0.need_logits = (slot0.sampling.temperature > 0.0f) || (req->grammar != nullptr) ||
                            slot0.sampling.has_penalties_or_bias();
        slot0.rng.seed(req->scfg.seed ^ 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(res.tokens.size()));
        slot0.active_grammar = req->grammar.get();
        slot0.g_state = res.yield_grammar_state;
        slot0.next_token = res.yield_next_token;
        slot0.base_gen_ms = res.gen_ms;
        if (slot0.sampling.repetition_penalty != 1.0f && slot0.sampling.repetition_penalty > 0.0f) {
          slot0.history_tokens.reserve(slot0.prompt_ids.size() + res.tokens.size() + 256);
          slot0.history_tokens = slot0.prompt_ids;
          slot0.history_tokens.insert(slot0.history_tokens.end(), res.tokens.begin(), res.tokens.end());
        }
        slot0.res = std::move(res);
        slot0.gen_start = std::chrono::steady_clock::now();
        active.push_back(std::move(slot0));
        active_solo_req.reset();
      }
    }

    // 3) Iteration-Level Continuous Batching Admission: fill all free KV slots up to `num_slots`!
    // P1-2: Track popped batch request immediately in scheduler-owned `inflight_admit_req` so ANY exception
    // in `RequestStreamState`, prompt preparation, or `active.push_back` is cleanly drained on fatal exit!
    while (static_cast<int>(active.size()) < num_slots) {
      {
        std::lock_guard<std::mutex> lk(sched_mu_);
        if (pending_queue_.empty()) break;
        inflight_admit_req = std::move(pending_queue_.front());
        pending_queue_.pop_front();
        pending_req_count_.store(static_cast<int>(pending_queue_.size() + pending_embed_queue_.size()),
                                 std::memory_order_release);
      }
      if (stop_requested_.load(std::memory_order_acquire)) {
        try {
          RequestStreamState tmp_st(inflight_admit_req, tok_, cfg_, is_muse, muse_start_tok_id_, content_start_tok_id_,
                                    thought_end_tok_id_, muse_eot_tok_id_);
          tmp_st.fail(503, "Service Unavailable", "Server shutting down");
        } catch (...) {
        }
        complete_batch_request_fatal_noexcept(*inflight_admit_req, 503, "Service Unavailable", "Server shutting down");
        inflight_admit_req.reset();
        break;
      }
      if (!admit_to_free_slot(inflight_admit_req)) {
        std::lock_guard<std::mutex> lk(sched_mu_);
        pending_queue_.push_front(std::move(inflight_admit_req));
        pending_req_count_.store(static_cast<int>(pending_queue_.size() + pending_embed_queue_.size()),
                                 std::memory_order_release);
        break;
      }
      inflight_admit_req.reset();
    }

    // 4) Prune any active slots (prefilling or decoding) whose clients disconnected!
    for (auto& as : active) {
      if (!as.finished && as.st->is_cancelled()) {
        as.res.stopped_by_callback = true;
        if (!as.prefilling) {
          as.res.gen_ms = as.base_gen_ms +
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - as.gen_start).count();
        }
        as.res.committed_kv_len = target_.seq_len_slot(as.slot_id);
        save_slot_kv_cache(as.slot_id, as.st->req->req_num, as.prompt_ids, as.res.tokens,
                           as.res.committed_kv_len, std::move(as.img_hashes), std::move(as.img_results));
        slot_df_valid_len[static_cast<size_t>(as.slot_id)] =
            (dflash_drafter_ && as.slot_id < df_max_slots)
                ? std::clamp(as.df_valid_len, 0,
                             std::min(as.res.committed_kv_len, dflash_drafter_->committed_len_slot(as.slot_id)))
                : 0;
        as.st->finish_cancelled();
        slot_in_use[static_cast<size_t>(as.slot_id)] = 0;
        as.finished = true;
      }
    }
    active.erase(std::remove_if(active.begin(), active.end(), [](const ActiveBatchSlot& a) { return a.finished; }),
                 active.end());
    active_slot_count_.store(static_cast<int>(active.size()), std::memory_order_release);
    if (active.empty()) {
      refresh_telemetry_snapshot(/*solo_running=*/false, 0);
      continue;
    }

    // 5) Chunked Prefill Interleaving: advance ONE 512-token prefill chunk before running `decode_batch`!
    for (auto& as : active) {
      if (as.prefilling && !as.finished) {
        step_prefill_chunk(as);
        break;
      }
    }
    active.erase(std::remove_if(active.begin(), active.end(), [](const ActiveBatchSlot& a) { return a.finished; }),
                 active.end());
    active_slot_count_.store(static_cast<int>(active.size()), std::memory_order_release);
    if (active.empty()) {
      refresh_telemetry_snapshot(/*solo_running=*/false, 0);
      continue;
    }

    // 6) Lockstep Multi-Slot Batched Speculative Decoding (DFlash-2 + Suffix, M <= M_cap=32)
    //    OR Single-Pass `m32` Continuous Batching (`B > M_cap / 2`, e.g. B = 17..32)!
    batch_items.clear();
    decode_indices.clear();
    bool any_need_logits = false;
    for (size_t i = 0; i < active.size(); ++i) {
      if (active[i].prefilling || active[i].finished) continue;
      decode_indices.push_back(i);
      batch_items.push_back(engine::BatchDecodeItem{active[i].slot_id, active[i].next_token});
      if (active[i].need_logits) any_need_logits = true;
      if (active[i].slot_id == 0) slot0_drafters_synced_ = false;
    }

    if (batch_items.empty()) {
      refresh_telemetry_snapshot(/*solo_running=*/false, 0);
      continue;
    }

    int B = static_cast<int>(batch_items.size());
    const bool server_batch_spec_ok = topo_plan.use_batched_spec && (cfg_.default_spec_window > 1);
    const int k_budget_per_slot = server_batch_spec_ok ? (topo_plan.batch_spec_m_cap / B) : 1;

    // Build per-slot speculative chains when `k_budget_per_slot >= 2` (i.e. B = 1..16 at M_cap = 32):
    struct SlotPlan {
      int bi = 0;
      int slot_id = 0;
      int base_pos = 0;
      int row_off = 0;
      int draft_off = -1;   // Offset into df_batch_draft_out when drafted by DFlash-2
      bool use_dflash = false;
      std::vector<int32_t> chain;
    };
    std::vector<SlotPlan> slot_plans;
    std::vector<spec::BatchDraftItem> df_reqs;
    bool any_spec_slot = false;

    if (k_budget_per_slot >= 2) {
      slot_plans.resize(static_cast<size_t>(B));
      const int df_blk = dflash_drafter_ ? dflash_drafter_->block_size() : 4;
      int df_draft_cursor = 0;
      int m_used = 0;
      for (int bi = 0; bi < B; ++bi) {
        auto& as = active[decode_indices[static_cast<size_t>(bi)]];
        auto& sp_item = slot_plans[static_cast<size_t>(bi)];
        sp_item.bi = bi;
        sp_item.slot_id = as.slot_id;
        sp_item.base_pos = target_.seq_len_slot(as.slot_id);
        sp_item.chain.push_back(as.next_token);

        const int rem_gen = as.max_tokens - static_cast<int>(as.res.tokens.size());
        const int rem_ctx = cfg_.max_context - sp_item.base_pos - 2;
        const int req_spec_cap = std::min(cfg_.default_spec_window, as.st->req->scfg.window_size);
        const bool slot_spec_ok = (req_spec_cap >= 2) && !as.st->req->want_logprobs &&
                                  as.st->req->tool_grammars.empty() && !as.sampling.has_penalties_or_bias() &&
                                  (rem_gen >= 2) && (rem_ctx >= 2);
        const int max_k_here = std::min({k_budget_per_slot, req_spec_cap, rem_gen, rem_ctx,
                                         topo_plan.batch_spec_m_cap - m_used - (B - 1 - bi)});
        const bool df_ready =
            slot_spec_ok && as.dflash_synced && dflash_drafter_ != nullptr && as.slot_id < df_max_slots &&
            (dflash_drafter_->committed_len_slot(as.slot_id) == sp_item.base_pos);

        if (df_ready && max_k_here >= 2) {
          const int k_df = (B == 1) ? std::min(max_k_here, df_blk)
                                    : std::min(max_k_here, plan::choose_batch_spec_window(B, topo_plan, df_blk, true, false));
          if (k_df >= 2) {
            sp_item.use_dflash = true;
            sp_item.draft_off = df_draft_cursor;
            df_reqs.push_back(spec::BatchDraftItem{
                as.slot_id,
                as.next_token,
                k_df,
                as.sampling.temperature,
                (as.sampling.temperature > 0.0f) ? as.rng() : 0ull,
            });
            df_draft_cursor += (k_df - 1);
            sp_item.chain.resize(static_cast<size_t>(k_df), 0);
            any_spec_slot = true;
          }
        } else if (slot_spec_ok && max_k_here >= 2) {
          const int k_suf = std::min(max_k_here, 4);
          const auto stree = as.suffix_drafter.draft_tree(as.next_token, k_suf, /*linear_only=*/true);
          if (stree.tokens.size() >= 2) {
            sp_item.chain = stree.tokens;
            any_spec_slot = true;
          }
        }
        m_used += static_cast<int>(sp_item.chain.size());
      }
    }

    if (any_spec_slot) {
      int step_needed_blocks = 0;
      for (const auto& sp_item : slot_plans) {
        step_needed_blocks += target_.kv_pool_additional_blocks_needed(
            sp_item.slot_id, sp_item.base_pos, static_cast<int>(sp_item.chain.size()));
      }
      if (!evict_idle_slots_for_blocks(step_needed_blocks, -1, -1)) {
        any_spec_slot = false;  // Not enough KV pages for speculative lookahead; fall back to guarded K=1 decode_batch.
      }
    }

    if (any_spec_slot) {
      int M_total = 0;
      std::vector<engine::BatchSpecItem> spec_items;
      spec_items.reserve(static_cast<size_t>(B));
      bool any_stoch_df = false;
      for (const auto& rq : df_reqs) {
        if (rq.temperature > 0.0f) any_stoch_df = true;
      }

      std::vector<spec::BatchSpecChainVerifyResult> vr_list(static_cast<size_t>(B));
      try {
        if (const cudaError_t dev_err = cudaSetDevice(target_.device_id()); dev_err != cudaSuccess) {
          (void)cudaGetLastError();
          vx::fail("CUDA device selection failed (device={}): {}", target_.device_id(), cudaGetErrorString(dev_err));
        }
        if (!df_reqs.empty()) {
          dflash_drafter_->propose_batch(
              df_reqs,
              df_batch_draft_out.data(),
              (df_top_k > 0 && any_stoch_df) ? df_batch_cand_ids.data() : nullptr,
              (df_top_k > 0 && any_stoch_df) ? df_batch_cand_probs.data() : nullptr);
          for (auto& sp_item : slot_plans) {
            if (sp_item.use_dflash) {
              const int n_d = static_cast<int>(sp_item.chain.size()) - 1;
              for (int j = 0; j < n_d; ++j) {
                sp_item.chain[static_cast<size_t>(j + 1)] = df_batch_draft_out[static_cast<size_t>(sp_item.draft_off + j)];
              }
            }
          }
        }
        for (auto& sp_item : slot_plans) {
          sp_item.row_off = M_total;
          const int k_len = static_cast<int>(sp_item.chain.size());
          spec_items.push_back(engine::BatchSpecItem{
              sp_item.slot_id, sp_item.chain.data(), static_cast<int32_t>(k_len)});
          M_total += k_len;
        }
        if (any_need_logits && batch_logits_buf.size() < static_cast<size_t>(M_total) * static_cast<size_t>(V)) {
          batch_logits_buf.resize(static_cast<size_t>(M_total) * static_cast<size_t>(V));
        }
        if (!df_reqs.empty()) arm_multislot_taps();
        target_.evaluate_batch_spec(spec_items, batch_argmax.data(),
                                    any_need_logits ? batch_logits_buf.data() : nullptr,
                                    /*top20_out=*/nullptr,
                                    /*capture_taps=*/!df_reqs.empty());

        std::vector<engine::BatchSpecCommit> spec_commits;
        spec_commits.reserve(static_cast<size_t>(B));
        std::vector<spec::BatchTapIngestItem> tap_ingests;
        tap_ingests.reserve(static_cast<size_t>(M_total));

        bool any_slot_grammar = false;
        for (int bi = 0; bi < B; ++bi) {
          if (active[decode_indices[static_cast<size_t>(bi)]].active_grammar != nullptr) {
            any_slot_grammar = true;
            break;
          }
        }
        auto run_srv_verify_slot = [&](int bi, std::vector<float>& scratch) {
          const auto& sp_item = slot_plans[static_cast<size_t>(bi)];
          auto& as = active[decode_indices[static_cast<size_t>(bi)]];
          const int rem_gen = std::max(1, as.max_tokens - static_cast<int>(as.res.tokens.size()));
          const std::span<const int32_t> hist_span =
              !as.history_tokens.empty() ? std::span<const int32_t>(as.history_tokens)
                                         : std::span<const int32_t>(as.prompt_ids);
          const bool slot_has_df_probs = sp_item.use_dflash && (df_top_k > 0) && (as.sampling.temperature > 0.0f);
          vr_list[static_cast<size_t>(bi)] = spec::verify_batch_spec_chain(
              sp_item.chain,
              batch_argmax.data() + sp_item.row_off,
              as.need_logits ? (batch_logits_buf.data() + static_cast<size_t>(sp_item.row_off) * static_cast<size_t>(V))
                             : nullptr,
              V,
              as.sampling,
              hist_span,
              as.res.tokens,
              as.active_grammar,
              as.active_grammar ? &as.g_state : nullptr,
              slot_has_df_probs ? (df_batch_cand_ids.data() + static_cast<size_t>(sp_item.draft_off) * static_cast<size_t>(df_top_k))
                                : nullptr,
              slot_has_df_probs ? (df_batch_cand_probs.data() + static_cast<size_t>(sp_item.draft_off) * static_cast<size_t>(df_top_k))
                                : nullptr,
              slot_has_df_probs ? df_top_k : 0,
              rem_gen,
              [&](int32_t tid) { return is_stop_tok(tid); },
              as.rng,
              scratch);
        };
        if (any_need_logits && !any_slot_grammar && B >= 4 && V >= 32768) {
          const int n_thr = std::min(B, 8);
          std::vector<std::thread> workers;
          std::vector<std::exception_ptr> worker_excs(static_cast<size_t>(n_thr));
          workers.reserve(static_cast<size_t>(n_thr));
          for (int t = 0; t < n_thr; ++t) {
            workers.emplace_back([&, t, n_thr]() {
              try {
                std::vector<float> local_scratch;
                for (int bi = t; bi < B; bi += n_thr) {
                  run_srv_verify_slot(bi, local_scratch);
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
            run_srv_verify_slot(bi, probs_scratch);
          }
        }

        for (int bi = 0; bi < B; ++bi) {
          const auto& sp_item = slot_plans[static_cast<size_t>(bi)];
          auto& as = active[decode_indices[static_cast<size_t>(bi)]];
          const auto& vr = vr_list[static_cast<size_t>(bi)];
          spec_commits.push_back(engine::BatchSpecCommit{
              as.slot_id, sp_item.chain.data(), vr.accepted_count});
          if (!df_reqs.empty() && as.dflash_synced && as.slot_id < df_max_slots && vr.accepted_count > 0) {
            for (int j = 0; j < vr.accepted_count; ++j) {
              tap_ingests.push_back(spec::BatchTapIngestItem{
                  as.slot_id, sp_item.row_off + j, sp_item.base_pos + j});
            }
            as.df_valid_len = sp_item.base_pos + vr.accepted_count;
          } else if (as.dflash_synced) {
            as.dflash_synced = false;
          }
        }

        target_.commit_batch_spec(spec_commits);
        if (!tap_ingests.empty() && dflash_drafter_) {
          dflash_drafter_->ingest_batch_taps(target_.tap_buffer_bf16(), tap_ingests, /*sync_after=*/true);
        }
      } catch (const std::exception& e) {
        const std::string err_msg = std::string("Batched speculative inference failed: ") + e.what();
        for (auto& as : active) {
          failed_requests_.fetch_add(1, std::memory_order_relaxed);
          as.st->fail(500, "Internal Server Error", err_msg);
          slot_in_use[static_cast<size_t>(as.slot_id)] = 0;
        }
        std::fill(slot_df_valid_len.begin(), slot_df_valid_len.end(), 0);
        active.clear();
        active_slot_count_.store(0, std::memory_order_release);
        target_.reset_all_kv();
        if (dflash_drafter_) dflash_drafter_->reset_all_kv();
        for (auto& sc : slot_caches_) sc = SlotKvCache{};
        slot0_drafters_synced_ = false;
        refresh_telemetry_snapshot(/*solo_running=*/false, 0);
        continue;
      }

      const auto now = std::chrono::steady_clock::now();
      for (int bi = 0; bi < B; ++bi) {
        const auto& sp_item = slot_plans[static_cast<size_t>(bi)];
        const auto& vr = vr_list[static_cast<size_t>(bi)];
        auto& as = active[decode_indices[static_cast<size_t>(bi)]];

        as.res.rounds += 1;
        bool done_now = false;
        int32_t last_emitted = as.next_token;
        for (size_t ei = 0; ei < vr.emitted_tokens.size(); ++ei) {
          const int32_t tok_id = vr.emitted_tokens[ei];
          last_emitted = tok_id;
          as.res.tokens.push_back(tok_id);
          as.suffix_drafter.append(tok_id);
          if (!as.history_tokens.empty()) as.history_tokens.push_back(tok_id);
          as.res.total_accepted += 1;
          if (is_stop_tok(tok_id)) {
            as.res.hit_stop_token = true;
            done_now = true;
            break;
          }
          TokenLogprobEntry tok_lp;
          bool has_tok_lp = false;
          if (as.st->req->want_logprobs && as.need_logits && ei < sp_item.chain.size()) {
            const float* row_logits =
                batch_logits_buf.data() + static_cast<size_t>(sp_item.row_off + static_cast<int>(ei)) * static_cast<size_t>(V);
            tok_lp = compute_token_logprob_entry(
                row_logits, V, tok_id, as.sampling.temperature, as.st->req->top_logprobs, tok_);
            has_tok_lp = true;
          }
          if (!as.st->on_token(tok_id, has_tok_lp ? &tok_lp : nullptr)) {
            as.res.stopped_by_callback = true;
            done_now = true;
            break;
          }
          if (static_cast<int>(as.res.tokens.size()) >= as.max_tokens) {
            done_now = true;
            break;
          }
        }
        if (as.active_grammar) as.g_state = vr.final_g_state;
        if (!done_now) {
          // Check dynamic tool grammar activation WITHOUT advancing an already-verified active grammar twice!
          if (!as.st->req->tool_grammars.empty()) {
            update_active_grammar(as, last_emitted, /*had_last_tok=*/true, /*already_advanced_active=*/true);
          }
          as.next_token = last_emitted;
        } else {
          as.finished = true;
        }
      }

      for (int bi = 0; bi < B; ++bi) {
        auto& as = active[decode_indices[static_cast<size_t>(bi)]];
        if (!as.finished) continue;
        as.res.gen_ms = as.base_gen_ms + std::chrono::duration<double, std::milli>(now - as.gen_start).count();
        as.res.committed_kv_len = target_.seq_len_slot(as.slot_id);
        save_slot_kv_cache(as.slot_id, as.st->req->req_num, as.prompt_ids, as.res.tokens,
                           as.res.committed_kv_len, std::move(as.img_hashes), std::move(as.img_results));
        slot_df_valid_len[static_cast<size_t>(as.slot_id)] =
            (dflash_drafter_ && as.slot_id < df_max_slots)
                ? std::clamp(as.df_valid_len, 0,
                             std::min(as.res.committed_kv_len, dflash_drafter_->committed_len_slot(as.slot_id)))
                : 0;
        if (as.slot_id == 0) {
          slot0_drafters_synced_ =
              (dflash_drafter_ != nullptr && slot_df_valid_len[0] == as.res.committed_kv_len);
        }
        record_completed_stats(static_cast<int>(as.prompt_ids.size()), as.res, /*failed=*/false);
        as.st->finalize(as.res, static_cast<int>(as.prompt_ids.size()), /*batched_mode=*/true, as.slot_id);
        slot_in_use[static_cast<size_t>(as.slot_id)] = 0;
      }

      active.erase(std::remove_if(active.begin(), active.end(), [](const ActiveBatchSlot& a) { return a.finished; }),
                   active.end());
      active_slot_count_.store(static_cast<int>(active.size()), std::memory_order_release);
      refresh_telemetry_snapshot(/*solo_running=*/false, 0);
      continue;
    }

    int dec_needed_blocks = 0;
    std::vector<int> item_blk_need(static_cast<size_t>(B), 0);
    for (int bi = 0; bi < B; ++bi) {
      const int sid = batch_items[static_cast<size_t>(bi)].slot_id;
      const int cur_s = target_.seq_len_slot(sid);
      const int need = target_.kv_pool_additional_blocks_needed(sid, cur_s, 1);
      item_blk_need[static_cast<size_t>(bi)] = need;
      dec_needed_blocks += need;
    }
    if (!evict_idle_slots_for_blocks(dec_needed_blocks, -1, -1)) {
      int avail = target_.kv_pool_available_blocks();
      std::vector<engine::BatchDecodeItem> fit_items;
      std::vector<size_t> fit_indices;
      fit_items.reserve(static_cast<size_t>(B));
      fit_indices.reserve(static_cast<size_t>(B));
      for (int bi = 0; bi < B; ++bi) {
        const int need = item_blk_need[static_cast<size_t>(bi)];
        if (need <= avail) {
          avail -= need;
          fit_items.push_back(batch_items[static_cast<size_t>(bi)]);
          fit_indices.push_back(decode_indices[static_cast<size_t>(bi)]);
        }
      }
      if (fit_items.empty()) {
        // Defense-in-depth (unreachable under reservation): fail ONLY the newest active slot to relieve pressure!
        auto& victim = active[decode_indices.back()];
        target_.reset_kv_slot(victim.slot_id);
        if (dflash_drafter_ && victim.slot_id < df_max_slots) {
          dflash_drafter_->reset_kv_slot(victim.slot_id);
          slot_df_valid_len[static_cast<size_t>(victim.slot_id)] = 0;
        }
        slot_in_use[static_cast<size_t>(victim.slot_id)] = 0;
        failed_requests_.fetch_add(1, std::memory_order_relaxed);
        victim.st->fail(500, "Internal Server Error",
                        "Batched decode failed: KV pool exhausted with no idle slots to evict");
        victim.finished = true;
        active.erase(std::remove_if(active.begin(), active.end(), [](const ActiveBatchSlot& a) { return a.finished; }),
                     active.end());
        active_slot_count_.store(static_cast<int>(active.size()), std::memory_order_release);
        refresh_telemetry_snapshot(/*solo_running=*/false, 0);
        continue;
      }
      batch_items = std::move(fit_items);
      decode_indices = std::move(fit_indices);
      B = static_cast<int>(batch_items.size());
      any_need_logits = false;
      for (size_t idx : decode_indices) {
        if (active[idx].need_logits) any_need_logits = true;
      }
    }

    if (any_need_logits && batch_logits_buf.size() < static_cast<size_t>(B) * static_cast<size_t>(V)) {
      batch_logits_buf.resize(static_cast<size_t>(B) * static_cast<size_t>(V));
    }

    try {
      if (const cudaError_t dev_err = cudaSetDevice(target_.device_id()); dev_err != cudaSuccess) {
        (void)cudaGetLastError();
        vx::fail("CUDA device selection failed (device={}): {}", target_.device_id(), cudaGetErrorString(dev_err));
      }
      target_.decode_batch(batch_items, batch_argmax.data(), any_need_logits ? batch_logits_buf.data() : nullptr);
    } catch (const std::exception& e) {
      const std::string err_msg = std::string("Batched inference failed: ") + e.what();
      for (auto& as : active) {
        failed_requests_.fetch_add(1, std::memory_order_relaxed);
        as.st->fail(500, "Internal Server Error", err_msg);
        slot_in_use[static_cast<size_t>(as.slot_id)] = 0;
      }
      std::fill(slot_df_valid_len.begin(), slot_df_valid_len.end(), 0);
      active.clear();
      active_slot_count_.store(0, std::memory_order_release);
      target_.reset_all_kv();
      if (dflash_drafter_) dflash_drafter_->reset_all_kv();
      for (auto& sc : slot_caches_) sc = SlotKvCache{};
      slot0_drafters_synced_ = false;
      refresh_telemetry_snapshot(/*solo_running=*/false, 0);
      continue;
    }

    const auto now = std::chrono::steady_clock::now();
    for (int bi = 0; bi < B; ++bi) {
      auto& as = active[decode_indices[static_cast<size_t>(bi)]];
      as.dflash_synced = false;
      int32_t tok_id = batch_argmax[static_cast<size_t>(bi)];
      TokenLogprobEntry tok_lp;
      bool has_tok_lp = false;
      if (as.need_logits) {
        float* row_logits = batch_logits_buf.data() + static_cast<size_t>(bi) * static_cast<size_t>(V);
        const std::span<const int32_t> hist_span =
            !as.history_tokens.empty() ? std::span<const int32_t>(as.history_tokens)
                                       : std::span<const int32_t>(as.prompt_ids);
        tok_id = spec::sample_token_from_logits(
            row_logits, V, as.sampling, hist_span, as.res.tokens,
            as.active_grammar, as.active_grammar ? &as.g_state : nullptr, as.rng, probs_scratch);
        if (as.st->req->want_logprobs) {
          tok_lp = compute_token_logprob_entry(
              row_logits, V, tok_id, as.sampling.temperature, as.st->req->top_logprobs, tok_);
          has_tok_lp = true;
        }
      }

      as.res.tokens.push_back(tok_id);
      as.suffix_drafter.append(tok_id);
      if (!as.history_tokens.empty()) as.history_tokens.push_back(tok_id);
      as.res.rounds += 1;
      as.res.total_accepted += 1;

      bool done_now = false;
      if (is_stop_tok(tok_id)) {
        as.res.hit_stop_token = true;
        done_now = true;
      } else if (!as.st->on_token(tok_id, has_tok_lp ? &tok_lp : nullptr)) {
        as.res.stopped_by_callback = true;
        done_now = true;
      } else if (static_cast<int>(as.res.tokens.size()) >= as.max_tokens) {
        done_now = true;
      }

      if (done_now) {
        as.res.gen_ms = as.base_gen_ms + std::chrono::duration<double, std::milli>(now - as.gen_start).count();
        as.res.committed_kv_len = target_.seq_len_slot(as.slot_id);
        save_slot_kv_cache(as.slot_id, as.st->req->req_num, as.prompt_ids, as.res.tokens,
                           as.res.committed_kv_len, std::move(as.img_hashes), std::move(as.img_results));
        slot_df_valid_len[static_cast<size_t>(as.slot_id)] =
            (dflash_drafter_ && as.slot_id < df_max_slots)
                ? std::clamp(as.df_valid_len, 0,
                             std::min(as.res.committed_kv_len, dflash_drafter_->committed_len_slot(as.slot_id)))
                : 0;
        record_completed_stats(static_cast<int>(as.prompt_ids.size()), as.res, /*failed=*/false);
        as.st->finalize(as.res, static_cast<int>(as.prompt_ids.size()), /*batched_mode=*/true, as.slot_id);
        slot_in_use[static_cast<size_t>(as.slot_id)] = 0;
        as.finished = true;
      } else {
        update_active_grammar(as, tok_id, /*had_last_tok=*/true);
        as.next_token = tok_id;
      }
    }

    active.erase(std::remove_if(active.begin(), active.end(), [](const ActiveBatchSlot& a) { return a.finished; }),
                 active.end());
    active_slot_count_.store(static_cast<int>(active.size()), std::memory_order_release);
    refresh_telemetry_snapshot(/*solo_running=*/false, 0);
  }
  } catch (const std::exception& e) {
    had_fatal_err = true;
    std::snprintf(fatal_msg_buf, sizeof(fatal_msg_buf), "Scheduler fatal error: %.220s", e.what());
    try {
      set_fatal_error(fatal_msg_buf);
      std::fprintf(stderr, "[SERVER][FATAL] %s\n", fatal_msg_buf);
    } catch (...) {
    }
    stop_requested_.store(true, std::memory_order_release);
  } catch (...) {
    had_fatal_err = true;
    std::snprintf(fatal_msg_buf, sizeof(fatal_msg_buf), "Scheduler fatal error: unknown non-std exception");
    try {
      set_fatal_error(fatal_msg_buf);
      std::fprintf(stderr, "[SERVER][FATAL] %s\n", fatal_msg_buf);
    } catch (...) {
    }
    stop_requested_.store(true, std::memory_order_release);
  }

  // P0-5 / P1-1 / P1-2 / P1-3: Strictly zero-allocation `noexcept` fatal/shutdown cleanup!
  // Uses fixed `string_view` views + `deque::swap()` (zero heap allocation!) so secondary `bad_alloc`
  // can NEVER escape into `std::terminate()`, and drains every solo, inflight, active, and queued request.
  const int term_status = had_fatal_err ? 500 : 503;
  const std::string_view term_text = had_fatal_err ? std::string_view("Internal Server Error")
                                                   : std::string_view("Service Unavailable");
  const std::string_view term_msg = had_fatal_err ? std::string_view(fatal_msg_buf)
                                                  : std::string_view("Server shutting down");

  auto fail_and_complete_req = [&](std::shared_ptr<BatchRequest>& req) noexcept {
    if (!req) return;
    try {
      bool already_done = false;
      {
        std::lock_guard<std::mutex> slk(req->mu);
        already_done = req->finished;
      }
      if (!already_done) {
        RequestStreamState tmp_st(req, tok_, cfg_, is_muse, muse_start_tok_id_, content_start_tok_id_,
                                  thought_end_tok_id_, muse_eot_tok_id_);
        tmp_st.fail(term_status, term_text, term_msg);
      }
    } catch (...) {
    }
    complete_batch_request_fatal_noexcept(*req, term_status, term_text, term_msg);
    req.reset();
  };

  fail_and_complete_req(active_solo_req);
  fail_and_complete_req(inflight_admit_req);
  for (auto& as : active) {
    try {
      if (as.st) as.st->fail(term_status, term_text, term_msg);
    } catch (...) {
    }
    if (as.st && as.st->req) {
      complete_batch_request_fatal_noexcept(*as.st->req, term_status, term_text, term_msg);
    }
    if (as.slot_id >= 0 && static_cast<size_t>(as.slot_id) < slot_in_use.size()) {
      slot_in_use[static_cast<size_t>(as.slot_id)] = 0;
    }
  }
  active.clear();
  active_slot_count_.store(0, std::memory_order_release);

  if (active_embed) {
    complete_embedding_request_fatal_noexcept(*active_embed, term_status, term_text, term_msg);
    active_embed.reset();
  }
  if (inflight_embed_req) {
    complete_embedding_request_fatal_noexcept(*inflight_embed_req, term_status, term_text, term_msg);
    inflight_embed_req.reset();
  }

  // P1-2: Zero-allocation queue draining! Set `scheduler_stopped_` first, then pop ONE request at a time
  // without constructing temporary `std::deque` containers (GCC libstdc++ allocates on default `std::deque` ctor!).
  {
    std::lock_guard<std::mutex> lk(sched_mu_);
    scheduler_stopped_ = true;
  }
  for (;;) {
    std::shared_ptr<BatchRequest> req;
    {
      std::lock_guard<std::mutex> lk(sched_mu_);
      if (pending_queue_.empty()) break;
      req = std::move(pending_queue_.front());
      pending_queue_.pop_front();
      pending_req_count_.store(static_cast<int>(pending_queue_.size()), std::memory_order_release);
    }
    fail_and_complete_req(req);
  }
  pending_req_count_.store(0, std::memory_order_release);
  for (;;) {
    std::shared_ptr<EmbeddingRequest> er;
    {
      std::lock_guard<std::mutex> lk(sched_mu_);
      if (pending_embed_queue_.empty()) break;
      er = std::move(pending_embed_queue_.front());
      pending_embed_queue_.pop_front();
    }
    if (er) {
      complete_embedding_request_fatal_noexcept(*er, term_status, term_text, term_msg);
    }
  }
}

void OpenAIServer::handle_client(uintptr_t sock_handle) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  struct SockCleanup {
    NativeSock s;
    ~SockCleanup() {
      if (s != kInvalidSock) {
#if defined(_WIN32)
        (void)::shutdown(s, SD_SEND);
#else
        (void)::shutdown(s, SHUT_WR);
#endif
        close_native_sock(s);
      }
    }
  } cleanup{csock};

  auto handle_one = [&](const HttpRequest& req, bool ka) -> bool {
    const std::string cors_origin =
        resolve_cors_origin(req.header("origin"), !cfg_.api_key.empty(), cfg_.cors_origin);

    if (req.method == "OPTIONS") {
      send_http_response(csock, 204, "No Content", "text/plain; charset=utf-8", "", cors_origin, false, ka);
      return ka;
    }

    // Enforce Bearer OR x-api-key authentication across ALL non-exempt routes.
    if (!verify_bearer_auth(cfg_.api_key, req.method, req.path, req.header("authorization")) &&
        !verify_x_api_key_auth(cfg_.api_key, req.method, req.path, req.header("x-api-key"))) {
      send_json_error(csock, 401, "Unauthorized", "Invalid or missing API key", cors_origin, ka);
      return ka;
    }

    if (req.method == "GET" && (req.path == "/" || req.path == "/index.html" || req.path == "/ui")) {
      send_http_response(csock, 200, "OK", "text/html; charset=utf-8", playground_html_view(), cors_origin, false, ka);
      return ka;
    }

    if ((req.method == "GET" || req.method == "HEAD") && (req.path == "/health" || req.path == "/v1/health")) {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (!active_rt_) {
        vx::JsonWriter jw;
        jw.begin_object();
        if (loading_) {
          jw.key("status").value("loading");
          jw.key("model").value(loading_model_);
          jw.key("router_mode").value(cfg_.router_mode);
          jw.end_object();
          send_http_response(csock, 503, "Service Unavailable", "application/json; charset=utf-8", jw.str(),
                             cors_origin, /*head_only=*/(req.method == "HEAD"), ka);
          return ka;
        }
        if (!load_error_.empty()) {
          jw.key("status").value("error");
          jw.key("error").value(load_error_);
          jw.end_object();
          send_http_response(csock, 503, "Service Unavailable", "application/json; charset=utf-8", jw.str(),
                             cors_origin, /*head_only=*/(req.method == "HEAD"), ka);
          return ka;
        }
        if (cfg_.router_mode) {
          jw.key("status").value("ok");
          jw.key("router_mode").value(true);
          jw.key("loaded").value(false);
          jw.key("models_available").value(static_cast<int64_t>(catalog_.size()));
          jw.key("default_max_tokens").value(resolve_default_max_tokens());
          jw.end_object();
          send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(),
                             cors_origin, /*head_only=*/(req.method == "HEAD"), ka);
          return ka;
        }
        jw.key("status").value("unloaded");
        jw.end_object();
        send_http_response(csock, 503, "Service Unavailable", "application/json; charset=utf-8", jw.str(),
                           cors_origin, /*head_only=*/(req.method == "HEAD"), ka);
        return ka;
      }

      const ActiveRuntime& ar = *active_rt_;
      if (const std::string sched_fatal = ar.get_fatal_error(); !sched_fatal.empty()) {
        vx::JsonWriter ejw;
        ejw.begin_object();
        ejw.key("status").value("error");
        ejw.key("model").value(ar.cfg_.model_id);
        ejw.key("error").value("Scheduler fatal error: " + sched_fatal);
        ejw.end_object();
        send_http_response(csock, 503, "Service Unavailable", "application/json; charset=utf-8", ejw.str(),
                           cors_origin, /*head_only=*/(req.method == "HEAD"), ka);
        return ka;
      }
      engine::KvPoolStats kps;
      {
        std::lock_guard<std::mutex> slk(ar.slots_snap_mu_);
        kps = ar.kv_pool_snap_;
      }
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("status").value("ok");
      jw.key("model").value(ar.cfg_.model_id);
      jw.key("family").value(model::family_name(ar.target_.spec().family));
      jw.key("dflash").value(ar.dflash_drafter_ != nullptr);
      jw.key("vision").value(ar.vision_encoder_ != nullptr);
      if (ar.vision_encoder_) {
        jw.key("vision_mode").value(vision::vision_mode_name(ar.vision_encoder_->placement().effective_mode));
        jw.key("vision_vram_layers").value(ar.vision_encoder_->placement().vram_layers);
        jw.key("vision_total_layers").value(ar.vision_encoder_->placement().total_layers);
      }
      jw.key("spec_window").value(ar.cfg_.default_spec_window);
      jw.key("batch_spec_m_cap").value(ar.cfg_.batch_spec_m_cap);
      jw.key("dflash_slots").value(ar.dflash_drafter_ ? ar.dflash_drafter_->max_slots() : 0);
      jw.key("max_context").value(ar.cfg_.max_context);
      jw.key("default_max_tokens").value(resolve_default_max_tokens());
      jw.key("max_slots").value(ar.target_.max_slots());
      jw.key("active_slots").value(ar.active_slot_count_.load(std::memory_order_acquire));
      jw.key("pending_requests").value(ar.pending_req_count_.load(std::memory_order_acquire));
      jw.key("tp_world").value(ar.target_.tp_world());
      jw.key("tp_p2p").value(ar.target_.tp_p2p_active());
      jw.key("tp_nvlink").value(ar.target_.split_plan().tp_nvlink);
      jw.key("kv_format").value(kv_format_name(ar.target_.kv_format()));
      jw.key("kv_mode").value(kv_format_name(ar.target_.kv_format()));
      jw.key("router_mode").value(cfg_.router_mode);
      jw.key("kv_pool").begin_object();
      jw.key("block_size").value(kps.block_size);
      jw.key("total_blocks").value(kps.total_blocks);
      jw.key("allocated_blocks").value(kps.allocated_blocks);
      jw.key("shared_blocks").value(kps.shared_blocks);
      jw.key("cached_free_blocks").value(kps.cached_free_blocks);
      jw.key("prefix_hit_blocks").value(kps.prefix_hit_blocks);
      jw.key("prefix_miss_blocks").value(kps.prefix_miss_blocks);
      jw.end_object();
      jw.end_object();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin,
                         /*head_only=*/(req.method == "HEAD"), ka);
      return ka;
    }

    if (req.method == "GET" && req.path == "/props") {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("total_slots").value(active_rt_ ? active_rt_->target_.max_slots() : 0);
      jw.key("model_alias").value(active_rt_ ? active_rt_->cfg_.model_id : (loading_ ? loading_model_ : cfg_.model_id));
      jw.key("model_path").value(active_rt_ ? active_rt_->rt.model_id : "");
      jw.key("n_ctx").value(active_rt_ ? active_rt_->cfg_.max_context : cfg_.max_context);
      jw.key("kv_format").value(active_rt_ ? kv_format_name(active_rt_->target_.kv_format()) : "unloaded");
      jw.key("dflash").value(active_rt_ && active_rt_->dflash_drafter_ != nullptr);
      jw.key("router_mode").value(cfg_.router_mode);
      jw.key("loaded").value(active_rt_ != nullptr);
      jw.key("default_generation_settings").begin_object();
      jw.key("n_ctx").value(active_rt_ ? active_rt_->cfg_.max_context : cfg_.max_context);
      jw.key("n_predict").value(resolve_default_max_tokens());
      jw.key("spec_window").value(active_rt_ ? active_rt_->cfg_.default_spec_window : cfg_.default_spec_window);
      jw.key("temperature").value(0.0);
      jw.end_object();
      jw.key("modalities").begin_object();
      jw.key("vision").value(active_rt_ && active_rt_->vision_encoder_ != nullptr);
      jw.key("audio").value(false);
      jw.end_object();
      jw.end_object();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
      return ka;
    }

    if (req.method == "GET" && (req.path == "/slots" || req.path == "/v1/slots")) {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      if (!active_rt_) {
        vx::JsonWriter jw;
        jw.begin_object();
        jw.key("max_slots").value(0);
        jw.key("active_slots").value(0);
        jw.key("pending_requests").value(0);
        jw.key("kv_format").value("unloaded");
        jw.key("kv_pool").begin_object();
        jw.key("block_size").value(engine::kKvPageSize);
        jw.key("total_blocks").value(0);
        jw.key("allocated_blocks").value(0);
        jw.key("shared_blocks").value(0);
        jw.key("cached_free_blocks").value(0);
        jw.key("total_token_capacity").value(0);
        jw.key("active_tokens").value(0);
        jw.end_object();
        jw.key("slots").begin_array().end_array();
        jw.end_object();
        send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
        return ka;
      }
      const ActiveRuntime& ar = *active_rt_;
      std::vector<SlotSnapshot> snap;
      engine::KvPoolStats kps;
      {
        std::lock_guard<std::mutex> slk(ar.slots_snap_mu_);
        snap = ar.slots_snap_;
        kps = ar.kv_pool_snap_;
      }
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("max_slots").value(ar.target_.max_slots());
      jw.key("active_slots").value(ar.active_slot_count_.load(std::memory_order_acquire));
      jw.key("pending_requests").value(ar.pending_req_count_.load(std::memory_order_acquire));
      jw.key("kv_format").value(kv_format_name(ar.target_.kv_format()));
      jw.key("kv_pool").begin_object();
      jw.key("block_size").value(kps.block_size);
      jw.key("total_blocks").value(kps.total_blocks);
      jw.key("allocated_blocks").value(kps.allocated_blocks);
      jw.key("shared_blocks").value(kps.shared_blocks);
      jw.key("cached_free_blocks").value(kps.cached_free_blocks);
      jw.key("total_token_capacity").value(kps.total_token_capacity);
      jw.key("active_tokens").value(kps.active_tokens);
      jw.key("prefix_hit_blocks").value(kps.prefix_hit_blocks);
      jw.key("prefix_miss_blocks").value(kps.prefix_miss_blocks);
      jw.end_object();
      jw.key("slots").begin_array();
      for (const auto& s : snap) {
        jw.begin_object();
        jw.key("id").value(s.id);
        jw.key("state").value(s.state);
        jw.key("req_id").value(s.req_id);
        jw.key("seq_len").value(s.seq_len);
        jw.key("n_decoded").value(s.n_decoded);
        jw.key("cached_tokens").value(s.cached_tokens);
        jw.end_object();
      }
      jw.end_array();
      jw.end_object();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
      return ka;
    }

    if (req.method == "GET" && (req.path == "/metrics" || req.path == "/v1/metrics")) {
      std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
      engine::KvPoolStats kps{};
      int active_slots_v = 0;
      int max_slots_v = 0;
      int df_slots_v = 0;
      int pending_v = 0;
      if (active_rt_) {
        const ActiveRuntime& ar = *active_rt_;
        {
          std::lock_guard<std::mutex> slk(ar.slots_snap_mu_);
          kps = ar.kv_pool_snap_;
        }
        active_slots_v = ar.active_slot_count_.load(std::memory_order_acquire);
        max_slots_v = ar.target_.max_slots();
        df_slots_v = ar.dflash_drafter_ ? ar.dflash_drafter_->max_slots() : 0;
        pending_v = ar.pending_req_count_.load(std::memory_order_acquire);
      }
      std::string out;
      out.reserve(2048);
      auto add_metric = [&](const char* name, const char* type, const char* help, uint64_t val) {
        out += "# HELP "; out += name; out += " "; out += help; out += "\n";
        out += "# TYPE "; out += name; out += " "; out += type; out += "\n";
        out += name; out += " "; out += std::to_string(val); out += "\n";
      };
      add_metric("vxd_requests_total", "counter", "Total inference requests received",
                 total_requests_.load(std::memory_order_relaxed));
      add_metric("vxd_requests_completed_total", "counter", "Total inference requests completed",
                 completed_requests_.load(std::memory_order_relaxed));
      add_metric("vxd_requests_failed_total", "counter", "Total inference requests failed",
                 failed_requests_.load(std::memory_order_relaxed));
      add_metric("vxd_active_slots", "gauge", "Currently active KV batch slots",
                 static_cast<uint64_t>(std::max(0, active_slots_v)));
      add_metric("vxd_max_slots", "gauge", "Configured maximum concurrent KV batch slots",
                 static_cast<uint64_t>(std::max(0, max_slots_v)));
      add_metric("vxd_dflash_slots", "gauge", "Configured Multi-Slot Batched DFlash-2 KV slots",
                 static_cast<uint64_t>(std::max(0, df_slots_v)));
      add_metric("vxd_batch_spec_m_cap", "gauge", "Maximum flattened verification tokens per batched step",
                 static_cast<uint64_t>(std::max(1, cfg_.batch_spec_m_cap)));
      add_metric("vxd_pending_requests", "gauge", "Requests waiting in scheduler queue",
                 static_cast<uint64_t>(std::max(0, pending_v)));
      add_metric("vxd_prompt_tokens_total", "counter", "Total prompt tokens processed",
                 total_prompt_tokens_.load(std::memory_order_relaxed));
      add_metric("vxd_cached_prompt_tokens_total", "counter", "Total prompt tokens reused via KV prefix cache",
                 total_cached_prompt_tokens_.load(std::memory_order_relaxed));
      add_metric("vxd_generated_tokens_total", "counter", "Total completion tokens generated",
                 total_generated_tokens_.load(std::memory_order_relaxed));
      add_metric("vxd_kv_pool_blocks_total", "gauge", "Total physical Paged KV cache blocks",
                 static_cast<uint64_t>(std::max(0, kps.total_blocks)));
      add_metric("vxd_kv_pool_blocks_allocated", "gauge", "Physical Paged KV blocks with ref_count > 0",
                 static_cast<uint64_t>(std::max(0, kps.allocated_blocks)));
      add_metric("vxd_kv_pool_blocks_shared", "gauge", "Physical Paged KV blocks shared across multiple slots",
                 static_cast<uint64_t>(std::max(0, kps.shared_blocks)));
      add_metric("vxd_kv_pool_blocks_cached_free", "gauge", "Finalized zero-ref Paged KV prefix cache blocks",
                 static_cast<uint64_t>(std::max(0, kps.cached_free_blocks)));
      add_metric("vxd_kv_prefix_hit_blocks_total", "counter", "Total Paged KV prefix block cache hits",
                 kps.prefix_hit_blocks);
      add_metric("vxd_kv_prefix_miss_blocks_total", "counter", "Total Paged KV prefix block cache misses",
                 kps.prefix_miss_blocks);
      send_http_response(csock, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", out, cors_origin, false, ka);
      return ka;
    }

    auto write_model_obj = [&](vx::JsonWriter& jw, const ModelCatalogInfo& m) {
      jw.begin_object();
      jw.key("id").value(m.id);
      jw.key("object").value("model");
      jw.key("created").value(server_start_unix_);
      jw.key("owned_by").value("voltaxceed-dense");
      jw.key("context_length").value(m.context_length);
      jw.key("max_model_len").value(m.context_length);
      if (!m.family.empty()) jw.key("family").value(m.family);
      if (!m.quant.empty()) jw.key("quantization").value(m.quant);
      jw.key("loaded").value(m.loaded);
      jw.key("capabilities").begin_object();
      jw.key("vision").value(m.has_vision);
      jw.key("tools").value(m.has_tools);
      jw.key("thinking").value(m.has_thinking);
      jw.key("structured_outputs").value(true);
      jw.key("dflash").value(m.has_drafter);
      jw.end_object();
      jw.end_object();
    };

    if (req.method == "GET" && req.path == "/v1/models") {
      std::vector<ModelCatalogInfo> cat;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        cat = snapshot_catalog_unlocked();
      }
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("object").value("list");
      jw.key("data").begin_array();
      for (const auto& m : cat) write_model_obj(jw, m);
      jw.end_array();
      jw.end_object();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
      return ka;
    }

    if (req.method == "POST" && req.path == "/v1/models/load") {
      JsonValue lbody;
      try {
        lbody = JsonValue::parse(req.body);
      } catch (const std::exception& e) {
        send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(), cors_origin, ka);
        return ka;
      }
      const std::string target_id = lbody.find("model") ? lbody.find("model")->as_string() : "";
      if (target_id.empty()) {
        send_json_error(csock, 400, "Bad Request", "POST /v1/models/load requires 'model'", cors_origin, ka);
        return ka;
      }
      int load_http = 503;
      std::string load_err;
      if (!ensure_model_loaded(target_id, /*strict_model_match=*/true, load_http, load_err)) {
        send_json_error(csock, load_http, load_http == 404 ? "Not Found" : "Service Unavailable",
                        load_err, cors_origin, ka);
        return ka;
      }
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("status").value("loaded");
      jw.key("model").value(target_id);
      jw.end_object();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
      return ka;
    }

    if (req.method == "POST" && req.path == "/v1/models/unload") {
      std::lock_guard<std::mutex> slk(swap_mu_);
      if (!model_loader_) {
        send_json_error(csock, 400, "Bad Request",
                        "Cannot unload model: server has no model loader configured to reload it",
                        cors_origin, ka);
        return ka;
      }
      unload_runtime();
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("status").value("unloaded");
      jw.end_object();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
      return ka;
    }

    if (req.method == "GET" && req.path.starts_with("/v1/models/") && req.path.size() > 11u) {
      const std::string_view raw_id = std::string_view(req.path).substr(11);
      std::string req_id;
      if (!percent_decode_uri_segment(raw_id, req_id)) {
        send_json_error(csock, 400, "Bad Request", "Malformed percent-encoding in model ID", cors_origin, ka);
        return ka;
      }
      std::vector<ModelCatalogInfo> cat;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        cat = snapshot_catalog_unlocked();
      }
      for (const auto& m : cat) {
        if (m.id == req_id) {
          vx::JsonWriter jw;
          write_model_obj(jw, m);
          send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
          return ka;
        }
      }
      send_json_error(csock, 404, "Not Found", "Model not found: " + req_id, cors_origin, ka);
      return ka;
    }

    // --- Ollama Metadata & Lifecycle Discovery Endpoints ---
    if (req.method == "GET" && req.path == "/api/version") {
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", R"({"version":"0.2.0"})",
                         cors_origin, false, ka);
      return ka;
    }
    if (req.method == "GET" && req.path == "/api/tags") {
      std::vector<ModelCatalogInfo> cat;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        cat = snapshot_catalog_unlocked();
      }
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", format_ollama_tags_json(cat),
                         cors_origin, false, ka);
      return ka;
    }
    if (req.method == "GET" && req.path == "/api/ps") {
      std::vector<ModelCatalogInfo> cat;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        cat = snapshot_catalog_unlocked();
      }
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", format_ollama_ps_json(cat),
                         cors_origin, false, ka);
      return ka;
    }
    if (req.method == "POST" && req.path == "/api/show") {
      JsonValue sbody;
      try {
        sbody = JsonValue::parse(req.body);
      } catch (const std::exception& e) {
        send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON: ") + e.what(), cors_origin, ka);
        return ka;
      }
      std::string want_name = sbody.find("model") ? sbody.find("model")->as_string() : "";
      if (want_name.empty() && sbody.find("name")) want_name = sbody.find("name")->as_string();
      std::vector<ModelCatalogInfo> cat;
      {
        std::shared_lock<std::shared_mutex> rlk(runtime_mu_);
        cat = snapshot_catalog_unlocked();
      }
      const ModelCatalogInfo* found = resolve_ollama_show_model(cat, want_name);
      if (!found) {
        send_json_error(csock, 404, "Not Found", "Model not found: " + want_name, cors_origin, ka);
        return ka;
      }
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", format_ollama_show_json(*found),
                         cors_origin, false, ka);
      return ka;
    }

    // --- OpenAI Responses State Lookup & Delete (`GET/DELETE /v1/responses/{id}`) ---
    if (req.method == "GET" && req.path.starts_with("/v1/responses/") && req.path.size() > 14u) {
      std::string resp_id;
      if (!percent_decode_uri_segment(std::string_view(req.path).substr(14), resp_id)) {
        send_json_error(csock, 400, "Bad Request", "Malformed response ID", cors_origin, ka);
        return ka;
      }
      StoredResponseRecord rec;
      if (!response_store_ || !response_store_->get(resp_id, rec)) {
        send_json_error(csock, 404, "Not Found", "Response not found: " + resp_id, cors_origin, ka);
        return ka;
      }
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", rec.response_json, cors_origin, false, ka);
      return ka;
    }
    if (req.method == "DELETE" && req.path.starts_with("/v1/responses/") && req.path.size() > 14u) {
      std::string resp_id;
      if (!percent_decode_uri_segment(std::string_view(req.path).substr(14), resp_id)) {
        send_json_error(csock, 400, "Bad Request", "Malformed response ID", cors_origin, ka);
        return ka;
      }
      if (!response_store_ || !response_store_->erase(resp_id)) {
        send_json_error(csock, 404, "Not Found", "Response not found: " + resp_id, cors_origin, ka);
        return ka;
      }
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("id").value(resp_id);
      jw.key("object").value("response.deleted");
      jw.key("deleted").value(true);
      jw.end_object();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
      return ka;
    }

    const bool is_tokenize_ep = (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize"));
    const bool is_detokenize_ep = (req.method == "POST" && (req.path == "/detokenize" || req.path == "/v1/detokenize"));
    const bool is_embeddings_ep = (req.method == "POST" && (req.path == "/v1/embeddings" || req.path == "/embeddings"));
    const bool is_completions_ep = (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions"));
    const bool is_chat_ep = (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions"));
    const bool is_anthropic_ep = (req.method == "POST" && req.path == "/v1/messages");
    const bool is_anthropic_count_ep = (req.method == "POST" && req.path == "/v1/messages/count_tokens");
    const bool is_responses_ep = (req.method == "POST" && (req.path == "/v1/responses" || req.path == "/responses"));
    const bool is_ollama_chat_ep = (req.method == "POST" && req.path == "/api/chat");
    const bool is_ollama_gen_ep = (req.method == "POST" && req.path == "/api/generate");
    if (!is_chat_ep && !is_completions_ep && !is_tokenize_ep && !is_detokenize_ep && !is_embeddings_ep &&
        !is_anthropic_ep && !is_anthropic_count_ep && !is_responses_ep && !is_ollama_chat_ep && !is_ollama_gen_ep) {
      send_json_error(csock, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path, cors_origin, ka);
      return ka;
    }

    JsonValue body;
    try {
      body = JsonValue::parse(req.body);
    } catch (const std::exception& e) {
      send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(), cors_origin, ka);
      return ka;
    }
    if (!body.is_object()) {
      send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object", cors_origin, ka);
      return ka;
    }

    const std::string requested_model = body.find("model") ? body.find("model")->as_string() : "";
    RuntimeLease lease;
    int lease_http = 503;
    std::string load_err;
    if (!acquire_runtime_lease(requested_model, /*strict_model_match=*/cfg_.router_mode, lease, lease_http, load_err)) {
      send_json_error(csock, lease_http, lease_http == 404 ? "Not Found" : "Service Unavailable",
                      load_err, cors_origin, ka);
      return ka;
    }
    ActiveRuntime& ar = *lease.rt;

    // =========================================================================
    // Anthropic Messages API: `POST /v1/messages/count_tokens` & `POST /v1/messages`
    // =========================================================================
    if (is_anthropic_count_ep) {
      CanonicalChatInput cin;
      std::string perr;
      if (!parse_anthropic_messages_request(body, resolve_default_max_tokens(), cin, perr)) {
        send_json_error(csock, 400, "Bad Request", perr, cors_origin, ka);
        return ka;
      }
      PreparedCanonicalPrompt prep;
      int err_http = 400;
      std::string err_msg;
      if (!prepare_canonical_prompt(ar, cin, prep, err_http, err_msg)) {
        send_json_error(csock, err_http > 0 ? err_http : 400,
                        err_http >= 500 ? "Internal Server Error" : "Bad Request", err_msg, cors_origin, ka);
        return ka;
      }
      int64_t total_input_tokens = static_cast<int64_t>(prep.raw_prompt_ids.size());
      if (!prep.raw_img_buffers.empty() && ar.vision_encoder_) {
        try {
          const auto& vspec = ar.vision_encoder_->spec();
          const int factor = std::max(1, vspec.patch_size * vspec.merge_size);
          std::vector<vision::VisionEncodeResult> img_stubs;
          img_stubs.reserve(prep.raw_img_buffers.size());
          for (const auto& buf : prep.raw_img_buffers) {
            const auto rgb = vision::decode_image_bytes(buf);
            const auto [rh, rw] = vision::smart_resize_muse(rgb.height, rgb.width, factor, vspec.max_image_tokens);
            vision::VisionEncodeResult stub;
            stub.grid_h = rh / std::max(1, vspec.patch_size);
            stub.grid_w = rw / std::max(1, vspec.patch_size);
            stub.num_patches = stub.grid_h * stub.grid_w;
            stub.num_merged_tokens = stub.num_patches / std::max(1, vspec.merge_size * vspec.merge_size);
            img_stubs.push_back(std::move(stub));
          }
          std::vector<int32_t> expanded_ids;
          std::vector<engine::MultimodalEmbedSpan> dummy_spans;
          expand_vision_placeholders(prep.raw_prompt_ids, img_stubs, vspec, expanded_ids, dummy_spans);
          total_input_tokens = static_cast<int64_t>(expanded_ids.size());
        } catch (const std::exception& e) {
          send_json_error(csock, 400, "Bad Request", std::string("Vision token count failed: ") + e.what(),
                          cors_origin, ka);
          return ka;
        }
      }
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("input_tokens").value(total_input_tokens);
      jw.end_object();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
      return ka;
    }

    if (is_anthropic_ep) {
      CanonicalChatInput cin;
      std::string perr;
      if (!parse_anthropic_messages_request(body, resolve_default_max_tokens(), cin, perr)) {
        send_json_error(csock, 400, "Bad Request", perr, cors_origin, ka);
        return ka;
      }
      const std::string msg_id = "msg_vxd_" + std::to_string(req_seq_.fetch_add(1, std::memory_order_relaxed) + 1);
      const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

      if (cin.stream) {
        bool hdrs_sent = false;
        int stream_input_tokens = 0;
        int stream_cached_tokens = 0;
        std::unique_ptr<AnthropicSseFormatter> fmt;
        auto ensure_started = [&]() -> bool {
          if (!hdrs_sent) {
            hdrs_sent = true;
            fmt = std::make_unique<AnthropicSseFormatter>(
                msg_id, ar.cfg_.model_id, stream_input_tokens, stream_cached_tokens);
            if (!send_all(csock, build_sse_http_headers(cors_origin, fmt->emit_start()))) return false;
          }
          return true;
        };
        CanonicalChatOutcome outcome;
        int err_http = 0;
        std::string err_msg;
        const bool ok = run_canonical_chat(
            ar, cin, sock_handle, msg_id, created_ts,
            [&](std::string_view c_delta, std::string_view r_delta, const ToolCall* tc_opt) -> bool {
              if (!ensure_started()) return false;
              std::string chunk;
              if (!r_delta.empty()) chunk += fmt->emit_thinking_delta(r_delta);
              if (!c_delta.empty()) chunk += fmt->emit_text_delta(c_delta);
              if (tc_opt) chunk += fmt->emit_tool_call(*tc_opt);
              return chunk.empty() || send_all(csock, chunk);
            },
            outcome, err_http, err_msg,
            [&](int prompt_tokens, int cached_prompt_tokens) -> bool {
              // P1-7: Record prompt token counts on Start WITHOUT committing HTTP 200 headers yet;
              // send `HTTP 200` + `message_start` lazily on the first actual delta or normal completion
              // so pre-delta inference/OOM errors still return a proper JSON HTTP error!
              stream_input_tokens = prompt_tokens;
              stream_cached_tokens = cached_prompt_tokens;
              return true;
            });
        if (!ok) {
          if (err_http != 499) {
            if (!hdrs_sent) {
              send_json_error(csock, err_http > 0 ? err_http : 500,
                              err_http >= 500 ? "Internal Server Error" : "Bad Request", err_msg, cors_origin, false);
            } else if (fmt) {
              const std::string_view etype = (err_http >= 500 || err_http <= 0) ? "api_error" : "invalid_request_error";
              (void)send_all(csock, fmt->emit_error(etype, err_msg.empty() ? "Stream aborted due to server error" : err_msg));
            }
          }
          return false;
        }
        if (!hdrs_sent) {
          stream_input_tokens = outcome.prompt_tokens;
          stream_cached_tokens = outcome.cached_prompt_tokens;
        }
        if (ensure_started()) {
          (void)send_all(csock, fmt->emit_finish(outcome.stop_reason, outcome.completion_tokens,
                                                 outcome.matched_stop_seq));
        }
        return false;
      }

      CanonicalChatOutcome outcome;
      int err_http = 0;
      std::string err_msg;
      if (!run_canonical_chat(ar, cin, sock_handle, msg_id, created_ts, {}, outcome, err_http, err_msg)) {
        if (err_http != 499) {
          send_json_error(csock, err_http > 0 ? err_http : 500,
                          err_http >= 500 ? "Internal Server Error" : "Bad Request", err_msg, cors_origin, ka);
        }
        return err_http != 499 && ka;
      }
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8",
                         format_anthropic_message_response(outcome), cors_origin, false, ka);
      return ka;
    }

    // =========================================================================
    // OpenAI Responses API: `POST /v1/responses`
    // =========================================================================
    if (is_responses_ep) {
      CanonicalChatInput cin;
      int perr_code = 400;
      std::string perr;
      if (!parse_openai_responses_request(body, *response_store_, resolve_default_max_tokens(), cin, perr_code, perr)) {
        send_json_error(csock, perr_code, perr_code == 404 ? "Not Found" : "Bad Request", perr, cors_origin, ka);
        return ka;
      }
      const std::string resp_id = "resp_vxd_" + std::to_string(req_seq_.fetch_add(1, std::memory_order_relaxed) + 1);
      const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

      auto save_state = [&](const CanonicalChatOutcome& outcome, const std::string& resp_json) {
        if (!cin.store_response || !response_store_) return;
        StoredResponseRecord rec;
        rec.response_id = resp_id;
        rec.model = outcome.model;
        rec.conversation = cin.messages;
        ChatMessage am;
        am.role = "assistant";
        am.content = outcome.content;
        am.reasoning_content = outcome.reasoning;
        am.tool_calls = outcome.tool_calls;
        rec.conversation.push_back(std::move(am));
        rec.response_json = resp_json;
        response_store_->put(std::move(rec));
      };

      if (cin.stream) {
        bool hdrs_sent = false;
        std::unique_ptr<ResponsesSseFormatter> fmt;
        auto ensure_started = [&]() -> bool {
          if (!hdrs_sent) {
            hdrs_sent = true;
            fmt = std::make_unique<ResponsesSseFormatter>(resp_id, ar.cfg_.model_id, created_ts);
            if (!send_all(csock, build_sse_http_headers(cors_origin, fmt->emit_start()))) return false;
          }
          return true;
        };
        CanonicalChatOutcome outcome;
        int err_http = 0;
        std::string err_msg;
        const bool ok = run_canonical_chat(
            ar, cin, sock_handle, resp_id, created_ts,
            [&](std::string_view c_delta, std::string_view r_delta, const ToolCall* tc_opt) -> bool {
              if (!ensure_started()) return false;
              std::string chunk;
              if (!r_delta.empty()) chunk += fmt->emit_reasoning_delta(r_delta);
              if (!c_delta.empty()) chunk += fmt->emit_text_delta(c_delta);
              if (tc_opt) chunk += fmt->emit_tool_call(*tc_opt);
              return chunk.empty() || send_all(csock, chunk);
            },
            outcome, err_http, err_msg);
        if (!ok) {
          if (!hdrs_sent && err_http != 499) {
            send_json_error(csock, err_http > 0 ? err_http : 500,
                            err_http >= 500 ? "Internal Server Error" : "Bad Request", err_msg, cors_origin, false);
          }
          return false;
        }
        if (ensure_started()) {
          std::string final_resp_json;
          const std::string final_sse = fmt->emit_completed(outcome, &final_resp_json);
          save_state(outcome, final_resp_json);
          (void)send_all(csock, final_sse);
        } else {
          save_state(outcome, format_openai_response_object(outcome));
        }
        return false;
      }

      CanonicalChatOutcome outcome;
      int err_http = 0;
      std::string err_msg;
      if (!run_canonical_chat(ar, cin, sock_handle, resp_id, created_ts, {}, outcome, err_http, err_msg)) {
        if (err_http != 499) {
          send_json_error(csock, err_http > 0 ? err_http : 500,
                          err_http >= 500 ? "Internal Server Error" : "Bad Request", err_msg, cors_origin, ka);
        }
        return err_http != 499 && ka;
      }
      const std::string resp_json = format_openai_response_object(outcome);
      save_state(outcome, resp_json);
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", resp_json, cors_origin, false, ka);
      return ka;
    }

    // =========================================================================
    // Ollama Compatibility API: `POST /api/chat` & `POST /api/generate`
    // =========================================================================
    if (is_ollama_chat_ep || is_ollama_gen_ep) {
      CanonicalChatInput cin;
      std::string perr;
      const bool parsed = is_ollama_chat_ep
                              ? parse_ollama_chat_request(body, resolve_default_max_tokens(), cin, perr)
                              : parse_ollama_generate_request(body, resolve_default_max_tokens(), cin, perr);
      if (!parsed) {
        send_json_error(csock, 400, "Bad Request", perr, cors_origin, ka);
        return ka;
      }
      const std::string req_id = "ollama_vxd_" + std::to_string(req_seq_.fetch_add(1, std::memory_order_relaxed) + 1);
      const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

      if (cin.stream) {
        bool hdrs_sent = false;
        auto ensure_started = [&]() -> bool {
          if (!hdrs_sent) {
            hdrs_sent = true;
            if (!send_all(csock, build_ndjson_http_headers(cors_origin))) return false;
          }
          return true;
        };
        CanonicalChatOutcome outcome;
        int err_http = 0;
        std::string err_msg;
        const bool ok = run_canonical_chat(
            ar, cin, sock_handle, req_id, created_ts,
            [&](std::string_view c_delta, std::string_view r_delta, const ToolCall* tc_opt) -> bool {
              if (!ensure_started()) return false;
              std::vector<ToolCall> tcs;
              if (tc_opt) tcs.push_back(*tc_opt);
              const std::string line =
                  is_ollama_chat_ep
                      ? format_ollama_chat_chunk_ndjson(ar.cfg_.model_id, c_delta, r_delta, tcs, /*done=*/false)
                      : format_ollama_generate_chunk_ndjson(ar.cfg_.model_id, c_delta, r_delta, /*done=*/false);
              return send_all(csock, line);
            },
            outcome, err_http, err_msg);
        if (!ok) {
          if (!hdrs_sent && err_http != 499) {
            send_json_error(csock, err_http > 0 ? err_http : 500,
                            err_http >= 500 ? "Internal Server Error" : "Bad Request", err_msg, cors_origin, false);
          }
          return false;
        }
        if (ensure_started()) {
          const std::string final_line =
              is_ollama_chat_ep
                  ? format_ollama_chat_chunk_ndjson(ar.cfg_.model_id, "", "", {}, /*done=*/true, &outcome)
                  : format_ollama_generate_chunk_ndjson(ar.cfg_.model_id, "", "", /*done=*/true, &outcome);
          (void)send_all(csock, final_line);
        }
        return false;
      }

      CanonicalChatOutcome outcome;
      int err_http = 0;
      std::string err_msg;
      if (!run_canonical_chat(ar, cin, sock_handle, req_id, created_ts, {}, outcome, err_http, err_msg)) {
        if (err_http != 499) {
          send_json_error(csock, err_http > 0 ? err_http : 500,
                          err_http >= 500 ? "Internal Server Error" : "Bad Request", err_msg, cors_origin, ka);
        }
        return err_http != 499 && ka;
      }
      std::string resp_body =
          is_ollama_chat_ep
              ? format_ollama_chat_chunk_ndjson(ar.cfg_.model_id, outcome.content, outcome.reasoning,
                                                outcome.tool_calls, /*done=*/true, &outcome)
              : format_ollama_generate_chunk_ndjson(ar.cfg_.model_id, outcome.content, outcome.reasoning,
                                                    /*done=*/true, &outcome);
      if (!resp_body.empty() && resp_body.back() == '\n') resp_body.pop_back();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", resp_body, cors_origin, false, ka);
      return ka;
    }

    // =========================================================================
    // Utility Endpoint: `POST /tokenize`
    // =========================================================================
    if (is_tokenize_ep) {
      const JsonValue* cv = body.find("content");
      if (!cv) cv = body.find("text");
      if (!cv || !cv->is_string()) {
        send_json_error(csock, 400, "Bad Request", "POST /tokenize requires a string 'content' or 'text'", cors_origin, ka);
        return ka;
      }
      const bool add_special = body.find("add_special") ? body.find("add_special")->as_bool(false) : false;
      const bool parse_special = body.find("parse_special") ? body.find("parse_special")->as_bool(false) : false;
      const auto ids = ar.tok_.encode(cv->str, add_special, parse_special);
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("tokens").begin_array();
      for (int32_t id : ids) jw.value(id);
      jw.end_array();
      jw.key("count").value(static_cast<int64_t>(ids.size()));
      jw.end_object();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
      return ka;
    }

    // =========================================================================
    // Utility Endpoint: `POST /detokenize`
    // =========================================================================
    if (is_detokenize_ep) {
      const JsonValue* tv = body.find("tokens");
      if (!tv || !tv->is_array()) {
        send_json_error(csock, 400, "Bad Request", "POST /detokenize requires an integer array 'tokens'", cors_origin, ka);
        return ka;
      }
      std::vector<int32_t> ids;
      ids.reserve(tv->arr.size());
      const int V = ar.target_.spec().n_vocab;
      for (const auto& elem : tv->arr) {
        if (!elem.is_number() || !std::isfinite(elem.num) || std::floor(elem.num) != elem.num) {
          send_json_error(csock, 400, "Bad Request", "'tokens' elements must be integers", cors_origin, ka);
          return ka;
        }
        const int64_t id64 = static_cast<int64_t>(elem.num);
        if (id64 < 0 || id64 >= V) {
          send_json_error(csock, 400, "Bad Request", "Token ID out of vocabulary range", cors_origin, ka);
          return ka;
        }
        ids.push_back(static_cast<int32_t>(id64));
      }
      const bool skip_special = body.find("skip_special") ? body.find("skip_special")->as_bool(false) : false;
      const std::string text = ar.tok_.decode(ids, skip_special);
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("content").value(text);
      jw.end_object();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
      return ka;
    }

    // =========================================================================
    // OpenAI Embeddings Endpoint: `POST /v1/embeddings`
    // =========================================================================
    if (is_embeddings_ep) {
      const JsonValue* iv = body.find("input");
      if (!iv || iv->is_null()) {
        send_json_error(csock, 400, "Bad Request", "POST /v1/embeddings requires 'input'", cors_origin, ka);
        return ka;
      }
      const int V = ar.target_.spec().n_vocab;
      std::vector<std::vector<int32_t>> token_seqs;
      auto push_text = [&](const std::string& s) -> bool {
        auto ids = ar.tok_.encode(s, /*add_bos_override=*/false, /*parse_special=*/false);
        if (ids.empty()) {
          send_json_error(csock, 400, "Bad Request", "Embedding input encoded to 0 tokens", cors_origin, ka);
          return false;
        }
        if (static_cast<int>(ids.size()) > ar.cfg_.max_context) {
          send_json_error(csock, 400, "Bad Request",
                          "Embedding input length (" + std::to_string(ids.size()) + ") exceeds --ctx " +
                              std::to_string(ar.cfg_.max_context),
                          cors_origin, ka);
          return false;
        }
        token_seqs.push_back(std::move(ids));
        return true;
      };
      auto push_int_arr = [&](const std::vector<JsonValue>& arr) -> bool {
        if (arr.empty()) {
          send_json_error(csock, 400, "Bad Request", "Embedding token-ID array must not be empty", cors_origin, ka);
          return false;
        }
        if (static_cast<int>(arr.size()) > ar.cfg_.max_context) {
          send_json_error(csock, 400, "Bad Request", "Embedding input exceeds --ctx", cors_origin, ka);
          return false;
        }
        std::vector<int32_t> ids;
        ids.reserve(arr.size());
        for (const auto& e : arr) {
          if (!e.is_number() || !std::isfinite(e.num) || std::floor(e.num) != e.num) {
            send_json_error(csock, 400, "Bad Request", "Embedding token-ID array must contain integers", cors_origin, ka);
            return false;
          }
          const int64_t id64 = static_cast<int64_t>(e.num);
          if (id64 < 0 || id64 >= V) {
            send_json_error(csock, 400, "Bad Request", "Embedding token ID out of range", cors_origin, ka);
            return false;
          }
          ids.push_back(static_cast<int32_t>(id64));
        }
        token_seqs.push_back(std::move(ids));
        return true;
      };

      constexpr size_t kMaxEmbedInputs = 64;
      if (iv->is_string()) {
        if (!push_text(iv->str)) return ka;
      } else if (iv->is_array() && !iv->arr.empty()) {
        if (iv->arr[0].is_string()) {
          if (iv->arr.size() > kMaxEmbedInputs) {
            send_json_error(csock, 400, "Bad Request", "Too many embedding inputs (max 64)", cors_origin, ka);
            return ka;
          }
          for (const auto& el : iv->arr) {
            if (!el.is_string()) {
              send_json_error(csock, 400, "Bad Request", "Mixed types in embeddings 'input' array", cors_origin, ka);
              return ka;
            }
            if (!push_text(el.str)) return ka;
          }
        } else if (iv->arr[0].is_number()) {
          if (!push_int_arr(iv->arr)) return ka;
        } else if (iv->arr[0].is_array()) {
          if (iv->arr.size() > kMaxEmbedInputs) {
            send_json_error(csock, 400, "Bad Request", "Too many embedding inputs (max 64)", cors_origin, ka);
            return ka;
          }
          for (const auto& el : iv->arr) {
            if (!el.is_array() || !push_int_arr(el.arr)) return ka;
          }
        } else {
          send_json_error(csock, 400, "Bad Request", "Unsupported 'input' element type for /v1/embeddings", cors_origin, ka);
          return ka;
        }
      } else {
        send_json_error(csock, 400, "Bad Request", "'input' must be a non-empty string or array", cors_origin, ka);
        return ka;
      }

      std::string enc_fmt = "float";
      if (const JsonValue* ef = body.find("encoding_format"); ef && ef->is_string()) {
        enc_fmt = ef->str;
        if (enc_fmt != "float" && enc_fmt != "base64") {
          send_json_error(csock, 400, "Bad Request", "'encoding_format' must be 'float' or 'base64'", cors_origin, ka);
          return ka;
        }
      }
      bool mean_pool = true;
      if (const JsonValue* pm = body.find("pooling"); pm && pm->is_string()) {
        if (pm->str == "mean") mean_pool = true;
        else if (pm->str == "last") mean_pool = false;
        else {
          send_json_error(csock, 400, "Bad Request", "'pooling' must be 'mean' or 'last'", cors_origin, ka);
          return ka;
        }
      }
      const bool l2_norm = body.find("normalize") ? body.find("normalize")->as_bool(true) : true;

      int64_t total_toks = 0;
      for (const auto& s : token_seqs) total_toks += static_cast<int64_t>(s.size());

      auto er = std::make_shared<EmbeddingRequest>();
      er->inputs = std::move(token_seqs);
      er->mean_pool = mean_pool;
      er->l2_normalize = l2_norm;
      total_requests_.fetch_add(1, std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lk(ar.sched_mu_);
        if (ar.scheduler_stopped_ || ar.stop_requested_.load(std::memory_order_acquire) ||
            stop_requested_.load(std::memory_order_acquire)) {
          send_json_error(csock, 503, "Service Unavailable", "Server shutting down", cors_origin, ka);
          return ka;
        }
        ar.pending_embed_queue_.push_back(er);
        ar.pending_req_count_.store(static_cast<int>(ar.pending_queue_.size() + ar.pending_embed_queue_.size()),
                                    std::memory_order_release);
      }
      ar.sched_cv_.notify_one();

      {
        std::unique_lock<std::mutex> elk(er->mu);
        while (!er->finished) {
          er->cv.wait_for(elk, std::chrono::milliseconds(50), [&]() { return er->finished; });
          if (!er->finished && is_client_socket_disconnected(csock)) {
            er->cancelled.store(true, std::memory_order_release);
            return false;
          }
        }
      }
      if (er->error_status != 0) {
        const std::string_view st_txt = er->error_status_text.empty() ? "Internal Server Error" : std::string_view(er->error_status_text);
        const std::string_view st_msg = er->error_msg.empty() ? "Scheduler fatal error" : std::string_view(er->error_msg);
        send_json_error(csock, er->error_status, st_txt, st_msg, cors_origin, ka);
        return ka;
      }

      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("object").value("list");
      jw.key("data").begin_array();
      for (size_t i = 0; i < er->embeddings_out.size(); ++i) {
        const auto& vec = er->embeddings_out[i];
        jw.begin_object();
        jw.key("object").value("embedding");
        jw.key("index").value(static_cast<int64_t>(i));
        if (enc_fmt == "base64") {
          const auto bytes = std::span<const uint8_t>(
              reinterpret_cast<const uint8_t*>(vec.data()), vec.size() * sizeof(float));
          jw.key("embedding").value(base64_encode(bytes));
        } else {
          jw.key("embedding").begin_array();
          for (float v : vec) jw.value(static_cast<double>(v));
          jw.end_array();
        }
        jw.end_object();
      }
      jw.end_array();
      jw.key("model").value(ar.cfg_.model_id);
      jw.key("usage").begin_object();
      jw.key("prompt_tokens").value(total_toks);
      jw.key("total_tokens").value(total_toks);
      jw.end_object();
      jw.end_object();
      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin, false, ka);
      return ka;
    }

    // =========================================================================
    // Shared parsing for `/v1/completions` and `/v1/chat/completions`
    // =========================================================================
    const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
    bool include_usage_chunk = false;
    if (const JsonValue* so = body.find("stream_options"); so && so->is_object()) {
      if (const JsonValue* iu = so->find("include_usage")) include_usage_chunk = iu->as_bool(false);
    }

    int n_choices = 1;
    if (const JsonValue* nv = body.find("n"); nv && !nv->is_null()) {
      if (!nv->is_number() || !std::isfinite(nv->num) || std::floor(nv->num) != nv->num ||
          nv->num < 1.0 || nv->num > 16.0) {
        send_json_error(csock, 400, "Bad Request", "'n' must be an integer in [1, 16]", cors_origin, ka);
        return ka;
      }
      n_choices = static_cast<int>(nv->num);
    }

    spec::SpecConfig scfg;
    scfg.window_size = ar.cfg_.default_spec_window;
    int max_tokens = resolve_default_max_tokens();
    std::string param_err;
    if (!parse_sampling_from_json(body, ar.cfg_.max_context, ar.target_.spec().n_vocab, scfg, max_tokens, param_err)) {
      send_json_error(csock, 400, "Bad Request", param_err, cors_origin, ka);
      return ka;
    }
    const std::vector<std::string> stop_seqs = parse_stop_sequences(body);

    // Enqueue 1 or N `BatchRequest` children and pump HTTP/SSE output with immediate client-disconnect cancellation.
    auto submit_and_pump_batch = [&](std::vector<std::shared_ptr<BatchRequest>> children,
                                     const std::string& cmpl_id,
                                     int64_t created_ts,
                                     bool is_chat_req) -> bool {
      if (children.empty()) return ka;
      const bool multi = (children.size() > 1);
      std::shared_ptr<StreamSink> sink;
      if (multi && stream) {
        sink = std::make_shared<StreamSink>();
        sink->total_children = static_cast<int>(children.size());
        for (auto& ch : children) {
          ch->multi_choice = true;
          ch->shared_sink = sink;
        }
      } else if (multi) {
        for (auto& ch : children) ch->multi_choice = true;
      }

      total_requests_.fetch_add(1, std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lk(ar.sched_mu_);
        if (ar.scheduler_stopped_ || ar.stop_requested_.load(std::memory_order_acquire) ||
            stop_requested_.load(std::memory_order_acquire)) {
          send_json_error(csock, 503, "Service Unavailable", "Server shutting down", cors_origin, ka);
          return ka;
        }
        for (auto& ch : children) ar.pending_queue_.push_back(ch);
        ar.pending_req_count_.store(static_cast<int>(ar.pending_queue_.size() + ar.pending_embed_queue_.size()),
                                    std::memory_order_release);
      }
      ar.sched_cv_.notify_one();

      auto cancel_all = [&]() {
        if (sink) sink->cancelled.store(true, std::memory_order_release);
        for (auto& ch : children) ch->cancelled.store(true, std::memory_order_release);
      };

      if (stream && !multi) {
        auto& breq = children[0];
        bool any_frame_sent = false;
        while (true) {
          std::deque<std::string> frames;
          bool done = false;
          int err_status = 0;
          std::string err_text;
          std::string err_msg;
          {
            std::unique_lock<std::mutex> lk(breq->mu);
            while (breq->out_frames.empty() && !breq->finished) {
              breq->cv.wait_for(lk, std::chrono::milliseconds(50),
                                [&]() { return !breq->out_frames.empty() || breq->finished; });
              if (breq->out_frames.empty() && !breq->finished && is_client_socket_disconnected(csock)) {
                cancel_all();
                return false;
              }
            }
            frames.swap(breq->out_frames);
            done = breq->finished;
            if (done && breq->error_status != 0) {
              err_status = breq->error_status;
              err_text = breq->error_status_text;
              err_msg = breq->error_msg;
            }
          }
          for (const auto& frame : frames) {
            if (!send_all(csock, frame)) {
              cancel_all();
              return false;
            }
            any_frame_sent = true;
          }
          if (done) {
            // P1-3: NEVER send an HTTP JSON error response after any SSE header/frame was already written!
            if (err_status != 0 && !any_frame_sent && !breq->sse_headers_pushed.load(std::memory_order_acquire)) {
              const std::string_view st_txt = err_text.empty() ? "Internal Server Error" : std::string_view(err_text);
              const std::string_view st_msg = err_msg.empty() ? "Scheduler fatal error" : std::string_view(err_msg);
              send_json_error(csock, err_status, st_txt, st_msg, cors_origin, false);
            }
            return false;  // SSE always uses `Connection: close`.
          }
        }
      }

      if (stream && multi) {
        while (true) {
          std::deque<std::string> frames;
          bool all_done = false;
          int err_status = 0;
          std::string err_text;
          std::string err_msg;
          bool hdrs_sent = false;
          {
            std::unique_lock<std::mutex> slk(sink->mu);
            while (sink->out_frames.empty() && sink->finished_children < sink->total_children) {
              sink->cv.wait_for(slk, std::chrono::milliseconds(50), [&]() {
                return !sink->out_frames.empty() || sink->finished_children >= sink->total_children;
              });
              if (sink->out_frames.empty() && sink->finished_children < sink->total_children &&
                  is_client_socket_disconnected(csock)) {
                cancel_all();
                return false;
              }
            }
            frames.swap(sink->out_frames);
            all_done = (sink->finished_children >= sink->total_children);
            hdrs_sent = sink->headers_sent;
            if (all_done && sink->first_error_status != 0) {
              err_status = sink->first_error_status;
              err_text = sink->first_error_text;
              err_msg = sink->first_error_msg;
            }
          }
          for (const auto& frame : frames) {
            if (!send_all(csock, frame)) {
              cancel_all();
              return false;
            }
          }
          if (all_done) {
            if (!hdrs_sent && err_status != 0) {
              const std::string_view st_txt = err_text.empty() ? "Internal Server Error" : std::string_view(err_text);
              const std::string_view st_msg = err_msg.empty() ? "Scheduler fatal error" : std::string_view(err_msg);
              send_json_error(csock, err_status, st_txt, st_msg, cors_origin, false);
            }
            return false;
          }
        }
      }

      // Non-streaming wait with immediate client disconnect detection!
      for (auto& ch : children) {
        std::unique_lock<std::mutex> lk(ch->mu);
        while (!ch->finished) {
          ch->cv.wait_for(lk, std::chrono::milliseconds(50), [&]() { return ch->finished; });
          if (!ch->finished && is_client_socket_disconnected(csock)) {
            cancel_all();
            return false;
          }
        }
      }

      if (!multi) {
        auto& breq = children[0];
        if (breq->error_status != 0) {
          send_json_error(csock, breq->error_status, breq->error_status_text, breq->error_msg, cors_origin, ka);
        } else {
          send_http_response(csock, 200, "OK", "application/json; charset=utf-8", breq->final_http_body,
                             cors_origin, false, ka);
        }
        return ka;
      }

      // Multi-choice non-streaming aggregation:
      for (const auto& ch : children) {
        if (ch->error_status != 0) {
          send_json_error(csock, ch->error_status, ch->error_status_text, ch->error_msg, cors_origin, ka);
          return ka;
        }
      }

      int sum_prompt = 0;
      int sum_comp = 0;
      spec::SpecResult agg;
      for (const auto& ch : children) {
        sum_prompt += ch->reported_prompt_tokens;
        sum_comp += ch->reported_completion_tokens;
        agg.reused_prefix_tokens += ch->final_res.reused_prefix_tokens;
        agg.prefilled_tokens += ch->final_res.prefilled_tokens;
        agg.prefill_ms = std::max(agg.prefill_ms, ch->final_res.prefill_ms);
        agg.gen_ms = std::max(agg.gen_ms, ch->final_res.gen_ms);
        agg.rounds += ch->final_res.rounds;
        agg.total_accepted += ch->final_res.total_accepted;
      }

      vx::JsonWriter head_jw;
      head_jw.begin_object();
      head_jw.key("id").value(cmpl_id);
      head_jw.key("object").value(is_chat_req ? "chat.completion" : "text_completion");
      head_jw.key("created").value(created_ts);
      head_jw.key("model").value(ar.cfg_.model_id);
      head_jw.end_object();

      vx::JsonWriter tail_jw;
      tail_jw.begin_object();
      write_usage_and_telemetry(tail_jw, sum_prompt, sum_comp, agg);
      tail_jw.end_object();

      std::string out = head_jw.str();
      out.pop_back();
      out += ",\"choices\":[";
      for (size_t i = 0; i < children.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += children[i]->choice_json;
      }
      out += "],";
      out.append(tail_jw.str().data() + 1, tail_jw.str().size() - 1);

      send_http_response(csock, 200, "OK", "application/json; charset=utf-8", out, cors_origin, false, ka);
      return ka;
    };

    // =========================================================================
    // OpenAI Text Completions: `POST /v1/completions` (supports batch prompts, token IDs, `n`, `logprobs`)
    // =========================================================================
    if (is_completions_ep) {
      std::vector<CompletionsPromptItem> prompt_items;
      std::string prompt_err;
      if (!parse_completions_prompts(body, ar.target_.spec().n_vocab, prompt_items, prompt_err)) {
        send_json_error(csock, 400, "Bad Request", prompt_err, cors_origin, ka);
        return ka;
      }
      if (prompt_items.size() * static_cast<size_t>(n_choices) > 64u) {
        send_json_error(csock, 400, "Bad Request", "Total choices (prompts * n) exceeds maximum of 64", cors_origin, ka);
        return ka;
      }

      bool want_logprobs = false;
      int top_logprobs = 0;
      if (const JsonValue* lpv = body.find("logprobs"); lpv && !lpv->is_null()) {
        if (lpv->is_bool()) {
          want_logprobs = lpv->b;
          top_logprobs = lpv->b ? 1 : 0;
        } else if (lpv->is_number() && std::isfinite(lpv->num) && std::floor(lpv->num) == lpv->num &&
                   lpv->num >= 0.0 && lpv->num <= 5.0) {
          want_logprobs = true;
          top_logprobs = static_cast<int>(lpv->num);
        } else {
          send_json_error(csock, 400, "Bad Request",
                          "'logprobs' in /v1/completions must be null, boolean, or integer in [0, 5]", cors_origin, ka);
          return ka;
        }
      }

      const bool echo = body.find("echo") ? body.find("echo")->as_bool(false) : false;
      const uint64_t base_req_num = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
      const std::string cmpl_id = "cmpl-vxd-" + std::to_string(base_req_num);
      const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

      scfg.relax_r = (scfg.temperature <= 0.0f) ? ar.cfg_.default_relax_r : 0.0f;
      scfg.relax_r_prose = (scfg.temperature <= 0.0f) ? ar.cfg_.default_relax_r_prose : 0.0f;
      scfg.adaptive_relax = true;

      std::vector<std::shared_ptr<BatchRequest>> children;
      children.reserve(prompt_items.size() * static_cast<size_t>(n_choices));
      int c_idx = 0;
      for (const auto& item : prompt_items) {
        std::vector<int32_t> prompt_ids;
        std::string echo_str;
        if (item.is_tokens) {
          prompt_ids = item.tokens;
          if (echo) echo_str = ar.tok_.decode(prompt_ids, /*skip_special=*/false);
        } else {
          prompt_ids = ar.tok_.encode(item.text, /*add_bos_override=*/false, /*parse_special=*/false);
          if (echo) echo_str = item.text;
        }
        if (prompt_ids.empty()) {
          send_json_error(csock, 400, "Bad Request", "Encoded prompt is empty", cors_origin, ka);
          return ka;
        }
        const int prompt_len = static_cast<int>(prompt_ids.size());
        const int avail_gen = ar.cfg_.max_context - prompt_len - 16;
        if (avail_gen < 1) {
          send_json_error(csock, 400, "Bad Request",
                          "Prompt length (" + std::to_string(prompt_len) + " tokens) exceeds server --ctx " +
                              std::to_string(ar.cfg_.max_context),
                          cors_origin, ka);
          return ka;
        }
        for (int ni = 0; ni < n_choices; ++ni) {
          auto breq = std::make_shared<BatchRequest>();
          breq->req_num = base_req_num;
          breq->cmpl_id = cmpl_id;
          breq->created_ts = created_ts;
          breq->is_chat = false;
          breq->stream = stream;
          breq->include_usage_chunk = include_usage_chunk;
          breq->echo = echo;
          breq->echo_prompt_str = echo_str;
          breq->cors_origin = cors_origin;
          breq->max_tokens = std::min(max_tokens, avail_gen);
          breq->choice_index = c_idx++;
          breq->want_logprobs = want_logprobs;
          breq->top_logprobs = top_logprobs;
          breq->scfg = scfg;
          if (ni > 0 && breq->scfg.temperature > 0.0f) {
            breq->scfg.seed += static_cast<uint64_t>(ni) * 0x9E3779B97F4A7C15ULL;
          }
          breq->stop_seqs = stop_seqs;
          breq->raw_prompt_ids = prompt_ids;
          children.push_back(std::move(breq));
        }
      }

      return submit_and_pump_batch(std::move(children), cmpl_id, created_ts, /*is_chat_req=*/false);
    }

    // =========================================================================
    // OpenAI Chat Completions: `POST /v1/chat/completions`
    // =========================================================================
    bool want_logprobs = false;
    int top_logprobs = 0;
    bool logprobs_explicit_false = false;
    if (const JsonValue* lpv = body.find("logprobs"); lpv && !lpv->is_null()) {
      if (!lpv->is_bool()) {
        send_json_error(csock, 400, "Bad Request", "'logprobs' must be a boolean in /v1/chat/completions", cors_origin, ka);
        return ka;
      }
      want_logprobs = lpv->b;
      logprobs_explicit_false = !lpv->b;
    }
    if (const JsonValue* tlp = body.find("top_logprobs"); tlp && !tlp->is_null()) {
      if (!tlp->is_number() || !std::isfinite(tlp->num) || std::floor(tlp->num) != tlp->num ||
          tlp->num < 0.0 || tlp->num > 20.0) {
        send_json_error(csock, 400, "Bad Request", "'top_logprobs' must be an integer in [0, 20]", cors_origin, ka);
        return ka;
      }
      top_logprobs = static_cast<int>(tlp->num);
      if (top_logprobs > 0) {
        if (logprobs_explicit_false) {
          send_json_error(csock, 400, "Bad Request", "'top_logprobs' requires 'logprobs: true'", cors_origin, ka);
          return ka;
        }
        want_logprobs = true;
      }
    }

    const JsonValue* msgs_val = body.find("messages");
    if (!msgs_val || !msgs_val->is_array() || msgs_val->arr.empty()) {
      send_json_error(csock, 400, "Bad Request", "'messages' must be a non-empty array", cors_origin, ka);
      return ka;
    }

    std::vector<ChatMessage> messages;
    messages.reserve(msgs_val->arr.size());
    for (const auto& item : msgs_val->arr) {
      if (!item.is_object()) {
        send_json_error(csock, 400, "Bad Request", "Each entry in 'messages' must be an object", cors_origin, ka);
        return ka;
      }
      const JsonValue* role_v = item.find("role");
      if (!role_v || !role_v->is_string()) {
        send_json_error(csock, 400, "Bad Request", "Each message requires a string 'role'", cors_origin, ka);
        return ka;
      }
      ChatMessage cm;
      cm.role = role_v->str;
      extract_message_content(item.find("content"), cm.content, cm.images);
      if (const JsonValue* rc = item.find("reasoning_content"); rc && rc->is_string()) {
        cm.reasoning_content = rc->str;
      }
      if (const JsonValue* tcid = item.find("tool_call_id"); tcid && tcid->is_string()) {
        cm.tool_call_id = tcid->str;
      }
      if (const JsonValue* nm = item.find("name"); nm && nm->is_string()) {
        cm.name = nm->str;
      }
      if (const JsonValue* tcs = item.find("tool_calls"); tcs && tcs->is_array()) {
        for (const auto& tce : tcs->arr) {
          if (!tce.is_object()) continue;
          ToolCall tc;
          if (const JsonValue* idv = tce.find("id"); idv && idv->is_string()) tc.id = idv->str;
          const JsonValue* fn = tce.find("function");
          if (fn && fn->is_object()) {
            if (const JsonValue* fn_n = fn->find("name"); fn_n && fn_n->is_string()) tc.name = fn_n->str;
            if (const JsonValue* fn_a = fn->find("arguments")) {
              tc.arguments = fn_a->is_string() ? fn_a->str : fn_a->dump();
            }
          } else {
            if (const JsonValue* fn_n = tce.find("name"); fn_n && fn_n->is_string()) tc.name = fn_n->str;
            if (const JsonValue* fn_a = tce.find("arguments")) {
              tc.arguments = fn_a->is_string() ? fn_a->str : fn_a->dump();
            }
          }
          if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
        }
      }
      messages.push_back(std::move(cm));
    }

    // Parse OpenAI `tools` (including `strict: true` for constrained JSON-schema tool arguments) and `tool_choice`.
    std::vector<ToolDef> tools;
    bool any_strict_tool = false;
    if (const JsonValue* tv = body.find("tools"); tv && !tv->is_null()) {
      if (!tv->is_array()) {
        send_json_error(csock, 400, "Bad Request", "'tools' must be an array", cors_origin, ka);
        return ka;
      }
      for (const auto& entry : tv->arr) {
        if (!entry.is_object()) continue;
        const JsonValue* fn = entry.find("function");
        const JsonValue* src_obj = (fn && fn->is_object()) ? fn : &entry;
        ToolDef td;
        if (const JsonValue* nm = src_obj->find("name"); nm && nm->is_string()) td.name = nm->str;
        if (const JsonValue* ds = src_obj->find("description"); ds && ds->is_string()) td.description = ds->str;
        if (const JsonValue* pm = src_obj->find("parameters"); pm && pm->is_object()) {
          td.parameters_json = pm->dump();
        }
        if (const JsonValue* stv = src_obj->find("strict"); stv && stv->is_bool()) {
          td.strict = stv->b;
        } else if (const JsonValue* estv = entry.find("strict"); estv && estv->is_bool()) {
          td.strict = estv->b;
        }
        if (td.strict) any_strict_tool = true;
        if (!td.name.empty()) tools.push_back(std::move(td));
      }
    }
    ToolCallPolicy tool_policy;
    std::string tool_choice_err;
    if (!parse_tool_choice_policy(body.find("tool_choice"), tools, tool_policy, tool_choice_err)) {
      send_json_error(csock, 400, "Bad Request", tool_choice_err, cors_origin, ka);
      return ka;
    }
    if (const JsonValue* ptc = body.find("parallel_tool_calls"); ptc && ptc->is_bool()) {
      tool_policy.parallel_tool_calls = ptc->b;
    }
    std::string tool_choice = "auto";
    if (tool_policy.mode == ToolChoiceMode::None) tool_choice = "none";
    else if (tool_policy.mode == ToolChoiceMode::Required) tool_choice = "required";
    else if (tool_policy.mode == ToolChoiceMode::Specific) tool_choice = tool_policy.forced_name;

    const bool is_muse = (ar.target_.spec().family == model::Family::MuseGlimmer);
    bool enable_thinking = false;
    bool explicit_thinking = false;
    std::string reasoning_effort = is_muse ? "auto" : "";

    if (const JsonValue* re = body.find("reasoning_effort"); re && re->is_string() && !re->str.empty()) {
      reasoning_effort = re->str;
      if (reasoning_effort != "auto") {
        enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off");
        explicit_thinking = true;
      }
    }
    if (const JsonValue* et = body.find("enable_thinking"); et && et->is_bool()) {
      enable_thinking = et->b;
      explicit_thinking = true;
      if (!enable_thinking && is_muse) reasoning_effort = "none";
    }
    if (const JsonValue* ctk = body.find("chat_template_kwargs"); ctk && ctk->is_object()) {
      if (const JsonValue* re = ctk->find("reasoning_effort"); re && re->is_string() && !re->str.empty()) {
        reasoning_effort = re->str;
        if (reasoning_effort != "auto") {
          enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off");
          explicit_thinking = true;
        }
      }
      if (const JsonValue* et = ctk->find("enable_thinking"); et && et->is_bool()) {
        enable_thinking = et->b;
        explicit_thinking = true;
        if (!enable_thinking && is_muse) reasoning_effort = "none";
      }
    }

    std::string schema_json;
    if (const JsonValue* rf = body.find("response_format"); rf && rf->is_object()) {
      const std::string rf_type = rf->find("type") ? rf->find("type")->as_string("text") : "text";
      if (rf_type == "json_schema") {
        const JsonValue* schema_obj = nullptr;
        if (const JsonValue* js = rf->find("json_schema"); js && js->is_object()) {
          schema_obj = js->find("schema");
        }
        if (!schema_obj) schema_obj = rf->find("schema");
        if (!schema_obj || !schema_obj->is_object()) {
          send_json_error(csock, 400, "Bad Request",
                          "response_format.type='json_schema' requires a 'json_schema.schema' object", cors_origin, ka);
          return ka;
        }
        schema_json = schema_obj->dump();
      } else if (rf_type == "json_object") {
        if (const JsonValue* schema_obj = rf->find("schema"); schema_obj && schema_obj->is_object()) {
          schema_json = schema_obj->dump();
        } else {
          schema_json = R"({"type":"object"})";
        }
      } else if (rf_type != "text") {
        send_json_error(csock, 400, "Bad Request", "Unsupported response_format.type: " + rf_type, cors_origin, ka);
        return ka;
      }
    }

    std::vector<std::string> all_image_sources;
    for (const auto& m : messages) {
      for (const auto& src : m.images) all_image_sources.push_back(src);
    }
    if (!all_image_sources.empty() && !ar.vision_encoder_) {
      send_json_error(csock, 400, "Bad Request",
                      "Image inputs require starting vxd serve with --mmproj <vision.gguf>", cors_origin, ka);
      return ka;
    }

    const bool has_json_schema = !schema_json.empty();
    const bool active_tools = tool_policy.allows_any_tool();
    if (has_json_schema && !active_tools) {
      enable_thinking = false;
      if (is_muse) reasoning_effort = "none";
    }
    {
      std::string tc_runtime_err;
      if (!validate_tool_choice_runtime_support(
              ar.target_.spec().family, tool_policy, has_json_schema, tc_runtime_err)) {
        send_json_error(csock, 400, "Bad Request", tc_runtime_err, cors_origin, ka);
        return ka;
      }
    }
    if (is_muse && !explicit_thinking && (!has_json_schema || active_tools)) {
      enable_thinking = should_use_muse_thinking_auto(messages, /*has_json_schema=*/(has_json_schema && !active_tools));
    }

    const bool muse_thinking_disabled =
        (!enable_thinking) || (reasoning_effort == "none" || reasoning_effort == "off");
    // When both `tools` and `response_format` are active on Muse-Glimmer, keep routing headers open so
    // `RequestStreamState` dynamically switches between `tool_grammars[recipient]` (`BodyTool`) and `grammar` (`BodyUser`)!
    const bool force_direct_user_prefill = has_json_schema && !active_tools;
    const bool muse_direct_user_prefill =
        is_muse && (force_direct_user_prefill || (muse_thinking_disabled && !active_tools));

    const std::vector<int32_t> raw_prompt_ids = encode_chat_messages(
        ar.tok_, ar.target_.spec().family, messages, enable_thinking, reasoning_effort,
        tools, tool_choice, force_direct_user_prefill, ar.target_.spec().arch_str);
    if (raw_prompt_ids.empty()) {
      send_json_error(csock, 400, "Bad Request", "Encoded prompt is empty", cors_origin, ka);
      return ka;
    }

    // Validate & load raw image bytes outside the GPU scheduler thread first so invalid/SSRF/LFI requests fail fast.
    std::vector<std::vector<uint8_t>> raw_img_buffers;
    std::vector<uint64_t> req_img_hashes;
    if (!all_image_sources.empty()) {
      raw_img_buffers.reserve(all_image_sources.size());
      req_img_hashes.reserve(all_image_sources.size());
      try {
        for (const auto& src : all_image_sources) {
          auto bytes = vision::load_image_bytes_from_source(src, ar.cfg_.allow_local_images, ar.cfg_.allow_remote_images);
          req_img_hashes.push_back(fnv1a_hash_bytes(bytes));
          raw_img_buffers.push_back(std::move(bytes));
        }
      } catch (const std::exception& e) {
        send_json_error(csock, 400, "Bad Request", std::string("Image load rejected: ") + e.what(), cors_origin, ka);
        return ka;
      }
    }

    // Compile optional `response_format` JSON Schema grammar AND per-tool `parameters` grammars outside the GPU thread!
    std::shared_ptr<spec::JsonSchemaGrammar> grammar;
    std::unordered_map<std::string, std::shared_ptr<spec::JsonSchemaGrammar>> tool_grammars;
    std::shared_ptr<const spec::VocabByteTrie> trie;
    auto need_trie = [&]() -> std::shared_ptr<const spec::VocabByteTrie> {
      if (!trie) trie = ar.get_or_build_vocab_trie();
      return trie;
    };

    if (has_json_schema) {
      std::vector<int32_t> rf_end_toks = ar.all_end_toks_;
      if (is_muse && active_tools && ar.thought_end_tok_id_ >= 0 &&
          std::find(rf_end_toks.begin(), rf_end_toks.end(), ar.thought_end_tok_id_) == rf_end_toks.end()) {
        rf_end_toks.push_back(ar.thought_end_tok_id_);
      }
      try {
        grammar = std::make_shared<spec::JsonSchemaGrammar>(schema_json, need_trie(), rf_end_toks);
      } catch (const std::exception& e) {
        send_json_error(csock, 400, "Bad Request", std::string("Invalid JSON Schema: ") + e.what(), cors_origin, ka);
        return ka;
      }
    }

    if (is_muse && active_tools) {
      std::vector<int32_t> tool_end_toks = ar.all_end_toks_;
      if (ar.thought_end_tok_id_ >= 0 &&
          std::find(tool_end_toks.begin(), tool_end_toks.end(), ar.thought_end_tok_id_) == tool_end_toks.end()) {
        tool_end_toks.push_back(ar.thought_end_tok_id_);
      }
      for (const auto& td : tools) {
        if (!tool_policy.is_tool_allowed(td.name) || td.parameters_json.empty()) continue;
        try {
          tool_grammars[td.name] =
              std::make_shared<spec::JsonSchemaGrammar>(td.parameters_json, need_trie(), tool_end_toks);
        } catch (const std::exception& e) {
          if (td.strict) {
            send_json_error(csock, 400, "Bad Request",
                            "Invalid strict tool '" + td.name + "' parameters JSON Schema: " + e.what(),
                            cors_origin, ka);
            return ka;
          }
        }
      }
    }

    const uint64_t base_req_num = req_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::string cmpl_id = "chatcmpl-vxd-" + std::to_string(base_req_num);
    const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

    scfg.relax_r = (scfg.temperature <= 0.0f && !grammar && tool_grammars.empty()) ? ar.cfg_.default_relax_r : 0.0f;
    scfg.relax_r_prose =
        (scfg.temperature <= 0.0f && !grammar && tool_grammars.empty()) ? ar.cfg_.default_relax_r_prose : 0.0f;
    scfg.adaptive_relax = true;

    std::vector<std::shared_ptr<BatchRequest>> children;
    children.reserve(static_cast<size_t>(n_choices));
    for (int ni = 0; ni < n_choices; ++ni) {
      auto breq = std::make_shared<BatchRequest>();
      breq->req_num = base_req_num;
      breq->cmpl_id = cmpl_id;
      breq->created_ts = created_ts;
      breq->is_chat = true;
      breq->stream = stream;
      breq->include_usage_chunk = include_usage_chunk;
      breq->cors_origin = cors_origin;
      breq->max_tokens = max_tokens;
      breq->choice_index = ni;
      breq->want_logprobs = want_logprobs;
      breq->top_logprobs = top_logprobs;
      breq->scfg = scfg;
      if (ni > 0 && breq->scfg.temperature > 0.0f) {
        breq->scfg.seed += static_cast<uint64_t>(ni) * 0x9E3779B97F4A7C15ULL;
      }
      breq->stop_seqs = stop_seqs;
      breq->raw_prompt_ids = raw_prompt_ids;
      breq->raw_img_buffers = raw_img_buffers;
      breq->req_img_hashes = req_img_hashes;
      breq->tools = tools;
      breq->tool_policy = tool_policy;
      breq->enable_thinking = enable_thinking;
      breq->muse_direct_user_prefill = muse_direct_user_prefill;
      breq->active_tools = active_tools;
      breq->grammar = grammar;
      breq->tool_grammars = tool_grammars;
      breq->any_strict_tool = any_strict_tool;
      children.push_back(std::move(breq));
    }

    return submit_and_pump_batch(std::move(children), cmpl_id, created_ts, /*is_chat_req=*/true);
  };

  // HTTP/1.1 Keep-Alive persistent connection loop (up to 128 requests / 30s idle timeout per socket).
  constexpr int kMaxKeepAliveReqs = 128;
  std::string io_buf;
  for (int ka_idx = 0; ka_idx < kMaxKeepAliveReqs && !stop_requested_.load(std::memory_order_acquire); ++ka_idx) {
    if (ka_idx > 0 && io_buf.empty()) {
      if (!wait_socket_readable(csock, /*timeout_ms=*/30000, stop_requested_)) break;
    }
    HttpRequest req;
    const HttpReadStatus rstat = read_http_request(csock, req, io_buf);
    if (rstat == HttpReadStatus::Closed) break;
    const std::string cors_origin =
        resolve_cors_origin(req.header("origin"), !cfg_.api_key.empty(), cfg_.cors_origin);
    if (rstat == HttpReadStatus::BadRequest) {
      send_json_error(csock, 400, "Bad Request",
                      "Malformed HTTP/1.1 request or invalid Content-Length / chunked encoding", cors_origin, false);
      break;
    }
    if (rstat == HttpReadStatus::PayloadTooLarge) {
      send_json_error(csock, 413, "Payload Too Large", "Request body exceeds 64 MiB limit", cors_origin, false);
      break;
    }
    const bool ka = req.keep_alive && (ka_idx + 1 < kMaxKeepAliveReqs) &&
                    !stop_requested_.load(std::memory_order_acquire);
    if (!handle_one(req, ka)) break;
  }
}

#endif  // AXD_HAVE_CUDA

}  // namespace axd::server
