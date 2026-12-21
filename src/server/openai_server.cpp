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
#include <limits>
#include <stdexcept>
#include <thread>

#include "core/error.h"
#include "core/json.h"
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
      sys_tail += "\n\n// Tool metadata\n"
                  "To invoke a tool, set the recipient to the tool name (`to=<tool_name>`) and emit:\n"
                  "<atem:function_calls>\n"
                  "<atem:invoke name=\"<tool_name>\">\n"
                  "<atem:parameter name=\"<param_name>\"><param_value></atem:parameter>\n"
                  "</atem:invoke>\n"
                  "</atem:function_calls>\n\n"
                  "// Function schemas\n";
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
  err_out.clear();
  if (!policy.requires_tool_call()) return true;
  if (family != model::Family::MuseGlimmer) {
    err_out = "tool_choice 'required' or specific function is only supported for Muse-Glimmer models";
    return false;
  }
  if (has_response_format) {
    err_out = "combining response_format with required or specific-function tool_choice is not supported";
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
      for (auto& tc : parsed) out.completed_tool_calls.push_back(std::move(tc));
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

bool is_auth_exempt_endpoint(std::string_view method, std::string_view path) {
  if (method == "OPTIONS") return true;
  if (method == "GET" && path == "/") return true;
  if ((method == "GET" || method == "HEAD") && path == "/health") return true;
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

std::string resolve_cors_origin(std::string_view req_origin, bool has_api_key) {
  (void)has_api_key;
  const std::string_view trimmed = trim_sv(req_origin);
  if (trimmed.empty()) return {};
  if (is_local_http_origin(trimmed)) return std::string(trimmed);
  return {};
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

  if (const JsonValue* rv = body.find("repetition_penalty"); rv && !rv->is_null()) {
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
  static const std::string html = []() {
    static constexpr std::string_view kPart1 = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>VoltaXceed-Dense (vxd serve)</title>
<style>
:root{--bg:#0b0f17;--panel:#131a27;--border:#233047;--txt:#e6edf7;--muted:#8b9bb4;--acc:#38bdf8;--ok:#22c55e;--err:#f87171;--code:#090d14;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;display:flex;flex-direction:column;height:100vh}
header{padding:12px 20px;background:var(--panel);border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.brand{font-weight:700;font-size:15px;display:flex;align-items:center;gap:10px}
.badge{font-size:12px;padding:2px 9px;border-radius:999px;background:#17253a;border:1px solid var(--border);color:var(--acc);font-family:ui-monospace,Consolas,monospace}
.badge.ok{color:var(--ok);border-color:#1e4d32;background:#0f291c}
.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-size:12px;color:var(--muted)}
select,input[type=number],input[type=password]{background:#0d131f;color:var(--txt);border:1px solid var(--border);border-radius:6px;padding:4px 8px;font-size:12px}
button{background:#1d4ed8;color:#fff;border:none;border-radius:7px;padding:7px 14px;font-weight:600;cursor:pointer;font-size:13px}
button.sec{background:#1e293b;color:var(--txt);border:1px solid var(--border)}
button.stop{background:#991b1b;color:#fff}
button:disabled{opacity:.5;cursor:not-allowed}
#chat{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:14px;max-width:960px;width:100%;margin:0 auto}
.msg{padding:12px 16px;border-radius:12px;border:1px solid var(--border);background:var(--panel);white-space:pre-wrap;word-break:break-word}
.msg.user{align-self:flex-end;background:#172554;border-color:#1e3a8a;max-width:82%}
.msg.assistant{align-self:flex-start;width:100%}
.thought{font-size:12px;color:var(--muted);border-left:2px solid var(--border);padding-left:10px;margin-bottom:8px}
.toolcall{font-size:12px;color:#fbbf24;background:#1c1917;border:1px solid #44403c;border-radius:6px;padding:6px 10px;margin-top:6px;font-family:ui-monospace,Consolas,monospace}
.meta{margin-top:8px;padding-top:7px;border-top:1px dashed var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace;display:flex;gap:14px;flex-wrap:wrap}
.meta .hit{color:var(--ok);font-weight:600}
footer{background:var(--panel);border-top:1px solid var(--border);padding:12px 20px}
.composer{max-width:960px;margin:0 auto;display:flex;flex-direction:column;gap:8px}
.row{display:flex;gap:10px}
textarea{flex:1;background:#0d131f;color:var(--txt);border:1px solid var(--border);border-radius:8px;padding:10px 12px;font:inherit;resize:vertical;min-height:52px;max-height:180px}
details{font-size:12px;color:var(--muted)}
details textarea{width:100%;min-height:64px;font-family:ui-monospace,Consolas,monospace;font-size:12px;margin-top:6px}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>VoltaXceed-Dense</span>
    <span class="badge" id="modelBadge">connecting...</span>
    <span class="badge ok">VoltaXceed-Dense (sm_70 VTQ + DFlash-2)</span>
  </div>
  <div class="controls">
    <label>API Key <input id="apiKey" type="password" placeholder="optional" style="width:110px"/></label>
    <label>Temp <input id="temp" type="number" step="0.1" min="0" max="2" value="0.0" style="width:58px"/></label>
    <label>MaxTok <input id="maxTok" type="number" step="64" min="1" value="512" style="width:76px"/></label>
    <label>Thinking
      <select id="effort">
        <option value="auto" selected>auto</option>
        <option value="low">low</option>
        <option value="medium">medium</option>
        <option value="high">high</option>
        <option value="xhigh">xhigh</option>
        <option value="none">none</option>
      </select>
    </label>
    <button class="sec" id="clearBtn">New Chat</button>
  </div>
</header>
<main id="chat"></main>
<footer>
  <div class="composer">
    <details>
      <summary>Optional JSON Schema (Structured Outputs / Grammar-Guided)</summary>
      <textarea id="schemaBox" placeholder='{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}'></textarea>
    </details>
    <div class="row">
      <input id="imgFile" type="file" accept="image/*" style="max-width:170px;align-self:center;color:var(--muted);font-size:11px"/>
      <textarea id="promptBox" placeholder="Send a message... (Enter to send, Shift+Enter for newline)"></textarea>
      <button id="sendBtn">Send</button>
      <button class="stop" id="stopBtn" disabled>Stop</button>
    </div>
  </div>
</footer>
)HTML";

    static constexpr std::string_view kPart2 = R"HTML(<script>
let history = [];
let chatGen = 0;
let modelId = "voltaxceed-dense";
let activeAbort = null;
const chatEl = document.getElementById("chat");
const promptEl = document.getElementById("promptBox");
const sendBtn = document.getElementById("sendBtn");
const stopBtn = document.getElementById("stopBtn");
const apiKeyEl = document.getElementById("apiKey");
const effortEl = document.getElementById("effort");

function authHeaders(extra){
  const h = Object.assign({}, extra || {});
  const k = (apiKeyEl.value || "").trim();
  if(k) h["Authorization"] = "Bearer " + k;
  return h;
}

function loadModels(){
  fetch("/v1/models", {headers: authHeaders()}).then(r=>{
    if(!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }).then(d=>{
    if(d.data && d.data.length){ modelId = d.data[0].id; document.getElementById("modelBadge").textContent = modelId; }
  }).catch(()=>{ document.getElementById("modelBadge").textContent = apiKeyEl.value ? "auth error" : "auth / offline"; });
}
loadModels();
apiKeyEl.addEventListener("change", loadModels);

function addMsg(role, text){
  const d = document.createElement("div");
  d.className = "msg " + role;
  const body = document.createElement("div");
  body.textContent = text;
  d.appendChild(body);
  chatEl.appendChild(d);
  chatEl.scrollTop = chatEl.scrollHeight;
  return {wrap: d, body};
}

document.getElementById("clearBtn").onclick = () => {
  chatGen++;
  if(activeAbort){ activeAbort.abort(); activeAbort = null; }
  history = [];
  chatEl.innerHTML = "";
  sendBtn.disabled = false;
  stopBtn.disabled = true;
  promptEl.focus();
};
stopBtn.onclick = () => { if(activeAbort) activeAbort.abort(); };
promptEl.addEventListener("keydown", e => {
  if(e.key === "Enter" && !e.shiftKey){ e.preventDefault(); sendBtn.click(); }
});
)HTML";

    static constexpr std::string_view kPart3 = R"HTML(
sendBtn.onclick = async () => {
  const text = promptEl.value.trim();
  const imgInput = document.getElementById("imgFile");
  const imgFile = imgInput && imgInput.files && imgInput.files[0] ? imgInput.files[0] : null;
  if((!text && !imgFile) || sendBtn.disabled) return;
  const myGen = chatGen;
  promptEl.value = "";
  if(imgInput) imgInput.value = "";
  sendBtn.disabled = true;
  stopBtn.disabled = false;
  if(imgFile){
    let dataUrl = "";
    try {
      dataUrl = await new Promise((res, rej) => { const r = new FileReader(); r.onload=()=>res(r.result); r.onerror=rej; r.readAsDataURL(imgFile); });
    } catch(_err) {
      if(myGen === chatGen){ sendBtn.disabled = false; stopBtn.disabled = true; }
      return;
    }
    if(myGen !== chatGen) return;
    const parts = [{type:"image_url", image_url:{url:dataUrl}}];
    if(text) parts.push({type:"text", text});
    history.push({role:"user", content:parts});
    addMsg("user", "[Image: " + imgFile.name + "]\n" + text);
  } else {
    history.push({role:"user", content:text});
    addMsg("user", text);
  }

  const cur = addMsg("assistant", "");
  let thoughtEl = null;
  let fullContent = "", fullThought = "";
  const effort = effortEl.value || "auto";
  const reqBody = {
    model: modelId,
    messages: history,
    stream: true,
    stream_options: { include_usage: true },
    temperature: parseFloat(document.getElementById("temp").value || "0"),
    max_tokens: parseInt(document.getElementById("maxTok").value || "512", 10),
    reasoning_effort: effort
  };
  if(effort === "none"){
    reqBody.chat_template_kwargs = { enable_thinking: false };
  } else if(effort !== "auto"){
    reqBody.chat_template_kwargs = { enable_thinking: true };
  }
  const rawSchema = document.getElementById("schemaBox").value.trim();
  if(rawSchema){
    try {
      reqBody.response_format = { type:"json_schema", json_schema:{ name:"custom", strict:true, schema: JSON.parse(rawSchema) } };
    } catch(err){
      cur.body.textContent = "Invalid JSON Schema: " + err.message;
      history.pop();
      sendBtn.disabled = false;
      stopBtn.disabled = true;
      return;
    }
  }

  const controller = new AbortController();
  activeAbort = controller;
  let streamCompleted = false;
  try {
    const resp = await fetch("/v1/chat/completions", {
      method:"POST",
      headers: authHeaders({"Content-Type":"application/json"}),
      body: JSON.stringify(reqBody),
      signal: controller.signal
    });
    if(myGen !== chatGen) return;
    if(!resp.ok){
      const errTxt = await resp.text();
      if(myGen !== chatGen) return;
      cur.body.textContent = "HTTP " + resp.status + ": " + errTxt;
      history.pop();
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "", finalMeta = null, finalUsage = null;
    while(true){
      const {value, done} = await reader.read();
      if(myGen !== chatGen) return;
      if(done) break;
      buf += dec.decode(value, {stream:true});
      let idx;
      while((idx = buf.indexOf("\n\n")) !== -1){
        const frame = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        for(const line of frame.split("\n")){
          if(!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if(payload === "[DONE]") continue;
          const ev = JSON.parse(payload);
          if(ev.error){ throw new Error(ev.error.message || "server error"); }
          if(ev.choices && ev.choices.length){
            const delta = ev.choices[0].delta || {};
            if(delta.reasoning_content){
              if(!thoughtEl){
                thoughtEl = document.createElement("div");
                thoughtEl.className = "thought";
                cur.wrap.insertBefore(thoughtEl, cur.body);
              }
              fullThought += delta.reasoning_content;
              thoughtEl.textContent = fullThought;
            }
            if(delta.content){
              fullContent += delta.content;
              cur.body.textContent = fullContent;
            }
            if(delta.tool_calls){
              for(const tc of delta.tool_calls){
                const box = document.createElement("div");
                box.className = "toolcall";
                box.textContent = "ToolCall: " + (tc.function ? tc.function.name + "(" + tc.function.arguments + ")" : JSON.stringify(tc));
                cur.wrap.appendChild(box);
              }
            }
            chatEl.scrollTop = chatEl.scrollHeight;
          }
          if(ev.meta_info) finalMeta = ev.meta_info;
          if(ev.usage) finalUsage = ev.usage;
        }
      }
    }
    if(myGen !== chatGen) return;
    const msgEntry = {role:"assistant", content: fullContent};
    if(fullThought) msgEntry.reasoning_content = fullThought;
    history.push(msgEntry);
    streamCompleted = true;
    if(finalMeta && finalUsage){
      const m = document.createElement("div");
      m.className = "meta";
      const cached = (finalUsage.prompt_tokens_details && finalUsage.prompt_tokens_details.cached_tokens) || 0;
      m.innerHTML =
        `<span><b>${finalMeta.decode_tok_per_s.toFixed(2)} tok/s</b></span>` +
        `<span>E[&tau;] = <b>${finalMeta.spec_accept_length.toFixed(2)}</b> (${finalMeta.spec_verify_ct} rounds)</span>` +
        `<span>TTFT = <b>${finalMeta.prefill_ms.toFixed(1)} ms</b></span>` +
        `<span class="${cached>0?'hit':''}">KV Cache: <b>${cached}/${finalUsage.prompt_tokens}</b> tok reused</span>`;
      cur.wrap.appendChild(m);
    }
  } catch(e){
    if(myGen !== chatGen) return;
    if(e.name === "AbortError"){
      cur.body.textContent += "\n[Stopped]";
    } else {
      cur.body.textContent += "\n[Stream error: " + e.message + "]";
    }
    if(!streamCompleted){
      if(fullContent || fullThought){
        const partial = {role:"assistant", content: fullContent};
        if(fullThought) partial.reasoning_content = fullThought;
        history.push(partial);
      } else {
        history.pop();
      }
    }
  } finally {
    if(myGen === chatGen){
      if(activeAbort === controller) activeAbort = null;
      sendBtn.disabled = false;
      stopBtn.disabled = true;
      promptEl.focus();
    }
  }
};
</script>
</body>
</html>
)HTML";

    std::string combined;
    combined.reserve(kPart1.size() + kPart2.size() + kPart3.size());
    combined.append(kPart1);
    combined.append(kPart2);
    combined.append(kPart3);
    return combined;
  }();
  return html;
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
  for (const auto& st : stops_) {
    const size_t p = pending_.find(st);
    if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
      best_pos = p;
    }
  }
  if (best_pos != std::string::npos) {
    emit_out = pending_.substr(0, best_pos);
    pending_.clear();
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

HttpReadStatus read_http_request(NativeSock s, HttpRequest& req) {
  std::string raw;
  raw.reserve(4096);
  char buf[8192];
  size_t hdr_end = std::string::npos;

  while (hdr_end == std::string::npos) {
    if (raw.size() > 65536) return HttpReadStatus::BadRequest;
#if defined(_WIN32)
    const int n = ::recv(s, buf, sizeof(buf), 0);
#else
    const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
    if (n <= 0) return raw.empty() ? HttpReadStatus::Closed : HttpReadStatus::BadRequest;
    raw.append(buf, static_cast<size_t>(n));
    hdr_end = raw.find("\r\n\r\n");
  }

  const std::string_view hdr_block(raw.data(), hdr_end);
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

  const size_t body_start = hdr_end + 4;
  std::string rem_buf = raw.substr(body_start);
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
    const bool need_more_body = is_chunked || (has_cl && rem_buf.size() < target_len);
    if (need_more_body) {
      if (!send_all(s, "HTTP/1.1 100 Continue\r\n\r\n")) return HttpReadStatus::Closed;
    }
  }

  if (is_chunked) {
    size_t p = 0;
    auto compact = [&]() {
      if (p > 0) {
        rem_buf.erase(0, p);
        p = 0;
      }
    };
    auto recv_more = [&]() -> bool {
      if (rem_buf.size() - p > kMaxHttpBodyBytes + 65536u) return false;
#if defined(_WIN32)
      const int n = ::recv(s, buf, sizeof(buf), 0);
#else
      const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
      if (n <= 0) return false;
      rem_buf.append(buf, static_cast<size_t>(n));
      return true;
    };
    while (true) {
      size_t crlf = rem_buf.find("\r\n", p);
      while (crlf == std::string::npos) {
        if (rem_buf.size() - p > 4096u) return HttpReadStatus::BadRequest;
        if (!recv_more()) return HttpReadStatus::BadRequest;
        crlf = rem_buf.find("\r\n", p);
      }
      std::string_view size_line = std::string_view(rem_buf).substr(p, crlf - p);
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
        // Consume optional trailer section ending with `\r\n`.
        while (rem_buf.size() < p + 2) {
          if (!recv_more()) return HttpReadStatus::BadRequest;
        }
        if (rem_buf[p] == '\r' && rem_buf[p + 1] == '\n') {
          break;
        }
        while (rem_buf.find("\r\n\r\n", p) == std::string::npos) {
          if (rem_buf.size() - p > 16384u) return HttpReadStatus::BadRequest;
          if (!recv_more()) return HttpReadStatus::BadRequest;
        }
        break;
      }

      if (req.body.size() + static_cast<size_t>(chunk_sz) > kMaxHttpBodyBytes) {
        return HttpReadStatus::PayloadTooLarge;
      }
      while (rem_buf.size() < p + static_cast<size_t>(chunk_sz) + 2u) {
        if (!recv_more()) return HttpReadStatus::BadRequest;
      }
      if (rem_buf[p + static_cast<size_t>(chunk_sz)] != '\r' ||
          rem_buf[p + static_cast<size_t>(chunk_sz) + 1u] != '\n') {
        return HttpReadStatus::BadRequest;
      }
      req.body.append(rem_buf.data() + p, static_cast<size_t>(chunk_sz));
      p += static_cast<size_t>(chunk_sz) + 2u;
      compact();
    }
    return HttpReadStatus::Ok;
  }

  if (has_cl) {
    while (rem_buf.size() < target_len) {
#if defined(_WIN32)
      const int n = ::recv(s, buf, sizeof(buf), 0);
#else
      const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
      if (n <= 0) return HttpReadStatus::BadRequest;
      rem_buf.append(buf, static_cast<size_t>(n));
    }
    req.body = rem_buf.substr(0, target_len);
  }
  return HttpReadStatus::Ok;
}

void append_cors_headers(std::string& hdr, std::string_view cors_origin) {
  if (!cors_origin.empty()) {
    hdr += "Access-Control-Allow-Origin: " + std::string(cors_origin) + "\r\n";
    hdr += "Vary: Origin\r\n";
    hdr += "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    hdr += "Access-Control-Allow-Methods: GET, HEAD, POST, OPTIONS\r\n";
  }
}

void send_http_response(NativeSock s,
                        int status_code,
                        std::string_view status_text,
                        std::string_view content_type,
                        std::string_view body,
                        std::string_view cors_origin = {},
                        bool head_only = false) {
  std::string hdr;
  hdr.reserve(320 + (head_only ? 0u : body.size()));
  hdr += "HTTP/1.1 " + std::to_string(status_code) + " " + std::string(status_text) + "\r\n";
  hdr += "Content-Type: " + std::string(content_type) + "\r\n";
  hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  hdr += "Connection: close\r\n";
  append_cors_headers(hdr, cors_origin);
  hdr += "\r\n";
  if (!head_only) hdr.append(body);
  (void)send_all(s, hdr);
}

void send_json_error(NativeSock s,
                     int status_code,
                     std::string_view status_text,
                     std::string_view message,
                     std::string_view cors_origin = {}) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("error").begin_object();
  jw.key("message").value(message);
  jw.key("type").value(status_code >= 500 ? "server_error" : "invalid_request_error");
  jw.key("code").value(status_code);
  jw.end_object();
  jw.end_object();
  send_http_response(s, status_code, status_text, "application/json; charset=utf-8", jw.str(), cors_origin);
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

bool send_sse_http_headers(NativeSock s,
                           std::string_view cors_origin,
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
  return send_all(s, hdr);
}

void send_sse_error_and_done(NativeSock s, int status_code, std::string_view message) {
  vx::JsonWriter ejw;
  ejw.begin_object();
  ejw.key("error").begin_object();
  ejw.key("message").value(message);
  ejw.key("type").value(status_code >= 500 ? "server_error" : "invalid_request_error");
  ejw.key("code").value(status_code);
  ejw.end_object();
  ejw.end_object();
  (void)send_all(s, "data: " + ejw.str() + "\n\ndata: [DONE]\n\n");
}

void send_sse_usage_and_done(NativeSock s,
                             std::string_view id,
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
  (void)send_all(s, tail_frames);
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

OpenAIServer::OpenAIServer(engine::HybridDenseEngine& target,
                           engine::HybridDenseEngine* companion_drafter,
                           spec::DFlashDrafter* dflash_drafter,
                           const tok::Tokenizer& tokenizer,
                           ServerConfig cfg,
                           vision::VisionEncoder* vision_encoder)
    : target_(target),
      companion_drafter_(companion_drafter),
      dflash_drafter_(dflash_drafter),
      vision_encoder_(vision_encoder),
      tok_(tokenizer),
      cfg_(std::move(cfg)) {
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
}

OpenAIServer::~OpenAIServer() {
  request_stop();
  join_all_workers();
}

void OpenAIServer::request_stop() {
  stop_requested_.store(true, std::memory_order_relaxed);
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

void OpenAIServer::serve_forever() {
  ensure_sockets_init();
  stop_requested_.store(false, std::memory_order_relaxed);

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

  std::printf("[SERVER] VoltaXceed-Dense OpenAI HTTP/SSE Server listening on http://%s:%u\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  std::printf("[SERVER]   * Playground UI  : http://%s:%u/\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  std::printf("[SERVER]   * Models API     : http://%s:%u/v1/models\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  std::printf("[SERVER]   * Chat API       : http://%s:%u/v1/chat/completions\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));
  std::printf("[SERVER]   * Completions API: http://%s:%u/v1/completions\n",
              cfg_.host.c_str(), static_cast<unsigned>(cfg_.port));

  const int max_conns = std::max(1, cfg_.max_connections);

  while (!stop_requested_.load(std::memory_order_relaxed)) {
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
    if (stop_requested_.load(std::memory_order_relaxed)) break;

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
                        "Server busy: maximum concurrent connection limit reached");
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
        this->handle_client(static_cast<uintptr_t>(csock));
      });
      workers_.push_back(std::move(slot));
    }
  }

  close_native_sock(lsock);
  join_all_workers();
}

size_t OpenAIServer::compute_kv_prefix_lcp(std::span<const int32_t> prompt_ids,
                                           std::span<const uint64_t> req_img_hashes,
                                           std::span<const engine::MultimodalEmbedSpan> mm_spans) const {
  if (prompt_ids.empty()) return 0;
  size_t img_safe_limit = prompt_ids.size() - 1;
  if (!req_img_hashes.empty() || !cached_img_hashes_.empty()) {
    size_t match_imgs = 0;
    while (match_imgs < req_img_hashes.size() && match_imgs < cached_img_hashes_.size() &&
           req_img_hashes[match_imgs] == cached_img_hashes_[match_imgs]) {
      ++match_imgs;
    }
    if (match_imgs < mm_spans.size()) {
      img_safe_limit = std::min(img_safe_limit, static_cast<size_t>(std::max(0, mm_spans[match_imgs].token_offset - 1)));
    } else if (match_imgs < cached_img_hashes_.size()) {
      img_safe_limit = 0;
    }
  }
  const size_t max_lcp = std::min(cached_kv_tokens_.size(), img_safe_limit);
  size_t lcp = 0;
  while (lcp < max_lcp && cached_kv_tokens_[lcp] == prompt_ids[lcp]) {
    ++lcp;
  }
  return lcp;
}

bool OpenAIServer::execute_generation_locked(uintptr_t sock_handle,
                                             std::string_view cors_origin,
                                             std::span<const int32_t> prompt_ids,
                                             int max_tokens,
                                             const spec::SpecConfig& scfg,
                                             std::vector<uint64_t>&& req_img_hashes,
                                             std::vector<vision::VisionEncodeResult>&& req_img_results,
                                             const bool& sse_headers_sent,
                                             const bool& client_disconnected,
                                             spec::SpecResult& res_out) {
  const NativeSock csock = static_cast<NativeSock>(sock_handle);
  cached_kv_tokens_.clear();
  cached_img_hashes_.clear();
  cached_img_results_.clear();

  const cudaError_t dev_err = cudaSetDevice(target_.device_id());
  if (dev_err != cudaSuccess) {
    (void)cudaGetLastError();
    const std::string msg = std::string("CUDA device selection failed (device=") +
                            std::to_string(target_.device_id()) + "): " + cudaGetErrorString(dev_err);
    if (!sse_headers_sent) {
      send_json_error(csock, 500, "Internal Server Error", msg, cors_origin);
    } else if (!client_disconnected) {
      send_sse_error_and_done(csock, 500, msg);
    }
    return false;
  }

  try {
    res_out = spec::generate_speculative(
        target_, companion_drafter_, prompt_ids, max_tokens, tok_.eos_id(), scfg, dflash_drafter_);
  } catch (const std::exception& e) {
    const std::string msg = std::string("Inference failed: ") + e.what();
    if (!sse_headers_sent) {
      send_json_error(csock, 500, "Internal Server Error", msg, cors_origin);
    } else if (!client_disconnected) {
      send_sse_error_and_done(csock, 500, msg);
    }
    return false;
  }

  // Record exact committed KV token sequence `[0 .. res_out.committed_kv_len)` for subsequent multi-turn reuse.
  if (res_out.committed_kv_len > 0) {
    cached_kv_tokens_.reserve(prompt_ids.size() + res_out.tokens.size());
    cached_kv_tokens_.assign(prompt_ids.begin(), prompt_ids.end());
    cached_kv_tokens_.insert(cached_kv_tokens_.end(), res_out.tokens.begin(), res_out.tokens.end());
    if (static_cast<size_t>(res_out.committed_kv_len) <= cached_kv_tokens_.size()) {
      cached_kv_tokens_.resize(static_cast<size_t>(res_out.committed_kv_len));
      cached_img_hashes_ = std::move(req_img_hashes);
      cached_img_results_ = std::move(req_img_results);
    } else {
      cached_kv_tokens_.clear();
    }
  }
  return true;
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

  HttpRequest req;
  const HttpReadStatus rstat = read_http_request(csock, req);
  if (rstat == HttpReadStatus::Closed) return;
  const std::string cors_origin = resolve_cors_origin(req.header("origin"), !cfg_.api_key.empty());
  if (rstat == HttpReadStatus::BadRequest) {
    send_json_error(csock, 400, "Bad Request", "Malformed HTTP/1.1 request or invalid Content-Length / chunked encoding",
                    cors_origin);
    return;
  }
  if (rstat == HttpReadStatus::PayloadTooLarge) {
    send_json_error(csock, 413, "Payload Too Large", "Request body exceeds 64 MiB limit", cors_origin);
    return;
  }

  if (req.method == "OPTIONS") {
    send_http_response(csock, 204, "No Content", "text/plain; charset=utf-8", "", cors_origin);
    return;
  }

  // Enforce Bearer API key authentication across ALL non-exempt routes (including `/chat/completions`, `/v1/*`).
  if (!verify_bearer_auth(cfg_.api_key, req.method, req.path, req.header("authorization"))) {
    send_json_error(csock, 401, "Unauthorized", "Invalid or missing Bearer API key", cors_origin);
    return;
  }

  if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
    send_http_response(csock, 200, "OK", "text/html; charset=utf-8", playground_html_view(), cors_origin);
    return;
  }

  if ((req.method == "GET" || req.method == "HEAD") && (req.path == "/health" || req.path == "/v1/health")) {
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("status").value("ok");
    jw.key("model").value(cfg_.model_id);
    jw.key("family").value(model::family_name(target_.spec().family));
    jw.key("dflash").value(dflash_drafter_ != nullptr);
    jw.key("vision").value(vision_encoder_ != nullptr);
    if (vision_encoder_) {
      jw.key("vision_mode").value(vision::vision_mode_name(vision_encoder_->placement().effective_mode));
      jw.key("vision_vram_layers").value(vision_encoder_->placement().vram_layers);
      jw.key("vision_total_layers").value(vision_encoder_->placement().total_layers);
    }
    jw.key("spec_window").value(cfg_.default_spec_window);
    jw.key("max_context").value(cfg_.max_context);
    jw.end_object();
    send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin,
                       /*head_only=*/(req.method == "HEAD"));
    return;
  }

  if (req.method == "GET" && req.path == "/v1/models") {
    const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("object").value("list");
    jw.key("data").begin_array();
    jw.begin_object();
    jw.key("id").value(cfg_.model_id);
    jw.key("object").value("model");
    jw.key("created").value(now_s);
    jw.key("owned_by").value("voltaxceed-dense");
    jw.end_object();
    jw.end_array();
    jw.end_object();
    send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin);
    return;
  }

  if (req.method == "GET" && req.path.starts_with("/v1/models/") && req.path.size() > 11u) {
    const std::string_view raw_id = std::string_view(req.path).substr(11);
    std::string req_id;
    if (!percent_decode_uri_segment(raw_id, req_id)) {
      send_json_error(csock, 400, "Bad Request", "Malformed percent-encoding in model ID", cors_origin);
      return;
    }
    if (req_id != cfg_.model_id) {
      send_json_error(csock, 404, "Not Found", "Model not found: " + req_id, cors_origin);
      return;
    }
    const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cfg_.model_id);
    jw.key("object").value("model");
    jw.key("created").value(now_s);
    jw.key("owned_by").value("voltaxceed-dense");
    jw.end_object();
    send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin);
    return;
  }

  const bool is_completions_ep = (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions"));
  const bool is_chat_ep = (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions"));
  if (!is_chat_ep && !is_completions_ep) {
    send_json_error(csock, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path, cors_origin);
    return;
  }

  JsonValue body;
  try {
    body = JsonValue::parse(req.body);
  } catch (const std::exception& e) {
    send_json_error(csock, 400, "Bad Request", std::string("Malformed JSON request: ") + e.what(), cors_origin);
    return;
  }
  if (!body.is_object()) {
    send_json_error(csock, 400, "Bad Request", "Request JSON root must be an object", cors_origin);
    return;
  }

  const bool stream = body.find("stream") ? body.find("stream")->as_bool(false) : false;
  bool include_usage_chunk = false;
  if (const JsonValue* so = body.find("stream_options"); so && so->is_object()) {
    if (const JsonValue* iu = so->find("include_usage")) include_usage_chunk = iu->as_bool(false);
  }

  spec::SpecConfig scfg;
  scfg.window_size = cfg_.default_spec_window;
  int max_tokens = 512;
  std::string param_err;
  if (!parse_sampling_from_json(body, cfg_.max_context, target_.spec().n_vocab, scfg, max_tokens, param_err)) {
    send_json_error(csock, 400, "Bad Request", param_err, cors_origin);
    return;
  }
  const std::vector<std::string> stop_seqs = parse_stop_sequences(body);

  // =========================================================================
  // Legacy OpenAI Text Completions: `POST /v1/completions`
  // =========================================================================
  if (is_completions_ep) {
    std::string prompt_str;
    std::string prompt_err;
    if (!parse_completions_prompt(body, prompt_str, prompt_err)) {
      send_json_error(csock, 400, "Bad Request", prompt_err, cors_origin);
      return;
    }
    const bool echo = body.find("echo") ? body.find("echo")->as_bool(false) : false;
    const std::vector<int32_t> prompt_ids = tok_.encode(prompt_str, /*add_bos_override=*/false, /*parse_special=*/false);
    if (prompt_ids.empty()) {
      send_json_error(csock, 400, "Bad Request", "Encoded prompt is empty", cors_origin);
      return;
    }

    std::lock_guard<std::mutex> lock(engine_mu_);
    const uint64_t req_num = ++req_seq_;
    const std::string cmpl_id = "cmpl-vxd-" + std::to_string(req_num);
    const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

    const int prompt_len = static_cast<int>(prompt_ids.size());
    const int avail_gen = cfg_.max_context - prompt_len - 16;
    if (avail_gen < 1) {
      send_json_error(csock, 400, "Bad Request",
                      "Prompt length (" + std::to_string(prompt_len) + " tokens) exceeds server --ctx " +
                          std::to_string(cfg_.max_context),
                      cors_origin);
      return;
    }
    max_tokens = std::min(max_tokens, avail_gen);

    const size_t lcp = compute_kv_prefix_lcp(prompt_ids, {}, {});

    bool sse_headers_sent = false;
    bool client_disconnected = false;
    std::string acc_text = echo ? prompt_str : "";
    tok::StreamDecoder text_dec(tok_);
    StopSequenceFilter stop_filter(stop_seqs);

    auto ensure_cmpl_sse_headers = [&]() -> bool {
      if (sse_headers_sent) return !client_disconnected;
      sse_headers_sent = true;
      if (!send_sse_http_headers(csock, cors_origin)) {
        client_disconnected = true;
        return false;
      }
      return true;
    };

    auto send_cmpl_sse = [&](std::string_view text, const char* finish_reason_opt) -> bool {
      if (!ensure_cmpl_sse_headers()) return false;
      vx::JsonWriter jw;
      jw.begin_object();
      jw.key("id").value(cmpl_id);
      jw.key("object").value("text_completion");
      jw.key("created").value(created_ts);
      jw.key("model").value(cfg_.model_id);
      jw.key("choices").begin_array();
      jw.begin_object();
      jw.key("text").value(text);
      jw.key("index").value(0);
      if (finish_reason_opt) jw.key("finish_reason").value(finish_reason_opt);
      else jw.key("finish_reason").null();
      jw.end_object();
      jw.end_array();
      jw.end_object();
      if (!send_all(csock, "data: " + jw.str() + "\n\n")) {
        client_disconnected = true;
        return false;
      }
      return true;
    };

    if (stream && echo && !prompt_str.empty()) {
      if (!send_cmpl_sse(prompt_str, nullptr)) return;
    }

    scfg.relax_r = (scfg.temperature <= 0.0f) ? cfg_.default_relax_r : 0.0f;
    scfg.relax_r_prose = (scfg.temperature <= 0.0f) ? cfg_.default_relax_r_prose : 0.0f;
    scfg.adaptive_relax = true;
    scfg.extra_eos_ids = extra_eos_ids_;
    scfg.tokenizer = &tok_;
    scfg.reuse_prefix_len = static_cast<int>(lcp);
    scfg.preserve_kv_on_exit = true;
    scfg.on_token = [&](int32_t tok_id) -> bool {
      if (stop_requested_.load(std::memory_order_relaxed)) return false;
      const std::string piece = text_dec.push(tok_id, /*skip_special=*/true);
      if (piece.empty()) return true;
      std::string emit_chunk;
      const bool matched_stop = stop_filter.push(piece, emit_chunk);
      if (!emit_chunk.empty()) {
        acc_text += emit_chunk;
        if (stream && !send_cmpl_sse(emit_chunk, nullptr)) return false;
      }
      return !matched_stop;
    };

    spec::SpecResult res;
    if (!execute_generation_locked(sock_handle, cors_origin, prompt_ids, max_tokens, scfg,
                                   {}, {}, sse_headers_sent, client_disconnected, res)) {
      return;
    }

    const std::string ctail = text_dec.flush();
    if (!ctail.empty()) {
      std::string emit_tail;
      (void)stop_filter.push(ctail, emit_tail);
      if (!emit_tail.empty()) {
        acc_text += emit_tail;
        if (stream && !client_disconnected) (void)send_cmpl_sse(emit_tail, nullptr);
      }
    }
    const std::string held_tail = stop_filter.flush();
    if (!held_tail.empty()) {
      acc_text += held_tail;
      if (stream && !client_disconnected) (void)send_cmpl_sse(held_tail, nullptr);
    }

    const int reported_completion_tokens =
        std::max(0, static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0));
    const char* finish_reason = (res.hit_stop_token || stop_filter.hit_stop()) ? "stop" : "length";

    if (stream) {
      if (client_disconnected) return;
      if (!send_cmpl_sse("", finish_reason)) return;
      send_sse_usage_and_done(csock, cmpl_id, "text_completion", created_ts, cfg_.model_id,
                              include_usage_chunk, prompt_len, reported_completion_tokens, res);
      return;
    }

    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("text_completion");
    jw.key("created").value(created_ts);
    jw.key("model").value(cfg_.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("text").value(acc_text);
    jw.key("index").value(0);
    jw.key("finish_reason").value(finish_reason);
    jw.end_object();
    jw.end_array();
    write_usage_and_telemetry(jw, prompt_len, reported_completion_tokens, res);
    jw.end_object();
    send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin);
    return;
  }

  // =========================================================================
  // OpenAI Chat Completions: `POST /v1/chat/completions`
  // =========================================================================
  const JsonValue* msgs_val = body.find("messages");
  if (!msgs_val || !msgs_val->is_array() || msgs_val->arr.empty()) {
    send_json_error(csock, 400, "Bad Request", "'messages' must be a non-empty array", cors_origin);
    return;
  }

  std::vector<ChatMessage> messages;
  messages.reserve(msgs_val->arr.size());
  for (const auto& item : msgs_val->arr) {
    if (!item.is_object()) {
      send_json_error(csock, 400, "Bad Request", "Each entry in 'messages' must be an object", cors_origin);
      return;
    }
    const JsonValue* role_v = item.find("role");
    if (!role_v || !role_v->is_string()) {
      send_json_error(csock, 400, "Bad Request", "Each message requires a string 'role'", cors_origin);
      return;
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

  // Parse OpenAI `tools` and `tool_choice`.
  std::vector<ToolDef> tools;
  if (const JsonValue* tv = body.find("tools"); tv && !tv->is_null()) {
    if (!tv->is_array()) {
      send_json_error(csock, 400, "Bad Request", "'tools' must be an array", cors_origin);
      return;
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
      if (!td.name.empty()) tools.push_back(std::move(td));
    }
  }
  ToolCallPolicy tool_policy;
  std::string tool_choice_err;
  if (!parse_tool_choice_policy(body.find("tool_choice"), tools, tool_policy, tool_choice_err)) {
    send_json_error(csock, 400, "Bad Request", tool_choice_err, cors_origin);
    return;
  }
  std::string tool_choice = "auto";
  if (tool_policy.mode == ToolChoiceMode::None) tool_choice = "none";
  else if (tool_policy.mode == ToolChoiceMode::Required) tool_choice = "required";
  else if (tool_policy.mode == ToolChoiceMode::Specific) tool_choice = tool_policy.forced_name;

  const bool is_muse = (target_.spec().family == model::Family::MuseGlimmer);
  bool enable_thinking = false;
  bool explicit_thinking = false;
  std::string reasoning_effort = is_muse ? "auto" : "";

  // Proper precedence: top-level keys first, then `chat_template_kwargs` overrides ONLY for keys actually present!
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
                        "response_format.type='json_schema' requires a 'json_schema.schema' object", cors_origin);
        return;
      }
      schema_json = schema_obj->dump();
      enable_thinking = false;
      if (is_muse) reasoning_effort = "none";
    } else if (rf_type == "json_object") {
      if (const JsonValue* schema_obj = rf->find("schema"); schema_obj && schema_obj->is_object()) {
        schema_json = schema_obj->dump();
      } else {
        schema_json = R"({"type":"object"})";
      }
      enable_thinking = false;
      if (is_muse) reasoning_effort = "none";
    } else if (rf_type != "text") {
      send_json_error(csock, 400, "Bad Request", "Unsupported response_format.type: " + rf_type, cors_origin);
      return;
    }
  }

  std::vector<std::string> all_image_sources;
  for (const auto& m : messages) {
    for (const auto& src : m.images) all_image_sources.push_back(src);
  }
  if (!all_image_sources.empty() && !vision_encoder_) {
    send_json_error(csock, 400, "Bad Request",
                    "Image inputs require starting vxd serve with --mmproj <vision.gguf>", cors_origin);
    return;
  }

  const bool has_json_schema = !schema_json.empty();
  {
    std::string tc_runtime_err;
    if (!validate_tool_choice_runtime_support(
            target_.spec().family, tool_policy, has_json_schema, tc_runtime_err)) {
      send_json_error(csock, 400, "Bad Request", tc_runtime_err, cors_origin);
      return;
    }
  }
  if (is_muse && !explicit_thinking && !has_json_schema) {
    enable_thinking = should_use_muse_thinking_auto(messages, /*has_json_schema=*/false);
  }

  const bool active_tools = tool_policy.allows_any_tool();
  const bool muse_thinking_disabled =
      (!enable_thinking) || (reasoning_effort == "none" || reasoning_effort == "off");
  const bool muse_direct_user_prefill =
      is_muse && (has_json_schema || (muse_thinking_disabled && !active_tools));

  const std::vector<int32_t> raw_prompt_ids = encode_chat_messages(
      tok_, target_.spec().family, messages, enable_thinking, reasoning_effort,
      tools, tool_choice, /*force_direct_user_prefill=*/has_json_schema, target_.spec().arch_str);
  if (raw_prompt_ids.empty()) {
    send_json_error(csock, 400, "Bad Request", "Encoded prompt is empty", cors_origin);
    return;
  }

  // Validate & load raw image bytes outside the GPU engine mutex first so invalid/LFI requests fail fast.
  std::vector<std::vector<uint8_t>> raw_img_buffers;
  std::vector<uint64_t> req_img_hashes;
  if (!all_image_sources.empty()) {
    raw_img_buffers.reserve(all_image_sources.size());
    req_img_hashes.reserve(all_image_sources.size());
    try {
      for (const auto& src : all_image_sources) {
        auto bytes = vision::load_image_bytes_from_source(src, cfg_.allow_local_images);
        req_img_hashes.push_back(fnv1a_hash_bytes(bytes));
        raw_img_buffers.push_back(std::move(bytes));
      }
    } catch (const std::exception& e) {
      send_json_error(csock, 400, "Bad Request", std::string("Image load rejected: ") + e.what(), cors_origin);
      return;
    }
  }

  // Serialize GPU/CPU hybrid engine & vision encoder access across requests.
  std::lock_guard<std::mutex> lock(engine_mu_);
  const uint64_t req_num = ++req_seq_;
  const std::string cmpl_id = "chatcmpl-vxd-" + std::to_string(req_num);
  const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

  if (const cudaError_t dev_err = cudaSetDevice(target_.device_id()); dev_err != cudaSuccess) {
    (void)cudaGetLastError();
    send_json_error(csock, 500, "Internal Server Error",
                    std::string("CUDA device selection failed (device=") +
                        std::to_string(target_.device_id()) + "): " + cudaGetErrorString(dev_err),
                    cors_origin);
    return;
  }

  std::vector<int32_t> prompt_ids;
  std::vector<vision::VisionEncodeResult> req_img_results;
  std::vector<engine::MultimodalEmbedSpan> mm_spans;
  if (!raw_img_buffers.empty()) {
    req_img_results.reserve(raw_img_buffers.size());
    try {
      for (size_t i = 0; i < raw_img_buffers.size(); ++i) {
        if (i < cached_img_hashes_.size() && cached_img_hashes_[i] == req_img_hashes[i]) {
          req_img_results.push_back(cached_img_results_[i]);
        } else {
          const auto rgb = vision::decode_image_bytes(raw_img_buffers[i]);
          req_img_results.push_back(vision_encoder_->encode_rgb(rgb));
        }
      }
      expand_vision_placeholders(raw_prompt_ids, req_img_results, vision_encoder_->spec(), prompt_ids, mm_spans);
    } catch (const std::exception& e) {
      send_json_error(csock, 400, "Bad Request", std::string("Vision encoding failed: ") + e.what(), cors_origin);
      return;
    }
  } else {
    prompt_ids = raw_prompt_ids;
  }

  const int prompt_len = static_cast<int>(prompt_ids.size());
  const int avail_gen = cfg_.max_context - prompt_len - 16;
  if (avail_gen < 1) {
    send_json_error(csock, 400, "Bad Request",
                    "Prompt length (" + std::to_string(prompt_len) + " tokens) exceeds server --ctx " +
                        std::to_string(cfg_.max_context),
                    cors_origin);
    return;
  }
  max_tokens = std::min(max_tokens, avail_gen);

  std::unique_ptr<spec::JsonSchemaGrammar> grammar;
  if (has_json_schema) {
    try {
      if (!vocab_trie_) vocab_trie_ = spec::VocabByteTrie::build(tok_);
      grammar = std::make_unique<spec::JsonSchemaGrammar>(schema_json, vocab_trie_, all_end_toks_);
    } catch (const std::exception& e) {
      send_json_error(csock, 400, "Bad Request", std::string("Invalid JSON Schema: ") + e.what(), cors_origin);
      return;
    }
  }

  // Compute Longest-Common-Prefix against committed KV cache state (`[0 .. prompt_len - 1)` so >= 1 token prefills).
  const size_t lcp = compute_kv_prefix_lcp(prompt_ids, req_img_hashes, mm_spans);

  bool sse_headers_sent = false;
  bool client_disconnected = false;
  bool hit_foreign_turn = false;
  bool in_thinking = (!is_muse) && enable_thinking && (thought_end_tok_id_ >= 0);
  std::string acc_content;
  std::string acc_reasoning;
  std::vector<ToolCall> all_tool_calls;
  tok::StreamDecoder content_dec(tok_);
  tok::StreamDecoder reasoning_dec(tok_);
  StopSequenceFilter stop_filter(stop_seqs);

  // When `tool_choice` requires a tool call (`required` or specific function), hold SSE output until
  // at least one allowed tool call is confirmed so disallowed/unfulfilled turns never stream invalidly.
  struct BufferedSseEvent {
    std::string field;
    std::string text;
  };
  bool sse_released = !(stream && tool_policy.requires_tool_call());
  std::vector<BufferedSseEvent> buffered_sse;

  std::unique_ptr<MuseStreamParser> muse_parser;
  if (is_muse) {
    muse_parser = std::make_unique<MuseStreamParser>(
        tok_,
        muse_direct_user_prefill ? MuseStreamParser::State::BodyUser : MuseStreamParser::State::HeaderAccum,
        muse_start_tok_id_,
        content_start_tok_id_,
        thought_end_tok_id_,
        muse_eot_tok_id_,
        active_tools ? &tools : nullptr,
        /*initial_call_seq=*/req_num * 1000ull,
        &tool_policy);
  }

  auto ensure_sse_headers = [&]() -> bool {
    if (sse_headers_sent) return !client_disconnected;
    sse_headers_sent = true;

    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(created_ts);
    jw.key("model").value(cfg_.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(0);
    jw.key("delta").begin_object();
    jw.key("role").value("assistant");
    jw.key("content").value("");
    jw.end_object();
    jw.key("finish_reason").null();
    jw.end_object();
    jw.end_array();
    jw.end_object();

    if (!send_sse_http_headers(csock, cors_origin, "data: " + jw.str() + "\n\n")) {
      client_disconnected = true;
      return false;
    }
    return true;
  };

  auto send_sse_delta_now = [&](std::string_view field_name, std::string_view text) -> bool {
    if (text.empty()) return true;
    if (!ensure_sse_headers()) return false;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(created_ts);
    jw.key("model").value(cfg_.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(0);
    jw.key("delta").begin_object();
    jw.key(field_name).value(text);
    jw.end_object();
    jw.key("finish_reason").null();
    jw.end_object();
    jw.end_array();
    jw.end_object();

    const std::string frame = "data: " + jw.str() + "\n\n";
    if (!send_all(csock, frame)) {
      client_disconnected = true;
      return false;
    }
    return true;
  };

  auto flush_buffered_sse = [&]() -> bool {
    if (sse_released) return !client_disconnected;
    sse_released = true;
    for (const auto& ev : buffered_sse) {
      if (!send_sse_delta_now(ev.field, ev.text)) return false;
    }
    buffered_sse.clear();
    return true;
  };

  auto send_sse_delta = [&](std::string_view field_name, std::string_view text) -> bool {
    if (text.empty()) return true;
    if (!sse_released) {
      buffered_sse.push_back(BufferedSseEvent{std::string(field_name), std::string(text)});
      return true;
    }
    return send_sse_delta_now(field_name, text);
  };

  auto send_sse_tool_call = [&](size_t tc_index, const ToolCall& tc) -> bool {
    if (!flush_buffered_sse()) return false;
    if (!ensure_sse_headers()) return false;
    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(created_ts);
    jw.key("model").value(cfg_.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(0);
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

    if (!send_all(csock, "data: " + jw.str() + "\n\n")) {
      client_disconnected = true;
      return false;
    }
    return true;
  };

  auto emit_muse_step = [&](const MuseStreamParser::StepOutput& step) -> bool {
    if (!step.reasoning_delta.empty()) {
      acc_reasoning += step.reasoning_delta;
      if (stream && !send_sse_delta("reasoning_content", step.reasoning_delta)) return false;
    }
    if (!step.content_delta.empty()) {
      std::string emit_chunk;
      const bool matched_stop = stop_filter.push(step.content_delta, emit_chunk);
      if (!emit_chunk.empty()) {
        acc_content += emit_chunk;
        if (stream && !send_sse_delta("content", emit_chunk)) return false;
      }
      if (matched_stop) return false;
    }
    for (const auto& tc : step.completed_tool_calls) {
      if (!tool_policy.is_tool_allowed(tc.name)) continue;
      const size_t tc_idx = all_tool_calls.size();
      all_tool_calls.push_back(tc);
      if (stream && !send_sse_tool_call(tc_idx, tc)) return false;
    }
    if (step.hit_foreign_turn_header) {
      hit_foreign_turn = true;
      return false;
    }
    return true;
  };

  scfg.relax_r = (scfg.temperature <= 0.0f && !grammar) ? cfg_.default_relax_r : 0.0f;
  scfg.relax_r_prose = (scfg.temperature <= 0.0f && !grammar) ? cfg_.default_relax_r_prose : 0.0f;
  scfg.adaptive_relax = true;
  scfg.extra_eos_ids = extra_eos_ids_;
  scfg.grammar = grammar.get();
  scfg.tokenizer = &tok_;
  scfg.reuse_prefix_len = static_cast<int>(lcp);
  scfg.preserve_kv_on_exit = true;
  scfg.mm_spans = std::move(mm_spans);
  if (thought_end_tok_id_ >= 0) scfg.prose_reset_token_ids.push_back(thought_end_tok_id_);
  if (content_start_tok_id_ >= 0) scfg.prose_reset_token_ids.push_back(content_start_tok_id_);
  if (muse_start_tok_id_ >= 0) scfg.prose_reset_token_ids.push_back(muse_start_tok_id_);

  scfg.on_token = [&](int32_t tok_id) -> bool {
    if (stop_requested_.load(std::memory_order_relaxed)) return false;
    if (muse_parser) {
      const auto step = muse_parser->push(tok_id);
      return emit_muse_step(step);
    }
    if (in_thinking) {
      if (tok_id == thought_end_tok_id_) {
        const std::string tail = reasoning_dec.flush();
        if (!tail.empty()) {
          acc_reasoning += tail;
          if (stream && !send_sse_delta("reasoning_content", tail)) return false;
        }
        in_thinking = false;
        return true;
      }
      const std::string piece = reasoning_dec.push(tok_id, /*skip_special=*/true);
      if (!piece.empty()) {
        acc_reasoning += piece;
        if (stream && !send_sse_delta("reasoning_content", piece)) return false;
      }
      return true;
    }

    const std::string piece = content_dec.push(tok_id, /*skip_special=*/true);
    if (piece.empty()) return true;

    std::string emit_chunk;
    const bool matched_stop = stop_filter.push(piece, emit_chunk);
    if (!emit_chunk.empty()) {
      acc_content += emit_chunk;
      if (stream && !send_sse_delta("content", emit_chunk)) return false;
    }
    return !matched_stop;
  };

  spec::SpecResult res;
  if (!execute_generation_locked(sock_handle, cors_origin, prompt_ids, max_tokens, scfg,
                                 std::move(req_img_hashes), std::move(req_img_results),
                                 sse_headers_sent, client_disconnected, res)) {
    return;
  }

  const bool hit_length = !res.hit_stop_token && !stop_filter.hit_stop() &&
                          !hit_foreign_turn && !res.stopped_by_callback;

  // Flush any trailing partial UTF-8 bytes, tool calls, or held-back non-matching stop prefix:
  if (muse_parser) {
    const auto tail_step = muse_parser->flush(/*truncated=*/hit_length);
    (void)emit_muse_step(tail_step);
    const std::string held_tail = stop_filter.flush();
    if (!held_tail.empty()) {
      acc_content += held_tail;
      if (stream && !client_disconnected) (void)send_sse_delta("content", held_tail);
    }
  } else if (in_thinking) {
    const std::string rtail = reasoning_dec.flush();
    if (!rtail.empty()) {
      acc_reasoning += rtail;
      if (stream && !client_disconnected) (void)send_sse_delta("reasoning_content", rtail);
    }
  } else {
    const std::string ctail = content_dec.flush();
    if (!ctail.empty()) {
      std::string emit_tail;
      (void)stop_filter.push(ctail, emit_tail);
      if (!emit_tail.empty()) {
        acc_content += emit_tail;
        if (stream && !client_disconnected) (void)send_sse_delta("content", emit_tail);
      }
    }
    const std::string held_tail = stop_filter.flush();
    if (!held_tail.empty()) {
      acc_content += held_tail;
      if (stream && !client_disconnected) (void)send_sse_delta("content", held_tail);
    }
  }

  // Enforce `tool_choice: "required"` or forced single function when generation completed without hitting max_tokens.
  if (!hit_length && tool_policy.requires_tool_call() && all_tool_calls.empty()) {
    const std::string req_msg =
        (tool_policy.mode == ToolChoiceMode::Specific)
            ? ("Required tool '" + tool_policy.forced_name + "' was not called by the model")
            : "Model did not produce a required tool call";
    if (!sse_headers_sent) {
      send_json_error(csock, 500, "Internal Server Error", req_msg, cors_origin);
    } else if (!client_disconnected) {
      send_sse_error_and_done(csock, 500, req_msg);
    }
    return;
  }

  const int completion_tokens = static_cast<int>(res.tokens.size()) - (res.hit_stop_token ? 1 : 0);
  const int reported_completion_tokens = std::max(0, completion_tokens);
  const std::string_view finish_reason =
      hit_length
          ? "length"
          : (!all_tool_calls.empty() ? "tool_calls" : "stop");

  std::printf("[REQ #%llu] prompt=%d (reused=%d, prefill=%d in %.1f ms) | gen=%d tok in %.1f ms (%.2f tok/s, E[tau]=%.2f) | stream=%s%s%s\n",
              static_cast<unsigned long long>(req_num),
              prompt_len,
              res.reused_prefix_tokens,
              res.prefilled_tokens,
              res.prefill_ms,
              reported_completion_tokens,
              res.gen_ms,
              res.tok_per_sec(),
              res.mean_tau(),
              stream ? "yes" : "no",
              grammar ? " | json_schema" : "",
              !all_tool_calls.empty() ? " | tool_calls" : "");

  if (stream) {
    if (client_disconnected) return;
    if (!flush_buffered_sse()) return;
    if (!ensure_sse_headers()) return;

    vx::JsonWriter jw;
    jw.begin_object();
    jw.key("id").value(cmpl_id);
    jw.key("object").value("chat.completion.chunk");
    jw.key("created").value(created_ts);
    jw.key("model").value(cfg_.model_id);
    jw.key("choices").begin_array();
    jw.begin_object();
    jw.key("index").value(0);
    jw.key("delta").begin_object().end_object();
    jw.key("finish_reason").value(finish_reason);
    jw.end_object();
    jw.end_array();
    jw.end_object();

    if (!send_all(csock, "data: " + jw.str() + "\n\n")) return;
    send_sse_usage_and_done(csock, cmpl_id, "chat.completion.chunk", created_ts, cfg_.model_id,
                            include_usage_chunk, prompt_len, reported_completion_tokens, res);
    return;
  }

  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(cmpl_id);
  jw.key("object").value("chat.completion");
  jw.key("created").value(created_ts);
  jw.key("model").value(cfg_.model_id);
  jw.key("choices").begin_array();
  jw.begin_object();
  jw.key("index").value(0);
  jw.key("message").begin_object();
  jw.key("role").value("assistant");
  if (!all_tool_calls.empty() && acc_content.empty()) {
    jw.key("content").null();
  } else {
    jw.key("content").value(acc_content);
  }
  if (!acc_reasoning.empty()) {
    jw.key("reasoning_content").value(acc_reasoning);
  }
  if (!all_tool_calls.empty()) {
    write_tool_calls_array(jw, all_tool_calls, /*with_index=*/false);
  }
  jw.end_object();
  jw.key("finish_reason").value(finish_reason);
  jw.end_object();
  jw.end_array();
  write_usage_and_telemetry(jw, prompt_len, reported_completion_tokens, res);
  jw.end_object();

  send_http_response(csock, 200, "OK", "application/json; charset=utf-8", jw.str(), cors_origin);
}

#endif  // AXD_HAVE_CUDA

}  // namespace axd::server
