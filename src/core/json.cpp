#include "core/json.h"

#include <cmath>
#include <cstdio>

namespace vx {

std::string json_escape(std::string_view s) {
  std::string o;
  o.reserve(s.size() + 2);
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80u) {
      switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\b': o += "\\b"; break;
        case '\f': o += "\\f"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
          if (c < 0x20u) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", static_cast<unsigned>(c));
            o += b;
          } else {
            o += static_cast<char>(c);
          }
          break;
      }
      ++i;
      continue;
    }
    // Validate RFC 3629 UTF-8 sequences; replace any ill-formed bytes with U+FFFD so JSON is always valid UTF-8.
    if (c >= 0xC2u && c <= 0xDFu) {
      if (i + 1 < n) {
        const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        if (b1 >= 0x80u && b1 <= 0xBFu) {
          o.append(s.data() + i, 2);
          i += 2;
          continue;
        }
      }
      o += "\xEF\xBF\xBD";
      ++i;
      continue;
    }
    if (c >= 0xE0u && c <= 0xEFu) {
      const unsigned char b1_min = (c == 0xE0u) ? 0xA0u : 0x80u;
      const unsigned char b1_max = (c == 0xEDu) ? 0x9Fu : 0xBFu;
      if (i + 1 < n) {
        const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        if (b1 >= b1_min && b1 <= b1_max) {
          if (i + 2 < n) {
            const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            if (b2 >= 0x80u && b2 <= 0xBFu) {
              o.append(s.data() + i, 3);
              i += 3;
              continue;
            }
          }
          o += "\xEF\xBF\xBD";
          i += 2;
          continue;
        }
      }
      o += "\xEF\xBF\xBD";
      ++i;
      continue;
    }
    if (c >= 0xF0u && c <= 0xF4u) {
      const unsigned char b1_min = (c == 0xF0u) ? 0x90u : 0x80u;
      const unsigned char b1_max = (c == 0xF4u) ? 0x8Fu : 0xBFu;
      if (i + 1 < n) {
        const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        if (b1 >= b1_min && b1 <= b1_max) {
          if (i + 2 < n) {
            const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            if (b2 >= 0x80u && b2 <= 0xBFu) {
              if (i + 3 < n) {
                const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
                if (b3 >= 0x80u && b3 <= 0xBFu) {
                  o.append(s.data() + i, 4);
                  i += 4;
                  continue;
                }
              }
              o += "\xEF\xBF\xBD";
              i += 3;
              continue;
            }
          }
          o += "\xEF\xBF\xBD";
          i += 2;
          continue;
        }
      }
      o += "\xEF\xBF\xBD";
      ++i;
      continue;
    }
    o += "\xEF\xBF\xBD";
    ++i;
  }
  return o;
}

void JsonWriter::sep() {
  if (after_key_) {
    after_key_ = false;
    return;
  }
  if (!first_.empty()) {
    if (!first_.back()) out_ += ',';
    first_.back() = false;
  }
}

JsonWriter& JsonWriter::begin_object() { sep(); out_ += '{'; first_.push_back(true); return *this; }
JsonWriter& JsonWriter::end_object() { out_ += '}'; first_.pop_back(); return *this; }
JsonWriter& JsonWriter::begin_array() { sep(); out_ += '['; first_.push_back(true); return *this; }
JsonWriter& JsonWriter::end_array() { out_ += ']'; first_.pop_back(); return *this; }

JsonWriter& JsonWriter::key(std::string_view k) {
  sep();
  out_ += '"';
  out_ += json_escape(k);
  out_ += "\":";
  after_key_ = true;
  return *this;
}

JsonWriter& JsonWriter::value(std::string_view v) {
  sep();
  out_ += '"';
  out_ += json_escape(v);
  out_ += '"';
  return *this;
}

JsonWriter& JsonWriter::value(double v) {
  sep();
  if (!std::isfinite(v)) {
    out_ += "null";
  } else {
    char b[32];
    std::snprintf(b, sizeof b, "%.9g", v);
    out_ += b;
  }
  return *this;
}

JsonWriter& JsonWriter::value(int64_t v) { sep(); out_ += std::to_string(v); return *this; }
JsonWriter& JsonWriter::value(uint64_t v) { sep(); out_ += std::to_string(v); return *this; }
JsonWriter& JsonWriter::value(bool v) { sep(); out_ += v ? "true" : "false"; return *this; }
JsonWriter& JsonWriter::null() { sep(); out_ += "null"; return *this; }
JsonWriter& JsonWriter::raw(std::string_view raw_json) { sep(); out_.append(raw_json); return *this; }

}  // namespace vx
