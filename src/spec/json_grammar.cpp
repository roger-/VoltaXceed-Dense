#include "spec/json_grammar.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "core/error.h"
#include "core/json.h"

namespace axd::spec {

namespace {

enum Phase : uint8_t {
  kArrOpen = 1,
  kArrFirstOrEnd,
  kArrAfterElem,
  kArrNextElem,

  kObjOpen,
  kObjFirstKeyOrEnd,
  kObjInKey,
  kObjKeyEsc,
  kObjKeyHex,
  kObjKeyAfterHiSurr,
  kObjKeyAfterHiEsc,
  kObjKeyAfterHiHex,
  kObjColon,
  kObjVal,
  kObjAfterVal,
  kObjNextKey,

  kStrOpen,
  kStrBody,
  kStrEsc,
  kStrHex,

  kIntStart,
  kIntAfterSign,
  kIntZeroDone,
  kIntDigits,

  kNumStart,
  kNumAfterSign,
  kNumIntZero,
  kNumIntDigits,
  kNumDot,
  kNumFracDigits,
  kNumExpSign,
  kNumExpAfterSign,
  kNumExpDigits,

  kBoolOpen,
  kBoolTrue,
  kBoolFalse,

  kNullOpen,
  kNullBody,

  kAnyStart,

  kEnumStart,
  kEnumBody,

  kUnionStart,
};

constexpr uint8_t kMaxWsRun = 8;
constexpr uint16_t kMaxObjKeyBytes = 256;
constexpr int kMaxSchemaParseDepth = 64;
constexpr size_t kMaxMaskCacheEntries = 4096;

inline bool is_json_ws(uint8_t b) {
  return b == ' ' || b == '\n' || b == '\r' || b == '\t';
}

inline bool is_hex_digit(uint8_t b) {
  return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

inline uint8_t hex_nibble(uint8_t b) {
  if (b >= '0' && b <= '9') return static_cast<uint8_t>(b - '0');
  if (b >= 'a' && b <= 'f') return static_cast<uint8_t>(10 + (b - 'a'));
  return static_cast<uint8_t>(10 + (b - 'A'));
}

bool decode_utf8_at(std::string_view s, size_t pos, uint32_t& cp_out) {
  if (pos >= s.size()) return false;
  const uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if (b0 < 0x80u) {
    cp_out = b0;
    return true;
  }
  if (b0 >= 0xC2u && b0 <= 0xDFu && pos + 1 < s.size()) {
    cp_out = ((static_cast<uint32_t>(b0) & 0x1Fu) << 6) |
             (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1])) & 0x3Fu);
    return true;
  }
  if (b0 >= 0xE0u && b0 <= 0xEFu && pos + 2 < s.size()) {
    cp_out = ((static_cast<uint32_t>(b0) & 0x0Fu) << 12) |
             ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1])) & 0x3Fu) << 6) |
             (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2])) & 0x3Fu);
    return true;
  }
  if (b0 >= 0xF0u && b0 <= 0xF4u && pos + 3 < s.size()) {
    cp_out = ((static_cast<uint32_t>(b0) & 0x07u) << 18) |
             ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1])) & 0x3Fu) << 12) |
             ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2])) & 0x3Fu) << 6) |
             (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 3])) & 0x3Fu);
    return true;
  }
  return false;
}

bool is_structural_schema_keyword(std::string_view k) {
  return k == "$ref" || k == "const" || k == "enum" || k == "type" ||
         k == "properties" || k == "required" || k == "additionalProperties" ||
         k == "items" || k == "anyOf" || k == "oneOf" || k == "allOf" || k == "not";
}

void append_utf8_codepoint(std::string& out, uint32_t cp) {
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp < 0x10000u) {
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

// Minimal recursive JSON DOM used solely for compiling `json_schema` objects at prompt load time.
struct MiniJson {
  enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool bval = false;
  double nval = 0.0;
  std::string nraw;
  std::string sval;
  std::vector<MiniJson> arr;
  std::vector<std::pair<std::string, MiniJson>> obj;

  const MiniJson* find(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }

  std::string dump_canonical() const {
    switch (type) {
      case Type::Null: return "null";
      case Type::Bool: return bval ? "true" : "false";
      case Type::Number: return nraw.empty() ? "0" : nraw;
      case Type::String: return "\"" + vx::json_escape(sval) + "\"";
      case Type::Array: {
        std::string o = "[";
        for (size_t i = 0; i < arr.size(); ++i) {
          if (i > 0) o.push_back(',');
          o += arr[i].dump_canonical();
        }
        o.push_back(']');
        return o;
      }
      case Type::Object: {
        std::string o = "{";
        for (size_t i = 0; i < obj.size(); ++i) {
          if (i > 0) o.push_back(',');
          o.push_back('"');
          o += vx::json_escape(obj[i].first);
          o += "\":";
          o += obj[i].second.dump_canonical();
        }
        o.push_back('}');
        return o;
      }
    }
    return "null";
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(std::string_view src) : s_(src) {}

  MiniJson parse() {
    skip_ws();
    if (pos_ >= s_.size()) vx::fail("json_schema parser: empty schema");
    MiniJson v = parse_val(0);
    skip_ws();
    if (pos_ != s_.size()) vx::fail("json_schema parser: trailing characters at byte {}", pos_);
    return v;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() && is_json_ws(static_cast<uint8_t>(s_[pos_]))) ++pos_;
  }

  char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
  char get() {
    if (pos_ >= s_.size()) vx::fail("json_schema parser: unexpected EOF");
    return s_[pos_++];
  }

  uint32_t parse_hex4() {
    if (pos_ + 4 > s_.size()) vx::fail("json_schema parser: truncated \\u escape");
    uint32_t cp = 0;
    for (int k = 0; k < 4; ++k) {
      const char ch = s_[pos_++];
      cp <<= 4;
      if (ch >= '0' && ch <= '9') cp |= static_cast<uint32_t>(ch - '0');
      else if (ch >= 'a' && ch <= 'f') cp |= static_cast<uint32_t>(10 + (ch - 'a'));
      else if (ch >= 'A' && ch <= 'F') cp |= static_cast<uint32_t>(10 + (ch - 'A'));
      else vx::fail("json_schema parser: invalid hex digit in \\u escape");
    }
    return cp;
  }

  std::string parse_str() {
    if (get() != '"') vx::fail("json_schema parser: expected '\"'");
    std::string out;
    while (pos_ < s_.size()) {
      const char c = get();
      if (c == '"') return out;
      if (static_cast<uint8_t>(c) < 0x20u) {
        vx::fail("json_schema parser: unescaped control character in string");
      }
      if (c == '\\') {
        const char e = get();
        switch (e) {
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
                  pos_ = saved;
                  cp = 0xFFFDu;
                }
              } else {
                cp = 0xFFFDu;
              }
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
              cp = 0xFFFDu;
            }
            append_utf8_codepoint(out, cp);
            break;
          }
          default:
            vx::fail("json_schema parser: invalid escape '\\{}'", e);
        }
      } else {
        out.push_back(c);
      }
    }
    vx::fail("json_schema parser: unterminated string");
  }

  MiniJson parse_val(int depth) {
    if (depth > kMaxSchemaParseDepth) {
      vx::fail("json_schema parser: nesting depth exceeds {}", kMaxSchemaParseDepth);
    }
    skip_ws();
    const char c = peek();
    if (c == '"') {
      MiniJson v;
      v.type = MiniJson::Type::String;
      v.sval = parse_str();
      return v;
    }
    if (c == '{') {
      get();
      MiniJson v;
      v.type = MiniJson::Type::Object;
      skip_ws();
      if (peek() == '}') {
        get();
        return v;
      }
      while (true) {
        skip_ws();
        std::string k = parse_str();
        skip_ws();
        if (get() != ':') vx::fail("json_schema parser: expected ':'");
        MiniJson child = parse_val(depth + 1);
        v.obj.emplace_back(std::move(k), std::move(child));
        skip_ws();
        const char sep = get();
        if (sep == '}') break;
        if (sep != ',') vx::fail("json_schema parser: expected ',' or '}}'");
      }
      return v;
    }
    if (c == '[') {
      get();
      MiniJson v;
      v.type = MiniJson::Type::Array;
      skip_ws();
      if (peek() == ']') {
        get();
        return v;
      }
      while (true) {
        v.arr.push_back(parse_val(depth + 1));
        skip_ws();
        const char sep = get();
        if (sep == ']') break;
        if (sep != ',') vx::fail("json_schema parser: expected ',' or ']'");
      }
      return v;
    }
    if (s_.substr(pos_, 4) == "true") {
      pos_ += 4;
      MiniJson v;
      v.type = MiniJson::Type::Bool;
      v.bval = true;
      return v;
    }
    if (s_.substr(pos_, 5) == "false") {
      pos_ += 5;
      MiniJson v;
      v.type = MiniJson::Type::Bool;
      v.bval = false;
      return v;
    }
    if (s_.substr(pos_, 4) == "null") {
      pos_ += 4;
      return MiniJson{};
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      const size_t start = pos_;
      if (peek() == '-') ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
        vx::fail("json_schema parser: invalid number at byte {}", start);
      }
      if (s_[pos_] == '0') {
        ++pos_;
      } else {
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
      }
      if (pos_ < s_.size() && s_[pos_] == '.') {
        ++pos_;
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
          vx::fail("json_schema parser: invalid fraction at byte {}", start);
        }
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
      }
      if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
        ++pos_;
        if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
          vx::fail("json_schema parser: invalid exponent at byte {}", start);
        }
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
      }
      MiniJson v;
      v.type = MiniJson::Type::Number;
      v.nraw = std::string(s_.substr(start, pos_ - start));
      errno = 0;
      char* endp = nullptr;
      const double dv = std::strtod(v.nraw.c_str(), &endp);
      if (errno == ERANGE || !endp || *endp != '\0' || !std::isfinite(dv)) {
        vx::fail("json_schema parser: out-of-range or invalid number '{}'", v.nraw);
      }
      v.nval = dv;
      return v;
    }
    vx::fail("json_schema parser: unexpected character '{}'", c);
  }

  std::string_view s_;
  size_t pos_ = 0;
};

const MiniJson* resolve_json_pointer(const MiniJson& root, std::string_view ref) {
  if (ref == "#") return &root;
  if (!ref.starts_with("#/")) return nullptr;
  const MiniJson* cur = &root;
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
    if (cur->type == MiniJson::Type::Object) {
      cur = cur->find(seg);
      if (!cur) return nullptr;
    } else if (cur->type == MiniJson::Type::Array) {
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

}  // namespace

std::shared_ptr<const VocabByteTrie> VocabByteTrie::build(const tok::Tokenizer& tokenizer) {
  auto tr = std::make_shared<VocabByteTrie>();
  const int32_t V = tokenizer.vocab_size();
  tr->n_vocab_ = V;
  tr->offsets_.resize(static_cast<size_t>(V) + 1, 0);
  tr->special_.resize(static_cast<size_t>(V), 0);

  std::vector<std::string> raw_bytes(static_cast<size_t>(V));
  size_t total_blob = 0;
  for (int32_t id = 0; id < V; ++id) {
    const bool sp = tokenizer.is_special(id);
    tr->special_[static_cast<size_t>(id)] = sp ? 1 : 0;
    if (!sp) {
      raw_bytes[static_cast<size_t>(id)] = tokenizer.token_to_bytes(id);
      total_blob += raw_bytes[static_cast<size_t>(id)].size();
    }
  }

  tr->blob_.reserve(total_blob);
  std::vector<int32_t> sorted_ids;
  sorted_ids.reserve(static_cast<size_t>(V));
  for (int32_t id = 0; id < V; ++id) {
    tr->offsets_[static_cast<size_t>(id)] = static_cast<uint32_t>(tr->blob_.size());
    const auto& s = raw_bytes[static_cast<size_t>(id)];
    tr->blob_.append(s);
    if (!tr->special_[static_cast<size_t>(id)] && !s.empty()) {
      sorted_ids.push_back(id);
      tr->max_depth_ = std::max<uint32_t>(tr->max_depth_, static_cast<uint32_t>(s.size()));
    }
  }
  tr->offsets_[static_cast<size_t>(V)] = static_cast<uint32_t>(tr->blob_.size());

  std::sort(sorted_ids.begin(), sorted_ids.end(), [&](int32_t a, int32_t b) {
    const auto sa = tr->token_bytes(a);
    const auto sb = tr->token_bytes(b);
    if (sa != sb) return sa < sb;
    return a < b;
  });

  // Build flat preorder trie from lexicographically sorted byte strings.
  std::vector<uint32_t> open_stack;  // node indices at depths `1 .. cur_depth`
  open_stack.reserve(tr->max_depth_ + 1);

  for (int32_t id : sorted_ids) {
    const std::string_view s = tr->token_bytes(id);
    size_t lcp = 0;
    while (lcp < open_stack.size() && lcp < s.size() &&
           tr->nodes_[open_stack[lcp]].byte == static_cast<uint8_t>(s[lcp])) {
      ++lcp;
    }
    while (open_stack.size() > lcp) {
      const uint32_t closed_idx = open_stack.back();
      open_stack.pop_back();
      tr->nodes_[closed_idx].skip = static_cast<uint32_t>(tr->nodes_.size());
    }
    for (size_t d = lcp; d < s.size(); ++d) {
      const uint32_t new_idx = static_cast<uint32_t>(tr->nodes_.size());
      Node nd{};
      nd.byte = static_cast<uint8_t>(s[d]);
      nd.depth = static_cast<uint16_t>(d + 1);
      nd.tok_beg = static_cast<uint32_t>(tr->tok_ids_.size());
      nd.tok_end = nd.tok_beg;
      tr->nodes_.push_back(nd);
      open_stack.push_back(new_idx);
    }
    if (!open_stack.empty()) {
      Node& leaf = tr->nodes_[open_stack.back()];
      tr->tok_ids_.push_back(id);
      leaf.tok_end = static_cast<uint32_t>(tr->tok_ids_.size());
    }
  }
  while (!open_stack.empty()) {
    const uint32_t closed_idx = open_stack.back();
    open_stack.pop_back();
    tr->nodes_[closed_idx].skip = static_cast<uint32_t>(tr->nodes_.size());
  }

  return tr;
}

std::string_view VocabByteTrie::token_bytes(int32_t token_id) const {
  if (token_id < 0 || token_id >= n_vocab_) return {};
  const uint32_t b = offsets_[static_cast<size_t>(token_id)];
  const uint32_t e = offsets_[static_cast<size_t>(token_id) + 1];
  return std::string_view(blob_).substr(b, e - b);
}

bool VocabByteTrie::is_special(int32_t token_id) const {
  if (token_id < 0 || token_id >= n_vocab_) return true;
  return special_[static_cast<size_t>(token_id)] != 0;
}

JsonSchemaGrammar::JsonSchemaGrammar(std::string_view schema_json,
                                     std::shared_ptr<const VocabByteTrie> trie,
                                     std::vector<int32_t> end_token_ids)
    : trie_(std::move(trie)), end_tokens_(std::move(end_token_ids)) {
  if (!trie_) vx::fail("JsonSchemaGrammar: null VocabByteTrie");

  // Reserve shared generic fallback nodes (`Any`, `String`, `Number`, `Boolean`, `Null`).
  SchemaNode any_nd{};
  any_nd.kind = Kind::Any;
  any_val_idx_ = 0;
  nodes_.push_back(any_nd);

  MiniJsonParser parser(schema_json);
  const MiniJson root_dom = parser.parse();
  if (root_dom.type != MiniJson::Type::Object) {
    vx::fail("JsonSchemaGrammar: root schema must be a JSON object");
  }

  std::unordered_map<std::string, int> ref_cache;

  auto compile_into = [&](auto& self, const MiniJson& dom, int target_idx, int depth) -> int {
    if (depth > kMaxSchemaParseDepth) {
      vx::fail("JsonSchemaGrammar: schema reference/nesting depth exceeds {}", kMaxSchemaParseDepth);
    }
    if (dom.type != MiniJson::Type::Object) return any_val_idx_;

    // 1) Resolve JSON Pointer `$ref` (`#/$defs/...`, `#/definitions/...`, etc.) with recursion memoization.
    if (const MiniJson* ref_node = dom.find("$ref")) {
      if (ref_node->type != MiniJson::Type::String) {
        vx::fail("JsonSchemaGrammar: '$ref' must be a string");
      }
      for (const auto& kv : dom.obj) {
        if (kv.first != "$ref" && is_structural_schema_keyword(kv.first)) {
          vx::fail("JsonSchemaGrammar: sibling constraint '{}' alongside '$ref' is not supported", kv.first);
        }
      }
      const std::string& ref_str = ref_node->sval;
      if (auto it = ref_cache.find(ref_str); it != ref_cache.end()) {
        return it->second;
      }
      const MiniJson* target_dom = resolve_json_pointer(root_dom, ref_str);
      if (!target_dom) {
        vx::fail("JsonSchemaGrammar: unresolved $ref '{}'", ref_str);
      }
      const int slot = (target_idx >= 0) ? target_idx : static_cast<int>(nodes_.size());
      if (target_idx < 0) nodes_.push_back(SchemaNode{});
      ref_cache[ref_str] = slot;
      const int actual = self(self, *target_dom, slot, depth + 1);
      ref_cache[ref_str] = actual;
      return actual;
    }

    auto alloc_slot = [&]() -> int {
      if (target_idx >= 0) return target_idx;
      const int idx = static_cast<int>(nodes_.size());
      nodes_.push_back(SchemaNode{});
      return idx;
    };

    // Reject unsupported `allOf` / `not` combinators explicitly instead of silently ignoring them.
    if (dom.find("allOf") != nullptr || dom.find("not") != nullptr) {
      vx::fail("JsonSchemaGrammar: 'allOf'/'not' combinators are not supported");
    }

    // 2) `const` keyword -> 1-element Enum.
    if (const MiniJson* cv = dom.find("const")) {
      if (dom.find("anyOf") != nullptr || dom.find("oneOf") != nullptr) {
        vx::fail("JsonSchemaGrammar: combining 'const' with 'anyOf'/'oneOf' is not supported");
      }
      const int my_idx = alloc_slot();
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Enum;
      nodes_[static_cast<size_t>(my_idx)].enum_literals = {cv->dump_canonical()};
      return my_idx;
    }

    // 3) `enum` keyword -> finite literal Enum (up to 64 distinct literals).
    if (const MiniJson* ev = dom.find("enum")) {
      if (dom.find("anyOf") != nullptr || dom.find("oneOf") != nullptr) {
        vx::fail("JsonSchemaGrammar: combining 'enum' with 'anyOf'/'oneOf' is not supported");
      }
      if (ev->type != MiniJson::Type::Array || ev->arr.empty()) {
        vx::fail("JsonSchemaGrammar: 'enum' must be a non-empty array");
      }
      std::vector<std::string> lits;
      lits.reserve(ev->arr.size());
      for (const auto& elem : ev->arr) {
        std::string lit = elem.dump_canonical();
        if (std::find(lits.begin(), lits.end(), lit) == lits.end()) {
          lits.push_back(std::move(lit));
        }
      }
      if (lits.size() > 64) {
        vx::fail("JsonSchemaGrammar: 'enum' has {} entries (max 64 supported)", lits.size());
      }
      const int my_idx = alloc_slot();
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Enum;
      nodes_[static_cast<size_t>(my_idx)].enum_literals = std::move(lits);
      return my_idx;
    }

    // Helper to build a deduplicated Kind::Union node from compiled branch indices.
    auto build_union_node = [&](const std::vector<int>& raw_branches) -> int {
      std::vector<int> flat;
      auto flatten = [&](auto& frec, int bidx) -> void {
        if (nodes_[static_cast<size_t>(bidx)].kind == Kind::Union) {
          for (int sub : nodes_[static_cast<size_t>(bidx)].union_branches) frec(frec, sub);
        } else {
          flat.push_back(bidx);
        }
      };
      for (int bidx : raw_branches) flatten(flatten, bidx);

      for (int bidx : flat) {
        if (nodes_[static_cast<size_t>(bidx)].kind == Kind::Any) {
          if (target_idx >= 0) {
            nodes_[static_cast<size_t>(target_idx)].kind = Kind::Any;
            return target_idx;
          }
          return any_val_idx_;
        }
      }

      // Merge Enum branches together and deduplicate scalar types (Number subsumes Integer).
      bool has_number = false;
      for (int bidx : flat) {
        if (nodes_[static_cast<size_t>(bidx)].kind == Kind::Number) has_number = true;
      }
      std::vector<std::string> merged_enums;
      std::vector<int> final_branches;
      bool seen_obj = false, seen_arr = false, seen_str = false, seen_num = false,
           seen_bool = false, seen_null = false;

      for (int bidx : flat) {
        const auto& bn = nodes_[static_cast<size_t>(bidx)];
        switch (bn.kind) {
          case Kind::Enum:
            for (const auto& lit : bn.enum_literals) {
              if (std::find(merged_enums.begin(), merged_enums.end(), lit) == merged_enums.end()) {
                merged_enums.push_back(lit);
              }
            }
            break;
          case Kind::Object:
            if (seen_obj) {
              vx::fail("JsonSchemaGrammar: ambiguous anyOf/oneOf with multiple object schemas is not supported");
            }
            seen_obj = true;
            final_branches.push_back(bidx);
            break;
          case Kind::Array:
            if (seen_arr) {
              vx::fail("JsonSchemaGrammar: ambiguous anyOf/oneOf with multiple array schemas is not supported");
            }
            seen_arr = true;
            final_branches.push_back(bidx);
            break;
          case Kind::String:
            if (!seen_str) { seen_str = true; final_branches.push_back(bidx); }
            break;
          case Kind::Integer:
            if (!has_number && !seen_num) { seen_num = true; final_branches.push_back(bidx); }
            break;
          case Kind::Number:
            if (!seen_num) { seen_num = true; final_branches.push_back(bidx); }
            break;
          case Kind::Boolean:
            if (!seen_bool) { seen_bool = true; final_branches.push_back(bidx); }
            break;
          case Kind::Null:
            if (!seen_null) { seen_null = true; final_branches.push_back(bidx); }
            break;
          default:
            break;
        }
      }
      if (!merged_enums.empty()) {
        // Filter out enum literals already subsumed by a broader primitive branch.
        std::vector<std::string> rem_enums;
        for (const auto& lit : merged_enums) {
          if (lit.empty()) continue;
          const char c0 = lit[0];
          if ((c0 == '"' && seen_str) || (c0 == 'n' && seen_null) ||
              ((c0 == 't' || c0 == 'f') && seen_bool) ||
              ((c0 == '-' || (c0 >= '0' && c0 <= '9')) && seen_num)) {
            continue;
          }
          rem_enums.push_back(lit);
        }
        if (!rem_enums.empty()) {
          if (rem_enums.size() > 64) {
            vx::fail("JsonSchemaGrammar: merged union enum exceeds 64 entries");
          }
          const int eidx = static_cast<int>(nodes_.size());
          SchemaNode en{};
          en.kind = Kind::Enum;
          en.enum_literals = std::move(rem_enums);
          nodes_.push_back(std::move(en));
          final_branches.push_back(eidx);
        }
      }

      if (final_branches.empty()) {
        vx::fail("JsonSchemaGrammar: empty union schema");
      }
      if (final_branches.size() == 1 && target_idx < 0) {
        return final_branches[0];
      }
      const int my_idx = alloc_slot();
      if (final_branches.size() == 1) {
        const SchemaNode copy_node = nodes_[static_cast<size_t>(final_branches[0])];
        nodes_[static_cast<size_t>(my_idx)] = copy_node;
        return my_idx;
      }
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Union;
      nodes_[static_cast<size_t>(my_idx)].union_branches = std::move(final_branches);
      return my_idx;
    };

    // 4) `anyOf` / `oneOf` combinators (including Pydantic `Optional[T]` -> `anyOf: [T, {"type":"null"}]`,
    //    AND parent-object required-key refinements such as `{type:object, properties:..., required:[id], anyOf:[{required:[email]},{required:[phone]}]}`).
    const MiniJson* any_kw = dom.find("anyOf");
    const MiniJson* one_kw = dom.find("oneOf");
    if (any_kw && one_kw) {
      vx::fail("JsonSchemaGrammar: combining both 'anyOf' and 'oneOf' on the same schema is not supported");
    }
    const MiniJson* union_kw = any_kw ? any_kw : one_kw;
    const bool union_is_one_of = (one_kw != nullptr);
    const std::string_view union_kw_name = union_is_one_of ? "oneOf" : "anyOf";

    std::vector<std::vector<std::string>> obj_branch_required_lists;
    bool obj_branch_one_of = false;

    if (union_kw) {
      if (union_kw->type != MiniJson::Type::Array || union_kw->arr.empty()) {
        vx::fail("JsonSchemaGrammar: '{}' must be a non-empty array", union_kw_name);
      }
      bool has_sibling_constraints = false;
      for (const auto& kv : dom.obj) {
        if (kv.first != union_kw_name && is_structural_schema_keyword(kv.first)) {
          has_sibling_constraints = true;
          break;
        }
      }
      if (!has_sibling_constraints) {
        std::vector<int> branches;
        branches.reserve(union_kw->arr.size());
        for (const auto& sub : union_kw->arr) {
          branches.push_back(self(self, sub, -1, depth + 1));
        }
        return build_union_node(branches);
      }

      // Sibling constraints exist alongside `anyOf`/`oneOf`: support exact intersection when the parent
      // is a single `object` schema and every branch is a compatible object `required`-refinement.
      const MiniJson* p_type = dom.find("type");
      const bool parent_is_object =
          (p_type && p_type->type == MiniJson::Type::String && p_type->sval == "object") ||
          (!p_type && (dom.find("properties") != nullptr || dom.find("required") != nullptr ||
                       dom.find("additionalProperties") != nullptr));
      if (!parent_is_object || dom.find("items") != nullptr) {
        vx::fail("JsonSchemaGrammar: unsupported sibling constraints combined with '{}'", union_kw_name);
      }
      const MiniJson* parent_props = dom.find("properties");

      auto resolve_branch_ref = [&](const MiniJson* node) -> const MiniJson* {
        int hops = 0;
        while (node && node->type == MiniJson::Type::Object) {
          const MiniJson* rn = node->find("$ref");
          if (!rn) return node;
          if (++hops > 16 || rn->type != MiniJson::Type::String) {
            vx::fail("JsonSchemaGrammar: invalid or cyclic '$ref' inside '{}' branch", union_kw_name);
          }
          for (const auto& kv : node->obj) {
            if (kv.first != "$ref" && is_structural_schema_keyword(kv.first)) {
              vx::fail("JsonSchemaGrammar: sibling constraint alongside '$ref' inside '{}' branch", union_kw_name);
            }
          }
          node = resolve_json_pointer(root_dom, rn->sval);
          if (!node) vx::fail("JsonSchemaGrammar: unresolved '$ref' '{}' inside '{}'", rn->sval, union_kw_name);
        }
        return node;
      };

      obj_branch_required_lists.reserve(union_kw->arr.size());
      for (const auto& raw_sub : union_kw->arr) {
        const MiniJson* sub = resolve_branch_ref(&raw_sub);
        if (!sub || sub->type != MiniJson::Type::Object) {
          vx::fail("JsonSchemaGrammar: '{}' branch alongside object constraints must be a schema object", union_kw_name);
        }
        std::vector<std::string> breq;
        for (const auto& kv : sub->obj) {
          if (!is_structural_schema_keyword(kv.first)) continue;
          if (kv.first == "type") {
            if (kv.second.type != MiniJson::Type::String || kv.second.sval != "object") {
              vx::fail("JsonSchemaGrammar: incompatible '{}' branch type alongside object schema", union_kw_name);
            }
          } else if (kv.first == "required") {
            if (kv.second.type != MiniJson::Type::Array) {
              vx::fail("JsonSchemaGrammar: 'required' inside '{}' branch must be an array", union_kw_name);
            }
            for (const auto& elem : kv.second.arr) {
              if (elem.type != MiniJson::Type::String) {
                vx::fail("JsonSchemaGrammar: entries in 'required' must be strings");
              }
              breq.push_back(elem.sval);
            }
          } else if (kv.first == "properties") {
            if (kv.second.type != MiniJson::Type::Object || !parent_props ||
                parent_props->type != MiniJson::Type::Object) {
              vx::fail("JsonSchemaGrammar: unsupported divergent 'properties' in '{}' branch alongside parent object schema",
                       union_kw_name);
            }
            for (const auto& pkv : kv.second.obj) {
              const MiniJson* ppv = parent_props->find(pkv.first);
              if (!ppv || ppv->dump_canonical() != pkv.second.dump_canonical()) {
                vx::fail("JsonSchemaGrammar: unsupported divergent property '{}' in '{}' branch alongside parent object schema",
                         pkv.first, union_kw_name);
              }
            }
          } else {
            vx::fail("JsonSchemaGrammar: unsupported keyword '{}' in '{}' branch alongside parent object schema",
                     kv.first, union_kw_name);
          }
        }
        obj_branch_required_lists.push_back(std::move(breq));
      }
      obj_branch_one_of = union_is_one_of;
    }

    // 5) `type` as array (e.g. `{"type": ["string", "null"]}` or `{"type": ["object", "null"], "properties": ...}`).
    const MiniJson* tnode = dom.find("type");
    if (tnode && tnode->type == MiniJson::Type::Array) {
      if (tnode->arr.empty()) vx::fail("JsonSchemaGrammar: 'type' array must be non-empty");
      std::vector<int> branches;
      branches.reserve(tnode->arr.size());
      for (const auto& telem : tnode->arr) {
        if (telem.type != MiniJson::Type::String) {
          vx::fail("JsonSchemaGrammar: entries in 'type' array must be strings");
        }
        MiniJson synth = dom;
        for (auto& kv : synth.obj) {
          if (kv.first == "type") {
            kv.second = telem;
            break;
          }
        }
        branches.push_back(self(self, synth, -1, depth + 1));
      }
      return build_union_node(branches);
    }

    const std::string tstr = (tnode && tnode->type == MiniJson::Type::String) ? tnode->sval : "";
    const int my_idx = alloc_slot();

    if (tstr == "array" || (tstr.empty() && dom.find("items") != nullptr)) {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Array;
      int item_idx = any_val_idx_;
      if (const MiniJson* it = dom.find("items")) {
        item_idx = self(self, *it, -1, depth + 1);
      }
      nodes_[static_cast<size_t>(my_idx)].items_idx = item_idx;
      return my_idx;
    }
    if (tstr == "object" ||
        (tstr.empty() && (dom.find("properties") != nullptr ||
                          dom.find("required") != nullptr ||
                          dom.find("additionalProperties") != nullptr))) {
      // Set kind before recursing into children so self-recursive `$ref` inside `anyOf` sees `Kind::Object`.
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Object;

      std::vector<std::string> req_names;
      if (const MiniJson* req = dom.find("required"); req && req->type == MiniJson::Type::Array) {
        for (const auto& elem : req->arr) {
          if (elem.type == MiniJson::Type::String) req_names.push_back(elem.sval);
        }
      }
      bool add_props = true;
      int add_props_schema = any_val_idx_;
      if (const MiniJson* ap = dom.find("additionalProperties")) {
        if (ap->type == MiniJson::Type::Bool) {
          add_props = ap->bval;
        } else if (ap->type == MiniJson::Type::Object) {
          add_props = true;
          add_props_schema = self(self, *ap, -1, depth + 1);
        }
      }

      std::vector<Prop> props;
      uint64_t req_mask = 0;
      if (const MiniJson* pr = dom.find("properties"); pr && pr->type == MiniJson::Type::Object) {
        if (pr->obj.size() > 64) {
          vx::fail("JsonSchemaGrammar: object schema has {} properties (max 64 supported)", pr->obj.size());
        }
        for (const auto& kv : pr->obj) {
          Prop p;
          p.name = kv.first;
          p.schema_idx = self(self, kv.second, -1, depth + 1);
          p.required = std::find(req_names.begin(), req_names.end(), p.name) != req_names.end();
          if (p.required) req_mask |= (1ull << props.size());
          props.push_back(std::move(p));
        }
      }
      // Ensure required properties not explicitly listed under `properties` are still enforced.
      for (const auto& rname : req_names) {
        const bool exists = std::any_of(props.begin(), props.end(),
                                        [&](const Prop& p) { return p.name == rname; });
        if (!exists) {
          if (props.size() >= 64) {
            vx::fail("JsonSchemaGrammar: object schema required+properties exceeds 64 keys");
          }
          Prop p;
          p.name = rname;
          p.schema_idx = add_props_schema;
          p.required = true;
          req_mask |= (1ull << props.size());
          props.push_back(std::move(p));
        }
      }

      // Compile sibling `anyOf`/`oneOf` required-key refinement masks for this object schema.
      std::vector<uint64_t> req_any_of;
      if (!obj_branch_required_lists.empty()) {
        req_any_of.reserve(obj_branch_required_lists.size());
        for (const auto& breq : obj_branch_required_lists) {
          uint64_t bmask = 0;
          bool branch_possible = true;
          for (const auto& rname : breq) {
            size_t found_idx = props.size();
            for (size_t i = 0; i < props.size(); ++i) {
              if (props[i].name == rname) {
                found_idx = i;
                break;
              }
            }
            if (found_idx == props.size()) {
              if (!add_props) {
                branch_possible = false;
                break;
              }
              if (props.size() >= 64) {
                vx::fail("JsonSchemaGrammar: object schema required+properties exceeds 64 keys");
              }
              Prop p;
              p.name = rname;
              p.schema_idx = add_props_schema;
              p.required = false;
              props.push_back(std::move(p));
            }
            bmask |= (1ull << found_idx);
          }
          if (branch_possible) {
            req_any_of.push_back(bmask);
          }
        }
        if (req_any_of.empty()) {
          vx::fail("JsonSchemaGrammar: unsatisfiable object 'anyOf'/'oneOf' required constraints");
        }
      }

      auto& dst = nodes_[static_cast<size_t>(my_idx)];
      dst.kind = Kind::Object;
      dst.props = std::move(props);
      dst.required_mask = req_mask;
      dst.required_any_of = std::move(req_any_of);
      dst.required_one_of = obj_branch_one_of;
      dst.additional_props = add_props;
      dst.additional_props_schema_idx = add_props_schema;
      return my_idx;
    }
    if (tstr == "string") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::String;
      return my_idx;
    }
    if (tstr == "integer") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Integer;
      return my_idx;
    }
    if (tstr == "number") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Number;
      return my_idx;
    }
    if (tstr == "boolean") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Boolean;
      return my_idx;
    }
    if (tstr == "null") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Null;
      return my_idx;
    }
    if (!tstr.empty()) {
      vx::fail("JsonSchemaGrammar: unsupported schema type '{}'", tstr);
    }
    nodes_[static_cast<size_t>(my_idx)].kind = Kind::Any;
    return my_idx;
  };

  root_idx_ = compile_into(compile_into, root_dom, -1, 0);
}

bool JsonSchemaGrammar::can_node_start_with_byte(int idx, uint8_t b, int depth) const {
  if (depth > 16 || idx < 0 || static_cast<size_t>(idx) >= nodes_.size()) return false;
  const auto& sn = nodes_[static_cast<size_t>(idx)];
  switch (sn.kind) {
    case Kind::Array:   return b == '[';
    case Kind::Object:  return b == '{';
    case Kind::String:  return b == '"';
    case Kind::Integer: return b == '-' || (b >= '0' && b <= '9');
    case Kind::Number:  return b == '-' || (b >= '0' && b <= '9');
    case Kind::Boolean: return b == 't' || b == 'f';
    case Kind::Null:    return b == 'n';
    case Kind::Any:
      return b == '{' || b == '[' || b == '"' || b == 't' || b == 'f' || b == 'n' ||
             b == '-' || (b >= '0' && b <= '9');
    case Kind::Enum:
      for (const auto& lit : sn.enum_literals) {
        if (!lit.empty() && static_cast<uint8_t>(lit[0]) == b) return true;
      }
      return false;
    case Kind::Union:
      for (int sub : sn.union_branches) {
        if (can_node_start_with_byte(sub, b, depth + 1)) return true;
      }
      return false;
  }
  return false;
}

void JsonSchemaGrammar::push_node(JsonGrammarState& st, int idx) const {
  const auto& sn = nodes_[static_cast<size_t>(idx)];
  JsonGrammarFrame f{};
  f.node_idx = static_cast<int16_t>(idx);
  switch (sn.kind) {
    case Kind::Array:   f.phase = kArrOpen; break;
    case Kind::Object:  f.phase = kObjOpen; break;
    case Kind::String:  f.phase = kStrOpen; break;
    case Kind::Integer: f.phase = kIntStart; break;
    case Kind::Number:  f.phase = kNumStart; break;
    case Kind::Boolean: f.phase = kBoolOpen; break;
    case Kind::Null:    f.phase = kNullOpen; break;
    case Kind::Any:     f.phase = kAnyStart; break;
    case Kind::Enum:    f.phase = kEnumStart; break;
    case Kind::Union:   f.phase = kUnionStart; break;
  }
  st.frames.push_back(f);
}

JsonGrammarState JsonSchemaGrammar::start_state() const {
  JsonGrammarState st{};
  push_node(st, root_idx_);
  return st;
}

size_t JsonSchemaGrammar::count_req_any_matched(const SchemaNode& sn, uint64_t seen_mask) {
  size_t matched = 0;
  for (uint64_t rm : sn.required_any_of) {
    if ((seen_mask & rm) == rm) ++matched;
  }
  return matched;
}

bool JsonSchemaGrammar::obj_required_satisfied(const SchemaNode& sn, uint64_t seen_mask) {
  if ((seen_mask & sn.required_mask) != sn.required_mask) return false;
  if (sn.required_any_of.empty()) return true;
  const size_t matched = count_req_any_matched(sn, seen_mask);
  return sn.required_one_of ? (matched == 1) : (matched >= 1);
}

bool JsonSchemaGrammar::can_complete_one_of(const SchemaNode& sn, uint64_t next_seen) {
  if (!sn.required_one_of || sn.required_any_of.empty()) return true;
  const uint64_t must_have = next_seen | sn.required_mask;
  const size_t matched = count_req_any_matched(sn, must_have);
  if (matched > 1) return false;
  if (matched == 1) return true;
  // matched == 0: ensure at least one oneOf branch remains completable without triggering >= 2 branches.
  for (uint64_t rm : sn.required_any_of) {
    if (count_req_any_matched(sn, must_have | rm) == 1) return true;
  }
  return false;
}

uint64_t JsonSchemaGrammar::valid_next_key_mask(const SchemaNode& sn, uint64_t seen_mask) {
  const uint64_t all_p = (sn.props.size() >= 64) ? ~0ull : ((1ull << sn.props.size()) - 1ull);
  const uint64_t avail = all_p & ~seen_mask;
  if (avail == 0 || !sn.required_one_of || sn.required_any_of.empty()) return avail;
  uint64_t valid = 0;
  for (size_t p = 0; p < sn.props.size(); ++p) {
    const uint64_t bit = 1ull << p;
    if ((avail & bit) && can_complete_one_of(sn, seen_mask | bit)) {
      valid |= bit;
    }
  }
  return valid;
}

bool JsonSchemaGrammar::has_any_valid_next_key(const SchemaNode& sn, uint64_t seen_mask) {
  if (sn.additional_props) return true;
  return valid_next_key_mask(sn, seen_mask) != 0;
}

bool JsonSchemaGrammar::step_byte(JsonGrammarState& st, uint8_t b) const {
  if (st.dead) return false;
  auto fail = [&]() -> bool {
    st.dead = true;
    return false;
  };
  auto accept_ws = [&]() -> bool {
    if (st.ws_run >= kMaxWsRun) return fail();
    ++st.ws_run;
    return true;
  };
  auto feed_key_semantic_byte = [](const SchemaNode& sn, JsonGrammarFrame& f, uint8_t sb) -> bool {
    if (f.key_pos >= kMaxObjKeyBytes) return false;
    uint64_t next_cand = 0;
    for (size_t p = 0; p < sn.props.size(); ++p) {
      if ((f.cand_mask & (1ull << p)) &&
          f.key_pos < sn.props[p].name.size() &&
          static_cast<uint8_t>(sn.props[p].name[f.key_pos]) == sb) {
        next_cand |= (1ull << p);
      }
    }
    if (!sn.additional_props && next_cand == 0) return false;
    f.cand_mask = next_cand;
    ++f.key_pos;
    return true;
  };
  auto feed_key_codepoint = [&](const SchemaNode& sn, JsonGrammarFrame& f, uint32_t cp) -> bool {
    uint8_t utf8[4];
    int n = 0;
    if (cp < 0x80u) {
      utf8[0] = static_cast<uint8_t>(cp);
      n = 1;
    } else if (cp < 0x800u) {
      utf8[0] = static_cast<uint8_t>(0xC0u | (cp >> 6));
      utf8[1] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
      n = 2;
    } else if (cp < 0x10000u) {
      utf8[0] = static_cast<uint8_t>(0xE0u | (cp >> 12));
      utf8[1] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
      utf8[2] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
      n = 3;
    } else {
      utf8[0] = static_cast<uint8_t>(0xF0u | (cp >> 18));
      utf8[1] = static_cast<uint8_t>(0x80u | ((cp >> 12) & 0x3Fu));
      utf8[2] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
      utf8[3] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
      n = 4;
    }
    for (int i = 0; i < n; ++i) {
      if (!feed_key_semantic_byte(sn, f, utf8[i])) return false;
    }
    return true;
  };
  auto cand_matches_hex_prefix = [](const SchemaNode& sn, uint64_t cand_mask, uint16_t key_pos,
                                    uint16_t partial_val, uint8_t nibbles_done, uint16_t hi_surr) -> bool {
    if (sn.additional_props) return true;
    const unsigned shift = static_cast<unsigned>(4 * (4 - nibbles_done));
    const uint32_t range_lo = static_cast<uint32_t>(partial_val) << shift;
    const uint32_t range_hi = range_lo | ((shift == 0) ? 0u : ((1u << shift) - 1u));
    for (size_t p = 0; p < sn.props.size(); ++p) {
      if ((cand_mask & (1ull << p)) == 0) continue;
      uint32_t cp = 0;
      if (!decode_utf8_at(sn.props[p].name, key_pos, cp)) continue;
      if (hi_surr == 0) {
        if (cp <= 0xFFFFu) {
          if ((static_cast<uint16_t>(cp) >> shift) == partial_val) return true;
          if (cp == 0xFFFDu && range_lo <= 0xDFFFu && range_hi >= 0xD800u) return true;
        } else {
          const uint16_t target_hi = static_cast<uint16_t>(0xD800u + ((cp - 0x10000u) >> 10));
          if ((target_hi >> shift) == partial_val) return true;
        }
      } else {
        if (cp >= 0x10000u) {
          const uint16_t target_hi = static_cast<uint16_t>(0xD800u + ((cp - 0x10000u) >> 10));
          const uint16_t target_lo = static_cast<uint16_t>(0xDC00u + ((cp - 0x10000u) & 0x3FFu));
          if (target_hi == hi_surr && (target_lo >> shift) == partial_val) return true;
        } else if (cp == 0xFFFDu) {
          uint32_t next_cp = 0;
          if (decode_utf8_at(sn.props[p].name, static_cast<size_t>(key_pos) + 3u, next_cp)) {
            if (next_cp <= 0xFFFFu) {
              if ((static_cast<uint16_t>(next_cp) >> shift) == partial_val) return true;
            } else {
              const uint16_t next_hi = static_cast<uint16_t>(0xD800u + ((next_cp - 0x10000u) >> 10));
              if ((next_hi >> shift) == partial_val) return true;
            }
          }
        }
      }
    }
    return false;
  };

  for (int hop = 0; hop < 24; ++hop) {
    if (st.frames.empty()) {
      if (is_json_ws(b)) return accept_ws();
      return fail();
    }

    JsonGrammarFrame& f = st.frames.back();
    const SchemaNode& sn = nodes_[static_cast<size_t>(f.node_idx)];

    switch (f.phase) {
      case kArrOpen: {
        if (is_json_ws(b)) return accept_ws();
        if (b == '[') {
          st.ws_run = 0;
          f.phase = kArrFirstOrEnd;
          return true;
        }
        return fail();
      }
      case kArrFirstOrEnd: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == ']') {
          st.frames.pop_back();
          return true;
        }
        f.phase = kArrAfterElem;
        push_node(st, sn.items_idx);
        continue;
      }
      case kArrAfterElem: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == ',') {
          f.phase = kArrNextElem;
          return true;
        }
        if (b == ']') {
          st.frames.pop_back();
          return true;
        }
        return fail();
      }
      case kArrNextElem: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        f.phase = kArrAfterElem;
        push_node(st, sn.items_idx);
        continue;
      }

      case kObjOpen: {
        if (is_json_ws(b)) return accept_ws();
        if (b == '{') {
          st.ws_run = 0;
          f.phase = kObjFirstKeyOrEnd;
          return true;
        }
        return fail();
      }
      case kObjFirstKeyOrEnd: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '}') {
          if (!obj_required_satisfied(sn, f.seen_mask)) return fail();
          st.frames.pop_back();
          return true;
        }
        if (b == '"') {
          const uint64_t all_p = (sn.props.size() >= 64) ? ~0ull : ((1ull << sn.props.size()) - 1ull);
          const uint64_t avail = all_p & ~f.seen_mask;
          if (!has_any_valid_next_key(sn, f.seen_mask)) return fail();
          // When additionalProperties is false, prune oneOf-violating keys upfront so forbidden key
          // prefixes are rejected immediately (preventing mid-key deadlocks that force EOS).
          // When additionalProperties is true, keep all unseen declared keys in cand_mask so a
          // violating declared key still hits the closing-quote check rather than falling through.
          f.cand_mask = sn.additional_props ? avail : valid_next_key_mask(sn, f.seen_mask);
          f.key_pos = 0;
          f.aux = 0;
          f.sub = 0xFF;
          f.phase = kObjInKey;
          st.utf8_rem = 0;
          st.key_hi_surr = 0;
          return true;
        }
        return fail();
      }
      case kObjAfterVal: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '}') {
          if (!obj_required_satisfied(sn, f.seen_mask)) return fail();
          st.frames.pop_back();
          return true;
        }
        if (b == ',') {
          if (!has_any_valid_next_key(sn, f.seen_mask)) return fail();
          f.phase = kObjNextKey;
          return true;
        }
        return fail();
      }
      case kObjNextKey: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '"') {
          const uint64_t all_p = (sn.props.size() >= 64) ? ~0ull : ((1ull << sn.props.size()) - 1ull);
          const uint64_t avail = all_p & ~f.seen_mask;
          if (!has_any_valid_next_key(sn, f.seen_mask)) return fail();
          f.cand_mask = sn.additional_props ? avail : valid_next_key_mask(sn, f.seen_mask);
          f.key_pos = 0;
          f.aux = 0;
          f.sub = 0xFF;
          f.phase = kObjInKey;
          st.utf8_rem = 0;
          st.key_hi_surr = 0;
          return true;
        }
        return fail();
      }
      case kObjInKey: {
        if (st.utf8_rem > 0) {
          if (b < st.utf8_min || b > st.utf8_max) return fail();
          if (!feed_key_semantic_byte(sn, f, b)) return fail();
          --st.utf8_rem;
          st.utf8_min = 0x80;
          st.utf8_max = 0xBF;
          return true;
        }
        if (b == '"') {
          for (size_t p = 0; p < sn.props.size(); ++p) {
            if ((f.cand_mask & (1ull << p)) && sn.props[p].name.size() == f.key_pos) {
              if (!can_complete_one_of(sn, f.seen_mask | (1ull << p))) {
                return fail();
              }
              f.sub = static_cast<uint8_t>(p);
              f.phase = kObjColon;
              return true;
            }
          }
          if (sn.additional_props && f.key_pos <= kMaxObjKeyBytes) {
            f.sub = 0xFF;
            f.phase = kObjColon;
            return true;
          }
          return fail();
        }
        if (b < 0x20 || f.key_pos >= kMaxObjKeyBytes) return fail();
        if (b == '\\') {
          if (!sn.additional_props) {
            bool any_longer = false;
            for (size_t p = 0; p < sn.props.size(); ++p) {
              if ((f.cand_mask & (1ull << p)) && f.key_pos < sn.props[p].name.size()) {
                any_longer = true;
                break;
              }
            }
            if (!any_longer) return fail();
          }
          f.phase = kObjKeyEsc;
          return true;
        }
        // Validate UTF-8 lead byte when outside ASCII.
        if (b >= 0x80) {
          if (b >= 0xC2 && b <= 0xDF) {
            st.utf8_rem = 1; st.utf8_min = 0x80; st.utf8_max = 0xBF;
          } else if (b == 0xE0) {
            st.utf8_rem = 2; st.utf8_min = 0xA0; st.utf8_max = 0xBF;
          } else if ((b >= 0xE1 && b <= 0xEC) || (b >= 0xEE && b <= 0xEF)) {
            st.utf8_rem = 2; st.utf8_min = 0x80; st.utf8_max = 0xBF;
          } else if (b == 0xED) {
            st.utf8_rem = 2; st.utf8_min = 0x80; st.utf8_max = 0x9F;
          } else if (b == 0xF0) {
            st.utf8_rem = 3; st.utf8_min = 0x90; st.utf8_max = 0xBF;
          } else if (b >= 0xF1 && b <= 0xF3) {
            st.utf8_rem = 3; st.utf8_min = 0x80; st.utf8_max = 0xBF;
          } else if (b == 0xF4) {
            st.utf8_rem = 3; st.utf8_min = 0x80; st.utf8_max = 0x8F;
          } else {
            return fail();
          }
          if (static_cast<uint16_t>(f.key_pos + st.utf8_rem) >= kMaxObjKeyBytes) return fail();
        }
        if (!feed_key_semantic_byte(sn, f, b)) return fail();
        return true;
      }
      case kObjKeyEsc: {
        uint8_t dec = 0;
        bool simple = true;
        switch (b) {
          case '"': dec = '"'; break;
          case '\\': dec = '\\'; break;
          case '/': dec = '/'; break;
          case 'b': dec = '\b'; break;
          case 'f': dec = '\f'; break;
          case 'n': dec = '\n'; break;
          case 'r': dec = '\r'; break;
          case 't': dec = '\t'; break;
          default: simple = false; break;
        }
        if (simple) {
          if (!feed_key_semantic_byte(sn, f, dec)) return fail();
          f.phase = kObjInKey;
          return true;
        }
        if (b == 'u') {
          f.aux = 0;
          f.sub = 0;
          f.phase = kObjKeyHex;
          return true;
        }
        return fail();
      }
      case kObjKeyHex: {
        if (!is_hex_digit(b)) return fail();
        f.aux = static_cast<uint16_t>((f.aux << 4) | hex_nibble(b));
        ++f.sub;
        if (!cand_matches_hex_prefix(sn, f.cand_mask, f.key_pos, f.aux, f.sub, /*hi_surr=*/0)) {
          return fail();
        }
        if (f.sub >= 4) {
          const uint16_t u16 = f.aux;
          f.aux = 0;
          f.sub = 0xFF;
          if (u16 >= 0xD800u && u16 <= 0xDBFFu) {
            st.key_hi_surr = u16;
            f.phase = kObjKeyAfterHiSurr;
          } else if (u16 >= 0xDC00u && u16 <= 0xDFFFu) {
            if (!feed_key_codepoint(sn, f, 0xFFFDu)) return fail();
            f.phase = kObjInKey;
          } else {
            if (!feed_key_codepoint(sn, f, u16)) return fail();
            f.phase = kObjInKey;
          }
        }
        return true;
      }
      case kObjKeyAfterHiSurr: {
        if (b == '\\') {
          f.phase = kObjKeyAfterHiEsc;
          return true;
        }
        // Lone high surrogate followed by non-escape byte -> emit U+FFFD and reprocess `b` in kObjInKey.
        st.key_hi_surr = 0;
        if (!feed_key_codepoint(sn, f, 0xFFFDu)) return fail();
        f.phase = kObjInKey;
        continue;
      }
      case kObjKeyAfterHiEsc: {
        if (b == 'u') {
          f.aux = 0;
          f.sub = 0;
          f.phase = kObjKeyAfterHiHex;
          return true;
        }
        // Lone high surrogate followed by non-\u escape -> emit U+FFFD and reprocess `b` in kObjKeyEsc.
        st.key_hi_surr = 0;
        if (!feed_key_codepoint(sn, f, 0xFFFDu)) return fail();
        f.phase = kObjKeyEsc;
        continue;
      }
      case kObjKeyAfterHiHex: {
        if (!is_hex_digit(b)) return fail();
        f.aux = static_cast<uint16_t>((f.aux << 4) | hex_nibble(b));
        ++f.sub;
        if (!cand_matches_hex_prefix(sn, f.cand_mask, f.key_pos, f.aux, f.sub, st.key_hi_surr)) {
          return fail();
        }
        if (f.sub >= 4) {
          const uint16_t hi = st.key_hi_surr;
          const uint16_t lo = f.aux;
          st.key_hi_surr = 0;
          f.aux = 0;
          f.sub = 0xFF;
          if (lo >= 0xDC00u && lo <= 0xDFFFu) {
            const uint32_t cp = 0x10000u +
                                (((static_cast<uint32_t>(hi) - 0xD800u) << 10) |
                                 (static_cast<uint32_t>(lo) - 0xDC00u));
            if (!feed_key_codepoint(sn, f, cp)) return fail();
            f.phase = kObjInKey;
          } else {
            // Lone high surrogate followed by another \uXXXX: emit U+FFFD, then handle `lo`.
            if (!feed_key_codepoint(sn, f, 0xFFFDu)) return fail();
            if (lo >= 0xD800u && lo <= 0xDBFFu) {
              st.key_hi_surr = lo;
              f.phase = kObjKeyAfterHiSurr;
            } else {
              if (!feed_key_codepoint(sn, f, lo)) return fail();
              f.phase = kObjInKey;
            }
          }
        }
        return true;
      }
      case kObjColon: {
        if (is_json_ws(b)) return accept_ws();
        if (b == ':') {
          st.ws_run = 0;
          f.phase = kObjVal;
          return true;
        }
        return fail();
      }
      case kObjVal: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        int child_idx = sn.additional_props_schema_idx;
        if (f.sub != 0xFF && f.sub < sn.props.size()) {
          f.seen_mask |= (1ull << f.sub);
          child_idx = sn.props[f.sub].schema_idx;
        }
        f.phase = kObjAfterVal;
        push_node(st, child_idx);
        continue;
      }

      case kStrOpen: {
        if (is_json_ws(b)) return accept_ws();
        if (b == '"') {
          st.ws_run = 0;
          st.utf8_rem = 0;
          f.phase = kStrBody;
          return true;
        }
        return fail();
      }
      case kStrBody: {
        if (st.utf8_rem > 0) {
          if (b < st.utf8_min || b > st.utf8_max) return fail();
          --st.utf8_rem;
          st.utf8_min = 0x80;
          st.utf8_max = 0xBF;
          return true;
        }
        if (b == '"') {
          st.frames.pop_back();
          return true;
        }
        if (b == '\\') {
          f.phase = kStrEsc;
          return true;
        }
        if (b >= 0x20 && b <= 0x7F) return true;
        if (b >= 0xC2 && b <= 0xDF) {
          st.utf8_rem = 1; st.utf8_min = 0x80; st.utf8_max = 0xBF; return true;
        }
        if (b == 0xE0) {
          st.utf8_rem = 2; st.utf8_min = 0xA0; st.utf8_max = 0xBF; return true;
        }
        if ((b >= 0xE1 && b <= 0xEC) || (b >= 0xEE && b <= 0xEF)) {
          st.utf8_rem = 2; st.utf8_min = 0x80; st.utf8_max = 0xBF; return true;
        }
        if (b == 0xED) {
          st.utf8_rem = 2; st.utf8_min = 0x80; st.utf8_max = 0x9F; return true;
        }
        if (b == 0xF0) {
          st.utf8_rem = 3; st.utf8_min = 0x90; st.utf8_max = 0xBF; return true;
        }
        if (b >= 0xF1 && b <= 0xF3) {
          st.utf8_rem = 3; st.utf8_min = 0x80; st.utf8_max = 0xBF; return true;
        }
        if (b == 0xF4) {
          st.utf8_rem = 3; st.utf8_min = 0x80; st.utf8_max = 0x8F; return true;
        }
        return fail();
      }
      case kStrEsc: {
        if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') {
          f.phase = kStrBody;
          return true;
        }
        if (b == 'u') {
          f.phase = kStrHex;
          f.sub = 0;
          return true;
        }
        return fail();
      }
      case kStrHex: {
        if (!is_hex_digit(b)) return fail();
        if (++f.sub >= 4) f.phase = kStrBody;
        return true;
      }

      case kIntStart: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '-') { f.phase = kIntAfterSign; return true; }
        if (b == '0') { f.phase = kIntZeroDone; return true; }
        if (b >= '1' && b <= '9') { f.phase = kIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kIntAfterSign: {
        if (b == '0') { f.phase = kIntZeroDone; return true; }
        if (b >= '1' && b <= '9') { f.phase = kIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kIntZeroDone: {
        if ((b >= '0' && b <= '9') || b == '.' || b == 'e' || b == 'E') return fail();
        st.frames.pop_back();
        continue;
      }
      case kIntDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 18) return fail();
          ++f.key_pos;
          return true;
        }
        if (b == '.' || b == 'e' || b == 'E') return fail();
        st.frames.pop_back();
        continue;
      }

      case kNumStart: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '-') { f.phase = kNumAfterSign; return true; }
        if (b == '0') { f.phase = kNumIntZero; return true; }
        if (b >= '1' && b <= '9') { f.phase = kNumIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumAfterSign: {
        if (b == '0') { f.phase = kNumIntZero; return true; }
        if (b >= '1' && b <= '9') { f.phase = kNumIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumIntZero: {
        if (b >= '0' && b <= '9') return fail();
        if (b == '.') { f.phase = kNumDot; return true; }
        if (b == 'e' || b == 'E') { f.phase = kNumExpSign; return true; }
        st.frames.pop_back();
        continue;
      }
      case kNumIntDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 18) return fail();
          ++f.key_pos;
          return true;
        }
        if (b == '.') { f.phase = kNumDot; return true; }
        if (b == 'e' || b == 'E') { f.phase = kNumExpSign; return true; }
        st.frames.pop_back();
        continue;
      }
      case kNumDot: {
        if (b >= '0' && b <= '9') { f.phase = kNumFracDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumFracDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 16) return fail();
          ++f.key_pos;
          return true;
        }
        if (b == 'e' || b == 'E') { f.phase = kNumExpSign; return true; }
        st.frames.pop_back();
        continue;
      }
      case kNumExpSign: {
        if (b == '+' || b == '-') { f.phase = kNumExpAfterSign; return true; }
        if (b >= '0' && b <= '9') { f.phase = kNumExpDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumExpAfterSign: {
        if (b >= '0' && b <= '9') { f.phase = kNumExpDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumExpDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 6) return fail();
          ++f.key_pos;
          return true;
        }
        st.frames.pop_back();
        continue;
      }

      case kBoolOpen: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == 't') { f.phase = kBoolTrue; f.sub = 1; return true; }
        if (b == 'f') { f.phase = kBoolFalse; f.sub = 1; return true; }
        return fail();
      }
      case kBoolTrue: {
        constexpr char kLit[5] = "true";
        if (b != static_cast<uint8_t>(kLit[f.sub])) return fail();
        if (++f.sub == 4) st.frames.pop_back();
        return true;
      }
      case kBoolFalse: {
        constexpr char kLit[6] = "false";
        if (b != static_cast<uint8_t>(kLit[f.sub])) return fail();
        if (++f.sub == 5) st.frames.pop_back();
        return true;
      }

      case kNullOpen: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == 'n') { f.phase = kNullBody; f.sub = 1; return true; }
        return fail();
      }
      case kNullBody: {
        constexpr char kLit[5] = "null";
        if (b != static_cast<uint8_t>(kLit[f.sub])) return fail();
        if (++f.sub == 4) st.frames.pop_back();
        return true;
      }

      case kAnyStart: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '"') { f.phase = kStrBody; st.utf8_rem = 0; return true; }
        if (b == 't') { f.phase = kBoolTrue; f.sub = 1; return true; }
        if (b == 'f') { f.phase = kBoolFalse; f.sub = 1; return true; }
        if (b == 'n') { f.phase = kNullBody; f.sub = 1; return true; }
        if (b == '-' || (b >= '0' && b <= '9')) { f.phase = kNumStart; continue; }
        if (b == '[') { f.phase = kArrFirstOrEnd; return true; }
        if (b == '{') { f.phase = kObjFirstKeyOrEnd; return true; }
        return fail();
      }
      case kEnumStart: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (sn.enum_literals.empty()) return fail();
        const uint64_t all_e = (sn.enum_literals.size() >= 64)
                                   ? ~0ull
                                   : ((1ull << sn.enum_literals.size()) - 1ull);
        f.cand_mask = all_e;
        f.key_pos = 0;
        f.phase = kEnumBody;
        continue;
      }
      case kEnumBody: {
        uint64_t next_cand = 0;
        for (size_t p = 0; p < sn.enum_literals.size(); ++p) {
          if ((f.cand_mask & (1ull << p)) &&
              f.key_pos < sn.enum_literals[p].size() &&
              static_cast<uint8_t>(sn.enum_literals[p][f.key_pos]) == b) {
            next_cand |= (1ull << p);
          }
        }
        if (next_cand != 0) {
          f.cand_mask = next_cand;
          ++f.key_pos;
          if ((next_cand & (next_cand - 1)) == 0) {
            int p = 0;
            while (((next_cand >> p) & 1ull) == 0) ++p;
            if (static_cast<size_t>(p) < sn.enum_literals.size() &&
                f.key_pos == sn.enum_literals[static_cast<size_t>(p)].size()) {
              st.frames.pop_back();
            }
          }
          return true;
        }
        // Check whether any candidate already matched completely at `f.key_pos` (e.g. numeric enum `1` vs `10`).
        bool matched_complete = false;
        for (size_t p = 0; p < sn.enum_literals.size(); ++p) {
          if ((f.cand_mask & (1ull << p)) && f.key_pos == sn.enum_literals[p].size()) {
            matched_complete = true;
            break;
          }
        }
        if (matched_complete) {
          st.frames.pop_back();
          continue;
        }
        return fail();
      }
      case kUnionStart: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        int chosen = -1;
        for (int bidx : sn.union_branches) {
          if (can_node_start_with_byte(bidx, b)) {
            chosen = bidx;
            break;
          }
        }
        if (chosen < 0) return fail();
        st.frames.pop_back();
        push_node(st, chosen);
        continue;
      }
      default:
        return fail();
    }
  }
  return fail();
}

bool JsonSchemaGrammar::step_bytes(JsonGrammarState& st, std::string_view bytes) const {
  for (char c : bytes) {
    if (!step_byte(st, static_cast<uint8_t>(c))) return false;
  }
  return true;
}

bool JsonSchemaGrammar::can_end(const JsonGrammarState& st) const {
  if (st.dead || st.utf8_rem != 0 || st.key_hi_surr != 0) return false;
  if (st.frames.empty()) return true;
  if (st.frames.size() == 1) {
    const uint8_t ph = st.frames[0].phase;
    if (ph == kIntZeroDone || ph == kIntDigits ||
        ph == kNumIntZero  || ph == kNumIntDigits ||
        ph == kNumFracDigits || ph == kNumExpDigits) {
      return true;
    }
    if (ph == kEnumBody) {
      const auto& f = st.frames[0];
      const auto& sn = nodes_[static_cast<size_t>(f.node_idx)];
      for (size_t p = 0; p < sn.enum_literals.size(); ++p) {
        if ((f.cand_mask & (1ull << p)) && f.key_pos == sn.enum_literals[p].size()) {
          return true;
        }
      }
    }
  }
  return false;
}

bool JsonSchemaGrammar::is_token_allowed(const JsonGrammarState& st, int32_t token_id) const {
  if (st.dead || token_id < 0 || token_id >= trie_->vocab_size()) return false;
  if (std::find(end_tokens_.begin(), end_tokens_.end(), token_id) != end_tokens_.end()) {
    return can_end(st);
  }
  if (trie_->is_special(token_id)) return false;
  const std::string_view bytes = trie_->token_bytes(token_id);
  if (bytes.empty()) return false;
  JsonGrammarState copy = st;
  return step_bytes(copy, bytes);
}

JsonGrammarState JsonSchemaGrammar::advance(const JsonGrammarState& st, int32_t token_id) const {
  if (std::find(end_tokens_.begin(), end_tokens_.end(), token_id) != end_tokens_.end()) {
    return st;
  }
  JsonGrammarState nxt = st;
  if (trie_->is_special(token_id)) {
    nxt.dead = true;
    return nxt;
  }
  const std::string_view bytes = trie_->token_bytes(token_id);
  if (bytes.empty() || !step_bytes(nxt, bytes)) {
    nxt.dead = true;
  }
  return nxt;
}

std::string JsonSchemaGrammar::serialize_state(const JsonGrammarState& st) {
  constexpr size_t kFrameBytes = 24;
  std::string key;
  key.resize(7 + st.frames.size() * kFrameBytes);
  key[0] = st.dead ? 1 : 0;
  key[1] = static_cast<char>(st.utf8_rem);
  key[2] = static_cast<char>(st.utf8_min);
  key[3] = static_cast<char>(st.utf8_max);
  key[4] = static_cast<char>(st.ws_run);
  std::memcpy(key.data() + 5, &st.key_hi_surr, 2);
  char* dst = key.data() + 7;
  for (const auto& f : st.frames) {
    std::memcpy(dst + 0, &f.node_idx, 2);
    dst[2] = static_cast<char>(f.phase);
    dst[3] = static_cast<char>(f.sub);
    std::memcpy(dst + 4, &f.key_pos, 2);
    std::memcpy(dst + 6, &f.aux, 2);
    std::memcpy(dst + 8, &f.seen_mask, 8);
    std::memcpy(dst + 16, &f.cand_mask, 8);
    dst += kFrameBytes;
  }
  return key;
}

const std::vector<uint64_t>& JsonSchemaGrammar::allowed_bitset(const JsonGrammarState& st) const {
  const std::string key = serialize_state(st);
  if (auto it = mask_cache_.find(key); it != mask_cache_.end()) {
    return it->second;
  }

  const int32_t V = trie_->vocab_size();
  std::vector<uint64_t> bits(static_cast<size_t>((V + 63) / 64), 0ull);

  if (!st.dead) {
    const auto& nodes = trie_->nodes();
    const auto& tids = trie_->tok_ids();
    std::vector<JsonGrammarState> depth_states(trie_->max_depth() + 1);
    depth_states[0] = st;

    uint32_t idx = 0;
    const uint32_t n = static_cast<uint32_t>(nodes.size());
    while (idx < n) {
      const auto& nd = nodes[idx];
      JsonGrammarState cur = depth_states[nd.depth - 1];
      if (!step_byte(cur, nd.byte)) {
        idx = nd.skip;
        continue;
      }
      depth_states[nd.depth] = std::move(cur);
      for (uint32_t k = nd.tok_beg; k < nd.tok_end; ++k) {
        const int32_t tid = tids[k];
        bits[static_cast<size_t>(tid >> 6)] |= (1ull << (tid & 63));
      }
      ++idx;
    }

    if (can_end(st)) {
      for (int32_t eid : end_tokens_) {
        if (eid >= 0 && eid < V) {
          bits[static_cast<size_t>(eid >> 6)] |= (1ull << (eid & 63));
        }
      }
    }
  }

  if (mask_cache_.size() >= kMaxMaskCacheEntries) {
    mask_cache_.clear();
  }
  auto [ins, _] = mask_cache_.emplace(key, std::move(bits));
  return ins->second;
}

int32_t JsonSchemaGrammar::mask_logits(const JsonGrammarState& st, float* logits, int V) const {
  const auto& bits = allowed_bitset(st);
  const int lim = std::min(V, trie_->vocab_size());
  int32_t best_id = 0;
  float best_val = -1e38f;
  bool any_allowed = false;

  for (int i = 0; i < lim; ++i) {
    const bool ok = (bits[static_cast<size_t>(i >> 6)] & (1ull << (i & 63))) != 0;
    if (!ok) {
      logits[i] = -1e38f;
    } else if (!any_allowed || logits[i] > best_val) {
      best_val = logits[i];
      best_id = i;
      any_allowed = true;
    }
  }
  for (int i = lim; i < V; ++i) logits[i] = -1e38f;

  if (!any_allowed && !end_tokens_.empty() && end_tokens_[0] >= 0 && end_tokens_[0] < V) {
    best_id = end_tokens_[0];
    logits[best_id] = 0.0f;
  }
  return best_id;
}

int32_t JsonSchemaGrammar::single_allowed_token(const JsonGrammarState& st) const {
  if (st.dead) return -1;
  const auto& bits = allowed_bitset(st);
  int32_t found = -1;
  for (size_t w = 0; w < bits.size(); ++w) {
    uint64_t m = bits[w];
    if (m == 0) continue;
    if (found >= 0 || (m & (m - 1)) != 0) return -1;
    int bit = 0;
    while (((m >> bit) & 1ull) == 0) ++bit;
    found = static_cast<int32_t>(w * 64 + static_cast<size_t>(bit));
  }
  return found;
}

std::vector<int32_t> JsonSchemaGrammar::forced_tokens(const JsonGrammarState& st, int max_tokens) const {
  std::vector<int32_t> out;
  if (st.dead || max_tokens <= 0) return out;

  auto match_longest_trie_tok = [&](std::string_view lit) -> int32_t {
    if (lit.empty()) return -1;
    const auto& nodes = trie_->nodes();
    const auto& tids = trie_->tok_ids();
    uint32_t idx = 0;
    const uint32_t n = static_cast<uint32_t>(nodes.size());
    uint32_t cur_end = n;
    int32_t best_tok = -1;
    for (size_t d = 0; d < lit.size(); ++d) {
      const uint8_t want = static_cast<uint8_t>(lit[d]);
      bool found_child = false;
      while (idx < cur_end) {
        const auto& nd = nodes[idx];
        if (nd.depth != d + 1) {
          idx = nd.skip;
          continue;
        }
        if (nd.byte == want) {
          if (nd.tok_beg < nd.tok_end) {
            best_tok = tids[nd.tok_beg];
          }
          cur_end = nd.skip;
          idx = idx + 1;
          found_child = true;
          break;
        }
        if (nd.byte > want) break;
        idx = nd.skip;
      }
      if (!found_child) break;
    }
    return best_tok;
  };

  JsonGrammarState cur = st;
  while (static_cast<int>(out.size()) < max_tokens && !cur.dead) {
    // 1) Check mandatory deterministic literal byte suffix from current PDA state (O(1)):
    std::string literal;
    if (!cur.frames.empty()) {
      const JsonGrammarFrame& f = cur.frames.back();
      const SchemaNode& sn = nodes_[static_cast<size_t>(f.node_idx)];
      if (f.phase == kObjInKey && cur.utf8_rem == 0 && cur.key_hi_surr == 0 && !sn.additional_props &&
          f.cand_mask != 0 && (f.cand_mask & (f.cand_mask - 1)) == 0) {
        int p = 0;
        while (((f.cand_mask >> p) & 1ull) == 0) ++p;
        if (static_cast<size_t>(p) < sn.props.size() && f.key_pos <= sn.props[static_cast<size_t>(p)].name.size()) {
          literal = sn.props[static_cast<size_t>(p)].name.substr(f.key_pos);
          literal.push_back('"');
          literal.push_back(':');
        }
      } else if (f.phase == kBoolTrue && f.sub < 4) {
        literal = std::string("true").substr(f.sub);
      } else if (f.phase == kBoolFalse && f.sub < 5) {
        literal = std::string("false").substr(f.sub);
      } else if (f.phase == kNullBody && f.sub < 4) {
        literal = std::string("null").substr(f.sub);
      } else if ((f.phase == kObjFirstKeyOrEnd || f.phase == kObjNextKey) && !sn.additional_props) {
        const uint64_t avail = valid_next_key_mask(sn, f.seen_mask);
        const bool req_ok = obj_required_satisfied(sn, f.seen_mask);
        const bool must_add_key = (f.phase == kObjNextKey) || !req_ok;
        if (must_add_key && avail != 0 && (avail & (avail - 1)) == 0) {
          int p = 0;
          while (((avail >> p) & 1ull) == 0) ++p;
          if (static_cast<size_t>(p) < sn.props.size()) {
            literal.push_back('"');
            literal += sn.props[static_cast<size_t>(p)].name;
            literal.push_back('"');
            literal.push_back(':');
          }
        }
      } else if (f.phase == kObjColon) {
        literal = ":";
      } else if (f.phase == kEnumStart && sn.enum_literals.size() == 1) {
        literal = sn.enum_literals[0];
      } else if (f.phase == kEnumBody && f.cand_mask != 0 && (f.cand_mask & (f.cand_mask - 1)) == 0) {
        int p = 0;
        while (((f.cand_mask >> p) & 1ull) == 0) ++p;
        if (static_cast<size_t>(p) < sn.enum_literals.size() &&
            f.key_pos < sn.enum_literals[static_cast<size_t>(p)].size()) {
          literal = sn.enum_literals[static_cast<size_t>(p)].substr(f.key_pos);
        }
      }
    }

    int32_t next_tok = -1;
    if (!literal.empty()) {
      const int32_t mt = match_longest_trie_tok(literal);
      if (mt >= 0 && is_token_allowed(cur, mt)) {
        next_tok = mt;
      }
    }
    if (next_tok < 0) {
      next_tok = single_allowed_token(cur);
    }
    if (next_tok < 0) break;

    out.push_back(next_tok);
    if (std::find(end_tokens_.begin(), end_tokens_.end(), next_tok) != end_tokens_.end()) {
      break;
    }
    cur = advance(cur, next_tok);
  }
  return out;
}

bool JsonSchemaGrammar::validate_complete_json(std::string_view json_text) const {
  JsonGrammarState st = start_state();
  if (!step_bytes(st, json_text)) return false;
  return can_end(st);
}

std::string extract_json_schema_field(std::string_view raw_prompt_json) {
  const size_t key_pos = raw_prompt_json.find("\"json_schema\"");
  if (key_pos == std::string_view::npos) return {};
  const size_t colon = raw_prompt_json.find(':', key_pos + 13);
  if (colon == std::string_view::npos) return {};
  size_t brace = colon + 1;
  while (brace < raw_prompt_json.size() && is_json_ws(static_cast<uint8_t>(raw_prompt_json[brace]))) {
    ++brace;
  }
  if (brace >= raw_prompt_json.size() || raw_prompt_json[brace] != '{') return {};

  int depth = 0;
  bool in_str = false;
  for (size_t i = brace; i < raw_prompt_json.size(); ++i) {
    const char c = raw_prompt_json[i];
    if (in_str) {
      if (c == '\\') {
        ++i;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') {
      in_str = true;
    } else if (c == '{') {
      ++depth;
    } else if (c == '}') {
      if (--depth == 0) {
        return std::string(raw_prompt_json.substr(brace, i - brace + 1));
      }
    }
  }
  return {};
}

}  // namespace axd::spec
