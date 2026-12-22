#include "vision/vision_encoder.h"
#include "vision/vision_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>

#include "core/error.h"
#include "platform/platform.h"

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#include <winhttp.h>
#else
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include "stb/stb_image.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace axd::vision {

VisionOffloadMode parse_vision_offload_mode(std::string_view s) {
  if (s.empty() || s == "auto") return VisionOffloadMode::Auto;
  if (s == "vram" || s == "gpu" || s == "full") return VisionOffloadMode::Vram;
  if (s == "hybrid" || s == "split") return VisionOffloadMode::Hybrid;
  if (s == "stream" || s == "ram" || s == "cpu") return VisionOffloadMode::Stream;
  vx::fail("vision: unknown --vision-mode '{}' (expected auto, vram, hybrid, or stream)", s);
}

namespace {

constexpr double kPi = 3.14159265358979323846;

double sinc_pi(double x) {
  if (std::abs(x) < 1e-12) return 1.0;
  const double px = kPi * x;
  return std::sin(px) / px;
}

double lanczos3_kernel(double x) {
  const double ax = std::abs(x);
  if (ax >= 3.0) return 0.0;
  return sinc_pi(ax) * sinc_pi(ax / 3.0);
}

struct AxisFilter {
  std::vector<int> start;
  std::vector<int> count;
  std::vector<int> offsets;
  std::vector<float> weights;
};

AxisFilter build_lanczos3_filter(int src_len, int dst_len) {
  AxisFilter f;
  f.start.resize(static_cast<size_t>(dst_len));
  f.count.resize(static_cast<size_t>(dst_len));
  f.offsets.resize(static_cast<size_t>(dst_len));

  const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
  const double filter_scale = std::max(1.0, scale);
  const double support = 3.0 * filter_scale;
  const double inv_fs = 1.0 / filter_scale;

  for (int i = 0; i < dst_len; ++i) {
    const double center = (static_cast<double>(i) + 0.5) * scale;
    const int xmin = std::max(0, static_cast<int>(std::floor(center - support)));
    const int xmax = std::min(src_len, static_cast<int>(std::ceil(center + support)));
    const int n = std::max(1, xmax - xmin);
    f.start[static_cast<size_t>(i)] = xmin;
    f.count[static_cast<size_t>(i)] = n;
    f.offsets[static_cast<size_t>(i)] = static_cast<int>(f.weights.size());

    double wsum = 0.0;
    const size_t w0 = f.weights.size();
    for (int x = xmin; x < xmin + n; ++x) {
      const double t = (static_cast<double>(x) + 0.5 - center) * inv_fs;
      const double w = lanczos3_kernel(t);
      f.weights.push_back(static_cast<float>(w));
      wsum += w;
    }
    if (std::abs(wsum) > 1e-12) {
      const float inv_s = static_cast<float>(1.0 / wsum);
      for (int k = 0; k < n; ++k) f.weights[w0 + static_cast<size_t>(k)] *= inv_s;
    } else {
      f.weights[w0] = 1.0f;
    }
  }
  return f;
}

}  // namespace

std::vector<uint8_t> base64_decode(std::string_view b64) {
  static constexpr std::array<int8_t, 256> kTable = []() {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    for (int i = 0; i < 26; ++i) t[static_cast<size_t>('A' + i)] = static_cast<int8_t>(i);
    for (int i = 0; i < 26; ++i) t[static_cast<size_t>('a' + i)] = static_cast<int8_t>(26 + i);
    for (int i = 0; i < 10; ++i) t[static_cast<size_t>('0' + i)] = static_cast<int8_t>(52 + i);
    t[static_cast<size_t>('+')] = 62;
    t[static_cast<size_t>('-')] = 62;  // url-safe variant
    t[static_cast<size_t>('/')] = 63;
    t[static_cast<size_t>('_')] = 63;  // url-safe variant
    return t;
  }();

  std::vector<uint8_t> out;
  const size_t est_bytes = (b64.size() / 4u) * 3u + 3u;
  out.reserve(std::min(est_bytes, kMaxImagePayloadBytes));
  uint32_t acc = 0;
  int bits = 0;
  for (unsigned char ch : b64) {
    if (ch == '=') break;
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
    const int8_t v = kTable[ch];
    if (v < 0) vx::fail("vision: invalid base64 character (0x{:02x})", static_cast<unsigned>(ch));
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      if (out.size() >= kMaxImagePayloadBytes) {
        vx::fail("vision: decoded image payload exceeds {} MiB limit",
                 static_cast<unsigned long long>(kMaxImagePayloadBytes >> 20));
      }
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  return out;
}

RgbImage decode_image_bytes(std::span<const uint8_t> bytes) {
  if (bytes.empty()) vx::fail("vision: empty image buffer");
  if (bytes.size() > kMaxImagePayloadBytes ||
      bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    vx::fail("vision: image payload too large ({} bytes, max {} MiB)",
             bytes.size(), static_cast<unsigned long long>(kMaxImagePayloadBytes >> 20));
  }
  // Probe image header dimensions BEFORE decoding to defeat compressed PNG/JPEG decompression bombs.
  int info_w = 0, info_h = 0, info_ch = 0;
  if (!stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &info_w, &info_h, &info_ch)) {
    const char* reason = stbi_failure_reason();
    vx::fail("vision: unsupported or corrupted image ({})", reason ? reason : "unknown format");
  }
  if (info_w <= 0 || info_h <= 0 || info_w > kMaxImageDim || info_h > kMaxImageDim ||
      static_cast<uint64_t>(info_w) * static_cast<uint64_t>(info_h) > kMaxImagePixels) {
    vx::fail("vision: image dimensions {}x{} exceed safety limits (max {}x{}, {} pixels)",
             info_w, info_h, kMaxImageDim, kMaxImageDim, static_cast<unsigned long long>(kMaxImagePixels));
  }

  int w = 0, h = 0, ch = 0;
  unsigned char* pixels = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &ch, 3);
  if (!pixels || w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim ||
      static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > kMaxImagePixels) {
    const char* reason = stbi_failure_reason();
    if (pixels) stbi_image_free(pixels);
    vx::fail("vision: failed to decode image ({})", reason ? reason : "invalid dimensions");
  }
  RgbImage img;
  img.width = w;
  img.height = h;
  img.rgb.assign(pixels, pixels + static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
  stbi_image_free(pixels);
  return img;
}

namespace {

bool is_ssrf_safe_ipv4_bytes(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
  (void)d;
  if (a == 0) return false;                              // 0.0.0.0/8 unspecified
  if (a == 10) return false;                             // 10.0.0.0/8 private
  if (a == 100 && (b >= 64 && b <= 127)) return false;   // 100.64.0.0/10 CGNAT
  if (a == 127) return false;                            // 127.0.0.0/8 loopback
  if (a == 169 && b == 254) return false;                // 169.254.0.0/16 link-local / cloud metadata IMDS
  if (a == 172 && (b >= 16 && b <= 31)) return false;    // 172.16.0.0/12 private
  if (a == 192 && b == 0 && c == 0) return false;        // 192.0.0.0/24 IETF protocol
  if (a == 192 && b == 0 && c == 2) return false;        // 192.0.2.0/24 TEST-NET-1
  if (a == 192 && b == 168) return false;                // 192.168.0.0/16 private
  if (a == 198 && (b == 18 || b == 19)) return false;    // 198.18.0.0/15 benchmarking
  if (a == 198 && b == 51 && c == 100) return false;     // 198.51.100.0/24 TEST-NET-2
  if (a == 203 && b == 0 && c == 113) return false;      // 203.0.113.0/24 TEST-NET-3
  if (a >= 224) return false;                            // 224.0.0.0/4 multicast + 240.0.0.0/4 reserved/broadcast
  return true;
}

bool parse_ipv4_strict(std::string_view s, std::array<uint8_t, 4>& out) {
  size_t pos = 0;
  for (int part = 0; part < 4; ++part) {
    if (pos >= s.size()) return false;
    const size_t dot = s.find('.', pos);
    const std::string_view seg = (dot == std::string_view::npos) ? s.substr(pos) : s.substr(pos, dot - pos);
    if (part < 3 && dot == std::string_view::npos) return false;
    if (part == 3 && dot != std::string_view::npos) return false;
    if (seg.empty() || seg.size() > 3) return false;
    if (seg.size() > 1 && seg[0] == '0') return false;
    int val = 0;
    for (char ch : seg) {
      if (ch < '0' || ch > '9') return false;
      val = val * 10 + (ch - '0');
    }
    if (val < 0 || val > 255) return false;
    out[static_cast<size_t>(part)] = static_cast<uint8_t>(val);
    pos = dot + 1;
  }
  return true;
}

bool parse_ipv6_strict(std::string_view s, std::array<uint8_t, 16>& out) {
  out.fill(0);
  if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
    s = s.substr(1, s.size() - 2);
  }
  const size_t pct = s.find('%');
  if (pct != std::string_view::npos) s = s.substr(0, pct);
  if (s.empty()) return false;

  std::vector<uint16_t> left;
  std::vector<uint16_t> right;
  bool seen_double_colon = false;
  size_t pos = 0;
  if (s.starts_with("::")) {
    seen_double_colon = true;
    pos = 2;
    if (pos == s.size()) return true;  // "::"
  }

  while (pos < s.size()) {
    const size_t colon = s.find(':', pos);
    const std::string_view seg = (colon == std::string_view::npos) ? s.substr(pos) : s.substr(pos, colon - pos);
    if (seg.empty()) return false;
    if (seg.find('.') != std::string_view::npos) {
      if (colon != std::string_view::npos) return false;
      std::array<uint8_t, 4> v4{};
      if (!parse_ipv4_strict(seg, v4)) return false;
      auto& dst = seen_double_colon ? right : left;
      dst.push_back(static_cast<uint16_t>((static_cast<uint16_t>(v4[0]) << 8) | v4[1]));
      dst.push_back(static_cast<uint16_t>((static_cast<uint16_t>(v4[2]) << 8) | v4[3]));
      break;
    }
    if (seg.size() > 4) return false;
    uint16_t v = 0;
    for (char ch : seg) {
      uint16_t d = 0;
      if (ch >= '0' && ch <= '9') d = static_cast<uint16_t>(ch - '0');
      else if (ch >= 'a' && ch <= 'f') d = static_cast<uint16_t>(10 + (ch - 'a'));
      else if (ch >= 'A' && ch <= 'F') d = static_cast<uint16_t>(10 + (ch - 'A'));
      else return false;
      v = static_cast<uint16_t>((v << 4) | d);
    }
    (seen_double_colon ? right : left).push_back(v);
    if (colon == std::string_view::npos) break;
    pos = colon + 1;
    if (pos < s.size() && s[pos] == ':') {
      if (seen_double_colon) return false;
      seen_double_colon = true;
      ++pos;
      if (pos == s.size()) break;
    } else if (pos == s.size()) {
      return false;
    }
  }

  if (seen_double_colon) {
    if (left.size() + right.size() >= 8) return false;
    const size_t zeros = 8 - left.size() - right.size();
    size_t idx = 0;
    for (uint16_t w : left) {
      out[idx * 2] = static_cast<uint8_t>(w >> 8);
      out[idx * 2 + 1] = static_cast<uint8_t>(w & 0xFFu);
      ++idx;
    }
    idx += zeros;
    for (uint16_t w : right) {
      out[idx * 2] = static_cast<uint8_t>(w >> 8);
      out[idx * 2 + 1] = static_cast<uint8_t>(w & 0xFFu);
      ++idx;
    }
    return true;
  }
  if (left.size() != 8) return false;
  for (size_t i = 0; i < 8; ++i) {
    out[i * 2] = static_cast<uint8_t>(left[i] >> 8);
    out[i * 2 + 1] = static_cast<uint8_t>(left[i] & 0xFFu);
  }
  return true;
}

bool is_ssrf_safe_ipv6_bytes(const std::array<uint8_t, 16>& b) {
  bool all_zero = true;
  for (int i = 0; i < 15; ++i) {
    if (b[static_cast<size_t>(i)] != 0) { all_zero = false; break; }
  }
  if (all_zero && (b[15] == 0 || b[15] == 1)) return false;  // :: unspecified or ::1 loopback
  // IPv4-mapped `::ffff:a.b.c.d`
  bool v4_mapped = true;
  for (int i = 0; i < 10; ++i) {
    if (b[static_cast<size_t>(i)] != 0) { v4_mapped = false; break; }
  }
  if (v4_mapped && b[10] == 0xFFu && b[11] == 0xFFu) {
    return is_ssrf_safe_ipv4_bytes(b[12], b[13], b[14], b[15]);
  }
  // NAT64 well-known prefix `64:ff9b::/96`
  if (b[0] == 0x00 && b[1] == 0x64 && b[2] == 0xFF && b[3] == 0x9B &&
      b[4] == 0 && b[5] == 0 && b[6] == 0 && b[7] == 0 && b[8] == 0 && b[9] == 0 && b[10] == 0 && b[11] == 0) {
    return is_ssrf_safe_ipv4_bytes(b[12], b[13], b[14], b[15]);
  }
  if ((b[0] & 0xFEu) == 0xFCu) return false;                           // fc00::/7 ULA private
  if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0x80u) return false;          // fe80::/10 link-local
  if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0xC0u) return false;          // fec0::/10 deprecated site-local
  if (b[0] == 0xFFu) return false;                                     // ff00::/8 multicast
  if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x0D && b[3] == 0xB8) return false;  // 2001:db8::/32 documentation
  return true;
}

std::string ascii_lower_str(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string resolve_and_verify_public_ip(const std::string& host, uint16_t port) {
#if defined(_WIN32)
  static bool wsa_ok = []() {
    WSADATA wsa{};
    return ::WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
  }();
  (void)wsa_ok;
#endif
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const std::string port_s = std::to_string(port);
  if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
    vx::fail("vision: DNS resolution failed for remote image host '{}'", host);
  }
  struct AddrGuard {
    addrinfo* p;
    ~AddrGuard() { if (p) ::freeaddrinfo(p); }
  } guard{res};

  std::string first_safe_ip;
  for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
    char ip_buf[INET6_ADDRSTRLEN] = {};
    if (ai->ai_family == AF_INET) {
      const auto* sin = reinterpret_cast<const sockaddr_in*>(ai->ai_addr);
      const auto* bytes = reinterpret_cast<const uint8_t*>(&sin->sin_addr);
      if (!is_ssrf_safe_ipv4_bytes(bytes[0], bytes[1], bytes[2], bytes[3])) {
        vx::fail("vision: remote image URL blocked by SSRF guard (resolved to non-public IPv4)");
      }
      if (::inet_ntop(AF_INET, &sin->sin_addr, ip_buf, sizeof(ip_buf)) && first_safe_ip.empty()) {
        first_safe_ip = ip_buf;
      }
    } else if (ai->ai_family == AF_INET6) {
      const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(ai->ai_addr);
      std::array<uint8_t, 16> b{};
      std::memcpy(b.data(), &sin6->sin6_addr, 16);
      if (!is_ssrf_safe_ipv6_bytes(b)) {
        vx::fail("vision: remote image URL blocked by SSRF guard (resolved to non-public IPv6)");
      }
      if (::inet_ntop(AF_INET6, &sin6->sin6_addr, ip_buf, sizeof(ip_buf)) && first_safe_ip.empty()) {
        first_safe_ip = ip_buf;
      }
    }
  }
  if (first_safe_ip.empty()) {
    vx::fail("vision: DNS returned no usable public IP for '{}'", host);
  }
  return first_safe_ip;
}

std::vector<uint8_t> fetch_remote_image_once(const std::string& full_url,
                                             const std::string& host,
                                             uint16_t port,
                                             const std::string& path,
                                             bool is_https,
                                             const std::string& resolved_ip,
                                             std::string& redirect_url_out) {
  redirect_url_out.clear();
#if defined(_WIN32)
  (void)full_url;
  (void)resolved_ip;
  auto utf8_to_wide = [](std::string_view s) -> std::wstring {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
  };
  auto wide_to_utf8 = [](const std::wstring& w) -> std::string {
    if (w.empty()) return {};
    const int n = ::WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s(static_cast<size_t>(n), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
  };

  struct HGuard {
    HINTERNET h = nullptr;
    ~HGuard() { if (h) ::WinHttpCloseHandle(h); }
  };
  HGuard hSession{::WinHttpOpen(L"VoltaXceed-Dense/0.1", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0)};
  if (!hSession.h) vx::fail("vision: WinHttpOpen failed");
  ::WinHttpSetTimeouts(hSession.h, 15000, 15000, 15000, 15000);

  const std::wstring whost = utf8_to_wide(host);
  const std::wstring wpath = utf8_to_wide(path);
  HGuard hConnect{::WinHttpConnect(hSession.h, whost.c_str(), static_cast<INTERNET_PORT>(port), 0)};
  if (!hConnect.h) vx::fail("vision: WinHttpConnect failed for '{}'", host);

  const DWORD req_flags = is_https ? WINHTTP_FLAG_SECURE : 0;
  HGuard hRequest{::WinHttpOpenRequest(hConnect.h, L"GET", wpath.c_str(), nullptr,
                                       WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, req_flags)};
  if (!hRequest.h) vx::fail("vision: WinHttpOpenRequest failed");

  DWORD redir_policy = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
  ::WinHttpSetOption(hRequest.h, WINHTTP_OPTION_REDIRECT_POLICY, &redir_policy, sizeof(redir_policy));

  if (!::WinHttpSendRequest(hRequest.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
      !::WinHttpReceiveResponse(hRequest.h, nullptr)) {
    vx::fail("vision: remote image HTTP request failed (WinHTTP error {})", static_cast<unsigned>(::GetLastError()));
  }

  DWORD status_code = 0;
  DWORD sc_len = sizeof(status_code);
  ::WinHttpQueryHeaders(hRequest.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status_code, &sc_len, WINHTTP_NO_HEADER_INDEX);
  if (status_code >= 300 && status_code < 400) {
    DWORD loc_bytes = 0;
    ::WinHttpQueryHeaders(hRequest.h, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX,
                          WINHTTP_NO_OUTPUT_BUFFER, &loc_bytes, WINHTTP_NO_HEADER_INDEX);
    if (loc_bytes > 0 && loc_bytes < 16384) {
      std::wstring wloc(loc_bytes / sizeof(wchar_t), L'\0');
      if (::WinHttpQueryHeaders(hRequest.h, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX,
                                wloc.data(), &loc_bytes, WINHTTP_NO_HEADER_INDEX)) {
        while (!wloc.empty() && wloc.back() == L'\0') wloc.pop_back();
        redirect_url_out = wide_to_utf8(wloc);
        return {};
      }
    }
    vx::fail("vision: remote image redirect missing Location header (HTTP {})", static_cast<unsigned>(status_code));
  }
  if (status_code != 200) {
    vx::fail("vision: remote image fetch returned HTTP {}", static_cast<unsigned>(status_code));
  }

  std::vector<uint8_t> out;
  while (true) {
    DWORD avail = 0;
    if (!::WinHttpQueryDataAvailable(hRequest.h, &avail)) {
      vx::fail("vision: WinHttpQueryDataAvailable failed");
    }
    if (avail == 0) break;
    if (out.size() + static_cast<size_t>(avail) > kMaxImagePayloadBytes) {
      vx::fail("vision: remote image exceeds {} MiB limit",
               static_cast<unsigned long long>(kMaxImagePayloadBytes >> 20));
    }
    const size_t old_sz = out.size();
    out.resize(old_sz + static_cast<size_t>(avail));
    DWORD got = 0;
    if (!::WinHttpReadData(hRequest.h, out.data() + old_sz, avail, &got)) {
      vx::fail("vision: WinHttpReadData failed");
    }
    out.resize(old_sz + static_cast<size_t>(got));
    if (got == 0) break;
  }
  return out;
#else
  // Prefer dynamically loaded `libcurl.so.4` (supports HTTPS/TLS + pinned `CURLOPT_RESOLVE` anti-DNS-rebinding!).
  static void* curl_lib = []() -> void* {
    void* h = ::dlopen("libcurl.so.4", RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = ::dlopen("libcurl.so", RTLD_LAZY | RTLD_LOCAL);
    return h;
  }();

  if (curl_lib) {
    using CurlEasyInit = void* (*)();
    using CurlEasyCleanup = void (*)(void*);
    using CurlEasySetopt = int (*)(void*, int, ...);
    using CurlEasyPerform = int (*)(void*);
    using CurlEasyGetinfo = int (*)(void*, int, ...);
    using CurlSlistAppend = void* (*)(void*, const char*);
    using CurlSlistFree = void (*)(void*);
    auto fn_init = reinterpret_cast<CurlEasyInit>(::dlsym(curl_lib, "curl_easy_init"));
    auto fn_cleanup = reinterpret_cast<CurlEasyCleanup>(::dlsym(curl_lib, "curl_easy_cleanup"));
    auto fn_setopt = reinterpret_cast<CurlEasySetopt>(::dlsym(curl_lib, "curl_easy_setopt"));
    auto fn_perform = reinterpret_cast<CurlEasyPerform>(::dlsym(curl_lib, "curl_easy_perform"));
    auto fn_getinfo = reinterpret_cast<CurlEasyGetinfo>(::dlsym(curl_lib, "curl_easy_getinfo"));
    auto fn_slist_append = reinterpret_cast<CurlSlistAppend>(::dlsym(curl_lib, "curl_slist_append"));
    auto fn_slist_free = reinterpret_cast<CurlSlistFree>(::dlsym(curl_lib, "curl_slist_free_all"));

    if (fn_init && fn_cleanup && fn_setopt && fn_perform && fn_getinfo) {
      void* curl = fn_init();
      if (!curl) vx::fail("vision: curl_easy_init failed");
      void* resolve_list = nullptr;
      struct CurlGuard {
        void* c;
        CurlEasyCleanup clean;
        void** slist;
        CurlSlistFree sfree;
        ~CurlGuard() {
          if (c && clean) clean(c);
          if (slist && *slist && sfree) sfree(*slist);
        }
      } guard{curl, fn_cleanup, &resolve_list, fn_slist_free};

      struct WriteCtx {
        std::vector<uint8_t> buf;
        bool too_large = false;
      } wctx;
      auto write_cb = +[](char* ptr, size_t size, size_t nmemb, void* userdata) -> size_t {
        auto* ctx = static_cast<WriteCtx*>(userdata);
        const size_t total = size * nmemb;
        if (ctx->buf.size() + total > kMaxImagePayloadBytes) {
          ctx->too_large = true;
          return 0;
        }
        ctx->buf.insert(ctx->buf.end(), reinterpret_cast<const uint8_t*>(ptr),
                        reinterpret_cast<const uint8_t*>(ptr) + total);
        return total;
      };

      constexpr int kOptUrl = 10002;
      constexpr int kOptWriteFn = 20011;
      constexpr int kOptWriteData = 10001;
      constexpr int kOptFollowLoc = 52;
      constexpr int kOptTimeout = 13;
      constexpr int kOptConnectTimeout = 78;
      constexpr int kOptNoSignal = 99;
      constexpr int kOptUserAgent = 10018;
      constexpr int kOptResolve = 10203;
      constexpr int kInfoResponseCode = 0x200002;
      constexpr int kInfoRedirectUrl = 0x10001f;

      fn_setopt(curl, kOptUrl, full_url.c_str());
      fn_setopt(curl, kOptWriteFn, write_cb);
      fn_setopt(curl, kOptWriteData, &wctx);
      fn_setopt(curl, kOptFollowLoc, 0L);
      fn_setopt(curl, kOptTimeout, 15L);
      fn_setopt(curl, kOptConnectTimeout, 10L);
      fn_setopt(curl, kOptNoSignal, 1L);
      fn_setopt(curl, kOptUserAgent, "VoltaXceed-Dense/0.1");
      if (fn_slist_append && fn_slist_free && !resolved_ip.empty()) {
        const std::string resolve_entry = host + ":" + std::to_string(port) + ":" + resolved_ip;
        resolve_list = fn_slist_append(nullptr, resolve_entry.c_str());
        if (resolve_list) fn_setopt(curl, kOptResolve, resolve_list);
      }

      const int rc = fn_perform(curl);
      if (wctx.too_large) {
        vx::fail("vision: remote image exceeds {} MiB limit",
                 static_cast<unsigned long long>(kMaxImagePayloadBytes >> 20));
      }
      if (rc != 0) {
        vx::fail("vision: libcurl failed fetching remote image (code={})", rc);
      }
      long status_code = 0;
      fn_getinfo(curl, kInfoResponseCode, &status_code);
      if (status_code >= 300 && status_code < 400) {
        char* redir = nullptr;
        if (fn_getinfo(curl, kInfoRedirectUrl, &redir) == 0 && redir && redir[0] != '\0') {
          redirect_url_out = redir;
          return {};
        }
        vx::fail("vision: remote image redirect missing Location (HTTP {})", status_code);
      }
      if (status_code != 200) {
        vx::fail("vision: remote image fetch returned HTTP {}", status_code);
      }
      return std::move(wctx.buf);
    }
  }

  // Fallback when `libcurl.so.4` is unavailable: POSIX TCP HTTP/1.1 client (HTTP only).
  if (is_https) {
    vx::fail("vision: HTTPS image fetch on Linux requires libcurl.so.4");
  }
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_NUMERICHOST;
  addrinfo* res = nullptr;
  const std::string port_s = std::to_string(port);
  if (::getaddrinfo(resolved_ip.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
    vx::fail("vision: failed to prepare socket for '{}'", resolved_ip);
  }
  const int fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  if (fd < 0) {
    ::freeaddrinfo(res);
    vx::fail("vision: socket() failed for remote image fetch");
  }
  timeval tv{};
  tv.tv_sec = 15;
  tv.tv_usec = 0;
  (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  const int crc = ::connect(fd, res->ai_addr, res->ai_addrlen);
  ::freeaddrinfo(res);
  if (crc != 0) {
    ::close(fd);
    vx::fail("vision: TCP connect failed for '{}:{}'", host, port);
  }

  const std::string req_str =
      "GET " + path + " HTTP/1.1\r\nHost: " + host + "\r\nUser-Agent: VoltaXceed-Dense/0.1\r\nConnection: close\r\n\r\n";
  size_t sent = 0;
  while (sent < req_str.size()) {
    const ssize_t n = ::send(fd, req_str.data() + sent, req_str.size() - sent, MSG_NOSIGNAL);
    if (n <= 0) {
      ::close(fd);
      vx::fail("vision: failed sending HTTP request to '{}'", host);
    }
    sent += static_cast<size_t>(n);
  }

  std::string raw;
  char buf[8192];
  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n == 0) break;
    if (n < 0) {
      ::close(fd);
      vx::fail("vision: timeout or read error fetching remote image from '{}'", host);
    }
    if (raw.size() + static_cast<size_t>(n) > kMaxImagePayloadBytes + 65536u) {
      ::close(fd);
      vx::fail("vision: remote image exceeds {} MiB limit",
               static_cast<unsigned long long>(kMaxImagePayloadBytes >> 20));
    }
    raw.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);

  const size_t sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) vx::fail("vision: malformed HTTP response from '{}'", host);
  const std::string_view hdrs(raw.data(), sep);
  const size_t nl = hdrs.find("\r\n");
  const std::string_view status_line = (nl == std::string_view::npos) ? hdrs : hdrs.substr(0, nl);
  const size_t sp = status_line.find(' ');
  const int status_code = (sp != std::string_view::npos) ? std::atoi(std::string(status_line.substr(sp + 1)).c_str()) : 0;
  if (status_code >= 300 && status_code < 400) {
    const std::string low_hdrs = ascii_lower_str(hdrs);
    const size_t lp = low_hdrs.find("\r\nlocation:");
    if (lp != std::string::npos) {
      size_t v0 = lp + 11;
      while (v0 < hdrs.size() && (hdrs[v0] == ' ' || hdrs[v0] == '\t')) ++v0;
      const size_t v1 = hdrs.find("\r\n", v0);
      redirect_url_out = std::string(hdrs.substr(v0, (v1 == std::string_view::npos) ? std::string_view::npos : (v1 - v0)));
      return {};
    }
    vx::fail("vision: remote HTTP redirect missing Location");
  }
  if (status_code != 200) {
    vx::fail("vision: remote image fetch returned HTTP {}", status_code);
  }
  const std::string_view body(raw.data() + sep + 4, raw.size() - sep - 4);
  if (body.size() > kMaxImagePayloadBytes) {
    vx::fail("vision: remote image exceeds {} MiB limit",
             static_cast<unsigned long long>(kMaxImagePayloadBytes >> 20));
  }
  return std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(body.data()),
                              reinterpret_cast<const uint8_t*>(body.data()) + body.size());
#endif
}

std::vector<uint8_t> fetch_remote_image_bytes(std::string_view initial_url) {
  std::string cur_url(initial_url);
  for (int hop = 0; hop <= 3; ++hop) {
    std::string host, path, err;
    uint16_t port = 0;
    bool is_https = false;
    if (!validate_remote_image_url(cur_url, host, port, path, is_https, err)) {
      vx::fail("vision: {}", err);
    }
    const std::string resolved_ip = resolve_and_verify_public_ip(host, port);
    std::string redir;
    auto data = fetch_remote_image_once(cur_url, host, port, path, is_https, resolved_ip, redir);
    if (redir.empty()) return data;
    if (redir.starts_with("/")) {
      cur_url = (is_https ? "https://" : "http://") + host + ":" + std::to_string(port) + redir;
    } else {
      cur_url = std::move(redir);
    }
  }
  vx::fail("vision: too many redirects while fetching remote image URL");
}

}  // namespace

bool is_ssrf_safe_ip_string(std::string_view ip) {
  while (!ip.empty() && (ip.front() == ' ' || ip.front() == '\t')) ip.remove_prefix(1);
  while (!ip.empty() && (ip.back() == ' ' || ip.back() == '\t')) ip.remove_suffix(1);
  if (ip.empty()) return false;
  std::array<uint8_t, 4> v4{};
  if (parse_ipv4_strict(ip, v4)) {
    return is_ssrf_safe_ipv4_bytes(v4[0], v4[1], v4[2], v4[3]);
  }
  std::array<uint8_t, 16> v6{};
  if (parse_ipv6_strict(ip, v6)) {
    return is_ssrf_safe_ipv6_bytes(v6);
  }
  return false;
}

bool validate_remote_image_url(std::string_view url,
                               std::string& host_out,
                               uint16_t& port_out,
                               std::string& path_out,
                               bool& is_https_out,
                               std::string& err_out) {
  host_out.clear();
  port_out = 0;
  path_out = "/";
  is_https_out = false;
  err_out.clear();

  for (unsigned char ch : url) {
    if (ch < 0x21 || ch == 0x7F) {
      err_out = "remote image URL contains control or whitespace characters";
      return false;
    }
  }
  const std::string low = ascii_lower_str(url);
  size_t off = 0;
  if (low.starts_with("https://")) {
    is_https_out = true;
    port_out = 443;
    off = 8;
  } else if (low.starts_with("http://")) {
    is_https_out = false;
    port_out = 80;
    off = 7;
  } else {
    err_out = "remote image URL must start with http:// or https://";
    return false;
  }

  const size_t slash = url.find('/', off);
  const size_t qmark = url.find('?', off);
  const size_t auth_end = std::min(slash, qmark);
  const std::string_view authority = (auth_end == std::string_view::npos) ? url.substr(off) : url.substr(off, auth_end - off);
  if (authority.empty()) {
    err_out = "remote image URL missing host";
    return false;
  }
  if (authority.find('@') != std::string_view::npos) {
    err_out = "remote image URL must not contain userinfo credentials";
    return false;
  }
  if (auth_end != std::string_view::npos) {
    const std::string_view rest = url.substr(auth_end);
    const size_t hash = rest.find('#');
    const std::string_view cleaned = (hash == std::string_view::npos) ? rest : rest.substr(0, hash);
    path_out = cleaned.starts_with("/") ? std::string(cleaned) : ("/" + std::string(cleaned));
  }

  std::string_view host_sv = authority;
  std::string_view port_sv;
  if (authority.front() == '[') {
    const size_t rb = authority.find(']');
    if (rb == std::string_view::npos) {
      err_out = "malformed IPv6 host in remote image URL";
      return false;
    }
    host_sv = authority.substr(1, rb - 1);
    if (rb + 1 < authority.size()) {
      if (authority[rb + 1] != ':') {
        err_out = "malformed port after IPv6 host";
        return false;
      }
      port_sv = authority.substr(rb + 2);
    }
  } else {
    const size_t colon = authority.rfind(':');
    if (colon != std::string_view::npos) {
      host_sv = authority.substr(0, colon);
      port_sv = authority.substr(colon + 1);
    }
  }

  if (host_sv.empty()) {
    err_out = "remote image URL has empty host";
    return false;
  }
  if (!port_sv.empty()) {
    int p = 0;
    for (char c : port_sv) {
      if (c < '0' || c > '9') {
        err_out = "invalid port in remote image URL";
        return false;
      }
      p = p * 10 + (c - '0');
      if (p > 65535) {
        err_out = "port out of range in remote image URL";
        return false;
      }
    }
    if (p <= 0) {
      err_out = "port out of range in remote image URL";
      return false;
    }
    port_out = static_cast<uint16_t>(p);
  }

  const std::string low_host = ascii_lower_str(host_sv);
  if (low_host == "localhost" || low_host.ends_with(".localhost") ||
      low_host.ends_with(".local") || low_host.ends_with(".internal")) {
    err_out = "remote image URL blocked by SSRF guard (local/internal hostname)";
    return false;
  }

  // If host is a literal IPv4/IPv6 address, enforce public-IP check immediately.
  std::array<uint8_t, 4> v4{};
  std::array<uint8_t, 16> v6{};
  if (parse_ipv4_strict(host_sv, v4)) {
    if (!is_ssrf_safe_ipv4_bytes(v4[0], v4[1], v4[2], v4[3])) {
      err_out = "remote image URL blocked by SSRF guard (private/loopback IPv4)";
      return false;
    }
  } else if (parse_ipv6_strict(host_sv, v6)) {
    if (!is_ssrf_safe_ipv6_bytes(v6)) {
      err_out = "remote image URL blocked by SSRF guard (private/loopback IPv6)";
      return false;
    }
  }

  host_out = std::string(host_sv);
  return true;
}

std::vector<uint8_t> load_image_bytes_from_source(std::string_view src,
                                                  bool allow_local_files,
                                                  bool allow_remote_urls) {
  while (!src.empty() && (src.front() == ' ' || src.front() == '\t' || src.front() == '\r' || src.front() == '\n')) {
    src.remove_prefix(1);
  }
  while (!src.empty() && (src.back() == ' ' || src.back() == '\t' || src.back() == '\r' || src.back() == '\n')) {
    src.remove_suffix(1);
  }
  if (src.empty()) vx::fail("vision: empty image source");

  auto starts_with_ci = [](std::string_view sv, std::string_view pfx) -> bool {
    if (sv.size() < pfx.size()) return false;
    for (size_t i = 0; i < pfx.size(); ++i) {
      unsigned char a = static_cast<unsigned char>(sv[i]);
      unsigned char b = static_cast<unsigned char>(pfx[i]);
      if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
      if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b - 'A' + 'a');
      if (a != b) return false;
    }
    return true;
  };

  if (starts_with_ci(src, "data:")) {
    const size_t comma = src.find(',');
    if (comma == std::string_view::npos) vx::fail("vision: malformed data URI (missing comma)");
    const std::string_view meta = src.substr(0, comma);
    if (!starts_with_ci(meta, "data:image/")) {
      vx::fail("vision: data URI must have image/* MIME type (got '{}')", meta);
    }
    std::string meta_low(meta);
    for (char& ch : meta_low) {
      if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    if (meta_low.find(";base64") == std::string::npos) {
      vx::fail("vision: data URI must be base64-encoded (got '{}')", meta);
    }
    return base64_decode(src.substr(comma + 1));
  }

  if (starts_with_ci(src, "http://") || starts_with_ci(src, "https://")) {
    if (!allow_remote_urls) {
      vx::fail("local/remote image URLs disabled; send base64 data URI or pass --allow-remote-images");
    }
    return fetch_remote_image_bytes(src);
  }

  if (!allow_local_files) {
    vx::fail("local/remote image URLs disabled; send base64 data URI or pass --allow-local-images");
  }

  std::string path_str(src);
  if (starts_with_ci(src, "file://")) {
    path_str = std::string(src.substr(7));
#if defined(_WIN32)
    if (path_str.size() >= 3 && path_str[0] == '/' && path_str[2] == ':') path_str.erase(0, 1);
#endif
  }

  std::ifstream f(vx::platform::utf8_path(path_str), std::ios::binary | std::ios::ate);
  if (!f) vx::fail("vision: cannot open image file '{}'", path_str);
  const std::streamsize sz = f.tellg();
  if (sz <= 0) vx::fail("vision: empty image file '{}'", path_str);
  if (static_cast<uint64_t>(sz) > kMaxImagePayloadBytes) {
    vx::fail("vision: image file '{}' exceeds {} MiB limit",
             path_str, static_cast<unsigned long long>(kMaxImagePayloadBytes >> 20));
  }
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<size_t>(sz));
  if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) {
    vx::fail("vision: failed to read image file '{}'", path_str);
  }
  return raw;
}

RgbImage load_image_from_source(std::string_view src, bool allow_local_files, bool allow_remote_urls) {
  const auto raw = load_image_bytes_from_source(src, allow_local_files, allow_remote_urls);
  return decode_image_bytes(raw);
}

std::pair<int, int> smart_resize_muse(int height, int width, int factor, int max_tokens) {
  if (height <= 0 || width <= 0 || factor <= 0 || max_tokens <= 0) {
    vx::fail("vision: invalid smart_resize inputs h={} w={} factor={} max_tokens={}", height, width, factor, max_tokens);
  }
  double ideal_h = static_cast<double>(height) / static_cast<double>(factor);
  double ideal_w = static_cast<double>(width) / static_cast<double>(factor);
  const double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
  if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
    ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
    ideal_w = ideal_h * ratio;
  }

  std::set<std::pair<int, int>> cands;
  const int h_lo = static_cast<int>(std::floor(ideal_h));
  const int h_hi = static_cast<int>(std::ceil(ideal_h));
  const int w_lo = static_cast<int>(std::floor(ideal_w));
  const int w_hi = static_cast<int>(std::ceil(ideal_w));
  for (int ph : {h_lo, h_hi}) {
    for (int pw : {w_lo, w_hi}) {
      if (ph >= 1 && pw >= 1 && static_cast<int64_t>(ph) * pw <= max_tokens) {
        cands.emplace(ph, pw);
      }
    }
  }
  if (cands.empty()) {
    cands.emplace(std::max(1, static_cast<int>(std::llround(ideal_h))),
                  std::max(1, static_cast<int>(std::llround(ideal_w))));
  }

  const double target_aspect = static_cast<double>(height) / static_cast<double>(width);
  std::pair<int, int> best = *cands.begin();
  double best_err = std::numeric_limits<double>::infinity();
  for (const auto& [ph, pw] : cands) {
    const double err = std::abs(static_cast<double>(ph) / static_cast<double>(pw) - target_aspect);
    if (err < best_err - 1e-12) {
      best_err = err;
      best = {ph, pw};
    }
  }
  return {best.first * factor, best.second * factor};
}

std::vector<float> lanczos3_resize_rgb_f32(const RgbImage& img, int dst_h, int dst_w) {
  if (img.width <= 0 || img.height <= 0 || dst_h <= 0 || dst_w <= 0) {
    vx::fail("vision: invalid resize dimensions ({}x{} -> {}x{})", img.width, img.height, dst_w, dst_h);
  }
  const int src_w = img.width;
  const int src_h = img.height;
  if (src_w == dst_w && src_h == dst_h) {
    std::vector<float> out(img.rgb.size());
    for (size_t i = 0; i < img.rgb.size(); ++i) out[i] = static_cast<float>(img.rgb[i]);
    return out;
  }

  const AxisFilter fx = build_lanczos3_filter(src_w, dst_w);
  const AxisFilter fy = build_lanczos3_filter(src_h, dst_h);

  // Horizontal pass: [src_h, dst_w, 3]
  std::vector<float> tmp(static_cast<size_t>(src_h) * static_cast<size_t>(dst_w) * 3u);
  for (int y = 0; y < src_h; ++y) {
    const uint8_t* src_row = img.rgb.data() + static_cast<size_t>(y) * src_w * 3u;
    float* tmp_row = tmp.data() + static_cast<size_t>(y) * dst_w * 3u;
    for (int dx = 0; dx < dst_w; ++dx) {
      const int x0 = fx.start[static_cast<size_t>(dx)];
      const int cnt = fx.count[static_cast<size_t>(dx)];
      const float* w = fx.weights.data() + fx.offsets[static_cast<size_t>(dx)];
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int k = 0; k < cnt; ++k) {
        const float wk = w[k];
        const uint8_t* p = src_row + static_cast<size_t>(x0 + k) * 3u;
        r += wk * static_cast<float>(p[0]);
        g += wk * static_cast<float>(p[1]);
        b += wk * static_cast<float>(p[2]);
      }
      tmp_row[static_cast<size_t>(dx) * 3u + 0u] = r;
      tmp_row[static_cast<size_t>(dx) * 3u + 1u] = g;
      tmp_row[static_cast<size_t>(dx) * 3u + 2u] = b;
    }
  }

  // Vertical pass: [dst_h, dst_w, 3], clamped to [0, 255] matching PIL uint8 output
  std::vector<float> out(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3u);
  for (int dy = 0; dy < dst_h; ++dy) {
    const int y0 = fy.start[static_cast<size_t>(dy)];
    const int cnt = fy.count[static_cast<size_t>(dy)];
    const float* w = fy.weights.data() + fy.offsets[static_cast<size_t>(dy)];
    float* dst_row = out.data() + static_cast<size_t>(dy) * dst_w * 3u;
    std::fill_n(dst_row, static_cast<size_t>(dst_w) * 3u, 0.0f);
    for (int k = 0; k < cnt; ++k) {
      const float wk = w[k];
      const float* t_row = tmp.data() + static_cast<size_t>(y0 + k) * dst_w * 3u;
      const size_t n_vals = static_cast<size_t>(dst_w) * 3u;
      for (size_t i = 0; i < n_vals; ++i) dst_row[i] += wk * t_row[i];
    }
    const size_t n_vals = static_cast<size_t>(dst_w) * 3u;
    for (size_t i = 0; i < n_vals; ++i) {
      dst_row[i] = std::clamp(std::round(dst_row[i]), 0.0f, 255.0f);
    }
  }
  return out;
}

PreprocessedImage preprocess_muse_image(const RgbImage& img,
                                        int patch_size,
                                        int temporal_patch_size,
                                        int merge_size,
                                        int max_image_tokens) {
  const auto [dst_h, dst_w] = smart_resize_muse(img.height, img.width, patch_size * merge_size, max_image_tokens);
  const auto resized = lanczos3_resize_rgb_f32(img, dst_h, dst_w);

  const int grid_h = dst_h / patch_size;
  const int grid_w = dst_w / patch_size;
  const int num_patches = grid_h * grid_w;
  const int patch_dim = temporal_patch_size * 3 * patch_size * patch_size;

  PreprocessedImage out;
  out.grid_t = 1;
  out.grid_h = grid_h;
  out.grid_w = grid_w;
  out.num_patches = num_patches;
  out.num_merged_tokens = num_patches / (merge_size * merge_size);
  out.patch_dim = patch_dim;
  out.pixel_values.resize(static_cast<size_t>(num_patches) * static_cast<size_t>(patch_dim));

  constexpr float kScale = 2.0f / 255.0f;  // (x / 255 - 0.5) / 0.5
  const int p_area = patch_size * patch_size;
  const int frame_patch_elems = 3 * p_area;

  for (int gh = 0; gh < grid_h; ++gh) {
    for (int gw = 0; gw < grid_w; ++gw) {
      const size_t p_idx = static_cast<size_t>(gh * grid_w + gw);
      float* dst = out.pixel_values.data() + p_idx * static_cast<size_t>(patch_dim);
      // Layout: (temporal_patch_size, channel=3, patch_size, patch_size) — matches MuseGlimmerImageProcessor.patchify
      for (int c = 0; c < 3; ++c) {
        float* dst_c = dst + static_cast<size_t>(c) * p_area;
        for (int py = 0; py < patch_size; ++py) {
          const int y = gh * patch_size + py;
          const float* row = resized.data() + (static_cast<size_t>(y) * dst_w + static_cast<size_t>(gw * patch_size)) * 3u;
          for (int px = 0; px < patch_size; ++px) {
            dst_c[py * patch_size + px] = row[px * 3 + c] * kScale - 1.0f;
          }
        }
      }
      // Replicate the spatial patch across temporal_patch_size frames (t = 1..T_p-1)
      for (int t = 1; t < temporal_patch_size; ++t) {
        std::memcpy(dst + static_cast<size_t>(t) * frame_patch_elems,
                    dst, static_cast<size_t>(frame_patch_elems) * sizeof(float));
      }
    }
  }
  return out;
}

VisionGridGeometry build_muse_vision_geometry(int grid_h,
                                              int grid_w,
                                              int pos_side,
                                              int patch_size,
                                              int merge_size,
                                              int head_dim,
                                              float rope_theta) {
  (void)patch_size;
  const int N = grid_h * grid_w;
  if (N <= 0 || (grid_h % merge_size) != 0 || (grid_w % merge_size) != 0) {
    vx::fail("vision: invalid grid ({}x{}) for merge_size={}", grid_h, grid_w, merge_size);
  }
  if ((head_dim % 4) != 0) {
    vx::fail("vision: head_dim={} must be divisible by 4 for 2D axial RoPE", head_dim);
  }

  VisionGridGeometry geo;
  geo.num_patches = N;
  geo.num_merged_tokens = N / (merge_size * merge_size);
  geo.head_dim = head_dim;

  // 1. Bilinear 4-tap position-embedding interpolation matching:
  //    get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]], side=pos_side,
  //                                                 mode="bilinear", align_corners=False,
  //                                                 spatial_merge_size=1, padding="zeros")
  geo.interp_indices.resize(static_cast<size_t>(N) * 4u);
  geo.interp_weights.resize(static_cast<size_t>(N) * 4u);
  const float fside = static_cast<float>(pos_side);
  for (int within = 0; within < N; ++within) {
    // Swapped grid_thw[:, [0, 2, 1]] => heights = grid_w, widths = grid_h
    const int row = within / grid_h;
    const int col = within % grid_h;
    const float src_h = (static_cast<float>(row) + 0.5f) * fside / static_cast<float>(grid_w) - 0.5f;
    const float src_w = (static_cast<float>(col) + 0.5f) * fside / static_cast<float>(grid_h) - 0.5f;
    const int fh = static_cast<int>(std::floor(src_h));
    const int fw = static_cast<int>(std::floor(src_w));

    int h_tap[2], w_tap[2];
    float h_w[2], w_w[2];
    for (int o = 0; o < 2; ++o) {
      const int rh = fh + o;
      h_tap[o] = std::clamp(rh, 0, pos_side - 1);
      float wh = std::max(0.0f, 1.0f - std::abs(src_h - static_cast<float>(rh)));
      if (rh < 0 || rh >= pos_side) wh = 0.0f;
      h_w[o] = wh;

      const int rw = fw + o;
      w_tap[o] = std::clamp(rw, 0, pos_side - 1);
      float ww = std::max(0.0f, 1.0f - std::abs(src_w - static_cast<float>(rw)));
      if (rw < 0 || rw >= pos_side) ww = 0.0f;
      w_w[o] = ww;
    }

    int32_t* idx_out = geo.interp_indices.data() + static_cast<size_t>(within) * 4u;
    float* w_out = geo.interp_weights.data() + static_cast<size_t>(within) * 4u;
    idx_out[0] = h_tap[0] * pos_side + w_tap[0];
    idx_out[1] = h_tap[0] * pos_side + w_tap[1];
    idx_out[2] = h_tap[1] * pos_side + w_tap[0];
    idx_out[3] = h_tap[1] * pos_side + w_tap[1];
    w_out[0] = h_w[0] * w_w[0];
    w_out[1] = h_w[0] * w_w[1];
    w_out[2] = h_w[1] * w_w[0];
    w_out[3] = h_w[1] * w_w[1];
  }

  // 2. Window permutation (spatial_merge_size = 1, vit_window = pos_side = 32 patches)
  const int win = pos_side;
  geo.window_index.reserve(static_cast<size_t>(N));
  geo.cu_window_seqlens.push_back(0);
  for (int h0 = 0; h0 < grid_h; h0 += win) {
    const int h1 = std::min(grid_h, h0 + win);
    for (int w0 = 0; w0 < grid_w; w0 += win) {
      const int w1 = std::min(grid_w, w0 + win);
      for (int h = h0; h < h1; ++h) {
        for (int w = w0; w < w1; ++w) {
          geo.window_index.push_back(h * grid_w + w);
        }
      }
      geo.cu_window_seqlens.push_back(static_cast<int32_t>(geo.window_index.size()));
    }
  }
  geo.reverse_window_index.resize(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) {
    geo.reverse_window_index[static_cast<size_t>(geo.window_index[static_cast<size_t>(i)])] = i;
  }
  geo.cu_full_seqlens = {0, N};

  // 3. 2D Axial RoPE in windowed token order:
  //    position_ids = get_vision_position_ids(grid_thw, 1).flip(-1) + 1  -> (w + 1, h + 1)
  //    position_ids = position_ids[window_index, :]
  const int spatial_dim = head_dim / 2;
  const int n_freq = spatial_dim / 2;  // 24 for head_dim=96
  std::vector<double> inv_freq(static_cast<size_t>(n_freq));
  for (int k = 0; k < n_freq; ++k) {
    inv_freq[static_cast<size_t>(k)] =
        1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2 * k) / static_cast<double>(spatial_dim));
  }

  geo.rope_cos.resize(static_cast<size_t>(N) * static_cast<size_t>(head_dim));
  geo.rope_sin.resize(static_cast<size_t>(N) * static_cast<size_t>(head_dim));
  for (int i = 0; i < N; ++i) {
    const int orig = geo.window_index[static_cast<size_t>(i)];
    const double h_pos = static_cast<double>(orig / grid_w) + 1.0;
    const double w_pos = static_cast<double>(orig % grid_w) + 1.0;
    float* c_row = geo.rope_cos.data() + static_cast<size_t>(i) * static_cast<size_t>(head_dim);
    float* s_row = geo.rope_sin.data() + static_cast<size_t>(i) * static_cast<size_t>(head_dim);
    for (int k = 0; k < n_freq; ++k) {
      const double a0 = w_pos * inv_freq[static_cast<size_t>(k)];
      const double a1 = h_pos * inv_freq[static_cast<size_t>(k)];
      const float c0 = static_cast<float>(std::cos(a0));
      const float s0 = static_cast<float>(std::sin(a0));
      const float c1 = static_cast<float>(std::cos(a1));
      const float s1 = static_cast<float>(std::sin(a1));
      c_row[k] = c0;
      c_row[n_freq + k] = c1;
      c_row[spatial_dim + k] = c0;
      c_row[spatial_dim + n_freq + k] = c1;
      s_row[k] = s0;
      s_row[n_freq + k] = s1;
      s_row[spatial_dim + k] = s0;
      s_row[spatial_dim + n_freq + k] = s1;
    }
  }

  // 4. Pixel shuffle index: groups merge_size x merge_size spatial blocks
  geo.pixel_shuffle_index.reserve(static_cast<size_t>(N));
  const int bh_cnt = grid_h / merge_size;
  const int bw_cnt = grid_w / merge_size;
  for (int bh = 0; bh < bh_cnt; ++bh) {
    for (int bw = 0; bw < bw_cnt; ++bw) {
      for (int ih = 0; ih < merge_size; ++ih) {
        for (int iw = 0; iw < merge_size; ++iw) {
          geo.pixel_shuffle_index.push_back((bh * merge_size + ih) * grid_w + (bw * merge_size + iw));
        }
      }
    }
  }
  return geo;
}

}  // namespace axd::vision
