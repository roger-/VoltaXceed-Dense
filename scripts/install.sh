#!/usr/bin/env bash
# VoltaXceed-Dense (`vxd`) Linux x86_64 Installer (sm_70 Volta / sm_75 Turing / sm_80-86 Ampere)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/VoltaXceed-Dense/main/scripts/install.sh | bash
# Optional env vars:
#   VXD_VERSION=v0.2.0       Install a specific release tag (default: latest)
#   VXD_INSTALL_DIR=/usr/local/bin  Destination directory (default: $HOME/.local/bin)
set -euo pipefail

REPO="${VXD_REPO:-wjsghk7664/VoltaXceed-Dense}"
VERSION="${VXD_VERSION:-latest}"
INSTALL_DIR="${VXD_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
if [[ "$OS" != "Linux" ]]; then
  echo "Error: install.sh supports Linux only (detected: $OS). On Windows, use scripts/install.ps1." >&2
  exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) ;;
  *)
    echo "Error: unsupported CPU architecture '$ARCH' (expected x86_64)." >&2
    exit 1
    ;;
esac

if [[ "$VERSION" == "latest" ]]; then
  API_URL="https://api.github.com/repos/${REPO}/releases/latest"
else
  API_URL="https://api.github.com/repos/${REPO}/releases/tags/${VERSION}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[vxd] Resolving release metadata (${VERSION}) from ${REPO}..."
RELEASE_JSON="${TMP_DIR}/release.json"
curl -fsSL --retry 3 --retry-delay 2 \
  -H "Accept: application/vnd.github+json" \
  -H "User-Agent: VoltaXceed-Dense-Installer" \
  "$API_URL" -o "$RELEASE_JSON"

TAG="$(grep -oE '"tag_name"[[:space:]]*:[[:space:]]*"[^"]+"' "$RELEASE_JSON" | head -n 1 | sed -E 's/.*"([^"]+)"$/\1/')"
if [[ -z "$TAG" ]]; then
  echo "Error: could not resolve release tag from ${API_URL}" >&2
  exit 1
fi

# Extract all browser_download_url entries from the release JSON (zero python/jq dependency).
URLS_FILE="${TMP_DIR}/asset_urls.txt"
grep -oE '"browser_download_url"[[:space:]]*:[[:space:]]*"[^"]+"' "$RELEASE_JSON" \
  | sed -E 's/.*"([^"]+)"$/\1/' > "$URLS_FILE" || true

# Priority:
#   1. voltaxceed-dense-<TAG>-linux-x86_64-sm70.tar.gz (actual release archive format)
#   2. Any *linux*x86_64*.tar.gz archive in the release
#   3. Bare binary fallback (vxd-linux-x86_64-sm70)
ASSET_URL=""
for pat in \
  "voltaxceed-dense-${TAG}-linux-x86_64-sm70\.tar\.gz$" \
  "linux-x86_64.*\.tar\.gz$" \
  "vxd-linux-x86_64-sm70$"; do
  ASSET_URL="$(grep -E "$pat" "$URLS_FILE" | head -n 1 || true)"
  if [[ -n "$ASSET_URL" ]]; then
    break
  fi
done

if [[ -z "$ASSET_URL" ]]; then
  echo "Error: release ${TAG} of ${REPO} does not contain a Linux x86_64 binary asset." >&2
  echo "Check https://github.com/${REPO}/releases/tag/${TAG} or build from source:" >&2
  echo "  git clone https://github.com/${REPO}.git && cd VoltaXceed-Dense" >&2
  echo "  cmake -S . -B build -DVXD_CUDA=ON && cmake --build build -j" >&2
  exit 1
fi

SHA_URL="$(grep -E '/SHA256SUMS\.txt$' "$URLS_FILE" | head -n 1 || true)"
if [[ -z "$SHA_URL" ]]; then
  echo "Error: release ${TAG} is missing SHA256SUMS.txt; refusing unverified download." >&2
  exit 1
fi

ASSET="$(basename "$ASSET_URL")"
echo "[vxd] Downloading ${ASSET} (${TAG}) from ${REPO}..."
curl -fL --retry 3 --retry-delay 2 "$ASSET_URL" -o "${TMP_DIR}/${ASSET}"
curl -fL --retry 3 --retry-delay 2 "$SHA_URL" -o "${TMP_DIR}/SHA256SUMS.txt"

EXPECTED_SHA="$(awk -v f="$ASSET" '{
  name = $2;
  sub(/^\*/, "", name);
  sub(/^\.\//, "", name);
  if (name == f) { print tolower($1); exit }
}' "${TMP_DIR}/SHA256SUMS.txt")"
if [[ -z "$EXPECTED_SHA" ]]; then
  echo "Error: could not find ${ASSET} entry in SHA256SUMS.txt" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
else
  echo "Error: neither sha256sum nor shasum is installed; cannot verify checksum." >&2
  exit 1
fi

if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "Error: SHA-256 mismatch for ${ASSET}!" >&2
  echo "  expected: ${EXPECTED_SHA}" >&2
  echo "  actual  : ${ACTUAL_SHA}" >&2
  exit 1
fi
echo "[vxd] SHA-256 verified (${ACTUAL_SHA:0:16}...)"

mkdir -p "$INSTALL_DIR"
if [[ "$ASSET" == *.tar.gz ]]; then
  EXTRACT_DIR="${TMP_DIR}/extract"
  mkdir -p "$EXTRACT_DIR"
  tar -xzf "${TMP_DIR}/${ASSET}" -C "$EXTRACT_DIR"
  BIN_SRC="$(find "$EXTRACT_DIR" -type f -name 'vxd' | head -n 1 || true)"
  if [[ -z "$BIN_SRC" ]]; then
    echo "Error: extracted archive ${ASSET} did not contain a 'vxd' binary." >&2
    exit 1
  fi
  install -m 0755 "$BIN_SRC" "${INSTALL_DIR}/vxd"
else
  install -m 0755 "${TMP_DIR}/${ASSET}" "${INSTALL_DIR}/vxd"
fi

echo "[vxd] Installed ${TAG} to ${INSTALL_DIR}/vxd"
"${INSTALL_DIR}/vxd" --version || true

case ":$PATH:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "Quick Start:"
echo "  vxd probe"
echo "  vxd pull hf:karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw"
echo "  vxd serve"
