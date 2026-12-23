#pragma once
// Zero-friction CLI Model Bundle Auto-Discovery, HuggingFace Hub Pull/Cache,
// Config File (.json / .toml) Loader, and Strict Flag Parsing for VoltaXceed-Dense (`vxd`).
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace axd::cli {

enum class GgufRole : uint8_t {
  Unknown = 0,
  MainModel = 1,
  DFlashDrafter = 2,
  VisionMmproj = 3,
  LoraAdapter = 4,
};

struct DiscoveredBundle {
  std::string id;                   // Clean model ID (alias / stem / repo name)
  std::string display_name;         // Human-friendly label
  std::filesystem::path main_path;  // Primary GGUF (shard 1 for split GGUF)
  std::vector<std::filesystem::path> shard_paths;  // Exact verified 1-per-index shard paths (size == num_shards)
  std::filesystem::path drafter_path;
  std::vector<std::filesystem::path> drafter_shard_paths;  // Exact verified shard paths for drafter (if any)
  std::filesystem::path mmproj_path;
  std::vector<std::filesystem::path> mmproj_shard_paths;   // Exact verified shard paths for vision mmproj (if any)
  std::filesystem::path tokenizer_json_path;               // Companion tokenizer.json for FITQ models (if present)
  uint64_t main_bytes = 0;
  uint64_t drafter_bytes = 0;
  uint64_t mmproj_bytes = 0;
  int num_shards = 1;
  std::string family;
  std::string quant_hint;
  std::string source_dir;
};

struct HfRepoSpec {
  bool valid = false;
  std::string org;
  std::string repo;
  std::string revision;  // Optional `@rev` / `@tag` / `@sha` (empty = default branch)
  std::string filter;    // Optional `:tag` / quant / filename filter (e.g. `VTQ_T3P5` or `Q4_K_M`)

  std::string repo_id() const { return org + "/" + repo; }
  std::string cache_slug() const { return org + "__" + repo; }
};

struct PullOptions {
  bool verify_sha256 = true;
  bool quiet = false;
  std::filesystem::path cache_dir;  // Empty -> `default_vxd_cache_dir()`
  std::string hf_token;             // Empty -> reads `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`
};

// Default local model cache directory: `$VXD_CACHE_DIR`, else `%LOCALAPPDATA%\vxd\models` (Windows)
// or `$XDG_CACHE_HOME/vxd/models` / `$HOME/.cache/vxd/models` (POSIX).
std::filesystem::path default_vxd_cache_dir();

// Parses `hf:org/repo[@revision][:filter]`, `hf://org/repo[@revision][:filter]`,
// `https://huggingface.co/org/repo[/tree/<rev>]`, or bare `org/repo[@revision][:filter]`
// (when `allow_bare == true` and not an existing local path).
// Validates strict character sets and rejects path traversal (`..`, slashes, leading `-`).
HfRepoSpec parse_hf_spec(std::string_view raw, bool allow_bare = true);

// Builds the HuggingFace model metadata API URL honoring an optional `@revision` / `@tag` / `@sha`.
std::string build_hf_metadata_url(const HfRepoSpec& spec);

// Returns true iff every shard (and attached companion) of `bundle` has a provenance sidecar matching
// `requested_rev` (either exact 40-hex commit SHA or recorded `ref=<requested_rev>`). Always true when
// `requested_rev` is empty.
bool cached_bundle_matches_requested_revision(const DiscoveredBundle& bundle,
                                              std::string_view requested_rev);

// Selects the exact revision identifier to verify during offline fallback:
// when metadata lookup already resolved an immutable 40-hex commit SHA before tree-listing failed,
// verify offline cache against that resolved commit SHA rather than a mutable tag string (P1-11).
std::string resolve_offline_fallback_check_rev(std::string_view requested_rev,
                                               std::string_view resolved_commit_sha,
                                               bool has_immutable_rev);

// Atomically records `(provenance_token, optional ref=<requested_ref>)` into `<file_path>.vxd_rev`,
// preserving other existing `ref=` mappings that point to the same immutable `provenance_token` (P1-11).
void record_file_rev_ref(const std::filesystem::path& file_path,
                         std::string_view provenance_token,
                         std::string_view requested_ref = "");

// Best-effort persists verified `.vxd_rev` sidecar ref mappings for already-verified cached files under
// the repo lock, RE-VERIFYING EVERY selected file's SHA-256 / size / provenance AFTER acquiring
// `RepoPullLock` so a concurrent pull replacing commit A with commit B can NEVER have commit A stamped
// onto commit B or return a mixed-commit bundle (P0-3/P0-5/P1-8).
struct VerifiedRevUpdate {
  std::filesystem::path file_path;
  std::string provenance_token;
  std::string requested_ref;
  std::string expected_sha256;  // 64-hex lowercase SHA-256 (empty if provenance-only)
  uint64_t expected_size = 0;
  bool needs_rev_write = true;  // False = re-verify under lock only (already up-to-date `.vxd_rev`)
};

enum class RevPersistStatus : uint8_t {
  Persisted = 0,
  ReadOnlySkipped = 1,
  FilesChangedUnderLock = 2,
};

RevPersistStatus try_persist_verified_rev_refs(
    const std::filesystem::path& repo_dir,
    const std::vector<VerifiedRevUpdate>& updates,
    bool quiet = false,
    std::string* out_warning = nullptr,
    const std::function<void()>& after_verified_under_lock = {},
    const std::function<void()>& validate_before_commit = {},
    bool force_readonly_lock_fallback = false);

// Discovers a single runnable model bundle directly from an exact list of verified file paths
// (used inside `RepoPullLock` before sidecar commit so failed discovery never mutates `.vxd_rev`, P1-2).
DiscoveredBundle discover_model_bundle_from_paths(const std::filesystem::path& dir,
                                                  const std::vector<std::filesystem::path>& verified_paths,
                                                  std::string_view preferred_filter = "");

// Pre-commit variant for partial-download HF pulls (R9 P1-2): validates & discovers a runnable bundle
// from `(logical_final_path, physical_staged_or_live_path)` pairs BEFORE `commit_staged_files_atomic()`
// mutates any live cached weights or `.vxd_rev` sidecars!
DiscoveredBundle discover_model_bundle_from_staged_map(
    const std::filesystem::path& dir,
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& logical_to_physical,
    std::string_view preferred_filter = "");

// Probes whether `.vxd_pull.lock` in `repo_dir` is currently locked by an active exclusive or shared
// `RepoPullLock` handle (non-blocking OS lock test for diagnostics & concurrency tests).
bool is_repo_pull_lock_held(const std::filesystem::path& repo_dir);

// Formats the exact runnable `vxd serve ...` hint printed by `vxd pull`, quoting `b.main_path` (plus
// explicit `--drafter` / `--mmproj` or `--drafter suffix` / `--no-vision` when companions are absent) (P1-10/P1-12).
std::string format_pull_run_command(const DiscoveredBundle& b);

// Selects required companion support files (e.g., `tokenizer.json` for FITQ models) from `all_repo_files`
// so they are downloaded and verified from the exact same pinned revision as the selected model weights.
std::vector<std::string> select_hf_support_files(const std::vector<std::string>& all_repo_files,
                                                 const std::vector<std::string>& selected_ggufs);

// Registers the CLI default primary bundle into a Router Mode catalog without ever overwriting another
// catalog entry's ID: matches by OS canonical path first to reuse its catalog ID, and throws on any
// ID collision against a different canonical file. Returns the final resolved model ID.
std::string register_router_default_bundle(std::vector<DiscoveredBundle>& catalog,
                                           const DiscoveredBundle& primary,
                                           std::string_view explicit_alias = "");

// Classifies a GGUF file into MainModel / DFlashDrafter / VisionMmproj / LoraAdapter using
// lightweight GGUF header metadata + filename heuristics.
GgufRole classify_gguf_role(const std::filesystem::path& path,
                            std::string* out_arch = nullptr,
                            std::string* out_quant_hint = nullptr);

// Discovers a runnable model bundle from either:
//   - a single `.gguf` file (auto-finding sibling DFlash drafter & Vision mmproj in its folder), OR
//   - a directory (grouping split GGUFs and picking the best-fitting MainModel + DFlash + Vision).
// When `avail_vram_bytes > 0`, prefers compact VTQ/FITQ/NVFP4 drafters/quants that fit VRAM.
DiscoveredBundle discover_model_bundle(const std::filesystem::path& path_or_dir,
                                       uint64_t avail_vram_bytes = 0,
                                       std::string_view preferred_filter = "",
                                       bool auto_drafter = true,
                                       bool auto_vision = true);

// Scans one or more directories (including 1-level subdirectories) and returns all runnable model bundles
// (used by `vxd list` and Router Mode `vxd serve --models-dir`).
std::vector<DiscoveredBundle> discover_all_models_in_dirs(const std::vector<std::filesystem::path>& dirs,
                                                          uint64_t avail_vram_bytes = 0);

// Downloads (or resumes from cache) a HuggingFace GGUF repo/bundle using zero-dependency argv-safe `curl`
// with optional SHA-256 verification against `SHA256SUMS.txt` / Git LFS OID, returning the discovered bundle.
DiscoveredBundle pull_hf_model(const HfRepoSpec& spec, const PullOptions& opts = {});

// Lists all cached bundles in `cache_dir` (defaults to `default_vxd_cache_dir()`).
std::vector<DiscoveredBundle> list_cached_bundles(const std::filesystem::path& cache_dir = {});

// Removes a cached bundle matching `query` (slug, `org/repo`, or model ID). Returns true if removed.
bool remove_cached_bundle(std::string_view query, const std::filesystem::path& cache_dir = {});

// Computes lowercase hex SHA-256 of a file (pure C++20 FIPS 180-4, zero external dependencies).
std::string sha256_file_hex(const std::filesystem::path& path);

// Transactionally commits staged temp files `{tmp_path, dst_path}` into place (and optionally
// invalidates/removes obsolete sidecar paths in `removals`) with backup + rollback:
// never deletes live targets before replacement, and restores all prior targets & sidecars if any step fails.
void commit_staged_files_atomic(
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& swaps,
    const std::vector<std::filesystem::path>& removals = {});

// Expands any selected split GGUF shard filename (`*-NNNNN-of-MMMMM.gguf`) to the full `1..MMMMM`
// shard group from `all_repo_files`, validating shard completeness (`1..MMMMM` all present).
std::vector<std::string> expand_and_validate_split_selection(
    const std::vector<std::string>& all_repo_files,
    const std::vector<std::string>& initial_selected);

// Resolves the expected 64-hex SHA-256 from `SHA256SUMS.txt` and HuggingFace Git LFS `lfs.oid`.
// Throws immediately if both sources are present and disagree (preventing mixed-revision reuse).
std::string resolve_verified_expected_sha(std::string_view sha256sums_hex,
                                          std::string_view lfs_oid_hex,
                                          bool verify_enabled,
                                          std::string_view filename);

// Validates that a file to be downloaded/installed has EITHER a 64-hex cryptographic SHA-256
// checksum OR an immutable provenance token (`rev|oid|size`), throwing if both are absent.
void require_verifiable_pull_identity(std::string_view expected_sha_hex,
                                      std::string_view provenance_token,
                                      std::string_view filename);

// Loads flat/sectioned `.json` or `.toml` config file into normalized lowercase snake_case keys
// (e.g., `ctx`, `parallel`, `kv_mode`, `host`, `port`, `api_key`, `model`, `drafter`, `mmproj`, ...).
std::unordered_map<std::string, std::string> load_vxd_config_file(const std::filesystem::path& path);

// Strict numeric CLI parsers that always name the offending flag on error.
int parse_int_flag(std::string_view raw, std::string_view flag_name, int min_v, int max_v);
float parse_float_flag(std::string_view raw, std::string_view flag_name, float min_v, float max_v);
uint64_t parse_u64_flag(std::string_view raw, std::string_view flag_name, uint64_t min_v, uint64_t max_v);

// Parses `--ctx` value: `"auto"` sets `out_auto = true`, otherwise validates `[128, 4194304]`.
int parse_ctx_flag(std::string_view raw, std::string_view flag_name, bool& out_auto);

// Parses `--tensor-split` value: `"auto"` returns empty vector (auto VRAM/BW proportional),
// otherwise parses positive comma- or colon-separated weights (e.g. `"75,25"` or `"75:25"`).
std::vector<float> parse_tensor_split_flag(std::string_view raw, bool& out_auto);

// Returns the closest known flag within edit distance <= 3 (empty if none close).
std::string suggest_closest_flag(std::string_view unknown_flag,
                                 const std::vector<std::string_view>& known_flags);

}  // namespace axd::cli
