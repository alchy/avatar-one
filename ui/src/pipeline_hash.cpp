// @component avatar-one-ui-core
// @purpose   Canonical 64-bit FNV-1a pipeline fingerprint matching Python compute_pipeline_fingerprint().
// @depends   core
#include "avatar_one/pipeline_hash.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace avatar_one::ui {

namespace {

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr uint64_t kCheckpointChunkBytes = 65536ULL;  // 64 KB

inline void fnvFeedBytes(uint64_t& h, const char* data, std::streamsize n) {
    for (std::streamsize i = 0; i < n; ++i) {
        h ^= static_cast<unsigned char>(data[i]);
        h *= kFnvPrime;
    }
}

inline void fnvFeedSep(uint64_t& h) {
    h ^= 0xFFULL;
    h *= kFnvPrime;
}

std::string trimEnv(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw) return {};
    std::string s(raw);
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    const auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string toLowerAscii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::filesystem::path expandUserPath(const std::string& raw) {
    if (raw == "~" || raw.rfind("~/", 0) == 0) {
        const char* home = std::getenv("HOME");
        if (home && *home) {
            return raw.size() <= 2
                ? std::filesystem::path(home)
                : (std::filesystem::path(home) / raw.substr(2));
        }
    }
    return std::filesystem::path(raw);
}

void fnvFeedFullFile(uint64_t& h, const std::filesystem::path& fp) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(fp, ec)) return;
    std::ifstream ifs(fp, std::ios::binary);
    if (!ifs) return;
    char buf[8192];
    while (ifs.read(buf, sizeof(buf)) || ifs.gcount() > 0) {
        fnvFeedBytes(h, buf, ifs.gcount());
    }
}

void fnvFeedChunkedBinary(uint64_t& h, const std::filesystem::path& fp, const std::string& prefix = {}) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(fp, ec)) return;
    const uint64_t fsz = static_cast<uint64_t>(std::filesystem::file_size(fp, ec));
    if (ec) return;
    const std::string header = prefix + std::to_string(fsz);
    fnvFeedBytes(h, header.data(), static_cast<std::streamsize>(header.size()));

    std::ifstream cfs(fp, std::ios::binary);
    if (!cfs) return;
    std::vector<char> buf(static_cast<size_t>(kCheckpointChunkBytes));
    const uint64_t head_n = std::min<uint64_t>(fsz, kCheckpointChunkBytes);
    if (head_n > 0) {
        cfs.read(buf.data(), static_cast<std::streamsize>(head_n));
        fnvFeedBytes(h, buf.data(), cfs.gcount());
    }
    if (fsz > kCheckpointChunkBytes) {
        cfs.clear();
        cfs.seekg(static_cast<std::streamoff>(fsz - kCheckpointChunkBytes), std::ios::beg);
        cfs.read(buf.data(), static_cast<std::streamsize>(kCheckpointChunkBytes));
        fnvFeedBytes(h, buf.data(), cfs.gcount());
    }
}

std::filesystem::path resolveActiveSkeleton(const std::filesystem::path& root) {
    const std::string raw = trimEnv("AVATAR_ONE_SKELETON");
    const std::string mode = toLowerAscii(raw);
    if (mode.empty() || mode == "rig" || mode == "human-rig" || mode == "human-ragdoll-avatar") {
        return root / "templates/species/human-rig.json";
    }
    if (mode == "ragdoll" || mode == "human-ragdoll") {
        return root / "templates/species/human-ragdoll.json";
    }
    return expandUserPath(raw);
}

std::filesystem::path resolveActiveBodyRig(const std::filesystem::path& root) {
    const std::string body_mode = toLowerAscii(trimEnv("AVATAR_ONE_BODY"));
    const bool use_final = !(body_mode == "base" || body_mode == "old" || body_mode == "0" || body_mode == "off");

    std::vector<std::filesystem::path> cands;
    if (use_final) {
        const std::string env_br = trimEnv("AVATAR_ONE_BODY_RIG");
        if (!env_br.empty()) cands.push_back(expandUserPath(env_br));
        cands.push_back(root / "data/derived/avatar/_base/default_body_rig.npz");
    }
    const std::string env_base = trimEnv("AVATAR_ONE_BASE_RIG");
    if (!env_base.empty()) cands.push_back(expandUserPath(env_base));
    cands.push_back(root / "data/derived/avatar/_base/base_rig.npz");
    cands.push_back(root / "data/models/base_rig.npz");

    std::error_code ec;
    for (const auto& p : cands) {
        if (std::filesystem::is_regular_file(p, ec)) return p;
    }
    return {};
}

}  // namespace

std::string computePipelineFingerprint(const std::string& repo_root) {
    static constexpr const char* kFiles[10] = {
        "python/src/avatar_one/sdk/nn/infer.py",
        "python/src/avatar_one/sdk/nn/model.py",
        "python/src/avatar_one/sdk/nn/model_sttr.py",
        "python/src/avatar_one/sdk/nn/refine_stages/segment.py",
        "python/src/avatar_one/sdk/nn/refine_stages/silhouette.py",
        "python/src/avatar_one/sdk/nn/refine_stages/head_eye_seating.py",
        "python/src/avatar_one/sdk/perception/masks.py",
        "python/src/avatar_one/sdk/physics/contour_slices.py",
        "python/src/avatar_one/sdk/runtime/preview_stages/exporter.py",
        "python/src/avatar_one/sdk/runtime/preview_stages/render_2d3d.py",
    };

    const std::filesystem::path root =
        repo_root.empty() ? std::filesystem::current_path() : std::filesystem::path(repo_root);

    uint64_t h = kFnvOffsetBasis;
    for (const char* rel : kFiles) {
        fnvFeedFullFile(h, root / rel);
        fnvFeedSep(h);
    }

    fnvFeedFullFile(h, resolveActiveSkeleton(root));
    fnvFeedSep(h);

    const auto rig_fp = resolveActiveBodyRig(root);
    if (!rig_fp.empty()) {
        fnvFeedChunkedBinary(h, rig_fp, rig_fp.filename().string() + ":");
    }
    fnvFeedSep(h);

    std::filesystem::path ckpt;
    const std::string raw_ckpt = trimEnv("AVATAR_ONE_FITNET_CKPT");
    if (!raw_ckpt.empty()) {
        const auto cand = expandUserPath(raw_ckpt);
        std::error_code ec;
        if (std::filesystem::is_regular_file(cand, ec)) {
            ckpt = cand;
        }
    }
    if (ckpt.empty()) {
        ckpt = root / "data/derived/editor/fitnet_teacher.pt";
    }
    fnvFeedChunkedBinary(h, ckpt);
    fnvFeedSep(h);

    const std::string nu = toLowerAscii(trimEnv("AVATAR_ONE_NONUNIFORM_SHAPE"));
    if (nu == "1" || nu == "true" || nu == "yes" || nu == "on") {
        static constexpr char kNuFlag[] = "nonuniform=1";
        fnvFeedBytes(h, kNuFlag, static_cast<std::streamsize>(sizeof(kNuFlag) - 1));
    }

    char out[24];
    std::snprintf(out, sizeof(out), "%016llx", static_cast<unsigned long long>(h));
    return std::string(out);
}

}  // namespace avatar_one::ui
