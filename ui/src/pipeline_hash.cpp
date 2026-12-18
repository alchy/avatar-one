// @component avatar-one-ui-core
// @purpose   Canonical 64-bit FNV-1a pipeline fingerprint matching Python compute_pipeline_fingerprint().
// @depends   core
#include "avatar_one/pipeline_hash.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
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

}  // namespace

std::string computePipelineFingerprint(const std::string& repo_root) {
    static constexpr const char* kFiles[5] = {
        "python/src/avatar_one/sdk/nn/refine.py",
        "python/src/avatar_one/sdk/nn/infer.py",
        "python/src/avatar_one/sdk/nn/masks.py",
        "python/src/avatar_one/sdk/fit/contour_slices.py",
        "python/src/avatar_one/sdk/runtime/preview.py",
    };

    const std::filesystem::path root =
        repo_root.empty() ? std::filesystem::current_path() : std::filesystem::path(repo_root);

    uint64_t h = kFnvOffsetBasis;
    for (const char* rel : kFiles) {
        std::ifstream ifs(root / rel, std::ios::binary);
        if (ifs) {
            char buf[8192];
            while (ifs.read(buf, sizeof(buf)) || ifs.gcount() > 0) {
                fnvFeedBytes(h, buf, ifs.gcount());
            }
        }
        h ^= 0xFFULL;
        h *= kFnvPrime;
    }

    std::error_code ec;
    const auto ckpt = root / "data/derived/editor/fitnet_teacher.pt";
    if (std::filesystem::is_regular_file(ckpt, ec)) {
        const uint64_t fsz = static_cast<uint64_t>(std::filesystem::file_size(ckpt, ec));
        if (!ec) {
            const std::string sz = std::to_string(fsz);
            fnvFeedBytes(h, sz.data(), static_cast<std::streamsize>(sz.size()));

            std::ifstream cfs(ckpt, std::ios::binary);
            if (cfs) {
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
        }
    }

    char out[24];
    std::snprintf(out, sizeof(out), "%016llx", static_cast<unsigned long long>(h));
    return std::string(out);
}

}  // namespace avatar_one::ui
