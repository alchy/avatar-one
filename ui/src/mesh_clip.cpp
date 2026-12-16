// @component avatar-one-ui-core
// @purpose   Binary ITHM v1 reader for preview_mesh.bin + preview_mesh.json (real-time 3D UV avatar).
// @depends   io, core
#include "avatar_one/mesh_clip.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace avatar_one::ui {

void MeshClip::clear() {
    n_frames_ = 0;
    n_verts_ = 0;
    n_tris_ = 0;
    fps_ = 30.0f;
    texture_path_.clear();
    bump_texture_path_.clear();
    triangles_.clear();
    uv_per_corner_.clear();
    positions_.clear();
    frame_center_xz_.clear();
}

bool MeshClip::load(const std::string& bin_path, const std::string& json_path) {
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) return false;

    char magic[4] = {};
    uint32_t hdr[4] = {};  // version, n_frames, n_verts, n_tris
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || std::memcmp(magic, "ITHM", 4) != 0 || hdr[0] != 1) {
        return false;
    }
    const uint32_t T = hdr[1];
    const uint32_t Nv = hdr[2];
    const uint32_t Nt = hdr[3];
    if (T == 0 || Nv == 0 || Nt == 0 || T > 20000 || Nv > 500000 || Nt > 1000000) {
        return false;
    }

    std::vector<uint32_t> F(static_cast<size_t>(Nt) * 3);
    std::vector<float> UV(static_cast<size_t>(Nv) * 2);
    std::vector<float> V(static_cast<size_t>(T) * static_cast<size_t>(Nv) * 3);

    ifs.read(reinterpret_cast<char*>(F.data()), static_cast<std::streamsize>(F.size() * sizeof(uint32_t)));
    ifs.read(reinterpret_cast<char*>(UV.data()), static_cast<std::streamsize>(UV.size() * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(V.data()), static_cast<std::streamsize>(V.size() * sizeof(float)));
    if (!ifs) {
        return false;
    }

    // Build per-corner UV array (Nt * 3 * 2) for ithaca::view3d::MeshView
    std::vector<float> uv_corner(static_cast<size_t>(Nt) * 6, 0.0f);
    for (size_t i = 0; i < F.size(); ++i) {
        const uint32_t vi = F[i];
        if (vi < Nv) {
            uv_corner[i * 2 + 0] = UV[static_cast<size_t>(vi) * 2 + 0];
            uv_corner[i * 2 + 1] = UV[static_cast<size_t>(vi) * 2 + 1];
        }
    }

    // Compute per-frame horizontal centroid (mean x, z) for treadmill recentering
    std::vector<float> centers(static_cast<size_t>(T) * 2, 0.0f);
    const size_t stride = static_cast<size_t>(Nv) * 3;
    for (uint32_t t = 0; t < T; ++t) {
        const float* fp = V.data() + static_cast<size_t>(t) * stride;
        double sx = 0.0, sz = 0.0;
        for (uint32_t v = 0; v < Nv; ++v) {
            sx += fp[static_cast<size_t>(v) * 3 + 0];
            sz += fp[static_cast<size_t>(v) * 3 + 2];
        }
        centers[static_cast<size_t>(t) * 2 + 0] = static_cast<float>(sx / static_cast<double>(Nv));
        centers[static_cast<size_t>(t) * 2 + 1] = static_cast<float>(sz / static_cast<double>(Nv));
    }

    // Optional metadata JSON (texture_path / texture_file, bump_texture_path, fps)
    std::string tex_path;
    std::string bump_path;
    float parsed_fps = 30.0f;
    std::string meta_path = json_path;
    if (meta_path.empty()) {
        std::filesystem::path p(bin_path);
        p.replace_extension(".json");
        meta_path = p.string();
    }
    if (std::ifstream mfs(meta_path); mfs) {
        std::ostringstream oss;
        oss << mfs.rdbuf();
        try {
            const auto j = nlohmann::json::parse(oss.str());
            if (j.is_object()) {
                if (j.contains("texture_path") && j["texture_path"].is_string()) {
                    tex_path = j["texture_path"].get<std::string>();
                } else if (j.contains("texture_file") && j["texture_file"].is_string()) {
                    tex_path = j["texture_file"].get<std::string>();
                }
                if (j.contains("bump_texture_path") && j["bump_texture_path"].is_string()) {
                    bump_path = j["bump_texture_path"].get<std::string>();
                }
                if (j.contains("fps") && j["fps"].is_number()) {
                    parsed_fps = std::max(1.0f, static_cast<float>(j["fps"].get<double>()));
                }
            }
        } catch (...) {
        }
    }

    n_frames_ = T;
    n_verts_ = Nv;
    n_tris_ = Nt;
    fps_ = parsed_fps;
    texture_path_ = std::move(tex_path);
    bump_texture_path_ = std::move(bump_path);
    triangles_ = std::move(F);
    uv_per_corner_ = std::move(uv_corner);
    positions_ = std::move(V);
    frame_center_xz_ = std::move(centers);
    return true;
}

const float* MeshClip::framePositions(int frame_idx) const {
    if (empty()) return nullptr;
    const uint32_t idx = static_cast<uint32_t>(std::clamp(frame_idx, 0, static_cast<int>(n_frames_) - 1));
    return positions_.data() + static_cast<size_t>(idx) * static_cast<size_t>(n_verts_) * 3;
}

void MeshClip::copyFramePositions(int frame_idx, bool treadmill_center, std::vector<float>& out_xyz) const {
    if (empty()) {
        out_xyz.clear();
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(std::clamp(frame_idx, 0, static_cast<int>(n_frames_) - 1));
    const size_t count = static_cast<size_t>(n_verts_) * 3;
    out_xyz.resize(count);
    const float* src = positions_.data() + static_cast<size_t>(idx) * count;
    if (!treadmill_center) {
        std::memcpy(out_xyz.data(), src, count * sizeof(float));
        return;
    }
    const float cx = frame_center_xz_[static_cast<size_t>(idx) * 2 + 0];
    const float cz = frame_center_xz_[static_cast<size_t>(idx) * 2 + 1];
    for (uint32_t v = 0; v < n_verts_; ++v) {
        const size_t k = static_cast<size_t>(v) * 3;
        out_xyz[k + 0] = src[k + 0] - cx;
        out_xyz[k + 1] = src[k + 1];
        out_xyz[k + 2] = src[k + 2] - cz;
    }
}

}  // namespace avatar_one::ui
