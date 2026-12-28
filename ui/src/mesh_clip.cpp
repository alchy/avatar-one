// @component avatar-one-ui-core
// @purpose   Binary ITHM v1 reader for preview_mesh.bin + preview_mesh.json (real-time 3D UV avatar).
// @depends   io, core
#include "avatar_one/mesh_clip.h"
#include "avatar_one/contracts.h"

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
    head_mesh_bin_.clear();
    head_expr_bin_.clear();
    eyes_mesh_bin_.clear();
    cornea_mesh_bin_.clear();
    hair_mesh_bin_.clear();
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

    // Optional metadata JSON (texture_path / texture_file, bump_texture_path, auxiliary layers, fps)
    std::string tex_path;
    std::string bump_path;
    std::string head_bin;
    std::string head_expr;
    std::string eyes_bin;
    std::string cornea_bin;
    std::string hair_bin;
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
        bool invalid_format = false;
        try {
            const auto j = nlohmann::json::parse(oss.str());
            if (j.is_object()) {
                if (j.contains("format") &&
                    (!j["format"].is_string() || j["format"].get<std::string>() != contracts::kMeshFormat)) {
                    invalid_format = true;
                }
                if (!invalid_format) {
                    if (j.contains("texture_path") && j["texture_path"].is_string()) {
                        tex_path = j["texture_path"].get<std::string>();
                    } else if (j.contains("texture_file") && j["texture_file"].is_string()) {
                        tex_path = j["texture_file"].get<std::string>();
                    }
                    if (j.contains("bump_texture_path") && j["bump_texture_path"].is_string()) {
                        bump_path = j["bump_texture_path"].get<std::string>();
                    }
                    if (j.contains("head_mesh_bin") && j["head_mesh_bin"].is_string()) {
                        head_bin = j["head_mesh_bin"].get<std::string>();
                    }
                    if (j.contains("head_expr_bin") && j["head_expr_bin"].is_string()) {
                        head_expr = j["head_expr_bin"].get<std::string>();
                    }
                    if (j.contains("eyes_mesh_bin") && j["eyes_mesh_bin"].is_string()) {
                        eyes_bin = j["eyes_mesh_bin"].get<std::string>();
                    }
                    if (j.contains("cornea_mesh_bin") && j["cornea_mesh_bin"].is_string()) {
                        cornea_bin = j["cornea_mesh_bin"].get<std::string>();
                    }
                    if (j.contains("hair_mesh_bin") && j["hair_mesh_bin"].is_string()) {
                        hair_bin = j["hair_mesh_bin"].get<std::string>();
                    }
                    if (j.contains("fps") && j["fps"].is_number()) {
                        parsed_fps = std::max(1.0f, static_cast<float>(j["fps"].get<double>()));
                    }
                }
            }
        } catch (...) {
        }
        if (invalid_format) {
            return false;
        }
    }

    n_frames_ = T;
    n_verts_ = Nv;
    n_tris_ = Nt;
    fps_ = parsed_fps;
    texture_path_ = std::move(tex_path);
    bump_texture_path_ = std::move(bump_path);
    head_mesh_bin_ = std::move(head_bin);
    head_expr_bin_ = std::move(head_expr);
    eyes_mesh_bin_ = std::move(eyes_bin);
    cornea_mesh_bin_ = std::move(cornea_bin);
    hair_mesh_bin_ = std::move(hair_bin);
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

void MeshClip::frameCenterXZ(int frame_idx, float& cx, float& cz) const {
    if (empty()) {
        cx = 0.0f;
        cz = 0.0f;
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(std::clamp(frame_idx, 0, static_cast<int>(n_frames_) - 1));
    cx = frame_center_xz_[static_cast<size_t>(idx) * 2 + 0];
    cz = frame_center_xz_[static_cast<size_t>(idx) * 2 + 1];
}

void MeshClip::copyFramePositions(int frame_idx, bool treadmill_center, std::vector<float>& out_xyz) const {
    float cx = 0.0f, cz = 0.0f;
    if (treadmill_center) {
        frameCenterXZ(frame_idx, cx, cz);
    }
    copyFramePositionsWithOffset(frame_idx, cx, cz, out_xyz);
}

void MeshClip::copyFramePositionsWithOffset(int frame_idx, float offset_x, float offset_z, std::vector<float>& out_xyz) const {
    if (empty()) {
        out_xyz.clear();
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(std::clamp(frame_idx, 0, static_cast<int>(n_frames_) - 1));
    const size_t count = static_cast<size_t>(n_verts_) * 3;
    out_xyz.resize(count);
    const float* src = positions_.data() + static_cast<size_t>(idx) * count;
    if (offset_x == 0.0f && offset_z == 0.0f) {
        std::memcpy(out_xyz.data(), src, count * sizeof(float));
        return;
    }
    for (uint32_t v = 0; v < n_verts_; ++v) {
        const size_t k = static_cast<size_t>(v) * 3;
        out_xyz[k + 0] = src[k + 0] - offset_x;
        out_xyz[k + 1] = src[k + 1];
        out_xyz[k + 2] = src[k + 2] - offset_z;
    }
}

void HeadExprBlendshapes::clear() {
    n_shapes_ = 0;
    n_verts_ = 0;
    n_frames_ = 0;
    rot_seq_.clear();
    deltas_.clear();
}

bool HeadExprBlendshapes::load(const std::string& bin_path) {
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) return false;
    char magic[4] = {};
    uint32_t hdr[4] = {};  // version, n_shapes, n_verts, n_frames
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || std::memcmp(magic, "ITHB", 4) != 0 || hdr[0] != 1) return false;
    const uint32_t S = hdr[1];
    const uint32_t Nv = hdr[2];
    const uint32_t T = hdr[3];
    if (S == 0 || S > 32 || Nv == 0 || Nv > 200000 || T == 0 || T > 20000) return false;

    std::vector<float> R(static_cast<size_t>(T) * 9);
    std::vector<float> D(static_cast<size_t>(S) * static_cast<size_t>(Nv) * 3);
    ifs.read(reinterpret_cast<char*>(R.data()), static_cast<std::streamsize>(R.size() * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(D.data()), static_cast<std::streamsize>(D.size() * sizeof(float)));
    if (!ifs) return false;

    n_shapes_ = S;
    n_verts_ = Nv;
    n_frames_ = T;
    rot_seq_ = std::move(R);
    deltas_ = std::move(D);
    return true;
}

void HeadExprBlendshapes::apply(int frame_idx, float w_jaw, float w_smile, float w_brow, float w_blink,
                                std::vector<float>& in_out_xyz) const {
    if (empty() || in_out_xyz.size() != static_cast<size_t>(n_verts_) * 3) return;
    if (std::abs(w_jaw) < 1e-4f && std::abs(w_smile) < 1e-4f &&
        std::abs(w_brow) < 1e-4f && std::abs(w_blink) < 1e-4f) {
        return;
    }
    const uint32_t tidx = static_cast<uint32_t>(std::clamp(frame_idx, 0, static_cast<int>(n_frames_) - 1));
    const float* R = rot_seq_.data() + static_cast<size_t>(tidx) * 9;
    const float w[4] = {w_jaw, w_smile, w_brow, w_blink};
    const size_t stride = static_cast<size_t>(n_verts_) * 3;
    const uint32_t use_s = std::min<uint32_t>(n_shapes_, 4);
    for (uint32_t v = 0; v < n_verts_; ++v) {
        const size_t k = static_cast<size_t>(v) * 3;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        for (uint32_t s = 0; s < use_s; ++s) {
            if (std::abs(w[s]) > 1e-4f) {
                const float* d = deltas_.data() + static_cast<size_t>(s) * stride + k;
                dx += w[s] * d[0];
                dy += w[s] * d[1];
                dz += w[s] * d[2];
            }
        }
        in_out_xyz[k + 0] += R[0] * dx + R[1] * dy + R[2] * dz;
        in_out_xyz[k + 1] += R[3] * dx + R[4] * dy + R[5] * dz;
        in_out_xyz[k + 2] += R[6] * dx + R[7] * dy + R[8] * dz;
    }
}

namespace {

std::string resolveBundlePath(const std::string& repo_root, const std::string& p) {
    if (p.empty()) return {};
    if (std::filesystem::path(p).is_absolute() || repo_root.empty()) return p;
    return (std::filesystem::path(repo_root) / p).string();
}

bool decodeRgbaFile(const std::string& path, bool force_opaque, ithaca::io::Image& out) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(path, ec)) return false;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0) return false;
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) return false;
    auto dec = ithaca::io::decodeImage(bytes.data(), bytes.size(), ithaca::io::PixelFormat::Rgba8);
    if (!dec.ok()) return false;
    out = std::move(dec.value());
    if (force_opaque) {
        for (size_t i = 3; i < out.pixels.size(); i += 4) {
            out.pixels[i] = 255;
        }
    }
    return true;
}

}  // namespace

bool loadSceneMeshBundle(
    const std::string& repo_root,
    const std::string& mesh_bin_path,
    const std::string& mesh_json_path,
    SceneMeshBundle& out) {
    out = SceneMeshBundle{};
    std::error_code ec;
    if (mesh_bin_path.empty() || !std::filesystem::exists(mesh_bin_path, ec)) return false;
    if (!out.body_clip.load(mesh_bin_path, mesh_json_path)) return false;

    std::string tex_path = out.body_clip.texturePath();
    if (tex_path.empty()) {
        tex_path = resolveBundlePath(repo_root, "data/derived/editor/body_texture_uv.png");
    } else {
        tex_path = resolveBundlePath(repo_root, tex_path);
    }
    out.body_tex.has_color = decodeRgbaFile(tex_path, /*force_opaque=*/true, out.body_tex.color);

    std::string bump_path = out.body_clip.bumpTexturePath();
    if (bump_path.empty() && !tex_path.empty()) {
        const std::filesystem::path tp(tex_path);
        const auto cand = tp.parent_path() / (tp.stem().string() + "_bump.png");
        if (std::filesystem::exists(cand, ec)) bump_path = cand.string();
    } else {
        bump_path = resolveBundlePath(repo_root, bump_path);
    }
    out.body_tex.has_bump = decodeRgbaFile(bump_path, /*force_opaque=*/false, out.body_tex.bump);

    const std::array<std::string, 4> aux_bins = {
        resolveBundlePath(repo_root, out.body_clip.headMeshBin()),
        resolveBundlePath(repo_root, out.body_clip.eyesMeshBin()),
        resolveBundlePath(repo_root, out.body_clip.corneaMeshBin()),
        resolveBundlePath(repo_root, out.body_clip.hairMeshBin()),
    };
    for (size_t li = 0; li < aux_bins.size(); ++li) {
        if (aux_bins[li].empty() || !std::filesystem::exists(aux_bins[li], ec)) continue;
        if (!out.aux_clips[li].load(aux_bins[li])) continue;
        out.has_aux[li] = true;
        if (li != 2) {
            const std::string atex = resolveBundlePath(repo_root, out.aux_clips[li].texturePath());
            const std::string abump = resolveBundlePath(repo_root, out.aux_clips[li].bumpTexturePath());
            out.aux_tex[li].has_color = decodeRgbaFile(atex, /*force_opaque=*/true, out.aux_tex[li].color);
            out.aux_tex[li].has_bump = decodeRgbaFile(abump, /*force_opaque=*/false, out.aux_tex[li].bump);
        }
    }

    const std::string head_expr_path = resolveBundlePath(repo_root, out.body_clip.headExprBin());
    if (!head_expr_path.empty() && std::filesystem::exists(head_expr_path, ec)) {
        (void)out.head_expr.load(head_expr_path);
    }
    return true;
}

}  // namespace avatar_one::ui
