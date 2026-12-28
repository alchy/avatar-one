// @component avatar-one-ui-core
// @purpose   Binary ITHM v1 animated 3D UV mesh loader (preview_mesh.bin + preview_mesh.json) for real-time OpenGL viewport.
// @depends   io, core
#pragma once

#include <ithaca/io/image.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace avatar_one::ui {

class MeshClip {
public:
    bool load(const std::string& bin_path, const std::string& json_path = {});
    void clear();

    bool empty() const { return n_frames_ == 0 || n_verts_ == 0 || n_tris_ == 0; }
    uint32_t frameCount() const { return n_frames_; }
    uint32_t vertexCount() const { return n_verts_; }
    uint32_t triangleCount() const { return n_tris_; }

    const std::vector<uint32_t>& triangles() const { return triangles_; }
    const std::vector<float>& uvPerCorner() const { return uv_per_corner_; }
    const std::string& texturePath() const { return texture_path_; }
    const std::string& bumpTexturePath() const { return bump_texture_path_; }
    const std::string& headMeshBin() const { return head_mesh_bin_; }
    const std::string& headExprBin() const { return head_expr_bin_; }
    const std::string& eyesMeshBin() const { return eyes_mesh_bin_; }
    const std::string& corneaMeshBin() const { return cornea_mesh_bin_; }
    const std::string& hairMeshBin() const { return hair_mesh_bin_; }
    float fps() const { return fps_; }

    // Pointer to Nv * 3 floats for frame `frame_idx` (clamped).
    const float* framePositions(int frame_idx) const;

    // Horizontal centroid (cx, cz) of frame `frame_idx` for shared treadmill centering across layers.
    void frameCenterXZ(int frame_idx, float& cx, float& cz) const;

    // Copy frame `frame_idx` positions into `out_xyz`, optionally recentered horizontally on frame mean (treadmill mode).
    void copyFramePositions(int frame_idx, bool treadmill_center, std::vector<float>& out_xyz) const;
    void copyFramePositionsWithOffset(int frame_idx, float offset_x, float offset_z, std::vector<float>& out_xyz) const;

private:
    uint32_t n_frames_ = 0;
    uint32_t n_verts_ = 0;
    uint32_t n_tris_ = 0;
    float fps_ = 30.0f;
    std::string texture_path_;
    std::string bump_texture_path_;
    std::string head_mesh_bin_;
    std::string head_expr_bin_;
    std::string eyes_mesh_bin_;
    std::string cornea_mesh_bin_;
    std::string hair_mesh_bin_;

    std::vector<uint32_t> triangles_;      // Nt * 3
    std::vector<float> uv_per_corner_;     // Nt * 3 * 2 (u, v with BottomLeft origin)
    std::vector<float> positions_;         // T * Nv * 3
    std::vector<float> frame_center_xz_;   // T * 2 (mean x, z per frame for smooth treadmill centering)
};

// Binary ITHB v1 facial expression blendshapes (jaw, smile, brow, blink) applied at 60fps in OpenGL.
class HeadExprBlendshapes {
public:
    bool load(const std::string& bin_path);
    void clear();
    bool empty() const { return n_shapes_ == 0 || n_verts_ == 0 || n_frames_ == 0; }
    uint32_t vertexCount() const { return n_verts_; }

    void apply(int frame_idx, float w_jaw, float w_smile, float w_brow, float w_blink,
               std::vector<float>& in_out_xyz) const;

private:
    uint32_t n_shapes_ = 0;
    uint32_t n_verts_ = 0;
    uint32_t n_frames_ = 0;
    std::vector<float> rot_seq_;  // n_frames * 9 (row-major 3x3)
    std::vector<float> deltas_;   // n_shapes * n_verts * 3
};

struct DecodedTexturePair {
    ithaca::io::Image color;
    bool has_color = false;
    ithaca::io::Image bump;
    bool has_bump = false;
};

struct SceneMeshBundle {
    MeshClip body_clip;
    DecodedTexturePair body_tex;
    std::array<MeshClip, 4> aux_clips{};
    std::array<bool, 4> has_aux{};
    std::array<DecodedTexturePair, 4> aux_tex{};
    HeadExprBlendshapes head_expr;
};

// Pure CPU/disk loader for body + auxiliary 3D meshes + 4K RGBA textures (safe on worker threads).
bool loadSceneMeshBundle(
    const std::string& repo_root,
    const std::string& mesh_bin_path,
    const std::string& mesh_json_path,
    SceneMeshBundle& out);

}  // namespace avatar_one::ui
