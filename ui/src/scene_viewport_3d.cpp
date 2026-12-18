// @component avatar-one-ui-viewport3d
// @purpose   Hardware-accelerated interactive 3D UV avatar viewport (body + aux head/eyes/cornea/hair + splines/footprints).
// @depends   avatar-one-ui-core, gui, view, view3d
#include "avatar_one/scene_viewport_3d.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <utility>

namespace avatar_one::ui {

namespace {

std::string resolveOutPath(const std::string& repo_root, const std::string& rel) {
    if (repo_root.empty()) return rel;
    return (std::filesystem::path(repo_root) / rel).string();
}

std::string resolveMaybeRelative(const std::string& repo_root, const std::string& p) {
    if (p.empty()) return {};
    if (std::filesystem::path(p).is_absolute()) return p;
    return resolveOutPath(repo_root, p);
}

ithaca::view::ImageId loadOpaqueTexture(ithaca::gui::AppServices& services, const std::string& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) return {};
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (ifs) {
        const auto sz = ifs.tellg();
        if (sz > 0) {
            std::vector<uint8_t> bytes(static_cast<size_t>(sz));
            ifs.seekg(0);
            if (ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
                auto dec = ithaca::io::decodeImage(bytes.data(), bytes.size(), ithaca::io::PixelFormat::Rgba8);
                if (dec.ok()) {
                    ithaca::io::Image img = std::move(dec.value());
                    for (size_t i = 3; i < img.pixels.size(); i += 4) {
                        img.pixels[i] = 255;
                    }
                    auto res = services.images().create(img);
                    if (res.ok()) return res.value();
                }
            }
        }
    }
    auto res = services.images().load(path);
    return res.ok() ? res.value() : ithaca::view::ImageId{};
}

}  // namespace

void SceneViewport3D::init(ithaca::gui::AppServices& services) {
    services_ = &services;
    viewport_3d_ = std::make_unique<ithaca::view3d::Viewport>(services);
    viewport_3d_->setBackground({0.10f, 0.12f, 0.16f, 1.0f});
    camera_3d_.target = {0.0f, 0.92f, 0.0f};
    camera_3d_.distance = 3.50f;
    camera_3d_.fov_y_deg = 36.0f;
    camera_3d_.yaw = 0.0f;
    camera_3d_.pitch = 0.0f;
}

void SceneViewport3D::shutdown(ithaca::gui::AppServices& services) {
    viewport_3d_.reset();
    releaseTextures(services);
    body_mesh_layer_ = 0;
    mesh_clip_.clear();
    head_expr_.clear();
    services_ = nullptr;
}

void SceneViewport3D::releaseTextures(ithaca::gui::AppServices& services) {
    if (body_uv_tex_id_.valid()) {
        services.images().release(body_uv_tex_id_);
        body_uv_tex_id_ = {};
    }
    if (body_bump_tex_id_.valid()) {
        services.images().release(body_bump_tex_id_);
        body_bump_tex_id_ = {};
    }
    for (auto& aux : aux_layers_) {
        if (viewport_3d_ && aux.layer_id != 0) {
            viewport_3d_->removeMesh(aux.layer_id);
            aux.layer_id = 0;
        }
        if (aux.tex_id.valid()) {
            services.images().release(aux.tex_id);
            aux.tex_id = {};
        }
        if (aux.bump_id.valid()) {
            services.images().release(aux.bump_id);
            aux.bump_id = {};
        }
        aux.clip.clear();
    }
}

void SceneViewport3D::clearMesh() {
    mesh_clip_.clear();
    if (viewport_3d_ && body_mesh_layer_ != 0) {
        viewport_3d_->removeMesh(body_mesh_layer_);
        body_mesh_layer_ = 0;
    }
    if (services_ != nullptr) {
        releaseTextures(*services_);
    } else {
        for (auto& aux : aux_layers_) {
            if (viewport_3d_ && aux.layer_id != 0) {
                viewport_3d_->removeMesh(aux.layer_id);
                aux.layer_id = 0;
            }
            aux.clip.clear();
        }
    }
    head_expr_.clear();
    last_uploaded_mesh_frame_ = -1;
    style_dirty_ = true;
}

void SceneViewport3D::syncCameraSliders(float yaw_deg, float pitch_deg) {
    last_slider_cam_yaw_ = yaw_deg;
    last_slider_cam_pitch_ = pitch_deg;
}

void SceneViewport3D::applyCameraPreset(int preset, FaceGestureState& controls) {
    (void)controls;
    camera_preset_ = ((preset % 3) + 3) % 3;
    if (camera_preset_ == 0) {
        camera_3d_.target = {0.0f, 0.92f, 0.0f};
        camera_3d_.distance = 3.45f;
        camera_3d_.fov_y_deg = 36.0f;
    } else if (camera_preset_ == 1) {
        camera_3d_.target = {0.0f, 1.28f, 0.0f};
        camera_3d_.distance = 1.85f;
        camera_3d_.fov_y_deg = 34.0f;
    } else {
        camera_3d_.target = {0.0f, 1.56f, 0.0f};
        camera_3d_.distance = 0.95f;
        camera_3d_.fov_y_deg = 32.0f;
    }
}

bool SceneViewport3D::reloadFromDisk(
    ithaca::gui::AppServices& services,
    const std::string& repo_root,
    const std::string& mesh_bin_path,
    const std::string& mesh_json_path,
    int frame_index,
    bool treadmill_mode,
    ViewMode view_mode) {
    if (!viewport_3d_) return false;
    std::error_code ec;
    if (!std::filesystem::exists(mesh_bin_path, ec)) return false;

    MeshClip loaded;
    if (!loaded.load(mesh_bin_path, mesh_json_path)) return false;
    mesh_clip_ = std::move(loaded);

    if (body_mesh_layer_ != 0) {
        viewport_3d_->removeMesh(body_mesh_layer_);
        body_mesh_layer_ = 0;
    }
    releaseTextures(services);

    std::string tex_path = mesh_clip_.texturePath();
    if (tex_path.empty()) {
        tex_path = resolveOutPath(repo_root, "data/derived/editor/body_texture_uv.png");
    } else if (!std::filesystem::path(tex_path).is_absolute()) {
        tex_path = resolveOutPath(repo_root, tex_path);
    }
    // Force fully opaque alpha (255) on all texels so the shader never discards surface pixels
    body_uv_tex_id_ = loadOpaqueTexture(services, tex_path);

    std::string bump_path = mesh_clip_.bumpTexturePath();
    if (bump_path.empty() && !tex_path.empty()) {
        std::filesystem::path tp(tex_path);
        const auto cand = tp.parent_path() / (tp.stem().string() + "_bump.png");
        if (std::filesystem::exists(cand, ec)) {
            bump_path = cand.string();
        }
    } else if (!bump_path.empty() && !std::filesystem::path(bump_path).is_absolute()) {
        bump_path = resolveOutPath(repo_root, bump_path);
    }
    if (!bump_path.empty() && std::filesystem::exists(bump_path, ec)) {
        auto bres = services.images().load(bump_path);
        if (bres.ok()) {
            body_bump_tex_id_ = bres.value();
        }
    }

    mesh_clip_.copyFramePositions(frame_index, treadmill_mode, mesh_frame_buf_);
    ithaca::view3d::MeshView mv;
    mv.positions = mesh_frame_buf_.data();
    mv.vertex_count = mesh_clip_.vertexCount();
    mv.triangles = mesh_clip_.triangles().data();
    mv.triangle_count = mesh_clip_.triangleCount();
    mv.uv_per_corner = mesh_clip_.uvPerCorner().data();
    mv.uv_origin = ithaca::render::UvOrigin::BottomLeft;

    ithaca::view3d::MeshStyle st;
    st.shading = body_uv_tex_id_.valid() ? ithaca::view3d::Shading::TexturedLit : ithaca::view3d::Shading::Lit;
    st.color = body_uv_tex_id_.valid() ? ithaca::view::Rgba{1.0f, 1.0f, 1.0f, 1.0f} : ithaca::view::Rgba{0.78f, 0.72f, 0.66f, 1.0f};
    st.texture = body_uv_tex_id_;
    st.bump_texture = body_bump_tex_id_;
    st.bump_strength = body_bump_tex_id_.valid() ? 0.22f : 0.0f;
    st.specular = 0.11f;
    st.shininess = 40.0f;

    auto added = viewport_3d_->addMesh(mv, st);
    if (added.ok()) {
        body_mesh_layer_ = added.value();
        body_base_style_ = st;
        last_uploaded_mesh_frame_ = frame_index;
        last_uploaded_mesh_treadmill_ = treadmill_mode;
    }

    // Load synchronized photorealistic auxiliary 3D layers: 0=detail head, 1=eyeballs, 2=wet cornea, 3=3D hair
    float body_cx = 0.0f, body_cz = 0.0f;
    if (treadmill_mode) {
        mesh_clip_.frameCenterXZ(frame_index, body_cx, body_cz);
    }

    const std::array<std::string, 4> aux_bins = {
        resolveMaybeRelative(repo_root, mesh_clip_.headMeshBin()),
        resolveMaybeRelative(repo_root, mesh_clip_.eyesMeshBin()),
        resolveMaybeRelative(repo_root, mesh_clip_.corneaMeshBin()),
        resolveMaybeRelative(repo_root, mesh_clip_.hairMeshBin()),
    };
    for (size_t li = 0; li < aux_layers_.size(); ++li) {
        if (aux_bins[li].empty() || !std::filesystem::exists(aux_bins[li], ec)) continue;
        auto& aux = aux_layers_[li];
        if (!aux.clip.load(aux_bins[li])) continue;
        aux.clip.copyFramePositionsWithOffset(frame_index, body_cx, body_cz, aux.frame_buf);

        ithaca::view3d::MeshView amv;
        amv.positions = aux.frame_buf.data();
        amv.vertex_count = aux.clip.vertexCount();
        amv.triangles = aux.clip.triangles().data();
        amv.triangle_count = aux.clip.triangleCount();
        amv.uv_per_corner = aux.clip.uvPerCorner().data();
        amv.uv_origin = ithaca::render::UvOrigin::BottomLeft;

        ithaca::view3d::MeshStyle ast;
        if (li == 2) {
            // Wet transparent cornea shell: Fresnel + sharp Purkinje specular catchlights
            ast.shading = ithaca::view3d::Shading::Cornea;
            ast.alpha_blend = true;
            ast.color = {1.0f, 1.0f, 1.0f, 1.0f};
            ast.specular = 0.95f;
            ast.shininess = 180.0f;
        } else {
            const std::string aux_tex_path = resolveMaybeRelative(repo_root, aux.clip.texturePath());
            const std::string aux_bump_path = resolveMaybeRelative(repo_root, aux.clip.bumpTexturePath());
            aux.tex_id = loadOpaqueTexture(services, aux_tex_path);
            if (!aux_bump_path.empty() && std::filesystem::exists(aux_bump_path, ec)) {
                auto bres = services.images().load(aux_bump_path);
                if (bres.ok()) aux.bump_id = bres.value();
            }
            ast.shading = aux.tex_id.valid() ? ithaca::view3d::Shading::TexturedLit : ithaca::view3d::Shading::Lit;
            ast.color = {1.0f, 1.0f, 1.0f, 1.0f};
            ast.texture = aux.tex_id;
            ast.bump_texture = aux.bump_id;
            if (li == 0) {
                ast.bump_strength = aux.bump_id.valid() ? 0.20f : 0.0f;
                ast.specular = 0.11f;
                ast.shininess = 40.0f;
            } else if (li == 1) {
                ast.bump_strength = aux.bump_id.valid() ? 0.34f : 0.0f;
                ast.specular = 0.14f;
                ast.shininess = 64.0f;
            } else {
                ast.bump_strength = aux.bump_id.valid() ? 0.28f : 0.0f;
                ast.specular = 0.18f;
                ast.shininess = 52.0f;
            }
        }
        auto ares = viewport_3d_->addMesh(amv, ast);
        if (ares.ok()) {
            aux.layer_id = ares.value();
            aux_base_styles_[li] = ast;
        }
    }

    head_expr_.clear();
    const std::string head_expr_path = resolveMaybeRelative(repo_root, mesh_clip_.headExprBin());
    if (!head_expr_path.empty() && std::filesystem::exists(head_expr_path, ec)) {
        (void)head_expr_.load(head_expr_path);
        last_expr_jaw_ = -1.0f;  // force immediate expression upload on next draw
    }
    style_dirty_ = true;
    applySceneModeStyles(view_mode);
    return true;
}

void SceneViewport3D::applySceneModeStyles(ViewMode view_mode) {
    if (!viewport_3d_ || body_mesh_layer_ == 0) return;

    auto makeWireStyle = [](ithaca::view::Rgba wc, float ww) {
        ithaca::view3d::MeshStyle st;
        st.shading = ithaca::view3d::Shading::Unlit;
        st.color = {0.10f, 0.14f, 0.20f, 1.0f};
        st.surface = false;
        st.wireframe = true;
        st.wire_color = wc;
        st.wire_width_px = ww;
        return st;
    };

    auto makeClayStyle = [](ithaca::view::Rgba col) {
        ithaca::view3d::MeshStyle st;
        st.shading = ithaca::view3d::Shading::Lit;
        st.color = col;
        st.surface = true;
        st.wireframe = false;
        st.specular = 0.08f;
        st.shininess = 28.0f;
        return st;
    };

    if (view_mode == ViewMode::Wireframe) {
        viewport_3d_->setVisible(body_mesh_layer_, true);
        viewport_3d_->setStyle(body_mesh_layer_, makeWireStyle({0.32f, 0.86f, 0.96f, 0.90f}, 1.15f));
        for (size_t li = 0; li < aux_layers_.size(); ++li) {
            if (aux_layers_[li].layer_id == 0) continue;
            if (li == 0) {
                viewport_3d_->setVisible(aux_layers_[li].layer_id, true);
                viewport_3d_->setStyle(aux_layers_[li].layer_id, makeWireStyle({0.42f, 0.92f, 0.98f, 0.80f}, 1.0f));
            } else {
                viewport_3d_->setVisible(aux_layers_[li].layer_id, false);
            }
        }
    } else if (view_mode == ViewMode::Textured) {
        viewport_3d_->setVisible(body_mesh_layer_, true);
        viewport_3d_->setStyle(body_mesh_layer_, body_base_style_);
        for (size_t li = 0; li < aux_layers_.size(); ++li) {
            if (aux_layers_[li].layer_id == 0) continue;
            viewport_3d_->setVisible(aux_layers_[li].layer_id, true);
            viewport_3d_->setStyle(aux_layers_[li].layer_id, aux_base_styles_[li]);
        }
    } else if (view_mode == ViewMode::Contour) {
        // Distinct from Wireframe: smooth warm amber 3D figure (matching rozdil_m2y_obrys.mp4 3D render, NO wireframe!)
        viewport_3d_->setVisible(body_mesh_layer_, true);
        viewport_3d_->setStyle(body_mesh_layer_, makeClayStyle({0.88f, 0.54f, 0.22f, 1.0f}));
        for (size_t li = 0; li < aux_layers_.size(); ++li) {
            if (aux_layers_[li].layer_id == 0) continue;
            if (li == 0) {
                viewport_3d_->setVisible(aux_layers_[li].layer_id, true);
                viewport_3d_->setStyle(aux_layers_[li].layer_id, makeClayStyle({0.90f, 0.56f, 0.24f, 1.0f}));
            } else {
                viewport_3d_->setVisible(aux_layers_[li].layer_id, false);
            }
        }
    } else {  // ViewMode::JustMeshes
        viewport_3d_->setVisible(body_mesh_layer_, true);
        viewport_3d_->setStyle(body_mesh_layer_, makeClayStyle({0.80f, 0.78f, 0.75f, 1.0f}));
        for (size_t li = 0; li < aux_layers_.size(); ++li) {
            if (aux_layers_[li].layer_id == 0) continue;
            if (li == 2) {
                viewport_3d_->setVisible(aux_layers_[li].layer_id, false);  // hide cornea in clay mode
            } else {
                viewport_3d_->setVisible(aux_layers_[li].layer_id, true);
                const ithaca::view::Rgba col = (li == 3) ? ithaca::view::Rgba{0.66f, 0.64f, 0.62f, 1.0f}
                                                         : ithaca::view::Rgba{0.82f, 0.80f, 0.77f, 1.0f};
                viewport_3d_->setStyle(aux_layers_[li].layer_id, makeClayStyle(col));
            }
        }
    }

    applied_style_mode_ = view_mode;
    style_dirty_ = false;
}

void SceneViewport3D::draw(
    ithaca::view::Ui& ui,
    ithaca::view::Box box,
    const PreviewClip& preview_clip,
    const PlaybackState& playback,
    FaceGestureState& controls,
    ViewMode view_mode,
    bool show_capsules,
    double last_time,
    const WorkflowState& snap,
    bool busy,
    const DrawBadgeCallback& draw_badge_cb) {
    (void)show_capsules;
    if (!viewport_3d_ || body_mesh_layer_ == 0 || mesh_clip_.empty()) return;

    if (style_dirty_ || applied_style_mode_ != view_mode) {
        applySceneModeStyles(view_mode);
    }

    // Sync sliders -> camera if sliders were moved
    if (std::abs(controls.cam_yaw_deg - last_slider_cam_yaw_) > 1e-3f ||
        std::abs(controls.cam_pitch_deg - last_slider_cam_pitch_) > 1e-3f) {
        camera_3d_.yaw = controls.cam_yaw_deg * 3.14159265f / 180.0f;
        camera_3d_.pitch = -controls.cam_pitch_deg * 3.14159265f / 180.0f;
        last_slider_cam_yaw_ = controls.cam_yaw_deg;
        last_slider_cam_pitch_ = controls.cam_pitch_deg;
    }

    // Natural procedural auto-blink (~0.16s smooth blink every 3.8s) combined with manual blink
    const double blink_phase = std::fmod(std::max(0.0, last_time), 3.8);
    float auto_blink = 0.0f;
    if (blink_phase < 0.16) {
        auto_blink = static_cast<float>(std::sin((blink_phase / 0.16) * 3.14159265));
    }
    const float eff_blink = std::clamp(std::max(controls.blink, auto_blink), 0.0f, 1.0f);

    const int fidx = std::clamp(playback.frame_index, 0, static_cast<int>(mesh_clip_.frameCount()) - 1);
    const bool frame_changed = (fidx != last_uploaded_mesh_frame_ || controls.treadmill_mode != last_uploaded_mesh_treadmill_);
    const bool expr_changed = !head_expr_.empty() && (
        std::abs(controls.jaw_open - last_expr_jaw_) > 1e-3f ||
        std::abs(controls.smile - last_expr_smile_) > 1e-3f ||
        std::abs(controls.brow_raise - last_expr_brow_) > 1e-3f ||
        std::abs(eff_blink - last_expr_blink_) > 1e-3f
    );

    if (frame_changed || expr_changed) {
        float body_cx = 0.0f, body_cz = 0.0f;
        if (controls.treadmill_mode) {
            mesh_clip_.frameCenterXZ(fidx, body_cx, body_cz);
        }
        if (frame_changed) {
            mesh_clip_.copyFramePositionsWithOffset(fidx, body_cx, body_cz, mesh_frame_buf_);
            (void)viewport_3d_->updatePositions(body_mesh_layer_, mesh_frame_buf_.data(), mesh_clip_.vertexCount());
            for (size_t li = 1; li < aux_layers_.size(); ++li) {
                auto& aux = aux_layers_[li];
                if (aux.layer_id != 0 && !aux.clip.empty()) {
                    aux.clip.copyFramePositionsWithOffset(fidx, body_cx, body_cz, aux.frame_buf);
                    (void)viewport_3d_->updatePositions(aux.layer_id, aux.frame_buf.data(), aux.clip.vertexCount());
                }
            }
            last_uploaded_mesh_frame_ = fidx;
            last_uploaded_mesh_treadmill_ = controls.treadmill_mode;
        }
        // Detail head layer (0) always receives live 60fps C2 facial expression blendshapes!
        auto& head_aux = aux_layers_[0];
        if (head_aux.layer_id != 0 && !head_aux.clip.empty()) {
            head_aux.clip.copyFramePositionsWithOffset(fidx, body_cx, body_cz, head_aux.frame_buf);
            head_expr_.apply(fidx, controls.jaw_open, controls.smile, controls.brow_raise, eff_blink, head_aux.frame_buf);
            (void)viewport_3d_->updatePositions(head_aux.layer_id, head_aux.frame_buf.data(), head_aux.clip.vertexCount());
            last_expr_jaw_ = controls.jaw_open;
            last_expr_smile_ = controls.smile;
            last_expr_brow_ = controls.brow_raise;
            last_expr_blink_ = eff_blink;
        }
    }

    // Build 3D studio floor grid (scrolls smoothly in Treadmill mode)
    const bool show_analytics = (view_mode == ViewMode::Wireframe || view_mode == ViewMode::Contour);
    const float grid_alpha = (view_mode == ViewMode::JustMeshes) ? 0.25f : 0.55f;
    constexpr int kHalf = 4;
    constexpr float kStep = 0.45f;
    const float ext = static_cast<float>(kHalf) * kStep;
    const float ox = controls.treadmill_mode ? std::fmod(playback.treadmill_x, kStep) : 0.0f;
    const float oz = controls.treadmill_mode ? std::fmod(playback.treadmill_z, kStep) : 0.0f;
    std::vector<ithaca::view3d::Vec3> pts;
    std::vector<ithaca::view3d::Polyline3> lines;
    pts.reserve(static_cast<size_t>((2 * kHalf + 1) * 4));
    lines.reserve(static_cast<size_t>((2 * kHalf + 1) * 2));
    uint32_t lid = 1;
    std::vector<size_t> line_offsets;
    std::vector<size_t> line_counts;
    line_offsets.reserve(static_cast<size_t>((2 * kHalf + 1) * 2) + preview_clip.joint_splines.size() + preview_clip.edges.size());
    line_counts.reserve(static_cast<size_t>((2 * kHalf + 1) * 2) + preview_clip.joint_splines.size() + preview_clip.edges.size());
    for (int i = -kHalf; i <= kHalf; ++i) {
        const float ux = static_cast<float>(i) * kStep - ox;
        if (ux >= -ext && ux <= ext) {
            line_offsets.push_back(pts.size());
            line_counts.push_back(2);
            pts.push_back({ux, 0.0f, -ext});
            pts.push_back({ux, 0.0f, ext});
            lines.push_back({lid++, nullptr, 2, {0.26f, 0.34f, 0.44f, grid_alpha}, 1.0f, false, false});
        }
        const float uz = static_cast<float>(i) * kStep - oz;
        if (uz >= -ext && uz <= ext) {
            line_offsets.push_back(pts.size());
            line_counts.push_back(2);
            pts.push_back({-ext, 0.0f, uz});
            pts.push_back({ext, 0.0f, uz});
            lines.push_back({lid++, nullptr, 2, {0.26f, 0.34f, 0.44f, grid_alpha}, 1.0f, false, false});
        }
    }
    // In Wireframe & Contour modes, draw 3D skeleton bone segments over the mesh
    if (show_analytics && !preview_clip.empty() && !preview_clip.edges.empty()) {
        const int p_idx = std::clamp(playback.frame_index, 0, preview_clip.frameCount() - 1);
        const auto& pfr = preview_clip.frames[static_cast<size_t>(p_idx)];
        float shift_x = 0.0f, shift_z = 0.0f;
        if (controls.treadmill_mode) {
            mesh_clip_.frameCenterXZ(fidx, shift_x, shift_z);
        }
        const ithaca::view::Rgba bone_col = (view_mode == ViewMode::Wireframe)
                                                ? ithaca::view::Rgba{0.98f, 0.80f, 0.28f, 0.92f}
                                                : ithaca::view::Rgba{0.28f, 0.96f, 0.62f, 0.85f};
        for (const auto& e : preview_clip.edges) {
            if (e.first < 0 || e.second < 0) continue;
            if (static_cast<size_t>(e.first) >= pfr.joints.size() ||
                static_cast<size_t>(e.second) >= pfr.joints.size()) {
                continue;
            }
            const auto& ja = pfr.joints[static_cast<size_t>(e.first)];
            const auto& jb = pfr.joints[static_cast<size_t>(e.second)];
            line_offsets.push_back(pts.size());
            line_counts.push_back(2);
            pts.push_back({ja[0] - shift_x, ja[1], ja[2] - shift_z});
            pts.push_back({jb[0] - shift_x, jb[1], jb[2] - shift_z});
            lines.push_back({lid++, nullptr, 2, bone_col, 2.2f, false, true});
        }
    }
    // Render smoothed 3D joint spline curves (only in Wireframe & Contour modes):
    // translucent opalescent pearl-white on smooth segments, transitioning to vivid red at sharp velocity changes
    if (show_analytics && !preview_clip.joint_splines.empty()) {
        float shift_x = 0.0f, shift_z = 0.0f;
        if (controls.treadmill_mode) {
            mesh_clip_.frameCenterXZ(fidx, shift_x, shift_z);
        }
        for (size_t si = 0; si < preview_clip.joint_splines.size(); ++si) {
            const auto& sp = preview_clip.joint_splines[si];
            const size_t n_pts = sp.points.size();
            if (n_pts < 2) continue;

            // Base opalescent pearl-white color modulated by silhouette smooth_strength
            const float s_cur = (fidx >= 0 && static_cast<size_t>(fidx) < sp.smooth_strength.size())
                                    ? sp.smooth_strength[static_cast<size_t>(fidx)]
                                    : sp.mean_smooth;
            const float sc = std::clamp(s_cur, 0.0f, 1.0f);
            const float base_r = 0.98f - 0.10f * sc;
            const float base_g = 0.94f + 0.04f * sc;
            const float base_b = 0.96f + 0.04f * sc;
            const float base_a = 0.22f + 0.18f * sc;
            const float base_w = 1.3f + 0.6f * sc;

            const bool has_vc = (sp.vel_change.size() == n_pts);
            if (!has_vc) {
                line_offsets.push_back(pts.size());
                line_counts.push_back(n_pts);
                for (const auto& p3 : sp.points) {
                    pts.push_back({p3[0] - shift_x, p3[1], p3[2] - shift_z});
                }
                lines.push_back({lid++, nullptr, static_cast<uint32_t>(n_pts), {base_r, base_g, base_b, base_a}, base_w, false, false});
                continue;
            }

            // Group consecutive smooth segments, split into per-segment red-blended strokes where velocity changes sharply
            size_t seg_start = 0;
            while (seg_start + 1 < n_pts) {
                const float vc0 = std::clamp(0.5f * (sp.vel_change[seg_start] + sp.vel_change[seg_start + 1]), 0.0f, 1.0f);
                if (vc0 < 0.08f) {
                    // Merge consecutive smooth pearl-white segments
                    size_t seg_end = seg_start + 1;
                    while (seg_end + 1 < n_pts) {
                        const float vcn = std::clamp(0.5f * (sp.vel_change[seg_end] + sp.vel_change[seg_end + 1]), 0.0f, 1.0f);
                        if (vcn >= 0.08f) break;
                        ++seg_end;
                    }
                    const size_t cnt = seg_end - seg_start + 1;
                    line_offsets.push_back(pts.size());
                    line_counts.push_back(cnt);
                    for (size_t k = seg_start; k <= seg_end; ++k) {
                        const auto& p3 = sp.points[k];
                        pts.push_back({p3[0] - shift_x, p3[1], p3[2] - shift_z});
                    }
                    lines.push_back({lid++, nullptr, static_cast<uint32_t>(cnt), {base_r, base_g, base_b, base_a}, base_w, false, false});
                    seg_start = seg_end;
                } else {
                    // Sharp velocity change segment -> smoothly blends from pearl-white into vivid red
                    const float t_red = std::clamp((vc0 - 0.08f) / 0.72f, 0.0f, 1.0f);
                    const float cr = base_r + (1.00f - base_r) * t_red;
                    const float cg = base_g + (0.14f - base_g) * t_red;
                    const float cb = base_b + (0.12f - base_b) * t_red;
                    const float ca = base_a + (0.90f - base_a) * t_red;
                    const float lw = base_w + 1.8f * t_red;
                    line_offsets.push_back(pts.size());
                    line_counts.push_back(2);
                    const auto& pa = sp.points[seg_start];
                    const auto& pb = sp.points[seg_start + 1];
                    pts.push_back({pa[0] - shift_x, pa[1], pa[2] - shift_z});
                    pts.push_back({pb[0] - shift_x, pb[1], pb[2] - shift_z});
                    lines.push_back({lid++, nullptr, 2, {cr, cg, cb, ca}, lw, false, false});
                    ++seg_start;
                }
            }
        }
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        lines[i].points = pts.data() + line_offsets[i];
        lines[i].count = static_cast<uint32_t>(line_counts[i]);
    }
    viewport_3d_->setPolylines(lines.data(), lines.size());

    // Render Footprint Map (L/R footsteps on the 3D floor Y=0.006m) via PointMarker (Wireframe & Contour only)
    std::vector<ithaca::view3d::PointMarker> fp_markers;
    if (show_analytics && !preview_clip.footprints.empty()) {
        const float cx = controls.treadmill_mode ? 0.0f : preview_clip.center_x;
        const float cz = controls.treadmill_mode ? 0.0f : preview_clip.center_z;
        fp_markers.reserve(preview_clip.footprints.size());
        uint32_t pid = 100;
        for (const auto& fm : preview_clip.footprints) {
            ithaca::view3d::PointMarker pm;
            pm.id = pid++;
            pm.position = {fm.x - cx - ox, 0.006f, fm.z - cz - oz};
            if (fm.slip_mm > 15.0f) {
                pm.color = {0.95f, 0.25f, 0.28f, 0.95f};  // red warning for foot slip
            } else if (fm.foot == 0) {
                pm.color = {0.20f, 0.85f, 0.80f, 0.90f};  // cyan-teal Left foot
            } else {
                pm.color = {0.98f, 0.72f, 0.22f, 0.90f};  // amber Right foot
            }
            pm.size_px = (std::abs(fm.frame - playback.frame_index) <= 2) ? 11.0f : 7.0f;
            pm.locked = true;
            fp_markers.push_back(pm);
        }
    }
    viewport_3d_->setPoints(fp_markers.data(), fp_markers.size(), ithaca::view3d::Occluded::Dim);

    const auto ev = viewport_3d_->draw(ui, "avatar_gl_vp", box, camera_3d_);
    if (ev.camera_changed) {
        controls.cam_yaw_deg = std::clamp(camera_3d_.yaw * 180.0f / 3.14159265f, -180.0f, 180.0f);
        controls.cam_pitch_deg = std::clamp(-camera_3d_.pitch * 180.0f / 3.14159265f, -45.0f, 45.0f);
        last_slider_cam_yaw_ = controls.cam_yaw_deg;
        last_slider_cam_pitch_ = controls.cam_pitch_deg;
    }
    if (busy && draw_badge_cb) {
        draw_badge_cb(viewport_3d_->overlay(), box, snap, true);
    }
}

}  // namespace avatar_one::ui
