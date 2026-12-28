// @component avatar-one-ui-viewport3d
// @purpose   Hardware-accelerated interactive 3D UV avatar viewport (body + aux head/eyes/cornea/hair + splines/footprints).
// @depends   avatar-one-ui-core, gui, view, view3d
#include "avatar_one/scene_viewport_3d.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <utility>

namespace avatar_one::ui {

namespace {

ithaca::view::ImageId uploadDecodedImage(ithaca::gui::AppServices& services, bool has_img, const ithaca::io::Image& img) {
    if (!has_img || img.width <= 0 || img.height <= 0 || img.pixels.empty()) return {};
    auto res = services.images().create(img);
    return res.ok() ? res.value() : ithaca::view::ImageId{};
}

}  // namespace

void SceneViewport3D::reapRetiredFutures(bool wait_all) {
    while (!retired_futures_.empty()) {
        auto& f = retired_futures_.front();
        if (!f.valid()) {
            retired_futures_.pop_front();
            continue;
        }
        if (wait_all || f.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            (void)f.get();
            retired_futures_.pop_front();
        } else {
            break;
        }
    }
}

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
    ++load_generation_;
    if (pending_future_.valid()) {
        retired_futures_.push_back(std::move(pending_future_));
    }
    reapRetiredFutures(/*wait_all=*/true);
    viewport_3d_.reset();
    releaseTextures(services);
    body_mesh_layer_ = 0;
    mesh_clip_.clear();
    head_expr_.clear();
    active_bin_path_.clear();
    has_active_bin_mtime_ = false;
    pending_bin_path_.clear();
    has_pending_bin_mtime_ = false;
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
    ++load_generation_;
    if (pending_future_.valid()) {
        retired_futures_.push_back(std::move(pending_future_));
    }
    reapRetiredFutures(/*wait_all=*/false);
    active_bin_path_.clear();
    has_active_bin_mtime_ = false;
    pending_bin_path_.clear();
    has_pending_bin_mtime_ = false;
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

bool SceneViewport3D::uploadBundle(
    ithaca::gui::AppServices& services,
    SceneMeshBundle&& bundle,
    int frame_index,
    bool treadmill_mode,
    ViewMode view_mode) {
    if (!viewport_3d_ || bundle.body_clip.empty()) return false;
    mesh_clip_ = std::move(bundle.body_clip);

    if (body_mesh_layer_ != 0) {
        viewport_3d_->removeMesh(body_mesh_layer_);
        body_mesh_layer_ = 0;
    }
    releaseTextures(services);

    body_uv_tex_id_ = uploadDecodedImage(services, bundle.body_tex.has_color, bundle.body_tex.color);
    body_bump_tex_id_ = uploadDecodedImage(services, bundle.body_tex.has_bump, bundle.body_tex.bump);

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

    float body_cx = 0.0f, body_cz = 0.0f;
    if (treadmill_mode) {
        mesh_clip_.frameCenterXZ(frame_index, body_cx, body_cz);
    }

    for (size_t li = 0; li < aux_layers_.size(); ++li) {
        if (!bundle.has_aux[li]) continue;
        auto& aux = aux_layers_[li];
        aux.clip = std::move(bundle.aux_clips[li]);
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
            ast.shading = ithaca::view3d::Shading::Cornea;
            ast.alpha_blend = true;
            ast.color = {1.0f, 1.0f, 1.0f, 1.0f};
            ast.specular = 0.95f;
            ast.shininess = 180.0f;
        } else {
            aux.tex_id = uploadDecodedImage(services, bundle.aux_tex[li].has_color, bundle.aux_tex[li].color);
            aux.bump_id = uploadDecodedImage(services, bundle.aux_tex[li].has_bump, bundle.aux_tex[li].bump);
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

    head_expr_ = std::move(bundle.head_expr);
    if (!head_expr_.empty()) {
        last_expr_jaw_ = -1.0f;
    }
    style_dirty_ = true;
    applySceneModeStyles(view_mode);
    return true;
}

void SceneViewport3D::requestReloadFromDisk(
    const std::string& repo_root,
    const std::string& mesh_bin_path,
    const std::string& mesh_json_path) {
    reapRetiredFutures(/*wait_all=*/false);
    if (!viewport_3d_ || mesh_bin_path.empty()) return;
    std::error_code ec;
    if (!std::filesystem::exists(mesh_bin_path, ec)) return;
    const auto mt = std::filesystem::last_write_time(mesh_bin_path, ec);
    const bool has_mt = !ec;

    if (pending_future_.valid() && pending_bin_path_ == mesh_bin_path &&
        (!has_mt || (has_pending_bin_mtime_ && pending_bin_mtime_ == mt))) {
        return;
    }
    if (!pending_future_.valid() && hasMesh() && active_bin_path_ == mesh_bin_path &&
        (!has_mt || (has_active_bin_mtime_ && active_bin_mtime_ == mt))) {
        return;
    }

    const uint64_t gen = ++load_generation_;
    if (pending_future_.valid()) {
        retired_futures_.push_back(std::move(pending_future_));
    }
    pending_bin_path_ = mesh_bin_path;
    pending_bin_mtime_ = mt;
    has_pending_bin_mtime_ = has_mt;

    pending_future_ = std::async(
        std::launch::async,
        [gen, repo_root, mesh_bin_path, mesh_json_path, mt, has_mt]() -> AsyncLoadResult {
            AsyncLoadResult res;
            res.generation = gen;
            res.bin_path = mesh_bin_path;
            res.mtime = mt;
            res.has_mtime = has_mt;
            res.ok = loadSceneMeshBundle(repo_root, mesh_bin_path, mesh_json_path, res.bundle);
            return res;
        });
}

bool SceneViewport3D::pumpAsyncLoad(
    ithaca::gui::AppServices& services,
    int frame_index,
    bool treadmill_mode,
    ViewMode view_mode) {
    reapRetiredFutures(/*wait_all=*/false);
    if (!pending_future_.valid()) return false;
    if (pending_future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;

    AsyncLoadResult res = pending_future_.get();
    pending_bin_path_.clear();
    has_pending_bin_mtime_ = false;
    if (res.generation != load_generation_ || !res.ok) return false;

    if (!uploadBundle(services, std::move(res.bundle), frame_index, treadmill_mode, view_mode)) {
        return false;
    }
    active_bin_path_ = res.bin_path;
    active_bin_mtime_ = res.mtime;
    has_active_bin_mtime_ = res.has_mtime;
    return true;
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
    const auto mt = std::filesystem::last_write_time(mesh_bin_path, ec);
    const bool has_mt = !ec;

    SceneMeshBundle bundle;
    if (!loadSceneMeshBundle(repo_root, mesh_bin_path, mesh_json_path, bundle)) return false;
    ++load_generation_;
    if (pending_future_.valid()) {
        retired_futures_.push_back(std::move(pending_future_));
    }
    reapRetiredFutures(/*wait_all=*/false);
    pending_bin_path_.clear();
    has_pending_bin_mtime_ = false;
    if (!uploadBundle(services, std::move(bundle), frame_index, treadmill_mode, view_mode)) return false;
    active_bin_path_ = mesh_bin_path;
    active_bin_mtime_ = mt;
    has_active_bin_mtime_ = has_mt;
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

    updateAnalyticsOverlays(preview_clip, playback, controls, view_mode, fidx);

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
