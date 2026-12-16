// @component avatar-one-ui-app
// @purpose   Real 3D AvatarOne editor over ithaca::view::Ui (real clips, 3D skeleton+face player, timeline, cues).
// @depends   avatar-one-ui-core, gui, view
#include "avatar_one/avatar_one_app.h"
#include "avatar_one/preview_3d.h"

#include <ithaca/view/format.h>
#include <ithaca/view/grid.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <utility>

namespace avatar_one::ui {

using namespace ithaca::view;

namespace {

std::string resolveOutPath(const std::string& repo_root, const std::string& rel) {
    if (repo_root.empty()) return rel;
    return (std::filesystem::path(repo_root) / rel).string();
}

std::string truncateText(const std::string& s, size_t max_chars) {
    if (s.size() <= max_chars) return s;
    if (max_chars <= 3) return s.substr(0, max_chars);
    return s.substr(0, max_chars - 3) + "...";
}

bool drawMatrixSlider(
    Ui& ui,
    const char* id,
    const char* label,
    float& val,
    SliderSpec spec,
    Box cell) {
    char header[96];
    std::snprintf(header, sizeof(header), "%s", label);
    ui.place({cell.x, cell.y, cell.w, 15.f});
    ui.textFont(Font::Label, header, Ink::Label);
    ui.place({cell.x, cell.y + 16.f, cell.w, 20.f});
    return ui.sliderFloat(id, "", val, spec).changed;
}

}  // namespace

AvatarOneApp::AvatarOneApp(ithaca::gui::AppServices& services, WorkflowConfig config)
    : services_(services),
      config_(config),
      runner_(std::move(config)),
      ctl_(resolveOutPath(config_.repo_root, "data/derived/editor/ctl.ndjson"),
           resolveOutPath(config_.repo_root, "data/derived/editor/ctl_state.json")) {
    clips_index_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/clips_index.json");
    preview_json_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/preview_frames.json");
    gestures_json_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/gestures.json");
    head_summary_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/head_fit_summary.json");
    head_texture_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/head_texture.png");
    head_render_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/head_render.png");
    preview_mesh_bin_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/preview_mesh.bin");
    preview_mesh_json_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/preview_mesh.json");

    {
        std::error_code ec;
        const auto cwd = std::filesystem::current_path(ec);
        launch_dir_ = ec ? std::string(".") : cwd.string();
        const auto rp = config_.repo_root.empty() ? cwd : std::filesystem::path(config_.repo_root);
        repo_name_ = rp.filename().empty() ? rp.string() : rp.filename().string();
        git_branch_ = "no-git";
        std::ifstream hfs(rp / ".git" / "HEAD");
        if (hfs) {
            std::string line;
            if (std::getline(hfs, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                    line.pop_back();
                }
                const std::string pfx = "ref: refs/heads/";
                if (line.rfind(pfx, 0) == 0) {
                    git_branch_ = line.substr(pfx.size());
                } else if (line.size() >= 7) {
                    git_branch_ = line.substr(0, 7);
                }
            }
        }
    }

    viewport_3d_ = std::make_unique<ithaca::view3d::Viewport>(services_);
    viewport_3d_->setBackground({0.10f, 0.12f, 0.16f, 1.0f});
    camera_3d_.target = {0.0f, 0.92f, 0.0f};
    camera_3d_.distance = 3.50f;
    camera_3d_.fov_y_deg = 36.0f;
    camera_3d_.yaw = 0.0f;
    camera_3d_.pitch = 0.0f;

    reloadOutputsFromDisk();
    reloadMesh3DFromDisk();
    // Default UX: start with 1:1 camera alignment when Video Compare is active
    controls_.cam_yaw_deg = 0.0f;
    controls_.cam_pitch_deg = 0.0f;
    controls_.treadmill_mode = false;
    last_slider_cam_yaw_ = controls_.cam_yaw_deg;
    last_slider_cam_pitch_ = controls_.cam_pitch_deg;
    writeControlState();
}

AvatarOneApp::~AvatarOneApp() {
    runner_.cancel();
}

void AvatarOneApp::releaseImages() {
    if (overlay_image_id_.valid()) {
        services_.images().release(overlay_image_id_);
        overlay_image_id_ = {};
        loaded_overlay_path_.clear();
    }
    if (aligned_avatar_image_id_.valid()) {
        services_.images().release(aligned_avatar_image_id_);
        aligned_avatar_image_id_ = {};
        loaded_aligned_path_.clear();
    }
    if (textured_image_id_.valid()) {
        services_.images().release(textured_image_id_);
        textured_image_id_ = {};
        loaded_textured_path_.clear();
    }
    if (head_texture_id_.valid()) {
        services_.images().release(head_texture_id_);
        head_texture_id_ = {};
        loaded_head_tex_path_.clear();
    }
    if (head_render_id_.valid()) {
        services_.images().release(head_render_id_);
        head_render_id_ = {};
        loaded_head_render_path_.clear();
    }
    if (body_uv_tex_id_.valid()) {
        services_.images().release(body_uv_tex_id_);
        body_uv_tex_id_ = {};
    }
    if (body_bump_tex_id_.valid()) {
        services_.images().release(body_bump_tex_id_);
        body_bump_tex_id_ = {};
    }
    for (auto& aux : aux_layers_) {
        if (viewport_3d_ && aux.layer_id != 0) {
            viewport_3d_->removeMesh(aux.layer_id);
            aux.layer_id = 0;
        }
        if (aux.tex_id.valid()) {
            services_.images().release(aux.tex_id);
            aux.tex_id = {};
        }
        if (aux.bump_id.valid()) {
            services_.images().release(aux.bump_id);
            aux.bump_id = {};
        }
        aux.clip.clear();
    }
}

void AvatarOneApp::reloadMesh3DFromDisk() {
    if (!viewport_3d_) return;
    std::error_code ec;
    if (!std::filesystem::exists(preview_mesh_bin_path_, ec)) return;
    const auto mt = std::filesystem::last_write_time(preview_mesh_bin_path_, ec);
    if (!ec) {
        mesh_bin_mtime_ = mt;
        has_mesh_bin_mtime_ = true;
    }

    MeshClip loaded;
    if (!loaded.load(preview_mesh_bin_path_, preview_mesh_json_path_)) return;
    mesh_clip_ = std::move(loaded);

    if (body_mesh_layer_ != 0) {
        viewport_3d_->removeMesh(body_mesh_layer_);
        body_mesh_layer_ = 0;
    }
    if (body_uv_tex_id_.valid()) {
        services_.images().release(body_uv_tex_id_);
        body_uv_tex_id_ = {};
    }
    if (body_bump_tex_id_.valid()) {
        services_.images().release(body_bump_tex_id_);
        body_bump_tex_id_ = {};
    }
    for (auto& aux : aux_layers_) {
        if (viewport_3d_ && aux.layer_id != 0) {
            viewport_3d_->removeMesh(aux.layer_id);
            aux.layer_id = 0;
        }
        if (aux.tex_id.valid()) {
            services_.images().release(aux.tex_id);
            aux.tex_id = {};
        }
        if (aux.bump_id.valid()) {
            services_.images().release(aux.bump_id);
            aux.bump_id = {};
        }
        aux.clip.clear();
    }

    std::string tex_path = mesh_clip_.texturePath();
    if (tex_path.empty()) {
        tex_path = resolveOutPath(config_.repo_root, "data/derived/editor/body_texture_uv.png");
    } else if (!std::filesystem::path(tex_path).is_absolute()) {
        tex_path = resolveOutPath(config_.repo_root, tex_path);
    }
    if (std::filesystem::exists(tex_path, ec)) {
        // Force fully opaque alpha (255) on all texels so the shader never discards surface pixels
        std::ifstream tfs(tex_path, std::ios::binary | std::ios::ate);
        bool loaded_opaque = false;
        if (tfs) {
            const auto sz = tfs.tellg();
            if (sz > 0) {
                std::vector<uint8_t> bytes(static_cast<size_t>(sz));
                tfs.seekg(0);
                if (tfs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
                    auto dec = ithaca::io::decodeImage(bytes.data(), bytes.size(), ithaca::io::PixelFormat::Rgba8);
                    if (dec.ok()) {
                        ithaca::io::Image img = std::move(dec.value());
                        for (size_t i = 3; i < img.pixels.size(); i += 4) {
                            img.pixels[i] = 255;
                        }
                        auto res = services_.images().create(img);
                        if (res.ok()) {
                            body_uv_tex_id_ = res.value();
                            loaded_opaque = true;
                        }
                    }
                }
            }
        }
        if (!loaded_opaque) {
            auto res = services_.images().load(tex_path);
            if (res.ok()) {
                body_uv_tex_id_ = res.value();
            }
        }
    }

    std::string bump_path = mesh_clip_.bumpTexturePath();
    if (bump_path.empty() && !tex_path.empty()) {
        std::filesystem::path tp(tex_path);
        const auto cand = tp.parent_path() / (tp.stem().string() + "_bump.png");
        if (std::filesystem::exists(cand, ec)) {
            bump_path = cand.string();
        }
    } else if (!bump_path.empty() && !std::filesystem::path(bump_path).is_absolute()) {
        bump_path = resolveOutPath(config_.repo_root, bump_path);
    }
    if (!bump_path.empty() && std::filesystem::exists(bump_path, ec)) {
        auto bres = services_.images().load(bump_path);
        if (bres.ok()) {
            body_bump_tex_id_ = bres.value();
        }
    }

    mesh_clip_.copyFramePositions(playback_.frame_index, controls_.treadmill_mode, mesh_frame_buf_);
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
        last_uploaded_mesh_frame_ = playback_.frame_index;
        last_uploaded_mesh_treadmill_ = controls_.treadmill_mode;
    }

    // Load synchronized photorealistic auxiliary 3D layers: 0=detail head, 1=eyeballs, 2=wet cornea, 3=3D hair
    auto loadOpaqueTex = [&](const std::string& path) -> ithaca::view::ImageId {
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
                        for (size_t i = 3; i < img.pixels.size(); i += 4) img.pixels[i] = 255;
                        auto res = services_.images().create(img);
                        if (res.ok()) return res.value();
                    }
                }
            }
        }
        auto res = services_.images().load(path);
        return res.ok() ? res.value() : ithaca::view::ImageId{};
    };

    float body_cx = 0.0f, body_cz = 0.0f;
    if (controls_.treadmill_mode) {
        mesh_clip_.frameCenterXZ(playback_.frame_index, body_cx, body_cz);
    }

    const std::array<std::string, 4> aux_bins = {
        mesh_clip_.headMeshBin(),
        mesh_clip_.eyesMeshBin(),
        mesh_clip_.corneaMeshBin(),
        mesh_clip_.hairMeshBin(),
    };
    for (size_t li = 0; li < aux_layers_.size(); ++li) {
        if (aux_bins[li].empty() || !std::filesystem::exists(aux_bins[li], ec)) continue;
        auto& aux = aux_layers_[li];
        if (!aux.clip.load(aux_bins[li])) continue;
        aux.clip.copyFramePositionsWithOffset(playback_.frame_index, body_cx, body_cz, aux.frame_buf);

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
            aux.tex_id = loadOpaqueTex(aux.clip.texturePath());
            if (!aux.clip.bumpTexturePath().empty() && std::filesystem::exists(aux.clip.bumpTexturePath(), ec)) {
                auto bres = services_.images().load(aux.clip.bumpTexturePath());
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
        }
    }

    head_expr_.clear();
    if (!mesh_clip_.headExprBin().empty() && std::filesystem::exists(mesh_clip_.headExprBin(), ec)) {
        (void)head_expr_.load(mesh_clip_.headExprBin());
        last_expr_jaw_ = -1.0f;  // force immediate expression upload on next draw
    }
}

void AvatarOneApp::drawViewport3D(Ui& ui, Box box) {
    if (!viewport_3d_ || body_mesh_layer_ == 0 || mesh_clip_.empty()) return;

    // Sync sliders -> camera if sliders were moved
    if (std::abs(controls_.cam_yaw_deg - last_slider_cam_yaw_) > 1e-3f ||
        std::abs(controls_.cam_pitch_deg - last_slider_cam_pitch_) > 1e-3f) {
        camera_3d_.yaw = controls_.cam_yaw_deg * 3.14159265f / 180.0f;
        camera_3d_.pitch = -controls_.cam_pitch_deg * 3.14159265f / 180.0f;
        last_slider_cam_yaw_ = controls_.cam_yaw_deg;
        last_slider_cam_pitch_ = controls_.cam_pitch_deg;
    }

    // Natural procedural auto-blink (~0.16s smooth blink every 3.8s) combined with manual blink
    const double blink_phase = std::fmod(std::max(0.0, last_time_), 3.8);
    float auto_blink = 0.0f;
    if (blink_phase < 0.16) {
        auto_blink = static_cast<float>(std::sin((blink_phase / 0.16) * 3.14159265));
    }
    const float eff_blink = std::clamp(std::max(controls_.blink, auto_blink), 0.0f, 1.0f);

    const int fidx = std::clamp(playback_.frame_index, 0, static_cast<int>(mesh_clip_.frameCount()) - 1);
    const bool frame_changed = (fidx != last_uploaded_mesh_frame_ || controls_.treadmill_mode != last_uploaded_mesh_treadmill_);
    const bool expr_changed = !head_expr_.empty() && (
        std::abs(controls_.jaw_open - last_expr_jaw_) > 1e-3f ||
        std::abs(controls_.smile - last_expr_smile_) > 1e-3f ||
        std::abs(controls_.brow_raise - last_expr_brow_) > 1e-3f ||
        std::abs(eff_blink - last_expr_blink_) > 1e-3f
    );

    if (frame_changed || expr_changed) {
        float body_cx = 0.0f, body_cz = 0.0f;
        if (controls_.treadmill_mode) {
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
            last_uploaded_mesh_treadmill_ = controls_.treadmill_mode;
        }
        // Detail head layer (0) always receives live 60fps C2 facial expression blendshapes!
        auto& head_aux = aux_layers_[0];
        if (head_aux.layer_id != 0 && !head_aux.clip.empty()) {
            head_aux.clip.copyFramePositionsWithOffset(fidx, body_cx, body_cz, head_aux.frame_buf);
            head_expr_.apply(fidx, controls_.jaw_open, controls_.smile, controls_.brow_raise, eff_blink, head_aux.frame_buf);
            (void)viewport_3d_->updatePositions(head_aux.layer_id, head_aux.frame_buf.data(), head_aux.clip.vertexCount());
            last_expr_jaw_ = controls_.jaw_open;
            last_expr_smile_ = controls_.smile;
            last_expr_brow_ = controls_.brow_raise;
            last_expr_blink_ = eff_blink;
        }
    }

    // Build 3D studio floor grid (scrolls smoothly in Treadmill mode)
    constexpr int kHalf = 4;
    constexpr float kStep = 0.45f;
    const float ext = static_cast<float>(kHalf) * kStep;
    const float ox = controls_.treadmill_mode ? std::fmod(playback_.treadmill_x, kStep) : 0.0f;
    const float oz = controls_.treadmill_mode ? std::fmod(playback_.treadmill_z, kStep) : 0.0f;
    std::vector<ithaca::view3d::Vec3> pts;
    std::vector<ithaca::view3d::Polyline3> lines;
    pts.reserve(static_cast<size_t>((2 * kHalf + 1) * 4));
    lines.reserve(static_cast<size_t>((2 * kHalf + 1) * 2));
    uint32_t lid = 1;
    for (int i = -kHalf; i <= kHalf; ++i) {
        const float ux = static_cast<float>(i) * kStep - ox;
        if (ux >= -ext && ux <= ext) {
            const size_t base = pts.size();
            pts.push_back({ux, 0.0f, -ext});
            pts.push_back({ux, 0.0f, ext});
            lines.push_back({lid++, nullptr, 2, {0.26f, 0.34f, 0.44f, 0.55f}, 1.0f, false, false});
            (void)base;
        }
        const float uz = static_cast<float>(i) * kStep - oz;
        if (uz >= -ext && uz <= ext) {
            pts.push_back({-ext, 0.0f, uz});
            pts.push_back({ext, 0.0f, uz});
            lines.push_back({lid++, nullptr, 2, {0.26f, 0.34f, 0.44f, 0.55f}, 1.0f, false, false});
        }
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        lines[i].points = pts.data() + i * 2;
    }
    viewport_3d_->setPolylines(lines.data(), lines.size());

    // Render Footprint Map (L/R footsteps on the 3D floor Y=0.006m) via PointMarker
    std::vector<ithaca::view3d::PointMarker> fp_markers;
    if (!preview_clip_.footprints.empty()) {
        const float cx = controls_.treadmill_mode ? 0.0f : preview_clip_.center_x;
        const float cz = controls_.treadmill_mode ? 0.0f : preview_clip_.center_z;
        fp_markers.reserve(preview_clip_.footprints.size());
        uint32_t pid = 100;
        for (const auto& fm : preview_clip_.footprints) {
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
            pm.size_px = (std::abs(fm.frame - playback_.frame_index) <= 2) ? 11.0f : 7.0f;
            pm.locked = true;
            fp_markers.push_back(pm);
        }
    }
    viewport_3d_->setPoints(fp_markers.data(), fp_markers.size(), ithaca::view3d::Occluded::Dim);

    const auto ev = viewport_3d_->draw(ui, "avatar_gl_vp", box, camera_3d_);
    if (ev.camera_changed) {
        controls_.cam_yaw_deg = std::clamp(camera_3d_.yaw * 180.0f / 3.14159265f, -180.0f, 180.0f);
        controls_.cam_pitch_deg = std::clamp(-camera_3d_.pitch * 180.0f / 3.14159265f, -45.0f, 45.0f);
        last_slider_cam_yaw_ = controls_.cam_yaw_deg;
        last_slider_cam_pitch_ = controls_.cam_pitch_deg;
    }
}

void AvatarOneApp::syncOverlayImage() {
    std::string want_overlay;
    std::string want_aligned;
    std::string want_textured;
    if (!preview_clip_.empty()) {
        const int idx = std::clamp(playback_.frame_index, 0, preview_clip_.frameCount() - 1);
        const auto& fr = preview_clip_.frames[static_cast<size_t>(idx)];
        if ((view_mode_ == ViewMode::VideoCompare || view_mode_ == ViewMode::Outline) && !fr.overlay_image.empty()) {
            const std::filesystem::path p(fr.overlay_image);
            want_overlay = p.is_absolute() ? fr.overlay_image : resolveOutPath(config_.repo_root, fr.overlay_image);
        }
        if (view_mode_ == ViewMode::VideoCompare && !fr.aligned_avatar_image.empty()) {
            const std::filesystem::path p(fr.aligned_avatar_image);
            want_aligned = p.is_absolute() ? fr.aligned_avatar_image : resolveOutPath(config_.repo_root, fr.aligned_avatar_image);
        }
        if (view_mode_ == ViewMode::Textured && !fr.textured_image.empty()) {
            const std::filesystem::path p(fr.textured_image);
            want_textured = p.is_absolute() ? fr.textured_image : resolveOutPath(config_.repo_root, fr.textured_image);
        }
    }
    if (want_overlay != loaded_overlay_path_) {
        if (overlay_image_id_.valid()) {
            services_.images().release(overlay_image_id_);
            overlay_image_id_ = {};
        }
        loaded_overlay_path_ = want_overlay;
        if (!want_overlay.empty() && std::filesystem::exists(want_overlay)) {
            auto res = services_.images().load(want_overlay);
            if (res.ok()) {
                overlay_image_id_ = res.value();
            }
        }
    }
    if (want_aligned != loaded_aligned_path_) {
        if (aligned_avatar_image_id_.valid()) {
            services_.images().release(aligned_avatar_image_id_);
            aligned_avatar_image_id_ = {};
        }
        loaded_aligned_path_ = want_aligned;
        if (!want_aligned.empty() && std::filesystem::exists(want_aligned)) {
            auto res = services_.images().load(want_aligned);
            if (res.ok()) {
                aligned_avatar_image_id_ = res.value();
            }
        }
    }
    if (want_textured != loaded_textured_path_) {
        if (textured_image_id_.valid()) {
            services_.images().release(textured_image_id_);
            textured_image_id_ = {};
        }
        loaded_textured_path_ = want_textured;
        if (!want_textured.empty() && std::filesystem::exists(want_textured)) {
            auto res = services_.images().load(want_textured);
            if (res.ok()) {
                textured_image_id_ = res.value();
            }
        }
    }

    if (selected_tab_ == 2 && std::filesystem::exists(head_texture_path_) && loaded_head_tex_path_ != head_texture_path_) {
        if (head_texture_id_.valid()) {
            services_.images().release(head_texture_id_);
            head_texture_id_ = {};
        }
        loaded_head_tex_path_ = head_texture_path_;
        auto res = services_.images().load(head_texture_path_);
        if (res.ok()) {
            head_texture_id_ = res.value();
        }
    }
    if (selected_tab_ == 2 && std::filesystem::exists(head_render_path_) && loaded_head_render_path_ != head_render_path_) {
        if (head_render_id_.valid()) {
            services_.images().release(head_render_id_);
            head_render_id_ = {};
        }
        loaded_head_render_path_ = head_render_path_;
        auto res = services_.images().load(head_render_path_);
        if (res.ok()) {
            head_render_id_ = res.value();
        }
    }
}

const char* AvatarOneApp::currentAvatarId() const {
    static constexpr const char* kAvatars[3] = {"avatar_100", "avatar_101", "avatar_102"};
    return kAvatars[std::clamp(avatar_index_, 0, 2)];
}

void AvatarOneApp::cycleAvatar(bool busy) {
    avatar_index_ = (avatar_index_ + 1) % 3;
    if (busy) return;
    if (const ClipEntry* sel = catalog_.selected(); sel != nullptr && !sel->arrays_path.empty()) {
        startAction("export-preview", {
            "export-preview",
            "--arrays", sel->arrays_path,
            "--avatar", currentAvatarId(),
            "--out", preview_json_path_,
        });
    }
}

void AvatarOneApp::startAction(const std::string& tag, const std::vector<std::string>& args) {
    if (runner_.running()) return;
    active_action_tag_ = tag;
    (void)runner_.startAsync(args);
    was_running_ = runner_.running();
}

void AvatarOneApp::reloadOutputsFromDisk() {
    if (std::filesystem::exists(clips_index_path_)) {
        if (catalog_.loadFromFile(clips_index_path_)) {
            if (const ClipEntry* sel = catalog_.selected(); sel != nullptr) {
                controls_.clip_path = sel->arrays_path;
            }
        }
    }
    if (std::filesystem::exists(preview_json_path_)) {
        std::error_code ec;
        const auto mt = std::filesystem::last_write_time(preview_json_path_, ec);
        if (!ec) {
            preview_mtime_ = mt;
            has_preview_mtime_ = true;
        }
        PreviewFrame prev_frame;
        const bool had_clip = !preview_clip_.empty();
        if (had_clip) {
            prev_frame = playback_.sampleFrame(preview_clip_);
        }
        PreviewClip loaded;
        if (loaded.loadFromFile(preview_json_path_)) {
            if (had_clip && (preview_clip_.mean_iou_pct > 0.0f || preview_clip_.mean_kp_err_px > 0.0f)) {
                prev_iou_pct_ = preview_clip_.mean_iou_pct;
                prev_kp_err_px_ = preview_clip_.mean_kp_err_px;
                has_prev_fit_metrics_ = true;
            }
            preview_clip_ = std::move(loaded);
            if (had_clip && controls_.treadmill_mode) {
                playback_.startTransitionFrom(prev_frame, preview_clip_, 0.45f);
            } else {
                playback_.resetForClip(preview_clip_);
            }
            if (!preview_clip_.gestures.empty()) {
                gestures_.items = preview_clip_.gestures;
            }
        }
    }
    if (std::filesystem::exists(gestures_json_path_)) {
        (void)gestures_.loadFromFile(gestures_json_path_);
    }
    if (std::filesystem::exists(head_summary_path_)) {
        std::error_code ec;
        const auto mt = std::filesystem::last_write_time(head_summary_path_, ec);
        if (!ec) {
            head_summary_mtime_ = mt;
            has_head_summary_mtime_ = true;
        }
        (void)head_summary_.loadFromFile(head_summary_path_);
    }
}

void AvatarOneApp::checkDiskAutoReload() {
    std::error_code ec;
    bool changed = false;
    if (std::filesystem::exists(preview_json_path_, ec)) {
        const auto mt = std::filesystem::last_write_time(preview_json_path_, ec);
        if (!ec && (!has_preview_mtime_ || mt != preview_mtime_)) {
            changed = true;
        }
    }
    if (!changed && std::filesystem::exists(head_summary_path_, ec)) {
        const auto mt = std::filesystem::last_write_time(head_summary_path_, ec);
        if (!ec && (!has_head_summary_mtime_ || mt != head_summary_mtime_)) {
            changed = true;
        }
    }
    if (changed) {
        // Force reload of head textures if they were regenerated
        loaded_head_tex_path_.clear();
        loaded_head_render_path_.clear();
        reloadOutputsFromDisk();
    }
    if (std::filesystem::exists(preview_mesh_bin_path_, ec)) {
        const auto mt = std::filesystem::last_write_time(preview_mesh_bin_path_, ec);
        if (!ec && (!has_mesh_bin_mtime_ || mt != mesh_bin_mtime_)) {
            reloadMesh3DFromDisk();
        }
    }
}

void AvatarOneApp::applyTabViewDefaults(int tab) {
    selected_tab_ = tab;
    if (tab == 1) {
        // 2. Body & Motion: 1:1 camera match with real video (Yaw=0, Pitch=0, Treadmill=OFF)
        view_mode_ = ViewMode::VideoCompare;
        show_capsules_ = true;
        show_video_compare_ = true;
        controls_.treadmill_mode = false;
        controls_.cam_yaw_deg = 0.0f;
        controls_.cam_pitch_deg = 0.0f;
    } else if (tab == 4) {
        // 5. 3D Studio: infinite treadmill mode ON
        controls_.treadmill_mode = true;
    }
}

void AvatarOneApp::onJobFinished() {
    const WorkflowState snap = runner_.snapshotState();
    if (active_action_tag_ == "scan-clips") {
        if (!catalog_.loadFromFile(clips_index_path_)) {
            std::string joined;
            for (const auto& line : snap.logLines()) {
                if (!line.empty() && line.front() == '{') {
                    if (catalog_.parseScanClipsJson(line)) {
                        joined.clear();
                        break;
                    }
                }
                joined += line;
            }
            if (!joined.empty()) {
                (void)catalog_.parseScanClipsJson(joined);
            }
        }
        if (const ClipEntry* sel = catalog_.selected(); sel != nullptr) {
            controls_.clip_path = sel->arrays_path;
        }
    } else if (active_action_tag_ == "export-preview" ||
               active_action_tag_ == "fit-motion" ||
               active_action_tag_ == "fit-body" ||
               active_action_tag_ == "bake-body" ||
               active_action_tag_ == "run-behavior" ||
               active_action_tag_ == "infer-nn" ||
               active_action_tag_ == "gen-motion" ||
               active_action_tag_ == "fit-head" ||
               active_action_tag_ == "render-head") {
        loaded_head_tex_path_.clear();
        loaded_head_render_path_.clear();
        reloadOutputsFromDisk();
        reloadMesh3DFromDisk();
    }
    active_action_tag_.clear();
}

void AvatarOneApp::writeControlState() {
    EditorCtlStateSnapshot snap;
    snap.tab_index = selected_tab_;
    if (const ClipEntry* sel = catalog_.selected(); sel != nullptr) {
        snap.selected_clip_id = sel->id;
    }
    snap.view_mode = view_mode_;
    snap.treadmill = controls_.treadmill_mode;
    snap.playing = playback_.playing;
    snap.frame_index = playback_.frame_index;
    snap.frame_count = preview_clip_.frameCount();
    snap.job_running = runner_.running();
    snap.active_gesture = controls_.active_gesture;
    snap.walk_speed = controls_.walk_speed;
    snap.arm_l_lift = controls_.arm_l_lift;
    snap.arm_r_lift = controls_.arm_r_lift;
    snap.smile = controls_.smile;
    snap.cam_yaw = controls_.cam_yaw_deg;
    snap.commands_processed = ctl_commands_processed_;
    (void)ctl_.writeState(snap);
}

void AvatarOneApp::pollControlApi() {
    const auto cmds = ctl_.pollCommands();
    if (cmds.empty()) return;
    for (const auto& c : cmds) {
        ++ctl_commands_processed_;
        if (c.cmd == "tab" && c.tab_index >= 0 && c.tab_index < 5) {
            applyTabViewDefaults(c.tab_index);
        } else if (c.cmd == "select_clip" && !c.id.empty()) {
            for (int i = 0; i < static_cast<int>(catalog_.clips.size()); ++i) {
                const auto& entry = catalog_.clips[static_cast<size_t>(i)];
                if (entry.id == c.id || entry.name == c.id) {
                    catalog_.selected_index = i;
                    controls_.clip_path = entry.arrays_path;
                    if (!runner_.running() && !entry.arrays_path.empty()) {
                        startAction("export-preview", {
                            "export-preview",
                            "--arrays", entry.arrays_path,
                            "--avatar", currentAvatarId(),
                            "--out", preview_json_path_,
                        });
                    }
                    break;
                }
            }
        } else if (c.cmd == "view_mode") {
            ViewMode parsed;
            if (parseViewMode(c.mode, parsed)) {
                view_mode_ = parsed;
                show_video_compare_ = (view_mode_ == ViewMode::VideoCompare || view_mode_ == ViewMode::Outline);
                if (view_mode_ == ViewMode::VideoCompare || view_mode_ == ViewMode::Outline) {
                    controls_.treadmill_mode = false;
                    controls_.cam_yaw_deg = 0.0f;
                    controls_.cam_pitch_deg = 0.0f;
                }
            }
        } else if (c.cmd == "set") {
            if (c.has_treadmill) controls_.treadmill_mode = c.treadmill;
            if (c.has_play) playback_.playing = c.play;
            if (c.has_walk_speed) controls_.walk_speed = std::clamp(c.walk_speed, 0.f, 2.5f);
            if (c.has_arm_l_lift) controls_.arm_l_lift = std::clamp(c.arm_l_lift, -0.5f, 1.f);
            if (c.has_arm_r_lift) controls_.arm_r_lift = std::clamp(c.arm_r_lift, -0.5f, 1.f);
            if (c.has_arm_spread) controls_.arm_spread = std::clamp(c.arm_spread, -0.4f, 0.8f);
            if (c.has_smile) controls_.smile = std::clamp(c.smile, 0.f, 1.f);
            if (c.has_jaw_open) controls_.jaw_open = std::clamp(c.jaw_open, 0.f, 1.f);
            if (c.has_cam_yaw) controls_.cam_yaw_deg = std::clamp(c.cam_yaw, -180.f, 180.f);
            if (c.has_cam_pitch) controls_.cam_pitch_deg = std::clamp(c.cam_pitch, -45.f, 45.f);
        } else if (c.cmd == "gesture" && !c.name.empty()) {
            controls_.triggerGesture(c.name);
        } else if (c.cmd == "action" && !c.id.empty() && !runner_.running()) {
            const ClipEntry* sel = catalog_.selected();
            std::vector<std::string> args = {c.id};
            if ((c.id == "fit-motion" || c.id == "fit-body" || c.id == "bake-body" || c.id == "train-nn" || c.id == "infer-nn") &&
                sel != nullptr && !sel->arrays_path.empty()) {
                args.push_back("--arrays");
                args.push_back(sel->arrays_path);
            }
            if (c.id == "infer-nn") {
                args.push_back("--out");
                args.push_back(preview_json_path_);
            } else if (c.id == "run-behavior") {
                args.push_back("--program");
                args.push_back(resolveOutPath(config_.repo_root, "examples/behaviors/studio_welcome.json"));
                args.push_back("--out");
                args.push_back(preview_json_path_);
            } else if (c.id == "gen-motion") {
                char ws[16], al[16], ar[16];
                std::snprintf(ws, sizeof(ws), "%.2f", controls_.walk_speed);
                std::snprintf(al, sizeof(al), "%.2f", controls_.arm_l_lift);
                std::snprintf(ar, sizeof(ar), "%.2f", controls_.arm_r_lift);
                args = {"gen-motion", "--walk-speed", ws, "--arm-l", al, "--arm-r", ar,
                        "--frames", "60", "--out", preview_json_path_};
            }
            startAction(c.id, args);
        } else if (c.cmd == "screenshot" && !c.path.empty()) {
            services_.requestScreenshot(c.path);
        } else if (c.cmd == "quit") {
            writeControlState();
            services_.requestQuit();
            return;
        }
    }
    writeControlState();
}

void AvatarOneApp::onFrameBegin(const FrameInfo& frame) {
    float dt_s = 0.0f;
    if (last_time_ > 0.0) {
        dt_s = static_cast<float>(frame.time - last_time_);
        controls_.tick(dt_s);
        playback_.tick(dt_s, preview_clip_, controls_.walk_speed);
    }
    last_time_ = frame.time;

    if (!initial_scan_done_ && !runner_.running()) {
        initial_scan_done_ = true;
        startAction("scan-clips", {"scan-clips"});
    }

    const bool running_now = runner_.running();
    if (was_running_ && !running_now) {
        onJobFinished();
        writeControlState();
    }
    was_running_ = running_now;

    pollControlApi();
    if (import_dialog_id_ != 0) {
        std::vector<std::string> picked;
        if (services_.dialogs().take(import_dialog_id_, picked)) {
            import_dialog_id_ = 0;
            if (!picked.empty()) {
                const std::filesystem::path src(picked.front());
                const std::filesystem::path raw_dir = resolveOutPath(config_.repo_root, "data/raw");
                std::error_code ec;
                std::filesystem::create_directories(raw_dir, ec);
                const std::filesystem::path dst = raw_dir / src.filename();
                if (!std::filesystem::exists(dst, ec)) {
                    std::filesystem::create_symlink(src, dst, ec);
                    if (ec) {
                        ec.clear();
                        std::filesystem::copy_file(src, dst, ec);
                    }
                }
                startAction("import-video", {"import-video", "--video", dst.string(), "--extract"});
            }
        }
    }
    if (frame.time - last_mtime_check_time_ >= 0.4) {
        last_mtime_check_time_ = frame.time;
        checkDiskAutoReload();
    }
    if (frame.time - last_state_write_time_ >= 0.25) {
        last_state_write_time_ = frame.time;
        writeControlState();
    }
}

void AvatarOneApp::onShutdown() {
    runner_.cancel();
    viewport_3d_.reset();
    releaseImages();
}

void AvatarOneApp::drawClipSelector(Ui& ui, Box box, bool busy) {
    const ClipEntry* sel = catalog_.selected();
    char label[220];
    if (sel != nullptr) {
        std::snprintf(label, sizeof(label), "Clip [%d/%zu]: %s (%d frames)",
                      catalog_.selected_index + 1, catalog_.clips.size(),
                      sel->name.c_str(), sel->frames);
    } else {
        std::snprintf(label, sizeof(label), "Clip: none loaded (click Scan Real Clips)");
    }

    ui.place({box.x, box.y + 4.f, std::max(140.f, box.w - 386.f), 22.f});
    ui.textFont(Font::Label, label, sel != nullptr ? Ink::Text : Ink::Hint);

    const float rx = box.x + box.w - 380.f;
    ui.place({rx, box.y, 56.f, 26.f});
    if (ui.button("btn_clip_prev", "< Prev").clicked && !catalog_.clips.empty()) {
        catalog_.selectPrev();
        if (const ClipEntry* c = catalog_.selected()) controls_.clip_path = c->arrays_path;
    }
    ui.place({rx + 60.f, box.y, 56.f, 26.f});
    if (ui.button("btn_clip_next", "Next >").clicked && !catalog_.clips.empty()) {
        catalog_.selectNext();
        if (const ClipEntry* c = catalog_.selected()) controls_.clip_path = c->arrays_path;
    }
    char av_lbl[32];
    std::snprintf(av_lbl, sizeof(av_lbl), "Av: %s", currentAvatarId() + 7);
    ui.place({rx + 120.f, box.y, 82.f, 26.f});
    if (ui.button("btn_cycle_avatar", av_lbl).clicked) {
        cycleAvatar(busy);
    }
    ui.place({rx + 206.f, box.y, 174.f, 26.f});
    if (ui.button("btn_load_3d", "Load 3D Preview").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        startAction("export-preview", {
            "export-preview",
            "--arrays", sel->arrays_path,
            "--avatar", currentAvatarId(),
            "--out", preview_json_path_,
        });
    }
}

void AvatarOneApp::drawGestureController(Ui& ui, Box box, bool busy) {
    float y = box.y;
    const float gap = 10.f;
    const float cw = (box.w - gap) * 0.5f;
    const float col1 = box.x;
    const float col2 = box.x + cw + gap;

    // Row 0: Treadmill toggle + Avatar switcher | Walk speed
    const float half_c1 = (cw - 6.f) * 0.5f;
    ui.place({col1, y + 12.f, half_c1, 24.f});
    if (ui.button("btn_treadmill", controls_.treadmill_mode ? "Treadmill: ON" : "Treadmill: OFF").clicked) {
        controls_.treadmill_mode = !controls_.treadmill_mode;
    }
    char av_btn[32];
    std::snprintf(av_btn, sizeof(av_btn), "Avatar: %s", currentAvatarId() + 7);
    ui.place({col1 + half_c1 + 6.f, y + 12.f, half_c1, 24.f});
    if (ui.button("btn_studio_avatar", av_btn).clicked) {
        cycleAvatar(busy);
    }
    drawMatrixSlider(ui, "sl_walk_spd", "Walk speed (x)", controls_.walk_speed,
                     SliderSpec{0.f, 2.5f, 1.f, "%.2fx"}, {col2, y, cw, 38.f});
    y += 42.f;

    // Clean 2x3 matrix of sliders (labels above bars -> zero overlap!)
    drawMatrixSlider(ui, "sl_arm_l", "Arm L lift", controls_.arm_l_lift,
                     SliderSpec{-0.5f, 1.f, 0.f, "%.2f"}, {col1, y, cw, 38.f});
    drawMatrixSlider(ui, "sl_arm_r", "Arm R lift", controls_.arm_r_lift,
                     SliderSpec{-0.5f, 1.f, 0.f, "%.2f"}, {col2, y, cw, 38.f});
    y += 42.f;

    drawMatrixSlider(ui, "sl_arm_spr", "Arm spread", controls_.arm_spread,
                     SliderSpec{-0.4f, 0.8f, 0.f, "%.2f"}, {col1, y, cw, 38.f});
    drawMatrixSlider(ui, "sl_jaw", "Jaw open", controls_.jaw_open,
                     SliderSpec{0.f, 1.f, 0.f, "%.2f"}, {col2, y, cw, 38.f});
    y += 42.f;

    drawMatrixSlider(ui, "sl_smile", "Smile", controls_.smile,
                     SliderSpec{0.f, 1.f, 0.15f, "%.2f"}, {col1, y, cw, 38.f});
    drawMatrixSlider(ui, "sl_brow", "Brow raise", controls_.brow_raise,
                     SliderSpec{-1.f, 1.f, 0.f, "%.2f"}, {col2, y, cw, 38.f});
    y += 42.f;

    // Gesture matrix row (5 equal cells)
    const char* g_ids[5] = {"g_nod", "g_shake", "g_shrug", "g_tilt", "g_open"};
    const char* g_names[5] = {"nod", "shake", "shrug", "tilt", "open_hands"};
    const float bw = (box.w - 24.f) / 5.f;
    for (int i = 0; i < 5; ++i) {
        ui.place({box.x + static_cast<float>(i) * (bw + 6.f), y, bw, 24.f});
        if (ui.button(g_ids[i], g_names[i]).clicked) {
            controls_.triggerGesture(g_names[i]);
        }
    }
    y += 30.f;

    // Multi-cue Behavior editor row (4 aligned buttons)
    char cue_btn[64];
    std::snprintf(cue_btn, sizeof(cue_btn), "+ Cue (%zu)", controls_.cues.size());
    const float b4 = (box.w - 18.f) / 4.f;
    ui.place({box.x, y, b4, 24.f});
    if (ui.button("btn_add_cue", cue_btn).clicked) {
        controls_.addCurrentCue();
    }
    ui.place({box.x + (b4 + 6.f), y, b4, 24.f});
    if (ui.button("btn_undo_cue", "Undo Cue").clicked) {
        controls_.removeLastCue();
    }
    ui.place({box.x + 2.f * (b4 + 6.f), y, b4, 24.f});
    if (ui.button("btn_reset_expr", "Reset All").clicked) {
        controls_.resetExpression();
        controls_.clearCues();
        controls_.walk_speed = 1.0f;
        controls_.arm_l_lift = 0.0f;
        controls_.arm_r_lift = 0.0f;
        controls_.arm_spread = 0.0f;
    }
    ui.place({box.x + 3.f * (b4 + 6.f), y, b4, 24.f});
    if (ui.button("btn_export_beh", "Run Cues -> 3D").clicked && !busy) {
        const std::filesystem::path out_file = resolveOutPath(config_.repo_root, "out/editor_behavior.json");
        std::error_code ec;
        std::filesystem::create_directories(out_file.parent_path(), ec);
        std::ofstream ofs(out_file);
        if (ofs) {
            ofs << controls_.toBehaviorJson("Interactive cue from avatar-one-gui");
            ofs.close();
            controls_.behavior_path = out_file.string();
            std::vector<std::string> args = {"run-behavior", "--program", controls_.behavior_path, "--out", preview_json_path_};
            if (const ClipEntry* sel = catalog_.selected(); sel != nullptr && !sel->arrays_path.empty()) {
                args.push_back("--clip");
                args.push_back(sel->arrays_path);
            }
            startAction("run-behavior", args);
        }
    }
    y += 30.f;

    // Real extracted gestures from preview_frames.json / gestures.json
    if (!gestures_.items.empty()) {
        const size_t max_show = std::min<size_t>(gestures_.items.size(), 4);
        const float gw = (box.w - 6.f * static_cast<float>(max_show - 1)) / static_cast<float>(max_show);
        for (size_t i = 0; i < max_show; ++i) {
            const auto& g = gestures_.items[i];
            char gid[32];
            char glbl[64];
            std::snprintf(gid, sizeof(gid), "eg_%zu", i);
            std::snprintf(glbl, sizeof(glbl), "%s [%d-%d]", g.name.c_str(), g.start_frame, g.end_frame);
            ui.place({box.x + static_cast<float>(i) * (gw + 6.f), y, gw, 24.f});
            if (ui.button(gid, glbl).clicked && !preview_clip_.empty()) {
                playback_.playRange(g.start_frame, g.end_frame, preview_clip_);
            }
        }
    }
}

void AvatarOneApp::drawTabControls(Ui& ui, Box box, bool busy) {
    if (busy) {
        ui.place({box.x, box.y, 180.f, 30.f});
        if (ui.button("btn_cancel", "Cancel Active Job").clicked) {
            runner_.cancel();
        }
        return;
    }

    const ClipEntry* sel = catalog_.selected();
    if (selected_tab_ == 0) {
        const float b4 = std::min(138.f, (box.w - 18.f) / 4.f);
        ui.place({box.x, box.y, b4, 30.f});
        if (ui.button("btn_import_vid", "+ Add Video").clicked && import_dialog_id_ == 0) {
            import_dialog_id_ = services_.dialogs().openFile(
                {{"Videos", "mp4;mov;mkv;avi"}},
                resolveOutPath(config_.repo_root, "data/raw"),
                false);
        }
        ui.place({box.x + (b4 + 6.f), box.y, b4, 30.f});
        if (ui.button("btn_scan_clips", "Scan Videos").clicked) {
            startAction("scan-clips", {"scan-clips"});
        }
        ui.place({box.x + 2.f * (b4 + 6.f), box.y, b4, 30.f});
        if (ui.button("btn_go_fit", "NN Fitting ->").clicked) {
            applyTabViewDefaults(1);
        }
        ui.place({box.x + 3.f * (b4 + 6.f), box.y, b4, 30.f});
        if (ui.button("btn_sdk_ver", "SDK Info").clicked) {
            startAction("version", {"--version"});
        }
    } else if (selected_tab_ == 1) {
        const float b5 = std::min(118.f, (box.w - 20.f) / 5.f);
        ui.place({box.x, box.y, b5, 30.f});
        if (ui.button("btn_wf_fn_fast", "FitNet Fast").clicked && sel != nullptr && !sel->arrays_path.empty()) {
            view_mode_ = ViewMode::VideoCompare;
            startAction("infer-nn", {"infer-nn", "--arrays", sel->arrays_path, "--refine", "0", "--out", preview_json_path_});
        }
        ui.place({box.x + (b5 + 5.f), box.y, b5, 30.f});
        if (ui.button("btn_wf_fn_ik", "FitNet + IK").clicked && sel != nullptr && !sel->arrays_path.empty()) {
            view_mode_ = ViewMode::VideoCompare;
            startAction("infer-nn", {"infer-nn", "--arrays", sel->arrays_path, "--refine", "35", "--out", preview_json_path_});
        }
        ui.place({box.x + 2.f * (b5 + 5.f), box.y, b5, 30.f});
        if (ui.button("btn_fit_motion", "Spacetime/1").clicked) {
            view_mode_ = ViewMode::VideoCompare;
            std::vector<std::string> args = {"fit-motion"};
            if (sel != nullptr && !sel->arrays_path.empty()) {
                args.push_back("--arrays");
                args.push_back(sel->arrays_path);
            }
            startAction("fit-motion", args);
        }
        ui.place({box.x + 3.f * (b5 + 5.f), box.y, b5, 30.f});
        if (ui.button("btn_fit_body", "Fit Shape").clicked) {
            std::vector<std::string> args = {"fit-body", "--out-dir", resolveOutPath(config_.repo_root, "out")};
            if (sel != nullptr && !sel->arrays_path.empty()) {
                args.push_back("--arrays");
                args.push_back(sel->arrays_path);
            }
            startAction("fit-body", args);
        }
        ui.place({box.x + 4.f * (b5 + 5.f), box.y, b5, 30.f});
        if (ui.button("btn_bake_body", "Bake UV").clicked) {
            std::vector<std::string> args = {"bake-body"};
            if (sel != nullptr && !sel->arrays_path.empty()) {
                args.push_back("--arrays");
                args.push_back(sel->arrays_path);
            }
            startAction("bake-body", args);
        }
    } else if (selected_tab_ == 2) {
        const float b3 = std::min(170.f, (box.w - 12.f) / 3.f);
        ui.place({box.x, box.y, b3, 30.f});
        if (ui.button("btn_fit_head", "Fit Head + 4K UV").clicked) {
            std::vector<std::string> args = {
                "fit-head",
                "--out-dir", resolveOutPath(config_.repo_root, "data/derived/editor"),
                "--bake-res", "1024",
            };
            if (sel != nullptr) {
                if (!sel->meta_dir.empty()) {
                    args.push_back("--meta-dir");
                    args.push_back(sel->meta_dir);
                }
                if (!sel->video_path.empty()) {
                    args.push_back("--video");
                    args.push_back(sel->video_path);
                }
            }
            startAction("fit-head", args);
        }
        ui.place({box.x + (b3 + 6.f), box.y, b3, 30.f});
        if (ui.button("btn_apply_mimic", "Apply Mimic -> 3D").clicked) {
            char j_s[16], sm_s[16], br_s[16], bl_s[16], gy_s[16], gp_s[16];
            std::snprintf(j_s, sizeof(j_s), "%.3f", controls_.jaw_open);
            std::snprintf(sm_s, sizeof(sm_s), "%.3f", controls_.smile);
            std::snprintf(br_s, sizeof(br_s), "%.3f", controls_.brow_raise);
            std::snprintf(bl_s, sizeof(bl_s), "%.3f", controls_.blink);
            std::snprintf(gy_s, sizeof(gy_s), "%.3f", controls_.gaze_yaw);
            std::snprintf(gp_s, sizeof(gp_s), "%.3f", controls_.gaze_pitch);
            startAction("render-head", {
                "render-head",
                "--jaw-open", j_s,
                "--smile", sm_s,
                "--brow-raise", br_s,
                "--blink", bl_s,
                "--gaze-yaw", gy_s,
                "--gaze-pitch", gp_s,
            });
        }
        ui.place({box.x + 2.f * (b3 + 6.f), box.y, b3, 30.f});
        const char* hv_lbl = head_view_mode_ == 0 ? "View: 3D Render" : (head_view_mode_ == 1 ? "View: 4K UV" : "View: 3D Points");
        if (ui.button("btn_head_view", hv_lbl).clicked) {
            head_view_mode_ = (head_view_mode_ + 1) % 3;
        }
    } else if (selected_tab_ == 3) {
        const auto checked = catalog_.checkedArraysPaths();
        const float b4 = std::min(138.f, (box.w - 18.f) / 4.f);
        char tlbl[64];
        if (!checked.empty()) {
            std::snprintf(tlbl, sizeof(tlbl), "Train All (+%zu)", checked.size());
        } else {
            std::snprintf(tlbl, sizeof(tlbl), "Train FitNet (All)");
        }
        ui.place({box.x, box.y, b4, 30.f});
        if (ui.button("btn_train_nn", tlbl).clicked) {
            std::vector<std::string> args = {"train-nn", "--all", "--steps", "40"};
            if (!checked.empty()) {
                args.push_back("--arrays");
                for (const auto& p : checked) args.push_back(p);
            }
            startAction("train-nn", args);
        }
        ui.place({box.x + (b4 + 6.f), box.y, b4, 30.f});
        if (ui.button("btn_train_mg", "Train MotionGen").clicked) {
            startAction("gen-motion", {
                "gen-motion", "--train-all", "--train-steps", "120",
                "--frames", "60", "--out", preview_json_path_,
            });
        }
        ui.place({box.x + 2.f * (b4 + 6.f), box.y, b4, 30.f});
        if (ui.button("btn_infer_nn", "Infer FitNet").clicked && sel != nullptr && !sel->arrays_path.empty()) {
            startAction("infer-nn", {"infer-nn", "--arrays", sel->arrays_path, "--out", preview_json_path_});
        }
        ui.place({box.x + 3.f * (b4 + 6.f), box.y, b4, 30.f});
        if (ui.button("btn_cmp_st", "Compare ST/1").clicked && sel != nullptr && !sel->arrays_path.empty()) {
            startAction("export-preview", {
                "export-preview",
                "--arrays", sel->arrays_path,
                "--avatar", currentAvatarId(),
                "--out", preview_json_path_,
            });
        }
    } else if (selected_tab_ == 4) {
        const float b4 = std::min(132.f, (box.w - 18.f) / 4.f);
        ui.place({box.x, box.y, b4, 30.f});
        if (ui.button("btn_gen_motion", "Gen Neural").clicked) {
            char ws[16], al[16], ar[16];
            std::snprintf(ws, sizeof(ws), "%.2f", controls_.walk_speed);
            std::snprintf(al, sizeof(al), "%.2f", controls_.arm_l_lift);
            std::snprintf(ar, sizeof(ar), "%.2f", controls_.arm_r_lift);
            startAction("gen-motion", {
                "gen-motion",
                "--walk-speed", ws,
                "--arm-l", al,
                "--arm-r", ar,
                "--frames", "60",
                "--out", preview_json_path_,
            });
        }
        ui.place({box.x + (b4 + 6.f), box.y, b4, 30.f});
        if (ui.button("btn_run_beh", "Studio Cue").clicked) {
            std::vector<std::string> args = {
                "run-behavior",
                "--program", resolveOutPath(config_.repo_root, "examples/behaviors/studio_welcome.json"),
                "--out", preview_json_path_,
            };
            if (sel != nullptr && !sel->arrays_path.empty()) {
                args.push_back("--clip");
                args.push_back(sel->arrays_path);
            }
            startAction("run-behavior", args);
        }
        ui.place({box.x + 2.f * (b4 + 6.f), box.y, b4, 30.f});
        if (ui.button("btn_rt_demo", "RT Demo").clicked) {
            startAction("runtime-demo", {"runtime-demo", "--frames", "60"});
        }
        ui.place({box.x + 3.f * (b4 + 6.f), box.y, b4, 30.f});
        if (ui.button("btn_export_mp4", "Export MP4").clicked) {
            std::vector<std::string> args = {"export-video", "--avatar", currentAvatarId()};
            if (sel != nullptr && !sel->arrays_path.empty()) {
                args.push_back("--arrays");
                args.push_back(sel->arrays_path);
            }
            startAction("export-video", args);
        }
    }
}

void AvatarOneApp::applyCameraPreset(int preset) {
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

void AvatarOneApp::drawPlaybackBar(Ui& ui, Box box) {
    float y = box.y;
    const float half_w = (box.w - 10.f) * 0.5f;
    // Row 0: clean 2-column camera orbit matrix (labels above bars -> never overflows right edge)
    drawMatrixSlider(ui, "sl_cam_yaw", "Camera Yaw (deg)", controls_.cam_yaw_deg,
                     SliderSpec{-180.f, 180.f, 12.f, "%.0f"}, {box.x, y, half_w, 38.f});
    drawMatrixSlider(ui, "sl_cam_pitch", "Camera Pitch (deg)", controls_.cam_pitch_deg,
                     SliderSpec{-45.f, 45.f, -6.f, "%.0f"}, {box.x + half_w + 10.f, y, half_w, 38.f});
    y += 42.f;

    // Row 1: 7-button equal-width matrix (Play/Pause, Loop, Cam preset, Ragdoll, Outline, Texture, Video)
    const float bw = (box.w - 24.f) / 7.f;
    ui.place({box.x, y, bw, 24.f});
    if (ui.button("btn_play_pause", playback_.playing ? "Pause" : "Play").clicked) {
        playback_.playing = !playback_.playing;
    }
    ui.place({box.x + (bw + 4.f), y, bw, 24.f});
    if (ui.button("btn_loop", playback_.loop ? "Loop" : "Once").clicked) {
        playback_.loop = !playback_.loop;
    }
    static constexpr const char* kCamLabels[3] = {"Full", "Upper", "Face"};
    ui.place({box.x + 2.f * (bw + 4.f), y, bw, 24.f});
    if (ui.button("btn_cam_preset", kCamLabels[camera_preset_]).clicked) {
        applyCameraPreset(camera_preset_ + 1);
    }
    ui.place({box.x + 3.f * (bw + 4.f), y, bw, 24.f});
    if (ui.button("btn_vm_rag", "Ragdoll").clicked) {
        view_mode_ = ViewMode::Ragdoll;
        show_capsules_ = true;
        show_video_compare_ = false;
    }
    ui.place({box.x + 4.f * (bw + 4.f), y, bw, 24.f});
    if (ui.button("btn_vm_out", "Outline").clicked) {
        view_mode_ = ViewMode::Outline;
        show_video_compare_ = true;
        controls_.treadmill_mode = false;
        controls_.cam_yaw_deg = 0.0f;
        controls_.cam_pitch_deg = 0.0f;
    }
    ui.place({box.x + 5.f * (bw + 4.f), y, bw, 24.f});
    if (ui.button("btn_vm_tex", "Texture").clicked) {
        view_mode_ = ViewMode::Textured;
        show_video_compare_ = false;
    }
    ui.place({box.x + 6.f * (bw + 4.f), y, bw, 24.f});
    if (ui.button("btn_vm_vid", "Video").clicked) {
        view_mode_ = ViewMode::VideoCompare;
        show_capsules_ = true;
        show_video_compare_ = true;
        controls_.treadmill_mode = false;
        controls_.cam_yaw_deg = 0.0f;
        controls_.cam_pitch_deg = 0.0f;
    }
    y += 28.f;

    // Row 2: Timeline scrub slider with label above bar
    if (!preview_clip_.empty() && preview_clip_.frameCount() > 1) {
        char tlbl[64];
        std::snprintf(tlbl, sizeof(tlbl), "Timeline (frame %d / %d, %.1f fps)",
                      playback_.frame_index, preview_clip_.frameCount() - 1, preview_clip_.fps);
        float f_val = static_cast<float>(playback_.frame_index);
        const float f_max = static_cast<float>(preview_clip_.frameCount() - 1);
        if (drawMatrixSlider(ui, "sl_timeline", tlbl, f_val, SliderSpec{0.f, f_max, 0.f, "%.0f"}, {box.x, y, box.w, 38.f})) {
            playback_.playing = false;
            playback_.setFrame(static_cast<int>(std::lround(f_val)), preview_clip_);
        }
    }
}

void AvatarOneApp::drawFitDiffAndTrainingCard(Ui& ui, Box box, const WorkflowState& snap, bool busy) {
    using ithaca::view::Canvas;
    using ithaca::view::Ink;
    using ithaca::view::Vec;

    Canvas& c = ui.canvas("fit_diff_train_card", box);
    c.rect(box, Ink::Panel, 6.f);
    c.frame(box, Ink::LineSoft, 6.f, 1.f);

    const float pad = 10.f;
    float y = box.y + pad;
    const float w = box.w - 2.f * pad;

    // 1) Fit Difference (current frame vs clip average + Before -> After delta)
    float cur_iou = preview_clip_.mean_iou_pct;
    float cur_kp = preview_clip_.mean_kp_err_px;
    if (!preview_clip_.empty()) {
        const int idx = std::clamp(playback_.frame_index, 0, preview_clip_.frameCount() - 1);
        const auto& fr = preview_clip_.frames[static_cast<size_t>(idx)];
        if (fr.iou_pct > 0.0f) cur_iou = fr.iou_pct;
        if (fr.kp_err_px > 0.0f) cur_kp = fr.kp_err_px;
    }

    char fit_hdr[160];
    if (has_prev_fit_metrics_) {
        const float d_iou = preview_clip_.mean_iou_pct - prev_iou_pct_;
        const float d_kp = preview_clip_.mean_kp_err_px - prev_kp_err_px_;
        std::snprintf(fit_hdr, sizeof(fit_hdr),
                      "Fit Diff [%s]  IoU %.1f%% (%+.1f%%) | kp %.1fpx (%+.1f) | coll %.1fmm | foot %.1fmm",
                      preview_clip_.solver.empty() ? "none" : preview_clip_.solver.c_str(),
                      cur_iou, d_iou, cur_kp, d_kp,
                      preview_clip_.collision_mm, preview_clip_.footprint_err_mm);
    } else {
        std::snprintf(fit_hdr, sizeof(fit_hdr),
                      "Fit Diff [%s]  IoU %.1f%% (avg %.1f%%) | kp %.1fpx | coll %.1fmm | foot %.1fmm",
                      preview_clip_.solver.empty() ? "none" : preview_clip_.solver.c_str(),
                      cur_iou, preview_clip_.mean_iou_pct, cur_kp,
                      preview_clip_.collision_mm, preview_clip_.footprint_err_mm);
    }
    ui.place({box.x + pad, y, w, 18.f});
    ui.text(fit_hdr);
    y += 22.f;

    // Visual IoU accuracy bar + KP error bar side-by-side
    const float bar_w = (w - 12.f) * 0.5f;
    const float bar_h = 10.f;
    const Box iou_bg{box.x + pad, y, bar_w, bar_h};
    c.rect(iou_bg, Ink::Trough, 4.f);
    const float iou_frac = std::clamp(cur_iou / 100.0f, 0.0f, 1.0f);
    const Ink iou_ink = (cur_iou >= 75.0f) ? Ink::Sage : (cur_iou >= 55.0f ? Ink::Apricot : Ink::Rose);
    if (iou_frac > 0.01f) {
        c.rect({iou_bg.x, iou_bg.y, bar_w * iou_frac, bar_h}, iou_ink, 4.f);
    }

    const Box kp_bg{box.x + pad + bar_w + 12.f, y, bar_w, bar_h};
    c.rect(kp_bg, Ink::Trough, 4.f);
    // Lower kp error is better (0px = 100% green, 25px+ = low rose)
    const float kp_score = std::clamp(1.0f - (cur_kp / 25.0f), 0.05f, 1.0f);
    const Ink kp_ink = (cur_kp <= 5.0f) ? Ink::Sage : (cur_kp <= 12.0f ? Ink::Apricot : Ink::Rose);
    c.rect({kp_bg.x, kp_bg.y, bar_w * kp_score, bar_h}, kp_ink, 4.f);
    y += 16.f;

    // 2) Live Training Progress Bar + Loss Curve Sparkline
    const auto& tr = snap.training();
    char tr_hdr[180];
    if (tr.steps > 0 || !tr.loss_history.empty()) {
        const float l_first = tr.loss_history.empty() ? 0.0f : tr.loss_history.front();
        const float l_last = tr.loss_history.empty() ? 0.0f : tr.loss_history.back();
        std::snprintf(tr_hdr, sizeof(tr_hdr),
                      "Training [%s] %3.0f%% | step %d/%d (cumul %d, %d runs, %d clips) | loss %.4f -> %.4f",
                      busy ? "RUNNING" : "READY",
                      tr.progress * 100.0,
                      tr.step, tr.steps, tr.total_steps, tr.runs, tr.n_clips,
                      l_first, l_last);
    } else {
        std::snprintf(tr_hdr, sizeof(tr_hdr),
                      "Training [%s] %3.0f%%  %s",
                      busy ? "RUNNING" : "IDLE",
                      tr.progress * 100.0,
                      tr.active_detail.empty() ? "Ready — select workflow or Train FitNet (All)" : tr.active_detail.c_str());
    }
    ui.place({box.x + pad, y, w, 18.f});
    ui.text(tr_hdr);
    y += 20.f;

    const Box prog_bg{box.x + pad, y, w, 8.f};
    c.rect(prog_bg, Ink::Trough, 3.f);
    const float p_frac = static_cast<float>(std::clamp(tr.progress, 0.0, 1.0));
    if (p_frac > 0.005f) {
        c.rect({prog_bg.x, prog_bg.y, w * p_frac, 8.f}, busy ? Ink::Aqua : Ink::Sage, 3.f);
    }
    y += 14.f;

    // Loss curve sparkline box
    const float spark_h = std::max(28.f, (box.y + box.h - pad) - y);
    const Box spark{box.x + pad, y, w, spark_h};
    c.rect(spark, Ink::Trough, 4.f);
    c.frame(spark, Ink::LineSoft, 4.f, 1.f);
    if (tr.loss_history.size() >= 2) {
        float lo = tr.loss_history.front();
        float hi = tr.loss_history.front();
        for (float v : tr.loss_history) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        const float span = std::max(hi - lo, 1e-4f);
        const size_t n = tr.loss_history.size();
        for (size_t i = 1; i < n; ++i) {
            const float x0 = spark.x + 6.f + (spark.w - 12.f) * (static_cast<float>(i - 1) / static_cast<float>(n - 1));
            const float x1 = spark.x + 6.f + (spark.w - 12.f) * (static_cast<float>(i) / static_cast<float>(n - 1));
            const float y0 = spark.y + spark.h - 5.f - (spark.h - 10.f) * ((tr.loss_history[i - 1] - lo) / span);
            const float y1 = spark.y + spark.h - 5.f - (spark.h - 10.f) * ((tr.loss_history[i] - lo) / span);
            c.line(Vec{x0, y0}, Vec{x1, y1}, Ink::Aqua, 2.0f);
        }
    }
}

void AvatarOneApp::draw(Ui& ui) {
    const grid::Layout layout(
        ui.area().inset(12.f),
        {grid::fr(1.f)},
        {grid::px(38.f), grid::px(34.f), grid::fr(1.f), grid::px(22.f)},
        8.f);

    // Header: Brand + Repo [Branch] + Launch CWD + Save Shot
    const Box hdr = layout.row(0);
    ui.place({hdr.x, hdr.y + 4.f, 192.f, 28.f});
    ui.brand("AVATAR ONE");
    char hdr_info[320];
    std::snprintf(hdr_info, sizeof(hdr_info), "%s [%s]  |  cwd: %s",
                  repo_name_.c_str(), git_branch_.c_str(), launch_dir_.c_str());
    ui.place({hdr.x + 206.f, hdr.y + 7.f, std::max(120.f, hdr.w - 322.f), 22.f});
    ui.textFont(Font::Title, hdr_info, Ink::Text);
    ui.place({hdr.x + hdr.w - 108.f, hdr.y + 4.f, 108.f, 26.f});
    if (ui.button("btn_save_shot", "Save Shot").clicked) {
        const auto shot_path = resolveOutPath(config_.repo_root, "out/editor_shot.png");
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(shot_path).parent_path(), ec);
        services_.requestScreenshot(shot_path);
    }

    // 5-Step Studio Workflow Tabs
    const Box tab_row = layout.row(1);
    const char* tab_ids[5] = {"t_wf", "t_mot", "t_head", "t_nn", "t_beh"};
    const char* tab_names[5] = {"1. Videos", "2. NN Fitting", "3. Head & Mimic", "4. Train NN", "5. 3D Studio"};
    const float tab_w = std::min(190.f, (tab_row.w - 32.f) / 5.f);
    for (int i = 0; i < 5; ++i) {
        ui.place({tab_row.x + static_cast<float>(i) * (tab_w + 8.f), tab_row.y + 2.f, tab_w, 28.f});
        if (ui.button(tab_ids[i], tab_names[i]).clicked) {
            applyTabViewDefaults(i);
        }
    }

    // Main split: left 58% controls + clip browser + logs, right 42% real 3D player + timeline
    const Box body = layout.row(2);
    const float right_w = std::max(360.f, body.w * 0.42f);
    const Box left_col{body.x, body.y, body.w - right_w - 10.f, body.h};
    const Box right_col{body.x + left_col.w + 10.f, body.y, right_w, body.h};

    const WorkflowState snap = runner_.snapshotState();
    const bool busy = runner_.running();

    // Real clip selector bar on top of left column
    drawClipSelector(ui, {left_col.x, left_col.y + 2.f, left_col.w, 28.f}, busy);

    // Tab action buttons
    drawTabControls(ui, {left_col.x, left_col.y + 36.f, left_col.w, 34.f}, busy);

    float y = left_col.y + 74.f;
    if (selected_tab_ == 0 && !catalog_.clips.empty()) {
        // Category filter bar + multi-select + pagination controls for all available videos
        const char* f_ids[4] = {"flt_all", "flt_body", "flt_head", "flt_gest"};
        const char* f_vals[4] = {"all", "body_motion", "face_head", "gesture"};
        const char* f_lbls[4] = {"All", "Body", "Head", "Gesture"};
        for (int i = 0; i < 4; ++i) {
            ui.place({left_col.x + static_cast<float>(i) * 66.f, y, 62.f, 22.f});
            if (ui.button(f_ids[i], f_lbls[i]).clicked) {
                catalog_.category_filter = f_vals[i];
                video_page_ = 0;
            }
        }
        ui.place({left_col.x + 268.f, y, 68.f, 22.f});
        if (ui.button("btn_chk_all", "Chk All").clicked) {
            catalog_.checkAllFiltered(true);
        }
        ui.place({left_col.x + 340.f, y, 52.f, 22.f});
        if (ui.button("btn_chk_clr", "Clr").clicked) {
            catalog_.checkAllFiltered(false);
        }

        const auto filt = catalog_.filteredIndices();
        constexpr int kPerPage = 8;
        const int total_pages = std::max(1, (static_cast<int>(filt.size()) + kPerPage - 1) / kPerPage);
        video_page_ = std::clamp(video_page_, 0, total_pages - 1);

        ui.place({left_col.x + 398.f, y, 42.f, 22.f});
        if (ui.button("btn_vpg_prev", "<Pg").clicked && video_page_ > 0) {
            --video_page_;
        }
        char pglbl[32];
        std::snprintf(pglbl, sizeof(pglbl), "%d/%d", video_page_ + 1, total_pages);
        ui.place({left_col.x + 444.f, y + 2.f, 44.f, 18.f});
        ui.text(pglbl);
        ui.place({left_col.x + 490.f, y, 42.f, 22.f});
        if (ui.button("btn_vpg_next", "Pg>").clicked && video_page_ + 1 < total_pages) {
            ++video_page_;
        }
        y += 26.f;

        const int start_row = video_page_ * kPerPage;
        const int end_row = std::min<int>(static_cast<int>(filt.size()), start_row + kPerPage);
        for (int row = start_row; row < end_row; ++row) {
            const int ci = filt[static_cast<size_t>(row)];
            const auto& c = catalog_.clips[static_cast<size_t>(ci)];
            char chk_id[32];
            char cid[32];
            char clbl[180];
            std::snprintf(chk_id, sizeof(chk_id), "chk_%d", ci);
            std::snprintf(cid, sizeof(cid), "clip_row_%d", ci);
            std::snprintf(clbl, sizeof(clbl), "%s[%s] %s (%d fr, Q%.0f)",
                          ci == catalog_.selected_index ? "> " : "  ",
                          c.category.c_str(), c.name.c_str(), c.frames, c.quality_score);
            ui.place({left_col.x, y, 36.f, 22.f});
            if (ui.button(chk_id, c.checked ? "[x]" : "[ ]").clicked) {
                catalog_.toggleChecked(ci);
            }
            ui.place({left_col.x + 40.f, y, std::min(left_col.w - 40.f, 492.f), 22.f});
            if (ui.button(cid, clbl).clicked) {
                catalog_.selected_index = ci;
                controls_.clip_path = c.arrays_path;
                view_mode_ = ViewMode::VideoCompare;
                if (!busy && !c.arrays_path.empty()) {
                    startAction("export-preview", {
                        "export-preview",
                        "--arrays", c.arrays_path,
                        "--avatar", currentAvatarId(),
                        "--out", preview_json_path_,
                    });
                }
            }
            y += 24.f;
        }
        y += 6.f;
    } else if (selected_tab_ == 1 || selected_tab_ == 3) {
        drawFitDiffAndTrainingCard(ui, {left_col.x, y, left_col.w, 138.f}, snap, busy);
        y += 144.f;
    } else if (selected_tab_ == 2 && head_summary_.loaded) {
        char hbuf[220];
        std::snprintf(hbuf, sizeof(hbuf), "Head Fit [%s]: holdout_lm=%.2f px | sdf=%.2f px | flips=%d | 4K cov=%.1f%% (%d views)",
                      head_summary_.subject.c_str(), head_summary_.holdout_lm_px, head_summary_.sdf_px,
                      head_summary_.flips, head_summary_.bake_coverage * 100.0, head_summary_.n_views);
        ui.place({left_col.x, y, left_col.w, 22.f});
        ui.text(hbuf);
        y += 26.f;
    } else if (selected_tab_ == 4) {
        drawGestureController(ui, {left_col.x, y, left_col.w, 290.f}, busy);
        y += 294.f;
    }

    const size_t max_chars = static_cast<size_t>(std::max(36.f, left_col.w / 7.5f));
    // Workflow stage table
    for (const auto& st : snap.stages()) {
        if (y + 22.f > left_col.y + left_col.h - 90.f) break;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%-15s [%s] %3.0f%%  %s",
                      st.stage.c_str(), st.status.c_str(), st.progress * 100.0, st.detail.c_str());
        const std::string clipped = truncateText(buf, max_chars);
        ui.place({left_col.x, y, left_col.w, 20.f});
        ui.text(clipped.c_str());
        y += 22.f;
    }

    if (snap.hasIntent() && y + 24.f < left_col.y + left_col.h) {
        const auto& intent = snap.lastIntent();
        char ibuf[256];
        std::snprintf(ibuf, sizeof(ibuf), "Intent [%s] gesture=%s gaze=%s: %s",
                      intent.phase.c_str(), intent.gesture_hint.c_str(),
                      intent.gaze_hint.c_str(), intent.spoken_text.c_str());
        const std::string clipped = truncateText(ibuf, max_chars);
        ui.place({left_col.x, y + 2.f, left_col.w, 20.f});
        ui.text(clipped.c_str());
        y += 24.f;
    }

    // Rolling NDJSON / stderr log tail (strictly clipped to left_col width)
    y += 4.f;
    const auto& logs = snap.logLines();
    const size_t start_i = logs.size() > 7 ? logs.size() - 7 : 0;
    for (size_t i = start_i; i < logs.size() && y + 17.f < left_col.y + left_col.h; ++i) {
        const std::string clipped = truncateText(logs[i], max_chars);
        ui.place({left_col.x, y, left_col.w, 17.f});
        ui.hint(clipped.c_str());
        y += 17.f;
    }

    // Right column: matrix playback bar + interactive HW OpenGL 3D UV viewport (or 2D/Video Compare)
    syncOverlayImage();
    const float pb_h = 112.f;
    drawPlaybackBar(ui, {right_col.x, right_col.y + 2.f, right_col.w, pb_h});
    const Box preview_box{right_col.x, right_col.y + pb_h + 4.f, right_col.w, right_col.h - pb_h - 6.f};
    const bool use_hw_gl_3d =
        (selected_tab_ != 2) &&
        (view_mode_ == ViewMode::Textured) &&
        (body_mesh_layer_ != 0) &&
        !mesh_clip_.empty();

    if (use_hw_gl_3d) {
        drawViewport3D(ui, preview_box);
    } else {
        PreviewRenderOptions ropts;
        ropts.view_mode = view_mode_;
        ropts.show_capsules = show_capsules_;
        ropts.show_video_compare = show_video_compare_;
        const ithaca::view::ImageId active_head_img =
            (head_view_mode_ == 0 && head_render_id_.valid()) ? head_render_id_ : head_texture_id_;
        ropts.show_head_texture = (selected_tab_ == 2 && head_view_mode_ != 2 && active_head_img.valid());
        ropts.show_head_3d = (selected_tab_ == 2 && head_view_mode_ == 2 && head_summary_.loaded && !head_summary_.preview_points.empty());
        ropts.overlay_image_id = overlay_image_id_;
        ropts.aligned_avatar_image_id = aligned_avatar_image_id_;
        ropts.textured_image_id = textured_image_id_;
        ropts.head_texture_id = active_head_img;
        drawAvatarPreview3D(
            ui,
            preview_box,
            controls_,
            preview_clip_.empty() ? nullptr : &preview_clip_,
            &playback_,
            head_summary_.loaded ? &head_summary_ : nullptr,
            ropts);
    }

    // Status bar (includes real IoU / kp_err / collision_mm / footprint_err_mm metrics when available)
    const Box sb = layout.row(3);
    char metrics_buf[140] = "";
    if (preview_clip_.mean_iou_pct > 0.0f || preview_clip_.mean_kp_err_px > 0.0f ||
        preview_clip_.collision_mm > 0.0f || preview_clip_.footprint_err_mm > 0.0f) {
        std::snprintf(metrics_buf, sizeof(metrics_buf), " | IoU=%.1f%% kp=%.1fpx coll=%.1fmm foot=%.1fmm",
                      preview_clip_.mean_iou_pct, preview_clip_.mean_kp_err_px,
                      preview_clip_.collision_mm, preview_clip_.footprint_err_mm);
    }
    char sbuf[256];
    std::snprintf(sbuf, sizeof(sbuf), "Tab: %s | Job: %s | 3D: %s (%d fr%s) | Treadmill: %s",
                  tab_names[selected_tab_], busy ? "RUNNING" : "IDLE",
                  preview_clip_.empty() ? "procedural" : preview_clip_.source_name.c_str(),
                  preview_clip_.frameCount(),
                  metrics_buf,
                  controls_.treadmill_mode ? "ON" : "OFF");
    ui.place({sb.x, sb.y + 3.f, sb.w, 18.f});
    ui.hint(sbuf);
    (void)services_;
}

}  // namespace avatar_one::ui
