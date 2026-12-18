// @component avatar-one-ui-app
// @purpose   Real 3D AvatarOne editor over ithaca::view::Ui (real clips, 3D skeleton+face player, timeline, cues).
// @depends   avatar-one-ui-core, gui, view
#include "avatar_one/avatar_one_app.h"

#include <nlohmann/json.hpp>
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

Box drawGroupCard(Ui& ui, const char* id, const char* title, const char* subtitle, Box box) {
    Canvas& c = ui.canvas(id, box);
    c.rect(box, Ink::Panel, 6.f);
    c.frame(box, Ink::LineSoft, 6.f, 1.f);
    c.textFit({box.x + 10.f, box.y + 5.f}, title, box.w - 20.f, Ink::Aqua, Font::Label, Align::Left);
    float top_off = 25.f;
    if (subtitle != nullptr && subtitle[0] != '\0') {
        c.textFit({box.x + 10.f, box.y + 21.f}, subtitle, box.w - 20.f, Ink::Hint, Font::Label, Align::Left);
        c.line({box.x + 10.f, box.y + 37.f}, {box.x + box.w - 10.f, box.y + 37.f}, Ink::LineSoft, 1.f);
        top_off = 42.f;
    } else {
        c.line({box.x + 10.f, box.y + 22.f}, {box.x + box.w - 10.f, box.y + 22.f}, Ink::LineSoft, 1.f);
        top_off = 27.f;
    }
    return {box.x + 10.f, box.y + top_off, std::max(10.f, box.w - 20.f), std::max(10.f, box.h - top_off - 6.f)};
}

std::string actionDisplayName(const std::string& tag) {
    if (tag == "fit-motion") return "Spacetime/1 Motion Fit";
    if (tag == "infer-nn") return "FitNet Neural Inference";
    if (tag == "fit-body") return "Body Shape & Proportions Fit";
    if (tag == "bake-body") return "Body UV Texture Bake";
    if (tag == "fit-head") return "3D Head & 4K UV Fit";
    if (tag == "render-head") return "Head Mimic Render";
    if (tag == "train-nn") return "FitNet Neural Training";
    if (tag == "train-muscle-rl") return "Physics Muscle RL (20 Muscles)";
    if (tag == "gen-motion") return "MotionGen Neural Synthesis";
    if (tag == "export-preview") return "Contour & 3D Preview Build";
    if (tag == "import-video") return "Video Import & 2D/Cam Extract";
    if (tag == "scan-clips") return "Scanning Real Clips";
    if (tag == "run-behavior") return "Behavior Cue Synthesis";
    if (tag == "export-video") return "Exporting Studio MP4";
    if (tag == "export-glb") return "Exporting 3D GLB Avatar";
    return tag.empty() ? "Background Task" : tag;
}

double effectiveJobProgress(const WorkflowState& snap) {
    double p = snap.training().progress;
    for (const auto& st : snap.stages()) {
        if (st.status == "running" || st.status == "ok") {
            p = std::max(p, st.progress);
        }
    }
    return std::clamp(p, 0.0, 1.0);
}

std::string activeStageDetail(const WorkflowState& snap) {
    const auto& stages = snap.stages();
    for (auto it = stages.rbegin(); it != stages.rend(); ++it) {
        if (it->status == "running" && !it->detail.empty()) {
            return it->stage + " — " + it->detail;
        }
    }
    if (!snap.training().active_detail.empty()) {
        return snap.training().active_detail;
    }
    if (!stages.empty() && !stages.back().detail.empty()) {
        return stages.back().stage + " — " + stages.back().detail;
    }
    return "Processing pipeline stage...";
}

std::string computePipelineFingerprint(const std::string& repo_root) {
    static constexpr const char* kFiles[5] = {
        "python/src/avatar_one/sdk/nn/refine.py",
        "python/src/avatar_one/sdk/nn/infer.py",
        "python/src/avatar_one/sdk/nn/masks.py",
        "python/src/avatar_one/sdk/fit/contour_slices.py",
        "python/src/avatar_one/sdk/runtime/preview.py",
    };
    const std::filesystem::path root = repo_root.empty() ? std::filesystem::current_path() : std::filesystem::path(repo_root);
    uint64_t h = 14695981039346656037ULL;
    constexpr uint64_t kPrime = 1099511628211ULL;
    for (const char* rel : kFiles) {
        std::ifstream ifs(root / rel, std::ios::binary);
        if (ifs) {
            char buf[8192];
            while (ifs.read(buf, sizeof(buf)) || ifs.gcount() > 0) {
                const std::streamsize n = ifs.gcount();
                for (std::streamsize i = 0; i < n; ++i) {
                    h ^= static_cast<unsigned char>(buf[i]);
                    h *= kPrime;
                }
            }
        }
        h ^= 0xFFULL;
        h *= kPrime;
    }
    std::error_code ec;
    const auto ckpt = root / "data/derived/editor/fitnet_teacher.pt";
    if (std::filesystem::is_regular_file(ckpt, ec)) {
        const std::string sz = std::to_string(std::filesystem::file_size(ckpt, ec));
        for (char ch : sz) {
            h ^= static_cast<unsigned char>(ch);
            h *= kPrime;
        }
    }
    char out[24];
    std::snprintf(out, sizeof(out), "%016llx", static_cast<unsigned long long>(h));
    return std::string(out);
}

}  // namespace

AvatarOneApp::AvatarOneApp(ithaca::gui::AppServices& services, WorkflowConfig config, bool enable_head)
    : services_(services),
      config_(config),
      runner_(std::move(config)),
      head_mod_(createHeadModule(config_.repo_root, enable_head)),
      ctl_(resolveOutPath(config_.repo_root, "data/derived/editor/ctl.ndjson"),
           resolveOutPath(config_.repo_root, "data/derived/editor/ctl_state.json")) {
    clips_index_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/clips_index.json");
    preview_json_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/preview_frames.json");
    gestures_json_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/body/gestures.json");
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
        pipeline_hash_ = computePipelineFingerprint(rp.string());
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
    if (live_iter_image_id_.valid()) {
        services_.images().release(live_iter_image_id_);
        live_iter_image_id_ = {};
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
        body_base_style_ = st;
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
            aux_base_styles_[li] = ast;
        }
    }

    head_expr_.clear();
    if (!mesh_clip_.headExprBin().empty() && std::filesystem::exists(mesh_clip_.headExprBin(), ec)) {
        (void)head_expr_.load(mesh_clip_.headExprBin());
        last_expr_jaw_ = -1.0f;  // force immediate expression upload on next draw
    }
    style_dirty_ = true;
    applySceneModeStyles();
}

std::string AvatarOneApp::clipCachePreviewPath(const ClipEntry& entry) const {
    std::string raw = entry.id.empty() ? entry.name : entry.id;
    raw += "_";
    raw += currentAvatarId();
    std::string safe;
    safe.reserve(raw.size());
    for (char ch : raw) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '-' || ch == '_') {
            safe.push_back(ch);
        } else {
            safe.push_back('_');
        }
    }
    if (safe.empty()) safe = "clip";
    return resolveOutPath(config_.repo_root, "data/derived/editor/cache/" + safe + "/preview.json");
}

void AvatarOneApp::clearActivePreview() {
    preview_clip_ = PreviewClip{};
    mesh_clip_.clear();
    if (viewport_3d_ && body_mesh_layer_ != 0) {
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
    if (overlay_image_id_.valid()) {
        services_.images().release(overlay_image_id_);
        overlay_image_id_ = {};
    }
    if (aligned_avatar_image_id_.valid()) {
        services_.images().release(aligned_avatar_image_id_);
        aligned_avatar_image_id_ = {};
    }
    if (textured_image_id_.valid()) {
        services_.images().release(textured_image_id_);
        textured_image_id_ = {};
    }
    loaded_overlay_path_.clear();
    loaded_aligned_path_.clear();
    loaded_textured_path_.clear();
    last_uploaded_mesh_frame_ = -1;
    has_preview_mtime_ = false;
    has_mesh_bin_mtime_ = false;
    style_dirty_ = true;
}

bool AvatarOneApp::isClipCacheFresh(const ClipEntry& c) const {
    const std::string cache_json = clipCachePreviewPath(c);
    const std::filesystem::path cache_dir = std::filesystem::path(cache_json).parent_path();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(cache_json, ec) ||
        !std::filesystem::is_regular_file(cache_dir / "preview_mesh.bin", ec)) {
        return false;
    }
    try {
        std::ifstream ifs(cache_json);
        if (!ifs) return false;
        const auto j = nlohmann::json::parse(ifs, nullptr, false);
        if (j.is_discarded() || !j.is_object()) return false;
        const std::string h = j.value("pipeline_hash", std::string{});
        if (h.empty() || h != pipeline_hash_) return false;
        if (!c.video_path.empty() && std::filesystem::is_regular_file(c.video_path, ec)) {
            if (!j.value("has_video_overlay", false)) return false;
            if (!std::filesystem::is_directory(cache_dir / "aligned_frames", ec)) return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

void AvatarOneApp::enqueueStaleClips() {
    stale_recompute_queue_.clear();
    const int n = static_cast<int>(catalog_.clips.size());
    if (n <= 0) return;
    const int sel = std::clamp(catalog_.selected_index, 0, n - 1);
    if (!catalog_.clips[static_cast<size_t>(sel)].arrays_path.empty() &&
        !isClipCacheFresh(catalog_.clips[static_cast<size_t>(sel)])) {
        stale_recompute_queue_.push_back(sel);
        // Nikdy nezobrazovat zastaralý segment pro aktivní klip
        loading_clip_label_ = catalog_.clips[static_cast<size_t>(sel)].name;
        clearActivePreview();
    }
    for (int i = 0; i < n; ++i) {
        if (i == sel) continue;
        const auto& c = catalog_.clips[static_cast<size_t>(i)];
        if (!c.arrays_path.empty() && !isClipCacheFresh(c)) {
            stale_recompute_queue_.push_back(i);
        }
    }
}

void AvatarOneApp::pumpStaleRecomputeQueue() {
    if (runner_.running() || stale_recompute_queue_.empty()) return;
    while (!stale_recompute_queue_.empty()) {
        const int idx = stale_recompute_queue_.front();
        stale_recompute_queue_.pop_front();
        if (idx < 0 || idx >= static_cast<int>(catalog_.clips.size())) continue;
        const auto& c = catalog_.clips[static_cast<size_t>(idx)];
        if (c.arrays_path.empty() || isClipCacheFresh(c)) continue;

        const std::string cache_json = clipCachePreviewPath(c);
        const std::filesystem::path cache_dir = std::filesystem::path(cache_json).parent_path();
        active_recompute_clip_idx_ = idx;
        if (idx == catalog_.selected_index) {
            preview_json_path_ = cache_json;
            preview_mesh_bin_path_ = (cache_dir / "preview_mesh.bin").string();
            preview_mesh_json_path_ = (cache_dir / "preview_mesh.json").string();
            loading_clip_label_ = c.name;
            clearActivePreview();
        }
        std::vector<std::string> args = {
            "infer-nn",
            "--arrays", c.arrays_path,
            "--refine", "50",
            "--out", cache_json,
        };
        if (!c.video_path.empty()) {
            args.push_back("--video");
            args.push_back(c.video_path);
        }
        startAction("infer-nn", args);
        return;
    }
}

void AvatarOneApp::selectClipEntry(int idx, bool busy, bool force_rebuild) {
    if (idx < 0 || idx >= static_cast<int>(catalog_.clips.size())) return;
    catalog_.selected_index = idx;
    const auto& c = catalog_.clips[static_cast<size_t>(idx)];
    controls_.clip_path = c.arrays_path;

    const std::string cache_json = clipCachePreviewPath(c);
    const std::filesystem::path cache_dir = std::filesystem::path(cache_json).parent_path();
    preview_json_path_ = cache_json;
    preview_mesh_bin_path_ = (cache_dir / "preview_mesh.bin").string();
    preview_mesh_json_path_ = (cache_dir / "preview_mesh.json").string();

    const bool cache_valid = !force_rebuild && isClipCacheFresh(c);
    if (cache_valid) {
        // Instant per-clip cache hit (<50ms, verified pipeline_hash + 3D mesh + video/contour overlay)
        loading_clip_label_.clear();
        clearActivePreview();
        reloadOutputsFromDisk();
        reloadMesh3DFromDisk();
        return;
    }

    if (!c.arrays_path.empty()) {
        // Clear old preview immediately so stale video from previous clip is NEVER shown
        loading_clip_label_ = c.name;
        clearActivePreview();
        if (!busy) {
            active_recompute_clip_idx_ = idx;
            std::vector<std::string> args = {
                "infer-nn",
                "--arrays", c.arrays_path,
                "--refine", "50",
                "--out", preview_json_path_,
            };
            if (!c.video_path.empty()) {
                args.push_back("--video");
                args.push_back(c.video_path);
            }
            startAction("infer-nn", args);
        } else {
            // Prioritně zařadit na začátek fronty přepočtů
            stale_recompute_queue_.push_front(idx);
        }
    }
}

void AvatarOneApp::applySceneModeStyles() {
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

    if (view_mode_ == ViewMode::Wireframe) {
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
    } else if (view_mode_ == ViewMode::Textured) {
        viewport_3d_->setVisible(body_mesh_layer_, true);
        viewport_3d_->setStyle(body_mesh_layer_, body_base_style_);
        for (size_t li = 0; li < aux_layers_.size(); ++li) {
            if (aux_layers_[li].layer_id == 0) continue;
            viewport_3d_->setVisible(aux_layers_[li].layer_id, true);
            viewport_3d_->setStyle(aux_layers_[li].layer_id, aux_base_styles_[li]);
        }
    } else if (view_mode_ == ViewMode::Contour) {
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

    applied_style_mode_ = view_mode_;
    style_dirty_ = false;
}

void AvatarOneApp::drawViewport3D(Ui& ui, Box box) {
    if (!viewport_3d_ || body_mesh_layer_ == 0 || mesh_clip_.empty()) return;

    if (style_dirty_ || applied_style_mode_ != view_mode_) {
        applySceneModeStyles();
    }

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
    const bool show_analytics = (view_mode_ == ViewMode::Wireframe || view_mode_ == ViewMode::Contour);
    const float grid_alpha = (view_mode_ == ViewMode::JustMeshes) ? 0.25f : 0.55f;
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
    std::vector<size_t> line_offsets;
    std::vector<size_t> line_counts;
    line_offsets.reserve(static_cast<size_t>((2 * kHalf + 1) * 2) + preview_clip_.joint_splines.size() + preview_clip_.edges.size());
    line_counts.reserve(static_cast<size_t>((2 * kHalf + 1) * 2) + preview_clip_.joint_splines.size() + preview_clip_.edges.size());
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
    if (show_analytics && !preview_clip_.empty() && !preview_clip_.edges.empty()) {
        const int p_idx = std::clamp(playback_.frame_index, 0, preview_clip_.frameCount() - 1);
        const auto& pfr = preview_clip_.frames[static_cast<size_t>(p_idx)];
        float shift_x = 0.0f, shift_z = 0.0f;
        if (controls_.treadmill_mode) {
            mesh_clip_.frameCenterXZ(fidx, shift_x, shift_z);
        }
        const ithaca::view::Rgba bone_col = (view_mode_ == ViewMode::Wireframe)
                                                ? ithaca::view::Rgba{0.98f, 0.80f, 0.28f, 0.92f}
                                                : ithaca::view::Rgba{0.28f, 0.96f, 0.62f, 0.85f};
        for (const auto& e : preview_clip_.edges) {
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
    if (show_analytics && !preview_clip_.joint_splines.empty()) {
        float shift_x = 0.0f, shift_z = 0.0f;
        if (controls_.treadmill_mode) {
            mesh_clip_.frameCenterXZ(fidx, shift_x, shift_z);
        }
        for (size_t si = 0; si < preview_clip_.joint_splines.size(); ++si) {
            const auto& sp = preview_clip_.joint_splines[si];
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
    if (show_analytics && !preview_clip_.footprints.empty()) {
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
    if (runner_.running()) {
        drawViewportComputingBadge(viewport_3d_->overlay(), box, runner_.snapshotState(), true);
    }
}

void AvatarOneApp::drawViewportComputingBadge(Canvas* ov, Box vp_box, const WorkflowState& snap, bool busy) {
    if (!ov || !busy) return;
    const double elapsed = std::max(0.0, last_time_ - job_start_time_);
    const double prog = effectiveJobProgress(snap);
    char txt[160];
    if (prog > 0.01) {
        std::snprintf(txt, sizeof(txt), "COMPUTING: %s (%3.0f%% · %.1fs)",
                      active_action_label_.c_str(), prog * 100.0, elapsed);
    } else {
        std::snprintf(txt, sizeof(txt), "COMPUTING: %s (%.1fs)",
                      active_action_label_.c_str(), elapsed);
    }
    const float pill_w = std::min(vp_box.w - 24.f, std::max(210.f, ov->textWidth(txt, Font::Label) + 42.f));
    const Box pill{vp_box.x + vp_box.w - pill_w - 10.f, vp_box.y + 10.f, pill_w, 28.f};
    ov->glow(pill, Paint(Ink::Apricot, 0.35f), 8.f, 0.55f);
    ov->rect(pill, Paint(Ink::Panel, 0.92f), 14.f);
    ov->frame(pill, Ink::Apricot, 14.f, 1.5f);
    const float t = static_cast<float>(last_time_);
    const float a0 = t * 5.0f;
    ov->arc({pill.x + 16.f, pill.y + 14.f}, 6.5f, a0, a0 + 4.3f, Ink::Apricot, 2.2f);
    ov->textFit({pill.x + 28.f, pill.y + 7.f}, txt, pill_w - 36.f, Ink::Text, Font::Label, Align::Left);
}

void AvatarOneApp::syncOverlayImage() {
    std::string want_overlay;
    std::string want_aligned;
    std::string want_textured;
    if (!preview_clip_.empty()) {
        const int idx = std::clamp(playback_.frame_index, 0, preview_clip_.frameCount() - 1);
        const auto& fr = preview_clip_.frames[static_cast<size_t>(idx)];
        if (!fr.overlay_image.empty()) {
            const std::filesystem::path p(fr.overlay_image);
            want_overlay = p.is_absolute() ? fr.overlay_image : resolveOutPath(config_.repo_root, fr.overlay_image);
        }
        if (view_mode_ == ViewMode::Contour && !fr.aligned_avatar_image.empty()) {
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

    if (selected_tab_ == 3 && std::filesystem::exists(head_texture_path_) && loaded_head_tex_path_ != head_texture_path_) {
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
    if (selected_tab_ == 3 && std::filesystem::exists(head_render_path_) && loaded_head_render_path_ != head_render_path_) {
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
    if (catalog_.selected() != nullptr) {
        selectClipEntry(catalog_.selected_index, busy);
    }
}

void AvatarOneApp::startAction(const std::string& tag, const std::vector<std::string>& args) {
    if (runner_.running()) return;
    clearLiveIterSnapshot();
    active_action_tag_ = tag;
    active_action_label_ = actionDisplayName(tag);
    active_job_step_ = selected_tab_;
    job_start_time_ = last_time_;
    last_failed_tag_.clear();
    if (tag == "infer-nn") {
        std::string out_arg;
        std::string arrays_arg;
        for (size_t i = 0; i + 1 < args.size(); ++i) {
            if (args[i] == "--out") {
                out_arg = args[i + 1];
            } else if (args[i] == "--arrays") {
                arrays_arg = args[i + 1];
            }
        }
        if (active_recompute_clip_idx_ >= 0 &&
            active_recompute_clip_idx_ < static_cast<int>(catalog_.clips.size())) {
            live_iter_clip_ = catalog_.clips[static_cast<size_t>(active_recompute_clip_idx_)].name;
        } else if (!arrays_arg.empty()) {
            live_iter_clip_ = std::filesystem::path(arrays_arg).stem().string();
        }
        live_iter_phase_ = "Initializing";
        const std::filesystem::path out_p = out_arg.empty()
            ? std::filesystem::path(preview_json_path_)
            : std::filesystem::path(out_arg);
        live_iter_dir_ = out_p.parent_path().string();
        std::error_code ec;
        std::filesystem::remove(std::filesystem::path(live_iter_dir_) / "live_iter.json", ec);
        std::filesystem::remove(std::filesystem::path(live_iter_dir_) / "live_iter.png", ec);
    }
    (void)runner_.startAsync(args);
    was_running_ = runner_.running();
}

void AvatarOneApp::reloadOutputsFromDisk() {
    // Invalidate cached frame & head texture paths so newly written files at the same path reload immediately
    loaded_overlay_path_.clear();
    loaded_aligned_path_.clear();
    loaded_textured_path_.clear();
    loaded_head_tex_path_.clear();
    loaded_head_render_path_.clear();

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
    const std::array<std::string, 3> gesture_candidates = {
        gestures_json_path_,
        resolveOutPath(config_.repo_root, "data/derived/editor/gestures.json"),
        resolveOutPath(config_.repo_root, "out/gestures.json"),
    };
    for (const auto& gp : gesture_candidates) {
        if (std::filesystem::exists(gp) && gestures_.loadFromFile(gp)) {
            break;
        }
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

void AvatarOneApp::clearLiveIterSnapshot() {
    if (live_iter_image_id_.valid()) {
        services_.images().release(live_iter_image_id_);
        live_iter_image_id_ = {};
    }
    live_iter_dir_.clear();
    has_live_iter_mtime_ = false;
    live_iter_phase_.clear();
    live_iter_clip_.clear();
    live_iter_step_ = 0;
    live_iter_total_ = 0;
    live_iter_progress_ = 0.0f;
    live_iter_iou_ = 0.0f;
    live_iter_kp_err_ = 0.0f;
    live_iter_seq_ = 0;
}

void AvatarOneApp::pollLiveIterSnapshot() {
    if (!runner_.running() || active_action_tag_ != "infer-nn" || live_iter_dir_.empty()) {
        return;
    }
    std::error_code ec;
    const std::filesystem::path meta_p = std::filesystem::path(live_iter_dir_) / "live_iter.json";
    if (!std::filesystem::exists(meta_p, ec)) {
        return;
    }
    const auto mt = std::filesystem::last_write_time(meta_p, ec);
    if (ec || (has_live_iter_mtime_ && mt == live_iter_mtime_)) {
        return;
    }
    try {
        std::ifstream f(meta_p);
        if (!f.is_open()) return;
        const auto j = nlohmann::json::parse(f);
        if (!j.is_object()) return;
        const int seq = j.value("seq", 0);
        if (seq <= 0 || seq == live_iter_seq_) return;
        const std::string img_path = j.value("image_path", (std::filesystem::path(live_iter_dir_) / "live_iter.png").string());
        if (!std::filesystem::exists(img_path, ec)) return;
        // Double-buffered swap: load new texture first so a transient read error never flashes empty
        auto res = services_.images().load(img_path);
        if (!res.ok()) return;
        if (live_iter_image_id_.valid()) {
            services_.images().release(live_iter_image_id_);
        }
        live_iter_image_id_ = res.value();
        live_iter_mtime_ = mt;
        has_live_iter_mtime_ = true;
        live_iter_seq_ = seq;
        live_iter_phase_ = j.value("phase", std::string{});
        live_iter_clip_ = j.value("clip_label", std::string{});
        live_iter_step_ = j.value("step", 0);
        live_iter_total_ = j.value("total_steps", 0);
        live_iter_progress_ = j.value("progress", 0.0f);
        live_iter_iou_ = j.value("iou_pct", 0.0f);
        live_iter_kp_err_ = j.value("kp_err_px", 0.0f);
    } catch (...) {
        // Ignore transient partial read
    }
}

void AvatarOneApp::checkDiskAutoReload() {
    pollLiveIterSnapshot();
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
    selected_tab_ = std::clamp(tab, 0, 5);
    if (selected_tab_ == 5) {
        // 6. 3D Studio: enable treadmill convenience; preserve user's selected Scene Mode
        controls_.treadmill_mode = true;
    }
}

void AvatarOneApp::onJobFinished() {
    const WorkflowState snap = runner_.snapshotState();
    const int exit_code = runner_.lastExitCode();
    job_done_time_ = last_time_;
    last_job_duration_ = std::max(0.0, last_time_ - job_start_time_);
    last_done_label_ = active_action_label_.empty() ? active_action_tag_ : active_action_label_;
    active_job_step_ = -1;
    if (exit_code != 0) {
        last_failed_tag_ = active_action_tag_;
    } else {
        last_failed_tag_.clear();
    }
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
        enqueueStaleClips();
        if (const ClipEntry* sel = catalog_.selected(); sel != nullptr && isClipCacheFresh(*sel)) {
            selectClipEntry(catalog_.selected_index, /*busy=*/false);
        }
    } else if (active_action_tag_ == "export-preview" ||
               active_action_tag_ == "fit-motion" ||
               active_action_tag_ == "fit-body" ||
               active_action_tag_ == "bake-body" ||
               active_action_tag_ == "run-behavior" ||
               active_action_tag_ == "infer-nn" ||
               active_action_tag_ == "gen-motion" ||
               active_action_tag_ == "train-muscle-rl" ||
               active_action_tag_ == "import-video" ||
               active_action_tag_ == "fit-head" ||
               active_action_tag_ == "render-head") {
        const bool is_bg_other_clip =
            (active_action_tag_ == "infer-nn") &&
            (active_recompute_clip_idx_ >= 0) &&
            (active_recompute_clip_idx_ != catalog_.selected_index);
        active_recompute_clip_idx_ = -1;
        if (!is_bg_other_clip) {
            loading_clip_label_.clear();
            loaded_overlay_path_.clear();
            loaded_aligned_path_.clear();
            loaded_textured_path_.clear();
            loaded_head_tex_path_.clear();
            loaded_head_render_path_.clear();
            reloadOutputsFromDisk();
            reloadMesh3DFromDisk();
        }
    }
    clearLiveIterSnapshot();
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
        if (c.cmd == "tab" && c.tab_index >= 0 && c.tab_index < 6) {
            applyTabViewDefaults(c.tab_index);
        } else if (c.cmd == "select_clip" && !c.id.empty()) {
            for (int i = 0; i < static_cast<int>(catalog_.clips.size()); ++i) {
                const auto& entry = catalog_.clips[static_cast<size_t>(i)];
                if (entry.id == c.id || entry.name == c.id) {
                    selectClipEntry(i, runner_.running());
                    break;
                }
            }
        } else if (c.cmd == "view_mode") {
            ViewMode parsed;
            if (parseViewMode(c.mode, parsed)) {
                view_mode_ = parsed;
                style_dirty_ = true;
                show_video_compare_ = (view_mode_ == ViewMode::Contour);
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
                if (c.id == "fit-motion") {
                    args.push_back("--in-place");
                }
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
    if (!running_now && !stale_recompute_queue_.empty()) {
        pumpStaleRecomputeQueue();
        was_running_ = runner_.running();
    }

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
    const double reload_interval = (runner_.running() && active_action_tag_ == "infer-nn") ? 0.15 : 0.40;
    if (frame.time - last_mtime_check_time_ >= reload_interval) {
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
        const int n = static_cast<int>(catalog_.clips.size());
        const int prev_idx = (catalog_.selected_index <= 0) ? (n - 1) : (catalog_.selected_index - 1);
        selectClipEntry(prev_idx, busy);
    }
    ui.place({rx + 60.f, box.y, 56.f, 26.f});
    if (ui.button("btn_clip_next", "Next >").clicked && !catalog_.clips.empty()) {
        const int n = static_cast<int>(catalog_.clips.size());
        const int next_idx = (catalog_.selected_index + 1) % n;
        selectClipEntry(next_idx, busy);
    }
    char av_lbl[32];
    std::snprintf(av_lbl, sizeof(av_lbl), "Av: %s", currentAvatarId() + 7);
    ui.place({rx + 120.f, box.y, 82.f, 26.f});
    if (ui.button("btn_cycle_avatar", av_lbl).clicked) {
        cycleAvatar(busy);
    }
    ui.place({rx + 206.f, box.y, 174.f, 26.f});
    if (ui.button("btn_load_3d", "Rebuild Fit").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        selectClipEntry(catalog_.selected_index, busy, /*force_rebuild=*/true);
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

void AvatarOneApp::drawStepVideo(Ui& ui, Box box, bool busy) {
    // Card 1: Add / Scan source videos
    const Box c1 = drawGroupCard(
        ui, "card_src_videos",
        "1. Přidat nebo najít zdrojová videa",
        "Vyber MP4/MOV z disku (spustí extrakci) nebo naskenuj složku data/. Další krok -> 2. Contours.",
        {box.x, box.y, box.w, 104.f});
    const float b4 = std::min(156.f, (c1.w - 18.f) / 4.f);
    ui.place({c1.x, c1.y, b4, 24.f});
    if (ui.button("btn_import_vid", "+ Add Video").clicked && !busy && import_dialog_id_ == 0) {
        import_dialog_id_ = services_.dialogs().openFile(
            {{"Videos", "mp4;mov;mkv;avi"}},
            resolveOutPath(config_.repo_root, "data/raw"),
            false);
    }
    ui.place({c1.x + (b4 + 6.f), c1.y, b4, 24.f});
    if (ui.button("btn_scan_clips", "Scan Videos").clicked && !busy) {
        startAction("scan-clips", {"scan-clips"});
    }
    ui.place({c1.x + 2.f * (b4 + 6.f), c1.y, b4, 24.f});
    if (ui.button("btn_go_contours", "Další: 2. Contours ->").clicked) {
        applyTabViewDefaults(1);
    }
    ui.place({c1.x + 3.f * (b4 + 6.f), c1.y, b4, 24.f});
    if (ui.button("btn_sdk_ver", "SDK Info").clicked && !busy) {
        startAction("version", {"--version"});
    }

    const float fy = c1.y + 30.f;
    const char* f_ids[4] = {"flt_all", "flt_body", "flt_head", "flt_gest"};
    const char* f_vals[4] = {"all", "body_motion", "face_head", "gesture"};
    const char* f_lbls[4] = {"All", "Body", "Head", "Gesture"};
    for (int i = 0; i < 4; ++i) {
        char lbl[24];
        std::snprintf(lbl, sizeof(lbl), catalog_.category_filter == f_vals[i] ? "[%s]" : "%s", f_lbls[i]);
        ui.place({c1.x + static_cast<float>(i) * 68.f, fy, 64.f, 22.f});
        if (ui.button(f_ids[i], lbl).clicked) {
            catalog_.category_filter = f_vals[i];
            video_page_ = 0;
        }
    }
    ui.place({c1.x + 276.f, fy, 66.f, 22.f});
    if (ui.button("btn_chk_all", "Chk All").clicked) {
        catalog_.checkAllFiltered(true);
    }
    ui.place({c1.x + 346.f, fy, 48.f, 22.f});
    if (ui.button("btn_chk_clr", "Clr").clicked) {
        catalog_.checkAllFiltered(false);
    }

    const auto filt = catalog_.filteredIndices();
    constexpr int kPerPage = 7;
    const int total_pages = std::max(1, (static_cast<int>(filt.size()) + kPerPage - 1) / kPerPage);
    video_page_ = std::clamp(video_page_, 0, total_pages - 1);

    ui.place({c1.x + 400.f, fy, 42.f, 22.f});
    if (ui.button("btn_vpg_prev", "<Pg").clicked && video_page_ > 0) {
        --video_page_;
    }
    char pglbl[32];
    std::snprintf(pglbl, sizeof(pglbl), "%d/%d", video_page_ + 1, total_pages);
    ui.place({c1.x + 446.f, fy + 2.f, 44.f, 18.f});
    ui.text(pglbl);
    ui.place({c1.x + 492.f, fy, 42.f, 22.f});
    if (ui.button("btn_vpg_next", "Pg>").clicked && video_page_ + 1 < total_pages) {
        ++video_page_;
    }

    // Card 2: Clip Browser
    const float list_y = box.y + 110.f;
    const float list_h = std::max(120.f, box.h - 110.f);
    const Box c2 = drawGroupCard(
        ui, "card_clip_browser",
        "2. Vyber klip ke zpracování",
        "Klik na řádek načte jeho 3D mesh + video z oddělené cache (nikdy staré video). [x] = zařadit do tréninku.",
        {box.x, list_y, box.w, list_h});
    if (catalog_.clips.empty()) {
        ui.place({c2.x, c2.y + 8.f, c2.w, 22.f});
        ui.textFont(Font::Label, "Zatím žádné klipy — klikni 'Scan Videos' nebo '+ Add Video'.", Ink::Hint);
        return;
    }
    const int start_row = video_page_ * kPerPage;
    const int end_row = std::min<int>(static_cast<int>(filt.size()), start_row + kPerPage);
    float ry = c2.y;
    for (int row = start_row; row < end_row && ry + 24.f <= c2.y + c2.h + 4.f; ++row) {
        const int ci = filt[static_cast<size_t>(row)];
        const auto& c = catalog_.clips[static_cast<size_t>(ci)];
        char chk_id[32], cid[32], clbl[180];
        std::snprintf(chk_id, sizeof(chk_id), "chk_%d", ci);
        std::snprintf(cid, sizeof(cid), "clip_row_%d", ci);
        std::snprintf(clbl, sizeof(clbl), "%s[%s] %s (%d fr, Q%.0f)",
                      ci == catalog_.selected_index ? "> " : "  ",
                      c.category.c_str(), c.name.c_str(), c.frames, c.quality_score);
        ui.place({c2.x, ry, 36.f, 22.f});
        if (ui.button(chk_id, c.checked ? "[x]" : "[ ]").clicked) {
            catalog_.toggleChecked(ci);
        }
        ui.place({c2.x + 40.f, ry, std::max(120.f, c2.w - 40.f), 22.f});
        if (ui.button(cid, clbl).clicked) {
            selectClipEntry(ci, busy);
        }
        ry += 25.f;
    }
}

void AvatarOneApp::drawStepContours(Ui& ui, Box box, bool busy) {
    const ClipEntry* sel = catalog_.selected();
    // Card 1: 2D Pose & Camera Extraction
    const Box c1 = drawGroupCard(
        ui, "card_cnt_extract",
        "1. Extrakce 2D kloubů a kamery (RTMW)",
        "Z originálního videa vytáhne 2D pozice kloubů a matici kamery. Stačí spustit 1x pro nové video.",
        {box.x, box.y, box.w, 82.f});
    const float b2 = (c1.w - 8.f) * 0.5f;
    ui.place({c1.x, c1.y, b2, 26.f});
    if (ui.button("btn_reextract", "Extract 2D + Cam z videa").clicked && !busy && sel != nullptr && !sel->video_path.empty()) {
        startAction("import-video", {"import-video", "--video", sel->video_path, "--extract"});
    }
    ui.place({c1.x + b2 + 8.f, c1.y, b2, 26.f});
    if (ui.button("btn_cnt_next", "Další krok: 3. Motion Fit ->").clicked) {
        applyTabViewDefaults(2);
    }

    // Card 2: Silhouette, DIS Flow & 3D Mesh Build
    const Box c2 = drawGroupCard(
        ui, "card_cnt_build",
        "2. Zaměření kontur siluety, DIS pixel-flow a 3D meshe",
        "Vytvoří čistou siluetu postavy, mapu pohybu pixelů (DIS) a vygeneruje 3D mesh (Wireframe/Textured/Contour).",
        {box.x, box.y + 88.f, box.w, 82.f});
    ui.place({c2.x, c2.y, b2, 26.f});
    if (ui.button("btn_build_cnt", "Build Contour + 3D Mesh").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        selectClipEntry(catalog_.selected_index, busy, /*force_rebuild=*/true);
    }
    ui.place({c2.x + b2 + 8.f, c2.y, b2, 26.f});
    if (ui.button("btn_build_mirror", "Build Orig + Mirror Loop").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        loading_clip_label_ = sel->name + " (orig+mirror)";
        clearActivePreview();
        startAction("export-preview", {
            "export-preview",
            "--arrays", sel->arrays_path,
            "--with-mirror",
            "--avatar", currentAvatarId(),
            "--out", preview_json_path_,
        });
    }

    // Card 3: 1:1 Contour Inspection
    const Box c3 = drawGroupCard(
        ui, "card_cnt_inspect",
        "3. Vizuální kontrola 1:1 proti videu",
        "Přepne pravé okno na Contour (3D silueta nahoře + video s konturou dole) nebo srovná kameru 1:1.",
        {box.x, box.y + 176.f, box.w, 82.f});
    const float b3 = (c3.w - 12.f) / 3.f;
    ui.place({c3.x, c3.y, b3, 26.f});
    if (ui.button("btn_cnt_split", "Open Contour Split").clicked) {
        view_mode_ = ViewMode::Contour;
        style_dirty_ = true;
        show_video_compare_ = true;
    }
    ui.place({c3.x + (b3 + 6.f), c3.y, b3, 26.f});
    if (ui.button("btn_cnt_wire", "Open Wireframe").clicked) {
        view_mode_ = ViewMode::Wireframe;
        style_dirty_ = true;
    }
    ui.place({c3.x + 2.f * (b3 + 6.f), c3.y, b3, 26.f});
    if (ui.button("btn_cnt_cam11", "Reset Cam 1:1").clicked) {
        controls_.treadmill_mode = false;
        controls_.cam_yaw_deg = 0.0f;
        controls_.cam_pitch_deg = 0.0f;
    }

    // Card 4: Diagnostics Summary
    const Box c4 = drawGroupCard(
        ui, "card_cnt_summary",
        "4. Diagnostika kontury a klidu (DIS pixel-flow)",
        nullptr,
        {box.x, box.y + 264.f, box.w, 72.f});
    char l1[200], l2[200];
    std::snprintf(l1, sizeof(l1), "Fit ID: %s  |  Snímky: %d (%.1f fps)  |  Video overlay: %s  |  3D Mesh: %s",
                  preview_clip_.fit_id.empty() ? "žádný" : preview_clip_.fit_id.c_str(),
                  preview_clip_.frameCount(), preview_clip_.fps,
                  overlay_image_id_.valid() ? "ANO" : "NE",
                  mesh_clip_.empty() ? "CHYBÍ" : "OK");
    if (preview_clip_.diag3d.valid) {
        std::snprintf(l2, sizeof(l2), "Překryv siluety IoU: %.1f%%  |  2D chyba kloubů: %.1f px  |  Falešný pohyb (DIS): %.1f%%",
                      preview_clip_.mean_iou_pct, preview_clip_.mean_kp_err_px, preview_clip_.diag3d.falesny_pohyb_pct);
    } else {
        std::snprintf(l2, sizeof(l2), "Klikni 'Build Contour + 3D Mesh' výše pro výpočet IoU siluety a DIS toku.");
    }
    ui.place({c4.x, c4.y, c4.w, 18.f});
    ui.textFont(Font::Label, l1, Ink::Text);
    ui.place({c4.x, c4.y + 20.f, c4.w, 18.f});
    ui.textFont(Font::Label, l2, Ink::Hint);
}

void AvatarOneApp::drawStepMotionFit(Ui& ui, Box box, bool busy) {
    const ClipEntry* sel = catalog_.selected();
    // Card 1: Spacetime/1 Precise Motion Solver
    const Box c1 = drawGroupCard(
        ui, "card_mot_st1",
        "1. Přesný 3D fit pohybu — Spacetime/1 (doporučeno)",
        "Optimalizuje 3D kostru proti videu, podlaze a 17 fyzikálním pravidlům (trvá ~20–40s, nejvyšší přesnost).",
        {box.x, box.y, box.w, 82.f});
    const float b2 = (c1.w - 8.f) * 0.5f;
    ui.place({c1.x, c1.y, b2, 26.f});
    if (ui.button("btn_fit_motion", "Run Spacetime/1 (Full)").clicked && !busy) {
        std::vector<std::string> args = {"fit-motion"};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
            args.push_back("--in-place");
        }
        startAction("fit-motion", args);
    }
    ui.place({c1.x + b2 + 8.f, c1.y, b2, 26.f});
    if (ui.button("btn_fit_motion_props", "Spacetime/1 + Proportions").clicked && !busy) {
        std::vector<std::string> args = {"fit-motion", "--fit-proportions"};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
            args.push_back("--in-place");
        }
        startAction("fit-motion", args);
    }

    // Card 2: Fast FitNet Neural Inference
    const Box c2 = drawGroupCard(
        ui, "card_mot_fn",
        "2. Rychlý 3D fit neuronovou sítí — FitNet",
        "Okamžitý odhad pózy z natrénované sítě FitNet. '0 IK' = čistý výstup sítě, '+35 IK' = dotažení na klouby.",
        {box.x, box.y + 88.f, box.w, 82.f});
    ui.place({c2.x, c2.y, b2, 26.f});
    if (ui.button("btn_wf_fn_fast", "FitNet Fast (0 IK)").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        startAction("infer-nn", {"infer-nn", "--arrays", sel->arrays_path, "--refine", "0", "--out", preview_json_path_});
    }
    ui.place({c2.x + b2 + 8.f, c2.y, b2, 26.f});
    if (ui.button("btn_wf_fn_ik", "FitNet + 35 IK Refine").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        startAction("infer-nn", {"infer-nn", "--arrays", sel->arrays_path, "--refine", "35", "--out", preview_json_path_});
    }

    // Card 3: Body Shape & Proportions
    const Box c3 = drawGroupCard(
        ui, "card_mot_body",
        "3. Tvar a proporce postavy (délky kostí & šířka)",
        "Přizpůsobí rozměry 3D těla konkrétní osobě ve videu. Výsledek zkontroluj v režimu Just Meshes / Wireframe.",
        {box.x, box.y + 176.f, box.w, 82.f});
    const float b3 = (c3.w - 12.f) / 3.f;
    ui.place({c3.x, c3.y, b3, 26.f});
    if (ui.button("btn_fit_body", "Fit Body Shape").clicked && !busy) {
        std::vector<std::string> args = {"fit-body", "--out-dir", resolveOutPath(config_.repo_root, "data/derived/editor/body")};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
        }
        startAction("fit-body", args);
    }
    ui.place({c3.x + (b3 + 6.f), c3.y, b3, 26.f});
    if (ui.button("btn_mot_wire", "Show Wireframe").clicked) {
        view_mode_ = ViewMode::Wireframe;
        style_dirty_ = true;
    }
    ui.place({c3.x + 2.f * (b3 + 6.f), c3.y, b3, 26.f});
    if (ui.button("btn_mot_mesh", "Show Just Meshes").clicked) {
        view_mode_ = ViewMode::JustMeshes;
        style_dirty_ = true;
    }

    // Card 4: 3D Posture Diagnostics Summary
    const Box c4 = drawGroupCard(
        ui, "card_mot_diag",
        "4. 3D diagnostika postoje (rovnováha, podlaha, paže, twist)",
        nullptr,
        {box.x, box.y + 264.f, box.w, 72.f});
    char d1[220], d2[220];
    if (preview_clip_.diag3d.valid) {
        const auto& d = preview_clip_.diag3d;
        std::snprintf(d1, sizeof(d1), "Nohy dZ: %.0f / %.0f cm  |  Podlaha Y: %.1f cm  |  Ruce dZ: %.0f / %.0f cm",
                      d.foot_dz_l_cm, d.foot_dz_r_cm, d.foot_y_cm, d.hand_dz_l_cm, d.hand_dz_r_cm);
        std::snprintf(d2, sizeof(d2), "Kyčle: %.0f°  |  Lokty: %.0f°  |  Ramena protr.: %.0f°  |  Zkroucení trupu: %.0f° (max %.0f°)",
                      d.hip_fl_deg, d.elb_fl_deg, d.protr_deg, d.twist_med_deg, d.twist_max_deg);
    } else {
        std::snprintf(d1, sizeof(d1), "Zatím bez 3D diagnostiky — spusť Spacetime/1 nebo FitNet výše.");
        d2[0] = '\0';
    }
    ui.place({c4.x, c4.y, c4.w, 18.f});
    ui.textFont(Font::Label, d1, Ink::Text);
    if (d2[0] != '\0') {
        ui.place({c4.x, c4.y + 20.f, c4.w, 18.f});
        ui.textFont(Font::Label, d2, Ink::Hint);
    }
}

void AvatarOneApp::drawStepHeadUV(Ui& ui, Box box, bool busy) {
    const ClipEntry* sel = catalog_.selected();

    // Card 0 (Hook): Připojení fitované hlavy (připravené přes ./run-gui-head.sh) nebo Disabled Notice (--no-head)
    const bool head_on = (head_mod_ && head_mod_->enabled());
    const float bank_h = head_on ? 104.f : 56.f;
    if (head_mod_) {
        if (head_mod_->drawBankSelectorCard(ui, {box.x, box.y, box.w, bank_h}, busy) &&
            !busy && sel != nullptr && !sel->arrays_path.empty()) {
            selectClipEntry(catalog_.selected_index, busy, /*force_rebuild=*/true);
        }
    }
    const float cur_y = box.y + bank_h + 6.f;

    // Card 1: Full-Body UV Texture Baking (always available — belongs to body!)
    const Box c2 = drawGroupCard(
        ui, "card_body_uv",
        "1. Zapečení UV textury celého těla z videa",
        "Přenese reálný vzhled a oblečení z videa na 3D mesh (1K rychlé / 2K detailní). Přepínač mění identitu.",
        {box.x, cur_y, box.w, 80.f});
    const float b3 = (c2.w - 12.f) / 3.f;
    ui.place({c2.x, c2.y, b3, 26.f});
    if (ui.button("btn_bake_body", "Bake Body UV (1K)").clicked && !busy) {
        std::vector<std::string> args = {"bake-body", "--resolution", "1024"};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
        }
        startAction("bake-body", args);
    }
    ui.place({c2.x + (b3 + 6.f), c2.y, b3, 26.f});
    if (ui.button("btn_bake_body_2k", "Bake Body UV (2K)").clicked && !busy) {
        std::vector<std::string> args = {"bake-body", "--resolution", "2048"};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
        }
        startAction("bake-body", args);
    }
    char av_btn[40];
    std::snprintf(av_btn, sizeof(av_btn), "Avatar: %s", currentAvatarId());
    ui.place({c2.x + 2.f * (b3 + 6.f), c2.y, b3, 26.f});
    if (ui.button("btn_head_avatar", av_btn).clicked) {
        cycleAvatar(busy);
    }

    // If head module is disabled (--no-head), hide all head-specific fit/inspector controls!
    if (!head_on) {
        return;
    }

    // Card 3: Legacy / Local Head Fit & Mimic Render (only when head module is enabled)
    const Box c1 = drawGroupCard(
        ui, "card_head_fit",
        "3. Lokální fit hlavy a 3D náhled mimiky (fallback)",
        "Volitelný lokální fit hlavy, pokud nechceš použít zapečenou banku z /Users/j/AvatarBanks/ výše.",
        {box.x, cur_y + 86.f, box.w, 80.f});
    const float b2 = (c1.w - 8.f) * 0.5f;
    ui.place({c1.x, c1.y, b2, 26.f});
    if (ui.button("btn_fit_head", "Fit Head + 4K UV").clicked && !busy) {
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
    ui.place({c1.x + b2 + 8.f, c1.y, b2, 26.f});
    if (ui.button("btn_apply_mimic", "Render Mimic -> 3D").clicked && !busy) {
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

    // Card 4: Head Inspector Mode & Metrics
    const Box c3 = drawGroupCard(
        ui, "card_head_insp",
        "4. Inspekce hlavy v pravém okně",
        nullptr,
        {box.x, cur_y + 172.f, box.w, 84.f});
    const float b4 = (c3.w - 18.f) / 4.f;
    const char* hv_ids[4] = {"hv_3d", "hv_ren", "hv_uv", "hv_pts"};
    const char* hv_lbls[4] = {"3D Viewport", "Head Render", "4K UV Atlas", "3D Points"};
    for (int i = 0; i < 4; ++i) {
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), head_view_mode_ == i ? "[%s]" : "%s", hv_lbls[i]);
        ui.place({c3.x + static_cast<float>(i) * (b4 + 6.f), c3.y, b4, 24.f});
        if (ui.button(hv_ids[i], lbl).clicked) {
            head_view_mode_ = i;
        }
    }
    char hbuf[220];
    if (head_summary_.loaded) {
        std::snprintf(hbuf, sizeof(hbuf), "Hlava [%s]: holdout_lm=%.2f px | sdf=%.2f px | flips=%d | 4K pokrytí=%.1f%%",
                      head_summary_.subject.c_str(), head_summary_.holdout_lm_px, head_summary_.sdf_px,
                      head_summary_.flips, head_summary_.bake_coverage * 100.0);
    } else {
        std::snprintf(hbuf, sizeof(hbuf), "Aktivní banka hlavy: %s", head_mod_->activeBankLabel().c_str());
    }
    ui.place({c3.x, c3.y + 30.f, c3.w, 18.f});
    ui.textFont(Font::Label, hbuf, head_summary_.loaded ? Ink::Text : Ink::Hint);
}

void AvatarOneApp::drawStepTrainRL(Ui& ui, Box box, bool busy) {
    const ClipEntry* sel = catalog_.selected();
    const auto checked = catalog_.checkedArraysPaths();
    const float b2 = (box.w - 28.f) * 0.5f;

    // Card 1: FitNet Cumulative Training
    const Box c1 = drawGroupCard(
        ui, "card_tr_nn",
        "1. Kumulativní učení sítě FitNet (17 fyzikálních pravidel)",
        "Doučuje FitNet na všech klipech (+ [x] ze seznamu) se zrcadlením, couváním, DIS tokem a gravitační rovnováhou.",
        {box.x, box.y, box.w, 82.f});
    char tlbl[64];
    if (!checked.empty()) {
        std::snprintf(tlbl, sizeof(tlbl), "Train FitNet (+%zu označených)", checked.size());
    } else {
        std::snprintf(tlbl, sizeof(tlbl), "Train FitNet (All, 200 kroků)");
    }
    ui.place({c1.x, c1.y, b2, 26.f});
    if (ui.button("btn_train_nn", tlbl).clicked && !busy) {
        std::vector<std::string> args = {"train-nn", "--all", "--steps", "200"};
        if (!checked.empty()) {
            args.push_back("--arrays");
            for (const auto& p : checked) args.push_back(p);
        }
        startAction("train-nn", args);
    }
    ui.place({c1.x + b2 + 8.f, c1.y, b2, 26.f});
    if (ui.button("btn_infer_nn", "Otestovat FitNet na klipu -> 3D").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        startAction("infer-nn", {"infer-nn", "--arrays", sel->arrays_path, "--out", preview_json_path_});
    }

    // Card 2: MotionGen Generator Training
    const Box c2 = drawGroupCard(
        ui, "card_tr_mg",
        "2. Generátor syntetické chůze — MotionGen",
        "Natrénuje generátor pro plynulou chůzi ovládanou slidery rychlosti a rukou v kroku 6. 3D Studio.",
        {box.x, box.y + 88.f, box.w, 82.f});
    ui.place({c2.x, c2.y, b2, 26.f});
    if (ui.button("btn_train_mg", "Train MotionGen (300 kroků)").clicked && !busy) {
        startAction("gen-motion", {
            "gen-motion", "--train-all", "--train-steps", "300",
            "--frames", "60", "--out", preview_json_path_,
        });
    }
    ui.place({c2.x + b2 + 8.f, c2.y, b2, 26.f});
    if (ui.button("btn_cmp_st", "Načíst uložený ST/1 fit").clicked && !busy) {
        preview_json_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/preview_frames.json");
        preview_mesh_bin_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/preview_mesh.bin");
        preview_mesh_json_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/preview_mesh.json");
        reloadOutputsFromDisk();
        reloadMesh3DFromDisk();
    }

    // Card 3: Physics Muscle RL
    const Box c3 = drawGroupCard(
        ui, "card_tr_rl",
        "3. Fyzikální RL chůze s 20 pseudo-svaly + prodloužená CoM spline",
        "Učí síly 20 svalů tak, aby avatar pokračoval po CoM dráze bez pádu a skluzu (ukládá zvlášť do preview_muscle_rl).",
        {box.x, box.y + 176.f, box.w, 82.f});
    const std::string rl_out = resolveOutPath(config_.repo_root, "data/derived/editor/preview_muscle_rl.json");
    ui.place({c3.x, c3.y, b2, 26.f});
    if (ui.button("btn_rl_80", "Train Muscle RL (40 epizod)").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        preview_json_path_ = rl_out;
        const auto rl_dir = std::filesystem::path(rl_out).parent_path();
        preview_mesh_bin_path_ = (rl_dir / "preview_mesh.bin").string();
        preview_mesh_json_path_ = (rl_dir / "preview_mesh.json").string();
        startAction("train-muscle-rl", {
            "train-muscle-rl",
            "--arrays", sel->arrays_path,
            "--episodes", "40",
            "--steps", "90",
            "--out", rl_out,
        });
    }
    ui.place({c3.x + b2 + 8.f, c3.y, b2, 26.f});
    if (ui.button("btn_rl_160", "Train Muscle RL (120 epizod)").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        preview_json_path_ = rl_out;
        const auto rl_dir = std::filesystem::path(rl_out).parent_path();
        preview_mesh_bin_path_ = (rl_dir / "preview_mesh.bin").string();
        preview_mesh_json_path_ = (rl_dir / "preview_mesh.json").string();
        startAction("train-muscle-rl", {
            "train-muscle-rl",
            "--arrays", sel->arrays_path,
            "--episodes", "120",
            "--steps", "120",
            "--out", rl_out,
        });
    }
}

void AvatarOneApp::drawStepStudio(Ui& ui, Box box, bool busy) {
    const ClipEntry* sel = catalog_.selected();
    // Card 1: Neural Synthesis & Export
    const Box c1 = drawGroupCard(
        ui, "card_stu_export",
        "1. Syntéza pohybu a export hotového avatara (MP4 / GLB)",
        "Vygeneruj novou sekvenci nebo vyexportuj hotový 3D avatar (GLB s napojenou hlavou / MP4 video).",
        {box.x, box.y, box.w, 82.f});
    const float b5 = (c1.w - 20.f) / 5.f;
    ui.place({c1.x, c1.y, b5, 24.f});
    if (ui.button("btn_gen_motion", "Gen Neural").clicked && !busy) {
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
    ui.place({c1.x + (b5 + 5.f), c1.y, b5, 24.f});
    if (ui.button("btn_run_beh", "Studio Cue").clicked && !busy) {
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
    ui.place({c1.x + 2.f * (b5 + 5.f), c1.y, b5, 24.f});
    if (ui.button("btn_rt_demo", "RT Demo").clicked && !busy) {
        startAction("runtime-demo", {"runtime-demo", "--frames", "60"});
    }
    ui.place({c1.x + 3.f * (b5 + 5.f), c1.y, b5, 24.f});
    if (ui.button("btn_export_mp4", "Export MP4").clicked && !busy) {
        std::vector<std::string> args = {"export-video", "--avatar", currentAvatarId()};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
        }
        startAction("export-video", args);
    }
    ui.place({c1.x + 4.f * (b5 + 5.f), c1.y, b5, 24.f});
    if (ui.button("btn_export_glb", "Export GLB").clicked && !busy) {
        startAction("export-glb", {
            "export-glb",
            "--avatar", currentAvatarId(),
            "--graft-head",
        });
    }

    // Card 2: Interactive Pose, Mimic & Gesture Controller
    const Box c2 = drawGroupCard(
        ui, "card_stu_pose",
        "2. Živé ovládání pozice, mimiky a gest",
        nullptr,
        {box.x, box.y + 88.f, box.w, std::max(250.f, box.h - 88.f)});
    drawGestureController(ui, c2, busy);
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

    // Row 1: 4 consistent Scene Mode buttons (clean selection dot ●, zero border artifacts)
    const float mw = (box.w - 12.f) / 4.f;
    const int active_vm = (view_mode_ == ViewMode::Wireframe) ? 0
                        : (view_mode_ == ViewMode::Textured)  ? 1
                        : (view_mode_ == ViewMode::Contour)   ? 2 : 3;

    ui.place({box.x, y, mw, 26.f});
    if (ui.button("btn_vm_wire", active_vm == 0 ? "● Wireframe" : "Wireframe").clicked) {
        view_mode_ = ViewMode::Wireframe;
        style_dirty_ = true;
        show_video_compare_ = false;
    }
    ui.place({box.x + (mw + 4.f), y, mw, 26.f});
    if (ui.button("btn_vm_tex", active_vm == 1 ? "● Textured Avatar" : "Textured Avatar").clicked) {
        view_mode_ = ViewMode::Textured;
        style_dirty_ = true;
        show_video_compare_ = false;
    }
    ui.place({box.x + 2.f * (mw + 4.f), y, mw, 26.f});
    if (ui.button("btn_vm_cnt", active_vm == 2 ? "● Contour" : "Contour").clicked) {
        view_mode_ = ViewMode::Contour;
        style_dirty_ = true;
        show_video_compare_ = true;
    }
    ui.place({box.x + 3.f * (mw + 4.f), y, mw, 26.f});
    if (ui.button("btn_vm_mesh", active_vm == 3 ? "● Just Meshes" : "Just Meshes").clicked) {
        view_mode_ = ViewMode::JustMeshes;
        style_dirty_ = true;
        show_video_compare_ = false;
    }
    y += 30.f;

    // Row 2: 4-button Playback & Camera preset row
    ui.place({box.x, y, mw, 22.f});
    if (ui.button("btn_play_pause", playback_.playing ? "Pause" : "Play").clicked) {
        playback_.playing = !playback_.playing;
    }
    ui.place({box.x + (mw + 4.f), y, mw, 22.f});
    if (ui.button("btn_loop", playback_.loop ? "Loop: ON" : "Loop: OFF").clicked) {
        playback_.loop = !playback_.loop;
    }
    static constexpr const char* kCamLabels[3] = {"Cam: Full", "Cam: Upper", "Cam: Face"};
    ui.place({box.x + 2.f * (mw + 4.f), y, mw, 22.f});
    if (ui.button("btn_cam_preset", kCamLabels[camera_preset_]).clicked) {
        applyCameraPreset(camera_preset_ + 1);
    }
    ui.place({box.x + 3.f * (mw + 4.f), y, mw, 22.f});
    if (ui.button("btn_pb_tread", controls_.treadmill_mode ? "Tread: ON" : "Tread: OFF").clicked) {
        controls_.treadmill_mode = !controls_.treadmill_mode;
    }
    y += 24.f;

    // Row 2b: Clear active view + 3D Mesh status indicator
    static constexpr const char* kVmNames[4] = {"Wireframe", "Textured Avatar", "Contour", "Just Meshes"};
    char vm_status[160];
    ui.place({box.x, y, box.w, 16.f});
    if (body_mesh_layer_ != 0 && !mesh_clip_.empty()) {
        std::snprintf(vm_status, sizeof(vm_status), "Aktivní pohled: %s  |  3D Mesh OK", kVmNames[active_vm]);
        ui.textFont(Font::Label, vm_status, Ink::Aqua);
    } else {
        std::snprintf(vm_status, sizeof(vm_status), "Aktivní pohled: %s  |  Chybí 3D mesh (panák) — klikni 'Rebuild Fit'", kVmNames[active_vm]);
        ui.textFont(Font::Label, vm_status, Ink::Apricot);
    }
    y += 18.f;

    // Row 3: Timeline scrub slider with label above bar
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

void AvatarOneApp::drawLiveProgressMonitor(Ui& ui, Box box, const WorkflowState& snap, bool busy) {
    using ithaca::view::Canvas;
    using ithaca::view::Ink;
    using ithaca::view::Paint;
    using ithaca::view::Vec;

    Canvas& c = ui.canvas("live_progress_monitor", box);
    c.rect(box, Ink::Panel, 6.f);
    c.frame(box, busy ? Ink::Apricot : Ink::LineSoft, 6.f, busy ? 1.5f : 1.f);

    const float pad = 10.f;
    float y = box.y + pad;
    const float w = box.w - 2.f * pad;
    const int last_rc = runner_.lastExitCode();
    const double prog = effectiveJobProgress(snap);
    const float t = static_cast<float>(last_time_);

    // 1) Prominent Computing / Status Banner (52 px)
    const Box banner{box.x + pad, y, w, 52.f};
    if (busy) {
        const double elapsed = std::max(0.0, last_time_ - job_start_time_);
        c.glow(banner, Paint(Ink::Apricot, 0.35f), 10.f, 0.55f);
        c.rect(banner, Paint(Ink::Apricot, 0.14f), 6.f);
        c.frame(banner, Ink::Apricot, 6.f, 1.6f);

        // 60fps animated circular spinner on the left
        const float a0 = t * 4.8f;
        c.arc({banner.x + 20.f, banner.y + 22.f}, 9.5f, a0, a0 + 4.3f, Ink::Apricot, 2.6f);

        char top_txt[200];
        if (prog > 0.01) {
            std::snprintf(top_txt, sizeof(top_txt), "COMPUTING: %s  |  %3.0f%%  |  %.1fs",
                          active_action_label_.c_str(), prog * 100.0, elapsed);
        } else {
            std::snprintf(top_txt, sizeof(top_txt), "COMPUTING: %s  |  working...  |  %.1fs",
                          active_action_label_.c_str(), elapsed);
        }
        const bool can_follow_live = (active_action_tag_ == "infer-nn");
        const float text_right_margin = can_follow_live ? 262.f : 150.f;
        const std::string detail = activeStageDetail(snap);
        c.textFit({banner.x + 38.f, banner.y + 6.f}, top_txt, w - text_right_margin, Ink::Text, Font::Label, Align::Left);
        c.textFit({banner.x + 38.f, banner.y + 23.f}, detail.c_str(), w - text_right_margin, Ink::Apricot, Font::Label, Align::Left);

        if (can_follow_live) {
            ui.place({banner.x + banner.w - 220.f, banner.y + 8.f, 110.f, 26.f});
            if (ui.button("btn_follow_live", follow_live_compute_ ? "Live: ON" : "Live: OFF").clicked) {
                follow_live_compute_ = !follow_live_compute_;
            }
        }
        ui.place({banner.x + banner.w - 104.f, banner.y + 8.f, 96.f, 26.f});
        if (ui.button("btn_cancel", "Cancel Job").clicked) {
            runner_.cancel();
        }

        // Bottom animated progress bar (determinate or indeterminate runner)
        const Box pb{banner.x + 8.f, banner.y + banner.h - 10.f, banner.w - 16.f, 6.f};
        c.rect(pb, Ink::Trough, 3.f);
        if (prog > 0.01) {
            c.rect({pb.x, pb.y, pb.w * static_cast<float>(prog), pb.h}, Ink::Apricot, 3.f);
        } else {
            const float run_w = pb.w * 0.28f;
            const float phase = std::fmod(t * 0.65f, 1.0f);
            const float rx = pb.x + (pb.w - run_w) * (0.5f - 0.5f * std::cos(phase * 6.2831853f));
            c.rect({rx, pb.y, run_w, pb.h}, Ink::Apricot, 3.f);
        }
    } else if (last_rc != 0) {
        c.rect(banner, Paint(Ink::Rose, 0.14f), 6.f);
        c.frame(banner, Ink::Rose, 6.f, 1.4f);
        char etxt[200];
        std::snprintf(etxt, sizeof(etxt), "FAILED: %s (exit code %d) — see log tail on the right",
                      last_failed_tag_.empty() ? "workflow" : last_failed_tag_.c_str(), last_rc);
        c.textFit({banner.x + 12.f, banner.y + 16.f}, etxt, w - 24.f, Ink::Rose, Font::Label, Align::Left);
    } else if ((last_time_ - job_done_time_) < 5.0 && !last_done_label_.empty()) {
        c.rect(banner, Paint(Ink::Sage, 0.14f), 6.f);
        c.frame(banner, Ink::Sage, 6.f, 1.4f);
        char dtxt[200];
        std::snprintf(dtxt, sizeof(dtxt), "DONE: %s completed in %.1fs",
                      last_done_label_.c_str(), last_job_duration_);
        c.textFit({banner.x + 12.f, banner.y + 16.f}, dtxt, w - 24.f, Ink::Sage, Font::Label, Align::Left);
    } else {
        c.rect(banner, Ink::Trough, 6.f);
        c.frame(banner, Ink::LineSoft, 6.f, 1.f);
        const auto& tr = snap.training();
        char itxt[200];
        if (tr.total_steps > 0) {
            std::snprintf(itxt, sizeof(itxt), "READY (IDLE)  |  FitNet cumul %d steps (%d runs, %d clips)  |  Select any action above",
                          tr.total_steps, tr.runs, tr.n_clips);
        } else {
            std::snprintf(itxt, sizeof(itxt), "READY (IDLE)  |  Select a step and click any action to run live in editor");
        }
        c.textFit({banner.x + 12.f, banner.y + 16.f}, itxt, w - 24.f, Ink::Hint, Font::Label, Align::Left);
    }
    y += 58.f;

    // 2) Fit Quality Bars (IoU % + KP error px + Before -> After delta)
    float cur_iou = preview_clip_.mean_iou_pct;
    float cur_kp = preview_clip_.mean_kp_err_px;
    if (!preview_clip_.empty()) {
        const int idx = std::clamp(playback_.frame_index, 0, preview_clip_.frameCount() - 1);
        const auto& fr = preview_clip_.frames[static_cast<size_t>(idx)];
        if (fr.iou_pct > 0.0f) cur_iou = fr.iou_pct;
        if (fr.kp_err_px > 0.0f) cur_kp = fr.kp_err_px;
    }
    char fit_hdr[180];
    if (has_prev_fit_metrics_) {
        const float d_iou = preview_clip_.mean_iou_pct - prev_iou_pct_;
        const float d_kp = preview_clip_.mean_kp_err_px - prev_kp_err_px_;
        std::snprintf(fit_hdr, sizeof(fit_hdr),
                      "Fit [%s]  IoU %.1f%% (%+.1f%%) | kp %.1fpx (%+.1f) | coll %.1fmm | foot %.1fmm",
                      preview_clip_.solver.empty() ? "none" : preview_clip_.solver.c_str(),
                      cur_iou, d_iou, cur_kp, d_kp,
                      preview_clip_.collision_mm, preview_clip_.footprint_err_mm);
    } else {
        std::snprintf(fit_hdr, sizeof(fit_hdr),
                      "Fit [%s]  IoU %.1f%% (avg %.1f%%) | kp %.1fpx | coll %.1fmm | foot %.1fmm",
                      preview_clip_.solver.empty() ? "none" : preview_clip_.solver.c_str(),
                      cur_iou, preview_clip_.mean_iou_pct, cur_kp,
                      preview_clip_.collision_mm, preview_clip_.footprint_err_mm);
    }
    c.textFit({box.x + pad, y}, fit_hdr, w, Ink::Text, Font::Label, Align::Left);
    y += 18.f;

    const float bar_w = (w - 12.f) * 0.5f;
    const float bar_h = 8.f;
    const Box iou_bg{box.x + pad, y, bar_w, bar_h};
    c.rect(iou_bg, Ink::Trough, 4.f);
    const float iou_frac = std::clamp(cur_iou / 100.0f, 0.0f, 1.0f);
    const Ink iou_ink = (cur_iou >= 75.0f) ? Ink::Sage : (cur_iou >= 55.0f ? Ink::Apricot : Ink::Rose);
    if (iou_frac > 0.01f) {
        c.rect({iou_bg.x, iou_bg.y, bar_w * iou_frac, bar_h}, iou_ink, 4.f);
    }
    const Box kp_bg{box.x + pad + bar_w + 12.f, y, bar_w, bar_h};
    c.rect(kp_bg, Ink::Trough, 4.f);
    const float kp_score = std::clamp(1.0f - (cur_kp / 25.0f), 0.05f, 1.0f);
    const Ink kp_ink = (cur_kp <= 5.0f) ? Ink::Sage : (cur_kp <= 12.0f ? Ink::Apricot : Ink::Rose);
    c.rect({kp_bg.x, kp_bg.y, bar_w * kp_score, bar_h}, kp_ink, 4.f);
    y += 14.f;

    // 3) Bottom 50/50 split: Left = Loss Curve Sparkline, Right = Live Stages & Log Tail
    const float bot_h = std::max(54.f, (box.y + box.h - pad) - y);
    const float half_w = (w - 10.f) * 0.5f;
    const Box spark{box.x + pad, y, half_w, bot_h};
    const Box log_box{box.x + pad + half_w + 10.f, y, half_w, bot_h};

    c.rect(spark, Ink::Trough, 4.f);
    c.frame(spark, Ink::LineSoft, 4.f, 1.f);
    const auto& tr = snap.training();
    char sp_hdr[96];
    if (!tr.loss_history.empty()) {
        std::snprintf(sp_hdr, sizeof(sp_hdr), "Loss: %.4f -> %.4f (step %d/%d)",
                      tr.loss_history.front(), tr.loss_history.back(), tr.step, tr.steps);
    } else {
        std::snprintf(sp_hdr, sizeof(sp_hdr), "Loss Curve (runs during NN / RL training)");
    }
    c.textFit({spark.x + 6.f, spark.y + 4.f}, sp_hdr, spark.w - 12.f, Ink::Hint, Font::Label, Align::Left);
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
            const float y0 = spark.y + spark.h - 6.f - (spark.h - 26.f) * ((tr.loss_history[i - 1] - lo) / span);
            const float y1 = spark.y + spark.h - 6.f - (spark.h - 26.f) * ((tr.loss_history[i] - lo) / span);
            c.line(Vec{x0, y0}, Vec{x1, y1}, Ink::Aqua, 2.0f);
        }
    }

    c.rect(log_box, Ink::Trough, 4.f);
    c.frame(log_box, Ink::LineSoft, 4.f, 1.f);
    float ly = log_box.y + 4.f;
    const auto& stages = snap.stages();
    const size_t st_start = stages.size() > 3 ? stages.size() - 3 : 0;
    for (size_t i = st_start; i < stages.size() && ly + 15.f <= log_box.y + log_box.h - 2.f; ++i) {
        const auto& st = stages[i];
        char sline[180];
        std::snprintf(sline, sizeof(sline), "[%s %3.0f%%] %s: %s",
                      st.status.c_str(), st.progress * 100.0, st.stage.c_str(), st.detail.c_str());
        const Ink ink = (st.status == "running") ? Ink::Apricot : (st.status == "ok" ? Ink::Sage : Ink::Text);
        c.textFit({log_box.x + 6.f, ly}, sline, log_box.w - 12.f, ink, Font::Label, Align::Left);
        ly += 15.f;
    }
    const auto& logs = snap.logLines();
    const size_t lg_start = logs.size() > 4 ? logs.size() - 4 : 0;
    for (size_t i = lg_start; i < logs.size() && ly + 14.f <= log_box.y + log_box.h - 2.f; ++i) {
        c.textFit({log_box.x + 6.f, ly}, logs[i].c_str(), log_box.w - 12.f, Ink::Hint, Font::Label, Align::Left);
        ly += 14.f;
    }
}

void AvatarOneApp::draw(Ui& ui) {
    const grid::Layout layout(
        ui.area().inset(12.f),
        {grid::fr(1.f)},
        {grid::px(38.f), grid::px(36.f), grid::fr(1.f), grid::px(22.f)},
        8.f);

    const WorkflowState snap = runner_.snapshotState();
    const bool busy = runner_.running();

    // Header: Brand + Fit ID (copyable!) + Save Shot
    const Box hdr = layout.row(0);
    ui.place({hdr.x, hdr.y + 4.f, 184.f, 28.f});
    ui.brand("AVATAR ONE");
    static int copy_id_flash = 0;
    if (copy_id_flash > 0) --copy_id_flash;
    const std::string cur_fit_id = preview_clip_.fit_id.empty()
                                       ? (preview_clip_.empty() ? "procedural" : preview_clip_.source_name)
                                       : preview_clip_.fit_id;
    char hdr_info[360];
    std::snprintf(hdr_info, sizeof(hdr_info), "ID: %s  [fr %d/%d]  |  %s [%s]",
                  cur_fit_id.c_str(), playback_.frame_index, std::max(0, preview_clip_.frameCount() - 1),
                  repo_name_.c_str(), git_branch_.c_str());
    ui.place({hdr.x + 194.f, hdr.y + 7.f, std::max(120.f, hdr.w - 418.f), 22.f});
    ui.textFont(Font::Label, hdr_info, busy ? Ink::Apricot : Ink::Aqua);
    ui.place({hdr.x + hdr.w - 216.f, hdr.y + 4.f, 100.f, 26.f});
    if (ui.button("btn_copy_id", copy_id_flash > 0 ? "Copied!" : "Copy ID").clicked) {
        char clip_txt[512];
        if (preview_clip_.diag3d.valid) {
            const auto& d3 = preview_clip_.diag3d;
            std::snprintf(
                clip_txt, sizeof(clip_txt),
                "%s (fr %d/%d, IoU=%.1f%%, kp=%.1fpx, Nohy dZ %.0f/%.0fcm, Podl %.1fcm, Tw %.0f°, Fal %.1f%%)",
                cur_fit_id.c_str(), playback_.frame_index, std::max(0, preview_clip_.frameCount() - 1),
                preview_clip_.mean_iou_pct, preview_clip_.mean_kp_err_px,
                d3.foot_dz_l_cm, d3.foot_dz_r_cm, d3.foot_y_cm,
                d3.twist_med_deg, d3.falesny_pohyb_pct);
        } else {
            std::snprintf(
                clip_txt, sizeof(clip_txt),
                "%s (fr %d/%d, IoU=%.1f%%, kp=%.1fpx)",
                cur_fit_id.c_str(), playback_.frame_index, std::max(0, preview_clip_.frameCount() - 1),
                preview_clip_.mean_iou_pct, preview_clip_.mean_kp_err_px);
        }
        if (FILE* pf = popen("pbcopy", "w")) {
            std::fwrite(clip_txt, 1, std::strlen(clip_txt), pf);
            pclose(pf);
        }
        copy_id_flash = 90;
    }
    ui.place({hdr.x + hdr.w - 108.f, hdr.y + 4.f, 108.f, 26.f});
    if (ui.button("btn_save_shot", "Save Shot").clicked) {
        const auto shot_path = resolveOutPath(config_.repo_root, "out/editor_shot.png");
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(shot_path).parent_path(), ec);
        services_.requestScreenshot(shot_path);
    }

    // 6-Step End-to-End Pipeline Stepper with live [OK] / [RUN] / [--] badges + pulsing bar
    const Box tab_row = layout.row(1);
    const char* tab_ids[6] = {"t_vid", "t_cnt", "t_mot", "t_head", "t_tr", "t_stu"};
    const char* tab_names[6] = {"1. Video", "2. Contours", "3. Motion Fit", "4. Head & UV", "5. Train & RL", "6. 3D Studio"};
    const bool step_ok[6] = {
        catalog_.selected() != nullptr,
        overlay_image_id_.valid(),
        preview_clip_.mean_iou_pct > 0.0f,
        head_summary_.loaded || body_uv_tex_id_.valid(),
        snap.training().total_steps > 0,
        !mesh_clip_.empty(),
    };
    const float tab_w = (tab_row.w - 40.f) / 6.f;
    Canvas& step_bar = ui.canvas("pipeline_stepper_accent", {tab_row.x, tab_row.y + 30.f, tab_row.w, 5.f});
    for (int i = 0; i < 6; ++i) {
        const float tx = tab_row.x + static_cast<float>(i) * (tab_w + 8.f);
        const bool is_run = (busy && active_job_step_ == i);
        const char* badge = is_run ? "RUN" : (step_ok[i] ? "OK" : "--");
        char tlbl[64];
        if (selected_tab_ == i) {
            std::snprintf(tlbl, sizeof(tlbl), "> %s [%s] <", tab_names[i], badge);
        } else {
            std::snprintf(tlbl, sizeof(tlbl), "%s [%s]", tab_names[i], badge);
        }
        ui.place({tx, tab_row.y + 1.f, tab_w, 27.f});
        if (ui.button(tab_ids[i], tlbl).clicked) {
            applyTabViewDefaults(i);
        }
        if (is_run) {
            const float pulse = 0.55f + 0.45f * std::sin(static_cast<float>(last_time_) * 5.5f);
            step_bar.rect({tx + 4.f, tab_row.y + 30.f, tab_w - 8.f, 4.f}, Paint(Ink::Apricot, pulse), 2.f);
        } else if (selected_tab_ == i) {
            step_bar.rect({tx + 4.f, tab_row.y + 30.f, tab_w - 8.f, 3.f}, Ink::Aqua, 1.5f);
        } else if (step_ok[i]) {
            step_bar.rect({tx + 12.f, tab_row.y + 31.f, tab_w - 24.f, 2.f}, Paint(Ink::Sage, 0.55f), 1.f);
        }
    }

    // Main split: left 58% structured step cards + live progress monitor, right 42% unified 60fps 3D player
    const Box body = layout.row(2);
    const float right_w = std::max(360.f, body.w * 0.42f);
    const Box left_col{body.x, body.y, body.w - right_w - 10.f, body.h};
    const Box right_col{body.x + left_col.w + 10.f, body.y, right_w, body.h};

    // Left Zone 1: Persistent active clip selector bar (28 px)
    drawClipSelector(ui, {left_col.x, left_col.y + 2.f, left_col.w, 28.f}, busy);

    // Left Zone 3 (anchored at bottom): Persistent Live Fit & Training Monitor (always visible on all 6 steps!)
    const float monitor_h = 224.f;
    const float step_y = left_col.y + 36.f;
    const float step_h = std::max(180.f, left_col.h - 36.f - monitor_h - 8.f);
    const Box step_box{left_col.x, step_y, left_col.w, step_h};
    const Box monitor_box{left_col.x, left_col.y + left_col.h - monitor_h, left_col.w, monitor_h};

    // Left Zone 2: Active logical pipeline step (grouped button cards)
    if (selected_tab_ == 0) {
        drawStepVideo(ui, step_box, busy);
    } else if (selected_tab_ == 1) {
        drawStepContours(ui, step_box, busy);
    } else if (selected_tab_ == 2) {
        drawStepMotionFit(ui, step_box, busy);
    } else if (selected_tab_ == 3) {
        drawStepHeadUV(ui, step_box, busy);
    } else if (selected_tab_ == 4) {
        drawStepTrainRL(ui, step_box, busy);
    } else {
        drawStepStudio(ui, step_box, busy);
    }

    drawLiveProgressMonitor(ui, monitor_box, snap, busy);

    // Right column: matrix playback bar + unified 60fps OpenGL 3D viewport (all 4 Scene Modes)
    syncOverlayImage();
    const float pb_h = 158.f;
    drawPlaybackBar(ui, {right_col.x, right_col.y + 2.f, right_col.w, pb_h});
    const Box preview_box{right_col.x, right_col.y + pb_h + 4.f, right_col.w, right_col.h - pb_h - 6.f};

    const bool force_head_2d_inspector = (selected_tab_ == 3 && head_view_mode_ != 0);
    const bool has_hw_3d =
        !force_head_2d_inspector &&
        (body_mesh_layer_ != 0) &&
        !mesh_clip_.empty();
    const bool has_video_panel = !force_head_2d_inspector && overlay_image_id_.valid();

    const bool is_live_infer = busy && active_action_tag_ == "infer-nn";
    const bool live_queue_active =
        is_live_infer || (!stale_recompute_queue_.empty() && follow_live_compute_);
    const bool selected_is_computing =
        is_live_infer &&
        (preview_clip_.empty() ||
         active_recompute_clip_idx_ < 0 ||
         active_recompute_clip_idx_ == catalog_.selected_index);
    const bool show_live_panel =
        !force_head_2d_inspector &&
        live_queue_active &&
        (selected_is_computing || follow_live_compute_);

    if (show_live_panel) {
        Canvas& lc = ui.canvas("live_iter_viewport", preview_box);
        lc.rect(preview_box, Ink::Panel, 6.f);
        lc.frame(preview_box, Ink::Apricot, 6.f, 1.5f);

        const float hdr_h = 30.f;
        const float ftr_h = 22.f;
        const Box hdr_box{preview_box.x + 6.f, preview_box.y + 5.f, preview_box.w - 12.f, hdr_h};
        const Box img_box{preview_box.x + 6.f, preview_box.y + hdr_h + 6.f, preview_box.w - 12.f,
                          std::max(60.f, preview_box.h - hdr_h - ftr_h - 14.f)};
        const Box ftr_box{preview_box.x + 6.f, preview_box.y + preview_box.h - ftr_h - 4.f, preview_box.w - 12.f, ftr_h};

        const float pulse = 0.55f + 0.45f * std::sin(static_cast<float>(last_time_) * 6.0f);
        lc.circle({hdr_box.x + 10.f, hdr_box.y + 13.f}, 5.f, Paint(Ink::Apricot, pulse));
        char live_hdr[220];
        if (live_iter_image_id_.valid() && live_iter_total_ > 0) {
            std::snprintf(live_hdr, sizeof(live_hdr), "LIVE: %s  |  %s [%d/%d]  |  IoU %.1f%% · kp %.1fpx",
                          live_iter_clip_.empty() ? active_action_label_.c_str() : live_iter_clip_.c_str(),
                          live_iter_phase_.c_str(), live_iter_step_, live_iter_total_,
                          live_iter_iou_, live_iter_kp_err_);
        } else {
            const double elapsed = std::max(0.0, last_time_ - job_start_time_);
            std::snprintf(live_hdr, sizeof(live_hdr), "LIVE: %s  |  Preparing FitNet & masks... (%.1fs)",
                          live_iter_clip_.empty() ? active_action_label_.c_str() : live_iter_clip_.c_str(),
                          elapsed);
        }
        lc.textFit({hdr_box.x + 22.f, hdr_box.y + 6.f}, live_hdr, hdr_box.w - 28.f, Ink::Text, Font::Label, Align::Left);

        if (live_iter_image_id_.valid()) {
            ui.image(live_iter_image_id_, img_box, ithaca::view::ImageFit::Contain);
        } else {
            const float cx = img_box.x + img_box.w * 0.5f;
            const float cy = img_box.y + img_box.h * 0.46f;
            const float a0 = static_cast<float>(last_time_) * 4.8f;
            lc.arc({cx, cy}, 20.f, a0, a0 + 4.4f, Ink::Apricot, 3.2f);
            lc.text({cx, cy + 34.f}, "Starting next clip in live fit view...", Ink::Hint, Font::Label, Align::Center);
        }

        lc.textFit({ftr_box.x + 4.f, ftr_box.y + 3.f},
                   "Blue = Video GT contour  |  Green = 3D Mesh fit  |  Yellow = Skeleton  |  Orange = 2D keypoints",
                   ftr_box.w - 8.f, Ink::Hint, Font::Label, Align::Center);
    } else if (preview_clip_.empty() && busy) {
        Canvas& lc = ui.canvas("loading_placeholder", preview_box);
        lc.rect(preview_box, Ink::Panel, 6.f);
        lc.frame(preview_box, Ink::Apricot, 6.f, 1.5f);
        const float cx = preview_box.x + preview_box.w * 0.5f;
        const float cy = preview_box.y + preview_box.h * 0.44f;
        const float a0 = static_cast<float>(last_time_) * 4.8f;
        lc.arc({cx, cy}, 22.f, a0, a0 + 4.4f, Ink::Apricot, 3.5f);
        char lmsg[192];
        const double elapsed = std::max(0.0, last_time_ - job_start_time_);
        std::snprintf(lmsg, sizeof(lmsg), "COMPUTING: %s (%.1fs)",
                      loading_clip_label_.empty() ? active_action_label_.c_str() : loading_clip_label_.c_str(),
                      elapsed);
        lc.text({cx, cy + 36.f}, lmsg, Ink::Apricot, Font::Label, Align::Center);
    } else if (!force_head_2d_inspector) {
        // Fixed 50/50 vertical split layout for EVERY clip and EVERY scene mode:
        //   Top half    = active synthesized view (Wireframe / Textured Avatar / Contour / Just Meshes)
        //   Bottom half = ALWAYS the synchronized original video of this fit (or placeholder if not yet extracted)
        const float gap = 6.f;
        const float top_h = std::max(60.f, (preview_box.h - gap) * 0.50f);
        const float bot_h = std::max(60.f, preview_box.h - gap - top_h);
        const Box top_box{preview_box.x, preview_box.y, preview_box.w, top_h};
        const Box bot_box{preview_box.x, preview_box.y + top_h + gap, preview_box.w, bot_h};

        if (view_mode_ == ViewMode::Contour && aligned_avatar_image_id_.valid()) {
            Canvas& tc = ui.canvas("contour_tricolor_top", top_box);
            tc.rect(top_box, Ink::Trough, 6.f);
            tc.frame(top_box, Ink::Line, 6.f, 1.f);
            ui.image(aligned_avatar_image_id_, top_box.inset(3.f), ithaca::view::ImageFit::Contain);
        } else if (has_hw_3d) {
            drawViewport3D(ui, top_box);
        } else {
            PreviewRenderOptions ropts;
            ropts.view_mode = view_mode_;
            ropts.show_capsules = show_capsules_;
            ropts.show_video_compare = false;
            ropts.overlay_image_id = {};
            ropts.aligned_avatar_image_id = aligned_avatar_image_id_;
            ropts.textured_image_id = textured_image_id_;
            drawAvatarPreview3D(
                ui,
                top_box,
                controls_,
                preview_clip_.empty() ? nullptr : &preview_clip_,
                &playback_,
                head_summary_.loaded ? &head_summary_ : nullptr,
                ropts);
        }

        Canvas& vc = ui.canvas("original_video_bottom", bot_box);
        vc.rect(bot_box, Ink::Panel, 6.f);
        vc.frame(bot_box, Ink::Line, 6.f, 1.f);
        if (has_video_panel) {
            ui.image(overlay_image_id_, bot_box.inset(3.f), ithaca::view::ImageFit::Contain);
        } else {
            const float vcx = bot_box.x + bot_box.w * 0.5f;
            const float vcy = bot_box.y + bot_box.h * 0.5f;
            vc.text({vcx, vcy - 10.f}, "ORIGINAL VIDEO (not cached for this clip)", Paint(Ink::Text, 0.65f), Font::Label, Align::Center);
            vc.text({vcx, vcy + 10.f}, "Re-run Export Preview / NN Fit to generate video & contour frames", Paint(Ink::Text, 0.45f), Font::Small, Align::Center);
        }
    } else {
        PreviewRenderOptions ropts;
        ropts.view_mode = view_mode_;
        ropts.show_capsules = show_capsules_;
        ropts.show_video_compare = show_video_compare_;
        const ithaca::view::ImageId active_head_img =
            (head_view_mode_ == 1 && head_render_id_.valid()) ? head_render_id_ : head_texture_id_;
        ropts.show_head_texture = (selected_tab_ == 3 && (head_view_mode_ == 1 || head_view_mode_ == 2) && active_head_img.valid());
        ropts.show_head_3d = (selected_tab_ == 3 && head_view_mode_ == 3 && head_summary_.loaded && !head_summary_.preview_points.empty());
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
    const int last_rc = runner_.lastExitCode();
    const Box sb = layout.row(3);
    char metrics_buf[140] = "";
    if (preview_clip_.mean_iou_pct > 0.0f || preview_clip_.mean_kp_err_px > 0.0f ||
        preview_clip_.collision_mm > 0.0f || preview_clip_.footprint_err_mm > 0.0f) {
        std::snprintf(metrics_buf, sizeof(metrics_buf), " | IoU=%.1f%% kp=%.1fpx coll=%.1fmm foot=%.1fmm",
                      preview_clip_.mean_iou_pct, preview_clip_.mean_kp_err_px,
                      preview_clip_.collision_mm, preview_clip_.footprint_err_mm);
    }
    char job_buf[48];
    if (busy) {
        std::snprintf(job_buf, sizeof(job_buf), "RUNNING");
    } else if (last_rc != 0) {
        std::snprintf(job_buf, sizeof(job_buf), "FAILED (exit %d)", last_rc);
    } else {
        std::snprintf(job_buf, sizeof(job_buf), "IDLE");
    }
    char sbuf[420];
    if (preview_clip_.diag3d.valid) {
        const auto& d3 = preview_clip_.diag3d;
        std::snprintf(
            sbuf, sizeof(sbuf),
            "3D: %s (%dfr%s) | Nohy dZ %.0f/%.0fcm | Podl %.1fcm | Ruce dZ %.0f/%.0fcm | Kyc %.0f° | Lok %.0f°/Pr %.0f° | Tw %.0f°/%.0f° | Fal %.1f%%",
            preview_clip_.empty() ? "procedural" : preview_clip_.source_name.c_str(),
            preview_clip_.frameCount(),
            metrics_buf,
            d3.foot_dz_l_cm, d3.foot_dz_r_cm, d3.foot_y_cm,
            d3.hand_dz_l_cm, d3.hand_dz_r_cm,
            d3.hip_fl_deg, d3.elb_fl_deg, d3.protr_deg,
            d3.twist_med_deg, d3.twist_max_deg, d3.falesny_pohyb_pct);
    } else {
        std::snprintf(sbuf, sizeof(sbuf), "Tab: %s | Job: %s | 3D: %s (%d fr%s) | Treadmill: %s",
                      tab_names[selected_tab_], job_buf,
                      preview_clip_.empty() ? "procedural" : preview_clip_.source_name.c_str(),
                      preview_clip_.frameCount(),
                      metrics_buf,
                      controls_.treadmill_mode ? "ON" : "OFF");
    }
    ui.place({sb.x, sb.y + 3.f, sb.w, 18.f});
    const bool diag_warn = preview_clip_.diag3d.valid && (
        std::abs(preview_clip_.diag3d.foot_y_cm) > 4.0f ||
        preview_clip_.diag3d.twist_med_deg > 18.0f ||
        preview_clip_.diag3d.falesny_pohyb_pct > 8.0f);
    if ((!busy && last_rc != 0) || diag_warn) {
        ui.textFont(Font::Label, sbuf, Ink::Rose);
    } else if (preview_clip_.diag3d.valid) {
        ui.textFont(Font::Label, sbuf, Ink::Sage);
    } else {
        ui.hint(sbuf);
    }
    (void)services_;
}

std::string computePipelineFingerprint(const std::string& repo_root) {
    static constexpr const char* kFiles[5] = {
        "python/src/avatar_one/sdk/nn/refine.py",
        "python/src/avatar_one/sdk/nn/infer.py",
        "python/src/avatar_one/sdk/nn/masks.py",
        "python/src/avatar_one/sdk/fit/contour_slices.py",
        "python/src/avatar_one/sdk/runtime/preview.py",
    };
    const std::filesystem::path root = repo_root.empty() ? std::filesystem::current_path() : std::filesystem::path(repo_root);
    uint64_t h = 14695981039346656037ULL;
    constexpr uint64_t kPrime = 1099511628211ULL;
    for (const char* rel : kFiles) {
        std::ifstream ifs(root / rel, std::ios::binary);
        if (ifs) {
            char buf[8192];
            while (ifs.read(buf, sizeof(buf)) || ifs.gcount() > 0) {
                const std::streamsize n = ifs.gcount();
                for (std::streamsize i = 0; i < n; ++i) {
                    h ^= static_cast<unsigned char>(buf[i]);
                    h *= kPrime;
                }
            }
        }
        h ^= 0xFFULL;
        h *= kPrime;
    }
    std::error_code ec;
    const auto ckpt = root / "data/derived/editor/fitnet_teacher.pt";
    if (std::filesystem::is_regular_file(ckpt, ec)) {
        const std::string sz = std::to_string(std::filesystem::file_size(ckpt, ec));
        for (char ch : sz) {
            h ^= static_cast<unsigned char>(ch);
            h *= kPrime;
        }
    }
    char out[24];
    std::snprintf(out, sizeof(out), "%016llx", static_cast<unsigned long long>(h));
    return std::string(out);
}

}  // namespace avatar_one::ui
