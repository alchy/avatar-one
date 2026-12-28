// @component avatar-one-ui-app
// @purpose   AvatarOneApp lifecycle, frame tick, disk auto-reload, and image slot management.
// @depends   avatar-one-ui-core, gui, view
#include "avatar_one/avatar_one_app.h"
#include "avatar_one/pipeline_hash.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <utility>

namespace avatar_one::ui {

using namespace ithaca::view;

namespace {

void releaseImageSlot(ithaca::gui::AppServices& services, ImageId& id, std::string& loaded_path) {
    if (id.valid()) {
        services.images().release(id);
        id = {};
    }
    loaded_path.clear();
}

void syncImageSlot(ithaca::gui::AppServices& services, const std::string& want, std::string& loaded_path, ImageId& id) {
    if (want == loaded_path) return;
    releaseImageSlot(services, id, loaded_path);
    loaded_path = want;
    if (!want.empty() && std::filesystem::exists(want)) {
        if (auto res = services.images().load(want); res.ok()) {
            id = res.value();
        }
    }
}

std::string resolveImageField(const std::string& repo_root, const std::string& field) {
    if (field.empty()) return {};
    const std::filesystem::path p(field);
    if (p.is_absolute() || repo_root.empty()) return field;
    return (std::filesystem::path(repo_root) / field).string();
}

std::string joinRepoPath(const std::string& repo_root, const std::string& rel) {
    if (repo_root.empty()) return rel;
    return (std::filesystem::path(repo_root) / rel).string();
}

}  // namespace

AvatarOneApp::AvatarOneApp(ithaca::gui::AppServices& services, WorkflowConfig config, bool enable_head)
    : services_(services),
      config_(config),
      runner_(std::move(config)),
      head_mod_(createHeadModule(config_.repo_root, enable_head)),
      ctl_(joinRepoPath(config_.repo_root, "data/derived/editor/ctl.ndjson"),
           joinRepoPath(config_.repo_root, "data/derived/editor/ctl_state.json"),
           /*seek_to_end=*/true),
      live_preview_(config_.repo_root) {
    // Never use swap_interval=1 on macOS OpenGL: occluded windows deadlock inside CGLFlushDrawable!
    current_max_fps_ = 60.0f;
    services_.setFramePacing({/*swap_interval=*/0, /*max_fps=*/current_max_fps_});
    services_.setWindowVisible(true);
    clips_index_path_ = resolvePath("data/derived/editor/clips_index.json");
    preview_json_path_ = resolvePath("data/derived/editor/preview_frames.json");
    gestures_json_path_ = resolvePath("data/derived/editor/body/gestures.json");
    head_summary_path_ = resolvePath("data/derived/editor/head_fit_summary.json");
    head_texture_path_ = resolvePath("data/derived/editor/head_texture.png");
    head_render_path_ = resolvePath("data/derived/editor/head_render.png");
    preview_mesh_bin_path_ = resolvePath("data/derived/editor/preview_mesh.bin");
    preview_mesh_json_path_ = resolvePath("data/derived/editor/preview_mesh.json");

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

    scene_vp_.init(services_);

    // Default UX: start with 1:1 camera alignment when Video Compare is active
    controls_.cam_yaw_deg = 0.0f;
    controls_.cam_pitch_deg = 0.0f;
    controls_.treadmill_mode = false;
    scene_vp_.syncCameraSliders(controls_.cam_yaw_deg, controls_.cam_pitch_deg);

    if (std::filesystem::exists(clips_index_path_) && catalog_.loadFromFile(clips_index_path_) &&
        !catalog_.clips.empty()) {
        // Clips index already exists on disk: open the selected clip immediately without blanking
        // the viewport on a redundant startup `scan-clips` subprocess!
        initial_scan_done_ = true;
        enqueueStaleClips();
        if (const ClipEntry* sel = catalog_.selected(); sel != nullptr && isClipCacheFresh(*sel)) {
            selectClipEntry(catalog_.selected_index, /*busy=*/false);
        }
    } else {
        reloadOutputsFromDisk();
        reloadMesh3DFromDisk();
    }
    writeControlState();
}

AvatarOneApp::~AvatarOneApp() {
    runner_.cancel();
}

std::string AvatarOneApp::resolvePath(const std::string& rel) const {
    return joinRepoPath(config_.repo_root, rel);
}

void AvatarOneApp::releaseImages() {
    releaseImageSlot(services_, overlay_image_id_, loaded_overlay_path_);
    releaseImageSlot(services_, aligned_avatar_image_id_, loaded_aligned_path_);
    releaseImageSlot(services_, textured_image_id_, loaded_textured_path_);
    releaseImageSlot(services_, head_texture_id_, loaded_head_tex_path_);
    releaseImageSlot(services_, head_render_id_, loaded_head_render_path_);
    live_preview_.releaseImage(services_);
    scene_vp_.releaseTextures(services_);
}

void AvatarOneApp::reloadMesh3DFromDisk() {
    std::error_code ec;
    if (!std::filesystem::exists(preview_mesh_bin_path_, ec)) return;
    const auto mt = std::filesystem::last_write_time(preview_mesh_bin_path_, ec);
    if (!ec) {
        mesh_bin_mtime_ = mt;
        has_mesh_bin_mtime_ = true;
    }
    scene_vp_.requestReloadFromDisk(
        config_.repo_root,
        preview_mesh_bin_path_,
        preview_mesh_json_path_);
}

void AvatarOneApp::clearActivePreview() {
    preview_clip_ = PreviewClip{};
    scene_vp_.clearMesh();
    releaseImageSlot(services_, overlay_image_id_, loaded_overlay_path_);
    releaseImageSlot(services_, aligned_avatar_image_id_, loaded_aligned_path_);
    releaseImageSlot(services_, textured_image_id_, loaded_textured_path_);
    has_preview_mtime_ = false;
    has_mesh_bin_mtime_ = false;
}

void AvatarOneApp::syncOverlayImage() {
    std::string want_overlay;
    std::string want_aligned;
    std::string want_textured;
    if (!preview_clip_.empty()) {
        const int idx = std::clamp(playback_.frame_index, 0, preview_clip_.frameCount() - 1);
        const auto& fr = preview_clip_.frames[static_cast<size_t>(idx)];
        want_overlay = resolveImageField(config_.repo_root, fr.overlay_image);
        if (view_mode_ == ViewMode::Contour) {
            want_aligned = resolveImageField(config_.repo_root, fr.aligned_avatar_image);
        }
        if (view_mode_ == ViewMode::Textured) {
            want_textured = resolveImageField(config_.repo_root, fr.textured_image);
        }
    }
    syncImageSlot(services_, want_overlay, loaded_overlay_path_, overlay_image_id_);
    syncImageSlot(services_, want_aligned, loaded_aligned_path_, aligned_avatar_image_id_);
    syncImageSlot(services_, want_textured, loaded_textured_path_, textured_image_id_);
    if (selected_tab_ == 3) {
        if (std::filesystem::exists(head_texture_path_)) {
            syncImageSlot(services_, head_texture_path_, loaded_head_tex_path_, head_texture_id_);
        }
        if (std::filesystem::exists(head_render_path_)) {
            syncImageSlot(services_, head_render_path_, loaded_head_render_path_, head_render_id_);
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

void AvatarOneApp::openImportDialog() {
    if (import_dialog_id_ == 0) {
        import_dialog_id_ = services_.dialogs().openFile(
            {{"Videos", "mp4;mov;mkv;avi"}},
            resolvePath("data/raw"),
            false);
    }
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
        resolvePath("data/derived/editor/gestures.json"),
        resolvePath("out/gestures.json"),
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

void AvatarOneApp::checkDiskAutoReload() {
    live_preview_.poll(services_, runner_.running() && active_action_tag_ == "infer-nn");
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

void AvatarOneApp::onFrameBegin(const FrameInfo& frame) {
    float dt_s = 0.0f;
    if (last_time_ > 0.0) {
        dt_s = static_cast<float>(frame.time - last_time_);
        controls_.tick(dt_s);
        playback_.tick(dt_s, preview_clip_, controls_.walk_speed);
    }
    last_time_ = frame.time;

    (void)scene_vp_.pumpAsyncLoad(services_, playback_.frame_index, controls_.treadmill_mode, view_mode_);

    const bool active_loop = services_.systemState().window_focused || playback_.playing ||
                             runner_.running() || scene_vp_.isLoading();
    const float want_fps = active_loop ? 60.0f : 20.0f;
    if (want_fps != current_max_fps_) {
        current_max_fps_ = want_fps;
        services_.setFramePacing({/*swap_interval=*/0, /*max_fps=*/current_max_fps_});
    }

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
                const std::filesystem::path raw_dir = resolvePath("data/raw");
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
    scene_vp_.shutdown(services_);
    releaseImages();
}

}  // namespace avatar_one::ui
