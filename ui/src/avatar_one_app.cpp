// @component avatar-one-ui-app
// @purpose   Real 3D AvatarOne editor over ithaca::view::Ui (real clips, 3D skeleton+face player, timeline, cues).
// @depends   avatar-one-ui-core, gui, view
#include "avatar_one/avatar_one_app.h"
#include "avatar_one/editor_panels.h"
#include "avatar_one/pipeline_hash.h"
#include "avatar_one/preview_3d.h"

#include <nlohmann/json.hpp>

#include <ithaca/view/format.h>
#include <ithaca/view/grid.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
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
    return p.is_absolute() ? field : resolveOutPath(repo_root, field);
}

std::vector<std::string> buildInferArgs(const ClipEntry& c, const std::string& out_json) {
    std::vector<std::string> args = {"infer-nn", "--arrays", c.arrays_path, "--refine", "50", "--out", out_json};
    if (!c.video_path.empty()) {
        args.push_back("--video");
        args.push_back(c.video_path);
    }
    return args;
}

bool isPreviewRefreshAction(const std::string& tag) {
    static constexpr const char* kRefreshTags[] = {
        "export-preview", "fit-motion", "fit-body", "bake-body", "run-behavior",
        "infer-nn", "gen-motion", "train-muscle-rl", "import-video", "fit-head", "render-head",
    };
    return std::any_of(std::begin(kRefreshTags), std::end(kRefreshTags),
                       [&](const char* t) { return tag == t; });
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
        if (st.status == "running" || st.status == "ok" || st.status == "done" || st.status == "check") {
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

}  // namespace

AvatarOneApp::AvatarOneApp(ithaca::gui::AppServices& services, WorkflowConfig config, bool enable_head)
    : services_(services),
      config_(config),
      runner_(std::move(config)),
      head_mod_(createHeadModule(config_.repo_root, enable_head)),
      ctl_(resolveOutPath(config_.repo_root, "data/derived/editor/ctl.ndjson"),
           resolveOutPath(config_.repo_root, "data/derived/editor/ctl_state.json")),
      live_preview_(config_.repo_root) {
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

    scene_vp_.init(services_);

    reloadOutputsFromDisk();
    reloadMesh3DFromDisk();
    // Default UX: start with 1:1 camera alignment when Video Compare is active
    controls_.cam_yaw_deg = 0.0f;
    controls_.cam_pitch_deg = 0.0f;
    controls_.treadmill_mode = false;
    scene_vp_.syncCameraSliders(controls_.cam_yaw_deg, controls_.cam_pitch_deg);
    writeControlState();
}

AvatarOneApp::~AvatarOneApp() {
    runner_.cancel();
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
    (void)scene_vp_.reloadFromDisk(
        services_,
        config_.repo_root,
        preview_mesh_bin_path_,
        preview_mesh_json_path_,
        playback_.frame_index,
        controls_.treadmill_mode,
        view_mode_);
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
    scene_vp_.clearMesh();
    releaseImageSlot(services_, overlay_image_id_, loaded_overlay_path_);
    releaseImageSlot(services_, aligned_avatar_image_id_, loaded_aligned_path_);
    releaseImageSlot(services_, textured_image_id_, loaded_textured_path_);
    has_preview_mtime_ = false;
    has_mesh_bin_mtime_ = false;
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
        startAction("infer-nn", buildInferArgs(c, cache_json));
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
            startAction("infer-nn", buildInferArgs(c, preview_json_path_));
        } else {
            // Prioritně zařadit na začátek fronty přepočtů
            stale_recompute_queue_.push_front(idx);
        }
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
            resolveOutPath(config_.repo_root, "data/raw"),
            false);
    }
}

void AvatarOneApp::startAction(const std::string& tag, const std::vector<std::string>& args) {
    if (runner_.running()) return;
    live_preview_.clear(services_);
    active_action_tag_ = tag;
    active_action_label_ = actionDisplayName(tag);
    active_job_step_ = selected_tab_;
    job_start_time_ = last_time_;
    last_failed_tag_.clear();
    if (tag == "infer-nn") {
        std::string active_clip_name;
        if (active_recompute_clip_idx_ >= 0 &&
            active_recompute_clip_idx_ < static_cast<int>(catalog_.clips.size())) {
            active_clip_name = catalog_.clips[static_cast<size_t>(active_recompute_clip_idx_)].name;
        }
        live_preview_.beginRun(args, active_clip_name, preview_json_path_);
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
    } else if (isPreviewRefreshAction(active_action_tag_)) {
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
    live_preview_.clear(services_);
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
                scene_vp_.markStyleDirty();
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
    scene_vp_.shutdown(services_);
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
    static constexpr ViewMode kModes[4] = {
        ViewMode::Wireframe, ViewMode::Textured, ViewMode::Contour, ViewMode::JustMeshes};
    static constexpr const char* kModeIds[4] = {"btn_vm_wire", "btn_vm_tex", "btn_vm_cnt", "btn_vm_mesh"};
    static constexpr const char* kVmNames[4] = {"Wireframe", "Textured Avatar", "Contour", "Just Meshes"};
    int active_vm = 3;
    for (int i = 0; i < 4; ++i) {
        if (view_mode_ == kModes[i]) active_vm = i;
    }
    for (int i = 0; i < 4; ++i) {
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "%s%s", active_vm == i ? "● " : "", kVmNames[i]);
        ui.place({box.x + static_cast<float>(i) * (mw + 4.f), y, mw, 26.f});
        if (ui.button(kModeIds[i], lbl).clicked) {
            view_mode_ = kModes[i];
            scene_vp_.markStyleDirty();
            show_video_compare_ = (view_mode_ == ViewMode::Contour);
        }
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
    if (ui.button("btn_cam_preset", kCamLabels[scene_vp_.cameraPreset()]).clicked) {
        scene_vp_.applyCameraPreset(scene_vp_.cameraPreset() + 1, controls_);
    }
    ui.place({box.x + 3.f * (mw + 4.f), y, mw, 22.f});
    if (ui.button("btn_pb_tread", controls_.treadmill_mode ? "Tread: ON" : "Tread: OFF").clicked) {
        controls_.treadmill_mode = !controls_.treadmill_mode;
    }
    y += 24.f;

    // Row 2b: Clear active view + 3D Mesh status indicator
    char vm_status[160];
    ui.place({box.x, y, box.w, 16.f});
    if (scene_vp_.hasMesh()) {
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
            if (ui.button("btn_follow_live", live_preview_.followLive() ? "Live: ON" : "Live: OFF").clicked) {
                live_preview_.toggleFollowLive();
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
        head_summary_.loaded || scene_vp_.hasBodyUvTexture(),
        snap.training().total_steps > 0,
        scene_vp_.hasMesh(),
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
    PanelContext pctx{
        controls_, catalog_, preview_clip_, playback_, gestures_, head_summary_,
        head_mod_.get(), head_view_mode_, video_page_, selected_tab_, last_time_,
        view_mode_, show_video_compare_, config_.repo_root,
        preview_json_path_, preview_mesh_bin_path_, preview_mesh_json_path_, loading_clip_label_,
        overlay_image_id_.valid(), scene_vp_.hasMesh(), currentAvatarId(),
        [this](const std::string& tag, const std::vector<std::string>& args) { startAction(tag, args); },
        [this](int idx, bool b, bool force) { selectClipEntry(idx, b, force); },
        [this]() { openImportDialog(); },
        [this](int tab) { applyTabViewDefaults(tab); },
        [this](int preset) { scene_vp_.applyCameraPreset(preset, controls_); },
        [this]() { clearActivePreview(); },
        [this](bool b) { cycleAvatar(b); },
        [this]() { scene_vp_.markStyleDirty(); },
        [this]() { reloadOutputsFromDisk(); reloadMesh3DFromDisk(); },
    };
    using StepDrawer = void (*)(Ui&, Box, bool, PanelContext&);
    static constexpr StepDrawer kStepDrawers[6] = {
        drawStepVideo, drawStepContours, drawStepMotionFit,
        drawStepHeadUV, drawStepTrainRL, drawStepStudio,
    };
    kStepDrawers[std::clamp(selected_tab_, 0, 5)](ui, step_box, busy, pctx);

    drawLiveProgressMonitor(ui, monitor_box, snap, busy);

    // Right column: matrix playback bar + unified 60fps OpenGL 3D viewport (all 4 Scene Modes)
    syncOverlayImage();
    const float pb_h = 158.f;
    drawPlaybackBar(ui, {right_col.x, right_col.y + 2.f, right_col.w, pb_h});
    const Box preview_box{right_col.x, right_col.y + pb_h + 4.f, right_col.w, right_col.h - pb_h - 6.f};

    const bool force_head_2d_inspector = (selected_tab_ == 3 && head_view_mode_ != 0);
    const bool has_hw_3d = !force_head_2d_inspector && scene_vp_.hasMesh();
    const bool has_video_panel = !force_head_2d_inspector && overlay_image_id_.valid();

    const bool is_live_infer = busy && active_action_tag_ == "infer-nn";
    const bool live_queue_active =
        is_live_infer || (!stale_recompute_queue_.empty() && live_preview_.followLive());
    const bool selected_is_computing =
        is_live_infer &&
        (preview_clip_.empty() ||
         active_recompute_clip_idx_ < 0 ||
         active_recompute_clip_idx_ == catalog_.selected_index);
    const bool show_live_panel =
        !force_head_2d_inspector &&
        live_queue_active &&
        (selected_is_computing || live_preview_.followLive());

    if (show_live_panel) {
        live_preview_.drawPanel(ui, preview_box, last_time_, job_start_time_, active_action_label_);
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
            ui.image(aligned_avatar_image_id_, top_box.inset(3.f), ImageFit::Contain);
        } else if (has_hw_3d) {
            scene_vp_.draw(
                ui, top_box, preview_clip_, playback_, controls_, view_mode_,
                show_capsules_, last_time_, snap, busy,
                [this](Canvas* ov, Box vp_box, const WorkflowState& s, bool b) {
                    drawViewportComputingBadge(ov, vp_box, s, b);
                });
        } else {
            PreviewRenderOptions ropts;
            ropts.view_mode = view_mode_;
            ropts.show_capsules = show_capsules_;
            ropts.show_video_compare = false;
            ropts.aligned_avatar_image_id = aligned_avatar_image_id_;
            ropts.textured_image_id = textured_image_id_;
            drawAvatarPreview3D(ui, top_box, controls_,
                                preview_clip_.empty() ? nullptr : &preview_clip_, &playback_,
                                head_summary_.loaded ? &head_summary_ : nullptr, ropts);
        }

        Canvas& vc = ui.canvas("original_video_bottom", bot_box);
        vc.rect(bot_box, Ink::Panel, 6.f);
        vc.frame(bot_box, Ink::Line, 6.f, 1.f);
        if (has_video_panel) {
            ui.image(overlay_image_id_, bot_box.inset(3.f), ImageFit::Contain);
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
        const ImageId active_head_img =
            (head_view_mode_ == 1 && head_render_id_.valid()) ? head_render_id_ : head_texture_id_;
        ropts.show_head_texture = (selected_tab_ == 3 && (head_view_mode_ == 1 || head_view_mode_ == 2) && active_head_img.valid());
        ropts.show_head_3d = (selected_tab_ == 3 && head_view_mode_ == 3 && head_summary_.loaded && !head_summary_.preview_points.empty());
        ropts.overlay_image_id = overlay_image_id_;
        ropts.aligned_avatar_image_id = aligned_avatar_image_id_;
        ropts.textured_image_id = textured_image_id_;
        ropts.head_texture_id = active_head_img;
        drawAvatarPreview3D(ui, preview_box, controls_,
                            preview_clip_.empty() ? nullptr : &preview_clip_, &playback_,
                            head_summary_.loaded ? &head_summary_ : nullptr, ropts);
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
}

}  // namespace avatar_one::ui
