// @component avatar-one-ui-app
// @purpose   AvatarOneApp job orchestration, per-clip stale cache queue, and NDJSON control API polling.
// @depends   avatar-one-ui-core, gui, view
#include "avatar_one/avatar_one_app.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace avatar_one::ui {

namespace {

std::vector<std::string> buildInferArgs(
    const ClipEntry& c,
    const std::string& out_json,
    const char* avatar_id,
    const std::string& head_bank_dir) {
    std::vector<std::string> args = {"infer-nn", "--arrays", c.arrays_path, "--refine", "50", "--out", out_json};
    if (!c.video_path.empty()) {
        args.push_back("--video");
        args.push_back(c.video_path);
    }
    if (avatar_id != nullptr && avatar_id[0] != '\0') {
        args.push_back("--avatar");
        args.push_back(avatar_id);
    }
    if (!head_bank_dir.empty()) {
        args.push_back("--head-bank");
        args.push_back(head_bank_dir);
    }
    return args;
}

bool extractJsonStrField(std::string_view buf, std::string_view quoted_key, std::string& out) {
    size_t pos = buf.find(quoted_key);
    if (pos == std::string_view::npos) return false;
    pos += quoted_key.size();
    while (pos < buf.size() && (buf[pos] == ' ' || buf[pos] == '\t' || buf[pos] == '\r' || buf[pos] == '\n')) ++pos;
    if (pos >= buf.size() || buf[pos] != ':') return false;
    ++pos;
    while (pos < buf.size() && (buf[pos] == ' ' || buf[pos] == '\t' || buf[pos] == '\r' || buf[pos] == '\n')) ++pos;
    if (pos >= buf.size() || buf[pos] != '"') return false;
    ++pos;
    const size_t start = pos;
    while (pos < buf.size() && buf[pos] != '"') {
        if (buf[pos] == '\\') return false;  // fall back if escaped
        ++pos;
    }
    if (pos >= buf.size()) return false;  // truncated across chunk boundary
    out.assign(buf.substr(start, pos - start));
    return true;
}

bool extractJsonBoolField(std::string_view buf, std::string_view quoted_key, bool& out) {
    size_t pos = buf.find(quoted_key);
    if (pos == std::string_view::npos) return false;
    pos += quoted_key.size();
    while (pos < buf.size() && (buf[pos] == ' ' || buf[pos] == '\t' || buf[pos] == '\r' || buf[pos] == '\n')) ++pos;
    if (pos >= buf.size() || buf[pos] != ':') return false;
    ++pos;
    while (pos < buf.size() && (buf[pos] == ' ' || buf[pos] == '\t' || buf[pos] == '\r' || buf[pos] == '\n')) ++pos;
    if (pos + 4 <= buf.size() && buf.substr(pos, 4) == "true") {
        out = true;
        return true;
    }
    if (pos + 5 <= buf.size() && buf.substr(pos, 5) == "false") {
        out = false;
        return true;
    }
    return false;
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
    if (tag == "fit-body") return "Celková uniformní škála & gesta";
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

}  // namespace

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
    return resolvePath("data/derived/editor/cache/" + safe + "/preview.json");
}

bool AvatarOneApp::isClipCacheFresh(const ClipEntry& c) const {
    const std::string cache_json = clipCachePreviewPath(c);
    const std::filesystem::path cache_dir = std::filesystem::path(cache_json).parent_path();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(cache_json, ec) ||
        !std::filesystem::is_regular_file(cache_dir / "preview_mesh.bin", ec)) {
        return false;
    }
    const bool need_video = !c.video_path.empty() && std::filesystem::is_regular_file(c.video_path, ec);
    if (need_video && !std::filesystem::is_directory(cache_dir / "aligned_frames", ec)) {
        return false;
    }
    try {
        std::ifstream ifs(cache_json, std::ios::binary);
        if (!ifs) return false;

        // 1) Fast check on first 4096 bytes (0 DOM allocation on GUI thread)
        char head_buf[4096];
        ifs.read(head_buf, sizeof(head_buf));
        const auto head_n = ifs.gcount();
        if (head_n <= 0) return false;
        std::string_view head_sv(head_buf, static_cast<size_t>(head_n));
        const size_t first_ch = head_sv.find_first_not_of(" \t\r\n");
        if (first_ch == std::string_view::npos || head_sv[first_ch] != '{') return false;

        std::string h;
        bool has_ov = false;
        bool found_hash = extractJsonStrField(head_sv, "\"pipeline_hash\"", h);
        if (found_hash && h != pipeline_hash_) return false;
        bool found_ov = !need_video || extractJsonBoolField(head_sv, "\"has_video_overlay\"", has_ov);
        if (need_video && found_ov && !has_ov) return false;
        if (found_hash && found_ov) return !h.empty();

        // 2) Stream-scan 64 KB chunks with 128-byte overlap before falling back to full JSON DOM parse
        constexpr size_t kChunkSz = 65536;
        constexpr size_t kOverlap = 128;
        std::string window(head_sv.substr(head_sv.size() > kOverlap ? head_sv.size() - kOverlap : 0));
        std::vector<char> chunk(kChunkSz);
        while (ifs.read(chunk.data(), static_cast<std::streamsize>(kChunkSz)) || ifs.gcount() > 0) {
            const size_t got = static_cast<size_t>(ifs.gcount());
            window.append(chunk.data(), got);
            if (!found_hash) {
                found_hash = extractJsonStrField(window, "\"pipeline_hash\"", h);
                if (found_hash && h != pipeline_hash_) return false;
            }
            if (!found_ov) {
                found_ov = extractJsonBoolField(window, "\"has_video_overlay\"", has_ov);
                if (found_ov && !has_ov) return false;
            }
            if (found_hash && found_ov) return !h.empty();
            if (window.size() > kOverlap) {
                window.erase(0, window.size() - kOverlap);
            }
        }

        // 3) Fallback to full JSON parse only if keys were not matched by fast substring scan
        const auto fsz = std::filesystem::file_size(cache_json, ec);
        if (ec || fsz > 4ULL * 1024ULL * 1024ULL) return false;
        ifs.clear();
        ifs.seekg(0, std::ios::beg);
        const auto j = nlohmann::json::parse(ifs, nullptr, false);
        if (j.is_discarded() || !j.is_object()) return false;
        h = j.value("pipeline_hash", std::string{});
        if (h.empty() || h != pipeline_hash_) return false;
        if (need_video && !j.value("has_video_overlay", false)) return false;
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
        // Never show a stale segment for the active clip
        loading_clip_label_ = catalog_.clips[static_cast<size_t>(sel)].name;
        clearActivePreview();
    }
    // On-demand by default so opening the GUI does not dump 69 x ~200 MB into editor/cache/.
    // Set AVATAR_ONE_BG_PREWARM=<N> (or "all") to prewarm background clips up to N.
    int max_bg = 0;
    if (const char* env_pw = std::getenv("AVATAR_ONE_BG_PREWARM")) {
        if (std::string(env_pw) == "all") {
            max_bg = n;
        } else {
            max_bg = std::max(0, std::atoi(env_pw));
        }
    }
    int added_bg = 0;
    for (int i = 0; i < n && added_bg < max_bg; ++i) {
        if (i == sel) continue;
        const auto& c = catalog_.clips[static_cast<size_t>(i)];
        if (!c.arrays_path.empty() && !isClipCacheFresh(c)) {
            stale_recompute_queue_.push_back(i);
            ++added_bg;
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
        const std::string hb = (head_mod_ != nullptr) ? head_mod_->activeBankDir() : std::string{};
        startAction("infer-nn", buildInferArgs(c, cache_json, currentAvatarId(), hb));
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
    const std::string cache_bin = (cache_dir / "preview_mesh.bin").string();
    const std::string cache_mesh_json = (cache_dir / "preview_mesh.json").string();

    const bool cache_valid = !force_rebuild && isClipCacheFresh(c);
    if (cache_valid) {
        if (preview_json_path_ == cache_json && !preview_clip_.empty()) {
            preview_mesh_bin_path_ = cache_bin;
            preview_mesh_json_path_ = cache_mesh_json;
            loading_clip_label_.clear();
            reloadMesh3DFromDisk();
            return;
        }
        preview_json_path_ = cache_json;
        preview_mesh_bin_path_ = cache_bin;
        preview_mesh_json_path_ = cache_mesh_json;
        loading_clip_label_.clear();
        clearActivePreview();
        reloadOutputsFromDisk();
        reloadMesh3DFromDisk();
        return;
    }

    preview_json_path_ = cache_json;
    preview_mesh_bin_path_ = cache_bin;
    preview_mesh_json_path_ = cache_mesh_json;

    if (!c.arrays_path.empty()) {
        loading_clip_label_ = c.name;
        clearActivePreview();
        if (!busy) {
            active_recompute_clip_idx_ = idx;
            const std::string hb = (head_mod_ != nullptr) ? head_mod_->activeBankDir() : std::string{};
            startAction("infer-nn", buildInferArgs(c, preview_json_path_, currentAvatarId(), hb));
        } else {
            stale_recompute_queue_.push_front(idx);
        }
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
        if (exit_code == 0) {
            if (active_action_tag_ == "fit-motion" || active_action_tag_ == "fit-body") {
                preview_json_path_ = resolvePath("data/derived/editor/preview_frames.json");
                preview_mesh_bin_path_ = resolvePath("data/derived/editor/preview_mesh.bin");
                preview_mesh_json_path_ = resolvePath("data/derived/editor/preview_mesh.json");
            } else if (active_action_tag_ == "train-muscle-rl") {
                preview_json_path_ = resolvePath("data/derived/editor/muscle_rl/preview.json");
                preview_mesh_bin_path_ = resolvePath("data/derived/editor/muscle_rl/preview_mesh.bin");
                preview_mesh_json_path_ = resolvePath("data/derived/editor/muscle_rl/preview_mesh.json");
            } else if (active_action_tag_ == "render-head") {
                head_view_mode_ = 1;
            }
        }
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
    int last_select_clip_cmd = -1;
    int last_screenshot_cmd = -1;
    for (int ci = 0; ci < static_cast<int>(cmds.size()); ++ci) {
        if (cmds[static_cast<size_t>(ci)].cmd == "select_clip" && !cmds[static_cast<size_t>(ci)].id.empty()) {
            last_select_clip_cmd = ci;
        } else if (cmds[static_cast<size_t>(ci)].cmd == "screenshot" && !cmds[static_cast<size_t>(ci)].path.empty()) {
            last_screenshot_cmd = ci;
        }
    }
    for (int ci = 0; ci < static_cast<int>(cmds.size()); ++ci) {
        const auto& c = cmds[static_cast<size_t>(ci)];
        ++ctl_commands_processed_;
        if (c.cmd == "tab" && c.tab_index >= 0 && c.tab_index < 6) {
            applyTabViewDefaults(c.tab_index);
        } else if (c.cmd == "select_clip" && !c.id.empty()) {
            if (ci != last_select_clip_cmd) continue;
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
                const std::string hb = (head_mod_ != nullptr) ? head_mod_->activeBankDir() : std::string{};
                if (sel != nullptr && !sel->arrays_path.empty()) {
                    args = buildInferArgs(*sel, preview_json_path_, currentAvatarId(), hb);
                } else {
                    args.push_back("--out");
                    args.push_back(preview_json_path_);
                    args.push_back("--avatar");
                    args.push_back(currentAvatarId());
                    if (!hb.empty()) {
                        args.push_back("--head-bank");
                        args.push_back(hb);
                    }
                }
            } else if (c.id == "train-muscle-rl") {
                if (sel != nullptr && !sel->arrays_path.empty()) {
                    args.push_back("--arrays");
                    args.push_back(sel->arrays_path);
                }
                args.push_back("--out");
                args.push_back(resolvePath("data/derived/editor/muscle_rl/preview.json"));
            } else if (c.id == "run-behavior") {
                args.push_back("--program");
                args.push_back(resolvePath("examples/behaviors/studio_welcome.json"));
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
            if (ci != last_screenshot_cmd) continue;
            services_.requestScreenshot(c.path);
        } else if (c.cmd == "quit") {
            writeControlState();
            services_.requestQuit();
            return;
        }
    }
    writeControlState();
}

}  // namespace avatar_one::ui
