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

}  // namespace

AvatarOneApp::AvatarOneApp(ithaca::gui::AppServices& services, WorkflowConfig config)
    : services_(services), config_(config), runner_(std::move(config)) {
    clips_index_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/clips_index.json");
    preview_json_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/preview_frames.json");
    gestures_json_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/gestures.json");
    head_summary_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/head_fit_summary.json");
    head_texture_path_ = resolveOutPath(config_.repo_root, "data/derived/editor/head_texture.png");
    reloadOutputsFromDisk();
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
    if (head_texture_id_.valid()) {
        services_.images().release(head_texture_id_);
        head_texture_id_ = {};
        loaded_head_tex_path_.clear();
    }
}

void AvatarOneApp::syncOverlayImage() {
    std::string want_overlay;
    if (show_video_compare_ && !preview_clip_.empty()) {
        const int idx = std::clamp(playback_.frame_index, 0, preview_clip_.frameCount() - 1);
        const std::string& raw = preview_clip_.frames[static_cast<size_t>(idx)].overlay_image;
        if (!raw.empty()) {
            const std::filesystem::path p(raw);
            want_overlay = p.is_absolute() ? raw : resolveOutPath(config_.repo_root, raw);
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
        if (preview_clip_.loadFromFile(preview_json_path_)) {
            playback_.resetForClip(preview_clip_);
            if (!preview_clip_.gestures.empty()) {
                gestures_.items = preview_clip_.gestures;
            }
        }
    }
    if (std::filesystem::exists(gestures_json_path_)) {
        (void)gestures_.loadFromFile(gestures_json_path_);
    }
    if (std::filesystem::exists(head_summary_path_)) {
        (void)head_summary_.loadFromFile(head_summary_path_);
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
               active_action_tag_ == "run-behavior" ||
               active_action_tag_ == "infer-nn" ||
               active_action_tag_ == "fit-head") {
        reloadOutputsFromDisk();
    }
    active_action_tag_.clear();
}

void AvatarOneApp::onFrameBegin(const FrameInfo& frame) {
    float dt_s = 0.0f;
    if (last_time_ > 0.0) {
        dt_s = static_cast<float>(frame.time - last_time_);
        controls_.tick(dt_s);
        playback_.tick(dt_s, preview_clip_);
    }
    last_time_ = frame.time;

    if (!initial_scan_done_ && !runner_.running()) {
        initial_scan_done_ = true;
        startAction("scan-clips", {"scan-clips"});
    }

    const bool running_now = runner_.running();
    if (was_running_ && !running_now) {
        onJobFinished();
    }
    was_running_ = running_now;
}

void AvatarOneApp::onShutdown() {
    runner_.cancel();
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

    ui.place({box.x, box.y + 4.f, std::max(180.f, box.w - 310.f), 22.f});
    ui.textFont(Font::Label, label, sel != nullptr ? Ink::Text : Ink::Hint);

    const float rx = box.x + box.w - 304.f;
    ui.place({rx, box.y, 64.f, 26.f});
    if (ui.button("btn_clip_prev", "< Prev").clicked && !catalog_.clips.empty()) {
        catalog_.selectPrev();
        if (const ClipEntry* c = catalog_.selected()) controls_.clip_path = c->arrays_path;
    }
    ui.place({rx + 70.f, box.y, 64.f, 26.f});
    if (ui.button("btn_clip_next", "Next >").clicked && !catalog_.clips.empty()) {
        catalog_.selectNext();
        if (const ClipEntry* c = catalog_.selected()) controls_.clip_path = c->arrays_path;
    }
    ui.place({rx + 140.f, box.y, 164.f, 26.f});
    if (ui.button("btn_load_3d", "Load 3D Preview").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        startAction("export-preview", {"export-preview", "--arrays", sel->arrays_path, "--out", preview_json_path_});
    }
}

void AvatarOneApp::drawGestureController(Ui& ui, Box box, bool busy) {
    float y = box.y;
    ui.place({box.x, y, box.w, 20.f});
    ui.textFont(Font::Label, "Gestures (trigger live 3D animation or add to Behavior Cues):", Ink::Label);
    y += 22.f;

    const char* g_ids[5] = {"g_nod", "g_shake", "g_shrug", "g_tilt", "g_open"};
    const char* g_names[5] = {"nod", "shake", "shrug", "tilt", "open_hands"};
    const float bw = std::min(106.f, (box.w - 32.f) / 5.f);
    for (int i = 0; i < 5; ++i) {
        ui.place({box.x + static_cast<float>(i) * (bw + 6.f), y, bw, 26.f});
        if (ui.button(g_ids[i], g_names[i]).clicked) {
            controls_.triggerGesture(g_names[i]);
        }
    }
    y += 32.f;

    const float sw = std::min(box.w * 0.48f, 260.f);
    const float rx = box.x + sw + 12.f;

    ui.place({box.x, y, sw, 22.f});
    ui.sliderFloat("sl_jaw", "Jaw open", controls_.jaw_open, SliderSpec{0.f, 1.f, 0.f, "%.2f"});
    ui.place({rx, y, sw, 22.f});
    ui.sliderFloat("sl_smile", "Smile", controls_.smile, SliderSpec{0.f, 1.f, 0.15f, "%.2f"});
    y += 26.f;

    ui.place({box.x, y, sw, 22.f});
    ui.sliderFloat("sl_brow", "Brow raise", controls_.brow_raise, SliderSpec{-1.f, 1.f, 0.f, "%.2f"});
    ui.place({rx, y, sw, 22.f});
    ui.sliderFloat("sl_blink", "Blink", controls_.blink, SliderSpec{0.f, 1.f, 0.f, "%.2f"});
    y += 26.f;

    ui.place({box.x, y, sw, 22.f});
    ui.sliderFloat("sl_gyaw", "Gaze yaw", controls_.gaze_yaw, SliderSpec{-0.6f, 0.6f, 0.f, "%.2f"});
    ui.place({rx, y, sw, 22.f});
    ui.sliderFloat("sl_gpitch", "Gaze pitch", controls_.gaze_pitch, SliderSpec{-0.4f, 0.4f, 0.f, "%.2f"});
    y += 30.f;

    // Multi-cue Behavior editor bar
    char cue_btn[64];
    std::snprintf(cue_btn, sizeof(cue_btn), "+ Add Cue (%zu)", controls_.cues.size());
    ui.place({box.x, y, 125.f, 26.f});
    if (ui.button("btn_add_cue", cue_btn).clicked) {
        controls_.addCurrentCue();
    }
    ui.place({box.x + 131.f, y, 76.f, 26.f});
    if (ui.button("btn_undo_cue", "Undo").clicked) {
        controls_.removeLastCue();
    }
    ui.place({box.x + 213.f, y, 86.f, 26.f});
    if (ui.button("btn_reset_expr", "Reset").clicked) {
        controls_.resetExpression();
        controls_.clearCues();
    }
    ui.place({box.x + 305.f, y, 195.f, 26.f});
    if (ui.button("btn_export_beh", "Save & Run Behavior -> 3D").clicked && !busy) {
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
    y += 34.f;

    // Real extracted gestures from gestures.json (click to play that exact clip segment in 3D!)
    if (!gestures_.items.empty()) {
        ui.place({box.x, y, box.w, 20.f});
        ui.textFont(Font::Label, "Extracted Real Gestures (click to play segment in 3D):", Ink::Label);
        y += 22.f;
        const size_t max_show = std::min<size_t>(gestures_.items.size(), 4);
        const float gw = std::min(140.f, (box.w - 24.f) / static_cast<float>(max_show));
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
        ui.place({box.x, box.y, 150.f, 30.f});
        if (ui.button("btn_scan_clips", "Scan Real Clips").clicked) {
            startAction("scan-clips", {"scan-clips"});
        }
        ui.place({box.x + 158.f, box.y, 150.f, 30.f});
        if (ui.button("btn_list_actions", "List SDK Actions").clicked) {
            startAction("list-actions", {"list-actions"});
        }
        ui.place({box.x + 316.f, box.y, 150.f, 30.f});
        if (ui.button("btn_sdk_ver", "SDK Version").clicked) {
            startAction("version", {"--version"});
        }
    } else if (selected_tab_ == 1) {
        ui.place({box.x, box.y, 175.f, 30.f});
        if (ui.button("btn_fit_motion", "Fit Motion (spacetime)").clicked) {
            std::vector<std::string> args = {"fit-motion"};
            if (sel != nullptr && !sel->arrays_path.empty()) {
                args.push_back("--arrays");
                args.push_back(sel->arrays_path);
            }
            startAction("fit-motion", args);
        }
        ui.place({box.x + 183.f, box.y, 185.f, 30.f});
        if (ui.button("btn_fit_body", "Fit Body & Gestures").clicked) {
            std::vector<std::string> args = {"fit-body", "--out-dir", resolveOutPath(config_.repo_root, "out")};
            if (sel != nullptr && !sel->arrays_path.empty()) {
                args.push_back("--arrays");
                args.push_back(sel->arrays_path);
            }
            startAction("fit-body", args);
        }
    } else if (selected_tab_ == 2) {
        ui.place({box.x, box.y, 195.f, 30.f});
        if (ui.button("btn_train_nn", "Train NN (selected clip)").clicked) {
            std::vector<std::string> args = {"train-nn", "--steps", "20"};
            if (sel != nullptr && !sel->arrays_path.empty()) {
                args.push_back("--arrays");
                args.push_back(sel->arrays_path);
            }
            startAction("train-nn", args);
        }
    } else if (selected_tab_ == 3) {
        ui.place({box.x, box.y, 210.f, 30.f});
        if (ui.button("btn_fit_head", "Fit Head + 4K Texture").clicked) {
            std::vector<std::string> args = {"fit-head", "--out-dir", resolveOutPath(config_.repo_root, "out")};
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
    } else if (selected_tab_ == 4) {
        ui.place({box.x, box.y, 195.f, 30.f});
        if (ui.button("btn_run_beh", "Run studio_welcome").clicked) {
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
        ui.place({box.x + 203.f, box.y, 170.f, 30.f});
        if (ui.button("btn_rt_demo", "Run Runtime Demo").clicked) {
            startAction("runtime-demo", {"runtime-demo", "--frames", "60"});
        }
    }
}

void AvatarOneApp::drawPlaybackBar(Ui& ui, Box box) {
    float y = box.y;
    // Camera orbit controls
    const float half_w = (box.w - 8.f) * 0.5f;
    ui.place({box.x, y, half_w, 22.f});
    ui.sliderFloat("sl_cam_yaw", "Yaw", controls_.cam_yaw_deg, SliderSpec{-180.f, 180.f, 12.f, "%.0f deg"});
    ui.place({box.x + half_w + 8.f, y, half_w, 22.f});
    ui.sliderFloat("sl_cam_pitch", "Pitch", controls_.cam_pitch_deg, SliderSpec{-45.f, 45.f, -6.f, "%.0f deg"});
    y += 26.f;

    // Transport + view mode buttons
    ui.place({box.x, y, 66.f, 24.f});
    if (ui.button("btn_play_pause", playback_.playing ? "Pause" : "Play").clicked) {
        playback_.playing = !playback_.playing;
    }
    ui.place({box.x + 70.f, y, 68.f, 24.f});
    if (ui.button("btn_loop", playback_.loop ? "Loop" : "Once").clicked) {
        playback_.loop = !playback_.loop;
    }
    ui.place({box.x + 142.f, y, 76.f, 24.f});
    if (ui.button("btn_body_mode", show_capsules_ ? "3D Body" : "Wire").clicked) {
        show_capsules_ = !show_capsules_;
    }
    ui.place({box.x + 222.f, y, 86.f, 24.f});
    if (ui.button("btn_vid_cmp", show_video_compare_ ? "Video: ON" : "Face Rig").clicked) {
        show_video_compare_ = !show_video_compare_;
    }
    ui.place({box.x + 312.f, y, 62.f, 24.f});
    if (ui.button("btn_full_rng", "Full").clicked && !preview_clip_.empty()) {
        playback_.resetForClip(preview_clip_);
    }
    y += 28.f;

    // Timeline scrub slider
    if (!preview_clip_.empty() && preview_clip_.frameCount() > 1) {
        float f_val = static_cast<float>(playback_.frame_index);
        const float f_max = static_cast<float>(preview_clip_.frameCount() - 1);
        ui.place({box.x, y, box.w, 22.f});
        if (ui.sliderFloat("sl_timeline", "Timeline", f_val, SliderSpec{0.f, f_max, 0.f, "frame %.0f"}).changed) {
            playback_.playing = false;
            playback_.setFrame(static_cast<int>(std::lround(f_val)), preview_clip_);
        }
    }
}

void AvatarOneApp::draw(Ui& ui) {
    const grid::Layout layout(
        ui.area().inset(12.f),
        {grid::fr(1.f)},
        {grid::px(38.f), grid::px(34.f), grid::fr(1.f), grid::px(22.f)},
        8.f);

    // Header
    const Box hdr = layout.row(0);
    ui.place({hdr.x, hdr.y + 4.f, 165.f, 28.f});
    ui.brand("AVATAR ONE");
    ui.place({hdr.x + 178.f, hdr.y + 7.f, hdr.w - 184.f, 22.f});
    ui.textFont(Font::Title, "Unified 3D Motion, NN, Body, Head & Behavior Editor", Ink::Text);

    // 5 Workflow Tabs
    const Box tab_row = layout.row(1);
    const char* tab_ids[5] = {"t_wf", "t_mot", "t_nn", "t_head", "t_beh"};
    const char* tab_names[5] = {"Workflow", "Motion & Body", "Train NN", "Head & 4K Tex", "Behavior & Gestures"};
    const float tab_w = std::min(185.f, (tab_row.w - 32.f) / 5.f);
    for (int i = 0; i < 5; ++i) {
        ui.place({tab_row.x + static_cast<float>(i) * (tab_w + 8.f), tab_row.y + 2.f, tab_w, 28.f});
        if (ui.button(tab_ids[i], tab_names[i]).clicked) {
            selected_tab_ = i;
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
        // Clickable real clip list on Workflow tab
        ui.place({left_col.x, y, left_col.w, 20.f});
        ui.textFont(Font::Label, "Available Real Clips (click to select & preview in 3D):", Ink::Label);
        y += 22.f;
        const size_t max_clips = std::min<size_t>(catalog_.clips.size(), 6);
        for (size_t i = 0; i < max_clips; ++i) {
            const auto& c = catalog_.clips[i];
            char cid[32];
            char clbl[160];
            std::snprintf(cid, sizeof(cid), "clip_row_%zu", i);
            std::snprintf(clbl, sizeof(clbl), "%s%s  (%d fr)",
                          static_cast<int>(i) == catalog_.selected_index ? "> " : "  ",
                          c.name.c_str(), c.frames);
            ui.place({left_col.x, y, std::min(left_col.w, 420.f), 22.f});
            if (ui.button(cid, clbl).clicked) {
                catalog_.selected_index = static_cast<int>(i);
                controls_.clip_path = c.arrays_path;
                if (!busy && !c.arrays_path.empty()) {
                    startAction("export-preview", {"export-preview", "--arrays", c.arrays_path, "--out", preview_json_path_});
                }
            }
            y += 24.f;
        }
        y += 6.f;
    } else if (selected_tab_ == 3 && head_summary_.loaded) {
        char hbuf[220];
        std::snprintf(hbuf, sizeof(hbuf), "Head Fit [%s]: holdout_lm=%.2f px | sdf=%.2f px | flips=%d | 4K cov=%.1f%% (%d views)",
                      head_summary_.subject.c_str(), head_summary_.holdout_lm_px, head_summary_.sdf_px,
                      head_summary_.flips, head_summary_.bake_coverage * 100.0, head_summary_.n_views);
        ui.place({left_col.x, y, left_col.w, 22.f});
        ui.text(hbuf);
        y += 26.f;
    } else if (selected_tab_ == 4) {
        drawGestureController(ui, {left_col.x, y, left_col.w, 250.f}, busy);
        y += 254.f;
    }

    // Workflow stage table
    for (const auto& st : snap.stages()) {
        if (y + 22.f > left_col.y + left_col.h - 90.f) break;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%-15s [%s] %3.0f%%  %s",
                      st.stage.c_str(), st.status.c_str(), st.progress * 100.0, st.detail.c_str());
        ui.place({left_col.x, y, left_col.w, 20.f});
        ui.text(buf);
        y += 22.f;
    }

    if (snap.hasIntent() && y + 24.f < left_col.y + left_col.h) {
        const auto& intent = snap.lastIntent();
        char ibuf[256];
        std::snprintf(ibuf, sizeof(ibuf), "Intent [%s] gesture=%s gaze=%s: %s",
                      intent.phase.c_str(), intent.gesture_hint.c_str(),
                      intent.gaze_hint.c_str(), intent.spoken_text.c_str());
        ui.place({left_col.x, y + 2.f, left_col.w, 20.f});
        ui.text(ibuf);
        y += 24.f;
    }

    // Rolling NDJSON / stderr log tail
    y += 4.f;
    const auto& logs = snap.logLines();
    const size_t start_i = logs.size() > 7 ? logs.size() - 7 : 0;
    for (size_t i = start_i; i < logs.size() && y + 17.f < left_col.y + left_col.h; ++i) {
        ui.place({left_col.x, y, left_col.w, 17.f});
        ui.hint(logs[i].c_str());
        y += 17.f;
    }

    // Right column: playback bar + real 3D player + Video Compare / 4K Head Texture
    syncOverlayImage();
    const float pb_h = 84.f;
    drawPlaybackBar(ui, {right_col.x, right_col.y + 2.f, right_col.w, pb_h});
    PreviewRenderOptions ropts;
    ropts.show_capsules = show_capsules_;
    ropts.show_video_compare = show_video_compare_;
    ropts.show_head_texture = (selected_tab_ == 3 && head_texture_id_.valid());
    ropts.overlay_image_id = overlay_image_id_;
    ropts.head_texture_id = head_texture_id_;
    drawAvatarPreview3D(
        ui,
        {right_col.x, right_col.y + pb_h + 4.f, right_col.w, right_col.h - pb_h - 6.f},
        controls_,
        preview_clip_.empty() ? nullptr : &preview_clip_,
        &playback_,
        head_summary_.loaded ? &head_summary_ : nullptr,
        ropts);

    // Status bar
    const Box sb = layout.row(3);
    char sbuf[220];
    std::snprintf(sbuf, sizeof(sbuf), "Tab: %s | Job: %s (exit=%d) | 3D: %s (%d fr) | Cues: %zu",
                  tab_names[selected_tab_], busy ? "RUNNING" : "IDLE",
                  runner_.lastExitCode(),
                  preview_clip_.empty() ? "procedural" : preview_clip_.source_name.c_str(),
                  preview_clip_.frameCount(),
                  controls_.cues.size());
    ui.place({sb.x, sb.y + 3.f, sb.w, 18.f});
    ui.hint(sbuf);
    (void)services_;
}

}  // namespace avatar_one::ui
