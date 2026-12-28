// @component avatar-one-ui-app
// @purpose   AvatarOneApp topbar, pipeline stepper, clip selector, playback bar, viewport split, and status bar.
// @depends   avatar-one-ui-core, gui, view
#include "avatar_one/avatar_one_app.h"
#include "avatar_one/editor_panels.h"
#include "avatar_one/preview_3d.h"

#include <ithaca/view/grid.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace avatar_one::ui {

using namespace ithaca::view;

namespace {

constexpr const char* kPipelineTabIds[6] = {"t_vid", "t_cnt", "t_mot", "t_head", "t_tr", "t_stu"};
constexpr const char* kPipelineTabNames[6] = {
    "1. Video", "2. Contours", "3. Motion Fit", "4. Head & UV", "5. Train & RL", "6. 3D Studio"};

}  // namespace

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
    drawMatrixSlider(ui, "sl_cam_yaw", "Camera Yaw (deg)", controls_.cam_yaw_deg,
                     SliderSpec{-180.f, 180.f, 12.f, "%.0f"}, {box.x, y, half_w, 38.f});
    drawMatrixSlider(ui, "sl_cam_pitch", "Camera Pitch (deg)", controls_.cam_pitch_deg,
                     SliderSpec{-45.f, 45.f, -6.f, "%.0f"}, {box.x + half_w + 10.f, y, half_w, 38.f});
    y += 42.f;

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

    char vm_status[160];
    ui.place({box.x, y, box.w, 16.f});
    if (scene_vp_.hasMesh()) {
        std::snprintf(vm_status, sizeof(vm_status), "Aktivní pohled: %s  |  3D Mesh OK", kVmNames[active_vm]);
        ui.textFont(Font::Label, vm_status, Ink::Aqua);
    } else if (scene_vp_.isLoading()) {
        std::snprintf(vm_status, sizeof(vm_status), "Aktivní pohled: %s  |  Načítám 3D mesh na pozadí...", kVmNames[active_vm]);
        ui.textFont(Font::Label, vm_status, Ink::Aqua);
    } else {
        std::snprintf(vm_status, sizeof(vm_status), "Aktivní pohled: %s  |  Chybí 3D mesh (panák) — klikni 'Rebuild Fit'", kVmNames[active_vm]);
        ui.textFont(Font::Label, vm_status, Ink::Apricot);
    }
    y += 18.f;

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

void AvatarOneApp::drawHeaderAndStepper(Ui& ui, Box hdr, Box tab_row, const WorkflowState& snap, bool busy) {
    ui.place({hdr.x, hdr.y + 4.f, 184.f, 28.f});
    ui.brand("AVATAR ONE");
    if (copy_id_flash_ > 0) --copy_id_flash_;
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
    if (ui.button("btn_copy_id", copy_id_flash_ > 0 ? "Copied!" : "Copy ID").clicked) {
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
        copy_id_flash_ = 90;
    }
    ui.place({hdr.x + hdr.w - 108.f, hdr.y + 4.f, 108.f, 26.f});
    if (ui.button("btn_save_shot", "Save Shot").clicked) {
        const auto shot_path = resolvePath("out/editor_shot.png");
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(shot_path).parent_path(), ec);
        services_.requestScreenshot(shot_path);
    }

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
            std::snprintf(tlbl, sizeof(tlbl), "> %s [%s] <", kPipelineTabNames[i], badge);
        } else {
            std::snprintf(tlbl, sizeof(tlbl), "%s [%s]", kPipelineTabNames[i], badge);
        }
        ui.place({tx, tab_row.y + 1.f, tab_w, 27.f});
        if (ui.button(kPipelineTabIds[i], tlbl).clicked) {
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
}

void AvatarOneApp::drawStatusBar(Ui& ui, Box sb, bool busy) {
    const int last_rc = runner_.lastExitCode();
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
                      kPipelineTabNames[selected_tab_], job_buf,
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

void AvatarOneApp::draw(Ui& ui) {
    const grid::Layout layout(
        ui.area().inset(12.f),
        {grid::fr(1.f)},
        {grid::px(38.f), grid::px(36.f), grid::fr(1.f), grid::px(22.f)},
        8.f);

    const WorkflowState snap = runner_.snapshotState();
    const bool busy = runner_.running();

    drawHeaderAndStepper(ui, layout.row(0), layout.row(1), snap, busy);

    const Box body = layout.row(2);
    const float right_w = std::max(360.f, body.w * 0.42f);
    const Box left_col{body.x, body.y, body.w - right_w - 10.f, body.h};
    const Box right_col{body.x + left_col.w + 10.f, body.y, right_w, body.h};

    drawClipSelector(ui, {left_col.x, left_col.y + 2.f, left_col.w, 28.f}, busy);

    const float monitor_h = 224.f;
    const float step_y = left_col.y + 36.f;
    const float step_h = std::max(180.f, left_col.h - 36.f - monitor_h - 8.f);
    const Box step_box{left_col.x, step_y, left_col.w, step_h};
    const Box monitor_box{left_col.x, left_col.y + left_col.h - monitor_h, left_col.w, monitor_h};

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

    drawStatusBar(ui, layout.row(3), busy);
}

}  // namespace avatar_one::ui
