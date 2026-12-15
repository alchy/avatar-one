// @component avatar-one-ui-app
// @purpose   Unified C++ editor over ithaca::view::Ui (5 tabs, 6 workflow CLI actions, gesture rig, 3D preview).
// @depends   avatar-one-ui-core, gui, view
#include "avatar_one/avatar_one_app.h"
#include "avatar_one/preview_3d.h"

#include <ithaca/view/format.h>
#include <ithaca/view/grid.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <utility>

namespace avatar_one::ui {

using namespace ithaca::view;

AvatarOneApp::AvatarOneApp(ithaca::gui::AppServices& services, WorkflowConfig config)
    : services_(services), runner_(std::move(config)) {}

AvatarOneApp::~AvatarOneApp() {
    runner_.cancel();
}

void AvatarOneApp::onFrameBegin(const FrameInfo& frame) {
    if (last_time_ > 0.0) {
        controls_.tick(static_cast<float>(frame.time - last_time_));
    }
    last_time_ = frame.time;
}

void AvatarOneApp::onShutdown() {
    runner_.cancel();
}

void AvatarOneApp::drawGestureController(Ui& ui, Box box) {
    float y = box.y;
    ui.place({box.x, y, box.w, 22.f});
    ui.textFont(Font::Label, "Gestures (trigger live 3D animation):", Ink::Label);
    y += 26.f;

    const char* g_ids[5] = {"g_nod", "g_shake", "g_shrug", "g_tilt", "g_open"};
    const char* g_names[5] = {"nod", "shake", "shrug", "tilt", "open_hands"};
    const float bw = std::min(108.f, (box.w - 32.f) / 5.f);
    for (int i = 0; i < 5; ++i) {
        ui.place({box.x + static_cast<float>(i) * (bw + 6.f), y, bw, 28.f});
        if (ui.button(g_ids[i], g_names[i]).clicked) {
            controls_.triggerGesture(g_names[i]);
        }
    }
    y += 38.f;

    ui.place({box.x, y, box.w, 22.f});
    ui.textFont(Font::Label, "Facial Expression Sliders (C2 Head & Face):", Ink::Label);
    y += 26.f;

    const float sw = std::min(box.w, 360.f);
    ui.place({box.x, y, sw, 24.f});
    ui.sliderFloat("sl_jaw", "Jaw open", controls_.jaw_open, SliderSpec{0.f, 1.f, 0.f, "%.2f"});
    y += 28.f;
    ui.place({box.x, y, sw, 24.f});
    ui.sliderFloat("sl_smile", "Smile", controls_.smile, SliderSpec{0.f, 1.f, 0.15f, "%.2f"});
    y += 28.f;
    ui.place({box.x, y, sw, 24.f});
    ui.sliderFloat("sl_brow", "Brow raise", controls_.brow_raise, SliderSpec{-1.f, 1.f, 0.f, "%.2f"});
    y += 28.f;
    ui.place({box.x, y, sw, 24.f});
    ui.sliderFloat("sl_blink", "Blink", controls_.blink, SliderSpec{0.f, 1.f, 0.f, "%.2f"});
    y += 28.f;
    ui.place({box.x, y, sw, 24.f});
    ui.sliderFloat("sl_gyaw", "Gaze yaw (rad)", controls_.gaze_yaw, SliderSpec{-0.6f, 0.6f, 0.f, "%.2f"});
    y += 28.f;
    ui.place({box.x, y, sw, 24.f});
    ui.sliderFloat("sl_gpitch", "Gaze pitch (rad)", controls_.gaze_pitch, SliderSpec{-0.4f, 0.4f, 0.f, "%.2f"});
    y += 32.f;

    ui.place({box.x, y, 130.f, 28.f});
    if (ui.button("btn_reset_expr", "Reset Face").clicked) {
        controls_.resetExpression();
    }
    ui.place({box.x + 140.f, y, 195.f, 28.f});
    if (ui.button("btn_export_beh", "Export & Run Behavior JSON").clicked && !runner_.running()) {
        std::filesystem::path out_dir = std::filesystem::path("out");
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        const std::filesystem::path out_file = out_dir / "editor_behavior.json";
        std::ofstream ofs(out_file);
        if (ofs) {
            ofs << controls_.toBehaviorJson("Interactive cue from avatar-one-gui");
            ofs.close();
            controls_.behavior_path = out_file.string();
            (void)runner_.startAsync({"run-behavior", "--program", controls_.behavior_path});
        }
    }
}

void AvatarOneApp::drawTabControls(Ui& ui, Box box, bool busy) {
    if (busy) {
        ui.place({box.x, box.y, 180.f, 32.f});
        if (ui.button("btn_cancel", "Cancel Active Job").clicked) {
            runner_.cancel();
        }
        return;
    }

    if (selected_tab_ == 0) {
        ui.place({box.x, box.y, 180.f, 32.f});
        if (ui.button("btn_list_actions", "List SDK Actions").clicked) {
            (void)runner_.startAsync({"list-actions"});
        }
        ui.place({box.x + 190.f, box.y, 180.f, 32.f});
        if (ui.button("btn_sdk_ver", "Check SDK Version").clicked) {
            (void)runner_.startAsync({"--version"});
        }
    } else if (selected_tab_ == 1) {
        ui.place({box.x, box.y, 180.f, 32.f});
        if (ui.button("btn_fit_motion", "Fit Motion (spacetime)").clicked) {
            (void)runner_.startAsync({"fit-motion"});
        }
        ui.place({box.x + 190.f, box.y, 200.f, 32.f});
        if (ui.button("btn_fit_body", "Fit Body & Gestures").clicked) {
            (void)runner_.startAsync({"fit-body"});
        }
    } else if (selected_tab_ == 2) {
        ui.place({box.x, box.y, 210.f, 32.f});
        if (ui.button("btn_train_nn", "Train NN (--teacher)").clicked) {
            (void)runner_.startAsync({"train-nn", "--steps", "20"});
        }
    } else if (selected_tab_ == 3) {
        ui.place({box.x, box.y, 230.f, 32.f});
        if (ui.button("btn_fit_head", "Fit Head + 4K Texture").clicked) {
            (void)runner_.startAsync({"fit-head"});
        }
    } else if (selected_tab_ == 4) {
        ui.place({box.x, box.y, 200.f, 32.f});
        if (ui.button("btn_run_beh", "Run Behavior Script").clicked) {
            (void)runner_.startAsync({"run-behavior", "--program", controls_.behavior_path});
        }
        ui.place({box.x + 210.f, box.y, 190.f, 32.f});
        if (ui.button("btn_rt_demo", "Run Runtime Demo").clicked) {
            (void)runner_.startAsync({"runtime-demo", "--frames", "60"});
        }
    }
}

void AvatarOneApp::draw(Ui& ui) {
    const grid::Layout layout(
        ui.area().inset(12.f),
        {grid::fr(1.f)},
        {grid::px(40.f), grid::px(36.f), grid::fr(1.f), grid::px(24.f)},
        8.f);

    // Header
    const Box hdr = layout.row(0);
    ui.place({hdr.x, hdr.y + 4.f, 165.f, 30.f});
    ui.brand("AVATAR ONE");
    ui.place({hdr.x + 178.f, hdr.y + 8.f, hdr.w - 184.f, 22.f});
    ui.textFont(Font::Title, "Unified Motion, NN, Body, Head & Behavior Editor", Ink::Text);

    // 5 Workflow Tabs
    const Box tab_row = layout.row(1);
    const char* tab_ids[5] = {"t_wf", "t_mot", "t_nn", "t_head", "t_beh"};
    const char* tab_names[5] = {"Workflow", "Motion & Body", "Train NN", "Head & 4K Tex", "Behavior & Gestures"};
    const float tab_w = std::min(185.f, (tab_row.w - 32.f) / 5.f);
    for (int i = 0; i < 5; ++i) {
        ui.place({tab_row.x + static_cast<float>(i) * (tab_w + 8.f), tab_row.y + 2.f, tab_w, 30.f});
        if (ui.button(tab_ids[i], tab_names[i]).clicked) {
            selected_tab_ = i;
        }
    }

    // Main split: left 62% controls + stage progress + NDJSON logs, right 38% live 3D skeleton + head preview
    const Box body = layout.row(2);
    const float right_w = std::max(300.f, body.w * 0.36f);
    const Box left_col{body.x, body.y, body.w - right_w - 10.f, body.h};
    const Box right_col{body.x + left_col.w + 10.f, body.y, right_w, body.h};

    const WorkflowState snap = runner_.snapshotState();
    const bool busy = runner_.running();

    drawTabControls(ui, {left_col.x, left_col.y + 4.f, left_col.w, 38.f}, busy);

    float y = left_col.y + 48.f;
    if (selected_tab_ == 4) {
        drawGestureController(ui, {left_col.x, y, left_col.w, 290.f});
        y += 296.f;
    }

    // Workflow stage table
    for (const auto& st : snap.stages()) {
        if (y + 24.f > left_col.y + left_col.h - 90.f) break;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%-15s [%s] %3.0f%%  %s",
                      st.stage.c_str(), st.status.c_str(), st.progress * 100.0, st.detail.c_str());
        ui.place({left_col.x, y, left_col.w, 22.f});
        ui.text(buf);
        y += 24.f;
    }

    if (snap.hasIntent() && y + 26.f < left_col.y + left_col.h) {
        const auto& intent = snap.lastIntent();
        char ibuf[256];
        std::snprintf(ibuf, sizeof(ibuf), "Intent [%s] gesture=%s gaze=%s: %s",
                      intent.phase.c_str(), intent.gesture_hint.c_str(),
                      intent.gaze_hint.c_str(), intent.spoken_text.c_str());
        ui.place({left_col.x, y + 4.f, left_col.w, 22.f});
        ui.text(ibuf);
        y += 28.f;
    }

    // Rolling NDJSON / stderr log tail
    y += 6.f;
    const auto& logs = snap.logLines();
    const size_t start_i = logs.size() > 8 ? logs.size() - 8 : 0;
    for (size_t i = start_i; i < logs.size() && y + 18.f < left_col.y + left_col.h; ++i) {
        ui.place({left_col.x, y, left_col.w, 18.f});
        ui.hint(logs[i].c_str());
        y += 18.f;
    }

    // Right column: camera orbit slider + live 3D preview
    ui.place({right_col.x, right_col.y + 2.f, right_col.w, 24.f});
    ui.sliderFloat("sl_cam_yaw", "3D Orbit Yaw", controls_.cam_yaw_deg, SliderSpec{-180.f, 180.f, 12.f, "%.0f deg"});
    drawAvatarPreview3D(ui, {right_col.x, right_col.y + 30.f, right_col.w, right_col.h - 32.f}, controls_);

    // Status bar
    const Box sb = layout.row(3);
    char sbuf[180];
    std::snprintf(sbuf, sizeof(sbuf), "Tab: %s | Job: %s (exit=%d) | Gesture: %s | Protocol: ithaca-job-events/1",
                  tab_names[selected_tab_], busy ? "RUNNING" : "IDLE",
                  runner_.lastExitCode(), controls_.active_gesture.c_str());
    ui.place({sb.x, sb.y + 3.f, sb.w, 18.f});
    ui.hint(sbuf);
    (void)services_;
}

}  // namespace avatar_one::ui
