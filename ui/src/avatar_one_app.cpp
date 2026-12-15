// @component avatar-one-ui-app
// @purpose   Thin C++ GUI layout over ithaca::view::Ui (zero direct ImGui/SDL/OpenGL calls).
// @depends   avatar-one-ui-core, gui, view
#include "avatar_one/avatar_one_app.h"

#include <ithaca/view/format.h>
#include <ithaca/view/grid.h>

#include <cstdio>
#include <utility>

namespace avatar_one::ui {

using namespace ithaca::view;

AvatarOneApp::AvatarOneApp(ithaca::gui::AppServices& services, WorkflowConfig config)
    : services_(services), runner_(std::move(config)) {}

AvatarOneApp::~AvatarOneApp() {
    runner_.cancel();
}

void AvatarOneApp::onFrameBegin(const FrameInfo& /*frame*/) {}

void AvatarOneApp::onShutdown() {
    runner_.cancel();
}

void AvatarOneApp::draw(Ui& ui) {
    const grid::Layout layout(
        ui.area().inset(12.f),
        {grid::fr(1.f)},
        {grid::px(42.f), grid::px(36.f), grid::fr(1.f), grid::px(26.f)},
        8.f);

    // Header
    const Box hdr = layout.row(0);
    ui.place({hdr.x, hdr.y + 4.f, 170.f, 32.f});
    ui.brand("AVATAR ONE");
    ui.place({hdr.x + 184.f, hdr.y + 8.f, hdr.w - 190.f, 24.f});
    ui.textFont(Font::Title, "Unified Motion, Head, Texture & Brain SDK", Ink::Text);

    // Tabs
    const Box tab_row = layout.row(1);
    const char* tab_ids[4] = {"tab_wf", "tab_motion", "tab_head", "tab_brain"};
    const char* tab_names[4] = {"Workflow", "Motion", "Head & 4K Texture", "Brain & RT"};
    const float tab_w = 175.f;
    for (int i = 0; i < 4; ++i) {
        ui.place({tab_row.x + static_cast<float>(i) * (tab_w + 8.f), tab_row.y + 2.f, tab_w, 30.f});
        if (ui.button(tab_ids[i], tab_names[i]).clicked) {
            selected_tab_ = i;
        }
    }

    // Content: live workflow stage cards + action controls + NDJSON event log
    const Box content = layout.row(2);
    const WorkflowState snap = runner_.snapshotState();
    const bool busy = runner_.running();

    ui.place({content.x, content.y + 6.f, 200.f, 32.f});
    if (!busy) {
        if (ui.button("btn_sdk_ver", "Check SDK Version").clicked) {
            (void)runner_.startAsync({"--version"});
        }
        ui.place({content.x + 210.f, content.y + 6.f, 220.f, 32.f});
        if (ui.button("btn_rt_demo", "Run Runtime Demo").clicked) {
            (void)runner_.startAsync({"runtime-demo", "--frames", "60"});
        }
    } else {
        if (ui.button("btn_cancel", "Cancel Job").clicked) {
            runner_.cancel();
        }
    }

    float y = content.y + 48.f;
    for (const auto& st : snap.stages()) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%-14s  [%s]  %3.0f%%  %s",
                      st.stage.c_str(), st.status.c_str(), st.progress * 100.0, st.detail.c_str());
        ui.place({content.x, y, content.w, 24.f});
        ui.text(buf);
        y += 28.f;
    }

    if (snap.hasIntent()) {
        const auto& intent = snap.lastIntent();
        char ibuf[256];
        std::snprintf(ibuf, sizeof(ibuf), "Brain [%s] gesture=%s gaze=%s: %s",
                      intent.phase.c_str(), intent.gesture_hint.c_str(),
                      intent.gaze_hint.c_str(), intent.spoken_text.c_str());
        ui.place({content.x, y + 6.f, content.w, 24.f});
        ui.text(ibuf);
        y += 32.f;
    }

    y += 8.f;
    const auto& logs = snap.logLines();
    const size_t start_i = logs.size() > 10 ? logs.size() - 10 : 0;
    for (size_t i = start_i; i < logs.size() && y + 20.f < content.y + content.h; ++i) {
        ui.place({content.x, y, content.w, 20.f});
        ui.hint(logs[i].c_str());
        y += 20.f;
    }

    // Status bar
    const Box sb = layout.row(3);
    char sbuf[160];
    std::snprintf(sbuf, sizeof(sbuf), "Tab: %s | Status: %s | last exit=%d | protocol: ithaca-job-events/1",
                  tab_names[selected_tab_], busy ? "RUNNING" : "IDLE", runner_.lastExitCode());
    ui.place({sb.x, sb.y + 4.f, sb.w, 20.f});
    ui.hint(sbuf);
    (void)services_;
}

}  // namespace avatar_one::ui
