// @component avatar-one-ui-app
// @purpose   Unified C++ editor (ithaca::view::IApp): 5 workflow tabs, gesture/expression controller, 3D preview.
// @depends   avatar-one-ui-core, gui, view
#pragma once

#include "avatar_one/editor_controls.h"
#include "avatar_one/workflow_runner.h"

#include <ithaca/gui/app.h>
#include <ithaca/view/app.h>

namespace avatar_one::ui {

class AvatarOneApp final : public ithaca::view::IApp {
public:
    AvatarOneApp(ithaca::gui::AppServices& services, WorkflowConfig config);
    ~AvatarOneApp() override;

    void onFrameBegin(const ithaca::view::FrameInfo& frame) override;
    void draw(ithaca::view::Ui& ui) override;
    void onShutdown() override;

private:
    void drawTabControls(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawGestureController(ithaca::view::Ui& ui, ithaca::view::Box box);

    ithaca::gui::AppServices& services_;
    WorkflowRunner runner_;
    FaceGestureState controls_;
    int selected_tab_ = 0;
    double last_time_ = 0.0;
};

}  // namespace avatar_one::ui
