// @component avatar-one-ui-app
// @purpose   Thin C++ GUI application (ithaca::view::IApp) driving avatar_one.sdk.workflow via ithaca-job-events/1.
// @depends   avatar-one-ui-core, gui, view
#pragma once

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
    ithaca::gui::AppServices& services_;
    WorkflowRunner runner_;
    int selected_tab_ = 0;
};

}  // namespace avatar_one::ui
