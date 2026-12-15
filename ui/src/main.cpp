// @component avatar-one-ui-app
// @purpose   Entrypoint for the thin C++ GUI over ithaca-lib (`avatar-one-gui`).
// @depends   avatar-one-ui-app, gui
#include "avatar_one/avatar_one_app.h"

#include <ithaca/gui/app.h>

#include <cstdlib>
#include <memory>
#include <string>

int main(int argc, char** argv) {
    avatar_one::ui::WorkflowConfig cfg;
    if (const char* py = std::getenv("AVATAR_ONE_PYTHON"); py != nullptr && py[0] != '\0') {
        cfg.python_exe = py;
    }
    ithaca::gui::AppSpec spec;
    spec.app_id = "avatar-one-gui";
    spec.title = "Avatar One - Unified SDK GUI";
    spec.width = 1280;
    spec.height = 800;
    return ithaca::gui::runApp(
        spec,
        [cfg](ithaca::gui::AppServices& services) {
            return std::make_unique<avatar_one::ui::AvatarOneApp>(services, cfg);
        },
        argc,
        argv);
}
