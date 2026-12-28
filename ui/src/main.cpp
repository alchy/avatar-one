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
    bool enable_head = true;
    if (const char* h = std::getenv("AVATAR_ONE_HEAD"); h != nullptr && std::string(h) == "0") {
        enable_head = false;
    }
    for (int i = 1; i < argc; ++i) {
        if (argv[i] != nullptr && std::string(argv[i]) == "--no-head") {
            enable_head = false;
        }
    }
    ithaca::gui::AppSpec spec;
    spec.app_id = "avatar-one-gui";
    spec.title = enable_head ? "Avatar One - Unified SDK GUI" : "Avatar One - Body & Motion Editor (--no-head)";
    spec.width = 1280;
    spec.height = 800;
    spec.swap_interval = 0;  // Avoid macOS CGLFlushDrawable deadlock on occluded OpenGL windows; paced via FramePacing
    return ithaca::gui::runApp(
        spec,
        [cfg, enable_head](ithaca::gui::AppServices& services) {
            return std::make_unique<avatar_one::ui::AvatarOneApp>(services, cfg, enable_head);
        },
        argc,
        argv);
}
