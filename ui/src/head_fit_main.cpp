// @component avatar-one-ui-head-editor
// @purpose   Standalone window entrypoint (ithaca::gui::runApp) for HeadFitEditorApp.
// @depends   avatar-one-ui-views, gui
#include "avatar_one/head_fit_app.h"

#include <ithaca/gui/app.h>

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>

int main(int argc, char** argv) {
    std::string repo_root = AVATAR_ONE_REPO_ROOT;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--repo-root") repo_root = argv[i + 1];
    }
    std::string python_exe;
    if (const char* py = std::getenv("AVATAR_ONE_PYTHON"); py != nullptr && py[0] != '\0') {
        python_exe = py;
    } else {
        const auto venv_py = std::filesystem::path(repo_root) / ".venv" / "bin" / "python";
        std::error_code ec;
        python_exe = std::filesystem::exists(venv_py, ec) ? venv_py.string() : std::string("python3");
    }

    ithaca::gui::AppSpec spec;
    spec.app_id = "avatar-fit-head-editor";
    spec.title = "Avatar Fit Head Editor — RT Inner Cylinder & Neck Spline Studio";
    spec.width = 1380;
    spec.height = 860;
    spec.swap_interval = 0;
    return ithaca::gui::runApp(
        spec,
        [repo_root, python_exe](ithaca::gui::AppServices& services) {
            return std::make_unique<avatar_one::ui::HeadFitEditorApp>(services, repo_root, python_exe);
        },
        argc,
        argv);
}
