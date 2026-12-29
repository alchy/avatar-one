// @component avatar-one-ui-tests
// @purpose   Offscreen EmbeddedView (Metal on macOS, Direct3D 11 on Windows; 0 SDL3 / 0 OpenGL) tests for AvatarOneApp.
// @depends   avatar-one-ui-views, gui_embedded, doctest
#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest.h>
#ifdef far
#  undef far
#endif
#ifdef near
#  undef near
#endif

#include "avatar_one/avatar_one_app.h"
#include "avatar_one/pipeline_hash.h"
#include "avatar_one/workflow_runner.h"

#include <ithaca/core/result.h>
#include <ithaca/gui/embedded_view.h>
#include <ithaca/gui/theme.h>
#include <ithaca/io/image.h>
#include <ithaca/render/renderer.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <string>

#if defined(__APPLE__)
#  import <AppKit/AppKit.h>
#  import <Foundation/Foundation.h>
#elif defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  ifdef far
#    undef far
#  endif
#  ifdef near
#    undef near
#  endif
#endif

namespace {

constexpr int kSkipExitCode = 77;
bool g_skip_no_gpu = false;

#if defined(__APPLE__)

struct TestNativeHost {
    NSView* view = nil;

    TestNativeHost(int width, int height) {
        @autoreleasepool {
            static bool app_initialized = false;
            if (!app_initialized) {
                NSApplication* app = [NSApplication sharedApplication];
                if (app != nil) {
                    [app setActivationPolicy:NSApplicationActivationPolicyProhibited];
                }
                app_initialized = true;
            }
            view = [[NSView alloc] initWithFrame:NSMakeRect(
                0.0, 0.0, static_cast<CGFloat>(width), static_cast<CGFloat>(height))];
            view.wantsLayer = YES;
        }
    }

    ~TestNativeHost() {
        @autoreleasepool {
            view = nil;
        }
    }

    ithaca::gui::NativeViewHandle handle() const { return {(__bridge void*)view}; }
};

#elif defined(_WIN32)

struct TestNativeHost {
    HWND hwnd = nullptr;

    TestNativeHost(int width, int height) {
        static bool class_registered = false;
        static const wchar_t* kClassName = L"AvatarOneEmbeddedTestHost";
        HINSTANCE hinst = GetModuleHandleW(nullptr);
        if (!class_registered) {
            WNDCLASSEXW wc{};
            wc.cbSize = sizeof(wc);
            wc.lpfnWndProc = DefWindowProcW;
            wc.hInstance = hinst;
            wc.lpszClassName = kClassName;
            RegisterClassExW(&wc);
            class_registered = true;
        }
        hwnd = CreateWindowExW(
            0, kClassName, L"AvatarOneHost", WS_POPUP,
            0, 0, width, height, nullptr, nullptr, hinst, nullptr);
    }

    ~TestNativeHost() {
        if (hwnd != nullptr) {
            DestroyWindow(hwnd);
            hwnd = nullptr;
        }
    }

    ithaca::gui::NativeViewHandle handle() const { return {static_cast<void*>(hwnd)}; }
};

#else

struct TestNativeHost {
    TestNativeHost(int, int) {}
    ithaca::gui::NativeViewHandle handle() const { return {nullptr}; }
};

#endif

void writeMinimalIthm(const std::filesystem::path& bin_path) {
    std::filesystem::create_directories(bin_path.parent_path());
    std::ofstream ofs(bin_path, std::ios::binary);
    const char magic[4] = {'I', 'T', 'H', 'M'};
    const uint32_t hdr[4] = {1u, 2u, 3u, 1u};  // v1, T=2, Nv=3, Nt=1
    const uint32_t tris[3] = {0u, 1u, 2u};
    const float uvs[6] = {0.0f, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f};
    const float pos[18] = {
        -0.2f, 0.0f, 0.0f,  0.2f, 0.0f, 0.0f,  0.0f, 1.7f, 0.0f,
        -0.2f, 0.0f, 0.05f, 0.2f, 0.0f, 0.05f, 0.0f, 1.7f, 0.05f,
    };
    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(tris), sizeof(tris));
    ofs.write(reinterpret_cast<const char*>(uvs), sizeof(uvs));
    ofs.write(reinterpret_cast<const char*>(pos), sizeof(pos));
}

struct ScopedTempWorkspace {
    std::filesystem::path root;

    explicit ScopedTempWorkspace(const std::string& tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        root = std::filesystem::temp_directory_path() /
               ("avatar_one_emb_" + tag + "_" + std::to_string(stamp));
        const auto ed = root / "data" / "derived" / "editor";
        const auto cache_dir = ed / "cache" / "demo_0-1_avatar_101";
        std::filesystem::create_directories(cache_dir);

        const std::string phash = avatar_one::ui::computePipelineFingerprint(root.string());
        writeMinimalIthm(cache_dir / "preview_mesh.bin");

        {
            std::ofstream cfs(ed / "clips_index.json");
            cfs << R"({"format":"ithaca-clips/1","count":1,"clips":[)"
                << R"({"id":"demo_0-1","name":"001-walk [0-1]","category":"body_motion",)"
                << R"("frames":2,"fps":30.0,"quality_score":0.95}]})";
        }
        {
            std::ofstream pfs(cache_dir / "preview.json");
            pfs << R"({"format":"ithaca-preview/1","fit_id":"demo@fitnet","label":"001-walk/0-1",)"
                << R"("solver":"fitnet","fps":30.0,"n_frames":2,"iou_pct":75.2,"kp_err_px":5.5,)"
                << R"("pipeline_hash":")" << phash << R"(",)"
                << R"("keypoint_names":["pelvis","head_top"],"edges":[[0,1]],)"
                << R"("frames":[)"
                << R"({"frame":0,"kp":[[0.0,0.9,0.0],[0.0,1.7,0.0]],"capsules":[[0.0,0.9,0.0,0.0,1.7,0.0,0.12]],"contact_feet":[1,1]},)"
                << R"({"frame":1,"kp":[[0.0,0.9,0.02],[0.0,1.7,0.02]],"capsules":[[0.0,0.9,0.02,0.0,1.7,0.02,0.12]],"contact_feet":[1,0]})"
                << R"(]})";
        }
    }

    ~ScopedTempWorkspace() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }

    avatar_one::ui::WorkflowConfig makeConfig() const {
        avatar_one::ui::WorkflowConfig cfg;
        cfg.repo_root = root.string();
        cfg.python_exe = "python3";
        return cfg;
    }
};

size_t countDistinctRgbSamples(const ithaca::io::Image& img) {
    std::set<uint32_t> colors;
    const int step_y = std::max(1, img.height / 32);
    const int step_x = std::max(1, img.width / 32);
    for (int y = 0; y < img.height; y += step_y) {
        const uint8_t* row = img.pixels.data() + static_cast<size_t>(y) * static_cast<size_t>(img.stride);
        for (int x = 0; x < img.width; x += step_x) {
            const uint32_t packed = (static_cast<uint32_t>(row[x * 4 + 0]) << 16) |
                                    (static_cast<uint32_t>(row[x * 4 + 1]) << 8) |
                                    static_cast<uint32_t>(row[x * 4 + 2]);
            colors.insert(packed);
        }
    }
    return colors.size();
}

}  // namespace

TEST_CASE("EmbeddedView hosts AvatarOneApp offscreen, captures RGBA8, resizes DPI, and detaches leak-free") {
#if !defined(__APPLE__) && !defined(_WIN32)
    g_skip_no_gpu = true;
    return;
#else
    ScopedTempWorkspace ws("single");
    TestNativeHost host(1280, 800);
    REQUIRE(host.handle().valid());

    ithaca::gui::EmbeddedViewSpec spec;
    spec.app_id = "avatar-one-plugin";
    spec.width = 1280;
    spec.height = 800;
    spec.theme = ithaca::gui::ThemeId::N1;
    spec.target_fps = 0.0f;  // deterministic manual renderFrame()

    const auto cfg = ws.makeConfig();
    auto attached = ithaca::gui::EmbeddedView::attach(
        host.handle(),
        spec,
        [cfg](ithaca::gui::AppServices& services) {
            return std::make_unique<avatar_one::ui::AvatarOneApp>(services, cfg, /*enable_head=*/false);
        });
    if (!attached.ok()) {
        if (attached.error().code == ithaca::ErrorCode::Device ||
            attached.error().code == ithaca::ErrorCode::Unsupported) {
            std::fprintf(stderr, "Skipping test_avatar_one_embedded: %s\n", attached.error().message.c_str());
            g_skip_no_gpu = true;
            return;
        }
    }
    REQUIRE(attached.ok());
    auto view = std::move(attached.value());
    CHECK(view->isAttached());

    // Render initial frames and inject mouse click on top stepper bar
    REQUIRE(view->renderFrame());
    view->injectMouseMove({340.0f, 22.0f});
    view->injectMouseButton(0, true);
    REQUIRE(view->renderFrame());
    view->injectMouseButton(0, false);
    REQUIRE(view->renderFrame());

    auto shot = view->captureFrame();
    REQUIRE(shot.ok());
    CHECK(shot.value().width >= 1280);
    CHECK(shot.value().height >= 800);
    CHECK(countDistinctRgbSamples(shot.value()) >= 6);

    // Dynamic resize + Retina 2x DPI rebuild
    view->setSize(1024, 680);
    view->setPixelScale(2.0f);
    REQUIRE(view->renderFrame());
    const auto px = view->framePixelSize();
    CHECK(px.width == 2048);
    CHECK(px.height == 1360);

    const auto final_stats = view->detach();
    CHECK_FALSE(view->isAttached());
    CHECK(final_stats.textures == 0);
    CHECK(final_stats.targets == 0);
#endif
}

TEST_CASE("EmbeddedView isolates two concurrent AvatarOneApp instances in one process") {
    if (g_skip_no_gpu) return;
#if defined(__APPLE__) || defined(_WIN32)
    ScopedTempWorkspace ws_a("multi_a");
    ScopedTempWorkspace ws_b("multi_b");
    TestNativeHost host_a(1100, 720);
    TestNativeHost host_b(960, 640);

    ithaca::gui::EmbeddedViewSpec spec_a;
    spec_a.app_id = "avatar-one-inst-a";
    spec_a.width = 1100;
    spec_a.height = 720;
    spec_a.theme = ithaca::gui::ThemeId::N1;
    spec_a.ui_scale = 1.0f;
    spec_a.target_fps = 0.0f;

    ithaca::gui::EmbeddedViewSpec spec_b;
    spec_b.app_id = "avatar-one-inst-b";
    spec_b.width = 960;
    spec_b.height = 640;
    spec_b.theme = ithaca::gui::ThemeId::TerracottaLight;
    spec_b.ui_scale = 1.25f;
    spec_b.target_fps = 0.0f;

    const auto cfg_a = ws_a.makeConfig();
    const auto cfg_b = ws_b.makeConfig();
    auto res_a = ithaca::gui::EmbeddedView::attach(
        host_a.handle(), spec_a, [cfg_a](ithaca::gui::AppServices& s) {
            return std::make_unique<avatar_one::ui::AvatarOneApp>(s, cfg_a, /*enable_head=*/false);
        });
    if (!res_a.ok() && res_a.error().code == ithaca::ErrorCode::Device) {
        g_skip_no_gpu = true;
        return;
    }
    REQUIRE(res_a.ok());
    auto res_b = ithaca::gui::EmbeddedView::attach(
        host_b.handle(), spec_b, [cfg_b](ithaca::gui::AppServices& s) {
            return std::make_unique<avatar_one::ui::AvatarOneApp>(s, cfg_b, /*enable_head=*/false);
        });
    REQUIRE(res_b.ok());

    auto view_a = std::move(res_a.value());
    auto view_b = std::move(res_b.value());
    for (int i = 0; i < 3; ++i) {
        REQUIRE(view_a->renderFrame());
        REQUIRE(view_b->renderFrame());
    }

    // Detaching instance A must leave instance B completely intact
    const auto stats_a = view_a->detach();
    CHECK(stats_a.textures == 0);
    CHECK(stats_a.targets == 0);
    REQUIRE(view_b->renderFrame());

    const auto stats_b = view_b->detach();
    CHECK(stats_b.textures == 0);
    CHECK(stats_b.targets == 0);
#endif
}

int main(int argc, char** argv) {
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    const int res = context.run();
    if (g_skip_no_gpu && res == 0) {
        return kSkipExitCode;
    }
    return res;
}
