// @component avatar-one-ui-live-preview
// @purpose   Watches live_iter.json / live_iter.png emitted during infer-nn and renders the live fit panel.
// @depends   avatar-one-ui-core, gui, view
#include "avatar_one/live_preview_watcher.h"
#include "avatar_one/contracts.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <utility>

namespace avatar_one::ui {

namespace {

std::string resolveMaybeRelative(const std::string& repo_root, const std::string& p) {
    if (p.empty()) return {};
    if (std::filesystem::path(p).is_absolute() || repo_root.empty()) return p;
    return (std::filesystem::path(repo_root) / p).string();
}

}  // namespace

LivePreviewWatcher::LivePreviewWatcher(std::string repo_root)
    : repo_root_(std::move(repo_root)) {}

void LivePreviewWatcher::beginRun(
    const std::vector<std::string>& args,
    const std::string& active_clip_name,
    const std::string& fallback_preview_path) {
    std::string out_arg;
    std::string arrays_arg;
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == "--out") {
            out_arg = args[i + 1];
        } else if (args[i] == "--arrays") {
            arrays_arg = args[i + 1];
        }
    }
    if (!active_clip_name.empty()) {
        clip_ = active_clip_name;
    } else if (!arrays_arg.empty()) {
        clip_ = std::filesystem::path(arrays_arg).stem().string();
    }
    phase_ = "Initializing";
    const std::filesystem::path out_p = out_arg.empty()
        ? std::filesystem::path(fallback_preview_path)
        : std::filesystem::path(out_arg);
    dir_ = out_p.parent_path().string();
    std::error_code ec;
    std::filesystem::remove(std::filesystem::path(dir_) / "live_iter.json", ec);
    std::filesystem::remove(std::filesystem::path(dir_) / "live_iter.png", ec);
}

void LivePreviewWatcher::releaseImage(ithaca::gui::AppServices& services) {
    if (image_id_.valid()) {
        services.images().release(image_id_);
        image_id_ = {};
    }
}

void LivePreviewWatcher::clear(ithaca::gui::AppServices& services) {
    releaseImage(services);
    dir_.clear();
    has_mtime_ = false;
    phase_.clear();
    clip_.clear();
    step_ = 0;
    total_ = 0;
    progress_ = 0.0f;
    iou_ = 0.0f;
    kp_err_ = 0.0f;
    live_iter_coll_mm_ = 0.0f;
    live_iter_pel_z_ = 0.0f;
    seq_ = 0;
}

void LivePreviewWatcher::poll(ithaca::gui::AppServices& services, bool running_infer) {
    if (!running_infer || dir_.empty()) {
        return;
    }
    std::error_code ec;
    const std::filesystem::path meta_p = std::filesystem::path(dir_) / "live_iter.json";
    if (!std::filesystem::exists(meta_p, ec)) {
        return;
    }
    const auto mt = std::filesystem::last_write_time(meta_p, ec);
    if (ec || (has_mtime_ && mt == mtime_)) {
        return;
    }
    try {
        std::ifstream f(meta_p);
        if (!f.is_open()) return;
        const auto j = nlohmann::json::parse(f);
        if (!j.is_object()) return;
        if (j.contains("format") &&
            (!j["format"].is_string() || j["format"].get<std::string>() != contracts::kLiveIterFormat)) {
            return;
        }
        const int seq = j.value("seq", 0);
        if (seq <= 0 || seq == seq_) return;
        const std::string img_path = resolveMaybeRelative(
            repo_root_,
            j.value("image_path", (std::filesystem::path(dir_) / "live_iter.png").string()));
        if (!std::filesystem::exists(img_path, ec)) return;
        // Double-buffered swap: load new texture first so a transient read error never flashes empty
        auto res = services.images().load(img_path);
        if (!res.ok()) return;
        if (image_id_.valid()) {
            services.images().release(image_id_);
        }
        image_id_ = res.value();
        mtime_ = mt;
        has_mtime_ = true;
        seq_ = seq;
        phase_ = j.value("phase", std::string{});
        clip_ = j.value("clip_label", std::string{});
        step_ = j.value("step", 0);
        total_ = j.value("total_steps", 0);
        progress_ = j.value("progress", 0.0f);
        iou_ = j.value("iou_pct", 0.0f);
        kp_err_ = j.value("kp_err_px", 0.0f);
        live_iter_coll_mm_ = j.value("collision_mm", 0.0f);
        live_iter_pel_z_ = j.value("pel_z_m", 0.0f);
    } catch (...) {
        // Ignore transient partial read
    }
}

void LivePreviewWatcher::drawPanel(
    ithaca::view::Ui& ui,
    ithaca::view::Box box,
    double last_time,
    double job_start_time,
    const std::string& fallback_label) const {
    using namespace ithaca::view;

    Canvas& lc = ui.canvas("live_iter_viewport", box);
    lc.rect(box, Ink::Panel, 6.f);
    lc.frame(box, Ink::Apricot, 6.f, 1.5f);

    const float hdr_h = 30.f;
    const float ftr_h = 22.f;
    const Box hdr_box{box.x + 6.f, box.y + 5.f, box.w - 12.f, hdr_h};
    const Box img_box{box.x + 6.f, box.y + hdr_h + 6.f, box.w - 12.f,
                      std::max(60.f, box.h - hdr_h - ftr_h - 14.f)};
    const Box ftr_box{box.x + 6.f, box.y + box.h - ftr_h - 4.f, box.w - 12.f, ftr_h};

    const float pulse = 0.55f + 0.45f * std::sin(static_cast<float>(last_time) * 6.0f);
    lc.circle({hdr_box.x + 10.f, hdr_box.y + 13.f}, 5.f, Paint(Ink::Apricot, pulse));
    char live_hdr[280];
    const char* clip_lbl = clip_.empty() ? fallback_label.c_str() : clip_.c_str();
    if (image_id_.valid() && total_ > 0) {
        std::snprintf(
            live_hdr,
            sizeof(live_hdr),
            "LIVE: %s | %s [%d/%d] | IoU %.1f%% · kp %.1fpx · coll %.0fmm · z %.1fm",
            clip_lbl,
            phase_.c_str(),
            step_,
            total_,
            iou_,
            kp_err_,
            live_iter_coll_mm_,
            live_iter_pel_z_);
    } else {
        const double elapsed = std::max(0.0, last_time - job_start_time);
        std::snprintf(live_hdr, sizeof(live_hdr), "LIVE: %s  |  Preparing FitNet & masks... (%.1fs)",
                      clip_lbl, elapsed);
    }
    lc.textFit({hdr_box.x + 22.f, hdr_box.y + 6.f}, live_hdr, hdr_box.w - 28.f, Ink::Text, Font::Label, Align::Left);

    if (image_id_.valid()) {
        ui.image(image_id_, img_box, ImageFit::Contain);
    } else {
        const float cx = img_box.x + img_box.w * 0.5f;
        const float cy = img_box.y + img_box.h * 0.46f;
        const float a0 = static_cast<float>(last_time) * 4.8f;
        lc.arc({cx, cy}, 20.f, a0, a0 + 4.4f, Ink::Apricot, 3.2f);
        lc.text({cx, cy + 34.f}, "Starting next clip in live fit view...", Ink::Hint, Font::Label, Align::Center);
    }

    lc.textFit({ftr_box.x + 4.f, ftr_box.y + 3.f},
               "Blue = Video GT contour  |  Green = 3D Mesh fit  |  Cyan = Skeleton  |  Orange = 2D keypoints",
               ftr_box.w - 8.f, Ink::Hint, Font::Label, Align::Center);
}

}  // namespace avatar_one::ui
