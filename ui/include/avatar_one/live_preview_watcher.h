// @component avatar-one-ui-live-preview
// @purpose   Watches live_iter.json / live_iter.png emitted during infer-nn and renders the live fit panel.
// @depends   avatar-one-ui-core, gui, view
#pragma once

#include <ithaca/gui/app.h>
#include <ithaca/view/ui.h>

#include <filesystem>
#include <string>
#include <vector>

namespace avatar_one::ui {

class LivePreviewWatcher {
public:
    explicit LivePreviewWatcher(std::string repo_root = {});

    void beginRun(
        const std::vector<std::string>& args,
        const std::string& active_clip_name,
        const std::string& fallback_preview_path);

    void poll(ithaca::gui::AppServices& services, bool running_infer);
    void clear(ithaca::gui::AppServices& services);
    void releaseImage(ithaca::gui::AppServices& services);

    bool hasImage() const { return image_id_.valid(); }

    bool followLive() const { return follow_live_compute_; }
    void setFollowLive(bool follow) { follow_live_compute_ = follow; }
    void toggleFollowLive() { follow_live_compute_ = !follow_live_compute_; }

    void drawPanel(
        ithaca::view::Ui& ui,
        ithaca::view::Box box,
        double last_time,
        double job_start_time,
        const std::string& fallback_label) const;

private:
    std::string repo_root_;
    bool follow_live_compute_ = true;
    std::string dir_;
    std::filesystem::file_time_type mtime_{};
    bool has_mtime_ = false;
    ithaca::view::ImageId image_id_{};
    std::string phase_;
    std::string clip_;
    int step_ = 0;
    int total_ = 0;
    float progress_ = 0.0f;
    float iou_ = 0.0f;
    float kp_err_ = 0.0f;
    float live_iter_coll_mm_ = 0.0f;
    float live_iter_pel_z_ = 0.0f;
    int seq_ = 0;
};

}  // namespace avatar_one::ui
