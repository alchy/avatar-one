// @component avatar-one-ui-app
// @purpose   Real 3D AvatarOne editor over ithaca::view::IApp (real clip browser, 3D player + timeline, gesture/cue editor).
// @depends   avatar-one-ui-core, gui, view
#pragma once

#include "avatar_one/editor_controls.h"
#include "avatar_one/editor_ctl.h"
#include "avatar_one/head_hook.h"
#include "avatar_one/live_preview_watcher.h"
#include "avatar_one/preview_data.h"
#include "avatar_one/scene_viewport_3d.h"
#include "avatar_one/workflow_runner.h"

#include <ithaca/gui/app.h>
#include <ithaca/view/app.h>

#include <deque>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace avatar_one::ui {

class AvatarOneApp final : public ithaca::view::IApp {
public:
    AvatarOneApp(ithaca::gui::AppServices& services, WorkflowConfig config, bool enable_head = true);
    ~AvatarOneApp() override;

    void onFrameBegin(const ithaca::view::FrameInfo& frame) override;
    void draw(ithaca::view::Ui& ui) override;
    void onShutdown() override;

private:
    // Lifecycle, disk reload & image slot management (avatar_one_app.cpp)
    std::string resolvePath(const std::string& rel) const;
    const char* currentAvatarId() const;
    void cycleAvatar(bool busy);
    void reloadOutputsFromDisk();
    void reloadMesh3DFromDisk();
    void clearActivePreview();
    void checkDiskAutoReload();
    void applyTabViewDefaults(int tab);
    void openImportDialog();
    void syncOverlayImage();
    void releaseImages();

    // Job runner, per-clip cache queue & control API (avatar_one_app_jobs.cpp)
    void startAction(const std::string& tag, const std::vector<std::string>& args);
    void onJobFinished();
    std::string clipCachePreviewPath(const ClipEntry& entry) const;
    void selectClipEntry(int idx, bool busy, bool force_rebuild = false);
    bool isClipCacheFresh(const ClipEntry& c) const;
    void enqueueStaleClips();
    void pumpStaleRecomputeQueue();
    void pollControlApi();
    void writeControlState();

    // Topbar, stepper, progress monitor, viewport layout & status bar (avatar_one_app_ui.cpp)
    void drawHeaderAndStepper(
        ithaca::view::Ui& ui,
        ithaca::view::Box hdr,
        ithaca::view::Box tab_row,
        const WorkflowState& snap,
        bool busy);
    void drawClipSelector(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawLiveProgressMonitor(ithaca::view::Ui& ui, ithaca::view::Box box, const WorkflowState& snap, bool busy);
    void drawViewportComputingBadge(ithaca::view::Canvas* ov, ithaca::view::Box vp_box, const WorkflowState& snap, bool busy);
    void drawPlaybackBar(ithaca::view::Ui& ui, ithaca::view::Box box);
    void drawStatusBar(ithaca::view::Ui& ui, ithaca::view::Box sb, bool busy);

    ithaca::gui::AppServices& services_;
    WorkflowConfig config_;
    WorkflowRunner runner_;
    std::unique_ptr<IHeadModule> head_mod_;
    FaceGestureState controls_;
    ClipCatalog catalog_;
    PreviewClip preview_clip_;
    PlaybackState playback_;
    ExtractedGestureList gestures_;
    HeadFitSummary head_summary_;
    EditorCtl ctl_;
    SceneViewport3D scene_vp_;
    LivePreviewWatcher live_preview_;

    int selected_tab_ = 0;  // 0=Video, 1=Contours, 2=MotionFit, 3=HeadUV, 4=TrainRL, 5=Studio
    int avatar_index_ = 1;  // 0=avatar_100, 1=avatar_101, 2=avatar_102
    int copy_id_flash_ = 0;
    double last_time_ = 0.0;
    double job_start_time_ = 0.0;
    double job_done_time_ = -10.0;
    double last_job_duration_ = 0.0;
    int active_job_step_ = -1;
    std::string active_action_label_;
    std::string last_done_label_;
    double last_state_write_time_ = -1.0;
    double last_mtime_check_time_ = -1.0;
    std::filesystem::file_time_type preview_mtime_{};
    bool has_preview_mtime_ = false;
    std::filesystem::file_time_type head_summary_mtime_{};
    bool has_head_summary_mtime_ = false;
    std::filesystem::file_time_type mesh_bin_mtime_{};
    bool has_mesh_bin_mtime_ = false;
    float current_max_fps_ = 0.0f;
    int ctl_commands_processed_ = 0;
    bool initial_scan_done_ = false;
    bool was_running_ = false;
    std::string active_action_tag_;
    std::string last_failed_tag_;
    std::string clips_index_path_ = "data/derived/editor/clips_index.json";
    std::string preview_json_path_ = "data/derived/editor/preview_frames.json";
    std::string gestures_json_path_ = "data/derived/editor/body/gestures.json";
    std::string head_summary_path_ = "data/derived/editor/head_fit_summary.json";
    std::string head_texture_path_ = "data/derived/editor/head_texture.png";
    std::string head_render_path_ = "data/derived/editor/head_render.png";
    std::string preview_mesh_bin_path_ = "data/derived/editor/preview_mesh.bin";
    std::string preview_mesh_json_path_ = "data/derived/editor/preview_mesh.json";

    ViewMode view_mode_ = ViewMode::Contour;
    std::string loading_clip_label_;
    bool show_capsules_ = true;
    bool show_video_compare_ = true;
    int head_view_mode_ = 0;  // 0=3D Viewport, 1=Head Render, 2=4K UV, 3=3D Points
    int video_page_ = 0;      // pagination for 1. Videos tab
    std::string launch_dir_;
    std::string repo_name_;
    std::string git_branch_;
    std::string pipeline_hash_;
    std::deque<int> stale_recompute_queue_;
    int active_recompute_clip_idx_ = -1;
    float prev_iou_pct_ = 0.0f;
    float prev_kp_err_px_ = 0.0f;
    bool has_prev_fit_metrics_ = false;
    ithaca::view::DialogId import_dialog_id_ = 0;
    std::string loaded_overlay_path_;
    ithaca::view::ImageId overlay_image_id_{};
    std::string loaded_aligned_path_;
    ithaca::view::ImageId aligned_avatar_image_id_{};
    std::string loaded_textured_path_;
    ithaca::view::ImageId textured_image_id_{};
    std::string loaded_head_tex_path_;
    ithaca::view::ImageId head_texture_id_{};
    std::string loaded_head_render_path_;
    ithaca::view::ImageId head_render_id_{};
};

}  // namespace avatar_one::ui
