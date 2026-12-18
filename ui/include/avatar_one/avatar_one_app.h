// @component avatar-one-ui-app
// @purpose   Real 3D AvatarOne editor over ithaca::view::IApp (real clip browser, 3D player + timeline, gesture/cue editor).
// @depends   avatar-one-ui-core, gui, view
#pragma once

#include "avatar_one/editor_controls.h"
#include "avatar_one/editor_ctl.h"
#include "avatar_one/head_hook.h"
#include "avatar_one/mesh_clip.h"
#include "avatar_one/preview_data.h"
#include "avatar_one/workflow_runner.h"

#include <ithaca/gui/app.h>
#include <ithaca/view/app.h>
#include <ithaca/view3d/viewport.h>

#include <array>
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
    void startAction(const std::string& tag, const std::vector<std::string>& args);
    const char* currentAvatarId() const;
    void cycleAvatar(bool busy);
    void onJobFinished();
    void reloadOutputsFromDisk();
    void reloadMesh3DFromDisk();
    void clearActivePreview();
    std::string clipCachePreviewPath(const ClipEntry& entry) const;
    void selectClipEntry(int idx, bool busy, bool force_rebuild = false);
    bool isClipCacheFresh(const ClipEntry& c) const;
    void enqueueStaleClips();
    void pumpStaleRecomputeQueue();
    void applySceneModeStyles();
    void checkDiskAutoReload();
    void pollLiveIterSnapshot();
    void clearLiveIterSnapshot();
    void applyTabViewDefaults(int tab);
    void applyCameraPreset(int preset);
    void syncOverlayImage();
    void drawViewport3D(ithaca::view::Ui& ui, ithaca::view::Box box);
    void releaseImages();
    void pollControlApi();
    void writeControlState();
    void drawClipSelector(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawStepVideo(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawStepContours(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawStepMotionFit(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawStepHeadUV(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawStepTrainRL(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawStepStudio(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawGestureController(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawLiveProgressMonitor(ithaca::view::Ui& ui, ithaca::view::Box box, const WorkflowState& snap, bool busy);
    void drawViewportComputingBadge(ithaca::view::Canvas* ov, ithaca::view::Box vp_box, const WorkflowState& snap, bool busy);
    void drawPlaybackBar(ithaca::view::Ui& ui, ithaca::view::Box box);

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

    int selected_tab_ = 0;  // 0=Video, 1=Contours, 2=MotionFit, 3=HeadUV, 4=TrainRL, 5=Studio
    int avatar_index_ = 1;  // 0=avatar_100, 1=avatar_101, 2=avatar_102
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

    struct AuxMeshLayer {
        MeshClip clip;
        ithaca::view3d::LayerId layer_id = 0;
        ithaca::view::ImageId tex_id{};
        ithaca::view::ImageId bump_id{};
        std::vector<float> frame_buf;
    };

    // Hardware-accelerated interactive 3D UV avatar viewport (ithaca::view3d)
    std::unique_ptr<ithaca::view3d::Viewport> viewport_3d_;
    ithaca::view3d::OrbitCamera camera_3d_;
    ithaca::view3d::LayerId body_mesh_layer_ = 0;
    MeshClip mesh_clip_;
    ithaca::view::ImageId body_uv_tex_id_{};
    ithaca::view::ImageId body_bump_tex_id_{};
    ithaca::view3d::MeshStyle body_base_style_{};
    std::array<AuxMeshLayer, 4> aux_layers_{};  // 0=head, 1=eyes, 2=cornea, 3=hair
    std::array<ithaca::view3d::MeshStyle, 4> aux_base_styles_{};
    HeadExprBlendshapes head_expr_;
    float last_expr_jaw_ = -1.0f;
    float last_expr_smile_ = -1.0f;
    float last_expr_brow_ = -1.0f;
    float last_expr_blink_ = -1.0f;
    int camera_preset_ = 0;  // 0=Full, 1=Upper, 2=Face
    std::vector<float> mesh_frame_buf_;
    int last_uploaded_mesh_frame_ = -1;
    bool last_uploaded_mesh_treadmill_ = false;
    float last_slider_cam_yaw_ = 0.0f;
    float last_slider_cam_pitch_ = 0.0f;

    ViewMode view_mode_ = ViewMode::Contour;
    ViewMode applied_style_mode_ = ViewMode::Contour;
    bool style_dirty_ = true;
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

    // Live iteration viewer during infer-nn
    bool follow_live_compute_ = false;
    std::string live_iter_dir_;
    std::filesystem::file_time_type live_iter_mtime_{};
    bool has_live_iter_mtime_ = false;
    ithaca::view::ImageId live_iter_image_id_{};
    std::string live_iter_phase_;
    std::string live_iter_clip_;
    int live_iter_step_ = 0;
    int live_iter_total_ = 0;
    float live_iter_progress_ = 0.0f;
    float live_iter_iou_ = 0.0f;
    float live_iter_kp_err_ = 0.0f;
    int live_iter_seq_ = 0;
};

}  // namespace avatar_one::ui
