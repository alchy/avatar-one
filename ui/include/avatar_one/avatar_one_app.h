// @component avatar-one-ui-app
// @purpose   Real 3D AvatarOne editor over ithaca::view::IApp (real clip browser, 3D player + timeline, gesture/cue editor).
// @depends   avatar-one-ui-core, gui, view
#pragma once

#include "avatar_one/editor_controls.h"
#include "avatar_one/editor_ctl.h"
#include "avatar_one/mesh_clip.h"
#include "avatar_one/preview_data.h"
#include "avatar_one/workflow_runner.h"

#include <ithaca/gui/app.h>
#include <ithaca/view/app.h>
#include <ithaca/view3d/viewport.h>

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace avatar_one::ui {

class AvatarOneApp final : public ithaca::view::IApp {
public:
    AvatarOneApp(ithaca::gui::AppServices& services, WorkflowConfig config);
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
    void checkDiskAutoReload();
    void applyTabViewDefaults(int tab);
    void applyCameraPreset(int preset);
    void syncOverlayImage();
    void drawViewport3D(ithaca::view::Ui& ui, ithaca::view::Box box);
    void releaseImages();
    void pollControlApi();
    void writeControlState();
    void drawClipSelector(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawTabControls(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawGestureController(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy);
    void drawFitDiffAndTrainingCard(ithaca::view::Ui& ui, ithaca::view::Box box, const WorkflowState& snap, bool busy);
    void drawPlaybackBar(ithaca::view::Ui& ui, ithaca::view::Box box);

    ithaca::gui::AppServices& services_;
    WorkflowConfig config_;
    WorkflowRunner runner_;
    FaceGestureState controls_;
    ClipCatalog catalog_;
    PreviewClip preview_clip_;
    PlaybackState playback_;
    ExtractedGestureList gestures_;
    HeadFitSummary head_summary_;
    EditorCtl ctl_;

    int selected_tab_ = 0;  // 0=Import, 1=Body&Motion, 2=Head&Mimic, 3=TrainNN, 4=3DStudio
    int avatar_index_ = 1;  // 0=avatar_100, 1=avatar_101, 2=avatar_102
    double last_time_ = 0.0;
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
    std::string clips_index_path_ = "data/derived/editor/clips_index.json";
    std::string preview_json_path_ = "data/derived/editor/preview_frames.json";
    std::string gestures_json_path_ = "data/derived/editor/gestures.json";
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
    std::array<AuxMeshLayer, 4> aux_layers_{};  // 0=head, 1=eyes, 2=cornea, 3=hair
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

    ViewMode view_mode_ = ViewMode::VideoCompare;
    bool show_capsules_ = true;
    bool show_video_compare_ = true;
    int head_view_mode_ = 0;  // 0=3D Render, 1=4K UV, 2=3D Points
    int video_page_ = 0;      // pagination for 1. Videos tab
    std::string launch_dir_;
    std::string repo_name_;
    std::string git_branch_;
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
