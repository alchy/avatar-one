// @component avatar-one-ui-viewport3d
// @purpose   Hardware-accelerated interactive 3D UV avatar viewport (body + aux head/eyes/cornea/hair + splines/footprints).
// @depends   avatar-one-ui-core, gui, view, view3d
#pragma once

#include "avatar_one/editor_controls.h"
#include "avatar_one/editor_ctl.h"
#include "avatar_one/mesh_clip.h"
#include "avatar_one/preview_data.h"
#include "avatar_one/workflow_runner.h"

#include <ithaca/gui/app.h>
#include <ithaca/view/ui.h>
#include <ithaca/view3d/viewport.h>

#include <array>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace avatar_one::ui {

class SceneViewport3D {
public:
    using DrawBadgeCallback = std::function<void(
        ithaca::view::Canvas*,
        ithaca::view::Box,
        const WorkflowState&,
        bool)>;

    void init(ithaca::gui::AppServices& services);
    void shutdown(ithaca::gui::AppServices& services);
    void releaseTextures(ithaca::gui::AppServices& services);
    void clearMesh();

    bool reloadFromDisk(
        ithaca::gui::AppServices& services,
        const std::string& repo_root,
        const std::string& mesh_bin_path,
        const std::string& mesh_json_path,
        int frame_index = 0,
        bool treadmill_mode = false,
        ViewMode view_mode = ViewMode::Contour);

    void requestReloadFromDisk(
        const std::string& repo_root,
        const std::string& mesh_bin_path,
        const std::string& mesh_json_path);

    bool pumpAsyncLoad(
        ithaca::gui::AppServices& services,
        int frame_index,
        bool treadmill_mode,
        ViewMode view_mode);

    void applySceneModeStyles(ViewMode view_mode);
    void applyCameraPreset(int preset, FaceGestureState& controls);
    void syncCameraSliders(float yaw_deg, float pitch_deg);
    void markStyleDirty() { style_dirty_ = true; }

    bool hasMesh() const { return viewport_3d_ && body_mesh_layer_ != 0 && !mesh_clip_.empty(); }
    bool isLoading() const { return pending_future_.valid(); }
    bool hasBodyUvTexture() const { return body_uv_tex_id_.valid(); }
    int cameraPreset() const { return camera_preset_; }

    void draw(
        ithaca::view::Ui& ui,
        ithaca::view::Box box,
        const PreviewClip& preview_clip,
        const PlaybackState& playback,
        FaceGestureState& controls,
        ViewMode view_mode,
        bool show_capsules,
        double last_time,
        const WorkflowState& snap,
        bool busy,
        const DrawBadgeCallback& draw_badge_cb);

private:
    struct AuxMeshLayer {
        MeshClip clip;
        ithaca::view3d::LayerId layer_id = 0;
        ithaca::view::ImageId tex_id{};
        ithaca::view::ImageId bump_id{};
        std::vector<float> frame_buf;
    };

    struct AsyncLoadResult {
        uint64_t generation = 0;
        std::string bin_path;
        std::filesystem::file_time_type mtime{};
        bool has_mtime = false;
        bool ok = false;
        SceneMeshBundle bundle;
    };

    bool uploadBundle(
        ithaca::gui::AppServices& services,
        SceneMeshBundle&& bundle,
        int frame_index,
        bool treadmill_mode,
        ViewMode view_mode);
    void updateAnalyticsOverlays(
        const PreviewClip& preview_clip,
        const PlaybackState& playback,
        const FaceGestureState& controls,
        ViewMode view_mode,
        int fidx);
    void reapRetiredFutures(bool wait_all);

    ithaca::gui::AppServices* services_ = nullptr;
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
    ViewMode applied_style_mode_ = ViewMode::Contour;
    bool style_dirty_ = true;
    uint64_t load_generation_ = 0;
    std::string active_bin_path_;
    std::filesystem::file_time_type active_bin_mtime_{};
    bool has_active_bin_mtime_ = false;
    std::string pending_bin_path_;
    std::filesystem::file_time_type pending_bin_mtime_{};
    bool has_pending_bin_mtime_ = false;
    std::future<AsyncLoadResult> pending_future_;
    std::deque<std::future<AsyncLoadResult>> retired_futures_;
};

}  // namespace avatar_one::ui
