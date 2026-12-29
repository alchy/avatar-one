// @component avatar-fit-head-editor
// @purpose   Dedicated 60fps Real-Time OpenGL C++ editor for fitting AvatarBanks heads onto the avatar-one body mesh.
// @depends   avatar-one-ui-core, gui, view, view3d
#pragma once

#include "avatar_one/head_bank_registry.h"
#include "avatar_one/mesh_clip.h"

#include <ithaca/gui/app.h>
#include <ithaca/view/app.h>
#include <ithaca/view/canvas.h>
#include <ithaca/view/ui.h>
#include <ithaca/view3d/viewport.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace avatar_one::ui {

struct HeadFitVec3f {
    float x = 0.f;
    float y = 0.f;
    float z = 0.f;
};

inline HeadFitVec3f operator+(HeadFitVec3f a, HeadFitVec3f b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline HeadFitVec3f operator-(HeadFitVec3f a, HeadFitVec3f b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline HeadFitVec3f operator*(HeadFitVec3f a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(HeadFitVec3f a, HeadFitVec3f b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline HeadFitVec3f cross3(HeadFitVec3f a, HeadFitVec3f b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float norm3(HeadFitVec3f a) { return std::sqrt(std::max(0.f, dot3(a, a))); }
inline HeadFitVec3f normalize3(HeadFitVec3f a) {
    const float n = norm3(a);
    return (n > 1e-7f) ? (a * (1.f / n)) : HeadFitVec3f{0.f, 1.f, 0.f};
}

struct HeadFitMetrics {
    std::string bank_id = "default_head";
    double elapsed_ms = 0.0;
    int n_tris = 0;
    int open_edges = 0;
    double dih_mean = 0.0;
    double dih_max = 0.0;
    double head_scale = 1.0;
    double head_ratio = 0.0;
    HeadFitVec3f neck_origin{0.f, 1.44f, 0.f};
    HeadFitVec3f neck_axis{0.f, 0.94f, 0.34f};
    double curv_before = 0.0;
    double curv_after = 0.0;
    double norm_before = 0.0;
    double norm_after = 0.0;
    double norm_p95_after = 0.0;
    bool remeshed_dense = false;
    bool valid = false;
};

class HeadFitEditorApp final : public ithaca::view::IApp {
public:
    HeadFitEditorApp(ithaca::gui::AppServices& services, std::string repo_root, std::string python_exe);
    ~HeadFitEditorApp() override;

    void draw(ithaca::view::Ui& ui) override;
    void onShutdown() override;

private:
    static constexpr int kMandrelSegs = 36;
    static constexpr int kMandrelRings = 12;
    static constexpr int kSplineRings = 7;
    static constexpr int kSplineBins = 48;

    struct WeldRef {
        bool is_head = false;
        uint32_t idx = 0;
    };

    // Camera presets & app lifecycle / CLI stitch runner (head_fit_app.cpp)
    void setCameraNeckFront();
    void setCameraNeckSide();
    void setCameraNeckBack();
    void setCameraFullBody();
    void refreshBanks();
    void loadFittedParamsForSelected();
    void triggerRebuild(bool save_fitted);
    ithaca::view::ImageId loadOpaqueTexture(const std::string& path);
    void releaseTextures();
    void loadMeshesAndMetrics();
    void applyRenderMode();

    // Inner mandrel cylinder, cross-mesh weld groups & 60fps C++ neck deformer (head_fit_deform.cpp)
    void buildMandrelTopology();
    void spineBasis(HeadFitVec3f& a, HeadFitVec3f& e1, HeadFitVec3f& e2) const;
    void updateMandrelVertices();
    static void buildNeckAdjacency(const MeshClip& clip, std::vector<std::vector<uint32_t>>& adj);
    void buildWeldGroups();
    void enforceWeldLock();
    void applyRealtimeDeform();
    void refreshPointMarkers();

    // UI cards, parameter sliders & 3D viewport toolbar (head_fit_panels.cpp)
    void drawCardFrame(
        ithaca::view::Ui& ui,
        const char* id,
        const char* title,
        const char* sub,
        ithaca::view::Box box);
    void drawLeftPanel(ithaca::view::Ui& ui, ithaca::view::Box box);
    void drawRightViewport(ithaca::view::Ui& ui, ithaca::view::Box box);

    ithaca::gui::AppServices& services_;
    std::string repo_root_;
    std::string python_exe_;
    std::string out_dir_;

    std::unique_ptr<ithaca::view3d::Viewport> viewport_;
    ithaca::view3d::OrbitCamera camera_;
    ithaca::view3d::LayerId body_layer_ = 0;
    ithaca::view3d::LayerId head_layer_ = 0;
    ithaca::view3d::LayerId mandrel_layer_ = 0;
    MeshClip body_clip_;
    MeshClip head_clip_;
    std::vector<float> body_base_pos_, head_base_pos_;
    std::vector<float> body_pos_, head_pos_;
    std::vector<std::vector<uint32_t>> body_adj_, head_adj_;
    std::vector<std::vector<WeldRef>> weld_groups_;
    std::vector<float> mandrel_pos_;
    std::vector<uint32_t> mandrel_tris_;
    std::vector<ithaca::view3d::PointMarker> neck_markers_;
    std::vector<std::vector<ithaca::view3d::Vec3>> spline_pts_storage_;
    std::vector<ithaca::view3d::Polyline3> spline_polylines_;
    ithaca::view::ImageId body_tex_{}, body_bump_{}, head_tex_{}, head_bump_{};
    ithaca::view3d::MeshStyle body_base_style_{}, head_base_style_{};
    int render_mode_ = 2;  // Start in Wireframe so cylinder + splines + vertices are immediately clear

    // Real-time inner cylinder, circumferential splines & vertex display controls
    float mandrel_radius_mm_ = 38.0f;
    float mandrel_half_h_mm_ = 26.0f;
    float mandrel_falloff_mm_ = 12.0f;
    float mandrel_softness_ = 0.25f;
    float spline_stiffness_ = 0.45f;
    float rt_smooth_iters_ = 2.0f;
    bool show_mandrel_ = true;
    bool show_splines_ = true;
    bool show_vertices_ = true;
    bool hide_back_verts_ = true;
    int rt_colliding_verts_ = 0;
    float rt_max_push_mm_ = 0.f;
    float rt_max_seam_gap_mm_ = 0.f;

    // Base stitch parameters
    std::vector<HeadBankEntry> banks_;
    int selected_ = -1;
    float scale_override_ = 1.0f;
    float neck_y_offset_mm_ = 0.0f;
    float spline_smooth_mm_ = 0.8f;
    float sigma_theta_mm_ = 5.5f;
    float target_edge_mm_ = 3.0f;
    float max_spine_tilt_deg_ = 38.0f;
    float normal_iters_ = 16.0f;

    HeadFitMetrics metrics_;
    std::atomic<bool> busy_{false};
    std::atomic<bool> cancel_{false};
    std::atomic<bool> reload_pending_{false};
    std::thread worker_;
    std::mutex status_mtx_;
    std::string status_msg_;
};

}  // namespace avatar_one::ui
