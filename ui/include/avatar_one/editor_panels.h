// @component avatar-one-ui-panels
// @purpose   The 6 workflow step panels (Video, Contours, MotionFit, HeadUV, TrainRL, Studio) over ithaca::view::Ui.
// @depends   avatar-one-ui-core, head-hook, view
#pragma once

#include "avatar_one/editor_controls.h"
#include "avatar_one/editor_ctl.h"
#include "avatar_one/head_hook.h"
#include "avatar_one/preview_data.h"

#include <ithaca/view/ui.h>

#include <functional>
#include <string>
#include <vector>

namespace avatar_one::ui {

bool drawMatrixSlider(
    ithaca::view::Ui& ui,
    const char* id,
    const char* label,
    float& val,
    ithaca::view::SliderSpec spec,
    ithaca::view::Box cell);

ithaca::view::Box drawGroupCard(
    ithaca::view::Ui& ui,
    const char* id,
    const char* title,
    const char* subtitle,
    ithaca::view::Box box);

struct PanelContext {
    FaceGestureState& controls;
    ClipCatalog& catalog;
    const PreviewClip& preview_clip;
    PlaybackState& playback;
    const ExtractedGestureList& gestures;
    const HeadFitSummary& head_summary;
    IHeadModule* head_mod = nullptr;
    int& head_view_mode;
    int& video_page;
    int& selected_tab;
    double last_time = 0.0;
    ViewMode& view_mode;
    bool& show_video_compare;
    const std::string& repo_root;
    std::string& preview_json_path;
    std::string& preview_mesh_bin_path;
    std::string& preview_mesh_json_path;
    std::string& loading_clip_label;
    bool has_overlay_image = false;
    bool has_mesh_3d = false;
    const char* current_avatar_id = "avatar_101";

    std::function<void(const std::string&, const std::vector<std::string>&)> startAction;
    std::function<void(int, bool, bool)> selectClipEntry;
    std::function<void()> openImportDialog;
    std::function<void(int)> applyTabViewDefaults;
    std::function<void(int)> applyCameraPreset;
    std::function<void()> clearActivePreview;
    std::function<void(bool)> cycleAvatar;
    std::function<void()> markSceneStyleDirty;
    std::function<void()> reloadSavedFit;
};

void drawStepVideo(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy, PanelContext& ctx);
void drawStepContours(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy, PanelContext& ctx);
void drawStepMotionFit(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy, PanelContext& ctx);
void drawStepHeadUV(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy, PanelContext& ctx);
void drawStepTrainRL(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy, PanelContext& ctx);
void drawStepStudio(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy, PanelContext& ctx);

}  // namespace avatar_one::ui
