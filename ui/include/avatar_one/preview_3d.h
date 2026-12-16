// @component avatar-one-ui-app
// @purpose   Real 3D volumetric capsule body + skeleton + video outline compare + head/face player over ithaca::view.
// @depends   avatar-one-ui-core, view
#pragma once

#include "avatar_one/editor_controls.h"
#include "avatar_one/editor_ctl.h"
#include "avatar_one/preview_data.h"

#include <ithaca/view/ui.h>

namespace avatar_one::ui {

struct PreviewRenderOptions {
    ViewMode view_mode = ViewMode::VideoCompare;
    bool show_capsules = true;
    bool show_video_compare = true;
    bool show_head_texture = false;
    bool show_head_3d = false;
    ithaca::view::ImageId overlay_image_id{};
    ithaca::view::ImageId aligned_avatar_image_id{};
    ithaca::view::ImageId textured_image_id{};
    ithaca::view::ImageId head_texture_id{};
};

void drawAvatarPreview3D(
    ithaca::view::Ui& ui,
    ithaca::view::Box box,
    const FaceGestureState& state,
    const PreviewClip* clip = nullptr,
    const PlaybackState* playback = nullptr,
    const HeadFitSummary* head_summary = nullptr,
    const PreviewRenderOptions& opts = {});

}  // namespace avatar_one::ui
