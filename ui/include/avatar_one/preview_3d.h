// @component avatar-one-ui-app
// @purpose   Real 3D skeleton + head/face player over ithaca::view::Canvas (no raw OpenGL/ImGui).
// @depends   avatar-one-ui-core, view
#pragma once

#include "avatar_one/editor_controls.h"
#include "avatar_one/preview_data.h"

#include <ithaca/view/ui.h>

namespace avatar_one::ui {

void drawAvatarPreview3D(
    ithaca::view::Ui& ui,
    ithaca::view::Box box,
    const FaceGestureState& state,
    const PreviewClip* clip = nullptr,
    const PlaybackState* playback = nullptr,
    const HeadFitSummary* head_summary = nullptr);

}  // namespace avatar_one::ui
