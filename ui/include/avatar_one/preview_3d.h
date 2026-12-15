// @component avatar-one-ui-app
// @purpose   Interactive 3D skeleton + head/face preview rendered purely over ithaca::view::Canvas.
// @depends   avatar-one-ui-core, view
#pragma once

#include "avatar_one/editor_controls.h"

#include <ithaca/view/ui.h>

namespace avatar_one::ui {

// Render a live 3D perspective skeleton (top) + detailed 3D head/face (bottom) reacting to sliders & gestures.
void drawAvatarPreview3D(ithaca::view::Ui& ui, ithaca::view::Box box, const FaceGestureState& state);

}  // namespace avatar_one::ui
