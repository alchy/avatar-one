// @component avatar-one-ui-core
// @purpose   Gesture animation kinematics and ithaca-behavior/1 JSON builder for the unified editor.
// @depends   io, core
#include "avatar_one/editor_controls.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>

namespace avatar_one::ui {

namespace {
constexpr float kPi = 3.14159265358979323846f;
}  // namespace

void FaceGestureState::triggerGesture(const std::string& name) {
    active_gesture = name;
    gesture_time_s = 0.0f;
}

void FaceGestureState::resetExpression() {
    jaw_open = 0.0f;
    smile = 0.15f;
    brow_raise = 0.0f;
    blink = 0.0f;
    gaze_yaw = 0.0f;
    gaze_pitch = 0.0f;
    active_gesture = "none";
    gesture_time_s = 0.0f;
}

void FaceGestureState::tick(float dt_s) {
    if (active_gesture == "none" || dt_s <= 0.0f) return;
    gesture_time_s += std::min(dt_s, 0.1f);
    if (gesture_time_s >= gesture_duration_s) {
        active_gesture = "none";
        gesture_time_s = 0.0f;
    }
}

void FaceGestureState::currentGesturePose(
    float& head_yaw_rad,
    float& head_pitch_rad,
    float& head_roll_rad,
    float& shoulder_lift,
    float& hand_open) const {
    head_yaw_rad = 0.0f;
    head_pitch_rad = 0.0f;
    head_roll_rad = 0.0f;
    shoulder_lift = 0.0f;
    hand_open = 0.0f;

    if (active_gesture == "none" || gesture_duration_s <= 1e-4f) return;
    const float u = std::clamp(gesture_time_s / gesture_duration_s, 0.0f, 1.0f);
    const float env = std::sin(kPi * u);  // smooth C1 envelope 0 -> 1 -> 0

    if (active_gesture == "nod") {
        head_pitch_rad = 0.24f * env * std::sin(4.0f * kPi * u);
    } else if (active_gesture == "shake") {
        head_yaw_rad = 0.30f * env * std::sin(4.0f * kPi * u);
    } else if (active_gesture == "tilt") {
        head_roll_rad = 0.22f * env;
    } else if (active_gesture == "shrug") {
        shoulder_lift = env;
        head_roll_rad = 0.10f * env;
        hand_open = 0.5f * env;
    } else if (active_gesture == "open_hands") {
        hand_open = env;
        shoulder_lift = 0.25f * env;
    }
}

std::string FaceGestureState::toBehaviorJson(const std::string& spoken_text) const {
    nlohmann::json j;
    j["format"] = "ithaca-behavior/1";
    j["name"] = "editor_interactive_program";
    j["fps"] = 30.0;
    j["steps"] = nlohmann::json::array({
        {
            {"t_s", 0.0},
            {"duration_s", static_cast<double>(gesture_duration_s)},
            {"phase", "speaking"},
            {"spoken_text", spoken_text},
            {"gesture", active_gesture == "none" ? "nod" : active_gesture},
            {"face", {
                {"jaw_open", static_cast<double>(jaw_open)},
                {"smile", static_cast<double>(smile)},
                {"brow_raise", static_cast<double>(brow_raise)},
                {"blink", static_cast<double>(blink)},
                {"gaze_yaw_rad", static_cast<double>(gaze_yaw)},
                {"gaze_pitch_rad", static_cast<double>(gaze_pitch)},
            }},
        }
    });
    return j.dump(2);
}

}  // namespace avatar_one::ui
