// @component avatar-one-ui-core
// @purpose   Gesture animation kinematics and ithaca-behavior/1 JSON builder for the unified editor.
// @depends   io, core
#include "avatar_one/editor_controls.h"
#include "avatar_one/contracts.h"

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

void FaceGestureState::addCurrentCue(const std::string& spoken_text) {
    BehaviorCueDraft cue;
    cue.gesture = active_gesture == "none" ? "nod" : active_gesture;
    cue.spoken_text = spoken_text.empty()
        ? ("Cue #" + std::to_string(cues.size() + 1) + " (" + cue.gesture + ")")
        : spoken_text;
    cue.duration_s = gesture_duration_s;
    cue.jaw_open = jaw_open;
    cue.smile = smile;
    cue.brow_raise = brow_raise;
    cue.blink = blink;
    cue.gaze_yaw = gaze_yaw;
    cues.push_back(std::move(cue));
}

void FaceGestureState::removeLastCue() {
    if (!cues.empty()) cues.pop_back();
}

void FaceGestureState::clearCues() {
    cues.clear();
}

std::string FaceGestureState::toBehaviorJson(const std::string& spoken_text) const {
    nlohmann::json j;
    j["format"] = contracts::kBehaviorFormat;
    j["name"] = "editor_interactive_program";
    j["description"] = "Interactive gesture and expression program exported from avatar-one-gui";

    auto makeCueJson = [](double t_s, const BehaviorCueDraft& c) {
        const double brow = static_cast<double>(std::clamp(c.brow_raise, -1.0f, 1.0f));
        const double jaw = static_cast<double>(std::clamp(c.jaw_open, 0.0f, 1.0f));
        return nlohmann::json{
            {"t_s", t_s},
            {"duration_s", static_cast<double>(c.duration_s)},
            {"kind", "speak"},
            {"spoken_text", c.spoken_text},
            {"gesture", c.gesture.empty() ? "nod" : c.gesture},
            {"gaze_hint", c.gaze_yaw > 0.25f ? "right" : (c.gaze_yaw < -0.25f ? "left" : "user")},
            {"mood", {
                {"valence", static_cast<double>(c.smile)},
                {"smile", static_cast<double>(c.smile)},
                {"brow_raise_l", std::max(0.0, brow)},
                {"brow_raise_r", std::max(0.0, brow)},
                {"brow_furrow", std::max(0.0, -brow)},
                {"blink_trigger", static_cast<double>(c.blink)},
            }},
            {"visemes", nlohmann::json::array({
                {{"t", 0.0}, {"viseme", "AA"}, {"weight", jaw > 0.05 ? jaw : 0.6}},
                {{"t", static_cast<double>(c.duration_s) * 0.85}, {"viseme", "REST"}, {"weight", 0.0}},
            })},
        };
    };

    nlohmann::json arr = nlohmann::json::array();
    if (!cues.empty()) {
        double t_cur = 0.0;
        for (const auto& c : cues) {
            arr.push_back(makeCueJson(t_cur, c));
            t_cur += static_cast<double>(c.duration_s) + 0.1;
        }
    } else {
        BehaviorCueDraft single;
        single.gesture = active_gesture == "none" ? "nod" : active_gesture;
        single.spoken_text = spoken_text;
        single.duration_s = gesture_duration_s;
        single.jaw_open = jaw_open;
        single.smile = smile;
        single.brow_raise = brow_raise;
        single.blink = blink;
        single.gaze_yaw = gaze_yaw;
        arr.push_back(makeCueJson(0.0, single));
    }
    j["cues"] = std::move(arr);
    return j.dump(2);
}

}  // namespace avatar_one::ui
