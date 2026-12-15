// @component avatar-one-ui-core
// @purpose   Interactive gesture & facial expression controller state + ithaca-behavior/1 JSON export.
// @depends   io, core
#pragma once

#include <string>
#include <vector>

namespace avatar_one::ui {

struct BehaviorCueDraft {
    std::string gesture = "nod";
    std::string spoken_text;
    float duration_s = 1.4f;
    float jaw_open = 0.0f;
    float smile = 0.15f;
    float brow_raise = 0.0f;
    float blink = 0.0f;
    float gaze_yaw = 0.0f;
};

struct FaceGestureState {
    // Facial expression sliders
    float jaw_open = 0.0f;     // [0, 1]
    float smile = 0.15f;       // [0, 1]
    float brow_raise = 0.0f;   // [-1, 1]
    float blink = 0.0f;        // [0, 1]
    float gaze_yaw = 0.0f;     // [-0.6, 0.6] rad
    float gaze_pitch = 0.0f;   // [-0.4, 0.4] rad

    // Body/head gesture playback ("none" | "nod" | "shake" | "shrug" | "tilt" | "open_hands")
    std::string active_gesture = "none";
    float gesture_time_s = 0.0f;
    float gesture_duration_s = 1.4f;

    // Preview camera orbit & 3D studio controls
    float cam_yaw_deg = 12.0f;
    float cam_pitch_deg = -6.0f;
    float walk_speed = 1.0f;      // [0.0, 2.5] treadmill & playback speed multiplier
    float arm_l_lift = 0.0f;      // [-0.5, 1.0] live left arm raise offset (m)
    float arm_r_lift = 0.0f;      // [-0.5, 1.0] live right arm raise offset (m)
    float arm_spread = 0.0f;      // [-0.4, 0.8] live arm lateral spread offset (m)
    bool treadmill_mode = true;   // infinite scrolling floor grid + foot contact anchors

    // Selected scenario & clip paths (relative to repo root or absolute)
    std::string behavior_path = "examples/behaviors/studio_welcome.json";
    std::string clip_path;
    std::vector<BehaviorCueDraft> cues;

    void triggerGesture(const std::string& name);
    void resetExpression();
    void tick(float dt_s);
    void addCurrentCue(const std::string& spoken_text = "");
    void removeLastCue();
    void clearCues();

    // Current animated head angles [yaw_rad, pitch_rad, roll_rad] and shoulder lift [0..1].
    void currentGesturePose(float& head_yaw_rad, float& head_pitch_rad, float& head_roll_rad,
                            float& shoulder_lift, float& hand_open) const;

    // Export current interactive pose & gesture as an ithaca-behavior/1 JSON string.
    std::string toBehaviorJson(const std::string& spoken_text = "Ahoj z avatar-one editoru!") const;
};

}  // namespace avatar_one::ui
