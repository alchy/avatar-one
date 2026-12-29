// @component avatar-one-ui-core
// @purpose   Real clip catalog (categorized + multi-select), 3D motion preview (25 joints + capsules + treadmill + contacts + blending).
// @depends   io, core
#pragma once

#include <array>
#include <string>
#include <utility>
#include <vector>

namespace avatar_one::ui {

struct ClipEntry {
    std::string id;
    std::string name;
    std::string category = "body_motion";  // body_motion | face_head | gesture
    std::string arrays_path;
    std::string video_path;
    std::string meta_dir;
    int frames = 0;
    float fps = 30.0f;
    float quality_score = 0.0f;
    float locomotion_m = 0.0f;
    float head_yaw_span_deg = 0.0f;
    bool checked = false;
};

struct ClipCatalog {
    std::vector<ClipEntry> clips;
    int selected_index = -1;
    std::string category_filter = "all";  // all | body_motion | face_head | gesture

    bool parseScanClipsJson(const std::string& json_text);
    bool loadFromFile(const std::string& path);
    const ClipEntry* selected() const;
    void selectNext();
    void selectPrev();
    std::vector<int> filteredIndices() const;
    std::vector<std::string> checkedArraysPaths() const;
    void toggleChecked(int idx);
    void checkAllFiltered(bool value);
};

struct PreviewFaceFrame {
    float jaw_open = 0.0f;
    float smile = 0.15f;
    float brow_raise = 0.0f;
    float blink = 0.0f;
    float gaze_yaw = 0.0f;
    float gaze_pitch = 0.0f;
    std::string spoken_text;
    std::string gesture;
    bool has_face_channels = false;
};

struct Capsule3D {
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    float bx = 0.0f, by = 0.0f, bz = 0.0f;
    float r = 0.05f;
};

struct PreviewFrame {
    int source_frame = 0;                          // original video/clip frame index ("frame" in ithaca-preview/1)
    float t_s = 0.0f;
    std::vector<std::array<float, 3>> joints;      // meters, +Y up, +Z forward
    std::vector<Capsule3D> capsules;               // volumetric 3D body capsules
    std::string overlay_image;                     // real video frame with 3D outline overlay
    std::string aligned_avatar_image;              // 1:1 camera-matched avatar above video (exact size/pos)
    std::string textured_image;                    // DQS textured 3D body+head render from video
    float iou_pct = 0.0f;                          // per-frame silhouette IoU %
    float kp_err_px = 0.0f;                        // per-frame median 2D keypoint error (px)
    std::vector<std::array<float, 2>> outline_2d;  // normalized [0..1] 2D silhouette points
    std::array<float, 2> contact_feet{0.0f, 0.0f}; // [L, R] stance contact [0..1]
    std::array<float, 2> root_vel_xz{0.0f, 0.0f};  // [vx, vz] m/s for infinite treadmill
    PreviewFaceFrame face;
};

struct ExtractedGesture {
    std::string name;
    std::string kind;
    int start_frame = 0;
    int end_frame = 0;
    float t_start_s = 0.0f;
    float t_end_s = 0.0f;
    float confidence = 1.0f;
};

struct FootprintMark {
    int frame = 0;
    int foot = 0;        // 0 = Left, 1 = Right
    float x = 0.0f;      // meters on floor
    float z = 0.0f;      // meters on floor
    float slip_mm = 0.0f;
};

struct JointSpline3D {
    std::string name;
    float mean_smooth = 0.5f;
    float mean_sil_change = 0.0f;
    std::vector<float> smooth_strength;
    std::vector<float> vel_change;
    std::vector<std::array<float, 3>> points;
};

struct Diagnostics3D {
    bool valid = false;
    float foot_dz_l_cm = 0.0f;
    float foot_dz_r_cm = 0.0f;
    float foot_y_cm = 0.0f;
    float hand_dz_l_cm = 0.0f;
    float hand_dz_r_cm = 0.0f;
    float hip_fl_deg = 0.0f;
    float elb_fl_deg = 0.0f;
    float protr_deg = 0.0f;
    float twist_med_deg = 0.0f;
    float twist_max_deg = 0.0f;
    float falesny_pohyb_pct = 0.0f;
};

struct PreviewClip {
    std::string fit_id;
    std::string source_name;
    std::string solver;
    float fps = 30.0f;
    float mean_iou_pct = 0.0f;
    float mean_kp_err_px = 0.0f;
    float collision_mm = 0.0f;
    float footprint_err_mm = 0.0f;
    Diagnostics3D diag3d;
    float center_x = 0.0f;
    float center_z = 0.0f;
    std::vector<std::string> joint_names;
    std::vector<std::pair<int, int>> edges;
    std::vector<PreviewFrame> frames;
    std::vector<ExtractedGesture> gestures;
    std::vector<FootprintMark> footprints;
    std::vector<JointSpline3D> joint_splines;
    int head_joint_index = -1;
    int left_foot_index = -1;
    int right_foot_index = -1;
    int left_elbow_index = -1;
    int right_elbow_index = -1;
    int left_wrist_index = -1;
    int right_wrist_index = -1;

    bool empty() const { return frames.empty(); }
    int frameCount() const { return static_cast<int>(frames.size()); }

    bool parseFromJson(const std::string& json_text);
    bool loadFromFile(const std::string& path);
};

struct PlaybackState {
    bool playing = true;
    bool loop = true;
    float time_s = 0.0f;
    int frame_index = 0;
    int range_start = 0;
    int range_end = -1;  // -1 means full clip

    // Infinite treadmill offset (meters) driven by root_vel_xz * walk_speed
    float treadmill_x = 0.0f;
    float treadmill_z = 0.0f;

    // Smooth 0.45 s smoothstep motion blending across clip transitions
    bool blending = false;
    float blend_time_s = 0.0f;
    float blend_duration_s = 0.45f;
    PreviewFrame blend_from_frame;

    void resetForClip(const PreviewClip& clip);
    void startTransitionFrom(const PreviewFrame& prev_frame, const PreviewClip& new_clip, float duration_s = 0.45f);
    void playRange(int start_frame, int end_frame, const PreviewClip& clip);
    void setFrame(int idx, const PreviewClip& clip);
    void tick(float dt_s, const PreviewClip& clip, float walk_speed = 1.0f);
    PreviewFrame sampleFrame(const PreviewClip& clip) const;
};

struct ExtractedGestureList {
    std::vector<ExtractedGesture> items;

    bool parseFromJson(const std::string& json_text);
    bool loadFromFile(const std::string& path);
};

struct HeadFitSummary {
    bool loaded = false;
    std::string subject;
    double holdout_lm_px = 0.0;
    double sdf_px = 0.0;
    int flips = 0;
    double bake_coverage = 0.0;
    int n_views = 0;
    std::vector<std::array<float, 3>> preview_points;

    bool parseFromJson(const std::string& json_text);
    bool loadFromFile(const std::string& path);
};

}  // namespace avatar_one::ui
