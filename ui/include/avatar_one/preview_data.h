// @component avatar-one-ui-core
// @purpose   Real clip catalog, 3D motion preview frames (25 joints + face), extracted gestures, and head fit summary.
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
    std::string arrays_path;
    std::string video_path;
    std::string meta_dir;
    int frames = 0;
    float fps = 30.0f;
};

struct ClipCatalog {
    std::vector<ClipEntry> clips;
    int selected_index = -1;

    bool parseScanClipsJson(const std::string& json_text);
    bool loadFromFile(const std::string& path);
    const ClipEntry* selected() const;
    void selectNext();
    void selectPrev();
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
    float t_s = 0.0f;
    std::vector<std::array<float, 3>> joints;  // meters, +Y up, +Z forward
    std::vector<Capsule3D> capsules;           // volumetric 3D body capsules
    std::string overlay_image;                 // path to real video frame with 3D outline overlay
    std::vector<std::array<float, 2>> outline_2d;  // normalized [0..1] 2D silhouette points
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

struct PreviewClip {
    std::string source_name;
    float fps = 30.0f;
    std::vector<std::string> joint_names;
    std::vector<std::pair<int, int>> edges;
    std::vector<PreviewFrame> frames;
    std::vector<ExtractedGesture> gestures;
    int head_joint_index = -1;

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

    void resetForClip(const PreviewClip& clip);
    void playRange(int start_frame, int end_frame, const PreviewClip& clip);
    void setFrame(int idx, const PreviewClip& clip);
    void tick(float dt_s, const PreviewClip& clip);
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
