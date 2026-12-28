// @component avatar-one-ui-core
// @purpose   Zero-dependency NDJSON file-tail Control API (ctl.ndjson -> ctl_state.json) for live editor automation.
// @depends   io, core
#pragma once

#include <iosfwd>
#include <string>
#include <vector>

namespace avatar_one::ui {

enum class ViewMode {
    Wireframe = 0,
    Textured = 1,
    Contour = 2,
    JustMeshes = 3,
    // Backward-compatible aliases for legacy Control API / tests
    Ragdoll = Wireframe,
    VideoCompare = Contour,
    Outline = JustMeshes,
};

const char* viewModeToString(ViewMode mode);
bool parseViewMode(const std::string& name, ViewMode& out);

struct EditorCommand {
    std::string cmd;        // tab | select_clip | view_mode | set | gesture | action | screenshot | quit
    int tab_index = -1;
    std::string id;         // clip id or action id
    std::string name;       // gesture name
    std::string mode;       // ragdoll | outline | textured | video_compare
    std::string path;       // screenshot path

    // Optional fields for cmd == "set"
    bool has_treadmill = false;
    bool treadmill = true;
    bool has_play = false;
    bool play = true;
    bool has_walk_speed = false;
    float walk_speed = 1.0f;
    bool has_arm_l_lift = false;
    float arm_l_lift = 0.0f;
    bool has_arm_r_lift = false;
    float arm_r_lift = 0.0f;
    bool has_arm_spread = false;
    float arm_spread = 0.0f;
    bool has_smile = false;
    float smile = 0.15f;
    bool has_jaw_open = false;
    float jaw_open = 0.0f;
    bool has_cam_yaw = false;
    float cam_yaw = 12.0f;
    bool has_cam_pitch = false;
    float cam_pitch = -6.0f;
};

struct EditorCtlStateSnapshot {
    int tab_index = 0;
    std::string selected_clip_id;
    ViewMode view_mode = ViewMode::VideoCompare;
    bool treadmill = true;
    bool playing = true;
    int frame_index = 0;
    int frame_count = 0;
    bool job_running = false;
    std::string active_gesture = "none";
    float walk_speed = 1.0f;
    float arm_l_lift = 0.0f;
    float arm_r_lift = 0.0f;
    float smile = 0.15f;
    float cam_yaw = 12.0f;
    int commands_processed = 0;
};

class EditorCtl {
public:
    EditorCtl(std::string ctl_ndjson_path, std::string state_json_path, bool seek_to_end = false);

    // Tail new NDJSON lines since last read. Resets offset if file was truncated/recreated.
    std::vector<EditorCommand> pollCommands();

    // Parse a single NDJSON command line.
    static bool parseCommandLine(const std::string& line, EditorCommand& out);

    // Write current editor state snapshot to state_json_path_.
    bool writeState(const EditorCtlStateSnapshot& snap) const;

    const std::string& ctlPath() const { return ctl_path_; }
    const std::string& statePath() const { return state_path_; }

private:
    std::string ctl_path_;
    std::string state_path_;
    std::streamoff read_offset_ = 0;
};

}  // namespace avatar_one::ui
