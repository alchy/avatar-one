// @component avatar-one-ui-core
// @purpose   NDJSON parser for ithaca-job-events/1 (workflow progress) and ithaca-avatar-intent/1 (avatar-brain).
// @depends   io, core
#pragma once

#include <map>
#include <string>
#include <vector>

namespace avatar_one::ui {

struct JobEvent {
    std::string schema;
    double ts = 0.0;
    std::string stage;
    std::string status;  // "running" | "done" | "error" | "ok"
    double progress = 0.0;
    std::string detail;
    std::map<std::string, double> metrics;
};

struct AvatarIntentSummary {
    std::string format;
    std::string turn_id;
    double ts_s = 0.0;
    std::string phase;
    std::string spoken_text;
    std::string gesture_hint;
    std::string gaze_hint;
    double confidence = 0.0;
};

struct StageProgress {
    std::string stage;
    std::string status = "idle";
    double progress = 0.0;
    std::string detail;
    std::map<std::string, double> metrics;
};

struct TrainingProgress {
    std::string active_stage;
    std::string active_detail;
    double progress = 0.0;
    int step = 0;
    int steps = 0;
    int total_steps = 0;
    int runs = 0;
    int n_clips = 0;
    std::vector<float> loss_history;
};

// Parse one NDJSON line emitted by avatar_one.sdk.workflow.emit_event().
bool parseJobEventLine(const std::string& line, JobEvent& out);

// Parse one NDJSON line emitted by avatar-brain (AvatarIntent/1).
bool parseAvatarIntentLine(const std::string& line, AvatarIntentSummary& out);

// Aggregated live workflow state rendered by the thin C++ GUI.
class WorkflowState {
public:
    WorkflowState();

    void applyEvent(const JobEvent& ev);
    void applyIntent(const AvatarIntentSummary& intent);
    void appendLog(const std::string& line);
    void reset();

    const std::vector<StageProgress>& stages() const { return stages_; }
    const std::vector<std::string>& logLines() const { return log_lines_; }
    const AvatarIntentSummary& lastIntent() const { return last_intent_; }
    bool hasIntent() const { return has_intent_; }
    const TrainingProgress& training() const { return training_; }

private:
    std::vector<StageProgress> stages_;
    std::vector<std::string> log_lines_;
    AvatarIntentSummary last_intent_;
    bool has_intent_ = false;
    TrainingProgress training_;
};

}  // namespace avatar_one::ui
