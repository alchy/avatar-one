// @component avatar-one-ui-core
// @purpose   JSONL parsing for ithaca-job-events/1 and ithaca-avatar-intent/1 + live WorkflowState tracker.
// @depends   io, core
#include "avatar_one/job_event.h"

#include <nlohmann/json.hpp>

#include <algorithm>

namespace avatar_one::ui {

namespace {

std::string trimLine(const std::string& s) {
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const size_t last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

}  // namespace

bool parseJobEventLine(const std::string& line, JobEvent& out) {
    const std::string clean = trimLine(line);
    if (clean.empty() || clean.front() != '{') return false;
    try {
        const auto j = nlohmann::json::parse(clean);
        if (!j.is_object()) return false;
        const std::string schema = j.value("schema", std::string{});
        if (schema != "ithaca-job-events/1") return false;
        out = JobEvent{};
        out.schema = schema;
        out.ts = j.value("ts", 0.0);
        out.stage = j.value("stage", std::string{});
        out.status = j.value("status", std::string{});
        out.progress = std::clamp(j.value("progress", 0.0), 0.0, 1.0);
        out.detail = j.value("detail", std::string{});
        if (j.contains("metrics") && j["metrics"].is_object()) {
            for (auto it = j["metrics"].begin(); it != j["metrics"].end(); ++it) {
                if (it.value().is_number()) {
                    out.metrics[it.key()] = it.value().get<double>();
                }
            }
        }
        return !out.stage.empty();
    } catch (...) {
        return false;
    }
}

bool parseAvatarIntentLine(const std::string& line, AvatarIntentSummary& out) {
    const std::string clean = trimLine(line);
    if (clean.empty() || clean.front() != '{') return false;
    try {
        const auto j = nlohmann::json::parse(clean);
        if (!j.is_object()) return false;
        const std::string fmt = j.value("format", std::string{});
        if (fmt != "ithaca-avatar-intent/1") return false;
        out = AvatarIntentSummary{};
        out.format = fmt;
        if (j.contains("turn_id")) {
            if (j["turn_id"].is_string()) {
                out.turn_id = j["turn_id"].get<std::string>();
            } else if (j["turn_id"].is_number_integer()) {
                out.turn_id = std::to_string(j["turn_id"].get<long long>());
            }
        }
        out.ts_s = j.value("ts_s", 0.0);
        out.phase = j.value("phase", std::string{});
        out.spoken_text = j.value("spoken_text", std::string{});
        out.gesture_hint = j.value("gesture_hint", std::string{});
        out.gaze_hint = j.value("gaze_hint", std::string{});
        out.confidence = j.value("confidence", 0.0);
        return true;
    } catch (...) {
        return false;
    }
}

WorkflowState::WorkflowState() {
    reset();
}

void WorkflowState::reset() {
    stages_ = {
        StageProgress{"nn.infer", "idle", 0.0, "FitNet 0-jump warm-start", {}},
        StageProgress{"fit.motion", "idle", 0.0, "Spacetime/1 body & head_pose(t)", {}},
        StageProgress{"fit.head", "idle", 0.0, "Multi-view LM+SDF C2 head shape", {}},
        StageProgress{"fit.texture", "idle", 0.0, "Direct 4K UV video texture bake", {}},
    };
    log_lines_.clear();
    has_intent_ = false;
}

void WorkflowState::applyEvent(const JobEvent& ev) {
    for (auto& st : stages_) {
        if (st.stage == ev.stage) {
            st.status = ev.status;
            st.progress = ev.progress;
            if (!ev.detail.empty()) st.detail = ev.detail;
            for (const auto& kv : ev.metrics) st.metrics[kv.first] = kv.second;
            return;
        }
    }
    StageProgress added;
    added.stage = ev.stage;
    added.status = ev.status;
    added.progress = ev.progress;
    added.detail = ev.detail;
    added.metrics = ev.metrics;
    stages_.push_back(std::move(added));
}

void WorkflowState::applyIntent(const AvatarIntentSummary& intent) {
    last_intent_ = intent;
    has_intent_ = true;
}

void WorkflowState::appendLog(const std::string& line) {
    const std::string clean = trimLine(line);
    if (clean.empty()) return;
    log_lines_.push_back(clean);
    if (log_lines_.size() > 120) {
        log_lines_.erase(log_lines_.begin(), log_lines_.begin() + static_cast<ptrdiff_t>(log_lines_.size() - 120));
    }
}

}  // namespace avatar_one::ui
