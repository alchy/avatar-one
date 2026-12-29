// @component avatar-one-ui-core
// @purpose   JSONL parsing for ithaca-job-events/1 and ithaca-avatar-intent/1 + live WorkflowState tracker.
// @depends   io, core
#include "avatar_one/job_event.h"
#include "avatar_one/contracts.h"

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

std::string readString(const nlohmann::json& j, const char* key) {
    if (auto it = j.find(key); it != j.end() && it->is_string()) {
        return it->get<std::string>();
    }
    return {};
}

double readDouble(const nlohmann::json& j, const char* key, double fallback = 0.0) {
    if (auto it = j.find(key); it != j.end() && it->is_number()) {
        return it->get<double>();
    }
    return fallback;
}

}  // namespace

bool parseJobEventLine(const std::string& line, JobEvent& out) {
    const std::string clean = trimLine(line);
    if (clean.empty() || clean.front() != '{') return false;
    try {
        const auto j = nlohmann::json::parse(clean);
        if (!j.is_object()) return false;
        const std::string schema = j.value("schema", std::string{});
        if (schema != contracts::kJobEventsFormat) return false;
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
        if (fmt != contracts::kAvatarIntentFormat) return false;
        out = AvatarIntentSummary{};
        out.format = fmt;
        if (j.contains("turn_id")) {
            if (j["turn_id"].is_string()) {
                out.turn_id = j["turn_id"].get<std::string>();
            } else if (j["turn_id"].is_number_integer()) {
                out.turn_id = std::to_string(j["turn_id"].get<long long>());
            }
        }
        out.ts_s = readDouble(j, "ts_s", 0.0);
        out.phase = readString(j, "phase");
        out.spoken_text = readString(j, "spoken_text");
        out.gesture_hint = readString(j, "gesture_hint");
        out.gaze_hint = readString(j, "gaze_hint");
        out.confidence = readDouble(j, "confidence", 0.0);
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
    training_ = TrainingProgress{};
}

void WorkflowState::applyEvent(const JobEvent& ev) {
    // Update live training & active job progress + loss curve history
    training_.active_stage = ev.stage;
    if (!ev.detail.empty()) training_.active_detail = ev.detail;
    training_.progress = ev.progress;
    if (ev.stage == "nn.init" || ev.stage == "motion_gen.train") {
        if (ev.status == "running") {
            training_.loss_history.clear();
            training_.step = 0;
        }
    }
    if (auto it = ev.metrics.find("step"); it != ev.metrics.end()) training_.step = static_cast<int>(it->second);
    if (auto it = ev.metrics.find("steps"); it != ev.metrics.end()) training_.steps = static_cast<int>(it->second);
    if (auto it = ev.metrics.find("total_steps"); it != ev.metrics.end()) training_.total_steps = static_cast<int>(it->second);
    if (auto it = ev.metrics.find("runs"); it != ev.metrics.end()) training_.runs = static_cast<int>(it->second);
    if (auto it = ev.metrics.find("n_clips"); it != ev.metrics.end()) training_.n_clips = static_cast<int>(it->second);
    if (auto it = ev.metrics.find("loss"); it != ev.metrics.end()) {
        training_.loss_history.push_back(static_cast<float>(it->second));
    } else {
        if (auto it0 = ev.metrics.find("loss_start"); it0 != ev.metrics.end() && training_.loss_history.empty()) {
            training_.loss_history.push_back(static_cast<float>(it0->second));
        }
        if (auto it1 = ev.metrics.find("loss_end"); it1 != ev.metrics.end()) {
            training_.loss_history.push_back(static_cast<float>(it1->second));
        } else if (auto it2 = ev.metrics.find("loss_last"); it2 != ev.metrics.end()) {
            training_.loss_history.push_back(static_cast<float>(it2->second));
        }
    }
    if (training_.loss_history.size() > 80) {
        training_.loss_history.erase(training_.loss_history.begin());
    }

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
    // Skip raw bulk JSON catalog dumps from the compact UI log tail
    if (clean.find(contracts::kClipsFormat) != std::string::npos ||
        clean.find(contracts::kActionsFormat) != std::string::npos) {
        return;
    }
    log_lines_.push_back(clean.size() > 96 ? clean.substr(0, 93) + "..." : clean);
    if (log_lines_.size() > 120) {
        log_lines_.erase(log_lines_.begin(), log_lines_.begin() + static_cast<ptrdiff_t>(log_lines_.size() - 120));
    }
}

}  // namespace avatar_one::ui
