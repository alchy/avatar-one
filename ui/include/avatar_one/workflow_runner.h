// @component avatar-one-ui-core
// @purpose   Non-blocking runner for `python -m avatar_one.sdk.workflow` streaming ithaca-job-events/1 NDJSON.
// @depends   process, core
#pragma once

#include "avatar_one/job_event.h"

#include <ithaca/process/process.h>

#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace avatar_one::ui {

struct WorkflowConfig {
    std::string python_exe;  // empty -> AVATAR_ONE_PYTHON -> <repo>/.venv/bin/python -> python3
    std::string repo_root;
};

struct WorkflowRunResult {
    int exit_code = -1;
    std::vector<std::string> stdout_lines;
    std::vector<std::string> stderr_lines;
};

// Build a ProcessSpec invoking `python -m avatar_one.sdk.workflow <args...>` with PYTHONPATH set.
ithaca::process::ProcessSpec buildWorkflowSpec(
    const WorkflowConfig& config,
    const std::vector<std::string>& workflow_args);

// Thread-safe non-blocking workflow subprocess runner for the thin C++ GUI.
class WorkflowRunner {
public:
    explicit WorkflowRunner(WorkflowConfig config);
    ~WorkflowRunner();

    WorkflowRunner(const WorkflowRunner&) = delete;
    WorkflowRunner& operator=(const WorkflowRunner&) = delete;

    // Synchronous helper (worker/tests only, never call from GUI thread).
    WorkflowRunResult runSync(const std::vector<std::string>& workflow_args, WorkflowState* state_out = nullptr) const;

    // Asynchronous launch for GUI: spawns a worker thread that streams NDJSON events into state().
    bool startAsync(const std::vector<std::string>& workflow_args);
    void cancel();
    bool running() const { return running_.load(); }
    int lastExitCode() const { return last_exit_code_.load(); }

    // Thread-safe snapshot of live workflow progress and logs for GUI rendering.
    WorkflowState snapshotState() const;

private:
    WorkflowConfig config_;
    mutable std::mutex mu_;
    WorkflowState state_;
    std::atomic<bool> running_{false};
    std::atomic<bool> cancel_{false};
    std::atomic<int> last_exit_code_{0};
    std::thread worker_;
};

}  // namespace avatar_one::ui
