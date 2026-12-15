// @component avatar-one-ui-core
// @purpose   Subprocess launcher for avatar_one.sdk.workflow with NDJSON ithaca-job-events/1 streaming.
// @depends   process, core
#include "avatar_one/workflow_runner.h"

#include <cstdlib>
#include <filesystem>
#include <utility>

namespace avatar_one::ui {

namespace {

std::string defaultRepoRoot() {
#ifdef AVATAR_ONE_REPO_ROOT
    return std::string(AVATAR_ONE_REPO_ROOT);
#else
    return ".";
#endif
}

class StateLineSink final : public ithaca::process::ILineSink {
public:
    StateLineSink(std::mutex* mu, WorkflowState* state, WorkflowRunResult* res)
        : mu_(mu), state_(state), res_(res) {}

    void onStdoutLine(std::string_view line) override {
        const std::string s(line);
        if (res_ != nullptr) res_->stdout_lines.push_back(s);
        if (state_ == nullptr) return;
        JobEvent ev;
        AvatarIntentSummary intent;
        if (parseJobEventLine(s, ev)) {
            if (mu_) {
                std::lock_guard<std::mutex> lk(*mu_);
                state_->applyEvent(ev);
            } else {
                state_->applyEvent(ev);
            }
            return;
        }
        if (parseAvatarIntentLine(s, intent)) {
            if (mu_) {
                std::lock_guard<std::mutex> lk(*mu_);
                state_->applyIntent(intent);
            } else {
                state_->applyIntent(intent);
            }
            return;
        }
        if (mu_) {
            std::lock_guard<std::mutex> lk(*mu_);
            state_->appendLog(s);
        } else {
            state_->appendLog(s);
        }
    }

    void onStderrLine(std::string_view line) override {
        const std::string s(line);
        if (res_ != nullptr) res_->stderr_lines.push_back(s);
        if (state_ == nullptr) return;
        if (mu_) {
            std::lock_guard<std::mutex> lk(*mu_);
            state_->appendLog("[stderr] " + s);
        } else {
            state_->appendLog("[stderr] " + s);
        }
    }

private:
    std::mutex* mu_;
    WorkflowState* state_;
    WorkflowRunResult* res_;
};

}  // namespace

ithaca::process::ProcessSpec buildWorkflowSpec(
    const WorkflowConfig& config,
    const std::vector<std::string>& workflow_args) {
    const std::string repo = config.repo_root.empty() ? defaultRepoRoot() : config.repo_root;
    const std::filesystem::path py_src = std::filesystem::path(repo) / "python" / "src";

    std::string py_exe = config.python_exe;
    if (py_exe.empty()) {
        if (const char* env_py = std::getenv("AVATAR_ONE_PYTHON"); env_py != nullptr && env_py[0] != '\0') {
            py_exe = env_py;
        } else if (const auto venv_py = std::filesystem::path(repo) / ".venv" / "bin" / "python";
                   std::filesystem::exists(venv_py)) {
            py_exe = venv_py.string();
        } else {
            py_exe = "python3";
        }
    }

    ithaca::process::ProcessSpec spec;
    spec.args.push_back(py_exe);
    spec.args.push_back("-m");
    spec.args.push_back("avatar_one.sdk.workflow");
    for (const auto& a : workflow_args) spec.args.push_back(a);
    spec.working_dir = repo;

    std::string py_path = py_src.string();
    if (const char* cur = std::getenv("PYTHONPATH"); cur != nullptr && cur[0] != '\0') {
        py_path += ":" + std::string(cur);
    }
    spec.env.emplace_back("PYTHONPATH", py_path);
    spec.env.emplace_back("PYTHONUNBUFFERED", "1");
    spec.merge_stderr = false;
    return spec;
}

WorkflowRunner::WorkflowRunner(WorkflowConfig config) : config_(std::move(config)) {
    if (config_.repo_root.empty()) config_.repo_root = defaultRepoRoot();
}

WorkflowRunner::~WorkflowRunner() {
    cancel();
    if (worker_.joinable()) worker_.join();
}

WorkflowRunResult WorkflowRunner::runSync(
    const std::vector<std::string>& workflow_args,
    WorkflowState* state_out) const {
    WorkflowRunResult out;
    ithaca::process::Process proc;
    const auto spec = buildWorkflowSpec(config_, workflow_args);
    const auto st = proc.start(spec);
    if (!st.ok()) {
        out.exit_code = -1;
        out.stderr_lines.push_back(st.message);
        return out;
    }
    StateLineSink sink(nullptr, state_out, &out);
    const auto res = proc.wait(sink, nullptr);
    if (!res.ok()) {
        out.exit_code = -1;
        out.stderr_lines.push_back(res.error().message);
        return out;
    }
    out.exit_code = res.value().code;
    return out;
}

bool WorkflowRunner::startAsync(const std::vector<std::string>& workflow_args) {
    if (running_.load()) return false;
    if (worker_.joinable()) worker_.join();

    cancel_.store(false);
    running_.store(true);
    {
        std::lock_guard<std::mutex> lk(mu_);
        state_.reset();
    }

    worker_ = std::thread([this, args = workflow_args]() {
        ithaca::process::Process proc;
        const auto spec = buildWorkflowSpec(config_, args);
        const auto st = proc.start(spec);
        if (!st.ok()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                state_.appendLog("[error] " + st.message);
            }
            last_exit_code_.store(-1);
            running_.store(false);
            return;
        }
        StateLineSink sink(&mu_, &state_, nullptr);
        const auto res = proc.wait(sink, &cancel_);
        last_exit_code_.store(res.ok() ? res.value().code : -1);
        running_.store(false);
    });
    return true;
}

void WorkflowRunner::cancel() {
    cancel_.store(true);
}

WorkflowState WorkflowRunner::snapshotState() const {
    std::lock_guard<std::mutex> lk(mu_);
    return state_;
}

}  // namespace avatar_one::ui
