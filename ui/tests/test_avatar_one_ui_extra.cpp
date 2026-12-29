// @component avatar-one-ui-tests
// @purpose   Additional CTest/doctest cases for EditorCtl partial-line buffering, HeadBankRegistry, and pipeline_hash env parity.
// @depends   avatar-one-ui-core
#include <doctest.h>

#include "avatar_one/contracts.h"
#include "avatar_one/editor_ctl.h"
#include "avatar_one/head_bank_registry.h"
#include "avatar_one/pipeline_hash.h"
#include "avatar_one/preview_data.h"
#include "avatar_one/workflow_runner.h"

#include <ithaca/process/process.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace avatar_one::ui;

namespace {

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value) : name_(name) {
        if (const char* prev = std::getenv(name)) {
            had_prev_ = true;
            prev_ = prev;
        }
        set(value);
    }

    ~ScopedEnvVar() {
        if (had_prev_) {
            set(prev_.c_str());
        } else {
            unset();
        }
    }

    void set(const char* value) {
        if (value == nullptr) {
            unset();
        } else {
#ifdef _WIN32
            _putenv_s(name_.c_str(), value);
#else
            ::setenv(name_.c_str(), value, 1);
#endif
        }
    }

    void unset() {
#ifdef _WIN32
        _putenv_s(name_.c_str(), "");
#else
        ::unsetenv(name_.c_str());
#endif
    }

private:
    std::string name_;
    std::string prev_;
    bool had_prev_ = false;
};

void writeTextFile(const std::filesystem::path& p, const std::string& content) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.good());
    ofs << content;
}

std::string runPythonPipelineHash(const std::string& repo_root, const std::string& target_root) {
    WorkflowConfig cfg;
    cfg.repo_root = repo_root;
    auto spec = buildWorkflowSpec(cfg, {});
    const std::string py_exe = spec.args.front();
    spec.args = {
        py_exe,
        "-c",
        "import sys; from avatar_one.sdk.runtime.preview_stages.assets_hash import compute_pipeline_fingerprint; "
        "print(compute_pipeline_fingerprint(sys.argv[1]))",
        target_root,
    };
    ithaca::process::Process proc;
    REQUIRE(proc.start(spec).ok());
    struct CaptureSink final : ithaca::process::ILineSink {
        std::string first_line;
        void onStdoutLine(std::string_view line) override {
            if (first_line.empty() && !line.empty()) first_line = std::string(line);
        }
        void onStderrLine(std::string_view) override {}
    } sink;
    const auto res = proc.wait(sink, nullptr);
    REQUIRE(res.ok());
    REQUIRE(res.value().code == 0);
    return sink.first_line;
}

}  // namespace

TEST_CASE("EditorCtl buffers partial trailing NDJSON lines until newline arrives") {
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto ctl_path = tmp_dir / "avatar_one_test_ctl_partial.ndjson";
    const auto st_path = tmp_dir / "avatar_one_test_ctl_partial_state.json";
    std::error_code ec;
    std::filesystem::remove(ctl_path, ec);
    std::filesystem::remove(st_path, ec);

    EditorCtl ctl(ctl_path.string(), st_path.string());

    // 1) Write one complete newline-terminated command + an incomplete trailing line without '\n'
    {
        std::ofstream ofs(ctl_path, std::ios::binary | std::ios::app);
        ofs << R"({"cmd":"tab","index":2})" << "\n";
        ofs << R"({"cmd":"gesture","na)";
        ofs.flush();
    }
    const auto cmds1 = ctl.pollCommands();
    REQUIRE(cmds1.size() == 1);
    CHECK(cmds1[0].cmd == "tab");
    CHECK(cmds1[0].tab_index == 2);

    // 2) Polling again before '\n' is flushed must still hold the partial line
    CHECK(ctl.pollCommands().empty());

    // 3) Append more bytes, still without '\n' -> still held
    {
        std::ofstream ofs(ctl_path, std::ios::binary | std::ios::app);
        ofs << R"(me":"shrug"})";
        ofs.flush();
    }
    CHECK(ctl.pollCommands().empty());

    // 4) Flush '\n' + another partial line -> first partial command parses cleanly, second is held
    {
        std::ofstream ofs(ctl_path, std::ios::binary | std::ios::app);
        ofs << "\n" << R"({"cmd":"view_mode",)";
        ofs.flush();
    }
    const auto cmds2 = ctl.pollCommands();
    REQUIRE(cmds2.size() == 1);
    CHECK(cmds2[0].cmd == "gesture");
    CHECK(cmds2[0].name == "shrug");

    // 5) Complete the final partial line
    {
        std::ofstream ofs(ctl_path, std::ios::binary | std::ios::app);
        ofs << R"("mode":"just_meshes"})" << "\n";
        ofs.flush();
    }
    const auto cmds3 = ctl.pollCommands();
    REQUIRE(cmds3.size() == 1);
    CHECK(cmds3[0].cmd == "view_mode");
    CHECK(cmds3[0].mode == "just_meshes");

    std::filesystem::remove(ctl_path, ec);
    std::filesystem::remove(st_path, ec);
}

TEST_CASE("HeadBankRegistry::discover honors AVATAR_ONE_HEAD_BANKS_DIR, AVATAR_BANKS_DIR, status=final, and fitted_heads") {
    const auto base = std::filesystem::temp_directory_path() / "avatar_one_head_bank_registry_test";
    std::error_code ec;
    std::filesystem::remove_all(base, ec);

    const auto fake_repo = base / "repo";
    const auto primary_banks = base / "banks_primary";
    const auto fallback_banks = base / "banks_fallback";

    auto makeBank = [](const std::filesystem::path& dir, const std::string& name, const std::string& status, bool with_tex) {
        writeTextFile(
            dir / "project.json",
            R"({"format":"ithaca-avatar-project","version":2,"name":")" + name + R"(","status":")" + status + R"("})");
        writeTextFile(dir / "head_fit" / "head_shape.artifact.json", R"({"ok":true})");
        if (with_tex) {
            writeTextFile(dir / "texture" / "texture.artifact.json", R"({"ok":true})");
        }
    };

    // Repo default_head + fitted preset for 011-alpha
    makeBank(fake_repo / "assets" / "default_head", "Default Head", "final", false);
    writeTextFile(fake_repo / "assets" / "default_head" / "eye" / "eye_assembly.artifact.json", "{}");
    writeTextFile(
        fake_repo / "data" / "derived" / "fitted_heads" / "011-alpha" / "fitted_head.json",
        std::string(R"({"format":")") + avatar_one::contracts::kFittedHeadFormat + R"(","id":"011-alpha"})");

    // Primary bank root: 1 valid final bank, 1 draft bank (ignored), 1 underscore dir (ignored)
    makeBank(primary_banks / "011-alpha", "Alpha Head", "final", true);
    makeBank(primary_banks / "012-draft", "Draft Head", "draft", true);
    makeBank(primary_banks / "_scratch", "Scratch Head", "final", true);

    // Fallback bank root: 1 valid final bank
    makeBank(fallback_banks / "099-beta", "Beta Head", "final", true);

    ScopedEnvVar env_primary("AVATAR_ONE_HEAD_BANKS_DIR", primary_banks.string().c_str());
    ScopedEnvVar env_fallback("AVATAR_BANKS_DIR", fallback_banks.string().c_str());

    // 1) AVATAR_ONE_HEAD_BANKS_DIR wins over AVATAR_BANKS_DIR; prefer_fitted_dir=false keeps original bank_dir
    const auto discovered_raw = HeadBankRegistry::discover(fake_repo.string(), /*prefer_fitted_dir=*/false);
    REQUIRE(discovered_raw.size() == 2);
    CHECK(discovered_raw[0].id == "default_head");
    CHECK(discovered_raw[0].is_default);
    CHECK(discovered_raw[0].has_eye);
    CHECK(discovered_raw[1].id == "011-alpha");
    CHECK(discovered_raw[1].is_fitted);
    CHECK(discovered_raw[1].bank_dir != discovered_raw[1].fitted_dir);

    // 2) prefer_fitted_dir=true redirects bank_dir to fitted_dir
    const auto discovered_fitted = HeadBankRegistry::discover(fake_repo.string(), /*prefer_fitted_dir=*/true);
    REQUIRE(discovered_fitted.size() == 2);
    CHECK(discovered_fitted[1].id == "011-alpha");
    CHECK(discovered_fitted[1].bank_dir == discovered_fitted[1].fitted_dir);

    // 3) Unsetting AVATAR_ONE_HEAD_BANKS_DIR falls back to AVATAR_BANKS_DIR
    env_primary.unset();
    const auto discovered_fb = HeadBankRegistry::discover(fake_repo.string(), /*prefer_fitted_dir=*/false);
    REQUIRE(discovered_fb.size() == 2);
    CHECK(discovered_fb[0].id == "default_head");
    CHECK(discovered_fb[1].id == "099-beta");

    std::filesystem::remove_all(base, ec);
}

TEST_CASE("pipeline_hash: AVATAR_ONE_NONUNIFORM_SHAPE and AVATAR_ONE_FITNET_CKPT sensitivity & Python parity") {
    std::string repo_root = ".";
#ifdef AVATAR_ONE_REPO_ROOT
    repo_root = AVATAR_ONE_REPO_ROOT;
#endif
    const auto tmp_repo = std::filesystem::temp_directory_path() / "avatar_one_pipeline_hash_env_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_repo, ec);
    writeTextFile(tmp_repo / "python/src/avatar_one/sdk/nn/infer.py", "# infer\n");
    writeTextFile(tmp_repo / "python/src/avatar_one/sdk/nn/model.py", "# model\n");
    writeTextFile(tmp_repo / "data/derived/editor/fitnet_teacher.pt", "default_ckpt_bytes");
    const auto alt_ckpt = tmp_repo / "custom_fitnet.pt";
    writeTextFile(alt_ckpt, "custom_override_ckpt_bytes");

    ScopedEnvVar env_nu("AVATAR_ONE_NONUNIFORM_SHAPE", nullptr);
    ScopedEnvVar env_ck("AVATAR_ONE_FITNET_CKPT", nullptr);

    const std::string h_base_cpp = computePipelineFingerprint(tmp_repo.string());
    const std::string h_base_py = runPythonPipelineHash(repo_root, tmp_repo.string());
    CHECK(h_base_cpp == h_base_py);

    // Falsy values keep the exact same fingerprint
    env_nu.set("0");
    CHECK(computePipelineFingerprint(tmp_repo.string()) == h_base_cpp);
    CHECK(runPythonPipelineHash(repo_root, tmp_repo.string()) == h_base_cpp);

    // Truthy values change the fingerprint identically in C++ and Python
    for (const char* truthy : {"1", "true", "YES", "on"}) {
        env_nu.set(truthy);
        const std::string h_on_cpp = computePipelineFingerprint(tmp_repo.string());
        const std::string h_on_py = runPythonPipelineHash(repo_root, tmp_repo.string());
        CHECK(h_on_cpp != h_base_cpp);
        CHECK(h_on_cpp == h_on_py);
    }
    env_nu.unset();

    // AVATAR_ONE_FITNET_CKPT override pointing to an existing file changes fingerprint identically
    env_ck.set(alt_ckpt.string().c_str());
    const std::string h_ckpt_cpp = computePipelineFingerprint(tmp_repo.string());
    const std::string h_ckpt_py = runPythonPipelineHash(repo_root, tmp_repo.string());
    CHECK(h_ckpt_cpp != h_base_cpp);
    CHECK(h_ckpt_cpp == h_ckpt_py);

    // Non-existent AVATAR_ONE_FITNET_CKPT falls back identically to data/derived/editor/fitnet_teacher.pt
    env_ck.set((tmp_repo / "missing_does_not_exist.pt").string().c_str());
    CHECK(computePipelineFingerprint(tmp_repo.string()) == h_base_cpp);
    CHECK(runPythonPipelineHash(repo_root, tmp_repo.string()) == h_base_cpp);

    std::filesystem::remove_all(tmp_repo, ec);
}

TEST_CASE("contracts.h schema constants and ExtractedGestureList format check") {
    CHECK(std::string(avatar_one::contracts::kJobEventsFormat) == "ithaca-job-events/1");
    CHECK(std::string(avatar_one::contracts::kMotionClipFormat) == "ithaca-motion-clip/1");
    CHECK(std::string(avatar_one::contracts::kHeadBankFormat) == "ithaca-head-bank/1");
    CHECK(std::string(avatar_one::contracts::kAvatarPerceptionFormat) == "ithaca-avatar-perception/1");
    CHECK(std::string(avatar_one::contracts::kBodyShapeFormat) == "ithaca-body-shape/1");
    CHECK(std::string(avatar_one::contracts::kMotionGenFormat) == "ithaca-motion-gen/1");
    CHECK(std::string(avatar_one::contracts::kGestureLibFormat) == "ithaca-gesture-lib/1");
    CHECK(std::string(avatar_one::contracts::kFitsIndexFormat) == "ithaca-fits-index/1");
    CHECK(std::string(avatar_one::contracts::kMotionMetricsFormat) == "ithaca-motion-metrics/1");
    CHECK(std::string(avatar_one::contracts::kAvatarsFormat) == "ithaca-avatars/1");
    CHECK(std::string(avatar_one::contracts::kProportionsFormat) == "ithaca-proportions/1");
    CHECK(std::string(avatar_one::contracts::kFittedHeadFormat) == "avatar-one-fitted-head/1");

    ExtractedGestureList gl;
    CHECK_FALSE(gl.parseFromJson(R"({"format":"wrong-gesture/9","gestures":[]})"));
    CHECK(gl.parseFromJson(R"({"format":"ithaca-gesture-lib/1","gestures":[{"id":"g1","start_frame":10,"end_frame":25}]})"));
    REQUIRE(gl.items.size() == 1);
    CHECK(gl.items[0].start_frame == 10);
}
