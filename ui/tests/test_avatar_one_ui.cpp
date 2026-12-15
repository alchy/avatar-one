// @component avatar-one-ui-tests
// @purpose   Headless CTest/doctest suite for ithaca-job-events/1, AvatarIntent/1, and WorkflowRunner.
// @depends   avatar-one-ui-core
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "avatar_one/job_event.h"
#include "avatar_one/workflow_runner.h"

#include <cstdlib>

using namespace avatar_one::ui;

TEST_CASE("parseJobEventLine parses ithaca-job-events/1 NDJSON with metrics") {
    const std::string line =
        R"({"schema":"ithaca-job-events/1","ts":1797374000.5,"stage":"fit.head","status":"done","progress":1.0,"detail":"0 flips","metrics":{"holdout_lm_px":9.84,"sdf_px":8.90}})";
    JobEvent ev;
    REQUIRE(parseJobEventLine(line, ev));
    CHECK(ev.stage == "fit.head");
    CHECK(ev.status == "done");
    CHECK(ev.progress == doctest::Approx(1.0));
    CHECK(ev.detail == "0 flips");
    CHECK(ev.metrics.at("holdout_lm_px") == doctest::Approx(9.84));
    CHECK(ev.metrics.at("sdf_px") == doctest::Approx(8.90));

    WorkflowState st;
    st.applyEvent(ev);
    bool found = false;
    for (const auto& s : st.stages()) {
        if (s.stage == "fit.head") {
            found = true;
            CHECK(s.status == "done");
            CHECK(s.progress == doctest::Approx(1.0));
        }
    }
    CHECK(found);
}

TEST_CASE("parseAvatarIntentLine parses ithaca-avatar-intent/1 NDJSON from avatar-brain") {
    const std::string line =
        R"({"format":"ithaca-avatar-intent/1","turn_id":"t42","ts_s":12.5,"phase":"speaking","spoken_text":"Ahoj","gesture_hint":"nod","gaze_hint":"user","confidence":0.94})";
    AvatarIntentSummary intent;
    REQUIRE(parseAvatarIntentLine(line, intent));
    CHECK(intent.turn_id == "t42");
    CHECK(intent.phase == "speaking");
    CHECK(intent.gesture_hint == "nod");
    CHECK(intent.gaze_hint == "user");
    CHECK(intent.confidence == doctest::Approx(0.94));

    WorkflowState st;
    st.applyIntent(intent);
    CHECK(st.hasIntent());
    CHECK(st.lastIntent().spoken_text == "Ahoj");
}

TEST_CASE("WorkflowRunner invokes python -m avatar_one.sdk.workflow --version") {
    WorkflowConfig cfg;
    if (const char* py = std::getenv("AVATAR_ONE_PYTHON"); py != nullptr && py[0] != '\0') {
        cfg.python_exe = py;
    } else {
        cfg.python_exe = "python3";
    }
#ifdef AVATAR_ONE_REPO_ROOT
    cfg.repo_root = AVATAR_ONE_REPO_ROOT;
#endif
    WorkflowRunner runner(cfg);
    WorkflowState st;
    const auto res = runner.runSync({"--version"}, &st);
    CHECK(res.exit_code == 0);
    REQUIRE(!res.stdout_lines.empty());
    CHECK(res.stdout_lines.front().find("avatar-one sdk") != std::string::npos);
}

TEST_CASE("WorkflowRunner invokes runtime-demo and streams ithaca-job-events/1 + AvatarIntent/1") {
    WorkflowConfig cfg;
    if (const char* py = std::getenv("AVATAR_ONE_PYTHON"); py != nullptr && py[0] != '\0') {
        cfg.python_exe = py;
    } else {
        cfg.python_exe = "python3";
    }
#ifdef AVATAR_ONE_REPO_ROOT
    cfg.repo_root = AVATAR_ONE_REPO_ROOT;
#endif
    WorkflowRunner runner(cfg);
    WorkflowState st;
    const auto res = runner.runSync({"runtime-demo", "--frames", "12"}, &st);
    CHECK(res.exit_code == 0);
    CHECK(st.hasIntent());
    bool has_runtime_done = false;
    for (const auto& s : st.stages()) {
        if (s.stage.find("runtime") != std::string::npos && (s.status == "done" || s.status == "ok")) {
            has_runtime_done = true;
        }
    }
    CHECK(has_runtime_done);
}
